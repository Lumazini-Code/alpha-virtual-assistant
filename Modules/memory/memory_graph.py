# Alpha AI (AVA) — Grafo Hebbiano: storage (SQLite), PPR e expansão
# Copyright (C) 2026  Felipe lumazini
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
from __future__ import annotations

"""
memory_graph.py — Grafo Hebbiano: storage (SQLite), PPR e expansão.

EdgeGraphMixin (tabela de arestas tipadas, reutilizado por MemoryDB e
ToolsDB), Personalized PageRank vetorizado (scipy) e os helpers puros de
travessia/expansão do subgrafo (_build_adjacency, _expand_graph_sync) e o
log de ativação JSONL (live_activation_server.py).

Nenhuma função aqui referencia `state` — é tudo lógica local do grafo.
"""

import heapq
import json
import sqlite3
import time
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.sparse as sp

from memory_config import (
    ACTIVATION_LOG_MAX_IDS,
    ACTIVATION_LOG_PATH,
    BOOK_EDGE_FLOOR,
    EDGE_CO_ACTIVATION,
    EDGE_DIRECTED_TYPES,
    EDGE_EXPLICIT_LINK_WEIGHT,
    EDGE_EXPLICIT_TYPES,
    EDGE_PPR_FACTORS,
    EDGE_TYPES,
    EDGE_TYPES_NO_DECAY,
    PPR_MIN_NEIGHBORS_PER_HOP,
    log,
)

# ── NEW: grafo de arestas tipadas (mixin reutilizado por MemoryDB e ToolsDB) ───
#
# Tabela de arestas com PK (memory_id_a, memory_id_b, edge_type). Tipos
# SIMÉTRICOS guardam o par normalizado (min, max); tipos DIRIGIDOS (ver
# EDGE_DIRECTED_TYPES) guardam origem em memory_id_a e destino em memory_id_b.
# Só `co_activation` é reforçado pela ativação do PPR e só os tipos fora de
# EDGE_TYPES_NO_DECAY sofrem decay/poda.

class EdgeGraphMixin:
    EDGE_TABLE = "memory_edges"     # sobrescrito em ToolsDB
    # Rótulo do grafo no log de ativação JSONL (graph_activation.py precisa
    # saber se os ids do evento são de memórias ou de tools — sem isso os
    # ids inteiros colidem entre os dois grafos e a UI acende o nó errado).
    GRAPH_LABEL = "memory"

    def _edge_table_ddl(self) -> str:
        return f"""
            CREATE TABLE IF NOT EXISTS {self.EDGE_TABLE} (
                memory_id_a        INTEGER NOT NULL,
                memory_id_b        INTEGER NOT NULL,
                edge_type          TEXT    NOT NULL DEFAULT 'co_activation',
                weight             REAL    NOT NULL DEFAULT 0.0,
                coactivation_count INTEGER NOT NULL DEFAULT 0,
                last_coactivated   REAL    NOT NULL,
                PRIMARY KEY (memory_id_a, memory_id_b, edge_type)
            )"""

    def _create_edge_table(self):
        T = self.EDGE_TABLE
        cols = {row["name"] for row in self._conn.execute(f"PRAGMA table_info({T})")}
        if cols and "edge_type" not in cols:
            # Migração one-shot: o schema antigo tinha PK (a, b) e nenhum tipo.
            # SQLite não altera PK — recria a tabela; toda aresta antiga vira
            # co_activation (que era a única semântica que existia).
            self._conn.execute("BEGIN")
            try:
                self._conn.execute("DROP INDEX IF EXISTS idx_edges_a")
                self._conn.execute("DROP INDEX IF EXISTS idx_edges_b")
                self._conn.execute(f"ALTER TABLE {T} RENAME TO {T}_legacy")
                self._conn.execute(self._edge_table_ddl())
                self._conn.execute(
                    f"INSERT INTO {T} (memory_id_a, memory_id_b, edge_type, weight, "
                    f"coactivation_count, last_coactivated) "
                    f"SELECT memory_id_a, memory_id_b, 'co_activation', weight, "
                    f"coactivation_count, last_coactivated FROM {T}_legacy"
                )
                self._conn.execute(f"DROP TABLE {T}_legacy")
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            log.info(f"Grafo [{T}]: schema migrado p/ arestas tipadas (legado → co_activation)")
        else:
            self._conn.execute(self._edge_table_ddl())
        self._conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{T}_a ON {T}(memory_id_a)")
        self._conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{T}_b ON {T}(memory_id_b)")

    def get_neighbors(self, memory_id: int, limit: int) -> list[sqlite3.Row]:
        """Arestas de um nó (dos dois lados), ordenadas por peso. Cada linha
        traz `edge_type` — quem consome decide a direção efetiva."""
        return self._conn.execute(
            f"SELECT * FROM {self.EDGE_TABLE} WHERE memory_id_a = ? OR memory_id_b = ? "
            f"ORDER BY weight DESC LIMIT ?",
            (memory_id, memory_id, limit),
        ).fetchall()

    def get_edges_for_ids(self, ids: list[int]) -> list[sqlite3.Row]:
        """Todas as arestas com QUALQUER extremidade em `ids`."""
        if not ids:
            return []
        ph = ",".join("?" * len(ids))
        return self._conn.execute(
            f"SELECT * FROM {self.EDGE_TABLE} "
            f"WHERE memory_id_a IN ({ph}) OR memory_id_b IN ({ph})",
            list(ids) + list(ids),
        ).fetchall()

    def get_coactivation_degrees(self, ids: list[int]) -> dict[int, int]:
        """Grau de co-ativação de cada id (nº de arestas co_activation
        incidentes). Usado pelo auto-link/backfill para evitar hubs."""
        if not ids:
            return {}
        uniq = sorted({int(i) for i in ids})
        ph = ",".join("?" * len(uniq))
        T = self.EDGE_TABLE
        rows = self._conn.execute(
            f"SELECT id, COUNT(*) AS degree FROM ("
            f"  SELECT memory_id_a AS id FROM {T} "
            f"   WHERE edge_type = 'co_activation' AND memory_id_a IN ({ph})"
            f"  UNION ALL "
            f"  SELECT memory_id_b AS id FROM {T} "
            f"   WHERE edge_type = 'co_activation' AND memory_id_b IN ({ph})"
            f") GROUP BY id",
            list(uniq) + list(uniq),
        ).fetchall()
        return {int(r["id"]): int(r["degree"]) for r in rows}

    def get_edges_above_weight(self, min_weight: float) -> list[sqlite3.Row]:
        """NEW (Plano 3 / T2): todas as arestas com peso >= min_weight, em 1
        query — materializa o candidato à expansão do PPR de uma vez (ver
        _expand_graph_sync)."""
        return self._conn.execute(
            f"SELECT * FROM {self.EDGE_TABLE} WHERE weight >= ?", (min_weight,)
        ).fetchall()

    def upsert_edge(
        self, id_a: int, id_b: int, lr: float, now: float,
        edge_type: str = EDGE_CO_ACTIVATION,
        initial_weight: Optional[float] = None,
    ):
        """Cria ou reforça a aresta (id_a, id_b, edge_type). Tipos simétricos
        normalizam a ordem (min/max); tipos dirigidos preservam id_a → id_b.
        Crescimento saturante: w_new = w_old + lr * (1 - w_old)."""
        if id_a == id_b:
            return
        if edge_type not in EDGE_TYPES:
            raise ValueError(f"edge_type inválido: {edge_type!r}")
        if edge_type in EDGE_DIRECTED_TYPES:
            a, b = id_a, id_b
        else:
            a, b = min(id_a, id_b), max(id_a, id_b)
        if initial_weight is None:
            initial_weight = EDGE_EXPLICIT_LINK_WEIGHT if edge_type in EDGE_EXPLICIT_TYPES else lr
        T = self.EDGE_TABLE
        with self._lock:
            row = self._conn.execute(
                f"SELECT weight FROM {T} WHERE memory_id_a = ? AND memory_id_b = ? AND edge_type = ?",
                (a, b, edge_type),
            ).fetchone()
            if row is None:
                self._conn.execute(
                    f"INSERT INTO {T} (memory_id_a, memory_id_b, edge_type, weight, "
                    f"coactivation_count, last_coactivated) VALUES (?, ?, ?, ?, 1, ?)",
                    (a, b, edge_type, initial_weight, now),
                )
            else:
                w_old = row["weight"]
                w_new = w_old + lr * (1.0 - w_old)
                self._conn.execute(
                    f"UPDATE {T} SET weight = ?, coactivation_count = coactivation_count + 1, "
                    f"last_coactivated = ? WHERE memory_id_a = ? AND memory_id_b = ? AND edge_type = ?",
                    (w_new, now, a, b, edge_type),
                )

    def reinforce_edges_batch(
        self,
        pairs_with_activation: list[tuple[int, int, float]],
        lr: float,
        min_activation: float,
        now: float,
    ) -> int:
        """Reforço em lote (Step 8 / Opção B) — SÓ atualiza arestas
        `co_activation` que já existem; criar aresta nova é trabalho do Step 4,
        e reforçar temporal/contradicts/updates por co-ativação seria tratar
        correção como associação. `pairs_with_activation` =
        [(id_a, id_b, activation)] com activation = ppr_rank[i] * ppr_rank[j].
        Atualização: w += lr * (activation * w) * (1 - w). Uma transação."""
        if not pairs_with_activation:
            return 0
        rows = [
            (lr, act, now, min(a, b), max(a, b), act, min_activation)
            for a, b, act in pairs_with_activation
            if act >= min_activation
        ]
        if not rows:
            return 0
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.executemany(
                    f"UPDATE {self.EDGE_TABLE} SET "
                    f"weight = MIN(1.0, weight + ? * (? * weight) * (1.0 - weight)), "
                    f"coactivation_count = coactivation_count + 1, "
                    f"last_coactivated = ? "
                    f"WHERE memory_id_a = ? AND memory_id_b = ? AND edge_type = 'co_activation' "
                    f"AND ? >= ?",
                    rows,
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return len(rows)

    def decay_and_prune_edges(self, half_life_days: float, prune_threshold: float) -> int:
        """Decay das arestas (mesma matemática de apply_decay) e poda das que
        caem abaixo de prune_threshold. Tipos em EDGE_TYPES_NO_DECAY ficam de
        fora dos dois passos. Retorna quantas foram podadas."""
        now = time.time()
        T = self.EDGE_TABLE
        skip = tuple(EDGE_TYPES_NO_DECAY)
        ph = ",".join("?" * len(skip)) or "''"
        with self._lock:
            rows = self._conn.execute(
                f"SELECT memory_id_a, memory_id_b, edge_type, weight, last_coactivated "
                f"FROM {T} WHERE edge_type NOT IN ({ph})", skip,
            ).fetchall()
            # Arestas entre átomos de livro (source='book' dos dois lados)
            # nunca são podadas: clampam no piso BOOK_EDGE_FLOOR. A espinha
            # temporal do livro sobrevive à inatividade; o peso baixo só a
            # torna quase irrelevante para o PPR até ser relida.
            book_ids: set[int] = set()
            try:
                book_ids = {
                    int(r[0]) for r in self._conn.execute(
                        "SELECT id FROM memories WHERE source = 'book'"
                    ).fetchall()
                }
            except Exception:
                book_ids = set()
            updates = []
            for row in rows:
                days_idle    = (now - row["last_coactivated"]) / 86400.0
                decay_factor = 0.5 ** (days_idle / half_life_days)
                w = row["weight"] * decay_factor
                if int(row["memory_id_a"]) in book_ids and int(row["memory_id_b"]) in book_ids:
                    w = max(w, BOOK_EDGE_FLOOR)
                updates.append((
                    w,
                    row["memory_id_a"], row["memory_id_b"], row["edge_type"],
                ))
            if updates:
                self._conn.executemany(
                    f"UPDATE {T} SET weight = ? "
                    f"WHERE memory_id_a = ? AND memory_id_b = ? AND edge_type = ?",
                    updates,
                )
            if book_ids:
                bph = ",".join("?" * len(book_ids))
                cur = self._conn.execute(
                    f"DELETE FROM {T} WHERE weight < ? AND edge_type NOT IN ({ph}) "
                    f"AND NOT (memory_id_a IN ({bph}) AND memory_id_b IN ({bph}))",
                    (prune_threshold, *skip, *book_ids, *book_ids),
                )
            else:
                cur = self._conn.execute(
                    f"DELETE FROM {T} WHERE weight < ? AND edge_type NOT IN ({ph})",
                    (prune_threshold, *skip),
                )
            return cur.rowcount

    def delete_edges_for_memory(self, memory_id: int):
        """Remove todas as arestas de um nó (de qualquer tipo) — o grafo nunca
        mantém aresta apontando pra linha inexistente."""
        with self._lock:
            self._conn.execute(
                f"DELETE FROM {self.EDGE_TABLE} WHERE memory_id_a = ? OR memory_id_b = ?",
                (memory_id, memory_id),
            )

    def count_edges(self) -> int:
        return self._conn.execute(f"SELECT COUNT(*) FROM {self.EDGE_TABLE}").fetchone()[0]


# ── NEW (Hebbian graph): PPR + helpers ─────────────────────────────────────

def personalized_pagerank(
    adjacency: dict[int, dict[int, float]],
    personalization: dict[int, float],
    damping: float,
    max_iter: int,
    eps: float,
) -> dict[int, float]:
    """Personalized PageRank por power iteration VETORIZADA (scipy.sparse) —
    síncrono, rode via run_in_executor.

    `adjacency[a][b]` = peso da transição a → b (pode ser assimétrico: arestas
    dirigidas/tipadas já chegam aqui modulados por _build_adjacency). Cada linha
    é normalizada pela soma de saída; nó sem saída (dangling) simplesmente não
    propaga — mesma semântica da implementação anterior em dicts Python.
    A iteração é r ← (1-d)·p + d·Pᵀ·r, com Pᵀ em CSR."""
    # nós = origens ∪ DESTINOS ∪ sementes: com arestas dirigidas um destino pode
    # não aparecer como chave de `adjacency` (nó sem saída).
    node_set = set(adjacency) | set(personalization)
    for nbs in adjacency.values():
        node_set.update(nbs)
    nodes = sorted(node_set)
    if not nodes:
        return {}
    index = {n: i for i, n in enumerate(nodes)}
    size = len(nodes)
    p = np.fromiter((personalization.get(n, 0.0) for n in nodes), dtype=np.float64, count=size)

    rows, cols, vals = [], [], []
    for a, nbs in adjacency.items():
        ia = index[a]
        for b, w in nbs.items():
            if w > 0:
                rows.append(ia); cols.append(index[b]); vals.append(w)

    pt = None
    if vals:
        w_mat = sp.csr_matrix((vals, (rows, cols)), shape=(size, size), dtype=np.float64)
        out_sum = np.asarray(w_mat.sum(axis=1)).ravel()
        inv = np.divide(1.0, out_sum, out=np.zeros_like(out_sum), where=out_sum > 0)
        pt = (sp.diags(inv) @ w_mat).T.tocsr()

    rank = p.copy()
    for _ in range(max_iter):
        new_rank = (1.0 - damping) * p
        if pt is not None:
            new_rank = new_rank + damping * (pt @ rank)
        delta = float(np.abs(new_rank - rank).sum())
        rank = new_rank
        if delta < eps:
            break
    return {n: float(rank[i]) for n, i in index.items()}


def _edge_key(id_a: int, id_b: int) -> tuple[int, int]:
    """Chave canônica de um par não-direcionado (min, max)."""
    return (min(id_a, id_b), max(id_a, id_b))


def _edge_traversal_weights(row) -> tuple[float, float]:
    """(peso a→b, peso b→a) de uma linha de aresta, já com o fator do tipo
    (EDGE_PPR_FACTORS) aplicado."""
    f_ab, f_ba = EDGE_PPR_FACTORS.get(row["edge_type"], (1.0, 1.0))
    w = row["weight"]
    return w * f_ab, w * f_ba


def _build_adjacency(
    edge_rows, node_filter: Optional[set[int]] = None,
) -> dict[int, dict[int, float]]:
    """Adjacência dirigida p/ o PPR a partir das linhas de aresta tipadas.
    Várias arestas de tipos diferentes entre o mesmo par somam. Teto de
    vizinhos por nó (PPR_MIN_NEIGHBORS_PER_HOP) preserva os de maior peso."""
    adjacency: dict[int, dict[int, float]] = {}
    for row in edge_rows:
        a, b = row["memory_id_a"], row["memory_id_b"]
        if a == b or row["weight"] <= 0:
            continue
        if node_filter is not None and (a not in node_filter or b not in node_filter):
            continue
        w_ab, w_ba = _edge_traversal_weights(row)
        if w_ab > 0:
            nb = adjacency.setdefault(a, {})
            nb[b] = nb.get(b, 0.0) + w_ab
        if w_ba > 0:
            nb = adjacency.setdefault(b, {})
            nb[a] = nb.get(a, 0.0) + w_ba
    for node, nbs in adjacency.items():
        if len(nbs) > PPR_MIN_NEIGHBORS_PER_HOP:
            top = sorted(nbs.items(), key=lambda kv: kv[1], reverse=True)[:PPR_MIN_NEIGHBORS_PER_HOP]
            adjacency[node] = dict(top)
    return adjacency


def _expand_graph_sync(
    db, seed_ids: list[int], max_nodes: int, min_path_weight: float, neighbor_cap: int,
) -> tuple[list, set[int]]:
    """Expansão ADAPTATIVA do subgrafo: BFS priorizado por peso acumulado.

    O "peso acumulado" de um nó é o produto dos pesos efetivos de aresta (com
    fator de tipo/direção) ao longo do MELHOR caminho conhecido desde uma
    semente (sementes = 1.0). Uma fila de prioridade sempre expande o nó de
    maior peso primeiro; para quando o número de nós carregados chega a
    `max_nodes` (nós novos deixam de ser admitidos) ou quando o melhor nó
    restante tem peso < `min_path_weight`. Substitui o teto fixo de hops:
    memórias fortemente conectadas a 3+ hops entram; ramos fracos param cedo.

    NEW (Plano 3 / T2) — BATCH: antes fazia 1 query SQLite POR nó expandido
    (`db.get_neighbors`, até ~200 round-trips). Agora são 2 queries no total:
      1. `get_edges_above_weight(min_path_weight)` traz as arestas candidatas
         à expansão de uma vez e a BFS roda em memória. Guarda de
         equivalência: pesos estão em [0,1], então o produto de um caminho é
         sempre <= cada peso individual — toda aresta que participa de um
         caminho com peso acumulado >= min_path_weight tem peso próprio >=
         min_path_weight. Arestas mais fracas NUNCA expandem (acc*w_out <
         min_path_weight para qualquer acc <= 1.0).
      2. `get_edges_for_ids(expanded)` traz as arestas FRACAS adjacentes aos
         nós expandidos — a versão por-nó as incluía em edge_rows (o
         get_neighbors não filtra por peso) e elas alimentam o PPR com
         transições mínimas; sem isso o subgrafo do PPR perderia arestas.
    O teto de vizinhos por nó (replicando `ORDER BY weight DESC LIMIT cap`)
    é aplicado em memória por peso BRUTO DESC, com desempate determinístico.

    Retorna (linhas de aresta coletadas, conjunto de nós carregados).
    Síncrono — rode via run_in_executor."""
    best: dict[int, float] = {int(s): 1.0 for s in seed_ids}
    heap: list[tuple[float, int]] = [(-1.0, s) for s in best]
    heapq.heapify(heap)
    expanded: set[int] = set()
    edge_rows: dict[tuple[int, int, str], object] = {}

    # ── Fase 1: 1 query com as arestas candidatas à expansão ──
    by_node: dict[int, list] = {}
    for row in db.get_edges_above_weight(min_path_weight):
        a, b = row["memory_id_a"], row["memory_id_b"]
        if a == b:
            continue
        by_node.setdefault(a, []).append(row)
        by_node.setdefault(b, []).append(row)

    def _cap_by_node() -> None:
        """Replica `get_neighbors`: teto de vizinhos por nó, ordenado por
        peso BRUTO DESC (desempate determinístico por aresta)."""
        for lst in by_node.values():
            if len(lst) > neighbor_cap:
                lst.sort(
                    key=lambda r: (-r["weight"], r["memory_id_a"], r["memory_id_b"], r["edge_type"]),
                )
                del lst[neighbor_cap:]

    _cap_by_node()

    while heap:
        neg_acc, node = heapq.heappop(heap)
        acc = -neg_acc
        if node in expanded or acc < best.get(node, 0.0) - 1e-12:
            continue                      # entrada obsoleta (achou-se caminho melhor)
        if acc < min_path_weight:
            break                         # heap é max-first: o resto é ainda mais fraco
        expanded.add(node)
        for row in by_node.get(node, ()):     # era: db.get_neighbors(node, neighbor_cap)
            a, b = row["memory_id_a"], row["memory_id_b"]
            other = b if a == node else a
            w_ab, w_ba = _edge_traversal_weights(row)
            w_out = w_ab if node == a else w_ba
            edge_rows[(a, b, row["edge_type"])] = row
            if w_out <= 0 or other in expanded:
                continue
            new_acc = acc * w_out
            if new_acc < min_path_weight:
                continue                  # nunca seria expandido: nem admite no subgrafo
            known = best.get(other)
            if known is None:
                if len(best) >= max_nodes:
                    continue              # orçamento de nós esgotado
                best[other] = new_acc
                heapq.heappush(heap, (-new_acc, other))
            elif new_acc > known:
                best[other] = new_acc
                heapq.heappush(heap, (-new_acc, other))

    # ── Fase 2: 1 query com as arestas fracas adjacentes aos nós EXPANDIDOS ──
    # (só nós expandidos contribuem p/ edge_rows — como na versão por-nó, em
    # que get_neighbors só era chamado para nós retirados do heap).
    for row in db.get_edges_for_ids(list(expanded)):
        if row["weight"] >= min_path_weight:
            continue                      # fortes já vieram na fase 1
        a, b = row["memory_id_a"], row["memory_id_b"]
        if a == b:
            continue
        by_node.setdefault(a, []).append(row)
        by_node.setdefault(b, []).append(row)
    _cap_by_node()
    for node in expanded:
        for row in by_node.get(node, ()):
            if row["weight"] < min_path_weight:
                edge_rows[(row["memory_id_a"], row["memory_id_b"], row["edge_type"])] = row

    return list(edge_rows.values()), set(best)


def _log_activation_sync(
    seed_ids: list[int], rank: dict[int, float], elapsed_ms: float,
    ctx: Optional[dict] = None, graph: str = "memory",
    log_path: Optional[str] = None,
):
    """Grava um evento de ativação PPR no log JSONL, consumido por
    graph_activation.py p/ visualização em tempo real. Best-effort:
    qualquer falha de IO aqui NUNCA deve derrubar uma leitura de memória.

    `ctx` (opcional) enriquece o evento com o CONTEXTO da leitura que o
    provocou (query, strategy, session_id) — a UI mostra POR QUÊ o grafo
    ativou, não só que ativou. `graph` identifica o grafo de origem
    ("memory" | "tools") — ids inteiros colidem entre os dois, e a UI
    prefixa os de tools com "t". `log_path` (opcional): arquivo do escopo
    dono do grafo (projetos têm log próprio em db/<slug>/); None = o geral."""
    target = log_path or ACTIVATION_LOG_PATH
    try:
        top = sorted(rank.items(), key=lambda kv: kv[1], reverse=True)[:ACTIVATION_LOG_MAX_IDS]
        line = json.dumps({
            "type": "activation",
            "graph": graph,
            "ts": time.time(),
            "seeds": seed_ids,
            "rank": {str(k): round(v, 4) for k, v in top},
            "elapsed_ms": round(elapsed_ms, 2),
            "query": (ctx or {}).get("query"),
            "strategy": (ctx or {}).get("strategy"),
            "session_id": (ctx or {}).get("session_id"),
        }, ensure_ascii=False)
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        log.debug("activation log: falha ao gravar (ignorado)", exc_info=True)


__all__ = [
    'EdgeGraphMixin',
    '_build_adjacency',
    '_edge_key',
    '_edge_traversal_weights',
    '_expand_graph_sync',
    '_log_activation_sync',
    'personalized_pagerank',
]
