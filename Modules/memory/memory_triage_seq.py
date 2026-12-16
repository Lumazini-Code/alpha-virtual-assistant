"""Builder unico de sequencias da triagem v1 (extrator de decisoes).

Treino e inferencia futura montam a MESMA sequencia por este modulo:
segmentos do turno (trechos novos) seguidos dos candidatos recordados
(memorias), com tipo, item e posicao por token. Sem torch aqui: o builder
emite listas JSON-serializaveis; o tensor e montado na borda do modelo
(`memory_triage_model.collate`).

O encoder real (LFM2.5-Encoder-350M) entra depois, atras desta interface.
Nas fatias de validacao o "encoder" e um hashing de tokens (unigramas +
bigramas) estavel entre processos -- `hash()` do Python nao serve, por isso
o bucket sai de sha1.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

SEQUENCE_VERSION = "triage_seq_v1"

# Ordem fixa dos logits da cabeca de acao (plano v1).
ACTION_CLASSES: tuple[str, ...] = ("ADD", "DISCARD", "MERGE")
PAIR_LABELS = frozenset({"ADD", "NOOP", "UPDATE", "CONFLICT", "MERGE", "DISCARD"})

# Mesma faixa composta do memory_config (ids de views agregadas).
GENERAL_ID_OFFSET = 10_000_000_000_000

DEFAULT_VOCAB_SIZE = 8192
DEFAULT_MAX_TOKENS_PER_ITEM = 96
DEFAULT_MAX_POSITION = 128

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TRUNCATED_CHARS = 600


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _install_root() -> Path:
    env = os.getenv("AVA_INSTALL_DIR", "")
    if env:
        return Path(env)
    return Path.home() / ".local" / "opt" / "alpha-ai"


def _unique(paths: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for p in paths:
        real = str(Path(p).resolve())
        if real not in seen:
            seen.add(real)
            out.append(p)
    return out


def find_memory_dbs(explicit: str = "") -> list[str]:
    """Bancos na ordem instalacao -> /app -> repo. So o primeiro com achados."""
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            return _unique(sorted(str(x) for x in p.rglob("ava_memory.db")))
        return [explicit] if p.is_file() else []
    roots: list[Path] = []
    env = os.getenv("AVA_MEMORY_DB_DIR", "")
    if env:
        roots.append(Path(env))
    roots.extend([
        _install_root() / "Modules" / "memory" / "db",
        Path("/app/Modules/memory/db"),
        _repo_root() / "Modules" / "memory" / "db",
    ])
    for root in roots:
        if not root.is_dir():
            continue
        found = [str(p) for p in root.rglob("ava_memory.db")]
        if found:
            return _unique(found)
    return []


def find_session_db(explicit: str = "") -> str:
    candidates = [
        explicit,
        os.getenv("AVA_SESSION_DB_PATH", ""),
        str(_install_root() / "Modules" / "session" / "db" / "ava_sessions.db"),
        "/app/Modules/session/db/ava_sessions.db",
        str(_repo_root() / "Modules" / "session" / "db" / "ava_sessions.db"),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return ""


def _sha1(text: str) -> str:
    return hashlib.sha1((text or "").strip().lower().encode("utf-8", "replace")).hexdigest()


def _targets(raw: Any) -> list[int]:
    if not raw:
        return []
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return []
    if not isinstance(value, list):
        return []
    out = []
    for x in value:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            continue
    return out


def ref_band_real(ref_id: int) -> tuple[int, int]:
    """(band, real_id): band 0 = id crua; band>=1 = faixa composta."""
    ref_id = int(ref_id)
    if ref_id < GENERAL_ID_OFFSET:
        return 0, ref_id
    band = ref_id // GENERAL_ID_OFFSET
    return band, ref_id - band * GENERAL_ID_OFFSET


def map_action(label: str, has_target: bool) -> Optional[str]:
    """Rotulo do extrator -> uma das 3 acoes da v1.

    UPDATE e NOOP com alvo viram MERGE (o ponteiro resolve o destino);
    NOOP sem destino e DISCARD -- 'nao gravar'. CONFLICT fica fora da v1.
    """
    label = (label or "").strip().upper()
    if label == "ADD":
        return "ADD"
    if label == "DISCARD":
        return "DISCARD"
    if label in ("UPDATE", "MERGE"):
        return "MERGE"
    if label == "NOOP":
        return "MERGE" if has_target else "DISCARD"
    return None


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def hash_token(token: str, vocab_size: int = DEFAULT_VOCAB_SIZE) -> int:
    """Bucket estavel em [1, vocab_size). 0 fica reservado para padding."""
    digest = hashlib.sha1(token.encode("utf-8", "replace")).hexdigest()
    return int(digest[:8], 16) % (vocab_size - 1) + 1


def item_features(text: str, vocab_size: int = DEFAULT_VOCAB_SIZE,
                  max_tokens: int = DEFAULT_MAX_TOKENS_PER_ITEM) -> list[int]:
    """Unigramas + bigramas hasheados, truncados por teto de computo da fatia.

    O teto e so da fatia com encoder barato; o encoder real roda a sequencia
    completa (turno tipico ~550-750 tokens, dentro dos 8k).
    """
    toks = tokenize(text)
    feats: list[str] = list(toks)
    feats.extend(f"{a}▁{b}" for a, b in zip(toks, toks[1:]))
    return [hash_token(t, vocab_size) for t in feats[:max_tokens]]


def sequence_fingerprint(vocab_size: int = DEFAULT_VOCAB_SIZE,
                         max_tokens: int = DEFAULT_MAX_TOKENS_PER_ITEM) -> str:
    payload = "|".join((SEQUENCE_VERSION, str(vocab_size), str(max_tokens),
                        ",".join(ACTION_CLASSES)))
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


# -- Carga ---------------------------------------------------------------------


def _message_text(data: Any) -> str:
    try:
        payload = json.loads(data) if isinstance(data, str) else data
    except (TypeError, ValueError):
        return ""
    content = payload.get("content") if isinstance(payload, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p)
                       for p in content)
    return ""


def load_session_texts(session_db: str) -> dict[str, str]:
    """sha1(texto strip/lower) -> texto, das mensagens user/assistant."""
    out: dict[str, str] = {}
    if not session_db or not Path(session_db).is_file():
        return out
    con = sqlite3.connect(f"file:{session_db}?mode=ro", uri=True)
    try:
        for (data,) in con.execute(
            "select data from session_message where type in ('user','assistant')"
        ):
            text = _message_text(data)
            if text:
                out.setdefault(_sha1(text), text)
    finally:
        con.close()
    return out


def _columns(con: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in con.execute(f"pragma table_info({table})")}


def _majority(labels: Sequence[str]) -> Optional[str]:
    clean = [l for l in labels if l]
    if not clean:
        return None
    return collections.Counter(clean).most_common(1)[0][0]


def _vote_labels(rows: list[dict]) -> tuple[Optional[str], float, bool, int]:
    """Voto entre execucoes do professor (uma por origem+variante).

    Cada (origin, teacher_variant) vota com sua propria maioria; o segmento
    recebe o voto majoritario entre execucoes. Retorna (rotulo, concordancia,
    ambiguo, n_votos): ambiguo = empate no topo. Medido em producao, o
    professor discorda de si mesmo em ~58% dos segmentos com live+replay --
    treinar num voto unico esconde essa variancia; segmentar por execucao
    nao conta linhas duplicadas do mesmo run como votos independentes.
    """
    runs: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for r in rows:
        lab = (r.get("applied_label") or "").strip().upper()
        if lab in PAIR_LABELS:
            runs[(r.get("origin") or "live", r.get("teacher_variant") or "base")].append(lab)
    votes = [_majority(labs) for labs in runs.values()]
    votes = [v for v in votes if v]
    if not votes:
        return None, 0.0, False, 0
    counts = collections.Counter(votes)
    top = max(counts.values())
    winners = [lab for lab, n in counts.items() if n == top]
    agreement = top / len(votes)
    ambiguous = len(winners) > 1
    return winners[0], agreement, ambiguous, len(votes)


def _resolve_segment(rows: list[dict], gold: dict[tuple[str, int], str],
                     dbkey: str, session_texts: Optional[dict] = None) -> dict:
    text = max((r["segment_text"] for r in rows), key=len)
    truncated = _sha1(text) != rows[0]["segment_hash"] and len(text.strip()) >= _TRUNCATED_CHARS
    # Reconstrucao: texto cortado em 600 chars no log antigo pode ser
    # recuperado integral pelo session store (chave = segment_hash). So vale
    # se o hash do texto recuperado bater com o gravado.
    reconstructed = False
    if truncated and session_texts:
        full = session_texts.get(rows[0]["segment_hash"]) or ""
        if full and _sha1(full) == rows[0]["segment_hash"]:
            text = full
            truncated = False
            reconstructed = True

    gold_labels = [gold[(dbkey, r["sample_id"])] for r in rows
                   if (dbkey, r["sample_id"]) in gold]
    hard = [(r["applied_label"] or "").strip().upper() for r in rows]
    hard = [l for l in hard if l in PAIR_LABELS]
    gate = [(r["gate_label"] or "").strip().upper() for r in rows]
    gate = [l for l in gate if l in PAIR_LABELS]

    targets: list[int] = []
    for r in rows:
        for t in r["targets"]:
            if t not in targets:
                targets.append(t)

    vote_raw, agreement, ambiguous, n_votes = _vote_labels(rows)

    # Alvos escolhidos pelo humano (gold por par): UPDATE/NOOP/MERGE/CONFLICT
    # num candidato = o segmento se liga a ele. A derivacao segue a
    # semantica do grupo, nao a maioria das linhas -- com 1 NOOP + 4 ADD a
    # maioria apagava a escolha humana.
    gold_targets: list[int] = []
    for r in rows:
        glab = (gold.get((dbkey, r["sample_id"])) or "").strip().upper()
        if glab in ("UPDATE", "NOOP", "MERGE", "CONFLICT") and r.get("candidate_id") is not None:
            if int(r["candidate_id"]) not in gold_targets:
                gold_targets.append(int(r["candidate_id"]))

    if gold_labels:
        clean_gold = [g.strip().upper() for g in gold_labels]
        if all(g == "DISCARD" for g in clean_gold):
            raw = "DISCARD"
        elif gold_targets:
            raw = "MERGE"
        elif any(g == "ADD" for g in clean_gold):
            raw = "ADD"
        else:
            raw = _majority(clean_gold) or "ADD"
        source = "gold"
        weight = 1.0
    elif vote_raw:
        raw, source = vote_raw, "hard"
        base = max((float(r["weight"] or 1.0) for r in rows), default=1.0)
        # Empate entre execucoes nao e fronteira util: e rotulo sem sinal.
        # Fica fora do treino (excluded_reason) mas continua no episodio para
        # avaliacao como fatia separada.
        if ambiguous:
            weight = 0.0
        else:
            factor = agreement if n_votes >= 2 else 1.0
            weight = base * max(factor, 0.25)
    elif gate:
        raw, source = _majority(gate), "gate"
        weight = 0.6
    else:
        raw, source, weight = None, None, 0.0

    purity = 0.0
    if hard:
        maj = _majority(hard)
        purity = hard.count(maj) / len(hard)

    effective_targets = gold_targets if gold_labels else targets
    return {
        "index": min(int(r["segment_index"] or 0) for r in rows),
        "hash": rows[0]["segment_hash"],
        "text": text,
        "role": _majority([r["role"] for r in rows]) or "user",
        "label_raw": raw or "",
        "action": None if truncated else map_action(raw or "", bool(effective_targets)),
        "label_source": source or "",
        "weight": float(weight),
        "purity": round(purity, 4),
        "vote_agreement": round(agreement, 4),
        "vote_ambiguous": bool(ambiguous),
        "n_votes": int(n_votes),
        "targets": effective_targets,
        "gold_targets": gold_targets,
        "teacher_targets": targets,
        "teacher_emitted": int(any(r["teacher_emitted"] for r in rows)),
        "truncated": bool(truncated),
        "reconstructed": bool(reconstructed),
        "excluded_reason": ("text_truncated" if truncated
                            else "vote_ambiguous" if ambiguous and not gold_labels
                            else ""),
    }


def _resolve_targets(segment: dict, candidates: list[dict]) -> tuple[list[int], list[int]]:
    """Alvos crus -> indices de candidato; o que nao resolve fica registrado."""
    exact = {c["ref_id"]: i for i, c in enumerate(candidates)}
    by_band = {(c["band"], c["real_id"]): i for i, c in enumerate(candidates)}
    by_real: dict[int, Optional[int]] = {}
    for i, c in enumerate(candidates):
        by_real[c["real_id"]] = i if c["real_id"] not in by_real else None

    resolved: list[int] = []
    unresolved: list[int] = []
    for t in segment["targets"]:
        idx = exact.get(t)
        if idx is None:
            idx = by_band.get(ref_band_real(t))
        if idx is None:
            idx = by_real.get(ref_band_real(t)[1])
        if idx is None:
            unresolved.append(t)
        elif idx not in resolved:
            resolved.append(idx)
    return resolved, unresolved


def build_episodes(memory_dbs: list[str], session_db: str = "") -> list[dict]:
    """Um episodio por (banco, turno): segmentos + candidatos + rotulos."""
    session_texts = load_session_texts(session_db)
    episodes: list[dict] = []

    for db in memory_dbs:
        dbpath = Path(db)
        dbkey = str(dbpath.resolve())
        scope_db = dbpath.parent.name or "general"
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            tables = {r[0] for r in con.execute(
                "select name from sqlite_master where type='table'")}
            if "memory_triage_sample" not in tables:
                continue
            turn_cols = _columns(con, "memory_triage_turn") if "memory_triage_turn" in tables else set()
            has_candidates_json = "candidates_json" in turn_cols

            gold: dict[tuple[str, int], str] = {}
            if "memory_triage_gold" in tables:
                for r in con.execute(
                    "select sample_id, reviewed_label from memory_triage_gold"
                ):
                    if r["reviewed_label"]:
                        gold[(dbkey, int(r["sample_id"]))] = r["reviewed_label"]

            memories: dict[int, str] = {}
            if "memories" in tables:
                for r in con.execute("select id, text from memories"):
                    memories[int(r["id"])] = r["text"] or ""

            turns: dict[str, dict] = {}
            if "memory_triage_turn" in tables:
                cols = ["session_id", "scope", "n_candidates", "user_hash",
                        "assistant_hash"]
                if has_candidates_json:
                    cols += ["candidates_json", "sequence_reduced", "encoder_version"]
                for r in con.execute(
                    "select turn_id, " + ", ".join(cols) + " from memory_triage_turn"
                ):
                    turns[r["turn_id"]] = dict(r)

            rows_by_turn: dict[str, list[dict]] = collections.defaultdict(list)
            for r in con.execute(
                "select sample_id, turn_id, session_id, scope, segment_index, "
                "segment_text, segment_hash, role, candidate_id, "
                "candidate_text_snapshot, candidate_created_at, cosine, "
                "used_in_answer, rank, teacher_variant, teacher_emitted, "
                "proposed_targets, applied_label, gate_label, origin, weight "
                "from memory_triage_sample"
            ):
                rows_by_turn[r["turn_id"]].append({
                    "sample_id": int(r["sample_id"]),
                    "session_id": r["session_id"] or "",
                    "scope": r["scope"] or "",
                    "segment_index": r["segment_index"],
                    "segment_text": r["segment_text"] or "",
                    "segment_hash": r["segment_hash"] or "",
                    "role": r["role"] or "user",
                    "candidate_id": (int(r["candidate_id"])
                                     if r["candidate_id"] is not None else None),
                    "candidate_text": r["candidate_text_snapshot"] or "",
                    "candidate_created_at": r["candidate_created_at"],
                    "cosine": r["cosine"],
                    "used_in_answer": int(r["used_in_answer"] or 0),
                    "rank": r["rank"],
                    "teacher_variant": r["teacher_variant"] or "base",
                    "teacher_emitted": int(r["teacher_emitted"] or 0),
                    "targets": _targets(r["proposed_targets"]),
                    "applied_label": r["applied_label"] or "",
                    "gate_label": r["gate_label"] or "",
                    "origin": r["origin"] or "live",
                    "weight": r["weight"],
                })

            for turn_id, rows in rows_by_turn.items():
                turn = turns.get(turn_id, {})
                # session_id: linha do turno vence; fallback nas linhas.
                session_id = turn.get("session_id") or _majority(
                    [r["session_id"] for r in rows]) or ""

                seg_rows: dict[str, list[dict]] = collections.defaultdict(list)
                cand_map: dict[int, dict] = {}
                origins = set()
                for r in rows:
                    seg_rows[r["segment_hash"]].append(r)
                    origins.add(r["origin"])
                    cid = r["candidate_id"]
                    if cid is None:
                        continue
                    cur = cand_map.get(cid)
                    if cur is None:
                        band, real = ref_band_real(cid)
                        cur = {
                            "ref_id": cid, "band": band, "real_id": real,
                            "text": "", "score": None, "used_in_answer": 0,
                            "rank": None, "created_at": None,
                        }
                        cand_map[cid] = cur
                    # Uma linha-fonte por candidato: texto/score/rank da MESMA
                    # linha. Misturar max de score de outra linha criava um
                    # candidato que nao existe no serving.
                    if not cur["text"] and r["candidate_text"]:
                        cur["text"] = r["candidate_text"]
                        cur["score"] = r["cosine"]
                        cur["rank"] = r["rank"]
                    cur["used_in_answer"] = max(cur["used_in_answer"], r["used_in_answer"])
                    if cur["created_at"] is None:
                        cur["created_at"] = r["candidate_created_at"]

                # candidates_json (logging v2): conjunto completo, texto cheio.
                parsed_candidates = []
                if has_candidates_json:
                    try:
                        parsed_candidates = json.loads(turn.get("candidates_json") or "[]")
                    except (TypeError, ValueError):
                        parsed_candidates = []
                for c in parsed_candidates if isinstance(parsed_candidates, list) else []:
                    if not isinstance(c, dict) or not isinstance(c.get("id"), int):
                        continue
                    cid = c["id"]
                    band, real = ref_band_real(cid)
                    cur = cand_map.get(cid) or {
                        "ref_id": cid, "band": band, "real_id": real,
                        "text": "", "score": None, "used_in_answer": 0,
                        "rank": None, "created_at": None,
                    }
                    cand_map[cid] = cur
                    if not cur["text"] and c.get("text"):
                        cur["text"] = c.get("text") or ""
                        cur["score"] = c.get("score")
                    cur["used_in_answer"] = max(cur["used_in_answer"],
                                                int(bool(c.get("used_in_answer"))))

                for cur in cand_map.values():
                    if not cur["text"]:
                        cur["text"] = memories.get(cur["real_id"], "")

                candidates = [c for c in cand_map.values() if (c["text"] or "").strip()]
                candidates.sort(key=lambda c: (
                    c["rank"] if c["rank"] is not None else 10_000,
                    -(c["score"] or 0.0), c["ref_id"]))

                segments = []
                for seg_hash, srows in seg_rows.items():
                    seg = _resolve_segment(srows, gold, dbkey, session_texts)
                    resolved, unresolved = _resolve_targets(seg, candidates)
                    seg["pointer_targets"] = resolved
                    seg["unresolved_targets"] = unresolved
                    segments.append(seg)
                segments.sort(key=lambda s: s["index"])

                turn_session = session_id

                user_text = session_texts.get(turn.get("user_hash") or "", "")
                assistant_text = session_texts.get(turn.get("assistant_hash") or "", "")
                in_session = sum(
                    1 for s in segments
                    if s["text"].strip().lower() in (user_text + "\n" + assistant_text).lower()
                ) if (user_text or assistant_text) else 0

                episodes.append({
                    "episode_id": f"{dbkey}:{turn_id}",
                    "db": scope_db,
                    "turn_id": turn_id,
                    "session_id": turn_session,
                    "scope": turn.get("scope") or (rows[0]["scope"] if rows else ""),
                    "origins": sorted(origins),
                    "created_at": None,
                    # Snapshot vazio = sequencia reduzida (top-K historico),
                    # mesmo com a coluna presente: a migracao preencheu o
                    # default 0 nas linhas antigas, entao a flag so vale
                    # quando ha snapshot gravado de fato.
                    "sequence_reduced": (int(turn.get("sequence_reduced") or 0)
                                         if parsed_candidates else 1),
                    "n_candidates_declared": turn.get("n_candidates"),
                    "candidates_from_log": bool(parsed_candidates),
                    "user_hash": turn.get("user_hash") or "",
                    "assistant_hash": turn.get("assistant_hash") or "",
                    "user_text_present": bool(user_text),
                    "assistant_text_present": bool(assistant_text),
                    "segments_in_session": in_session,
                    "segments": segments,
                    "candidates": candidates,
                })
        finally:
            con.close()

    episodes.sort(key=lambda e: (e["db"], e["turn_id"]))
    return episodes


def encode_episode(episode: dict, vocab_size: int = DEFAULT_VOCAB_SIZE,
                   max_tokens: int = DEFAULT_MAX_TOKENS_PER_ITEM,
                   max_position: int = DEFAULT_MAX_POSITION) -> dict:
    """Episodio -> tensores em listas (token/type/item/posicao + rotulos)."""
    token_ids: list[int] = []
    type_ids: list[int] = []
    item_slot: list[int] = []
    pos_ids: list[int] = []
    spans: list[tuple[int, int]] = []

    items = [(0, s) for s in episode["segments"]] + \
            [(1, c) for c in episode["candidates"]]
    for slot, (kind, item) in enumerate(items):
        feats = item_features(item.get("text", ""), vocab_size, max_tokens)
        start = len(token_ids)
        for j, tok in enumerate(feats):
            token_ids.append(tok)
            type_ids.append(kind)
            item_slot.append(slot)
            pos_ids.append(min(j + 1, max_position) if kind == 0 else 0)
        spans.append((start, len(token_ids)))

    action_index = {name: i for i, name in enumerate(ACTION_CLASSES)}
    return {
        "token_ids": token_ids,
        "type_ids": type_ids,
        "item_slot": item_slot,
        "pos_ids": pos_ids,
        "spans": spans,
        "n_segments": len(episode["segments"]),
        "n_candidates": len(episode["candidates"]),
        "action_labels": [action_index.get(s.get("action") or "", -1)
                          if s.get("action") in ACTION_CLASSES else -1
                          for s in episode["segments"]],
        "action_weights": [0.0 if s.get("excluded_reason") else float(s.get("weight") or 0.0)
                           for s in episode["segments"]],
        "label_sources": [s.get("label_source") or "" for s in episode["segments"]],
        "pointer_targets": [list(s.get("pointer_targets") or [])
                            for s in episode["segments"]],
        "candidate_scores": [c.get("score") for c in episode["candidates"]],
    }


def split_grouped(episodes: Sequence[dict], seed: int = 13,
                  n_folds: int = 5) -> list[int]:
    """Fold por sessao: nenhuma sessao aparece em dois folds.

    Balanceia por numero de episodios (greedy) apos embaralhar com a seed,
    para nao depender da ordem de insercao dos bancos. Episodios que dividem
    um segment_hash caem no mesmo fold (union-find): o mesmo texto em outra
    sessao nao pode vazar treino/teste.
    """
    import random

    parent = list(range(len(episodes)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    by_hash: dict[str, int] = {}
    by_session: dict[tuple[str, str], int] = {}
    for i, ep in enumerate(episodes):
        sk = ((ep.get("db") or ""), (ep.get("session_id") or ""))
        if sk in by_session:
            _union(i, by_session[sk])
        else:
            by_session[sk] = i
        for s in ep.get("segments") or []:
            h = s.get("hash") or ""
            if h and h in by_hash:
                _union(i, by_hash[h])
            elif h:
                by_hash[h] = i

    # Grupo = componente conexo (sessao + hashes compartilhados): sessao e
    # texto repetido em outra sessao nao podem cair em folds diferentes.
    groups: dict[int, list[int]] = collections.defaultdict(list)
    for i in range(len(episodes)):
        groups[_find(i)].append(i)
    keys = list(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)

    # Estratificacao por classe RARA, nao por tamanho. Balancear so o numero
    # de episodios deixava folds com 22 DISCARD e outros com 51 -- a classe
    # rara e o que a metrica mede, entao e ela que precisa estar distribuida.
    # O grupo (sessao + hash) continua inteiro: estratificar nao quebra o
    # isolamento, so muda a ordem de alocacao.
    rare = ("DISCARD", "MERGE")

    def _rare_count(key: int) -> dict[str, int]:
        out = {c: 0 for c in rare}
        for i in groups[key]:
            for s in episodes[i].get("segments") or []:
                a = s.get("action")
                if a in out and not s.get("excluded_reason"):
                    out[a] += 1
        return out

    counts = {k: _rare_count(k) for k in keys}
    # Maior grupo primeiro dentro de cada classe rara: aloca o que e dificil
    # de encaixar antes de o espaco acabar.
    keys.sort(key=lambda k: (-sum(counts[k].values()), -len(groups[k])))

    fold_of = [0] * len(episodes)
    sizes = [0] * n_folds
    rare_sizes = {c: [0] * n_folds for c in rare}
    for key in keys:
        # Custo = quanto este grupo desequilibraria cada classe rara, somado
        # ao desequilibrio de tamanho (peso menor: e so para nao degenerar).
        def _cost(f: int) -> float:
            c = sum((rare_sizes[r][f] + counts[key][r]) ** 2
                    for r in rare)
            return c + 0.01 * (sizes[f] + len(groups[key])) ** 2
        fold = min(range(n_folds), key=_cost)
        for i in groups[key]:
            fold_of[i] = fold
        sizes[fold] += len(groups[key])
        for r in rare:
            rare_sizes[r][fold] += counts[key][r]
    return fold_of


def audit_counts(episodes: Sequence[dict]) -> dict:
    by_action: collections.Counter = collections.Counter()
    by_source: collections.Counter = collections.Counter()
    unresolved = 0
    resolved_pairs = 0
    sessions = set()
    cand_counts: list[int] = []
    seg_counts: list[int] = []
    agreements: list[float] = []
    ambiguous = 0
    excluded: collections.Counter = collections.Counter()
    reconstructed = 0
    for ep in episodes:
        sessions.add((ep.get("db") or "", ep.get("session_id") or ""))
        cand_counts.append(len(ep["candidates"]))
        seg_counts.append(len(ep["segments"]))
        for s in ep["segments"]:
            if s.get("action"):
                by_action[s["action"]] += 1
                by_source[s.get("label_source") or ""] += 1
            if int(s.get("n_votes") or 0) >= 2:
                agreements.append(float(s.get("vote_agreement") or 0.0))
                if s.get("vote_ambiguous"):
                    ambiguous += 1
            unresolved += len(s.get("unresolved_targets") or [])
            resolved_pairs += len(s.get("pointer_targets") or [])
            if s.get("excluded_reason"):
                excluded[s["excluded_reason"]] += 1
            if s.get("reconstructed"):
                reconstructed += 1
    cand_counts.sort()
    seg_counts.sort()

    def _pct(xs: list[int], q: float) -> int:
        if not xs:
            return 0
        return xs[min(len(xs) - 1, int(len(xs) * q))]

    return {
        "episodes": len(episodes),
        "sessions": len(sessions),
        "segments": sum(seg_counts),
        "segments_labeled": sum(by_action.values()),
        "by_action": dict(by_action),
        "by_source": dict(by_source),
        "pointer_pairs_resolved": resolved_pairs,
        "pointer_targets_unresolved": unresolved,
        "segments_multivote": len(agreements),
        "vote_agreement_mean": round(sum(agreements) / len(agreements), 4) if agreements else 0.0,
        "segments_ambiguous": ambiguous,
        "segments_excluded_from_training": dict(excluded),
        "segments_reconstructed_from_session": reconstructed,
        "candidates_per_episode_median": _pct(cand_counts, 0.5),
        "candidates_per_episode_max": cand_counts[-1] if cand_counts else 0,
        "segments_per_episode_median": _pct(seg_counts, 0.5),
    }


__all__ = [
    "SEQUENCE_VERSION", "ACTION_CLASSES", "PAIR_LABELS", "GENERAL_ID_OFFSET",
    "DEFAULT_VOCAB_SIZE", "DEFAULT_MAX_TOKENS_PER_ITEM", "DEFAULT_MAX_POSITION",
    "find_memory_dbs", "find_session_db", "load_session_texts",
    "map_action", "ref_band_real", "tokenize", "hash_token", "item_features",
    "sequence_fingerprint", "build_episodes", "encode_episode",
    "split_grouped", "audit_counts",
]
