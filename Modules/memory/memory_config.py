# Alpha AI (AVA) — Configuração central do AVA Memory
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
memory_config.py — Configuração central do AVA Memory.

Todas as constantes de tuning (paths, thresholds, meias-vidas, parâmetros
de grafo/MMR/PPR, orçamento de tokens, segmentation) vivem aqui. Nenhum
outro módulo memory_* declara constantes de configuração — importe daqui.

Extraído do memory.py original sem alteração de valores.
"""

import json
import logging
import os
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

# ── Bootstrap de imports da pasta-mãe ─────────────────────────────────────────
# Os módulos memory_* vivem em Modules/memory/, mas dependem de recursos da
# pasta-mãe (Modules/): onnx_client.py, config.py e o pacote modules/.
# Como o servidor roda a partir do PRÓPRIO diretório (`cd Modules/memory &&
# python3 memory_api.py` — ver MEMORY_API_CWD no start.sh), a pasta-mãe não
# está no sys.path por padrão. Este é o ponto único de bootstrap: todo módulo
# memory_* importa memory_config antes de qualquer dependência da mãe.
_BASE_DIR    = Path(__file__).resolve().parent   # .../Modules/memory
_MODULES_DIR = str(_BASE_DIR.parent)             # .../Modules
if _MODULES_DIR not in sys.path:
    sys.path.insert(0, _MODULES_DIR)

# Diretório de dados do memory — ancorado no próprio pacote, independe do CWD
_DB_DIR = _BASE_DIR / "db"

# ── NEW: Escopos de memória (geral × projetos como MARCADORES) ─────────────────
# Projetos agrupam memórias, mas não as isolam: a leitura soma TODOS os
# escopos (ver lt_views em memory_search.py) e o dedup/update da escrita cruza
# escopos. Assim um fato de qualquer projeto continua recuperável — e
# corrigível — a partir de qualquer outro. Cada projeto mantém seus artefatos
# em Modules/memory/db/<slug>/ (LT + grafo, arquivos indexados, planos,
# LanceDB, log e KG-RAG); o escopo "general" usa db/ raiz, sem migração.
# ST, tools RAG, dicionários e cards de pessoa são GLOBAIS.
#
# Ids compostos: como cada DB tem sequência de id independente, as views
# agregadas (exceto a primeira, a do request) saem com real_id + OFFSET*index.
# O geral mantém a faixa histórica +10^12 (index 1); cada projeto recebe uma
# faixa estável persistida em db/scope_ids.json (index >= 2). O cliente só
# ecoa o id de volta; /write (update), /plans/* e /indexed-file/{id} decodificam
# a faixa para o DB dono (ver decode_ref).
GENERAL_SCOPE     = "general"
GENERAL_ID_OFFSET = 10_000_000_000_000

# ── Escopos como MARCADORES, não fronteiras ───────────────────────────────────
# Projetos rotulam ONDE uma memória nasceu, mas não a isolam: a leitura agrega
# todos os escopos (ver lt_views em memory_search.py) e o dedup/update da
# escrita cruza escopos. Assim uma memória de qualquer projeto continua
# recuperável — e corrigível — a partir de qualquer outro. Flag opt-out.
CROSS_SCOPE_RECALL = os.getenv("AVA_MEMORY_CROSS_SCOPE", "1") != "0"

_SCOPE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def is_valid_scope(name: str) -> bool:
    """Slug de escopo válido: 1-64 chars [a-z0-9_-] (anti path-traversal —
    o slug vira diretório sob db/)."""
    return bool(name) and _SCOPE_RE.match(name) is not None


def scope_db_dir(scope: str) -> Path:
    """Diretório de dados do escopo: db/ (geral) ou db/<projeto>/."""
    if scope == GENERAL_SCOPE:
        return _DB_DIR
    if not is_valid_scope(scope):
        raise ValueError(f"Escopo inválido: {scope!r}")
    return _DB_DIR / scope


def persisted_scope_db_paths() -> dict[str, str]:
    """Scope → caminho do DB LT gravado em disco (geral + projetos).

    Um restart da memory fecha os escopos de projeto, mas os DBs continuam no
    disco. A agregação de estatísticas usa esta lista para não perder os
    rótulos de projetos que ainda não foram reabertos no processo.
    """
    paths: dict[str, str] = {}
    root = _DB_DIR / "ava_memory.db"
    if root.exists():
        paths[GENERAL_SCOPE] = str(root)
    try:
        for child in sorted(_DB_DIR.iterdir()):
            if not child.is_dir() or not is_valid_scope(child.name):
                continue
            db_path = child / "ava_memory.db"
            if db_path.exists():
                paths[child.name] = str(db_path)
    except OSError:
        pass
    return paths


@dataclass(frozen=True)
class ScopePaths:
    """Paths dos ARTEFATOS ESCOPADOS de um escopo. ST/tools/pessoas/dicionários
    são globais e ficam fora (usam as constantes de módulo)."""
    scope:               str
    db_dir:              str
    LT_DB_PATH:          str
    LT_FAISS_INDEX_PATH: str
    LT_FAISS_ID_MAP_PATH: str
    IF_DB_PATH:          str
    IF_FAISS_INDEX_PATH: str
    IF_FAISS_ID_MAP_PATH: str
    PLANS_DB_PATH:       str
    LANCE_DIR:           str
    ACTIVATION_LOG_PATH: str
    VS_DB_PATH:          str
    VS_FAISS_INDEX_PATH: str
    VS_FAISS_ID_MAP_PATH: str


def resolve_scope_paths(scope: str) -> ScopePaths:
    """Resolve os paths dos artefatos de conteúdo de um escopo. Para o escopo
    geral, devolve EXATAMENTE os paths das constantes de módulo (mesmos
    arquivos de sempre — zero migração)."""
    d = scope_db_dir(scope)
    return ScopePaths(
        scope=scope,
        db_dir=str(d),
        LT_DB_PATH=str(d / "ava_memory.db"),
        LT_FAISS_INDEX_PATH=str(d / "ava_memory.index"),
        LT_FAISS_ID_MAP_PATH=str(d / "ava_id_map.npy"),
        IF_DB_PATH=str(d / "ava_indexed_files.db"),
        IF_FAISS_INDEX_PATH=str(d / "ava_indexed_files.index"),
        IF_FAISS_ID_MAP_PATH=str(d / "ava_indexed_files_id_map.npy"),
        PLANS_DB_PATH=str(d / "ava_plans.db"),
        LANCE_DIR=str(d / "ava_lance"),
        ACTIVATION_LOG_PATH=str(d / "activation_log.jsonl"),
        VS_DB_PATH=str(d / "ava_kg_chunks.db"),
        VS_FAISS_INDEX_PATH=str(d / "ava_kg_vectors.index"),
        VS_FAISS_ID_MAP_PATH=str(d / "ava_kg_vectors_id_map.npy"),
    )


# ── Registro de índices de escopo (ids compostas estáveis) ────────────────────
# Cada escopo tem uma faixa própria de ids compostas: real_id + OFFSET*index.
# O geral usa index 1 (offset idêntico ao histórico: +10^12); cada projeto
# recebe um index >= 2 persistido em db/scope_ids.json. O índice precisa ser
# estável entre reinícios (ids ecoados por cards, clientes e pelo extrator não
# podem trocar de dono quando um projeto novo é criado).
_SCOPE_REGISTRY_PATH = _DB_DIR / "scope_ids.json"
_SCOPE_REGISTRY_LOCK = threading.Lock()
_SCOPE_REGISTRY_CACHE: dict[str, int] | None = None


def _load_scope_registry() -> dict[str, int]:
    global _SCOPE_REGISTRY_CACHE
    if _SCOPE_REGISTRY_CACHE is not None:
        return _SCOPE_REGISTRY_CACHE
    data: dict[str, int] = {}
    try:
        if _SCOPE_REGISTRY_PATH.exists():
            raw = json.loads(_SCOPE_REGISTRY_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for scope, index in raw.items():
                    scope = str(scope)
                    try:
                        index = int(index)
                    except (TypeError, ValueError):
                        continue
                    if scope != GENERAL_SCOPE and is_valid_scope(scope) and index >= 2:
                        data[scope] = index
    except Exception as e:
        logging.getLogger("ava.memory").warning(
            f"Registro de escopos ilegível ({_SCOPE_REGISTRY_PATH}): {e} — recriando"
        )
    _SCOPE_REGISTRY_CACHE = data
    return data


def _save_scope_registry(data: dict[str, int]) -> None:
    try:
        tmp = _SCOPE_REGISTRY_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, sort_keys=True, indent=2), encoding="utf-8")
        os.replace(tmp, _SCOPE_REGISTRY_PATH)
    except Exception as e:
        logging.getLogger("ava.memory").warning(f"Falha ao persistir registro de escopos: {e}")


def scope_index(scope: str) -> int:
    """Índice estável do escopo (geral = 1; projetos >= 2)."""
    if scope == GENERAL_SCOPE:
        return 1
    global _SCOPE_REGISTRY_CACHE
    with _SCOPE_REGISTRY_LOCK:
        data = _load_scope_registry()
        index = data.get(scope)
        if index is None:
            index = max(data.values(), default=1) + 1
            data[scope] = index
            _SCOPE_REGISTRY_CACHE = data
            _save_scope_registry(data)
        return index


def seed_scope_registry(scopes: list[str] | None = None) -> None:
    """Atribui índices a escopos conhecidos no boot (ordem estável), para um
    projeto antigo não receber faixa nova a cada reinício."""
    names = sorted({s for s in (scopes or []) if s and s != GENERAL_SCOPE and is_valid_scope(s)})
    for name in names:
        scope_index(name)


def decode_ref(ref_id: int) -> tuple[str | None, int]:
    """Decodifica uma id de resposta em (escopo dono, id real).

    Ids cruas (< GENERAL_ID_OFFSET) não carregam escopo — devolvem (None, id).
    Ids compostas resolvem o index: 1 = geral, >=2 = projeto do registro."""
    ref_id = int(ref_id)
    if ref_id < GENERAL_ID_OFFSET:
        return None, ref_id
    index = ref_id // GENERAL_ID_OFFSET
    real_id = ref_id - index * GENERAL_ID_OFFSET
    if index == 1:
        return GENERAL_SCOPE, real_id
    with _SCOPE_REGISTRY_LOCK:
        data = _load_scope_registry()
        for scope, idx in data.items():
            if idx == index:
                return scope, real_id
    return None, real_id


def scope_of_ref(ref_id: int) -> str | None:
    return decode_ref(ref_id)[0]


def is_general_ref(ref_id: int) -> bool:
    """True se `ref_id` é uma id COMPOSTA do escopo geral (offset histórico)."""
    return GENERAL_ID_OFFSET <= int(ref_id) < 2 * GENERAL_ID_OFFSET


def is_composite_ref(ref_id: int) -> bool:
    """True se a id carrega escopo (qualquer faixa composta)."""
    return int(ref_id) >= GENERAL_ID_OFFSET


def ref_real_id(ref_id: int) -> int:
    """Id real (dentro do DB dono) a partir de uma id composta ou crua."""
    return decode_ref(ref_id)[1]


def encode_ref(scope: str, real_id: int) -> int:
    """Id de referência p/ respostas da API: cada escopo não-primário ganha a
    sua faixa (real_id + OFFSET*index). O escopo da request sai cru; o chamador
    aplica o encode só nas views agregadas."""
    if not scope:
        return real_id
    return real_id + GENERAL_ID_OFFSET * scope_index(scope)


# ── Blocos de memória: nós do grafo com id NEGATIVO ───────────────────────────
# Memórias reais usam ids positivos; ids compostos do escopo geral usam
# +GENERAL_ID_OFFSET. Blocos usam -block_id: sem colisão com nenhum dos dois e
# trivial de detectar no PPR/expansão (basta id < 0).
def block_node_id(block_id: int) -> int:
    return -int(block_id)


def is_block_node(node_id: int) -> bool:
    return int(node_id) < 0


def block_real_id(node_id: int) -> int:
    return -int(node_id)


# ── NEW: Planos de execução híbridos (macro + modelo) ──────────────────────────
PLANS_DB_PATH           = str(_DB_DIR / "ava_plans.db")
PLANS_MAX_STEPS         = 50       # teto de passos por plano (validação Pydantic)
PLANS_MAX_ACTIONS_MODEL = 15       # default de ações de browser por step "modelo"

# Logger compartilhado por todos os módulos memory_*
# ── Configuração ───────────────────────────────────────────────────────────────

ONNX_SERVING_URL = "http://127.9.12.22:2002"

# ── Prefixos E5 (multilingual-e5-small/base/large e primos) ─────────────────
# Modelos da família E5 são treinados com prefixos textuais fixos — sem eles,
# o embedding de QUALQUER texto colapsa para uma região estreita do espaço,
# e cosine similarity entre frases sem nenhuma relação semântica sai
# artificialmente alta (~0.85-0.93), quebrando dedup e busca por igual.
# Ref.: model card intfloat/multilingual-e5-small.
# Se um dia trocar pra um modelo que não é da família E5, ajuste isso pra "".
EMBED_QUERY_PREFIX   = "query: "
EMBED_PASSAGE_PREFIX = "passage: "

# Todos os paths abaixo ficam em Modules/memory/db/ e são ancorados via _DB_DIR
# (funcionam com qualquer CWD; antes eram "./memory/db/…" e só batiam rodando
# com CWD=Modules/).

# Longo prazo
DB_PATH           = str(_DB_DIR / "ava_memory.db")
FAISS_INDEX_PATH  = str(_DB_DIR / "ava_memory.index")
FAISS_ID_MAP_PATH = str(_DB_DIR / "ava_id_map.npy")

# Curto prazo
ST_DB_PATH           = str(_DB_DIR / "ava_short_term.db")
ST_FAISS_INDEX_PATH  = str(_DB_DIR / "ava_short_term.index")
ST_FAISS_ID_MAP_PATH = str(_DB_DIR / "ava_short_term_id_map.npy")

# Knowledge (Vector Store / KG-RAG)
VS_DB_PATH           = str(_DB_DIR / "ava_kg_chunks.db")
VS_FAISS_INDEX_PATH  = str(_DB_DIR / "ava_kg_vectors.index")
VS_FAISS_ID_MAP_PATH = str(_DB_DIR / "ava_kg_vectors_id_map.npy")
VS_MIN_SCORE         = 0.70

# ── NEW: Indexed Files (local-scraping) ────────────────────────────────────────
IF_DB_PATH           = str(_DB_DIR / "ava_indexed_files.db")
IF_FAISS_INDEX_PATH  = str(_DB_DIR / "ava_indexed_files.index")
IF_FAISS_ID_MAP_PATH = str(_DB_DIR / "ava_indexed_files_id_map.npy")
IF_MIN_SCORE         = 0.75
IF_MAX_CONTENT_SIZE  = 500_000    # 500 KB — mesmo limite do local-scraping
IF_MAX_CHUNKS        = 2000       # máx chunks por arquivo
CHUNK_SIZE           = 500        # chars por chunk
CHUNK_OVERLAP        = 100        # chars de sobreposição entre chunks
IF_EMBED_BATCH_SIZE  = 64         # chunks por batch de embedding

# ── NEW: Dicionário Visual (módulo vision.py — "Tradução de Objetos") ─────────
# Armazena, por conceito visual, N embeddings de exemplo (DINOv3) + a
# descrição textual ("significado") do objeto. A descrição também é gravada
# na memória de longo prazo (mesma tabela `memories`), então ela é
# recuperável pela leitura normal (/read) igual a qualquer outra memória.
VD_DB_PATH           = str(_DB_DIR / "ava_visual_dict.db")
VD_FAISS_INDEX_PATH  = str(_DB_DIR / "ava_visual_dict.index")
VD_FAISS_ID_MAP_PATH = str(_DB_DIR / "ava_visual_dict_id_map.npy")
VD_EMBED_DIM         = 384     # DINOv3 ViT-S/16 (ajustar se trocar de encoder)
VD_MIN_SCORE         = 0.55    # similaridade mínima p/ considerar candidato válido
VD_TOP_K             = 5
VD_AMBIGUOUS_MARGIN  = 0.05    # se score#1 - score#2 < margem → resposta ambígua

# ── NEW: Dicionário de Rostos (módulo vision.py — reconhecimento facial) ──────
# Mesmo padrão do dicionário visual acima, só que pra pessoas: por pessoa,
# guarda N embeddings de exemplo (EdgeFace) — permite reconhecer o mesmo
# rosto em ângulos/luz diferentes. Fica em banco/índice separados porque a
# dimensão do embedding e os thresholds de similaridade de rosto costumam
# ser bem diferentes dos de objeto genérico (DINOv3).
FD_DB_PATH           = str(_DB_DIR / "ava_face_dict.db")
FD_FAISS_INDEX_PATH  = str(_DB_DIR / "ava_face_dict.index")
FD_FAISS_ID_MAP_PATH = str(_DB_DIR / "ava_face_dict_id_map.npy")
FD_EMBED_DIM         = 512     # EdgeFace — ajustar se a saída do seu .onnx for outra dim
FD_MIN_SCORE         = 0.42    # cosine similarity — modelos estilo ArcFace/EdgeFace costumam
                                # precisar de threshold mais baixo que embeddings genéricos
                                # (DINOv3 usa 0.55); CALIBRE em cima dos seus próprios exemplos
                                # antes de confiar nisso em produção
FD_TOP_K             = 3
FD_AMBIGUOUS_MARGIN  = 0.05

# ── NEW: Dicionário de Voz (embeddings de locutor — ex.: CAM++/3D-Speaker) ────
# Mesmo padrão do dicionário de rostos, só que pra identificação de locutor a
# partir de embeddings extraídos de áudio: por pessoa, guarda N embeddings de
# exemplo (um por frase falada registrada — permite reconhecer a mesma voz em
# condições/ângulos de captação diferentes). A descrição de quem é a pessoa é
# REPLICADA na memória de longo prazo (igual ao link_to_memory do dicionário
# visual), então ela é recuperável pela leitura normal (/read).
VO_DB_PATH           = str(_DB_DIR / "ava_voice_dict.db")
VO_FAISS_INDEX_PATH  = str(_DB_DIR / "ava_voice_dict.index")
VO_FAISS_ID_MAP_PATH = str(_DB_DIR / "ava_voice_dict_id_map.npy")
VO_EMBED_DIM         = 192     # CAM++ (3D-Speaker) — ajustar se a saída do seu .onnx for outra dim
VO_MIN_SCORE         = 0.45    # cosine similarity — CALIBRE em cima dos seus próprios exemplos
                                # antes de confiar nisso em produção (threshold de voz varia
                                # bastante com microfone, ruído e distância da boca)
VO_TOP_K             = 3
VO_AMBIGUOUS_MARGIN  = 0.05

# ── Unificação: Card de Pessoa (PeopleDB — Voice + Face) ──────────────────────
# Banco unificado de pessoas. Uma única tabela `people` guarda os metadados
# ricos do card (nome completo, descrição, gostos, religião, etc.), enquanto
# os embeddings de voz (tabela `voice_embeddings`) e de rosto (tabela
# `face_embeddings`) referenciam o mesmo person_id. Os índices vetoriais
# permanecem separados (FD_/VO_FAISS_INDEX_PATH) porque as dimensões dos
# embeddings de rosto (EdgeFace) e de voz (CAM++) são diferentes.
PD_DB_PATH           = str(_DB_DIR / "ava_people.db")

# ── NEW: Identidade da própria assistente (card singleton `identity`) ─────────
# O card da Alpha mora na MESMA PeopleDB (tabela `identity`, linha única) e é
# semeado no boot a partir da frase de identidade que o orchestrator usa como
# 1ª linha do system prompt (resource/persona.json) — os dois passam a evoluir
# independentes depois do seed (a persona continua fonte do prompt; o card é o
# que vive no grafo). Caminho e limite IDÊNTICOS aos do orchestrator.
PERSONA_FILE = Path(
    os.getenv("PERSONA_FILE")
    or _BASE_DIR.parent.parent / "resource" / "persona.json"
)
PERSONA_MAX = 2000

# ── NEW: LanceDB (substitui FAISS + .npy de id-map) ───────────────────────────
# Um único diretório LanceDB guarda os vetores de TODOS os stores (longo prazo,
# curto prazo, arquivos indexados, dicionários visual/rosto/voz, tools). Vetores
# de dimensões diferentes não cabem na mesma coluna FixedSizeList, então existe
# UMA tabela por dimensão (`vectors_384`, `vectors_512`, `vectors_192`…) e a
# coluna `memory_type` separa os stores dentro dela (filtro nativo, pré-filtro).
# Os caminhos FAISS_*_PATH / *_ID_MAP_PATH acima passam a ser usados SÓ para a
# migração automática one-shot dos índices antigos (ver MemoryIndex).
LANCE_DIR          = str(_DB_DIR / "ava_lance")
LANCE_TABLE_PREFIX = "vectors"

MT_LONG_TERM    = "long_term"
MT_SHORT_TERM   = "short_term"
MT_INDEXED_FILE = "indexed_file"
MT_VISUAL_DICT  = "visual_dict"
MT_FACE_DICT    = "face_dict"
MT_VOICE_DICT   = "voice_dict"
MT_TOOL         = "tool"
# Blocos de memória: nós que agrupam átomos e ocupam 1 slot no recall.
MT_MEMORY_BLOCK = "memory_block"

# ── NEW: retrieval de tools (RAG de tool selection) ───────────────────────────
# Recall é mais crítico que precisão aqui: uma tool que não aparece não pode ser
# chamada — por isso os thresholds são BEM mais permissivos que os do /read
# (READ_MIN_SCORE_STRICT = 0.85).
TOOLS_DB_PATH               = str(_DB_DIR / "ava_tools.db")
TOOLS_TOP_K                 = 8      # tools "primary" por seleção
TOOLS_MIN_SCORE             = 0.45   # cosine mínimo p/ uma tool entrar como primary
TOOLS_LOW_CONFIDENCE_SCORE  = 0.55   # top-1 abaixo disso → confiança baixa → rede mais larga
TOOLS_FALLBACK_TOP_K        = 12     # quantas tools devolver (sem threshold) se confiança baixa
TOOLS_MAX_RELATED           = 4      # tools extras trazidas só pelo grafo (co-uso/sequência)
TOOLS_MAX_EXAMPLES          = 10     # exemplos de query fornecidos no cadastro, por tool
TOOLS_MAX_LEARNED_EXAMPLES  = 20     # queries reais aprendidas via tools_record_usage, por tool
TOOLS_LEARN_DEDUP_SCORE     = 0.95   # query aprendida ≥ isso de outra já existente → não duplica
TOOLS_USAGE_MAX_SEQUENCE    = 12     # teto de tools por registro de uso (anti-O(n²))
TOOLS_MAX_PER_SERVER        = 4      # cota de slots por servidor MCP no top_k — servidor com
                                     # 24 tools não pode monopolizar o kNN contra um de 1
                                     # (a seleção final é por SERVIDOR, então 1 hit já
                                     # libera as 24; sem cota, o de 1 tool nunca entra)

# ── NEW: Tool Tips — dicas de execução gravadas PELO MODELO sobre as tools ─────
# Não são snippets (descrição curada — sistema removido): são notas de USO REAL
# ("falha com payload > 5MB", "chame X antes de Y") que o modelo grava via
# tool_tip_add (alpha-mcp) e que voltam no system prompt SÓ das tools carregadas
# na rodada. Cap firme + retratação pelo modelo (sem eviction silenciosa).
TOOLS_TIP_MAX_PER_TOOL      = 5      # dicas ativas por tool — excedente REJEITA a
                                     # nova com orientação de remoção (o modelo
                                     # cura; nada é apagado por trás dele)
TOOLS_TIP_MAX_CHARS         = 240    # teto de uma dica (1-2 frases imperativas)
TOOLS_TIP_DEDUP_EMBED       = 0.98   # cosine (e5, passage-side) ≥ isso → UPDATE da
                                     # dica existente (não cria). Calibração com o
                                     # modelo REAL (onnxManager, multilingual-e5-small):
                                     # 0.92 (plano original) FUNDIRIA dicas distintas —
                                     # "corte a query" vs "corte o payload" dá 0.975 e
                                     # "sempre vs nunca capture output" 0.957. Em 0.98 só
                                     # reescritas quase literais fundem (o bug real: 0.986);
                                     # "30s→300s"/"antes→depois" (0.984/0.988) também
                                     # fundem, mas aí é o modelo CORRIGINDO a própria dica
                                     # (update = comportamento desejado). Paráfrases
                                     # distantes (0.94-0.97) NÃO fundem de propósito:
                                     # duplicata é erro VISÍVEL e auto-curável (cap-rejeição
                                     # + tool_tip_remove); merge silencioso é destrutivo.

# ── NEW: Agent Skills (SKILL.md) — mesmo ToolsDB, namespace próprio ───────────
# Skills (playbooks SKILL.md, instaladas pelo CLI `skills`/skills.sh em
# .agents/skills/) compartilham a tabela de tools + índice vetorial com um
# PREFIXO no nome: o seletor de servidores MCP (/tools/select) EXCLUI o
# prefixo e o endpoint próprio (/agent-skills/select) FILTRA por ele — skills
# não competem por slots de servidores. Co-uso continua cruzando os dois
# mundos (arestas skill↔tool no mesmo grafo).
AGENT_SKILL_PREFIX      = "agentskill__"
SKILLS_TOP_K            = 3      # skills "primary" por seleção — mais que isso
                                 # vira ruído no system prompt
# 0.79 (26/10, medido ao vivo): o embed é multilingual (PT↔EN) e o piso de
# ruído é ALTO — queries irrelevantes ("previsão do tempo", "preço do dólar")
# devolvem 0.766-0.786 em QUALQUER skill, enquanto matches reais ficam em
# ≥0.807 (officecli p/ documento/planilha 0.807-0.819, slideshow p/ slide
# 0.861). Com o 0.40 antigo TODO mundo passava e o turno recebia hints de
# skills irrelevantes. Recalibrar se trocar o modelo de embed.
SKILLS_MIN_SCORE        = 0.79   # cosine mínimo p/ uma skill entrar como primary
SKILLS_FALLBACK_TOP_K   = 5      # teto em modo low-confidence (sem threshold)
SKILLS_FALLBACK_MIN_SCORE = 0.55 # piso aplicado também no modo low-confidence —
                                 # evita injetar skills irrelevantes quando o
                                 # top-1 já está abaixo do sinal de ruído
# Novos limites do lado do orchestrator (seleção + hint).
AGENT_SKILLS_MIN_SCORE  = 0.79   # espelho do SKILLS_MIN_SCORE (env AVA_SKILLS_MIN_SCORE)
AGENT_SKILLS_FALLBACK_MIN_OVERLAP = 0.20  # overlap mínimo no fallback lexical
AGENT_SKILLS_AUDIT_MIN_TURNS = 20  # turnos mínimos p/ listar skills nunca selecionadas

# ── NEW: busca por grafo nos dicionários (rosto/objeto/voz) ───────────────────
DICT_GRAPH_MAX_RELATED = 3

EMBED_DIM            = 384
READ_MIN_SCORE       = 0.83
# ── Thresholds recalibrados (ver diagnóstico) ────────────────────────────────
# multilingual-e5-small tem anisotropia alta: MEDIMOS cosine médio de ~0.78
# (chegando a ~0.86) entre frases SEM NENHUMA relação semântica (idiomas e
# domínios completamente diferentes). Os valores antigos (DEDUP=0.92,
# UPDATE=0.75) estavam dentro/abaixo desse piso de ruído — por isso qualquer
# fato novo batia como "possible_update"/"duplicate_semantic" contra
# qualquer fato antigo. Subimos os dois pra ficarem acima do piso medido, e
# a decisão final na faixa "parecido" passa a ser confirmada pelo reranker
# cross-encoder (RERANK_DUPLICATE_SCORE/RERANK_UPDATE_SCORE abaixo), que não
# sofre do mesmo problema de anisotropia — os thresholds de cosine aqui viram
# só um filtro de RECALL (candidatos a checar), não mais a decisão final.
DEDUP_THRESHOLD      = 0.95
TOP_K_READ           = 5
DECAY_HALF_LIFE_DAYS = 90
DECAY_JOB_INTERVAL_S = 3600

# ── Hebbian graph / PPR retrieval ──────────────────────────────────────────
# Grafo de co-ativação sobre as memórias de longo prazo, com recuperação por
# Personalized PageRank. NENHUM valor hardcodado na lógica abaixo — tudo é
# lido daqui pra poder ser tunado depois sem tocar no código.
EDGE_DECAY_HALF_LIFE_DAYS    = 90     # pode diferir de DECAY_HALF_LIFE_DAYS; começar igual
EDGE_PRUNE_THRESHOLD         = 0.05   # arestas abaixo desse peso são deletadas
EDGE_LEARNING_RATE           = 0.15   # lr do crescimento saturante hebbiano
EDGE_MIN_SCORE_TO_LINK       = 0.80   # ambas as memórias precisam disso p/ criar aresta NOVA
LTP_ACCESS_BOOST             = 0.05   # boost de confiança por leitura (saturante)
PPR_DAMPING                  = 0.85
PPR_MAX_ITER                 = 20
PPR_CONVERGENCE_EPS          = 1e-4
PPR_MIN_NEIGHBORS_PER_HOP    = 20     # teto de vizinhos por nó (SQLite barato)
PPR_MIN_ACTIVATION_REINFORCE = 0.05   # threshold de elegibilidade p/ reforço (Opção B)
PPR_SPREAD_WEIGHT            = 0.4    # peso do score PPR vs score direto do índice vetorial
MMR_LAMBDA                   = 0.7    # 1.0 = pura relevância, 0.0 = pura diversidade

# ── NEW: log de ativação p/ visualização em tempo real (live_activation_server.py) ──
ACTIVATION_LOG_PATH          = str(_DB_DIR / "activation_log.jsonl")
ACTIVATION_LOG_MAX_IDS       = 60     # não loga o rank inteiro se o subgrafo for gigante
HEBBIAN_LINK_MAX_IDS         = 12     # safeguard: teto de ids linkados por /read (anti-O(n²))

# ── NEW: expansão ADAPTATIVA do grafo (substitui os 2 hops fixos) ─────────────
# BFS priorizado por peso acumulado: sempre expande o nó de maior peso de
# caminho (produto dos pesos de aresta ao longo do melhor caminho até ele).
# Para quando (a) o número de nós carregados chega ao teto, ou (b) o melhor nó
# restante tem peso de caminho abaixo do mínimo.
PPR_EXPAND_MAX_NODES         = 200
PPR_EXPAND_MIN_PATH_WEIGHT   = 0.05

# ── NEW: MMR — fallback quando NÃO existe aresta entre dois candidatos ────────
# Nesse caso a "similaridade" passa a ser a cosine direta entre os embeddings
# (em vez de 0.0). Cosines de embeddings quaisquer raramente ficam perto de 0,
# então MMR_COSINE_FLOOR desconta esse piso: sim = max(0, (cos-floor)/(1-floor)).
# 0.0 = usa a cosine crua.
MMR_COSINE_FLOOR             = 0.0

# ── NEW: arestas tipadas/direcionadas ─────────────────────────────────────────
# Convenção de direção (memory_id_a → memory_id_b) nos tipos dirigidos:
#   temporal_precedence : a veio ANTES de b
#   updates             : a é a versão NOVA que substitui b
# Tipos simétricos guardam o par normalizado (min, max), como antes.
EDGE_CO_ACTIVATION = "co_activation"
EDGE_TEMPORAL      = "temporal_precedence"
EDGE_CONTRADICTS   = "contradicts"
EDGE_UPDATES       = "updates"
# Blocos: contains = bloco → membro; part_of = membro → bloco. Estruturais.
EDGE_CONTAINS      = "contains"
EDGE_PART_OF       = "part_of"
# Livros: ligações entre livros/trechos — sempre explícitas, nunca por
# co-ativação. cites é dirigido (a cita b); same_concept é simétrico.
EDGE_CITES         = "cites"
EDGE_SAME_CONCEPT  = "same_concept"
EDGE_TYPES          = (EDGE_CO_ACTIVATION, EDGE_TEMPORAL, EDGE_CONTRADICTS, EDGE_UPDATES,
                       EDGE_CONTAINS, EDGE_PART_OF, EDGE_CITES, EDGE_SAME_CONCEPT)
EDGE_DIRECTED_TYPES = frozenset({EDGE_TEMPORAL, EDGE_UPDATES, EDGE_CONTAINS, EDGE_PART_OF,
                                 EDGE_CITES})
# Fator aplicado ao peso da aresta ao PROPAGAR no PPR: (a→b, b→a).
#   contradicts: (0,0) — não propaga ativação por contradição (o MMR ainda a usa);
#   updates: de a memória ANTIGA pra NOVA propaga forte (1.0), da nova pra antiga quase nada.
EDGE_PPR_FACTORS = {
    EDGE_CO_ACTIVATION: (1.0, 1.0),
    EDGE_TEMPORAL:      (0.6, 0.3),
    EDGE_CONTRADICTS:   (0.0, 0.0),
    EDGE_UPDATES:       (0.1, 1.0),
    # Bloco → membro propaga forte; membro → bloco quase nada (evita o bloco
    # "engolir" a leitura a partir de um único átomo).
    EDGE_CONTAINS:      (1.0, 0.2),
    EDGE_PART_OF:       (0.2, 1.0),
    # Livros: citação propaga do citante ao citado; conceito compartilhado
    # propaga nos dois sentidos, mas menos que co-ativação.
    EDGE_CITES:         (0.8, 0.2),
    EDGE_SAME_CONCEPT:  (0.7, 0.7),
}
# Fator do peso da aresta como "similaridade" no MMR (redundância entre candidatos).
EDGE_MMR_FACTORS = {
    EDGE_CO_ACTIVATION: 1.0,
    EDGE_TEMPORAL:      0.3,
    EDGE_CONTRADICTS:   1.0,   # mesmo assunto, versões conflitantes → não mostrar as duas
    EDGE_UPDATES:       1.0,
    EDGE_CONTAINS:      0.0,   # bloco e membro não são redundantes no MMR
    EDGE_PART_OF:       0.0,
    EDGE_CITES:         0.3,
    EDGE_SAME_CONCEPT:  0.5,
}
# Arestas estruturais (correção/contradição/blocos) não sofrem decay nem poda por inatividade.
EDGE_TYPES_NO_DECAY    = frozenset({EDGE_CONTRADICTS, EDGE_UPDATES,
                                    EDGE_CONTAINS, EDGE_PART_OF,
                                    EDGE_CITES, EDGE_SAME_CONCEPT})
# Peso inicial de arestas criadas de forma EXPLÍCITA (link_to no /write) — o
# lr hebbiano (0.15) é fraco demais pra um vínculo declarado.
EDGE_EXPLICIT_LINK_WEIGHT = 0.8
EDGE_EXPLICIT_TYPES       = frozenset({EDGE_CONTRADICTS, EDGE_UPDATES,
                                    EDGE_CITES, EDGE_SAME_CONCEPT})

# ── Blocos de memória (agrupamento de átomos em 1 item de recall) ─────────────
# Flag ativa por padrão (opt-out AVA_MEMORY_BLOCKS=0), conforme regra do projeto.
MEMORY_BLOCKS_ENABLED        = os.getenv("AVA_MEMORY_BLOCKS", "1") != "0"
BLOCK_MIN_MEMBERS            = int(os.getenv("BLOCK_MIN_MEMBERS", "3"))
BLOCK_MIN_DENSITY            = float(os.getenv("BLOCK_MIN_DENSITY", "0.5"))
BLOCK_MIN_AVG_WEIGHT         = float(os.getenv("BLOCK_MIN_AVG_WEIGHT", "0.25"))
BLOCK_MIN_EVOCATIONS         = int(os.getenv("BLOCK_MIN_EVOCATIONS", "2"))
BLOCK_TOP_K                  = int(os.getenv("BLOCK_TOP_K", "4"))
BLOCK_MIN_SCORE              = float(os.getenv("BLOCK_MIN_SCORE", "0.78"))
BLOCK_SEED_WEIGHT            = float(os.getenv("BLOCK_SEED_WEIGHT", "0.9"))
BLOCK_EXPAND_MAX_MEMBERS     = int(os.getenv("BLOCK_EXPAND_MAX_MEMBERS", "3"))
BLOCK_EXPAND_MAX_CHARS       = int(os.getenv("BLOCK_EXPAND_MAX_CHARS", "1200"))
BLOCK_MEMBER_DECAY_FACTOR    = float(os.getenv("BLOCK_MEMBER_DECAY_FACTOR", "0.5"))
BLOCK_PRUNE_THRESHOLD        = float(os.getenv("BLOCK_PRUNE_THRESHOLD", "0.15"))
BLOCK_CONSOLIDATE_INTERVAL_S = int(os.getenv("BLOCK_CONSOLIDATE_INTERVAL_S", "900"))
BLOCK_PARENT_MIN_CHILDREN    = int(os.getenv("BLOCK_PARENT_MIN_CHILDREN", "3"))
BLOCK_PARENT_OVERLAP         = float(os.getenv("BLOCK_PARENT_OVERLAP", "0.3"))
BLOCK_GUIDE_MAX_CHARS        = int(os.getenv("BLOCK_GUIDE_MAX_CHARS", "1200"))
BLOCK_GUIDE_MAX_BULLETS      = int(os.getenv("BLOCK_GUIDE_MAX_BULLETS", "6"))
BLOCK_GUIDE_INJECT_MIN_LEVEL = int(os.getenv("BLOCK_GUIDE_INJECT_MIN_LEVEL", "2"))
BLOCK_CONSOLIDATE_MAX_CANDIDATES = int(os.getenv("BLOCK_CONSOLIDATE_MAX_CANDIDATES", "8"))
BLOCK_EPISODE_GAP_S          = float(os.getenv("BLOCK_EPISODE_GAP_S", "21600"))

# ── Episódios (memória autobiográfica por turno) ──────────────────────────────
# Um episódio é o resumo de UM turno (pergunta + resposta + ferramentas úteis).
# É gravado SEMPRE e recuperado por recall no modo conversacional. Blocos
# kind=episode consolidam arcos de vários episódios.
EPISODES_ENABLED             = os.getenv("AVA_EPISODES", "1") != "0"
EPISODE_TOP_K                = int(os.getenv("EPISODE_TOP_K", "4"))
EPISODE_MIN_SCORE            = float(os.getenv("EPISODE_MIN_SCORE", "0.35"))
EPISODE_MAX_CHARS            = int(os.getenv("EPISODE_MAX_CHARS", "1200"))
EPISODE_MAX_SUMMARY_CHARS    = int(os.getenv("EPISODE_MAX_SUMMARY_CHARS", "900"))
EPISODE_MAX_TOOL_RESULTS     = int(os.getenv("EPISODE_MAX_TOOL_RESULTS", "4"))
EPISODE_RECENT_TURNS_BOOST   = int(os.getenv("EPISODE_RECENT_TURNS_BOOST", "3"))

# ── Livros (leitura da Alpha: ingestão, leitura manual e grafo) ───────────────
# Um livro importado vira átomos LT (source='book') ligados por arestas
# estruturais sem decay (contains/part_of/temporal_precedence). Indexar não é
# ler: chunk recém-importado nasce com confidence baixa; leitura deliberada
# (tools book_read*) reforça via BOOK_READ_BOOST, maior que o boost de recall.
BOOKS_ENABLED                = os.getenv("AVA_BOOKS", "1") != "0"
BOOK_CHUNK_CONFIDENCE        = float(os.getenv("BOOK_CHUNK_CONFIDENCE", "0.3"))
BOOK_STRUCT_CONFIDENCE       = float(os.getenv("BOOK_STRUCT_CONFIDENCE", "1.0"))
BOOK_CHUNK_TTL_DAYS          = float(os.getenv("BOOK_CHUNK_TTL_DAYS", "365"))
BOOK_READ_BOOST              = float(os.getenv("BOOK_READ_BOOST", "0.25"))
BOOK_MAX_CONTENT_SIZE        = int(os.getenv("BOOK_MAX_CONTENT_SIZE", "5000000"))
BOOK_DECAY_HALF_LIFE_DAYS    = float(os.getenv("BOOK_DECAY_HALF_LIFE_DAYS", "365"))
BOOK_CONFIDENCE_FLOOR        = float(os.getenv("BOOK_CONFIDENCE_FLOOR", "0.01"))
BOOK_EDGE_FLOOR              = float(os.getenv("BOOK_EDGE_FLOOR", "0.01"))
BOOK_RECALL_WEIGHT           = float(os.getenv("BOOK_RECALL_WEIGHT", "0.15"))
BOOK_HEBBIAN_MAX_IDS         = int(os.getenv("BOOK_HEBBIAN_MAX_IDS", "4"))
BOOK_MAX_CHUNKS              = int(os.getenv("BOOK_MAX_CHUNKS", "20000"))

# ── Contexto de trabalho (modo conversacional × execução) ──────────────────────
# O modo é escolhido pelo usuário na WebUI (Shift+Tab ou clique no composer).
# "conversational" = janela ST + episódios + fatos + task state.
# "execution"      = histórico completo durável (comportamento antigo).
CONTEXT_MODE_DEFAULT         = os.getenv("AVA_CONTEXT_MODE", "conversational").strip().lower()
ST_WINDOW_TURNS              = int(os.getenv("AVA_ST_WINDOW_TURNS", "6"))
ST_WINDOW_MAX_TOKENS         = int(os.getenv("AVA_ST_WINDOW_MAX_TOKENS", "12000"))
ST_KEEP_PRIOR_TOOLS          = os.getenv("AVA_ST_KEEP_PRIOR_TOOLS", "0") != "0"
TASK_STATE_ENABLED           = os.getenv("AVA_TASK_STATE", "1") != "0"
TASK_STATE_MAX_CHARS         = int(os.getenv("TASK_STATE_MAX_CHARS", "1200"))
MT_EPISODE                   = "memory_episode"

# ── Triagem de memória (Fase 1: instrumentação do extrator) ──────────────────
# Flags opt-out: ligadas por padrão (regra do projeto). O log é best-effort e
# nunca altera a decisão de escrita do extrator — ele só registra o que foi
# proposto, o que o pipeline aplicou e o que ficou sem julgamento (suprimido).
MEMORY_TRIAGE_LOG            = os.getenv("AVA_MEMORY_TRIAGE_LOG", "1") != "0"
MEMORY_TRIAGE_LOG_TEXT       = os.getenv("AVA_MEMORY_TRIAGE_LOG_TEXT", "1") != "0"
MEMORY_TRIAGE_PROBE          = os.getenv("AVA_MEMORY_TRIAGE_PROBE", "1") != "0"
MEMORY_TRIAGE_PROBE_RATE     = float(os.getenv("AVA_MEMORY_TRIAGE_PROBE_RATE", "0.08"))
MEMORY_TRIAGE_PROBE_MAX      = int(os.getenv("AVA_MEMORY_TRIAGE_PROBE_MAX", "3"))
MEMORY_TRIAGE_PU             = os.getenv("AVA_MEMORY_TRIAGE_PU", "1") != "0"
MEMORY_TRIAGE_RENDER_LABELS  = os.getenv("AVA_MEMORY_TRIAGE_RENDER_LABELS", "1") != "0"
MEMORY_TRIAGE_RETENTION_DAYS = int(os.getenv("AVA_MEMORY_TRIAGE_RETENTION_DAYS", "90"))
MEMORY_TRIAGE_SHADOW         = os.getenv("AVA_MEMORY_TRIAGE_SHADOW", "1") != "0"
# Alvo de "dataset em tamanho adequado" para a Fase 2 (LightGBM/MLP): a few
# thousand rótulos. A WebUI lê este número em /triage/stats para a barra.
MEMORY_TRIAGE_TARGET_SAMPLES = max(1, int(os.getenv("AVA_MEMORY_TRIAGE_TARGET_SAMPLES", "2000")))
# Gates do plano do extrator v1 (docs/memory_extractor_v1.md §5): a barra da
# WebUI usa o MINIMO entre estas dimensoes (segmentos rotulados, DISCARD,
# MERGE com alvo, gold) -- o gargalo e a classe rara, nao a contagem bruta.
MEMORY_TRIAGE_TARGET_SEGMENTS      = max(1, int(os.getenv("AVA_MEMORY_TRIAGE_TARGET_SEGMENTS", "2500")))
MEMORY_TRIAGE_TARGET_DISCARD       = max(1, int(os.getenv("AVA_MEMORY_TRIAGE_TARGET_DISCARD", "150")))
MEMORY_TRIAGE_TARGET_MERGE         = max(1, int(os.getenv("AVA_MEMORY_TRIAGE_TARGET_MERGE", "400")))
MEMORY_TRIAGE_TARGET_GOLD_SEGMENTS = max(1, int(os.getenv("AVA_MEMORY_TRIAGE_TARGET_GOLD_SEGMENTS", "200")))
MEMORY_TRIAGE_PROMPT_VERSION = os.getenv("AVA_MEMORY_TRIAGE_PROMPT_VERSION", "v1")
MEMORY_TRIAGE_SCHEMA_VERSION = os.getenv("AVA_MEMORY_TRIAGE_SCHEMA_VERSION", "v1")
MEMORY_TRIAGE_MAX_TEXT_CHARS = int(os.getenv("AVA_MEMORY_TRIAGE_MAX_TEXT_CHARS", "0"))
# Fontes adicionais do dataset (§4/§5.2). Todas opt-out.
MEMORY_TRIAGE_GATE            = os.getenv("AVA_MEMORY_TRIAGE_GATE", "1") != "0"
MEMORY_TRIAGE_GATE_WEIGHT     = float(os.getenv("AVA_MEMORY_TRIAGE_GATE_WEIGHT", "0.6"))
MEMORY_TRIAGE_SEGMENT_PROBE   = os.getenv("AVA_MEMORY_TRIAGE_SEGMENT_PROBE", "1") != "0"
MEMORY_TRIAGE_SEGMENT_MIN_CHARS = int(os.getenv("AVA_MEMORY_TRIAGE_SEGMENT_MIN_CHARS", "20"))
MEMORY_TRIAGE_CONTRASTIVE     = os.getenv("AVA_MEMORY_TRIAGE_CONTRASTIVE", "1") != "0"
MEMORY_TRIAGE_SYNTHETIC       = os.getenv("AVA_MEMORY_TRIAGE_SYNTHETIC", "1") != "0"
MEMORY_TRIAGE_SYNTHETIC_RATE  = float(os.getenv("AVA_MEMORY_TRIAGE_SYNTHETIC_RATE", "0.05"))
MEMORY_TRIAGE_SYNTHETIC_MAX   = int(os.getenv("AVA_MEMORY_TRIAGE_SYNTHETIC_MAX", "2"))
MEMORY_TRIAGE_THINKING        = os.getenv("AVA_MEMORY_TRIAGE_THINKING", "1") != "0"
MEMORY_TRIAGE_PAIR_TOP_K      = max(1, int(os.getenv("AVA_MEMORY_TRIAGE_PAIR_TOP_K", "5")))
MEMORY_TRIAGE_GOLD_TARGET     = max(1, int(os.getenv("AVA_MEMORY_TRIAGE_GOLD_TARGET", "200")))

# ── Auto-link na ESCRITA (grafo Hebbiano) ─────────────────────────────────────
# Antes, arestas entre memórias só nasciam de co-ativação em LEITURAS (Step 4)
# ou de link_to explícito (que ninguém enviava) — uma memória gravada ficava
# isolada no grafo até que alguém pedisse as duas juntas. Agora cada memória LT
# recém-gravada é ligada aos seus vizinhos semânticos JÁ EXISTENTES.
#
# ── CALIBRAÇÃO (medida real do multilingual-e5-small neste deployment) ───────
#   * norma dos vetores: 1.0 (ok) — anisotropia extrema: pares COMPLETAMENTE
#     sem relação (idiomas/domínios distintos) saem com cosine MÉDIO 0.78
#     (min 0.71, max 0.86). O cross-encoder ms-marco, em contraste, é
#     discriminativo: ~0.000 p/ não-relacionados (visto em produção),
#     >=0.55 faixa update, >=0.90 duplicata.
#   * CONCLUSÃO: o cosine do bi-encoder NÃO separa relacionado de não-
#     relacionado — serve só como pré-filtro barato do custo do rerank. QUEM
#     DECIDE é o cross-encoder (AUTO_LINK_MIN_CROSS).
# Todos os valores são env-tunable p/ recalibração sem tocar código.
AUTO_LINK_ENABLED        = os.getenv("AUTO_LINK_ENABLED", "1") == "1"
AUTO_LINK_TOP_K          = int(os.getenv("AUTO_LINK_TOP_K", "5"))
AUTO_LINK_MIN_COSINE     = float(os.getenv("AUTO_LINK_MIN_COSINE", "0.80"))
                                  # só p/ podar candidatos do rerank: pouco acima
                                  # do piso de ruído medido (0.71-0.78)
AUTO_LINK_MIN_CROSS      = float(os.getenv("AUTO_LINK_MIN_CROSS", "0.25"))
                                  # GATE REAL: >> ruído do cross (~0.000 medido),
                                  # << faixa update (0.55) — banda "tópico
                                  # relacionado, não-paráfrase"
AUTO_LINK_INITIAL_WEIGHT = float(os.getenv("AUTO_LINK_INITIAL_WEIGHT", "0.5"))
AUTO_LINK_MAX_EDGES      = int(os.getenv("AUTO_LINK_MAX_EDGES", "3"))
                                  # teto de arestas criadas por escrita (anti-hub)

# ── NEW (solução 2): faixa de similaridade "provável correção" ────────────────
# Entre UPDATE_SIM_THRESHOLD e DEDUP_THRESHOLD, um texto novo não é nem uma
# duplicata clara (>= DEDUP_THRESHOLD, rejeitada) nem algo totalmente
# diferente (< UPDATE_SIM_THRESHOLD, vira memória nova). Nessa faixa, o
# write é recusado com reason="possible_update:<score>" e a memória mais
# próxima (candidate_id/candidate_text/candidate_score) volta na resposta
# — cabe a quem chamou (o extrator LLM) decidir se reenvia o /write com
# action="update" e memory_id=candidate_id, ou se era mesmo um fato novo.
UPDATE_SIM_THRESHOLD = 0.87

# ── NEW: confirmação por reranker cross-encoder ───────────────────────────────
# Bi-encoder (embedding + cosine) é só triagem/recall aqui — decide se existe
# um candidato "parecido o bastante pra vale a pena checar", não se É de fato
# duplicata/atualização. Quem decide isso é o cross-encoder (ms-marco-MiniLM
# via /v1/score), que compara os dois textos diretamente e não tem o mesmo
# problema de anisotropia do espaço de embeddings. Scores do /v1/score são
# sigmoid-normalizados em [0, 1] (ver onnx_client.RerankerClient.score).
RERANK_DUPLICATE_SCORE = 0.90   # cross-encoder >= isso → duplicate_semantic
RERANK_UPDATE_SCORE     = 0.55   # cross-encoder >= isso (e < duplicate) → possible_update
# abaixo de RERANK_UPDATE_SCORE → o bi-encoder deu falso positivo (anisotropia/
# domínio compartilhado); grava como fato novo mesmo assim.

ST_TTL_HOURS          = 24.0
ST_CLEANUP_INTERVAL_S = 1800

# ── SESSÕES REMOVIDAS: dedup do /write-short-term com JANELA TEMPORAL ──────
# ST é global (o histórico sobrevive à troca de sessão), então o dedup global
# puro passou a recusar turnos NOVOS cujo par cru parece com um turno ANTIGO
# de outra sessão (ex.: mesma mensagem reenviada ~50 min depois → 0.960 de
# similaridade: o texto do user idêntico domina a média mesmo com a resposta
# completamente diferente). Recusar nesse caso DESTRÓI o conteúdo mais
# recente do histórico (bug 27/10: 'pode gerar' foi respondido sobre a
# janela VELHA — currículo/WhatsApp da noite anterior — porque o par novo
# nunca entrou). Só faz sentido recusar duplicata RECENTE: a corrida com o
# resumo episódico da extração (grava no mesmo st_index segundos antes),
# o retry do _save_turn e o reenvio imediato. Duplicata contra grupo velho
# (> janela) grava normal.
ST_DEDUP_WINDOW_S     = 600.0

# ── Otimização de tokens (reduzir payload enviado ao LLM) ─────────────────────
# Evita erros 413 Payload Too Large no Groq quando o /read é chamado múltiplas
# vezes pelo pipeline CoT → LLM (5 passos × N entradas × ~1KB cada).
#
# Estratégia em 3 camadas:
#   1. Thresholds mais seletivos para o /read (combinação de 4 fontes)
#   2. Teto de caracteres por entrada individual (trunca preservando palavra)
#   3. Teto global de caracteres no resultado final (corta entradas de menor score)
READ_TOP_K_FINAL        = 3        # era TOP_K_READ (5) — menos entradas no /read
READ_TOTAL_MAX_CHARS    = 2400     # teto global de chars retornados pelo /read
READ_LT_MAX_CHARS       = 600      # teto por entrada de memória de longo prazo
READ_ST_MAX_CHARS       = 350      # teto menor para curto prazo (texto denso)
READ_VS_MAX_CHARS       = 500      # teto para chunks de conhecimento (KG-RAG)
READ_IF_MAX_CHARS       = 500      # teto para chunks de arquivos indexados
READ_MIN_SCORE_STRICT   = 0.85     # mais seletivo que READ_MIN_SCORE (0.83)
IF_MIN_SCORE_READ       = 0.82     # threshold p/ /read (era min(0.83,0.75)=0.75)
                                   # corrige bug que retornava chunks demais de IF

# ── Rerank do /read com o cross-encoder (precisão do top-k final) ─────────────
# O ranking do /read é bi-encoder (cosine) + PPR + MMR — o cross-encoder
# (ms-marco-MiniLM, já carregado p/ dedup) só era usado na ESCRITA. Aqui ele
# reordena os candidatos "primary" (LT/ST/VS/IF) contra a query real ANTES do
# corte final: cosine de bi-encoder é rápido mas anisotrópico (ordenação
# imperfeita); o cross-encoder compara query×texto diretamente. Sendo apenas
# ~12 candidatos, o custo é 1 chamada /v1/score (~20-50ms). O score final é
# uma mistura (cross-encoder decide bem relevância; cosine preserva o sinal
# de "quão próximo do vetor gravado" e mantém a escala dos thresholds).
READ_RERANK_ENABLED       = True
READ_RERANK_TOP_N         = 8     # nº de candidatos primary a reranquear (Plano 3 / T6: 12→8, ~33% menos custo de cross-encoder)
READ_RERANK_CROSS_WEIGHT  = 0.65  # peso do cross-encoder no score final
READ_RERANK_COSINE_WEIGHT = 0.35  # peso do cosine original no score final

# ── Overrides por request (chamadores podem pedir recall mais rico) ───────────
# ReadRequest.top_k_final / ReadRequest.total_max_chars permitem que o caller
# (ex.: recall de chat) peça mais que o default conservador acima. Os teto
# abaixo evitam que um override descontrolado afogue o prompt.
READ_TOP_K_FINAL_MAX      = 12
READ_TOTAL_MAX_CHARS_MAX  = 12000

# ── Parâmetros de busca contextual ─────────────────────────────────────────────
QUERY_SHORT_WORDS     = 6
QUERY_AMBIGUOUS_RATIO = 0.55
CONTEXT_MAX_CHARS     = 1200
CONTEXT_TURNS_FETCH   = 6
DUAL_CONTEXT_WEIGHT   = 0.35

# ── NEW: Decomposição de query composta (busca por segmento, sem LLM) ─────────
# Quando a query tem vários "sub-pedidos" numa frase só (ex.: "quero fazer X
# usando Y para conseguir Z"), embedar a frase inteira dilui a atenção
# semântica e nenhum sub-tópico fica bem representado no vetor final. Em vez
# de pedir a um LLM para gerar sub-queries, a query é quebrada por regras
# heurísticas (pontuação, vírgula, gerúndio, "para <verbo>") e cada pedaço é
# embedado/buscado separadamente — puro cosine similarity, sem custo de LLM.
SEGMENT_TRIGGER_WORDS = 12   # frases com até isso não valem a pena segmentar
SEGMENT_MIN_WORDS     = 3    # fragmento menor que isso é remendado no vizinho
SEGMENT_MAX_COUNT     = 4    # teto de segmentos por query (custo de embed/batch)

# ── /read_st — leitura crua do short-term (sem busca semântica) ───────────────
# Usada pelo LLM para montar o histórico recente da conversa como contexto,
# sem passar pelo pipeline de embeddings/scoring do /read.
ST_READ_DEFAULT_PAIRS = 10

_STOP_WORDS: frozenset[str] = frozenset({
    "o","a","os","as","um","uma","uns","umas","de","do","da","dos","das",
    "em","no","na","nos","nas","por","para","com","que","se","é","são",
    "foi","isso","esse","essa","eu","tu","ele","ela","nós","vocês","eles",
    "elas","me","te","nos","como","mas","mais","já","não","sim","tem",
    "ter","ser","fazer","ir","vou","vai","aqui","lá","também","então",
    "quando","onde","porque","qual","quais",
    "the","a","an","is","are","was","were","be","been","being","have",
    "has","had","do","does","did","will","would","could","should","may",
    "might","shall","can","to","of","in","on","at","by","for","with",
    "about","this","that","it","he","she","we","they","i","you","and",
    "or","but","so","if","my","your","his","her","our","their","what",
    "how","when","where","why","which","who","then","there","here","also",
})

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] [Memory] %(message)s")
log = logging.getLogger("ava.memory")

# Intervalo do job de manutenção periódica dos índices (ver index_flush_job).
# No LanceDB cada add() já é durável; o "flush" passou a ser a COMPACTAÇÃO dos
# fragmentos pequenos que os adds unitários geram (table.optimize()).
# NEW (Plano 3 / T9): 60→300 — writes são esparços (bursts de adds unitários,
# dias sem escrita) e cada add é durável de qualquer forma; otimizar 5× menos
# vezes só atrasa a compactação, não a durabilidade.
INDEX_FLUSH_INTERVAL_S = 300

# ── NEW (Plano 3 / T1): índice ANN (IVF-PQ) no LanceDB ────────────────────────
# Sem índice, table.search() é brute-force (scan completo) — com milhares de
# vetores isso vira o gargalo do recall. O índice IVF-PQ só compensa acima de
# um mínimo de linhas (abaixo disso o scan é mais rápido e o PQ degrada
# recall de qualidade). num_sub_vectors deve DIVIDIR EMBED_DIM: 384/48 = 8
# dims por sub-vetor (compressão 1536B → 48B por vetor).
IVF_MIN_ROWS        = 1000  # abaixo disso: scan bruto (guard anti-degradação)
IVF_NUM_SUB_VECTORS = 48    # 384 / 48 → 8 dims por sub-vetor (PQ de 48B)
IVF_WAIT_TIMEOUT_S  = 30    # create_index: timeout p/ NÃO bloquear o flush

# ── NEW (Plano 3 / T3): LRU cache de embeddings do LADO QUERY ─────────────────
# Queries repetidas/segmentadas reusam o embedding (elimina round-trip HTTP →
# onnxManager). SÓ o lado query — passagens mudam/multiplicam e não devem
# ocupar cache. Chave: texto normalizado (o modelo é fixo por instância).
QUERY_EMBED_CACHE_TTL_S       = 3600  # 1h
QUERY_EMBED_CACHE_MAX_ENTRIES = 512

# ── NEW (Plano 3 / T5): cache LRU de vetores armazenados, por id ──────────────
# O MMR (inibição lateral) busca os vetores dos ids "related" (PPR) a CADA
# recall — 1 query LanceDB extra. Vetores são imutáveis (só removidos junto
# com a memória), então um cache por id é seguro: invalidamos em remove_ids
# e reset. 384 dims float32 = 1.5KB/vetor → 4096 entradas ≈ 6MB.
VECTOR_CACHE_MAX_ENTRIES = 4096


__all__ = [
    'ACTIVATION_LOG_MAX_IDS',
    'ACTIVATION_LOG_PATH',
    'BOOKS_ENABLED',
    'BOOK_CHUNK_CONFIDENCE',
    'BOOK_STRUCT_CONFIDENCE',
    'BOOK_CHUNK_TTL_DAYS',
    'BOOK_READ_BOOST',
    'BOOK_MAX_CONTENT_SIZE',
    'BOOK_MAX_CHUNKS',
    'BOOK_DECAY_HALF_LIFE_DAYS',
    'BOOK_CONFIDENCE_FLOOR',
    'BOOK_EDGE_FLOOR',
    'BOOK_RECALL_WEIGHT',
    'BOOK_HEBBIAN_MAX_IDS',
    'CHUNK_OVERLAP',
    'CHUNK_SIZE',
    'CONTEXT_MAX_CHARS',
    'CONTEXT_TURNS_FETCH',
    'DB_PATH',
    'DECAY_HALF_LIFE_DAYS',
    'DECAY_JOB_INTERVAL_S',
    'DEDUP_THRESHOLD',
    'DICT_GRAPH_MAX_RELATED',
    'DUAL_CONTEXT_WEIGHT',
    'EDGE_CONTRADICTS',
    'EDGE_CO_ACTIVATION',
    'EDGE_CONTAINS',
    'EDGE_PART_OF',
    'EDGE_DECAY_HALF_LIFE_DAYS',
    'EDGE_DIRECTED_TYPES',
    'EDGE_EXPLICIT_LINK_WEIGHT',
    'EDGE_EXPLICIT_TYPES',
    'EDGE_LEARNING_RATE',
    'EDGE_MIN_SCORE_TO_LINK',
    'EDGE_MMR_FACTORS',
    'EDGE_PPR_FACTORS',
    'EDGE_PRUNE_THRESHOLD',
    'EDGE_TEMPORAL',
    'EDGE_TYPES',
    'EDGE_TYPES_NO_DECAY',
    'AUTO_LINK_ENABLED',
    'AUTO_LINK_TOP_K',
    'AUTO_LINK_MIN_COSINE',
    'AUTO_LINK_MIN_CROSS',
    'AUTO_LINK_INITIAL_WEIGHT',
    'AUTO_LINK_MAX_EDGES',
    'EDGE_UPDATES',
    'EMBED_DIM',
    'EMBED_PASSAGE_PREFIX',
    'EMBED_QUERY_PREFIX',
    'FAISS_ID_MAP_PATH',
    'FAISS_INDEX_PATH',
    'FD_AMBIGUOUS_MARGIN',
    'FD_DB_PATH',
    'FD_EMBED_DIM',
    'FD_FAISS_ID_MAP_PATH',
    'FD_FAISS_INDEX_PATH',
    'FD_MIN_SCORE',
    'FD_TOP_K',
    'CROSS_SCOPE_RECALL',
    'GENERAL_ID_OFFSET',
    'GENERAL_SCOPE',
    'decode_ref',
    'is_composite_ref',
    'scope_index',
    'scope_of_ref',
    'seed_scope_registry',
    'HEBBIAN_LINK_MAX_IDS',
    'IF_DB_PATH',
    'IF_EMBED_BATCH_SIZE',
    'IF_FAISS_ID_MAP_PATH',
    'IF_FAISS_INDEX_PATH',
    'IF_MAX_CHUNKS',
    'IF_MAX_CONTENT_SIZE',
    'IF_MIN_SCORE',
    'IF_MIN_SCORE_READ',
    'INDEX_FLUSH_INTERVAL_S',
    'IVF_MIN_ROWS',
    'IVF_NUM_SUB_VECTORS',
    'IVF_WAIT_TIMEOUT_S',
    'LANCE_DIR',
    'LANCE_TABLE_PREFIX',
    'LTP_ACCESS_BOOST',
    'MMR_COSINE_FLOOR',
    'MMR_LAMBDA',
    'MT_FACE_DICT',
    'MT_INDEXED_FILE',
    'MT_LONG_TERM',
    'MT_MEMORY_BLOCK',
    'MT_SHORT_TERM',
    'MT_TOOL',
    'MT_VISUAL_DICT',
    'MT_VOICE_DICT',
    'ONNX_SERVING_URL',
    'PPR_CONVERGENCE_EPS',
    'PPR_DAMPING',
    'PPR_EXPAND_MAX_NODES',
    'PPR_EXPAND_MIN_PATH_WEIGHT',
    'PPR_MAX_ITER',
    'PPR_MIN_ACTIVATION_REINFORCE',
    'PPR_MIN_NEIGHBORS_PER_HOP',
    'PPR_SPREAD_WEIGHT',
    'QUERY_AMBIGUOUS_RATIO',
    'QUERY_EMBED_CACHE_MAX_ENTRIES',
    'QUERY_EMBED_CACHE_TTL_S',
    'QUERY_SHORT_WORDS',
    'READ_IF_MAX_CHARS',
    'READ_LT_MAX_CHARS',
    'READ_MIN_SCORE',
    'READ_MIN_SCORE_STRICT',
    'READ_RERANK_ENABLED',
    'READ_RERANK_TOP_N',
    'READ_RERANK_CROSS_WEIGHT',
    'READ_RERANK_COSINE_WEIGHT',
    'READ_TOP_K_FINAL_MAX',
    'READ_TOTAL_MAX_CHARS_MAX',
    'READ_ST_MAX_CHARS',
    'READ_TOP_K_FINAL',
    'READ_TOTAL_MAX_CHARS',
    'READ_VS_MAX_CHARS',
    'RERANK_DUPLICATE_SCORE',
    'RERANK_UPDATE_SCORE',
    'SEGMENT_MAX_COUNT',
    'SEGMENT_MIN_WORDS',
    'SEGMENT_TRIGGER_WORDS',
    'ST_CLEANUP_INTERVAL_S',
    'ST_DB_PATH',
    'ST_DEDUP_WINDOW_S',
    'ST_FAISS_ID_MAP_PATH',
    'ST_FAISS_INDEX_PATH',
    'ST_READ_DEFAULT_PAIRS',
    'ST_TTL_HOURS',
    'TOOLS_DB_PATH',
    'TOOLS_FALLBACK_TOP_K',
    'TOOLS_LEARN_DEDUP_SCORE',
    'TOOLS_LOW_CONFIDENCE_SCORE',
    'TOOLS_MAX_EXAMPLES',
    'TOOLS_MAX_LEARNED_EXAMPLES',
    'TOOLS_MAX_RELATED',
    'TOOLS_MIN_SCORE',
    'TOOLS_TIP_DEDUP_EMBED',
    'TOOLS_TIP_MAX_CHARS',
    'TOOLS_TIP_MAX_PER_TOOL',
    'TOOLS_TOP_K',
    'TOOLS_USAGE_MAX_SEQUENCE',
    'TOP_K_READ',
    'PLANS_DB_PATH',
    'PLANS_MAX_STEPS',
    'PLANS_MAX_ACTIONS_MODEL',
    'UPDATE_SIM_THRESHOLD',
    'VD_AMBIGUOUS_MARGIN',
    'VD_DB_PATH',
    'VD_EMBED_DIM',
    'VD_FAISS_ID_MAP_PATH',
    'VD_FAISS_INDEX_PATH',
    'VD_MIN_SCORE',
    'VD_TOP_K',
    'VO_AMBIGUOUS_MARGIN',
    'VO_DB_PATH',
    'VO_EMBED_DIM',
    'VO_FAISS_ID_MAP_PATH',
    'VO_FAISS_INDEX_PATH',
    'VO_MIN_SCORE',
    'VO_TOP_K',
    'VECTOR_CACHE_MAX_ENTRIES',
    'VS_DB_PATH',
    'VS_FAISS_ID_MAP_PATH',
    'VS_FAISS_INDEX_PATH',
    'VS_MIN_SCORE',
    'MEMORY_BLOCKS_ENABLED',
    'BLOCK_MIN_MEMBERS',
    'BLOCK_MIN_DENSITY',
    'BLOCK_MIN_AVG_WEIGHT',
    'BLOCK_MIN_EVOCATIONS',
    'BLOCK_TOP_K',
    'BLOCK_MIN_SCORE',
    'BLOCK_SEED_WEIGHT',
    'BLOCK_EXPAND_MAX_MEMBERS',
    'BLOCK_EXPAND_MAX_CHARS',
    'BLOCK_MEMBER_DECAY_FACTOR',
    'BLOCK_PRUNE_THRESHOLD',
    'BLOCK_CONSOLIDATE_INTERVAL_S',
    'BLOCK_PARENT_MIN_CHILDREN',
    'BLOCK_PARENT_OVERLAP',
    'BLOCK_GUIDE_MAX_CHARS',
    'BLOCK_GUIDE_MAX_BULLETS',
    'BLOCK_GUIDE_INJECT_MIN_LEVEL',
    'BLOCK_CONSOLIDATE_MAX_CANDIDATES',
    'BLOCK_EPISODE_GAP_S',
    'EPISODES_ENABLED',
    'EPISODE_TOP_K',
    'EPISODE_MIN_SCORE',
    'EPISODE_MAX_CHARS',
    'EPISODE_MAX_SUMMARY_CHARS',
    'EPISODE_MAX_TOOL_RESULTS',
    'EPISODE_RECENT_TURNS_BOOST',
    'CONTEXT_MODE_DEFAULT',
    'ST_WINDOW_TURNS',
    'ST_WINDOW_MAX_TOKENS',
    'ST_KEEP_PRIOR_TOOLS',
    'TASK_STATE_ENABLED',
    'TASK_STATE_MAX_CHARS',
    'MT_EPISODE',
    'MEMORY_TRIAGE_LOG',
    'MEMORY_TRIAGE_LOG_TEXT',
    'MEMORY_TRIAGE_PROBE',
    'MEMORY_TRIAGE_PROBE_RATE',
    'MEMORY_TRIAGE_PROBE_MAX',
    'MEMORY_TRIAGE_PU',
    'MEMORY_TRIAGE_RENDER_LABELS',
    'MEMORY_TRIAGE_RETENTION_DAYS',
    'MEMORY_TRIAGE_SHADOW',
    'MEMORY_TRIAGE_TARGET_SAMPLES',
    'MEMORY_TRIAGE_TARGET_SEGMENTS',
    'MEMORY_TRIAGE_TARGET_DISCARD',
    'MEMORY_TRIAGE_TARGET_MERGE',
    'MEMORY_TRIAGE_TARGET_GOLD_SEGMENTS',
    'MEMORY_TRIAGE_PROMPT_VERSION',
    'MEMORY_TRIAGE_SCHEMA_VERSION',
    'MEMORY_TRIAGE_MAX_TEXT_CHARS',
    'MEMORY_TRIAGE_GATE',
    'MEMORY_TRIAGE_GATE_WEIGHT',
    'MEMORY_TRIAGE_SEGMENT_PROBE',
    'MEMORY_TRIAGE_SEGMENT_MIN_CHARS',
    'MEMORY_TRIAGE_CONTRASTIVE',
    'MEMORY_TRIAGE_SYNTHETIC',
    'MEMORY_TRIAGE_SYNTHETIC_RATE',
    'MEMORY_TRIAGE_SYNTHETIC_MAX',
    'MEMORY_TRIAGE_THINKING',
    'MEMORY_TRIAGE_PAIR_TOP_K',
    'MEMORY_TRIAGE_GOLD_TARGET',
    'block_node_id',
    'is_block_node',
    'block_real_id',
    'ScopePaths',
    '_STOP_WORDS',
    'encode_ref',
    'is_general_ref',
    'is_valid_scope',
    'log',
    'persisted_scope_db_paths',
    'ref_real_id',
    'resolve_scope_paths',
    'scope_db_dir',
]
