"""Builder UNICO de features da triagem de memoria (Fase 2).

Regra de ouro: treino (scripts/train_memory_triage.py) e inferencia
(/triage/classify) chamam ESTE modulo. Qualquer divergencia entre os dois
e train/serve skew, o risco no 1 da Fase 2 -- por isso nao existe uma segunda
implementacao em lugar nenhum.

O vetor de entrada e SOMENTE escalares (triage_v2). Ate a v1 ele concatenava
quatro blocos de embedding de 384 dims (seg, cand, seg*cand, |seg-cand|) e o
modelo decorava o par: 1552 features para ~1600 linhas, macro-F1 de 0,25 e
acuracia abaixo do "sempre ADD". Medido em bateria de experimentos, NENHUMA
combinacao de embedding batia o baseline, e tirar os blocos nao custou nada --
o sinal de deduplicacao esta no cross-encoder, na similaridade e no contexto do
turno, nao na geometria do par.

Os embeddings continuam sendo recebidos (e validados) porque a cosine e
calculada AQUI a partir deles, exatamente como a inferencia faz: se o treino
lesse a cosine do banco e o servico a recalculasse, as duas distribuicoes
divergiriam no primeiro dia.

Mudar qualquer coisa neste arquivo exige um novo FEATURE_VERSION e um novo
model_version -- o hash das features entra no JSON do artefato.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Iterable, Optional, Sequence

import numpy as np

# Versao do layout de features. Bump obrigatorio em qualquer mudanca de ordem,
# dimensao ou normalizacao -- o artefato treinado deixa de casar.
FEATURE_VERSION = "triage_v3"

EMB_DIM = 384
# SEM blocos de embedding desde a v2. N_BLOCKS=0 mantem a formula
# INPUT_DIM = EMB_DIM * N_BLOCKS + N_SCALARS valida e deixa explicito que nao
# ha mais vetor no vetor.
N_BLOCKS = 0
PROJ_DIM = 0

# Ordem fixa do bloco escalar. NUNCA reordene sem bumpar FEATURE_VERSION.
SCALAR_NAMES: tuple[str, ...] = (
    "cosine",          # similaridade do candidato (LanceDB)
    "ce_score",        # cross-encoder; 0.0 quando ausente
    "ce_missing",      # 1.0 quando o /v1/score falhou ou nao rodou
    "used_in_answer",  # o candidato foi usado na resposta do turno
    "rank_norm",       # rank 1-based normalizado; 0.0 quando ausente
    "rank_missing",
    "age_days_norm",   # log1p(idade do candidato em dias)
    "role_is_user",    # segmento veio do usuario (1) ou do assistente (0)
    "n_chars_norm",    # log1p(n_chars) / 6
    "has_deictic",     # "isso", "aquilo", "ele"...
    "position_norm",   # indice do segmento no turno / 4
    "attempt_index_norm",
    # weight/gate_score/gate_missing removidos na v3: weight e metadado do
    # rotulo (origem/forca), nao observacao -- nao existe no serving; gate_score
    # era constante no treino (11/1144 linhas, todas suprimidas).
    "same_scope_hint", # candidato e segmento no mesmo escopo (nao e o target)
    # ── v2: contexto do par que o vetor de embedding nao carregava ──────────
    # Quantos candidatos aquele segmento enfrentou. Muda a decisao: com 1
    # candidato o professor tende a ADD; com 20, a comparar. Normalizado por 16
    # (acima disso a competicao ja saturou).
    "n_candidates_norm",
    "n_candidates_missing",
    # Razao de comprimento candidato/segmento, saturada em 4x. Um segmento de
    # 40 chars contra um candidato de 400 e tipicamente "o candidato contem o
    # segmento" -> NOOP por redundancia.
    "len_ratio",
    "len_ratio_missing",
)
N_SCALARS = len(SCALAR_NAMES)
INPUT_DIM = EMB_DIM * N_BLOCKS + N_SCALARS

# Classes da cabeca B, ordem fixa (o ONNX exporta nesta ordem).
#
# CONFLICT fica aqui como classe do DOMINIO, mas fica FORA do que a rede
# aprende: o teacher nunca a emite (0 de ~4400 linhas medidas em 2026-12-10,
# em todas as variantes). Ele classifica contradicao como UPDATE ("mesmo
# sujeito, valor mudou"), que e o rotulo correto; CONFLICT existe no schema do
# extrator para o caso em que as duas versoes podem ser verdadeiras, e esse
# caso nao aparece na pratica. Decisao: a cabeca B nao tenta prever CONFLICT --
# o treino remapeia as classes presentes e exporta `pair_classes` so com elas;
# um par que seria CONFLICT cai em abstencao por regra (confianca baixa) ou no
# proximo melhor rotulo. Ver docs/MEMORY_TRIAGE_PENDENCIAS.md §4.5.
PAIR_CLASSES: tuple[str, ...] = (
    "ADD", "NOOP", "UPDATE", "CONFLICT", "MERGE", "DISCARD",
)
# Classes da cabeca A (binaria) e rotulos que a alimentam.
KEEP_CLASSES: tuple[str, ...] = ("DISCARD", "KEEP")
# Rotulos de applied_label que viram KEEP na cabeca A. NOOP fica de fora:
# "ja sei disso" nao e nem guardar nem descartar, e misturar os dois ensina a
# cabeca a confundir redundancia com relevancia.
_A_KEEP = {"ADD", "UPDATE", "MERGE", "KEEP"}
_A_DISCARD = {"DISCARD"}

FACT_TYPES: tuple[str, ...] = ("fact", "preference", "decision", "instruction")
VALIDITIES: tuple[str, ...] = ("permanent", "temporal")


def _f(value: Any, default: float = 0.0) -> float:
    """float tolerante: None/''/NaN/inf viram default."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def _norm_emb(vec: Any) -> Optional[np.ndarray]:
    """L2-normaliza um embedding; devolve None se o formato nao servir."""
    if vec is None:
        return None
    try:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size != EMB_DIM:
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-9:
        return None
    return arr / norm


def scalar_block(row: dict, *, now: Optional[float] = None,
                 same_scope_hint: float = 0.0) -> np.ndarray:
    """Monta o bloco escalar na ordem de SCALAR_NAMES.

    row e uma linha de memory_triage_sample (dict ou sqlite3.Row convertido).
    Campos ausentes viram 0.0 e ligam o flag de ausencia correspondente --
    nunca inventamos um valor plausivel para uma feature que nao foi medida.
    """
    # Idade do candidato ancorada no turno (row['created_at']), nao no relogio
    # de parede: treino e serving precisam produzir o mesmo numero para a mesma
    # linha, e time.time() deslocaria a distribuicao a cada dia sem mudar o dado.
    # Sem created_at na linha, cai para o parametro now explicito do chamador.
    if now is None:
        turn_at = row.get("created_at")
        now = _f(turn_at) if turn_at not in (None, "") else 0.0

    ce = row.get("cross_encoder_score")
    ce_missing = 1.0 if ce is None or ce == "" else 0.0

    rank = row.get("rank")
    rank_missing = 1.0 if rank is None or rank == "" else 0.0
    rank_norm = min(_f(rank) / 10.0, 1.0) if not rank_missing else 0.0

    created = row.get("candidate_created_at")
    if created:
        age_days = max(0.0, (now - _f(created)) / 86400.0)
    else:
        age_days = 0.0

    n_chars = _f(row.get("n_chars"))

    # v2: contexto do segmento no turno. n_candidates e o numero de pares que o
    # professor comparou naquele segmento (ausente em linha antiga do banco, que
    # nunca gravou isso -- por isso o flag, e nao um 1.0 inventado).
    n_cand = row.get("n_candidates")
    n_cand_missing = 1.0 if n_cand is None or n_cand == "" else 0.0
    n_cand_norm = (min(max(_f(n_cand), 1.0), 16.0) / 16.0
                   if not n_cand_missing else 0.0)

    cand_text = row.get("candidate_text_snapshot") or ""
    if cand_text and n_chars > 0:
        len_ratio = min(len(cand_text) / float(n_chars), 4.0)
        len_ratio_missing = 0.0
    else:
        len_ratio = 0.0
        len_ratio_missing = 1.0

    values = (
        _f(row.get("cosine")),
        _f(ce),
        ce_missing,
        1.0 if _f(row.get("used_in_answer")) > 0 else 0.0,
        rank_norm,
        rank_missing,
        math.log1p(age_days) / 5.0,
        1.0 if (row.get("role") or "user") == "user" else 0.0,
        math.log1p(max(0.0, n_chars)) / 6.0,
        1.0 if _f(row.get("has_deictic")) > 0 else 0.0,
        min(max(_f(row.get("segment_index")) / 4.0, 0.0), 1.0),
        min(max(_f(row.get("attempt_index")) / 3.0, 0.0), 1.0),
        float(same_scope_hint),
        n_cand_norm,
        n_cand_missing,
        len_ratio,
        len_ratio_missing,
    )
    return np.asarray(values, dtype=np.float32)


def cosine_from_embeddings(emb_seg: Sequence[float],
                           emb_cand: Sequence[float]) -> float:
    """Cosine dos dois lados, L2-normalizados.

    Fica no builder, e nao no chamador, porque treino e inferencia precisam
    produzir o MESMO numero: o banco guarda uma cosine antiga (calculada com
    outra versao do embedder), e o servico recalcula a cada chamada. Usar as
    duas fontes misturadas treinaria o modelo numa escala que nao existe em
    producao.
    """
    seg = _norm_emb(emb_seg)
    cand = _norm_emb(emb_cand)
    if seg is None or cand is None:
        raise ValueError(f"embedding invalido: esperado vetor de {EMB_DIM} dims")
    return float(np.dot(seg, cand))


def build_input(row: dict, emb_seg: Sequence[float], emb_cand: Sequence[float],
                *, now: Optional[float] = None,
                same_scope_hint: float = 0.0,
                cosine: Optional[float] = None) -> np.ndarray:
    """Vetor de entrada completo (INPUT_DIM,) para um par (segmento, candidato).

    emb_seg/emb_cand precisam ter EMB_DIM. Embedding invalido e erro de
    programacao, nao condicao de runtime: levanta ValueError em vez de devolver
    um vetor de zeros que o modelo interpretaria como "texto vazio".

    Com N_BLOCKS=0 o vetor devolvido e so o bloco escalar -- mas os embeddings
    continuam obrigatorios porque alimentam a cosine. Isso e proposital: manter
    a assinatura impede que um chamador novo passe zeros e o modelo receba
    cosine=0 em silencio.

    cosine: quando informado, sobrepoe row['cosine']. O modo batch usa isso
    para calcular uma vez por par em vez de renormalizar dentro do loop.
    """
    cos = (cosine_from_embeddings(emb_seg, emb_cand)
           if cosine is None else float(cosine))
    # A cosine calculada manda: a coluna do banco pode vir de uma versao antiga
    # do embedder, e misturar as duas escalas e exatamente o skew que o builder
    # existe para impedir.
    row = {**row, "cosine": cos}
    scalars = scalar_block(row, now=now, same_scope_hint=same_scope_hint)
    if N_BLOCKS == 0:
        return scalars.astype(np.float32)
    seg = _norm_emb(emb_seg)
    cand = _norm_emb(emb_cand)
    if seg is None or cand is None:  # pragma: no cover - ja validado acima
        raise ValueError(f"embedding invalido: esperado vetor de {EMB_DIM} dims")
    blocks = (seg, cand, seg * cand, np.abs(seg - cand))[:N_BLOCKS]
    return np.concatenate([*blocks, scalars]).astype(np.float32)


def build_batch(rows: Iterable[dict], emb_segs: Sequence[Sequence[float]],
                emb_cands: Sequence[Sequence[float]],
                *, now: Optional[float] = None,
                same_scope_hints: Optional[Sequence[float]] = None,
                cosines: Optional[Sequence[float]] = None,
                ) -> np.ndarray:
    """Empilha build_input para um lote. Ordem preservada.

    cosines: opcional, ja calculado pelo chamador. Como a cosine so depende dos
    dois embeddings, evita renormalizar cada par duas vezes num lote grande.
    Quando omitido, cada linha calcula a sua (mesmo resultado, mais lento).
    """
    rows = list(rows)
    if not (len(rows) == len(emb_segs) == len(emb_cands)):
        raise ValueError("rows, emb_segs e emb_cands precisam do mesmo tamanho")
    hints = list(same_scope_hints) if same_scope_hints is not None else [0.0] * len(rows)
    if len(hints) != len(rows):
        raise ValueError("same_scope_hints precisa do mesmo tamanho de rows")
    if cosines is not None and len(cosines) != len(rows):
        raise ValueError("cosines precisa do mesmo tamanho de rows")
    out = np.empty((len(rows), INPUT_DIM), dtype=np.float32)
    for i, row in enumerate(rows):
        out[i] = build_input(row, emb_segs[i], emb_cands[i], now=now,
                             same_scope_hint=hints[i],
                             cosine=None if cosines is None else cosines[i])
    return out


# -- Rotulos ------------------------------------------------------------------

def head_a_label(applied_label: str) -> Optional[int]:
    """KEEP(1)/DISCARD(0) a partir de applied_label; None = fora do treino."""
    label = (applied_label or "").strip().upper()
    if label in _A_KEEP:
        return 1
    if label in _A_DISCARD:
        return 0
    return None


def head_b_label(applied_label: str) -> Optional[int]:
    """Indice em PAIR_CLASSES; None quando a linha nao e decisao de par."""
    label = (applied_label or "").strip().upper()
    if label in PAIR_CLASSES:
        return PAIR_CLASSES.index(label)
    return None


def head_c_label(row: dict) -> int:
    """Abstencao: 1 = este caso deveria ir para o LLM.

    Proxy da Fase 2 (o erro do modelo ainda nao e observavel em shadow): o
    teacher nao emitiu nada para o segmento, ou o pipeline de escrita nao
    conseguiu rotular. Sao exatamente os casos em que o caminho deterministico
    nao teve resposta -- a valvula de seguranca precisa cobri-los.
    """
    if _f(row.get("teacher_emitted")) == 0:
        return 1
    if (row.get("applied_label") or "") in ("", "unlabeled"):
        return 1
    return 0


def head_d_target(row: dict) -> str:
    """Escopo real da memoria que o segmento gerou (target da cabeca D).

    NUNCA use o escopo do turno como FEATURE -- so como target. Ver secao 5 do
    documento da Fase 2: o escopo e determinado pelo chat, entao usa-lo como
    entrada produz uma cabeca que so copia a entrada.
    """
    return (row.get("scope") or "").strip()


def feature_fingerprint() -> str:
    """Hash do layout de features -- vai para o JSON do artefato."""
    payload = "|".join((FEATURE_VERSION, str(EMB_DIM), str(N_BLOCKS),
                        str(PROJ_DIM), ",".join(SCALAR_NAMES),
                        ",".join(PAIR_CLASSES)))
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


# ── Unidade de decisao: SEGMENTO (v3) ────────────────────────────────────────
#
# Medido em 2026-12-11 sobre os 4 bancos de producao (7786 linhas, 3212 pares
# rotulados, 543 segmentos): 72,8% dos segmentos tem o MESMO rotulo em todos os
# candidatos. Treinar por par ensina o modelo a ignorar o candidato -- a
# informacao que a tarefa pede -- e infla o desbalanceamento (62,5% ADD por
# segmento contra 58,2% por par).
#
# O vetor de segmento agrega os pares do segmento (max + media do bloco
# escalar). O max e o que carrega o sinal de dedup: max(cosine) e a melhor
# correspondencia que o segmento encontrou, max(ce_score) o melhor score do
# cross-encoder. A media diz o quanto o segmento inteiro "parece conhecido".
#
# Este layout NAO substitui o de par: o artefato declara qual unidade usa, e
# os dois convivem. Mudar aqui exige bump de SEGMENT_FEATURE_VERSION.
SEGMENT_FEATURE_VERSION = "triage_seg_v1"

# Agregadores aplicados a cada escalar do par. Ordem fixa.
SEGMENT_AGGREGATORS: tuple[str, ...] = ("max", "mean")
# Escalares que so fazem sentido no nivel do segmento (nao existem no par).
SEGMENT_EXTRA_NAMES: tuple[str, ...] = (
    "n_pairs_norm",     # quantos pares o segmento tem, /16
    "has_candidate",    # 1.0 se ao menos um par tem candidato real
)
SEGMENT_SCALAR_NAMES: tuple[str, ...] = tuple(
    f"{agg}_{name}" for agg in SEGMENT_AGGREGATORS for name in SCALAR_NAMES
) + SEGMENT_EXTRA_NAMES
SEGMENT_INPUT_DIM = len(SEGMENT_SCALAR_NAMES)


def segment_block(rows: Sequence[dict], *, now: Optional[float] = None,
                  same_scope_hint: float = 0.0) -> np.ndarray:
    """Vetor de SEGMENTO (SEGMENT_INPUT_DIM,) agregando os pares do segmento.

    rows: as linhas de memory_triage_sample daquele segmento (uma por
    candidato). Lista vazia e erro de programacao -- um segmento sem par nao
    tem decisao a tomar.

    A agregacao e max + media por escalar. Nao ha embedding aqui: a cosine de
    cada par ja foi calculada pelo builder de par, e o max dela e a melhor
    correspondencia do segmento.
    """
    if not rows:
        raise ValueError("segment_block precisa de ao menos uma linha")
    X = np.vstack([scalar_block(r, now=now, same_scope_hint=same_scope_hint)
                   for r in rows])
    n_pairs = float(len(rows))
    has_cand = 1.0 if any(r.get("candidate_id") is not None for r in rows) else 0.0
    extras = np.asarray([min(n_pairs, 16.0) / 16.0, has_cand], dtype=np.float32)
    return np.concatenate([X.max(axis=0), X.mean(axis=0), extras]).astype(np.float32)


def build_segment_batch(groups: Iterable[Sequence[dict]], *,
                        now: Optional[float] = None,
                        same_scope_hints: Optional[Sequence[float]] = None,
                        ) -> np.ndarray:
    """Empilha segment_block para um lote de segmentos. Ordem preservada."""
    groups = list(groups)
    hints = (list(same_scope_hints) if same_scope_hints is not None
             else [0.0] * len(groups))
    if len(hints) != len(groups):
        raise ValueError("same_scope_hints precisa do mesmo tamanho de groups")
    out = np.empty((len(groups), SEGMENT_INPUT_DIM), dtype=np.float32)
    for i, rows in enumerate(groups):
        out[i] = segment_block(rows, now=now, same_scope_hint=hints[i])
    return out


def segment_fingerprint() -> str:
    """Hash do layout de segmento -- vai para o JSON do artefato."""
    payload = "|".join((SEGMENT_FEATURE_VERSION, ",".join(SEGMENT_SCALAR_NAMES),
                        ",".join(SEGMENT_AGGREGATORS)))
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


# Rotulos que a cabeca de SEGMENTO aprende. Estagio 1 e binario: o segmento
# vira memoria (ADD) ou nao (DISCARD). NOOP/UPDATE/MERGE ficam FORA do estagio
# 1 -- "ja sei disso" nao e nem guardar nem descartar, e misturar os tres
# ensina a cabeca a confundir redundancia com irrelevancia.
SEGMENT_STAGE1_CLASSES: tuple[str, ...] = ("DISCARD", "ADD")
# Estagio 2: "e novo ou atualiza o que?". Medido AUC 0,564 +- 0,074 no nivel do
# segmento -- acima do acaso, longe de autoridade. O artefato so promove o
# estagio 2 se ele bater o limiar; caso contrario o caminho e abstencao.
SEGMENT_STAGE2_CLASSES: tuple[str, ...] = ("ADD", "EXISTS")


def segment_stage1_label(labels: Sequence[str]) -> Optional[int]:
    """Indice em SEGMENT_STAGE1_CLASSES a partir dos rotulos dos pares.

    Usa o rotulo MAJORITARIO do segmento. Segmento sem rotulo (ou so com
    NOOP/UPDATE/MERGE) devolve None: nao e exemplo do estagio 1.
    """
    from collections import Counter
    clean = [(l or "").strip().upper() for l in labels]
    clean = [l for l in clean if l in SEGMENT_STAGE1_CLASSES]
    if not clean:
        return None
    maj = Counter(clean).most_common(1)[0][0]
    return SEGMENT_STAGE1_CLASSES.index(maj)


def segment_stage2_label(labels: Sequence[str]) -> Optional[int]:
    """Indice em SEGMENT_STAGE2_CLASSES: ADD(0) vs EXISTS(1).

    EXISTS agrupa UPDATE/NOOP/MERGE -- tudo que significa "o fato ja existe em
    alguma forma". DISCARD fica de fora: descartar nao e "atualizar o que".
    """
    from collections import Counter
    clean = [(l or "").strip().upper() for l in labels]
    add = sum(1 for l in clean if l == "ADD")
    exists = sum(1 for l in clean if l in ("UPDATE", "NOOP", "MERGE"))
    if add == 0 and exists == 0:
        return None
    return 0 if add >= exists else 1


def segment_purity(labels: Sequence[str]) -> float:
    """Fracao dos pares que concordam com o rotulo majoritario (0..1)."""
    from collections import Counter
    clean = [(l or "").strip().upper() for l in labels if (l or "").strip()]
    if not clean:
        return 0.0
    return Counter(clean).most_common(1)[0][1] / float(len(clean))


__all__ = [
    "FEATURE_VERSION", "EMB_DIM", "N_BLOCKS", "PROJ_DIM", "N_SCALARS",
    "INPUT_DIM", "SCALAR_NAMES", "PAIR_CLASSES", "KEEP_CLASSES",
    "FACT_TYPES", "VALIDITIES", "build_input", "build_batch", "scalar_block",
    "head_a_label", "head_b_label", "head_c_label", "head_d_target",
    "feature_fingerprint", "cosine_from_embeddings",
    # unidade de segmento (v3)
    "SEGMENT_FEATURE_VERSION", "SEGMENT_SCALAR_NAMES", "SEGMENT_INPUT_DIM",
    "SEGMENT_AGGREGATORS", "SEGMENT_EXTRA_NAMES", "SEGMENT_STAGE1_CLASSES",
    "SEGMENT_STAGE2_CLASSES", "segment_block", "build_segment_batch",
    "segment_fingerprint", "segment_stage1_label", "segment_stage2_label",
    "segment_purity",
]
