"""Verificador de "uso real" — rótulo para o estimador de importância.

Funil de três saídas:
- sobreposição lexical alta → "used"
- zero sobreposição → "surfaced"
- faixa intermediária → juiz LLM (cego ao palpite da heurística)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class VerificationResult:
    answer_usage: str          # "used" | "surfaced" | "unknown"
    lexical_overlap: float
    judge_verdict: Optional[str] = None  # "used" | "surfaced" | None
    notes: str = ""


# Thresholds calibrados no corpus; ajustar após revisão cega de 10%
LEXICAL_USED_MIN = 0.45   # Jaccard de entidades/números/nomes próprios
LEXICAL_SURFACED_MAX = 0.05  # praticamente zero


def extract_entities(text: str) -> set[str]:
    """Extrai tokens significativos: nomes próprios, números, emails, siglas."""
    tokens = re.findall(r"[A-Za-zÀ-ÿ]+|\d[\d.,]*", text or "")
    stop = {
        "a", "o", "e", "de", "da", "do", "em", "um", "uma", "para", "com",
        "que", "se", "não", "é", "foi", "está", "tem", "tinha", "fez", "faz",
        "vai", "vim", "viu", "vou",
    }
    return {t.lower() for t in tokens if len(t) > 2 and t.lower() not in stop}


def lexical_overlap(memory_text: str, answer_text: str) -> float:
    """Jaccard sobre entidades extraídas (não token por token)."""
    mem = extract_entities(memory_text)
    ans = extract_entities(answer_text)
    if not mem or not ans:
        return 0.0
    return len(mem & ans) / len(mem | ans)


def verify_usage(memory_text: str, answer_text: str,
                 judge_fn=None) -> VerificationResult:
    """Classifica uso da memória na resposta (versão síncrona).

    judge_fn: callable(memory_text, answer_text) -> "used"|"surfaced"|None
              Se None, não chama o juiz; faixa ambígua vira "unknown".
    """
    overlap = lexical_overlap(memory_text, answer_text)

    if overlap >= LEXICAL_USED_MIN:
        return VerificationResult("used", overlap, notes="lexical high")
    if overlap <= LEXICAL_SURFACED_MAX:
        return VerificationResult("surfaced", overlap, notes="lexical zero")

    if judge_fn:
        verdict = judge_fn(memory_text, answer_text)
        final = verdict if verdict in ("used", "surfaced") else "unknown"
        return VerificationResult(final, overlap, judge_verdict=verdict,
                                  notes=f"judge={verdict}")
    return VerificationResult("unknown", overlap, notes="ambiguous no judge")


async def verify_usage_async(memory_text: str, answer_text: str,
                             judge_fn=None) -> VerificationResult:
    """Versão assíncrona: `judge_fn` pode ser coroutine.

    Com juiz disponível, sobreposição lexical baixa/zero NÃO vira `surfaced`
    direto: uma resposta pode parafrasear a memória sem repetir entidades.
    O atalho lexical só confirma `used` em overlap alto; todo o resto passa
    pelo juiz (sem juiz, mantém o fallback lexical).
    """
    import inspect

    overlap = lexical_overlap(memory_text, answer_text)

    if overlap >= LEXICAL_USED_MIN:
        return VerificationResult("used", overlap, notes="lexical high")

    if judge_fn:
        verdict = judge_fn(memory_text, answer_text)
        if inspect.isawaitable(verdict):
            verdict = await verdict
        final = verdict if verdict in ("used", "surfaced") else "unknown"
        return VerificationResult(final, overlap, judge_verdict=verdict,
                                  notes=f"judge={verdict}")

    if overlap <= LEXICAL_SURFACED_MAX:
        return VerificationResult("surfaced", overlap, notes="lexical zero")
    return VerificationResult("unknown", overlap, notes="ambiguous no judge")


async def verify_usage_batch_async(
    memory_texts: list[str],
    answer_text: str,
    *,
    batch_judge_fn=None,
    judge_fn=None,
    max_judge: Optional[int] = None,
) -> list[VerificationResult]:
    """Classifica vários segmentos recuperados no mesmo turno.

    Só os candidatos sem evidência lexical forte (overlap < LEXICAL_USED_MIN)
    vão ao juiz — em UMA chamada em lote quando `batch_judge_fn` é passado.
    Falha/ausência do juiz devolve `unknown` (que não vira rótulo negativo no
    treino), nunca `surfaced` por falta de tokens em comum.
    """
    import inspect

    overlaps = [lexical_overlap(text, answer_text) for text in memory_texts]
    results: list[Optional[VerificationResult]] = [None] * len(memory_texts)
    need_judge: list[int] = []

    for i, overlap in enumerate(overlaps):
        if overlap >= LEXICAL_USED_MIN:
            results[i] = VerificationResult("used", overlap, notes="lexical high")
        else:
            need_judge.append(i)

    if max_judge is not None and max_judge >= 0:
        to_judge = need_judge[:int(max_judge)]
    else:
        to_judge = need_judge
    verdicts: dict[int, Optional[str]] = {}
    if to_judge:
        if batch_judge_fn is not None:
            try:
                raw = batch_judge_fn([memory_texts[i] for i in to_judge], answer_text)
                if inspect.isawaitable(raw):
                    raw = await raw
                if isinstance(raw, (list, tuple)) and len(raw) == len(to_judge):
                    for idx, verdict in zip(to_judge, raw):
                        verdicts[idx] = verdict
            except Exception:
                verdicts = {}
        elif judge_fn is not None:
            for idx in to_judge:
                try:
                    verdict = judge_fn(memory_texts[idx], answer_text)
                    if inspect.isawaitable(verdict):
                        verdict = await verdict
                    verdicts[idx] = verdict
                except Exception:
                    verdicts[idx] = None

    for i in need_judge:
        overlap = overlaps[i]
        if batch_judge_fn is not None or judge_fn is not None:
            verdict = verdicts.get(i)
            final = verdict if verdict in ("used", "surfaced") else "unknown"
            results[i] = VerificationResult(
                final, overlap, judge_verdict=verdict,
                notes=(f"judge={verdict}" if verdict is not None else "judge unavailable"),
            )
        elif overlap <= LEXICAL_SURFACED_MAX:
            results[i] = VerificationResult("surfaced", overlap, notes="lexical zero")
        else:
            results[i] = VerificationResult("unknown", overlap, notes="ambiguous no judge")

    return [r for r in results if r is not None]


JUDGE_SYSTEM = (
    "Você é um verificador. Responda apenas SIM ou NÃO. "
    "SIM se a resposta usa informação da memória fornecida; "
    "NÃO se a memória não contribuiu para a resposta."
)

JUDGE_BATCH_SYSTEM = (
    "Você é um verificador. Recebe uma resposta e uma lista numerada de "
    "memórias. Para cada memória decida se a RESPOSTA usa informação dela "
    "(pode ser por paráfrase, sem repetir as mesmas palavras). Responda "
    "SOMENTE com um objeto JSON, sem texto extra, no formato "
    "{\"1\": \"SIM\" ou \"NAO\", \"2\": ...} para todas as memórias listadas."
)


def _parse_judge_verdict(value: object) -> Optional[str]:
    if isinstance(value, bool):
        return "used" if value else "surfaced"
    text = str(value or "").strip().lower()
    if text.startswith("sim") or text.startswith("yes") or text in ("true", "1", "used"):
        return "used"
    if (text.startswith("não") or text.startswith("nao") or text.startswith("no")
            or text in ("false", "0", "surfaced")):
        return "surfaced"
    return None


async def llm_judge_usage_batch(client, memory_texts: list[str],
                                answer_text: str,
                                timeout: float = 20.0,
                                model: Optional[str] = None) -> list[Optional[str]]:
    """Uma chamada ao LLM julga todas as memórias do turno.

    Devolve a lista de verdicts na mesma ordem ("used" | "surfaced" | None).
    Em qualquer falha/de parse devolve Nones — nunca chuta negativo.
    """
    n = len(memory_texts)
    if n == 0:
        return []
    import json as _json
    import re as _re
    import httpx

    memories_block = "\n".join(
        f"{i + 1}. {' '.join((text or '').split())[:500]}"
        for i, text in enumerate(memory_texts)
    )
    prompt = (
        f"Resposta:\n{' '.join((answer_text or '').split())[:2000]}\n\n"
        f"Memórias:\n{memories_block}\n\n"
        "Responda somente o JSON com uma chave por número de memória."
    )
    try:
        payload = {
            "messages": [
                {"role": "system", "content": JUDGE_BATCH_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": max(64, 16 * n + 32),
        }
        if model:
            payload["model"] = model
        r = await client.post(
            "/chat/tools",
            json=payload,
            timeout=httpx.Timeout(timeout, connect=5.0),
        )
        if r.status_code != 200:
            return [None] * n
        data = r.json() or {}
        content = str((data.get("message") or {}).get("content") or "").strip()
        if not content:
            return [None] * n
        # Aceita JSON puro ou cercado por ```json ... ``` / texto mínimo.
        start, end = content.find("{"), content.rfind("}")
        parsed: dict = {}
        if start >= 0 and end > start:
            try:
                parsed = _json.loads(content[start:end + 1]) or {}
            except ValueError:
                parsed = {}
        out: list[Optional[str]] = []
        for i in range(n):
            if not isinstance(parsed, dict):
                out.append(None)
                continue
            raw = parsed.get(str(i + 1), parsed.get(i + 1))
            verdict = _parse_judge_verdict(raw)
            if verdict is None:
                # fallback: linha "3: SIM" / "3 - NÃO"
                m = _re.search(
                    rf"(?:^|\n)\s*{i + 1}\s*[:：\-.)]\s*(SIM|N[AÃ]O|YES|NO)\b",
                    content, flags=_re.IGNORECASE,
                )
                if m:
                    verdict = _parse_judge_verdict(m.group(1))
            out.append(verdict)
        return out
    except Exception:
        return [None] * n


async def llm_judge_usage(client, memory_text: str, answer_text: str,
                          timeout: float = 20.0,
                          model: Optional[str] = None) -> Optional[str]:
    """Chama um LLM barato via `/chat` do LLM.py para arbitrar a faixa ambígua.

    Retorna "used" | "surfaced" | None (em erro/timeout).
    """
    try:
        import httpx
        prompt = (
            f"Memória: {memory_text[:600]}\n\n"
            f"Resposta: {answer_text[:1200]}\n\n"
            "A resposta usa informação da memória? Responda SIM ou NÃO."
        )
        payload = {
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 8,
        }
        if model:
            payload["model"] = model
        # /chat é o endpoint de chat completo (exige `message`); para uma
        # arbitragem direta com `messages` o contrato é /chat/tools, que
        # devolve {message: {role, content}}. Antes o POST ia para /chat e
        # voltava 400 "Mensagem vazia" em 100% dos casos -> todo ambíguo
        # virava `unknown` e nenhum segmento era rotulado como `used`.
        r = await client.post(
            "/chat/tools",
            json=payload,
            timeout=httpx.Timeout(timeout, connect=5.0),
        )
        if r.status_code != 200:
            return None
        data = r.json() or {}
        text = str((data.get("message") or {}).get("content") or "").strip().lower()
        if not text:
            return None
        if text.startswith("sim") or text.startswith("yes"):
            return "used"
        if text.startswith("não") or text.startswith("nao") or text.startswith("no"):
            return "surfaced"
        return None
    except Exception:
        return None
