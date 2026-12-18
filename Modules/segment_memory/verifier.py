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
    """Versão assíncrona: `judge_fn` pode ser coroutine."""
    import inspect

    overlap = lexical_overlap(memory_text, answer_text)

    if overlap >= LEXICAL_USED_MIN:
        return VerificationResult("used", overlap, notes="lexical high")
    if overlap <= LEXICAL_SURFACED_MAX:
        return VerificationResult("surfaced", overlap, notes="lexical zero")

    if judge_fn:
        verdict = judge_fn(memory_text, answer_text)
        if inspect.isawaitable(verdict):
            verdict = await verdict
        final = verdict if verdict in ("used", "surfaced") else "unknown"
        return VerificationResult(final, overlap, judge_verdict=verdict,
                                  notes=f"judge={verdict}")
    return VerificationResult("unknown", overlap, notes="ambiguous no judge")


JUDGE_SYSTEM = (
    "Você é um verificador. Responda apenas SIM ou NÃO. "
    "SIM se a resposta usa informação da memória fornecida; "
    "NÃO se a memória não contribuiu para a resposta."
)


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
            "tts": False,
            "extract_memories": False,
            "temperature": 0.0,
            "max_tokens": 4,
        }
        if model:
            payload["model"] = model
        r = await client.post(
            "/chat",
            json=payload,
            timeout=httpx.Timeout(timeout, connect=5.0),
        )
        if r.status_code != 200:
            return None
        text = (r.json().get("response") or "").strip().lower()
        if text.startswith("sim"):
            return "used"
        if text.startswith("não") or text.startswith("nao"):
            return "surfaced"
        return None
    except Exception:
        return None
