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

from Modules.memory.mem_models import MemoryEntry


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
    tokens = re.findall(r"[A-Za-zÀ-ÿ]+|\d[\d.,]*", text)
    # Filtra stopwords curtas
    stop = {"a","o","e","de","da","do","em","um","uma","para","com","que","se","não","é","foi","está","tem","tem","tinha","fez","faz","vai","vim","viu","vou"}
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
    """Classifica uso da memória na resposta.

    judge_fn: callable(memory_text, answer_text) -> "used"|"surfaced"|None
              Se None, não chama o juiz; faixa ambígua vira "unknown".
    """
    overlap = lexical_overlap(memory_text, answer_text)

    if overlap >= LEXICAL_USED_MIN:
        return VerificationResult("used", overlap, notes="lexical high")
    if overlap <= LEXICAL_SURFACED_MAX:
        return VerificationResult("surfaced", overlap, notes="lexical zero")

    # Faixa ambígua
    if judge_fn:
        verdict = judge_fn(memory_text, answer_text)
        return VerificationResult("unknown", overlap,
                                  judge_verdict=verdict,
                                  notes=f"judge={verdict}")
    return VerificationResult("unknown", overlap, notes="ambiguous no judge")


# Função stub para o juiz LLM — será preenchida quando integrado ao LLM.py
async def llm_judge_usage(memory_text: str, answer_text: str) -> Optional[str]:
    """Chama LLM barato via LLM.py com prompt binário.
    Retorna "used" | "surfaced" | None.
    """
    # TODO: integrar ao LLM.py; prompt: "Esta resposta depende desta memória?"
    return None