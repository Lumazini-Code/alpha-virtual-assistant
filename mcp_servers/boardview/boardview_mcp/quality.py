"""Qualidade dos dados do boardview: em que se pode confiar e em que não.

Boardviews convertidos de outros formatos (BRDOUT -> GenCAD, por exemplo) perdem
informação: nomes de testpoint viram TP1..TPn sequenciais, valores de componente
ficam como o próprio refdes, e às vezes a geometria sai inconsistente. Sem um
sinal explícito de procedência, a IA persegue coordenadas que não valem nada.

Este módulo mede isso e devolve um veredito por componente e por região.
"""
from __future__ import annotations

import re
from collections import defaultdict

from .index import BoardIndex
from .semantics import decode_value

# Distância máxima plausível entre um indutor de buck e o CI que o aciona.
# Acima disso a geometria da região não é confiável (o netlist continua válido).
BUCK_MAX_GAP_MM = 25.0

_TP_SEQ = re.compile(r"^TP\d+$")


def _testpoints_synthetic(ix: BoardIndex) -> dict:
    """Testpoints nomeados TP1..TPn em sequência são gerados pelo conversor, não serigrafia."""
    names = [t.name for t in ix.b.testpoints]
    if not names:
        return {"synthetic": False, "count": 0, "reason": "sem testpoints no arquivo"}
    seq = [n for n in names if _TP_SEQ.match(n)]
    ratio = len(seq) / len(names)
    nums = sorted(int(n[2:]) for n in seq)
    contiguous = bool(nums) and nums == list(range(nums[0], nums[0] + len(nums)))
    synthetic = ratio > 0.9 and contiguous and len(names) > 50
    return {
        "synthetic": synthetic,
        "count": len(names),
        "sequential_ratio": round(ratio, 3),
        "reason": ("nomes TP1..TPn sequenciais: gerados na conversão, NÃO existem impressos na placa"
                   if synthetic else "nomes com aparência de serigrafia real"),
    }


def _value_coverage(ix: BoardIndex) -> dict:
    """Fração de componentes passivos cujo valor foi decodificado."""
    stats = defaultdict(lambda: {"total": 0, "decoded": 0, "examples": []})
    for refdes, p in ix.b.parts.items():
        cls = ix.cls(refdes)
        if cls not in ("resistor", "capacitor", "capacitor_polarized", "inductor"):
            continue
        s = stats[cls]
        s["total"] += 1
        dec = decode_value(p.value, cls)
        if dec.get("pretty") or dec.get("ohms") or dec.get("farads"):
            s["decoded"] += 1
        elif len(s["examples"]) < 5:
            s["examples"].append(f"{refdes}={p.value!r}")
    out = {}
    for cls, s in stats.items():
        out[cls] = {
            "total": s["total"],
            "decoded": s["decoded"],
            "ratio": round(s["decoded"] / s["total"], 3) if s["total"] else None,
            "undecoded_examples": s["examples"],
        }
    return out


def _geometry_checks(ix: BoardIndex) -> list[dict]:
    """Inconsistências geométricas que indicam coordenadas não confiáveis."""
    from .physics import detect_bucks
    issues = []
    for b in detect_bucks(ix):
        ic = ix.b.parts.get(b["ic"])
        ind = ix.b.parts.get(b["inductor"])
        if not ic or not ind:
            continue
        gap = ix.bbox_gap(ic.bbox, ind.bbox)
        if gap > BUCK_MAX_GAP_MM:
            issues.append({
                "kind": "buck_inductor_far",
                "parts": [b["ic"], b["inductor"]],
                "gap_mm": round(gap, 1),
                "explanation": f"{b['inductor']} está a {gap:.0f} mm de {b['ic']}. Um indutor de buck fica a poucos "
                               f"milímetros do CI — as COORDENADAS desta região não são confiáveis. "
                               f"O netlist (quem liga em quem) continua válido.",
            })
    # componentes com coordenada inválida
    bad = [r for r, p in ix.b.parts.items()
           if not (p.x == p.x and p.y == p.y)]  # NaN
    if bad:
        issues.append({
            "kind": "nan_coordinates",
            "parts": bad[:20],
            "count": len(bad),
            "explanation": f"{len(bad)} componente(s) sem coordenada válida (NaN). Não use render/neighbors neles.",
        })
    return issues


def data_quality(ix: BoardIndex, refdes: str | None = None, region_mm: float | None = None) -> dict:
    """Relatório de confiabilidade dos dados. Sem argumentos: visão geral da placa."""
    tp = _testpoints_synthetic(ix)
    geo = _geometry_checks(ix)

    if refdes:
        p = ix.b.parts.get(refdes.upper())
        if not p:
            raise KeyError(f"Componente '{refdes}' não existe.")
        cls = ix.cls(refdes)
        dec = decode_value(p.value, cls)
        near_bad = [g for g in geo if refdes.upper() in g.get("parts", [])]
        return {
            "refdes": refdes.upper(),
            "class": cls,
            "value_raw": p.value,
            "value_decoded": dec or None,
            "value_trustworthy": bool(dec.get("pretty") or dec.get("ohms") or dec.get("farads")),
            "coords": {"x": round(p.x, 2), "y": round(p.y, 2), "side": p.side},
            "coords_trustworthy": not any(g["kind"] == "nan_coordinates" for g in near_bad),
            "geometry_issues": near_bad,
            "testpoints_synthetic": tp["synthetic"],
        }

    if region_mm:
        issues = [g for g in geo if g["kind"] != "nan_coordinates"]
        return {
            "region_radius_mm": region_mm,
            "geometry_issues": issues,
            "testpoints": tp,
            "verdict": ("geometria não confiável nesta placa: use o netlist para conectividade e a serigrafia "
                        "física para localizar componentes" if issues else "sem inconsistências geométricas detectadas"),
        }

    return {
        "board": ix.b.drawing,
        "revision": ix.b.revision,
        "counts": {"parts": len(ix.b.parts), "nets": len(ix.b.nets),
                   "testpoints": len(ix.b.testpoints), "vias": len(ix.b.vias)},
        "testpoints": tp,
        "value_coverage": _value_coverage(ix),
        "geometry_issues": geo,
        "verdict": ("Dados parcialmente confiáveis: o NETLIST (conectividade) é válido; a GEOMETRIA e os nomes de "
                    "testpoint não são. Localize componentes pela serigrafia da placa, não pelas coordenadas."
                    if (tp["synthetic"] or geo) else "Dados com boa cobertura."),
    }
