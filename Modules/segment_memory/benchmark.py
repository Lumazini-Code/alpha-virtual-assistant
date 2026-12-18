"""Métricas e execução do bake-off de segmentação.

A unidade comparada é a fronteira (offset de caractere), não o texto do
segmento: segmentadores diferentes conservam pontuação de formas distintas.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .segmenters import E5BoundarySegmenter, Features, Segmenter, boundaries_from_segments


@dataclass
class Case:
    id: str
    text: str
    boundaries: list[int]
    note: str = ""
    style: str = "punctuated"


def load_cases(path: str | Path) -> list[Case]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cases: list[Case] = []
    for item in raw["cases"]:
        marked = item["text_marked"]
        # O marcador vira espaço: segmentadores exigem espaço após pontuação.
        # O offset da fronteira continua no caractere imediatamente após a pontuação.
        text = marked.replace("‖ ", " ").replace("‖", " ")
        boundaries: list[int] = []
        offset = 0
        for part in marked.split("‖")[:-1]:
            offset += len(part)
            boundaries.append(offset)
            offset += 1  # espaço inserido no lugar do marcador
        cases.append(
            Case(
                item["id"],
                text,
                boundaries,
                item.get("note", ""),
                item.get("style", "punctuated"),
            )
        )
    return cases


def boundary_metrics(gold: list[int], predicted: list[int], tolerance: int = 2) -> dict[str, int | float]:
    """Compara fronteiras com tolerância para pontuação/ espaço em torno dela."""
    used: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for g in gold:
        best: tuple[int, int] | None = None
        for j, p in enumerate(predicted):
            if j in used:
                continue
            distance = abs(g - p)
            if distance <= tolerance and (best is None or distance < best[0]):
                best = (distance, j)
        if best is not None:
            used.add(best[1])
            pairs.append((g, predicted[best[1]]))
    tp = len(pairs)
    fp = len(predicted) - tp
    fn = len(gold) - tp
    if tp == 0 and fp == 0 and fn == 0:
        return {"tp": 0, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def _summary(rows: list[dict]) -> dict[str, float]:
    totals = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn")}
    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "macro_f1": sum(r["f1"] for r in rows) / len(rows) if rows else 0.0,
        "cases": len(rows),
    }


def _by_style(rows: list[dict]) -> dict[str, dict]:
    styles: dict[str, dict] = {}
    for style in sorted({r.get("style", "punctuated") for r in rows}):
        styles[style] = _summary([r for r in rows if r.get("style", "punctuated") == style])
    return styles


def run_bakeoff(
    cases: list[Case], segmenters: list[Segmenter], tolerance: int = 2
) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for segmenter in segmenters:
        rows: list[dict] = []
        for case in cases:
            predicted = boundaries_from_segments(segmenter.segment(case.text))
            metrics = boundary_metrics(case.boundaries, predicted, tolerance)
            rows.append(
                {
                    **metrics,
                    "id": case.id,
                    "style": case.style,
                    "gold": case.boundaries,
                    "predicted": predicted,
                }
            )
        result[segmenter.name] = {
            "summary": _summary(rows),
            "by_style": _by_style(rows),
            "rows": rows,
        }
    return result


def run_e5_loo(
    cases: list[Case],
    model_dir: str | Path,
    tolerance: int = 2,
    threshold: float = 0.5,
) -> dict:
    """Leave-one-out do classificador E5; evita avaliar sobre os próprios rótulos."""
    segmenter = E5BoundarySegmenter(model_dir)
    features = [segmenter.features_for(c.text) for c in cases]
    labels = [
        [1 if any(abs(pos - g) <= tolerance for g in c.boundaries) else 0 for pos in f.positions]
        for c, f in zip(cases, features)
    ]
    rows: list[dict] = []
    for i, case in enumerate(cases):
        train_features = [f for j, f in enumerate(features) if j != i]
        train_labels = [l for j, l in enumerate(labels) if j != i]
        segmenter.fit(train_features, train_labels)
        predicted = segmenter.predict_boundaries(features[i], threshold=threshold)
        metrics = boundary_metrics(case.boundaries, predicted, tolerance)
        rows.append(
            {
                **metrics,
                "id": case.id,
                "style": case.style,
                "gold": case.boundaries,
                "predicted": predicted,
            }
        )
    return {
        "summary": _summary(rows),
        "by_style": _by_style(rows),
        "rows": rows,
        "protocol": f"leave-one-out, threshold={threshold}, tol={tolerance}",
        "caveat": "corpus anotado de forma preliminar; números orientam escolha, não prova de precisão",
    }
