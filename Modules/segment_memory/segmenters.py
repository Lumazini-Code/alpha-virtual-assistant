"""Adaptadores de segmentadores para o bake-off.

Todos devolvem segmentos com offsets no texto original, para que fronteiras
possam ser comparadas por posição de caractere.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Segment:
    text: str
    start: int
    end: int


@dataclass
class Features:
    positions: list[int]
    embeddings: np.ndarray


def _locate(text: str, parts: object) -> list[Segment]:
    """Localiza textualmente cada parte, preservando offsets no original."""
    result: list[Segment] = []
    cursor = 0
    for raw in parts:
        part = str(raw)
        # Não usar strip() para preservar espaços que o segmentador incluiu
        if not part:
            continue
        start = text.find(part, cursor)
        if start < 0:
            # Fallback: tenta sem espaços no fim
            part = part.rstrip()
            start = text.find(part, cursor)
            if start < 0:
                continue
        end = start + len(part)
        result.append(Segment(text[start:end], start, end))
        cursor = end
    return result


def boundaries_from_segments(segments: list[Segment]) -> list[int]:
    return [seg.end for seg in segments[:-1]]


class Segmenter:
    name = "base"

    def segment(self, text: str) -> list[Segment]:
        raise NotImplementedError


class HeuristicSegmenter(Segmenter):
    """Recorte usado hoje pela triagem (pontuação, vírgula, gerúndio)."""

    name = "heuristic"

    def __init__(self) -> None:
        memory_dir = str(REPO_ROOT / "Modules" / "memory")
        if memory_dir not in sys.path:
            sys.path.insert(0, memory_dir)
        from memory_triage import split_segments

        self._split = split_segments

    def segment(self, text: str) -> list[Segment]:
        return _locate(text, [s["text"] for s in self._split(text, "")])


class SegtokSegmenter(Segmenter):
    """Segmentador linguístico de regras já instalado no ambiente."""

    name = "segtok"

    def __init__(self) -> None:
        from segtok.segmenter import split_single

        self._split = split_single

    def segment(self, text: str) -> list[Segment]:
        return _locate(text, self._split(text))


class PysbdSegmenter(Segmenter):
    """pysbd com modelo de português; módulo pode vir de um diretório extra."""

    name = "pysbd"

    def __init__(self, module_path: str | None = None) -> None:
        if module_path:
            if module_path not in sys.path:
                sys.path.insert(0, module_path)
        import pysbd

        self._segmenter = pysbd.Segmenter(language="pt", clean=False)

    def segment(self, text: str) -> list[Segment]:
        return _locate(text, self._segmenter.segment(text))


class SatSegmenter(Segmenter):
    """SaT / wtpsplit: classificador de fronteira treinado, punctuation-agnóstico."""

    def __init__(
        self,
        module_path: str | None = None,
        model_name: str = "sat-1l-sm",
        threshold: float = 0.5,
        style_or_domain: str | None = None,
        language: str | None = None,
        lora_path: str | None = None,
    ) -> None:
        if module_path:
            if module_path not in sys.path:
                sys.path.insert(0, module_path)
        from wtpsplit import SaT

        self.name = model_name.replace("-", "_")
        if lora_path:
            # LoRA local carrega pesos PyTorch; ONNX exige export dedicado.
            self._sat = SaT(model_name, lora_path=lora_path)
            self.name += "_lora_local"
        elif style_or_domain:
            self._sat = SaT(
                model_name,
                style_or_domain=style_or_domain,
                language=language or "pt",
            )
            self.name += f"_lora_{style_or_domain}_{language or 'pt'}"
        else:
            self._sat = SaT(model_name, ort_providers=["CPUExecutionProvider"])
        self._threshold = threshold

    def segment(self, text: str) -> list[Segment]:
        return _locate(text, self._sat.split(text, threshold=self._threshold))


class E5BoundarySegmenter(Segmenter):
    """Classificador de fronteira sobre embeddings E5 de janelas locais.

    A janela ao redor de cada candidato é incorporada pelo mesmo modelo E5
    já usado em memória; um classificador linear decide se há fronteira.
    """

    name = "e5_boundary"
    PUNCT = ".!?;:\n"

    def __init__(self, model_dir: str | Path, max_length: int = 128, window: int = 180) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        path = Path(model_dir)
        self._tokenizer = AutoTokenizer.from_pretrained(str(path))
        self._session = ort.InferenceSession(
            str(path / "multilingual-e5-small_int8.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self._max_length = max_length
        self._window = window
        self._model = None
        self._scaler = None

    def candidate_positions(self, text: str) -> list[int]:
        return [
            i + 1
            for i, char in enumerate(text)
            if char in self.PUNCT and (i + 1 == len(text) or text[i + 1].isspace())
        ]

    def _embed(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer(
            ["query: " + t for t in texts],
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="np",
        )
        token_type_ids = encoded.get("token_type_ids")
        if token_type_ids is None:
            token_type_ids = np.zeros_like(encoded["input_ids"])
        outputs = self._session.run(
            None,
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "token_type_ids": token_type_ids,
            },
        )[0]
        mask = encoded["attention_mask"][..., None].astype(np.float32)
        pooled = (outputs * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1.0)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled / np.maximum(norms, 1e-12)

    def features_for(self, text: str) -> Features:
        positions = self.candidate_positions(text)
        if not positions:
            return Features([], np.zeros((0, 384), dtype=np.float32))
        windows = [
            text[max(0, p - self._window) : min(len(text), p + self._window)]
            for p in positions
        ]
        return Features(positions, self._embed(windows).astype(np.float32))

    def fit(self, features: list[Features], labels: list[list[int]]) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        x = np.concatenate([f.embeddings for f in features if len(f.positions)])
        y = np.concatenate([np.asarray(l, dtype=int) for f, l in zip(features, labels) if len(f.positions)])
        if len(x) == 0 or len(np.unique(y)) < 2:
            self._model = None
            return
        self._scaler = StandardScaler().fit(x)
        self._model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=0.1,
        ).fit(self._scaler.transform(x), y)

    def predict_boundaries(
        self, features: Features, min_distance: int = 20, threshold: float = 0.5
    ) -> list[int]:
        if self._model is None or not features.positions:
            return []
        scores = self._model.predict_proba(self._scaler.transform(features.embeddings))[:, 1]
        chosen: list[int] = []
        for pos, score in sorted(zip(features.positions, scores), key=lambda item: -item[1]):
            if score < threshold:
                continue
            if any(abs(pos - other) < min_distance for other in chosen):
                continue
            chosen.append(pos)
        return sorted(chosen)

    def segment(self, text: str) -> list[Segment]:
        features = self.features_for(text)
        boundaries = self.predict_boundaries(features)
        parts: list[Segment] = []
        start = 0
        for end in boundaries:
            parts.append(Segment(text[start:end], start, end))
            start = end
        parts.append(Segment(text[start:], start, len(text)))
        return parts
