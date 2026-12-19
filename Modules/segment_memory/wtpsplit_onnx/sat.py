"""Classe `SaT` enxuta — inferência ONNX apenas (sem transformers/torch).

Reimplementa o caminho de inferência usado pelo `segment_memory`
(`split(text, threshold=...)` / `predict_proba`) usando `onnxruntime` e
`tokenizers`. API compatível com `wtpsplit.SaT` para os parâmetros usados aqui.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .extract import SaTORTWrapper, extract
from .tokenizer import load_tokenizer
from .utils import Constants, indices_to_sentences, sigmoid, token_to_char_probs


_MODELS_DIR = Path(__file__).resolve().parents[2] / "Models"


def _resolve_hub_repo(model_name: str, hub_prefix: str | None) -> str:
    if "/" in model_name or hub_prefix is None:
        return model_name
    return f"{hub_prefix}/{model_name}"


def _local_model_dir(model_name: str) -> Path | None:
    """Resolve o diretório local do modelo (`Modules/Models/<nome>`)."""
    env = os.getenv("AVA_SAT_MODEL_DIR", "").strip()
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    p = Path(model_name)
    if p.is_dir():
        candidates.append(p)
    candidates.append(_MODELS_DIR / model_name)
    if "/" in model_name:
        candidates.append(_MODELS_DIR / model_name.rsplit("/", 1)[-1])
    for cand in candidates:
        if cand.is_dir() and (cand / "model_optimized.onnx").exists():
            return cand
    return None


def _allow_download() -> bool:
    return os.getenv("AVA_SAT_ALLOW_DOWNLOAD", "0") == "1"


def _load_config(model_name: str, hub_prefix: str | None) -> SimpleNamespace:
    local = _local_model_dir(model_name)
    if local is not None:
        cfg_path = local / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"config.json não encontrado em {local}")
    elif _allow_download():
        from huggingface_hub import hf_hub_download

        repo = _resolve_hub_repo(model_name, hub_prefix)
        cfg_path = hf_hub_download(repo, "config.json")
    else:
        raise FileNotFoundError(
            f"Modelo SaT local não encontrado para {model_name!r}. "
            f"Esperado em {_MODELS_DIR / model_name} (ou defina AVA_SAT_MODEL_DIR)."
        )

    with open(cfg_path) as f:
        cfg = json.load(f)

    num_labels = cfg.get("num_labels")
    if not num_labels:
        label2id = cfg.get("label2id") or {}
        num_labels = len(label2id) if label2id else 1

    return SimpleNamespace(
        model_type=cfg.get("model_type", "xlm-token"),
        num_labels=int(num_labels),
        downsampling_rate=cfg.get("downsampling_rate") or 1,
        language_adapter=cfg.get("language_adapter", "off"),
        raw=cfg,
    )


def _resolve_onnx(model_name: str, hub_prefix: str | None) -> str:
    local = _local_model_dir(model_name)
    if local is not None:
        onnx_path = local / "model_optimized.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"model_optimized.onnx não encontrado em {local}")
        return str(onnx_path)
    if not _allow_download():
        raise FileNotFoundError(
            f"Modelo SaT local não encontrado para {model_name!r}. "
            f"Esperado em {_MODELS_DIR / model_name} (ou defina AVA_SAT_MODEL_DIR)."
        )
    from huggingface_hub import hf_hub_download

    repo = _resolve_hub_repo(model_name, hub_prefix)
    return hf_hub_download(repo, "model_optimized.onnx")


class SaT:
    """Segmentador SaT via ONNX Runtime + tokenizers (sem transformers)."""

    def __init__(
        self,
        model_name_or_model,
        tokenizer_name_or_path: str = "facebookAI/xlm-roberta-base",
        from_pretrained_kwargs=None,
        ort_providers=None,
        ort_kwargs=None,
        style_or_domain: str = None,
        language: str = None,
        lora_path: str = None,
        hub_prefix: str = "segment-any-text",
        merge_lora: bool = True,
    ):
        if not isinstance(model_name_or_model, (str, Path)):
            raise TypeError(
                "`model_name_or_model` deve ser string/Path (repo HF ou diretório local)."
            )
        if lora_path or style_or_domain:
            raise ValueError(
                "wtpsplit_onnx é ONNX-only e não suporta adaptadores LoRA. "
                "Exporte o LoRA para ONNX ou use o modelo base."
            )

        self.model_name_or_model = str(model_name_or_model)
        self.language = language
        self.use_lora = False

        # tokenizer
        self.tokenizer = load_tokenizer(tokenizer_name_or_path)
        self.special_tokens = [
            self.tokenizer.cls_token,
            self.tokenizer.sep_token,
            self.tokenizer.pad_token,
        ]

        # sessão ONNX + config
        import onnxruntime as ort

        providers = ort_providers or ["CPUExecutionProvider"]
        onnx_path = _resolve_onnx(self.model_name_or_model, hub_prefix)
        self.ort_providers = providers
        self.ort_kwargs = ort_kwargs or {}

        config = _load_config(self.model_name_or_model, hub_prefix)
        self.model = SaTORTWrapper(
            config,
            ort.InferenceSession(onnx_path, providers=providers, **self.ort_kwargs),
        )

    def __getattr__(self, name):
        assert hasattr(self, "model")
        return getattr(self.model, name)

    # ── inferência ─────────────────────────────────────────────────────────
    def predict_proba(
        self,
        text_or_texts,
        stride=256,
        block_size: int = 512,
        batch_size=32,
        pad_last_batch: bool = False,
        weighting: str = "uniform",
        remove_whitespace_before_inference: bool = False,
        outer_batch_size=1000,
        return_paragraph_probabilities=False,
        verbose: bool = False,
    ):
        if isinstance(text_or_texts, str):
            return next(
                self._predict_proba(
                    [text_or_texts],
                    stride=stride,
                    block_size=block_size,
                    batch_size=batch_size,
                    pad_last_batch=pad_last_batch,
                    weighting=weighting,
                    remove_whitespace_before_inference=remove_whitespace_before_inference,
                    outer_batch_size=outer_batch_size,
                    return_paragraph_probabilities=return_paragraph_probabilities,
                    verbose=verbose,
                )
            )
        return self._predict_proba(
            text_or_texts,
            stride=stride,
            block_size=block_size,
            batch_size=batch_size,
            pad_last_batch=pad_last_batch,
            weighting=weighting,
            remove_whitespace_before_inference=remove_whitespace_before_inference,
            outer_batch_size=outer_batch_size,
            return_paragraph_probabilities=return_paragraph_probabilities,
            verbose=verbose,
        )

    def _predict_proba(
        self,
        texts,
        stride: int,
        block_size: int,
        batch_size: int,
        pad_last_batch: bool,
        weighting: str,
        remove_whitespace_before_inference: bool,
        outer_batch_size: int,
        return_paragraph_probabilities: bool,
        verbose: bool,
    ):
        if remove_whitespace_before_inference:
            raise NotImplementedError("remove_whitespace_before_inference não suportado em wtpsplit_onnx")

        def newline_probability_fn(logits):
            return sigmoid(logits[:, Constants.NEWLINE_INDEX])

        n_outer_batches = math.ceil(len(texts) / outer_batch_size)

        for outer_batch_idx in range(n_outer_batches):
            start, end = outer_batch_idx * outer_batch_size, min(
                (outer_batch_idx + 1) * outer_batch_size, len(texts)
            )

            outer_batch_texts = list(texts[start:end])
            empty_string_indices = [i for i, text in enumerate(outer_batch_texts) if not text.strip()]
            input_texts = [text for text in outer_batch_texts if text.strip()]

            if input_texts:
                outer_batch_logits, _, tokenizer, tokenizer_output = extract(
                    input_texts,
                    self.model,
                    stride=stride,
                    max_block_size=block_size,
                    batch_size=batch_size,
                    pad_last_batch=pad_last_batch,
                    weighting=weighting,
                    verbose=verbose,
                    tokenizer=self.tokenizer,
                )
                outer_batch_logits = [
                    token_to_char_probs(
                        input_texts[i],
                        tokenizer_output["input_ids"][i],
                        outer_batch_logits[i],
                        self.special_tokens,
                        tokenizer_output["offset_mapping"][i],
                    )
                    for i in range(len(input_texts))
                ]
            else:
                outer_batch_logits = []

            for i in empty_string_indices:
                outer_batch_logits.insert(i, np.ones([1, 1]) * -np.inf)

            for i, (text, logits) in enumerate(zip(outer_batch_texts, outer_batch_logits)):
                sentence_probs = newline_probs = newline_probability_fn(logits)
                if return_paragraph_probabilities:
                    yield sentence_probs, newline_probs
                else:
                    yield sentence_probs

    def split(
        self,
        text_or_texts,
        threshold: float = None,
        stride=64,
        block_size: int = 512,
        batch_size=32,
        pad_last_batch: bool = False,
        weighting: str = "uniform",
        remove_whitespace_before_inference: bool = False,
        outer_batch_size=1000,
        paragraph_threshold: float = 0.5,
        strip_whitespace: bool = False,
        do_paragraph_segmentation: bool = False,
        split_on_input_newlines: bool = True,
        treat_newline_as_space=None,
        verbose: bool = False,
        min_length: int = 1,
        max_length: int = None,
        prior_type: str = "uniform",
        prior_kwargs: dict = None,
        algorithm: str = "viterbi",
    ):
        if max_length is not None or min_length > 1:
            raise NotImplementedError(
                "Segmentação com restrição de comprimento (min_length/max_length) não é suportada em wtpsplit_onnx."
            )
        if isinstance(text_or_texts, str):
            return next(
                self._split(
                    [text_or_texts],
                    threshold=threshold,
                    stride=stride,
                    block_size=block_size,
                    batch_size=batch_size,
                    pad_last_batch=pad_last_batch,
                    weighting=weighting,
                    remove_whitespace_before_inference=remove_whitespace_before_inference,
                    outer_batch_size=outer_batch_size,
                    paragraph_threshold=paragraph_threshold,
                    strip_whitespace=strip_whitespace,
                    do_paragraph_segmentation=do_paragraph_segmentation,
                    verbose=verbose,
                )
            )
        return self._split(
            text_or_texts,
            threshold=threshold,
            stride=stride,
            block_size=block_size,
            batch_size=batch_size,
            pad_last_batch=pad_last_batch,
            weighting=weighting,
            remove_whitespace_before_inference=remove_whitespace_before_inference,
            outer_batch_size=outer_batch_size,
            paragraph_threshold=paragraph_threshold,
            strip_whitespace=strip_whitespace,
            do_paragraph_segmentation=do_paragraph_segmentation,
            verbose=verbose,
        )

    def _split(
        self,
        texts,
        threshold: float | None,
        stride: int,
        block_size: int,
        batch_size: int,
        pad_last_batch: bool,
        weighting: str,
        remove_whitespace_before_inference: bool,
        outer_batch_size: int,
        paragraph_threshold: float,
        strip_whitespace: bool,
        do_paragraph_segmentation: bool,
        verbose: bool,
    ):
        sentence_threshold = threshold if threshold is not None else 0.01

        for text, probs in zip(
            texts,
            self.predict_proba(
                texts,
                stride=stride,
                block_size=block_size,
                batch_size=batch_size,
                pad_last_batch=pad_last_batch,
                weighting=weighting,
                remove_whitespace_before_inference=remove_whitespace_before_inference,
                outer_batch_size=outer_batch_size,
                return_paragraph_probabilities=do_paragraph_segmentation,
                verbose=verbose,
            ),
        ):
            if do_paragraph_segmentation:
                sentence_probs, newline_probs = probs
                offset = 0
                paragraphs = []
                for paragraph in indices_to_sentences(
                    text, np.where(newline_probs > paragraph_threshold)[0]
                ):
                    sentences = []
                    for sentence in indices_to_sentences(
                        paragraph,
                        np.where(
                            sentence_probs[offset : offset + len(paragraph)] > sentence_threshold,
                        )[0],
                        strip_whitespace=strip_whitespace,
                    ):
                        sentences.append(sentence)
                    paragraphs.append(sentences)
                    offset += len(paragraph)
                yield paragraphs
            else:
                sentences = indices_to_sentences(
                    text, np.where(probs > sentence_threshold)[0], strip_whitespace=strip_whitespace
                )
                yield sentences


__all__ = ["SaT"]
