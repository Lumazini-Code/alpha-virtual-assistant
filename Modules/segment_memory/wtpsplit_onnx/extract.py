"""Inferência ONNX do SaT sem transformers/torch.

Portado de wtpsplit.extract (MIT) — apenas o caminho subword (SaT / xlm-token)
com `onnxruntime` + `tokenizers`.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from .utils import Constants


class SaTORTWrapper:
    """Wrapper de uma InferenceSession ONNX com a interface usada por `extract`."""

    def __init__(self, config, ort_session):
        self.config = config
        self.ort_session = ort_session

    def __getattr__(self, name):
        assert hasattr(self, "ort_session")
        return getattr(self.ort_session, name)

    def __call__(self, input_ids, attention_mask):
        logits = self.ort_session.run(
            ["logits"],
            {
                "attention_mask": attention_mask.astype(np.float16),
                "input_ids": input_ids.astype(np.int64),
            },
        )[0]
        return {"logits": logits}


def extract(
    batch_of_texts,
    model,
    stride,
    max_block_size,
    batch_size,
    lang_code=None,
    pad_last_batch=False,
    weighting: Literal["uniform", "hat"] = "uniform",
    verbose=False,
    tokenizer=None,
):
    """Calcula logits por token para um batch de textos (SaT / subword ONNX).

    Replica a lógica do `wtpsplit.extract.extract` para `use_subwords=True`
    (model_type contendo "xlm"). Retorna
    `(all_logits, offset_mapping, tokenizer, tokens)`.
    """
    if "xlm" not in model.config.model_type:
        raise NotImplementedError(
            f"wtpsplit_onnx só suporta modelos SaT (xlm-token); model_type={model.config.model_type!r}"
        )

    if tokenizer is None:
        raise ValueError("tokenizer é obrigatório no wtpsplit_onnx")

    tokens = tokenizer(
        batch_of_texts,
        return_offsets_mapping=True,
        verbose=False,
        add_special_tokens=False,
    )
    batch_of_texts = tokens["input_ids"]
    offset_mapping = tokens["offset_mapping"]
    cls_token_id = tokenizer.cls_token_id
    sep_token_id = tokenizer.sep_token_id
    pad_token_id = tokenizer.pad_token_id

    text_lengths = [len(text) for text in batch_of_texts]
    block_size = min(max_block_size, max(text_lengths))
    if block_size > 510:
        overflow_length = block_size - 510
        block_size -= overflow_length  # account for CLS and SEP tokens

    downsampling_rate = getattr(model.config, "downsampling_rate", 1)
    block_size = math.ceil(block_size / downsampling_rate) * downsampling_rate

    num_chunks = sum(math.ceil(max(length - block_size, 0) / stride) + 1 for length in text_lengths)

    input_ids = np.zeros((num_chunks, block_size + 2), dtype=np.int64)
    attention_mask = np.zeros((num_chunks, block_size + 2), dtype=np.float32)
    locs = np.zeros((num_chunks, 3), dtype=np.int32)

    offset = 0
    current_chunk = 0
    for i in range(len(batch_of_texts)):
        for j in range(0, text_lengths[i], stride):
            start, end = j, j + block_size
            done = False

            if end >= text_lengths[i]:
                end = text_lengths[i]
                start = max(end - block_size, 0)
                done = True

            chunk = [cls_token_id] + batch_of_texts[i][start:end] + [sep_token_id]
            input_ids[current_chunk, : len(chunk)] = chunk
            attention_mask[current_chunk, : len(chunk)] = 1

            locs[current_chunk, :] = [i, start, end]
            current_chunk += 1

            if done:
                break

        offset += text_lengths[i]

    assert current_chunk == num_chunks
    n_batches = math.ceil(len(attention_mask) / batch_size)

    all_logits = [
        np.zeros(
            (length, getattr(model.config, "num_labels", 1)),
            dtype=np.float16,
        )
        for length in text_lengths
    ]
    all_counts = [np.zeros(length, dtype=np.float16) for length in text_lengths]

    uses_lang_adapters = getattr(model.config, "language_adapter", "off") == "on"
    language_ids = None
    if uses_lang_adapters:
        raise ValueError("Language adapters are not supported in wtpsplit_onnx (ONNX).")

    if weighting == "uniform":
        weights = np.ones(block_size, dtype=np.float16)
    elif weighting == "hat":
        x = np.linspace(-(1 - 1 / block_size), 1 - 1 / block_size, block_size, dtype=np.float16)
        weights = 1 - np.abs(x)
    else:
        raise ValueError(f"Unknown weighting: {weighting!r}")

    for batch_idx in range(n_batches):
        start, end = batch_idx * batch_size, min(len(attention_mask), (batch_idx + 1) * batch_size)

        batch_input_ids = input_ids[start:end]
        batch_attention_mask = attention_mask[start:end]

        if len(batch_attention_mask) < batch_size and pad_last_batch:
            n_missing = batch_size - len(batch_attention_mask)
            batch_input_ids = np.pad(
                batch_input_ids, ((0, n_missing), (0, 0)), constant_values=pad_token_id
            )
            batch_attention_mask = np.pad(batch_attention_mask, ((0, n_missing), (0, 0)))

        logits = model(
            attention_mask=batch_attention_mask,
            input_ids=batch_input_ids,
        )["logits"]

        logits = logits[:, 1:-1, :]  # remove CLS and SEP tokens

        for i in range(start, end):
            original_idx, start_char_idx, end_char_idx = locs[i]
            n = end_char_idx - start_char_idx
            all_logits[original_idx][start_char_idx:end_char_idx] += (
                weights[:n, np.newaxis] * logits[i - start, :n]
            )
            all_counts[original_idx][start_char_idx:end_char_idx] += weights[:n]

    all_logits = [
        (logits / counts[:, None]).astype(np.float16)
        for logits, counts in zip(all_logits, all_counts)
    ]

    return (
        all_logits,
        offset_mapping,
        tokenizer,
        tokens,
    )
