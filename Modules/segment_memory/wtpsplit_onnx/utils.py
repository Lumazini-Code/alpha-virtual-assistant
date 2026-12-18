"""Utilitários mínimos para inferência ONNX do SaT (sem transformers/torch).

Portados de wtpsplit.utils (MIT) — apenas o necessário para o caminho de
inferência com subword tokenizer (modelos SaT / xlm-token).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import List

import numpy as np

PRIMES = [31, 43, 59, 61, 73, 97, 103, 113, 137, 149, 157, 173, 181, 193, 211, 223]


class _Constants:
    NEWLINE_INDEX = 0
    AUX_OFFSET = 1


Constants = _Constants()


def sigmoid(x):
    return 1 / (1 + np.exp(-x.astype(np.float32)))  # fp32 for better precision


def hash_encode(encoding, num_hashes=8, num_buckets=8192):
    """Usado apenas por modelos de caracteres (BertChar); mantido por completude."""
    if num_hashes > len(PRIMES):
        raise ValueError(f"`num_hashes` must be <= {len(PRIMES)}")

    hash_ids = np.zeros((len(encoding), num_hashes), dtype=np.int64)
    for i in range(num_hashes):
        shard_ids = (encoding + 1) * PRIMES[i]
        hash_ids[:, i] = shard_ids % num_buckets

    return hash_ids


def indices_to_sentences(text, indices, strip_whitespace=False):
    sentences = []

    offset = 0
    idx = 0
    for idx in indices:
        idx = idx + 1
        while idx < len(text) and text[idx].isspace():
            idx += 1

        sentence = text[offset:idx]
        if strip_whitespace:
            sentence = sentence.strip()

        if len(sentence) > 0:
            sentences.append(sentence)

        offset = idx

    if idx != len(text):
        last_sentence = text[idx:]
        if strip_whitespace:
            last_sentence = last_sentence.strip()

        if len(last_sentence) > 0:
            sentences.append(last_sentence)

    return sentences


def get_token_spans(offsets_mapping, tokens, special_tokens):
    valid_indices = np.array(
        [idx for idx, token in enumerate(tokens) if idx < len(offsets_mapping) and token not in special_tokens]
    )
    valid_offsets = np.array(offsets_mapping)[valid_indices]
    return valid_indices, valid_offsets


def token_to_char_probs(text, tokens, token_logits, special_tokens, offsets_mapping):
    """Map from token probabilities to character probabilities (portado do wtpsplit)."""
    char_probs = np.full((len(text), token_logits.shape[1]), -np.inf)

    valid_indices, valid_offsets = get_token_spans(offsets_mapping, tokens, special_tokens)
    if len(valid_indices) == 0:
        return char_probs

    char_probs[valid_offsets[:, 1] - 1] = token_logits[valid_indices]

    return char_probs


@dataclass
class LabelArgs:
    newline_remove_prob: float = 1.0
    auxiliary_remove_prob: float = 0.5
    hyphen_remove_prob: float = 0.9
    newline_whitespace_prob: float = 0.99
    hyphen_smooth_prob: float = 0.9
    newline_chars: List[str] = field(default_factory=lambda: ["\n"])
    auxiliary_chars: List[str] = field(default_factory=lambda: [])
    hyphen_chars: List[str] = field(default_factory=lambda: ["-", "‐"])
    use_auxiliary: bool = False
    custom_punctuation_file: str = None
