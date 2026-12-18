"""Tokenizer mínimo baseado em `tokenizers` (sem transformers)."""

from __future__ import annotations

import os
from pathlib import Path

from tokenizers import Tokenizer


def _resolve_tokenizer_path(name_or_path: str | Path) -> str:
    """Resolve `tokenizer.json` a partir de um diretório local ou repo Hugging Face."""
    p = Path(name_or_path)
    if p.is_dir():
        candidate = p / "tokenizer.json"
        if not candidate.exists():
            raise FileNotFoundError(f"tokenizer.json não encontrado em {p}")
        return str(candidate)

    # Repo Hugging Face (ex.: "facebookAI/xlm-roberta-base" ou "sat-3l-sm")
    from huggingface_hub import hf_hub_download

    repo = str(name_or_path)
    if "/" not in repo:
        repo = f"facebookAI/{repo}"
    return hf_hub_download(repo, "tokenizer.json")


class TokenizerWrapper:
    """Adaptador com a interface mínima usada pelo `extract` do wtpsplit_onnx.

    Expõe `cls_token_id`, `sep_token_id`, `pad_token_id`, `cls_token`,
    `sep_token`, `pad_token` e é chamável no formato
    `tokenizer(texts, return_offsets_mapping=True, add_special_tokens=False)`.
    """

    def __init__(self, tokenizer: Tokenizer):
        self._tok = tokenizer

        self.cls_token = "<s>"
        self.sep_token = "</s>"
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"

        self.cls_token_id = self._tok.token_to_id(self.cls_token)
        self.sep_token_id = self._tok.token_to_id(self.sep_token)
        self.pad_token_id = self._tok.token_to_id(self.pad_token)
        self.unk_token_id = self._tok.token_to_id(self.unk_token)

        # Fallbacks para tokenizers XLM-R com nomes ligeiramente diferentes
        if self.cls_token_id is None:
            self.cls_token_id = 0
        if self.sep_token_id is None:
            self.sep_token_id = 2
        if self.pad_token_id is None:
            self.pad_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False):
        return self._tok.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids):
        return self._tok.decode(ids)

    def convert_tokens_to_ids(self, token: str):
        return self._tok.token_to_id(token)

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, int):
            return self._tok.id_to_token(ids)
        return [self._tok.id_to_token(i) for i in ids]

    def __call__(
        self,
        texts,
        return_offsets_mapping: bool = True,
        add_special_tokens: bool = False,
        verbose: bool = False,
        **kwargs,
    ):
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        encodings = self._tok.encode_batch(batch, add_special_tokens=add_special_tokens)

        input_ids = [enc.ids for enc in encodings]
        offset_mapping = [enc.offsets for enc in encodings]

        if single:
            return {"input_ids": input_ids[0], "offset_mapping": offset_mapping[0]}
        return {"input_ids": input_ids, "offset_mapping": offset_mapping}


def load_tokenizer(name_or_path: str | Path = "facebookAI/xlm-roberta-base") -> TokenizerWrapper:
    path = _resolve_tokenizer_path(name_or_path)
    return TokenizerWrapper(Tokenizer.from_file(path))
