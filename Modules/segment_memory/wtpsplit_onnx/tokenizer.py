"""Tokenizer mínimo baseado em `tokenizers` (sem transformers)."""

from __future__ import annotations

import os
from pathlib import Path

from tokenizers import Tokenizer


_MODELS_DIR = Path(__file__).resolve().parents[2] / "Models"


def _local_tokenizer_dir(name_or_path: str | Path) -> Path | None:
    """Diretório local do tokenizador (sem rede). `Modules/Models/*` por padrão."""
    p = Path(name_or_path)
    if p.is_dir():
        return p
    candidates: list[Path] = []
    env = os.getenv("AVA_SAT_TOKENIZER_DIR", "").strip()
    if env:
        candidates.append(Path(env))
    raw = str(name_or_path)
    if raw in ("facebookAI/xlm-roberta-base", "xlm-roberta-base",
               "tokenizer-xlm-roberta-base"):
        candidates.extend([
            _MODELS_DIR / "tokenizer-xlm-roberta-base",
            _MODELS_DIR / "xlm-roberta-base",
        ])
    else:
        candidates.append(_MODELS_DIR / raw)
        if "/" in raw:
            candidates.append(_MODELS_DIR / raw.rsplit("/", 1)[-1])
    for cand in candidates:
        if cand.is_dir() and (cand / "tokenizer.json").exists():
            return cand
    return None


def _resolve_tokenizer_path(name_or_path: str | Path) -> str:
    """Resolve `tokenizer.json` a partir de um diretório local.

    O runtime NÃO baixa modelos: o padrão é `Modules/Models/tokenizer-xlm-roberta-base`
    (ou `AVA_SAT_TOKENIZER_DIR`). Download via huggingface-hub só com
    `AVA_SAT_ALLOW_DOWNLOAD=1` (opt-in de desenvolvimento).
    """
    local = _local_tokenizer_dir(name_or_path)
    if local is not None:
        candidate = local / "tokenizer.json"
        if not candidate.exists():
            raise FileNotFoundError(f"tokenizer.json não encontrado em {local}")
        return str(candidate)

    if os.getenv("AVA_SAT_ALLOW_DOWNLOAD", "0") != "1":
        wanted = _MODELS_DIR / "tokenizer-xlm-roberta-base"
        raise FileNotFoundError(
            f"tokenizer local não encontrado para {name_or_path!r}. "
            f"Coloque tokenizer.json em {wanted} (ou defina AVA_SAT_TOKENIZER_DIR)."
        )

    # Fallback explícito de desenvolvimento (ex.: bake-off com modelos do hub).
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
