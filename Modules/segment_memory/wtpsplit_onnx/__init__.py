"""Versão enxuta do wtpsplit/SaT para inferência ONNX sem transformers/torch.

Portada do wtpsplit 2.2.3 (MIT) apenas no caminho usado pelo segment_memory:
`SaT.split(text, threshold=...)` com `onnxruntime` + `tokenizers`.
"""

from .sat import SaT

__all__ = ["SaT"]
