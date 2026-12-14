# Context Budget

Medição do prompt usada pela compactação. Em vez de recontar o prefixo inteiro
por caracteres a cada turno, o módulo aproveita o `usage` que o provider já
devolveu na última resposta e estima por caracteres apenas o que veio depois.

## Como funciona

1. Cada resposta do modelo grava em `metadata.measured` da mensagem assistant:
   `prompt`, `cache_read`, `cache_write`, `output`, `reasoning` e `model_ref`.
2. `estimate()` procura o último assistant com `model_ref` igual ao atual.
   - Com anchor: `measured = prompt + cache_read + cache_write`, `estimated` =
     tokens das mensagens posteriores (inclui tool results locais, que o
     provider nunca viu).
   - Sem anchor: `measured = 0`, `estimated` = system prompt + tools + histórico
     + texto do pedido.
3. `model_ref` diferente invalida o anchor: tokenizer e formato do request
   mudam com o modelo.

`usage` marcado `estimated=True` pelo backend (`LLM.py:_approx_usage`) nunca
vira anchor — não é medição do provider.

## Uso

```python
from Modules.session.context_budget import estimate, measured_metadata

anchor = measured_metadata(message.get("_usage"), model_ref)
estimate_result = estimate(
    store.load_messages(sid),
    model_ref=model_ref,
    system_prompt=system_prompt,
    tools_schema=tools_schema,
    extra_text=req.input,
)
total = estimate_result.total  # measured + estimated
```

## Ceiling

`ceiling(limit, buffer)` devolve o maior request aceitável:
`input_window - max(window * buffer, 16k)`, com `input_window = min(input, context)`.
Janela desconhecida devolve `None` — sem compactação proativa, apenas
recuperação de overflow. O catálogo `Manager/assets/model_limits.json` vem do
models.dev (`scripts/build_model_limits.py`); `AVA_MODEL_CONTEXT_TOKENS` e
`AVA_MODEL_INPUT_TOKENS` o sobrescrevem.

## Flags

- `AVA_CONTEXT_BUDGET=1` (padrão) — usa medição ancorada. `0` reverte à
  estimativa integral por caracteres.
- `AVA_CONTEXT_RESERVE=0.15` (padrão) — folga antes de compactar; aceita
  fração, tokens ou percentual (`20%`).
