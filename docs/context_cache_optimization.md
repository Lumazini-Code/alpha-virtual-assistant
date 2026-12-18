# Otimização de cache de prompt e economia de tokens

Base: medição no banco de sessões (`Modules/session/db/ava_sessions.db`, 8.857 chamadas)
e comparação com o opencode (`packages/core/src/session/`). Execução em etapas: cada
etapa só começa após confirmação da anterior.

## Diagnóstico em uma linha

O cache cobre só o prefixo estático (system prompt + tools, ~35 k tokens); o resto da
conversa é relido a cada passo porque blocos dinâmicos são anexados ao **system prompt**
(mensagem 0), e qualquer mudança na mensagem 0 invalida o match byte-a-byte de tudo que
vem depois.

## Medição (loop principal)

| Métrica | Valor |
|---|---|
| Input total | 797,5 M tokens |
| Cache read | 674,8 M (84,6%) |
| Não-cacheado | 98,7 M |
| Passos com ratio < 0,5 | 755 de 2.746 → 93,8 M dos 98,7 M |
| Runs de ≥3 passos seguidos com ratio < 0,5 | 51 runs, 631 passos → 81,3 M |

Quebra por causa:

| Causa | Passos | Não-cacheado | Média/passo |
|---|---|---|---|
| normal | 2.578 | 74,3 M | 28,8 k |
| quebra no meio do turno | 117 | 10,2 M | 87,4 k |
| quebra na virada de turno | 34 | 6,6 M | 194 k |
| TTL expirado (>120 s) | 43 | 6,3 M | 147 k |
| troca de modelo | 4 | 0,8 M | 201 k |

Por modelo: `deepseek-v4.1-flash-1214` = 96,6% de cache; `muse-ember:free` = 48,8%;
`deepseek-1017` = 25,4%; `nemotron:free` = 46,8%. Nos modelos free/1017 o
`cache_read` fica travado em ~35 k enquanto o prompt cresce até 300 k — o tamanho exato
do prefixo estático.

## Causa raiz no código

`orchestrator.py` monta um único `system_prompt` e anexa blocos dinâmicos nele:

- `7582` recall pré-loop, `7596` aviso de memória, `7607` task state
- `8584`, `8619`, `8649` — `history[0] = {"role": "system", "content": system_prompt}`
  a cada step (step recall, step tools, step skills)

O comentário "append-only: o prefixo cacheável não muda" está errado: o system prompt é a
mensagem 0, então anexar no fim dele muda a mensagem 0 e invalida tools + histórico.

O opencode faz o oposto: system prompt estático (`context.ts:270`) e cada atualização de
instrução vira uma **mensagem `system` cronológica no meio do transcript**
(`instruction-state.ts:89` → `runner/to-llm-message.ts:387`).

## Etapa 1 — Tirar todo bloco dinâmico do system prompt (P0)

Separar `_tools_system_prompt` em duas saídas:

- `static_prompt`: persona, base prompt, AGENTS.md baseline+deltas, catálogo de skills,
  catálogo Code Mode, resumo de compactação.
- `dynamic_tail`: recall pré-loop, task state, tool tips, plans hint, matched skills,
  aviso de memória.

O `dynamic_tail` vira uma mensagem `{"role":"system","content":...}` **no fim** do
histórico, não em `history[0]`. O system prompt passa a ser idêntico entre turnos e entre
steps.

Aceite: dois turnos consecutivos da mesma sessão produzem o mesmo `messages[0]`; o
`cache_read` do primeiro step de um turno novo cobre o prompt anterior inteiro (ratio
> 0,9 no modelo com cache implícito).

## Etapa 2 — Step recall / step tools / step skills como entradas cronológicas (P0)

Em vez de `system_prompt += ...; history[0] = ...`, gravar o bloco como entrada
`synthetic` no store (ou manter uma lista `step_blocks` do turno) e reanexar **na
posição em que nasceu**, depois dos tool results daquele step. O prefixo até o último tool
result continua válido; o bloco novo só invalida o que vem depois dele.

Aceite: num turno com step recall, o `cache_read` do step seguinte cobre tudo até o
último tool result anterior (não cai para o tamanho do prefixo estático).

## Etapa 3 — Histerese na janela do modo conversacional (P1)

`build_working_context` (`Modules/session/context.py:160`) faz `turns[-max_turns:]` — a
janela desliza todo turno e o primeiro elemento muda, quebrando o prefixo na mensagem 1.
Trocar por janela ancorada: mantém 8 turnos, só corta para 6 quando estourar o orçamento
(mesma lógica de `_bound_request_images`).

Aceite: a quebra na virada de turno (34 passos / 6,6 M) cai para perto de zero em sessões
com > 6 turnos.

## Etapa 4 — `cache_control` explícito para famílias Anthropic (P1)

Hoje só mandamos `x-session-affinity` (`Modules/LLM.py:584`), que o OpenRouter ignora
para cache. Para Claude via OpenRouter o cache é explícito: marcar
`cache_control: {"type":"ephemeral"}` no último bloco do system e na última mensagem,
gate por família do modelo. Para DeepSeek/OpenAI o cache é implícito e já funciona.

Aceite: request para modelo Anthropic carrega os breakpoints; request para DeepSeek não
muda (sem campo extra).

## Etapa 5 — Métrica de quebra de cache (P0, instrumentação)

Adicionar contador `cache_break_total{reason=mid_turn|turn|ttl|model_switch}` no ponto
onde o `measured` é gravado (`orchestrator.py:8013`), comparando `cache_read` com o
`prompt` do passo anterior. Sem isso a regressão da Etapa 1 volta sem ninguém ver.

Aceite: `GET /metrics` expõe `ava_cache_break_total` com os quatro rótulos; um turno
normal não incrementa `mid_turn`.

## Fora de escopo (avaliado, baixo retorno)

- Cache warming (ping keep-alive): 43 passos / 6,3 M por TTL; custa uma chamada por ping.
- Spill de tool output grande: só 18 mensagens de texto passam de 50 k chars (quase todas
  imagens base64, já tratadas pelo orçamento de mídia).

## Referências

- OpenRouter prompt caching: sticky routing, TTL 60 min.
- Anthropic prompt caching: cache posicional, breakpoints `cache_control`.
- opencode: `packages/core/src/session/context.ts`, `instruction-state.ts`,
  `compaction.ts`, `model-request.ts`, `runner/to-llm-message.ts`.
