# Memória por segmentos com importância observada

Data: 2026-12-17. Status: **decisões fechadas; conflito de produção resolvido (§12)**.
Documento canônico no projeto. Cópia de trabalho:
`/home/felipe/.opencode/plan/segment-memory-importance.md`.

Avalia e detalha a proposta de substituir a extração automática de memórias por
LLM com um segmentador semântico cujos segmentos entram diretamente no grafo,
com um limiar derivado do destino posterior desses átomos (pouco/nunca
recuperados e decaídos).

---

## 1. Correção de premissa

A rede neural de triagem **já não escreve nada**: `run_shadow()` grava apenas
`shadow_pred` e respeita `authority="none"`
(`Modules/memory/memory_triage_shadow.py:171-179`). Quem escreve é o LLM
(`Modules/LLM.py:2684-2823`). No holdout selado
(`Modules/memory/models/triage_sealed_final.json`) o logreg tem AUC 0,8347, mas
o limiar colapsa para 0,02 e vira "sempre ADD" — 0 DISCARD, custo igual ao
baseline. A rede deve ser **reaproveitada** como base do estimador de
importância, não descartada.

## 2. Decisões fechadas

1. **Vínculo de contexto = aresta + expansão.** Texto do segmento não é
   reescrito. O vínculo vive em arestas; a história é montada na leitura.
2. **Pai = átomo novo por turno.** Átomo real em `memories`, com `forgettable=0`
   e excluído do recall primário por `source='segment:turn'`. Opcionalmente,
   `episode_id` em `memories` como coluna de proveniência.
3. **`context_of` como tipo de aresta novo**, dirigido, sem decaimento, peso
   0,8 — não reusar `co_activation`. `temporal_precedence` também precisa sair
   da lista de decaimento para preservar a espinha.
4. **Produção: o novo sistema classifica 100% dos trechos e aplica o limiar.**
   O LLM fica só como backup — comandos explícitos, episódio/`task_state` e
   falha do segmentador. A coorte de controle é **instrumento de calibração**
   dos estágios 2–3, desligada na produção: nenhum trecho de produção é
   deixado para o LLM extrair.
5. **Bake-off de segmentação (executado):** corpus ampliado para 100 turnos
   (55 pontuados + 45 sem pontuação). Melhor resultado: SaT `sat-3l-sm` com
   limiar 0,1 — F1 0,991 nos pontuados e 0,718 sem pontuação (total 0,861).
   `segtok` e a heurística não acertam nenhuma fronteira sem pontuação.
   Adaptadores LoRA prontos (`ud`, `opus100`) e um LoRA treinado no corpus
   ficaram abaixo do modelo base: nos 50 turnos inéditos para o LoRA, base
   0,815 > LoRA local 0,718. `pysbd 0.3.4` não suporta português. Detalhes em
   `Modules/segment_memory/README.md`.
6. **Funil de escrita, ativo também em produção:** tamanho + hash exato → veto
   de importância → cosine + CE → insert/update. Decisões vetadas são logadas
   em `veto_decisions`.

## 3. O que a arquitetura já fornece

| Peça | Onde | Uso |
|---|---|---|
| Spine estrutural | `memory_books.py:362-381` | `contains`/`part_of`/`temporal_precedence`, peso 1,0 |
| Vizinhos `main`/`context` | `memory_books.py:602-619` | Contexto recuperado, nunca ativado |
| Irmãos persistidos | `memory_books.py:347-360` | `prev_chunk_id`/`next_chunk_id` + `ordinal` |
| Gate determinístico | `memory_ops_memory.py:410-449` | hash, cosine ≥ 0,87 + CE ≥ 0,90, CE ≥ 0,55 |
| Arestas tipadas por payload | `WriteRequest.link_to`/`link_type` (`memory_models.py:504-505`) | Vínculos sem mexer na camada de grafo |
| Episódio por turno | `memory_db.py:138-158` | `summary` para o texto do átomo-pai |
| Logging de triagem | `memory_triage_sample`, `candidates_json` | Ledger de utilidade |
| Serviço local | `onnxManager.py:719/755/800/1124` | E5, reranker, contrato com `authority` |
| `segtok` instalado | `.conda/.../site-packages/segtok` | Não declarado, não usado |

## 4. Bloqueios confirmados

1. `_split_query_segments` (`memory_search.py:192-248`) é heurístico: quebra
   por pontuação/vírgula/gerúndio, limita a 4 segmentos, hash = `sha1(texto)`
   sem posição/papel/contexto.
2. `apply_decay` (`memory_db.py:609-709`) só sobrescreve `confidence`; a poda
   apaga a linha. Não há auditoria de decaimento.
3. `used_in_answer` (`LLM.py:1860-1882`) marca todo hit de `/read` como usado.
4. `access_count` mistura exposição com uso e é incrementado por `/read`
   internos e hits `related`.
5. `WriteRequest` não leva `turn_id`/`session_id`/`episode_id`; o id escrito é
   transitório em `_add_index` (`LLM.py:2806`).
6. `/read` não expande vizinhos de átomos comuns (só `book_read`); orçamento
   final 3 itens / 2400 chars (`memory_ops_memory.py:1097`).
7. `temporal_precedence` decai (`memory_config.py:483-485`).
8. Não existe coreferência no repo; só instruções no prompt do LLM.

## 5. Evidência do segmento atual

`split_segments()` sobre o exemplo do usuário produz `"Eu fiz um desses uns
dias atrás"` isolado, com `has_deictic=1` e hash que não referencia `"prato X"`.

## 6. Desenho

Subsistema `Modules/segment_memory/` com `README.md`:

- **`segmenter.py`** — offsets, `ordinal`, `role`, dêitico, embedding E5.
  Bake-off com F1 de fronteira; abreviações, decimais, listas, aspas, código,
  marcadores discursivos. Identidade `(turn_id, ordinal, role, texto)`.
- **`context.py`** — átomo-pai por turno (`source='segment:turn'`,
  `forgettable=0`, fora do recall primário), `part_of` → pai,
  `temporal_precedence` → anterior, `context_of` → antecedente. Antecedente
  ambíguo fica sem aresta e com `antecedente=0`.
- **`verifier.py`** — sobreposição lexical alta → `used`; zero → `surfaced`;
  faixa intermediária → juiz LLM, cego ao palpite da heurística. Auditoria
  cega de 10% fora da faixa; medir acordo juiz×heurística. `used_in_answer`
  antigo permanece; campo novo `answer_usage = surfaced|used|unknown`.
- **`importance.py`** — rótulo = uso real em H; censuração quando impressões <
  k; "decaiu sem recall" só é negativo se houve exposição. Coorte de controle
  com IPS **apenas na calibração**; na produção, monitoramento por juiz LLM
  sobre amostra dos vetados, auditoria cega de `answer_usage`, deriva do score
  e recalibração periódica com dados shadow — sem reintroduzir o LLM como
  escritor. Features: tamanho, posição, dêitico, antecedente, novidade,
  tópico, papel, idade da sessão. Limiar calibrado fora da amostra com split
  por sessão.
- **`writer.py`** — funil ativo em produção: `tamanho + hash exato → veto →
  cosine + CE → insert/update`. Decisões vetadas em `veto_decisions`.
- **`expander.py`** — `part_of` + `context_of` + `ordinal±1`, `role=main|context`,
  até 3 itens / 2400 chars, sem boost de confiança no contexto.

Exemplo sem reescrita:

```
[P] átomo-pai do turno (source=segment:turn, forgettable=0)
 ├── [A] "Estávamos conversando sobre aquele prato de comida X..."
 └── [B] "Eu fiz um desses uns dias atrás"   dêitico=1
        part_of → P ; temporal_precedence → A ; context_of → A
```

Recuperar `B` devolve `[A (contexto), B (principal)]` e o modelo monta "A fez o
prato X". Sem antecedente, `B` fica isolado e sua feature derruba a nota.

## 7. Flags (opt-out, documentar no README.md)

| Flag | Default | Função |
|---|---|---|
| `AVA_SEGMENT_MEMORY` | `1` | Ativa subsistema |
| `AVA_SEGMENT_MEMORY_AUTHORITY` | `shadow` | `shadow` → `veto` → `write` |
| `AVA_SEGMENT_MEMORY_CONTROL_RATE` | `0.10` | Coorte de calibração; ignorada em `authority=write` |
| `AVA_SEGMENT_MEMORY_CONTEXT_MAX` | `3` | Vizinhos por lado |
| `AVA_SEGMENT_MEMORY_IMPRESSIONS_MIN` | `3` | Mínimo para rótulo negativo |
| `AVA_SEGMENT_MEMORY_HORIZON_DAYS` | `30` | Janela de utilidade |

## 8. Estágios — um por vez, com confirmação antes de código

### 0 — Instrumentação (sem mudança de comportamento) — EXECUTADO

Arquivos: `memory_db.py`, `memory_models.py`, `memory_ops_memory.py`,
`memory_triage.py`, `LLM.py`,
`Modules/segment_memory/tests/test_memory_instrumentation.py`.

- Colunas aditivas em `memories`: `insert_turn_id`, `insert_session_id`,
  `extractor_version`, `impression_count`, `surfaced_count`, `used_count`,
  `last_recalled_at`, `segment_ordinal`, `context_parent_id`. `episode_id`
  ficou para o Estágio 1 (o pai será um átomo real, não o episódio).
- Tabelas novas: `decay_events`, `prune_events`, `atom_usage`,
  `veto_decisions`, com índices. `apply_decay` grava `conf_before`/`conf_after`/
  `half_life`; a poda grava tombstone antes do `DELETE`.
- `update_access`/`batch_update_access` incrementam `impression_count`
  junto com `access_count` — ainda não há distinção entre exibido e usado.
- `WriteRequest` aceita proveniência e a repassa ao `MemoryDB.insert`.
  `WriteResponse.memory_id` (já existente) agora é copiado para
  `memory_triage_sample.inserted_memory_id` nos caminhos ADD e UPDATE.
- `answer_usage` existe com default vazio; será preenchido pelo verificador.
- `used_in_answer` mantém o significado antigo ("foi exibido") para não
  invalidar o dataset histórico.

**Aceite atendido:** 5 testes novos provam colunas, proveniência, eventos de
decaimento e tombstone após poda, ledgers e o join átomo↔turno. Suíte do módulo:
18 testes OK (1 skip); suíte geral: 209 testes, 1 falha preexistente de DB
read-only (`test_gold_set_is_immutable_and_stratified`).

### 1 — Segmentador + espinha em shadow — EXECUTADO

Arquivos: `Modules/segment_memory/{segmenters,context,verifier,importance,writer,expander,shadow_schema,api,tests/test_segment_memory_stage1}.py`,
`Modules/memory/memory_config.py` (novo tipo `context_of`).

- Segmentador: `SatSegmenter` (SaT `sat-3l-sm`, ONNX CPU, limiar 0,1) — venceu
  o recorte atual e LoRA nos 100 turnos.
- Espinha por turno: átomo-pai `source='segment:turn'` (`forgettable=0`),
  `part_of` → pai, `temporal_precedence` entre segmentos, `context_of` para
  dêiticos (dirigido, sem decaimento, peso 0,8, PPR 0,8/0,2).
- Tabelas shadow: `segment_shadow`, `segment_shadow_edges`,
  `veto_decisions_shadow`, `atom_usage_shadow` — não tocam grafo real.
- Funil de escrita em shadow: tamanho + hash → veto (opcional) → cosine + CE →
  insert/update. Decisões logadas em `veto_decisions_shadow`.
- Expansão na recuperação: `part_of` + `context_of` + `temporal_precedence` +
  `ordinal±1`, `role=main|context`, orçamento 3 itens/2400 chars, contexto
  sem boost de confiança.

**Aceite atendido:** 25 testes do módulo OK (1 skip); F1 `sat-3l-sm` 0,991
pontuados / 0,718 sem pontuação (100 turnos); espinha cria 4 arestas por
turno; expansão respeita orçamento de contexto.

### 2 — Coorte de calibração + expansão — EXECUTADO

Arquivos: `Modules/segment_memory/{writer,api,expander}.py`,
`Modules/memory/memory_ops_memory.py` (expansão no `/read`),
`Modules/memory/memory_db.py` (ledger `atom_usage`).

- Writer `SegmentWriter` (estágio 2): 5-10% dos segmentos entram de verdade
  com proveniência completa + espinha; restante continua shadow. Nenhum trecho
  delegado ao LLM.
- Funil: tamanho + hash → veto (opcional) → cosine + CE → insert/update.
  Coorte real roda `_store_long_term_text`; resto fica shadow.
- Expansão no `/read` (Estágio 2): após rerank, antes do orçamento de tokens.
  Para átomos da coorte (`source='segment:%'` com `segment_shadow`), expande
  `part_of` → pai + `context_of` + `temporal_precedence` + `ordinal±1`.
  Contexto entra com `role="context"`, **sem boost de confiança**.
  Orçamento global (3 itens / 2400 chars) aplicado após expansão.
- Ledger `atom_usage`: acumula `impression_count`, `surfaced_count`, `used_count`
  por átomo/turno. `answer_usage` pronto para verificador.

**Aceite atendido:** módulo 25 OK; expansão injeta contexto para coorte,
respeita orçamento 3/2400, contexto sem boost.

### 3 — Estimador de importância em modo veto — EXECUTADO

Arquivos: `Modules/segment_memory/importance.py` (modelo + treino),
`Modules/segment_memory/writer.py` (estágio 3: veto aprendido),
`Modules/segment_memory/api.py` (carrega modelo do disco + dedup de átomo-pai
+ treinador online),
`Modules/segment_memory/online_trainer.py` (coletor + treinador periódico),
`scripts/train_segment_importance.py` (treino offline),
`Modules/segment_memory/tests/test_importance.py`.

- Modelo: LogisticRegression + calibração isotônica, features 8D
  (tamanho, ordinal, dêitico, antecedente, novidade, tópico, papel, idade).
- Rótulo: `used` dentro do horizonte H (30 dias); censurado se impressões < 3.
  "Decaiu sem recall" só é negativo se houve exposição plausível.
- Coorte de controle com IPS (propensity 0.10) para calibrar sem viés.
- Treino: GroupKFold por `turn_id` (sem vazamento), calibração isotônica,
  limiar por custo assimétrico (COST_FALSE_NEGATIVE=5).
- Artefato: `authority="veto"`, limiar salvo, versão de features, fingerprint.
- Integração: `SegmentWriter` estágio 3 carrega modelo do disco e aplica veto
  **antes** do gate cosine+CE. Vetos logados em `veto_decisions`.
- **Dedup de átomo-pai**: `process_turn` verifica `text_hash` antes de inserir,
  evitando duplicatas em reprocessamento histórico.
- **Treinamento online periódico**: `OnlineImportanceTrainer` coleta amostras
  a cada turno (via `atom_usage` + `collect_usage_sample`), re-treina com
  GroupKFold a cada N novas amostras (default 100) ou X horas (default 24),
  grava novo artefato e a API recarrega o modelo automaticamente
  (carregamento quente, sem reiniciar).

**Aceite atendido:** 6 testes do módulo OK; modelo salva/carrega com roundtrip;
veto logado; feature version declarado; treinamento online funcional.

### 4 — Produção oficial (inserção 100%) — EXECUTADO

Arquivos: `orchestrator.py` (chamada HTTP ao serviço de segmentos),
`Modules/memory/memory_api.py` (rotas `/segment/process_turn` e `/segment/status`),
`Modules/segment_memory/service.py` (execução real no processo da memória),
`Modules/segment_memory/writer.py` (funil estágio 4),
`Modules/segment_memory/expander.py` + `memory_ops_memory.py` (expansão real),
`Modules/LLM.py` (modo `episode_only`), `memory_models.py` (`MemoryEntry.role`).

- **Substituição do extrator LLM**: em `AVA_SEGMENT_MEMORY_STAGE=4` (default),
  o orchestrator chama `POST /segment/process_turn` no processo da API de
  memória (que tem `state.lt_db` e o embedder). O serviço segmenta, cria o
  átomo-pai (`source='segment:turn'`, `forgettable=0`), roda o funil e grava
  os segmentos aprovados via `_store_long_term_text` (dedup exato/semântico +
  reranker `possible_update` → update). O LLM fica só para episódio e
  `task_state` (`episode_only=true` no `/memories/extract`) e como backup full
  se o serviço de segmentos falhar.
- **Coorte de controle**: no estágio 4 é um override amostral do veto
  (`AVA_SEGMENT_MEMORY_CONTROL_RATE`, default 0,10) — segmentos vetados que
  entram mesmo assim com `source='segment:control'`, para medir falsos
  negativos do limiar (IPS). Vetos sempre logados em `veto_decisions`.
- **Espinha no grafo real**: ao gravar um segmento novo, o serviço cria
  `part_of` (segmento → pai), `contains` (pai → segmento),
  `temporal_precedence` (anterior → seguinte) e `context_of` (dêitico →
  antecedente), todos sem decaimento.
- **Expansão na leitura**: `/read` anexa ao segmento recuperado seus vizinhos
  narrativos (`context_of`, `temporal_precedence`, irmãos do turno por
  `insert_turn_id`+`segment_ordinal`) com `role="context"`, sem boost de
  confiança; o átomo-pai é excluído dos resultados e do contexto.
- **Uso real (rótulo)**: após a resposta, o orchestrator verifica o uso dos
  segmentos recuperados (sobreposição lexical → juiz LLM na faixa ambígua,
  `AVA_SEGMENT_USAGE_JUDGE=1`) via `POST /segment/record_usage`, que grava
  `atom_usage`, incrementa `surfaced_count`/`used_count` e alimenta
  `importance_training_samples` (censurado se impressões < 3).
- **Autoridade**: `veto` — o segmento pode pular inserção de segmentos de
  baixo valor; `update` só quando o gate determinístico pede
  `possible_update`; nada é apagado.
- **Flags**: `AVA_SEGMENT_MEMORY=1`, `AVA_SEGMENT_MEMORY_STAGE=4` (default),
  `AVA_SEGMENT_MEMORY_CONTROL_RATE=0.10`, `AVA_SEGMENT_EXTRACT_TIMEOUT=300`.
- **Segmentador ONNX-only**: `Modules/segment_memory/wtpsplit_onnx/` porta o
  caminho de inferência do SaT para `onnxruntime` + `tokenizers` +
  `huggingface-hub`, sem `transformers`/`torch`/`wtpsplit`. Paridade 100/100
  com o wtpsplit original no corpus. `requirements.txt` troca o bloco wtpsplit/
  transformers por `huggingface-hub`.
- **Testes**: 39 testes do módulo OK (1 skip: `pysbd` sem suporte a pt),
  inclusive com `transformers`/`torch`/`wtpsplit` bloqueados.

**Aceite atendido:** orchestrator integra o segmento no fluxo de extração;
LLM continua para episódio, task_state e comandos explícitos; coorte de
controle mantida para calibração contínua; escrita real e espinha no grafo
cobertas por testes do estágio 4.

## 9. Métricas e gates

| Métrica | Gate |
|---|---|
| F1 de fronteira | acordo com anotação PT-BR |
| Precisão de `context_of` | sem ligações entre contextos distintos |
| Fração de trechos classificados pelo novo sistema em produção | 100% |
| Átomos por 100 turnos | teto acordado |
| `decayed_without_use_rate` | queda vs coorte de calibração |
| Perda de átomos úteis | ≤2%, split por sessão |
| Qualidade de resposta | sem regressão |

## 10. Riscos

- Sinal atrasado; juiz LLM é necessário para o rótulo de uso.
- Sem coorte na produção, a estimativa de falsos negativos depende do juiz
  sobre `veto_decisions` — medir e versionar esse procedimento.
- Exposição ≠ relevância (embedding ruim pareceria lixo).
- Substituição total perderia `UPDATE`/`MERGE`/`CONFLICT`, `task_state` e
  episódio rico — por isso LLM como backup.
- Nenhum segmentador de alta precisão no repo; licença a verificar.
- Novo tipo de aresta entra em `graph_activation.py` e no orçamento do viewer.
- `AGENTS.md` está desatualizado (`SEGMENT_INPUT_DIM=42`; código dá 36; shadow
  default 1 vs README 0): seguir o código.

## 11. Intocável

Livros, compaction, session store, chat template, fluxo `/execute`. Bancos:
só migrações aditivas com backup.

## 12. Resolução do conflito de produção

**Resolvido.** O limiar de importância existe e filtra a entrada em produção —
era a finalidade original do pedido. A objeção levantada era que apenas 10% dos
trechos passassem pelo novo sistema e o LLM fizesse o resto: **não é o desenho
adotado**. Em produção, 100% dos trechos são classificados pelo novo sistema e
o LLM não participa da extração automática.

A coorte de controle é transitória: usada nos estágios 2–3 para calibrar e
medir falsos negativos sem enviesar o estimador; desligada em
`authority="write"`. Sem ela, a calibração e o monitoramento seguem com:

- juiz LLM sobre amostra dos `veto_decisions` → estima o que o limiar perdeu;
- auditoria cega de `answer_usage` fora da faixa ambígua;
- monitoramento de deriva do score e das taxas de decaimento/uso;
- recalibração periódica com dados shadow, nunca com escrita pelo LLM.

## 13. Pontos em aberto

1. Texto do átomo-pai: `summary` do episódio (híbrido) ou prefixo determinístico
   da mensagem — e como evitar dupla injeção com episódios no modo conversacional.
2. Se o juiz LLM vai usar modelo próprio barato ou o modelo da sessão.
3. **Fechado:** o usuário revisou os 100 turnos (55 pontuados, 45 sem
   pontuação) em 2026-12-17 e confirmou que as fronteiras estão coerentes.
   Descobertas e método registrados em `Modules/segment_memory/README.md`.
   LoRA pronto (`ud`, `opus100`) e LoRA treinado no corpus não superaram o
   modelo base.
4. Política exata de fallback do LLM: em que condições ele pode escrever em
   produção sem se tornar o escritor de 90% dos trechos.
