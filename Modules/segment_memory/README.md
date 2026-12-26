# segment_memory — avaliação de segmentadores

Status desta etapa: **benchmark apenas**. Nenhum segmento é escrito no grafo.

O bake-off compara quatro recortes de fronteira em texto conversacional PT-BR:

| Adaptador | Como funciona |
|---|---|
| `heuristic` | recorte usado hoje pela triagem (`memory_triage.split_segments`) |
| `segtok` | segmentador de regras, já instalado no ambiente |
| `sat_1l_sm` / `sat_3l_sm` | SaT (wtpsplit): classificador de fronteira treinado, 85 idiomas, ONNX CPU |
| `pysbd` | **não suporta português** na versão 0.3.4 — adaptador reporta indisponível |
| `e5_boundary_loo` | janelas locais incorporadas por E5 + classificador linear, avaliado em leave-one-out |

## Executar

```bash
.conda/bin/python scripts/run_segmentation_bakeoff.py \
  --pysbd-path /tmp/opencode/segbench-deps \
  --report Modules/segment_memory/benchmark_report.json
```

`--pysbd-path` é opcional: sem ele o adaptador é ignorado com aviso. Para
instalar o `pysbd` de forma isolada:

```bash
.conda/bin/python -m pip install --target /tmp/opencode/segbench-deps pysbd
```

O SaT roda pela versão ONNX-only embutida em
`Modules/segment_memory/wtpsplit_onnx/` (`onnxruntime` + `tokenizers`),
portada do wtpsplit 2.2.3 e sem `transformers`/`torch`. Os pesos ficam
locais em `Modules/Models/sat-3l-sm/` (ONNX + config) e
`Modules/Models/tokenizer-xlm-roberta-base/` (tokenizer.json). O runtime
não acessa a rede: para outros modelos de desenvolvimento (ex.: `sat-1l-sm`
no bake-off), defina `AVA_SAT_MODEL_DIR`/`AVA_SAT_TOKENIZER_DIR` ou
`AVA_SAT_ALLOW_DOWNLOAD=1` explicitamente.

O `--model-dir` aponta para `Modules/Models/multilingual-e5-small`, que já contém
o tokenizador e o ONNX int8 usados em produção.

## Corpus e métrica

`Modules/segment_memory/fixtures/segmentation_ptbr.json` contém 50 turnos
(30 pontuados + 20 sem pontuação) com fronteiras marcadas por `‖`. As anotações
são **preliminares** (autoria interna, sem revisão humana), incluindo casos
difíceis: abreviações, versões, decimais, listas, aspas, marcadores discursivos
e frases sem pontuação.

A métrica é F1 de **fronteira**, por offset de caractere, com tolerância de 2
caracteres para diferenças de pontuação/espaço. Segmentadores diferentes
conservam a pontuação de formas distintas; comparar texto exato penalizaria
isso. Também é reportado F1 macro por turno.

O resultado orienta a escolha do segmentador; não é uma medição de precisão
definitiva. A precisão de alta exigência depende de revisão humana do corpus.

## Resultado (100 turnos, tolerância 2)

Corpus: 55 turnos pontuados + 45 sem pontuação (estilo transcrição).

| Segmentador | Todos (F1) | Pontuados (F1) | Sem pontuação (F1) |
|---|---:|---:|---:|
| `sat_3l_sm`, limiar 0,1 | **0,861** | **0,991** | **0,718** |
| `sat_1l_sm`, limiar 0,1 | 0,776 | 0,981 | — |
| `segtok` | 0,658 | 0,971 | 0,000 |
| `heuristic` (atual) | 0,510 | 0,800 | 0,000 |
| `e5_boundary_loo` | 0,405 | 0,602 | 0,000 |

Com limiar padrão 0,5 o SaT fica conservador demais em texto sem pontuação;
0,1 é o ajuste que equilibra os dois estilos. A varredura do limiar é
diagnóstica (feita no próprio conjunto de avaliação).

**Atenção:** os limiares foram escolhidos observando o próprio conjunto de
avaliação — são números diagnósticos, não generalização.

## Adaptadores LoRA pt-BR

O repositório do SaT publica adaptadores prontos para `pt` (`ud`, `opus100`,
`legal-laws`; não há `ted2020/pt`). Eles são carregados com
`SatSegmenter(..., model_name="sat-3l", style_or_domain="ud", language="pt")` e
rodam em PyTorch, não ONNX.

No corpus original de 50 turnos (antes da expansão):

| Adaptador | Limiar | Todos | Pontuados | Sem pontuação |
|---|---:|---:|---:|---:|
| base `sat-3l-sm` | 0,1 | **0,910** | **0,991** | **0,809** |
| LoRA `ud/pt` | 0,2 | 0,816 | 0,972 | 0,567 |
| LoRA `opus100/pt` | 0,5 | 0,725 | 0,952 | 0,182 |
| LoRA treinado no corpus | 0,3 | 0,857 | 0,952 | 0,698 |

O LoRA treinado viu 40 desses 50 turnos, então o número é otimista. Com o
corpus ampliado para 100 turnos, os **50 turnos novos** são todos inéditos para
ele e dão a comparação justa:

| Segmentador (50 turnos inéditos) | Todos | Pontuados | Sem pontuação |
|---|---:|---:|---:|
| `sat_3l_sm`, limiar 0,1 | **0,815** | **0,990** | **0,642** |
| LoRA treinado no corpus, limiar 0,3 | 0,718 | 0,928 | 0,476 |

Conclusão: o modelo base `sat-3l-sm` continua vencendo com folga; o LoRA
treinado no nosso corpus não generaliza para os novos turnos e não compensa
o custo de treino. Os adaptadores prontos vêm de texto formal (UD, OPUS).

Um LoRA treinado no nosso próprio corpus pode ser preparado com:

```bash
.conda/bin/python scripts/prepare_sat_lora_data.py --out /tmp/opencode/sat-lora-ptbr-data.pth
```

O treino usa `wtpsplit/train/train_lora.py` com versões antigas de
`transformers`/`numpy`, por isso precisa de um venv isolado (o config versionado
está em `Modules/segment_memory/configs/lora_ptbr_config.json`):

```bash
.conda/bin/python -m venv --system-site-packages /tmp/opencode/venv-sat-lora
/tmp/opencode/venv-sat-lora/bin/pip install --no-deps \
  transformers==4.29.2 tokenizers==0.13.3 huggingface_hub==0.25.2 numpy==1.23.5 \
  accelerate==0.19.0 adapters==0.2.1 datasets==2.14.0 pandas==2.0.3 pytz==2023.3 \
  python-dateutil==2.8.2 pyarrow==12.0.1 scipy==1.10.1 scikit-learn==1.2.2 \
  h5py==3.8.0 torchinfo
/tmp/opencode/venv-sat-lora/bin/pip install aiohttp xxhash "dill==0.3.7" wandb
PYTHONPATH=/tmp/opencode/venv-sat-lora/lib/python3.11/site-packages:/tmp/opencode/wtpsplit-deps:/tmp/opencode/segbench-deps:/tmp/opencode/wtpsplit-src \
  /tmp/opencode/venv-sat-lora/bin/python wtpsplit/train/train_lora.py \
  Modules/segment_memory/configs/lora_ptbr_config.json
```

Para avaliar o adaptador local no bake-off:

```bash
PYTHONPATH=/tmp/opencode/wtpsplit-deps .conda/bin/python \
  scripts/run_segmentation_bakeoff.py --wtpsplit-path /tmp/opencode/wtpsplit-deps \
  --only sat --sat-model '' \
  --sat-lora-path /tmp/opencode/sat-lora-ptbr/segment_memory_ptbr/pt \
  --sat-threshold 0.3 --skip-e5
```

## Revisão, descobertas e método

**Revisão humana:** em 2026-12-17 o usuário revisou as 100 separações e
confirmou que todas estão coerentes e corretamente separadas. Antes disso, o
corpus passou por auditoria automática de invariantes (fronteiras dentro do
texto, monotonicidade, ids e textos únicos), que também virou teste.

Descobertas que orientaram a escolha:

1. **Pontuação é o eixo que separa os métodos.** Com pontuação, `segtok` e SaT
   ficam muito próximos (0,971 × 0,991); sem pontuação, `segtok`, a heurística
   atual e o classificador E5 não acertam **nenhuma** fronteira.
2. **O limiar do SaT é o ajuste decisivo.** Com 0,5 ele é conservador em texto
   sem pontuação (F1 0,576 em 50 turnos); com 0,1 sobe para 0,718 em 100 turnos.
   O valor foi varrido no próprio conjunto de avaliação — é diagnóstico.
3. **`sat-3l-sm` vence.** Melhor F1 total (0,861), pontuado (0,991) e sem
   pontuação (0,718). `sat-1l-sm` é mais rápido, mas pior sem pontuação.
4. **LoRA não compensou.** Adaptadores prontos (`ud`, `opus100`) e um LoRA
   treinado no corpus (115 frases, PR-AUC 0,976 internamente) perderam para o
   modelo base. Nos 50 turnos inéditos: base 0,815 × LoRA 0,718. O treino tem
   custo alto de ambiente (versões antigas de `transformers`/`numpy`).
5. **`pysbd 0.3.4` não suporta português.** Idiomas disponíveis incluem `en`,
   `es`, `fr`, `de`, `it`, `ru`, `zh`, `ja`; o adaptador reporta indisponível.
6. **E5 com classificador linear não é suficiente** com o volume atual: poucos
   rótulos positivos por fronteira e nenhuma cobertura sem pontuação.

Método: corpus com marcador `‖`, F1 de fronteira por offset com tolerância de 2
caracteres, relatório separado por estilo (`punctuated`/`unpunctuated`), split
do LoRA por turno (40 treino / 10 validação na primeira rodada) e comparação
final em turnos nunca vistos pelo adaptador. Todos os números são preliminares
até nova rodada com corpus maior e independente.

## Testes

```bash
.conda/bin/python -m unittest discover -s Modules/segment_memory/tests
```

Os testes cobrem parsing do corpus, métrica com/sem tolerância, adaptadores, o
protocolo leave-one-out do classificador E5, a instrumentação do Estágio 0
(colunas de proveniência, `decay_events`/`prune_events`, ledgers e join
átomo↔turno em `test_memory_instrumentation.py`) e o Estágio 1
(segmentação, espinha shadow, funil, expansão em `test_segment_memory_stage1.py`).

## Estágio 1 — Concluído

Arquivos: `segmenters.py`, `context.py`, `verifier.py`, `importance.py`,
`writer.py`, `expander.py`, `shadow_schema.py`, `api.py`,
`tests/test_segment_memory_stage1.py`.

- **Segmentador**: `SatSegmenter` (SaT `sat-3l-sm`, ONNX CPU, limiar 0,1).
- **Espinha**: átomo-pai `source='segment:turn'` (`forgettable=0`), `part_of` →
  pai, `temporal_precedence` entre segmentos, `context_of` para dêiticos
  (dirigido, sem decaimento, peso 0,8, PPR 0,8/0,2).
- **Tabelas shadow**: `segment_shadow`, `segment_shadow_edges`,
  `veto_decisions_shadow`, `atom_usage_shadow`.
- **Funil shadow**: tamanho + hash → veto (opcional) → cosine + CE → insert/update.
- **Expansão**: `part_of` + `context_of` + `temporal_precedence` + `ordinal±1`,
  `role=main|context`, orçamento 3 itens/2400 chars, contexto sem boost.
- **Testes**: 7 testes Stage 1 + 18 testes gerais = 25 OK (1 skip).

## Estágio 2 — Concluído

Arquivos: `writer.py` (`SegmentWriter` estágio 2), `api.py` (`SegmentWriter`
estágio 2), `expander.py` (integração no `/read`), `memory_ops_memory.py`
(expansão pós-rerank), `memory_db.py` (ledger `atom_usage`).

- **Writer `SegmentWriter` (estágio 2)**: 5-10% dos segmentos entram de
  verdade com proveniência completa + espinha; restante continua shadow.
  Nenhum trecho delegado ao LLM.
- **Funil**: tamanho + hash → veto (opcional) → cosine + CE → insert/update.
  Coorte real roda `_store_long_term_text`; resto fica shadow.
- **Expansão no `/read`**: após rerank, antes do orçamento de tokens.
  Para átomos da coorte (`source='segment:%'` com `segment_shadow`), expande
  `part_of` → pai + `context_of` + `temporal_precedence` + `ordinal±1`.
  Contexto entra com `role="context"`, **sem boost de confiança**.
  Orçamento global (3 itens / 2400 chars) aplicado após expansão.
- **Ledger `atom_usage`**: acumula `impression_count`, `surfaced_count`,
  `used_count` por átomo/turno. `answer_usage` pronto para verificador.
- **Testes**: 25 testes do módulo OK (1 skip); expansão injeta contexto
  para coorte, respeita orçamento 3/2400, contexto sem boost.

## Teste histórico (validado)

Script `scripts/test_historical_turns.py` processa 5 turnos reais do histórico
(84 pares em 14 sessões):

- Segmentação SaT `sat-3l-sm` (limiar 0,1) funcionando em conversas reais
- Espinha `part_of`/`temporal_precedence`/`context_of` criada corretamente
- Funil shadow: `too_short` filtrado, `ok`/`shadow`/`ok+cohort` decisões OK
- Expansão no recall: `part_of` → átomo-pai retorna contexto
- **Dedup de átomo-pai**: `text_hash` evita duplicatas em reprocessamento

## Estágio 3 — Concluído

Arquivos: `importance.py` (modelo + treino), `writer.py` (estágio 3: veto
aprendido), `api.py` (carrega modelo do disco + treinador online),
`online_trainer.py` (coletor + treinador periódico),
`scripts/train_segment_importance.py` (treino offline),
`tests/test_importance.py`.

- **Modelo**: LogisticRegression + calibração isotônica, features 8D
  (tamanho, ordinal, dêitico, antecedente, novidade, tópico, papel, idade).
- **Rótulo**: `used` dentro do horizonte H (30 dias); censurado se impressões
  < 3. "Decaiu sem recall" só é negativo se houve exposição plausível.
- **Coorte de controle com IPS** (propensity 0.10) para calibrar sem viés.
- **Treino**: GroupKFold por `turn_id` (sem vazamento), calibração isotônica,
  limiar por custo assimétrico (`COST_FALSE_NEGATIVE=5`).
- **Artefato**: `authority="veto"`, limiar salvo, versão de features,
  fingerprint. Gravado em `Modules/segment_memory/models/importance_v{N}.json`.
- **Integração**: `SegmentWriter` estágio 3 carrega o modelo do disco e aplica
  veto **antes** do gate cosine+CE. Vetos logados em `veto_decisions`.
- **Treinamento online periódico**: `OnlineImportanceTrainer` coleta amostras
  a cada turno (via `atom_usage` + `collect_usage_sample`), re-treina com
  GroupKFold a cada N novas amostras (default 100) ou X horas (default 24),
  grava novo artefato e a API recarrega o modelo automaticamente (carregamento
  quente, sem reiniciar).
- **Testes**: 6 testes do módulo OK; modelo salva/carrega com roundtrip;
  veto logado; feature version declarado.

## Estágio 4 — Concluído

Arquivos: `orchestrator.py` (chamada HTTP ao serviço de segmentos),
`Modules/memory/memory_api.py` (rotas `/segment/process_turn` e `/segment/status`),
`Modules/segment_memory/service.py` (execução real no processo da memória),
`Modules/segment_memory/writer.py` (funil estágio 4),
`Modules/segment_memory/expander.py` + `memory_ops_memory.py` (expansão real),
`Modules/LLM.py` (modo `episode_only`), `memory_models.py` (`MemoryEntry.role`),
`tests/test_stage4.py`.

- **Fluxo de produção**: o orchestrator chama `POST /segment/process_turn`
  no processo da API de memória (que tem `state.lt_db` e o embedder). O
  serviço segmenta, cria o átomo-pai (`source='segment:turn'`,
  `forgettable=0`), roda o funil e grava os segmentos aprovados via
  `_store_long_term_text` (dedup exato/semântico + reranker; `possible_update`
  → update). O LLM fica só para episódio e `task_state` (`episode_only=true`
  no `/memories/extract`) e como backup full se o serviço falhar.
- **Coorte de controle (estágio 4)**: override amostral do veto
  (`AVA_SEGMENT_MEMORY_CONTROL_RATE`, default 0,10) — segmentos vetados que
  entram mesmo assim com `source='segment:control'` para medir falsos
  negativos (IPS). Vetos logados em `veto_decisions`.
- **Espinha no grafo real**: `part_of` (segmento → pai), `contains`
  (pai → segmento), `temporal_precedence` (anterior → seguinte) e
  `context_of` (dêitico → antecedente), todos sem decaimento.
- **Expansão na leitura**: `/read` anexa ao segmento recuperado seus vizinhos
  narrativos (`context_of`, `temporal_precedence`, irmãos do turno por
  `insert_turn_id`+`segment_ordinal`) com `role="context"`, sem boost de
  confiança; o átomo-pai é excluído dos resultados e do contexto.
- **Uso real (rótulo)**: após a resposta, o orchestrator verifica o uso dos
  segmentos recuperados. Só overlap lexical alto vira `used` direto; baixo/zero
  também vai ao juiz LLM em lote (`AVA_SEGMENT_USAGE_JUDGE=1`, teto por turno
  `AVA_SEGMENT_USAGE_JUDGE_MAX=12`) porque paráfrase pode não repetir entidades;
  sem juiz/falha vira `unknown` (nunca negativo). Via `POST /segment/record_usage`
  grava `atom_usage`, incrementa `surfaced_count`/`used_count` e alimenta
  `importance_training_samples` (censurado se impressões < 3).
- **Autoridade**: `veto` — pode pular inserção de segmentos de baixo valor;
  `update` só quando o gate determinístico pede `possible_update`; nada é
  apagado.
- **Flags**: `AVA_SEGMENT_MEMORY=1`, `AVA_SEGMENT_MEMORY_STAGE=4` (default),
  `AVA_SEGMENT_MEMORY_CONTROL_RATE=0.10`, `AVA_SEGMENT_EXTRACT_TIMEOUT=300`.
- **Testes**: 39 testes do módulo OK (1 skip: `pysbd` sem suporte a pt).

## Segmentador ONNX-only (`wtpsplit_onnx/`)

Porta mínima do wtpsplit 2.2.3 para inferência SaT sem `transformers`/`torch`:

- `sat.py` — classe `SaT` (`split`, `predict_proba`), config lida de
  `config.json` via `SimpleNamespace`.
- `extract.py` — `SaTORTWrapper` + `extract` (chunks com stride, CLS/SEP,
  média ponderada dos logits) usando `onnxruntime`.
- `tokenizer.py` — wrapper sobre `tokenizers.Tokenizer` (CLS/SEP/PAD ids,
  `encode_batch` com offsets); lê `tokenizer.json` de
  `Modules/Models/tokenizer-xlm-roberta-base/` por padrão (sem rede).
- `utils.py` — `sigmoid`, `indices_to_sentences`, `token_to_char_probs`,
  `hash_encode`.

Paridade verificada com o wtpsplit original: 100/100 casos do corpus com
fronteiras idênticas (`sat-3l-sm`, limiar 0,1). Dependências: `onnxruntime`
e `tokenizers` (já no `requirements.txt`); os pesos entram no `Models.zip`
via `scripts/local-release.sh`. A partir desta
versão o `segmenters.py` usa o pacote local e `transformers`, `torch`, `skops`,
`mosestokenizer`, `pandas` etc. não são mais necessários para segmentar.

## Próximos passos (Estágio 5+)
- Monitoramento contínuo: juiz LLM sobre amostra de vetos, deriva do score,
  recalibração periódica com dados reais.
- Revisão humana do corpus (100 turnos atuais) e expansão para ~200 turnos.
- Ajuste fino do limiar com dados de uso real acumulados.
