# Plano da v1 — extrator/rede de triagem de memórias

## 1. Arquitetura (plano original)

Entrada e busca. Para cada trecho novo, é feita a busca de memórias relacionadas, como hoje. As memórias chegam já vetorizadas pelo mesmo encoder, token a token, e entram logo depois dele. Um hash pula trechos da entrada idênticos a uma memória.

Encoder. LFM2.5-Encoder-350M, apenas para extração de features.

Blocos. Os tokens de todos os trechos e memórias passam por 4 blocos sequenciais, cada um com:

* self-attention sobre tudo
* feed-forward.

Tudo roda em uma única passada. A sequência leva um embedding de tipo (trecho ou memória), a identificação do item de cada token e a posição apenas nos trechos novos.

Cabeça de ação. Attention pooling próprio, depois LayerNorm → Linear → GELU → Linear → 3 logits (ADD, DISCARD, MERGE). Se a maior probabilidade ficar abaixo do limiar, é NOOP.

Cabeça de ponteiro. Attention pooling próprio para trechos e memórias, projeção, produto escalar escalado e sigmoid por par.

* Cada trecho com MERGE pode apontar para várias memórias e trechos anteriores.
* Se nenhum par passar do limiar, é NOOP.
* MERGE é bloqueado quando não há memória nem trecho anterior.
* Para as memórias, usa a saída do último bloco.

Memórias. Não passam pela cabeça de ação. Se forem apontadas, recebem MERGE; caso contrário, ficam intactas (NOOP). Nunca são descartadas.

Grupos. Itens ligados entre si formam um grupo de unificação.

Treino. Supervisionado com pares contrastivos: a mesma frase com memórias diferentes e rótulos diferentes. A perda é a entropia cruzada da ação mais a entropia cruzada binária dos pares, esta só nos trechos com MERGE. Os limiares de ação e de ponteiro são calibrados na validação.

Ordem dos experimentos. Primeiro, encoder congelado e 2 blocos como linha de base. Depois, 4 blocos e, por último, as camadas finais do encoder liberadas, mudando uma coisa por vez.

---

## 2. Escopo e decisões tomadas

**O que a v1 é.** Uma rede de **decisão** (ADD / DISCARD / MERGE + ponteiro), não um gerador de texto. O LLM continua extraindo o fato e produzindo o texto; a rede escolhe a ação e os alvos. Um **LLM externo fará a unificação dos grupos MERGE depois** — a v1 só emite os ponteiros, não reescreve o texto unificado. Isso fecha a lacuna de geração sem exigir uma cabeça nova.

**Onde roda.** Só **treino/offline por enquanto**. Não há integração com `onnxManager`, shadow em produção nem container de serving nesta etapa. O encoder de 350M fp32 (~1,4 GB) não cabe no container `ava` de 2 GB junto do resto, e o serving fica para depois de medir latência.

**Mapeamento de rótulos** (o espaço da v1 tem 3 logits; o extrator atual tem 6 ações):

| Rótulo do extrator | Mapeamento na v1 |
|---|---|
| `ADD` | `ADD` |
| `UPDATE` (com alvo) | `MERGE` apontando para o alvo |
| `NOOP` **com alvo** | `MERGE` apontando para o alvo |
| `NOOP` **sem alvo** | `DISCARD` |
| `MERGE` | `MERGE` (vários alvos possíveis em `proposed_targets`) |
| `DISCARD` | `DISCARD` |
| `CONFLICT` | fora da v1 (0–1 linha medida) |
| `KEEP` | não é ação (rótulo auxiliar de gold/cabeça A) |

O `NOOP` da v1 (por limiar de confiança) é **abstenção**, não a classe `NOOP` do teacher. Confundir os dois faria a rede chamar de "redundante" tudo que é incerto.

**Hash skip.** Manter o dedupe exato por `segment_hash` como pré-filtro determinístico em produção. Trechos idênticos a uma memória devem ser **excluídos do treino e da avaliação**, senão o modelo aprende o caso trivial e a métrica fica otimista.

**Grupos de unificação.** Ainda não existe coluna de grupo/superseded no banco. A v1 só produz os ponteiros; a semântica de escrita do grupo (bloco? supersessão? multi-update) é trabalho separado, dependente do LLM externo.

---

## 3. Inventário de código: o que fica e o que vai

| Arquivo | Ação | Motivo |
|---|---|---|
| `Modules/memory/memory_triage.py` | **Preservar** | Log, `split_segments`, `align_evidence`, gold, stats, supressão |
| `Modules/memory/memory_db.py` | **Preservar + colunas** | `memory_triage_turn.candidates_json`, `sequence_reduced`, `encoder_version` |
| `Modules/memory/memory_triage_shadow.py` | **Preservar, estender depois** | Já suporta `unit`; adicionar `unit="sequence"` e `pointers` quando houver serving |
| `Modules/memory/memory_api.py` | **Preservar** | Rotas `/triage/*` continuam; mudam só os payloads no futuro |
| `Modules/onnx_client.py` | **Preservar, estender depois** | Campos opcionais de sequência |
| `Modules/LLM.py` | **Preservar, mudança pequena** | Hook, probes, gate e coleta de candidatos (até 24) continuam; gravar snapshot completo |
| `scripts/triage_gold_review.py` | **Preservar** | Já revisa segmento + múltiplos alvos |
| `scripts/triage_dataset_audit.py` | **Preservar, estender** | Gate de dados: cobertura por classe/sessão/ponteiro/gold |
| `Modules/memory/memory_triage_features.py` | **Substituir** | Virar `memory_triage_seq.py`: tokens, máscaras, `type_id`/`item_id`/`position_id`, versão e fingerprint |
| `scripts/train_memory_triage.py`, `train_memory_triage_segment.py` | **Substituir** | Novo `scripts/train_memory_triage_v1.py` em PyTorch |
| — | **Portar funções úteis** | `load_rows` (gold com chave composta por banco), `dedupe` (gold > rótulo > live/probe/replay), `split_grouped` (sessão nunca nos dois lados), `_auc`/`_report`, `_cost_threshold`, `fit_temperature`, `parity_check` |
| `Modules/memory/memory_triage_seq.py` | **Criado (passo 2)** | Builder único stdlib: episódios, mapeamento de ações, matching de ponteiro por faixa/id, tokenização hasheada, `split_grouped` |
| `Modules/memory/memory_triage_model.py` | **Criado (passo 2)** | Fatia torch: embedding de bucket + tipo/item/posição, 2 blocos, pooling próprio por cabeça, ponteiro, `collate`/`triage_loss` |
| `scripts/export_triage_dataset.py`, `scripts/train_memory_triage_v1.py` | **Criados (passo 2)** | Export JSONL + treino/CV da fatia (`.venv-triage`, `requirements-train.txt`) |
| cache de embeddings | Criar (passo 3) | Precompute content-addressed do encoder real |

O código de treino atual é substituível; as funções acima não — elas codificam medições já feitas (colisão de `sample_id` entre escopos, ordem do dedupe, custo assimétrico, split por sessão).

---

## 4. Base real (banco de produção)

O banco do repositório está velho (2 sessões, 44 turnos). A instalação em uso é
`/home/felipe/.local/opt/alpha-ai/Modules/memory/db/`, com 4 escopos
(`general`, `alpha_ai`, `borealis_ii`, `lumazini_tech`).

Medido com o mesmo `load_rows` + `dedupe` do treino atual:

| Métrica | Valor |
|---|---:|
| Linhas no log | 7.850 |
| Linhas após dedupe | 7.118 |
| Segmentos (turno + hash) | 1.156 |
| Turnos | 176 (~135 `live`, 37 só replay) |
| Sessões | 33 |
| Segmentos por turno | 6,57 |
| Segmentos com rótulo | 1.145 (546 duros + 599 do gate) |
| Segmentos com alvo de ponteiro | 186 (980 pares; 55 alvos fora dos candidatos) |
| Gold | 518 linhas, **91 segmentos, 13 sessões** (ADD 316 / DISCARD 179 / UPDATE 23 → MERGE) |
| Candidatos por turno em produção | mediana 18,5; média 15,8; máx 24 |
| Memórias | 582 (49.689 chars ≈ 13,8k tokens) |
| Hashes de segmento únicos | 1.119 |

Rótulos no nível do **segmento** (não da linha):

| Rótulo | Segmentos |
|---|---:|
| ADD | 911 |
| NOOP | 89 |
| UPDATE | 84 |
| DISCARD | 42 |
| MERGE | 19 |
| segmentos com rótulos mistos (contraste) | 87 |

Depois do mapeamento da §2:

* **ADD ≈ 900** (79%);
* **MERGE ≈ 184** (16%) — com ~4,9 alvos anotados por segmento;
* **DISCARD = 42** (3,6%).

O dataset atual já sustenta um experimento de **sinal**. Não sustenta autoridade de escrita: com 42 DISCARD, cada fold de teste teria ~8 exemplos da classe rara e qualquer "ADD perdido" é ruído.

### 4.1 Auditoria de contrato (passo 0)

`scripts/triage_contract_check.py` roda com a biblioteca padrão e lê os 4 bancos de produção + o session store. Resultado atual:

| Checagem | Estado | Medição | Próxima ação |
|---|---|---|---|
| sequência de produção | **FAIL** | 161/197 turnos incompletos; `n_candidates` mediana 19, gravados 6 | gravar `candidates_json` |
| segmentos e texto | **FAIL** | 24 hashes inválidos (19 por corte em 600 chars, 5 de variante sintética); 48 turnos sem mensagem no session store | texto completo + reconstrução pelo session store |
| espaço de ações | PASS | ADD 970 / MERGE 152 / DISCARD 44; 186 segmentos com alvo; 0 rótulos não mapeados | — |
| alvos do ponteiro | **FAIL** | 980 pares com alvo, 55 alvos fora dos candidatos | gravar conjunto completo de candidatos |
| gold | WARN | ADD 316 / MERGE 23 / DISCARD 179; 91 segmentos, 13 sessões | revisar MERGE literal e espalhar entre sessões |

`python3 scripts/triage_contract_check.py` termina com `exit 1` enquanto houver checagem bloqueante.

### 4.2 Fatia com encoder barato (passo 2) — estrutura validada, sinal nenhum

`scripts/train_memory_triage_v1.py` (torch CPU, `.venv-triage`) treinou a estrutura completa — hashing de tokens + 2 blocos + cabeças de ação/ponteiro — com CV 5-fold group-by-session sobre os 176 episódios exportados. Relatório: `Modules/memory/models/triage_v1_slice_report.json`.

| Métrica (30 épocas) | Fatia | Baseline "sempre ADD"/cosine |
|---|---:|---:|
| Acurácia argmax | 0,614 ± 0,083 | 0,644 ± 0,092 |
| Custo (5×FN) c/ limiar | 0,617 ± 0,186 | 0,356 ± 0,092 |
| ADD perdido (limiar) | 10,3% | 0% |
| Ponteiro Hit@1 | 0,165 ± 0,104 | cosine 0,321 ± 0,079 |
| Folds ganhos vs baseline | 0/5 | — |
| **Autoridade** | **`none`** | — |

Matriz agregada (555 segmentos duros/gold avaliados): recall ADD 317/358 (88,5%), MERGE 20/119 (17%), DISCARD 5/78 (6%) — o modelo colapsa para ADD. Com 3 épocas o quadro era menos ruim (ponteiro Hit@1 0,337 ≈ cosine; custo 0,365 ≈ baseline), ou seja, **overfitting**: a perda de treino cai de 2,48 para ~0,17 e os buckets hasheados decoram o vocabulário das sessões de treino, sem generalizar para sessões novas. Os limiares calibrados nas predições de treino do fold ficaram instáveis (0,03–0,96).

Conclusão do passo 2: **o encanamento está validado** (sequência, máscaras, pooling, ponteiro com alvos resolvidos, CV sem vazamento, métricas) e **o encoder barato não carrega sinal** — o ganho precisa vir do encoder real (passo 3), com parada antecipada por validação interna em vez de épocas fixas. Nenhuma escrita automática sai daqui.

### 4.3 Precompute do encoder real (passo 3)

`scripts/precompute_triage_embeddings.py` + `Modules/memory/memory_triage_cache.py`: 1.499 textos únicos (segmentos + candidatos), 50.177 tokens, **103 MB** em float16 [L, 1024], 135 s de CPU. Segunda execução: **0 computados, 1.499 reaproveitados (0,3 s)** — zero reprocessamento confirmado.

**Armadilha encontrada e corrigida:** o checkpoint foi salvo pelo wrapper `ForMaskedLM` (chaves `lfm2.*`); carregar com `AutoModel` direto ignora o prefixo e inicializa **todos** os pesos aleatoriamente em silêncio (os embeddings sairiam lixo com aparência normal). Correção: carregar via `AutoModelForMaskedLM`, usar o corpo `.lfm2` e **verificar** o embedding contra o safetensors antes de computar — divergiu, aborta.

**Resultado da fatia com encoder real** (congelado + 2 blocos, 20 épocas, relatório `Modules/memory/models/triage_v1_cached_report.json`, 1.273 s):

| Métrica | Encoder real | Hash (30 ep) | Baseline |
|---|---:|---:|---:|
| Acurácia argmax | 0,597 ± 0,116 | 0,614 ± 0,083 | 0,644 ± 0,092 |
| Custo (5×FN) c/ limiar | 0,521 ± 0,179 | 0,617 ± 0,186 | 0,356 ± 0,092 |
| ADD perdido (limiar) | 6,3% | 10,3% | 0% |
| Ponteiro Hit@1 | 0,189 ± 0,124 | 0,165 ± 0,104 | cosine 0,321 ± 0,079 |
| Ponteiro Recall@5 | vence cosine em **5/5 folds** | 5/5 em 3 folds | cosine 0,48–0,79 |
| Folds ganhos vs baseline | 1/5 | 0/5 | — |
| **Autoridade** | **`none`** | `none` | — |

O encoder real muda o perfil, não o veredito: recall de DISCARD sobe de 6% para **41%** e o de MERGE de 17% para 24%, mas o recall de ADD cai de 88% para 74% — sob custo 5×, perder ADD domina e o custo continua pior que "sempre ADD". Limiares ficam estáveis (0,04–0,13, contra 0,03–0,96 do hash). A variância entre folds é enorme (acurácia 0,45–0,78): com 555 segmentos avaliados, protocolo e volume pesam mais que o encoder nesta configuração única, sem tuning nem parada antecipada. O passo 4 (curva de aprendizado) é quem separa "falta dado" de "falta modelo".

### 4.4 Curva de aprendizado (passo 4) — volume não é o gargalo

`scripts/learning_curve_triage.py` (encoder real em cache, batching por comprimento validado: 1,7× mais rápido sem perda mensurável; bf16 autocast rejeitado por ser 4,3× mais lento nesta CPU): 2 seeds × 4 frações × 5 folds, 12 épocas.

| Fração treino | Segmentos rotulados | Acurácia | Custo 5×FN | Baseline | Ponteiro R@5 |
|---:|---:|---:|---:|---:|---:|
| 25% | ~346 | 0,553 ± 0,035 | 0,363 ± 0,086 | 0,354 | 0,697 |
| 50% | ~480 | 0,576 ± 0,081 | 0,380 ± 0,091 | 0,354 | 0,729 |
| 75% | ~700 | 0,558 ± 0,088 | 0,409 ± 0,141 | 0,354 | 0,768 |
| 100% | ~925 | 0,557 ± 0,061 | 0,411 ± 0,126 | 0,354 | 0,708 |

A curva é **plana** para acurácia e **piora** para custo (slope log-log +0,135; extrapolação para o alvo 0,336 não existe — nenhum `n` finito da mesma distribuição atinge). Ou seja: **coletar mais turnos iguais não resolve**. Hipóteses, em ordem:

1. **Teto de rótulo:** o modelo aprende o professor (labels `applied` majoritários + 608 segmentos do gate, enviesados para ADD). Mais dado igual reproduz o teto.
2. **Protocolo:** limiar calibrado nas predições de treino (in-sample) e épocas fixas sem parada antecipada — já apontados nas fatias.
3. **Sequências reduzidas:** o histórico tem mediana de 7 candidatos (top-5 + alvos); produção tem 19. O snapshot completo do logging v2 ainda não acumulou turnos vivos.

Implicação para o gate (§5): volume continua necessário para as classes raras (DISCARD/MERGE), mas a alavanca principal passa a ser **qualidade** — expandir gold humano, acumular turnos `live` com snapshot completo, e corrigir o protocolo (parada antecipada por validação interna, limiar fora da amostra) antes de concluir que "falta dado". Relatório: `Modules/memory/models/triage_learning_curve.json`.

### 4.5 Experimento de rótulos: gate fora, voto entre execuções, protocolo novo

Diagnósticos medidos nos bancos de produção: professor live×replay concorda em **42%** dos segmentos com ambas as execuções; gate × rótulo duro concorda em **60,5%** e 96% dos rótulos do gate são ADD.

Mudanças: (1) builder resolve o segmento por **voto entre execuções** (uma por origem+variante), com concordância/ambiguidade e peso reduzido nos discordantes — 177 segmentos multivoto, concordância média 0,75, 52 ambíguos; (2) treino **sem o gate** como fonte de ação (`--train-sources hard,gold`, novo default); (3) parada antecipada por validação interna por sessão + limiar calibrado fora da amostra.

Experimento controlado (mesmo dataset novo, mesmo protocolo; só muda a fonte):

| | A: só hard/gold | B: todas as fontes |
|---|---:|---:|
| Acurácia | **0,607 ± 0,037** | 0,586 ± 0,080 |
| Custo 5×FN (limiar OOS) | **0,393** | 0,435 |
| Baseline "sempre ADD" | 0,380 | 0,380 |
| ADD perdido | **1,2%** | 3,0% |
| Recall DISCARD | **63%** | 17% |
| Recall ADD | 66% | 79% |
| Recall MERGE | 37% | 40% |
| Ponteiro Hit@1 | 0,219 | 0,248 |
| Tempo (5 folds) | 379 s | 340 s |

O gate estava envenenando DISCARD: treinando com ele, o modelo aprende "quase sempre ADD" (recall DISCARD 17%); sem ele, DISCARD vai a 63% e o custo cai para 0,393 — a 3,5% do baseline, com ADD perdido de 1,2%. Ainda autoridade `none` (1/5 folds; em 3 folds o limiar fora da amostra colapsa para "sempre ADD" e empata o baseline). A parada antecipada também cortou o tempo por fold de ~250 s para ~70 s.

Fila de revisão gold preparada (`scripts/build_gold_queue.py` → `gold_review_queue.jsonl`): **87 segmentos** (37 empates entre execuções + 50 discordantes), prontos para rotulagem humana — a alavanca que destrava o teto de rótulo. O CLI consome a fila na ordem com `review --queue gold_review_queue.jsonl --groups N` (testado: 83/87 disponíveis, 4 já revisados). Uma primeira sessão revisou 17 linhas / 10 segmentos fora da fila (gold total 535 linhas, 101 segmentos, primeiros `MERGE`/`NOOP` humanos). Relatórios: `triage_v1_hardonly_report.json`, `triage_v1_allsources_es_report.json`.

**Revisão completa da fila + retreino (v2).** 87 linhas humanas novas (72/87 segmentos da fila), gold em 174 segmentos. Retreino no protocolo A: acurácia 0,617 (v1: 0,607), custo 0,468 (v1: 0,393; baseline 0,364), ADD perdido 4,6% (v1: 1,2%), autoridade `none` (0/5 folds). O colapso está no MERGE humano: recall 37% → **8%** (10/124) — o modelo não transfere a fronteira MERGE julgada pelo revisor para sessões novas. Confundidor importante: o endpoint de candidatos deduplica por `segment_hash` e devolve **1 candidato por segmento** na revisão, enquanto o treino vê mediana de 7 — o julgamento humano foi feito contra um único candidato, contexto mais pobre que o da decisão real. **Corrigido**: `triage_gold_candidates` agora conta `limit` em segmentos e devolve todas as linhas de par dos segmentos selecionados (deployado e verificado ao vivo: grupos com 3–8 candidatos). Efeito colateral esperado: segmentos revisados no endpoint antigo voltam à fila, porque só 1 linha por segmento tinha sido gravada — a revisão completa agora grava todas.

**Re-revisão com contexto completo + retreino (v3).** Endpoint corrigido (acima) e fila refeita: 785 linhas humanas, gold em 178 segmentos, 74/87 da fila. Retreino A: acurácia 0,571, custo 0,457 (baseline 0,390), ADD perdido 2,7%, ponteiro Hit@1 0,288 (cosine 0,451 no novo conjunto de avaliação), autoridade `none` (0/5). O recall de MERGE humano colapsa para **2%** (3/143): a fronteira MERGE julgada pelo revisor contra o conjunto completo de candidatos não transfere entre sessões nesta configuração — o modelo volta a prever ADD para 125 dos 143 MERGE humanos. O ponteiro melhorou com os alvos humanos corretos (Hit@1 0,19 → 0,29), mas segue abaixo do cosine. Conclusão: contexto completo e volume de gold não eram o gargalo restante; o próximo passo é entender qualitativamente a divergência humano×professor nos MERGE (critério distinto por sessão/tópico?) antes de escalar rótulos ou ajustar hiperparâmetros.

**Experimento 2 — ação binária + MERGE pelo ponteiro: rejeitado.** Cabeça binária ADD×DISCARD (MERGE removido da CE, ponteiro intacto) com limiares calibrados em varredura conjunta de custo na validação interna: acurácia 0,514, custo **0,508** (baseline 0,390), ADD perdido 5,1%, autoridade `none` (0/5). Pior que a cabeça de 3 classes (v1: custo 0,393). Mecanismo: funde MERGE em ADD torna a classe dominante ainda maior (DISCARD recall 60% → 17%), e a calibração conjunta colapsa para "sempre ADD" em 3/5 folds (limiar 0,02) — o ponteiro quase nunca dispara MERGE (12 predições no total). O Hit@1 do ponteiro foi o melhor até aqui (0,317, ainda < cosine 0,451), porque a CE deixou de competir com ele — mas isso não salva a decisão. **Manter a cabeça de 3 classes.**

**Varredura de hiperparâmetros (sobre o cache, centro = v3).** lr 7e-4 / 3e-3, dropout 0 / 0,30, 4 blocos, peso do ponteiro 2× — custo entre 0,392 e 0,429 (baseline 0,390; v3: 0,457), autoridade `none` em todas. Destaques nominais: `ptr2` empata o baseline no custo (0,392) sacrificando o recall de DISCARD (29%); `drop0` vence 2/5 folds e para cedo (133 s). A dispersão entre folds (±0,10 de acurácia) engole as diferenças entre configurações: **hiperparâmetro também não é o gargalo**. O teto continua sendo rótulo/contexto. Relatórios completos em `/tmp/sweep/`; `drop0` e `ptr2` preservados em `Modules/memory/models/`.

**Re-revisão dos MERGE sob critério de identidade + retreino drop0.** O revisor refez os MERGE com o endpoint completo (284 linhas novas, 30 segmentos; gold total 121 segmentos). Alinhamento com o professor melhorou (UPDATE/NOOP/MERGE majoritários em 21/26 dos MERGE humanos com rótulo do professor, contra empate com ADD antes), mas restam casos tópicos na fronteira (ex.: instrução sobre instalador do officeCLI ligada à memória de uso da ferramenta). Retreino `drop0`: acurácia 0,582, custo **0,425 ≈ baseline 0,424** (1/5 folds), ADD perdido 0,75%; recall de MERGE sobe de 2,8% para **17,1%** com os rótulos de identidade — a fronteira ficou mais aprendível, sem bater o baseline. Autoridade segue `none`.

**Semântica do gold simplificada (ADD/MERGE/DISCARD por comparação).** A revisão interativa passou a uma única escolha por candidato: `ADD` (fato novo), `MERGE` (ligado a este candidato — absorve duplicar/atualizar/unificar/conflitar; o conflito entra no MERGE porque os dois fatos são agrupados e a unificação é decidida depois pelo LLM) e `DISCARD` (segmento lixo, com confirmação, vale para o grupo). No builder, o rótulo humano é derivado pela semântica do grupo — não pela maioria das linhas: qualquer alvo gold (`UPDATE/NOOP/MERGE/CONFLICT` legados ou `MERGE` novos) faz o segmento `MERGE` com **os candidatos escolhidos pelo humano como alvos do ponteiro**; todos `DISCARD` → `DISCARD`; só `ADD` → `ADD`. Rótulos antigos (`UPDATE/NOOP/CONFLICT/KEEP`) continuam legíveis.

---

## 5. Quantos dados são necessários

Definições:

* **Mínimo para sinal**: a cabeça de ação bate o baseline "sempre ADD" em custo assimétrico em CV group-by-session, e a cabeça de ponteiro bate o baseline de cosine em P@1. Serve para validar arquitetura e supervisão; **não** dá poder de escrita.
* **Mínimo para autoridade**: mesma métrica, mas com massa suficiente nas classes raras e em sessões independentes para o veredito ser confiável (≥4/5 folds ganhos, margem ≥5% de custo). Ainda em shadow.

Critério usado para as classes raras: ≥20 exemplos por fold de teste (5 folds → ≥100 no total); para treino estável, 3–5x isso.

| Dimensão | Atual | Mínimo p/ sinal | Mínimo p/ autoridade | Gap p/ mínimo |
|---|---:|---:|---:|---:|
| Turnos live | 135 | 400 | 1.200 | 3x |
| Sessões | 33 | 50 | 100 | 1,5x |
| Segmentos rotulados | 1.145 | 2.500 | 6.000 | 2,2x |
| **DISCARD** | **42** | **150** | **500** | **3,6x** |
| **MERGE com alvo** | **184** | **400** | **1.000** | **2,2x** |
| Gold (segmentos) | 91 | 200 | 500 | 2,2x |
| Sessões com gold | 13 | 15 | 30 | 1,2x |

O **gold atual não serve para calibrar a v1 sozinho**: 91 segmentos em 13 sessões, com rótulos ADD 316 / DISCARD 179 / UPDATE 23 (mapeado para MERGE) e **nenhum MERGE literal**.

### Tempo estimado

Ritmo observado: ~11–15 turnos `live` por dia (135 turnos em 12 dias ativos).

| Meta | Turnos adicionais | Tempo no ritmo atual |
|---|---:|---:|
| 400 MERGE (1,05 por turno) | +216 | ~3–4 semanas |
| 2.500 segmentos | +380 | ~4–6 semanas |
| 50 sessões | — | ~1 semana |
| 150 DISCARD (0,24 por turno) | +450 | ~6–8 semanas |
| 200 gold segmentos (5–10/dia) | — | ~3–5 semanas |

* **Mínimo para sinal:** ~2 meses de uso normal; **~3–4 semanas** com as alavancas abaixo ligadas.
* **Mínimo para autoridade:** ~5–6 meses no ritmo natural; **~3 meses** com probe e gold acelerados.

### Alavancas (por ordem de valor)

1. **Probe de segmento** — hoje `AVA_MEMORY_TRIAGE_SEGMENT_PROBE=1`, taxa 8%, máx. 3 segmentos/turno. Subir para 50–100% dos turnos: é a fonte natural de `DISCARD`/`UPDATE`. 150 DISCARD passam de ~450 turnos para ~250 (~3 semanas). Custo: uma chamada extra ao modelo extrator por turno.
2. **Probe contrastivo** — já ligado. Com 184 segmentos-alvo × 16–24 candidatos, o ponteiro ganha ~3–4 mil pares sem novo turno. O que falta é **segmento positivo**, não par.
3. **Gold focado em DISCARD e MERGE** — o CLI `triage_gold_review.py` já faz segmento + múltiplos alvos. Priorizar sessões novas (hoje só 4 sessões têm gold).
4. **Sintéticos/perturbações** — já ligados em 5% dos turnos, máx. 2; ajudam a gerar negativos `DISCARD`, mas são distribuição sintética (peso menor).
5. **Replay** — só para balancear peso, nunca como dado independente (3.401 das 7.118 linhas dedupadas são replay).

### Como medir em vez de chutar

Assim que o export existir, rodar **curva de aprendizado** nos 1.145 segmentos: 25/50/75/100% dos dados, particionado por sessão, 5 seeds, com encoder congelado + 2 blocos. Ajustar uma lei de potência (erro vs. n) e extrapolar o `n` necessário para atingir o custo-alvo. Isso substitui a regra de bolso por um número medido no próprio dataset.

---

## 6. Precompute das memórias

Com o banco de produção:

* 582 memórias, 49.689 chars, ~13,8k tokens;
* 1.119 hashes de segmento únicos, ~28k tokens;
* total ≈ **42k tokens** → em `float16 × 1024`, **~86 MB**.

Um turno de produção = 6,57 segmentos + 16–24 memórias ≈ **550–750 tokens**, dentro dos 8k de contexto do encoder. Não há necessidade de truncar.

Desenho:

* cache **content-addressed**: `sha1(texto) + encoder_version` → `float16 [L, 1024]` em `.npy`/memmap;
* memória editada = hash novo = recálculo automático; sem migração adicional de schema;
* no treino, exportar um diretório `embeddings/` com um arquivo por hash; o encoder roda **uma vez** (congelado) e os 4 blocos treinam em cima;
* **sem GPU nesta máquina** (15 GB RAM, sem NVIDIA): o único experimento viável é encoder congelado + 2/4 blocos. Liberar as camadas finais do encoder fica para quando houver GPU — muda também o gate de dados;
* escala futura: 50k memórias ≈ 2,4 GB fp16 — aí migrar para memmap/int8 ou pré-computar só o recall set.

---

## 7. Sem truncar e sem skew

1. `AVA_MEMORY_TRIAGE_MAX_TEXT_CHARS=0` (hoje 600). A auditoria achou 19 linhas brutas (9 após dedupe) com 600 chars, então o impacto passado é pequeno, mas o corte sai.
2. **Texto passado**: reconstruir o segmento a partir do session store (`session_message.data`, texto completo) com o mesmo `split_segments`; conferir pelo `segment_hash`. O texto da memória vem de `memories.text` por `id` (completo), com fallback para o snapshot.
3. **`candidates_json` no `memory_triage_turn`**: `n_candidates` já é gravado (mediana 18,5), mas o **conjunto** não. Sem ele, o treino veria top-5 (`AVA_MEMORY_TRIAGE_PAIR_TOP_K=5`) e a produção 18–24. Gravar `[{id, text, score, used_in_answer, match_type}]` para todos os candidatos, texto completo.
4. **Skew**: turnos antigos recebem `sequence_reduced=1` e são usados **só para pré-treino da cabeça de ação**; nunca para avaliar ponteiro, nem no holdout. O shadow de produção já envia os 24 candidatos — o que faltava era persistir o snapshot.

---

## 8. Arquitetura e treino

Encoder: `LiquidAI/LFM2.5-Encoder-350M` — bidirecional (MLM), ~354,5M parâmetros, hidden 1024, 16 camadas híbridas conv/atenção, vocab 65.536, contexto 8.192 tokens, multilingual (inclui pt), `trust_remote_code=True`, `transformers>=5.12`. Licença **LFM Open License v1.0** (não Apache/MIT) — revisar termos antes de redistribuir; os pesos são baixados, não embarcados.

Sequência: `[segmentos do turno] + [candidatos recordados]`, com `type_id` (trecho/memória), `item_id` por token e `position_id` **só nos trechos novos**. 4 blocos de self-attention + FFN em uma passada. Cabeça de ação com attention pooling própria; cabeça de ponteiro com pooling próprio e produto escalar escalado + sigmoid por par. MERGE mascarado quando não há alvo.

Perda: CE da ação + BCE dos pares **só nos trechos com MERGE**. Limiares calibrados na validação, com custo assimétrico (`COST_FALSE_NEGATIVE=5`: perder um ADD vale 5x gravar duplicata).

Ordem dos experimentos (adaptada ao ambiente):

1. encoder congelado + 2 blocos — linha de base;
2. encoder congelado + 4 blocos;
3. camadas finais do encoder liberadas — **só com GPU e depois do gate de dados**.

Stack de treino: criar venv próprio com `requirements-train.txt` (`torch`, `transformers>=5.12`, `onnx`, `onnxruntime`, `numpy`, `scikit-learn`). Não colocar essas dependências no `requirements.txt` do container. Export ONNX fica fora da v1 (o serving é offline).

---

## 9. Avaliação

* **Ação**: matriz de confusão ADD/MERGE/DISCARD, `add_lost_rate`, `false_add_rate`, limiar por custo, AUC — sempre em split **group-by-session** (33 sessões hoje → 5 folds com ~6–7 sessões de teste; insuficiente para autoridade).
* **Ponteiro**: P@1 / R@k contra baseline de cosine e contra aleatório, só nos segmentos MERGE; conferir se o alvo está entre os candidatos recordados (medido: 925 de 980 pares com alvo presentes — 55 alvos citados pelo teacher não estavam no conjunto dado a ele).
* **Abstenção**: medir cobertura e acurácia dentro da faixa aceita; a abstenção não é classe de ação.
* **Gold**: 91 segmentos em 13 sessões hoje — usar só como calibragem auxiliar até chegar a ≥15 sessões e incluir MERGE literal.
* **Autoridade**: veredito `none` / `stage1` / `stage1_marginal` como hoje; **nenhuma escrita automática** enquanto não houver ≥4/5 folds ganhos e margem ≥5% de custo.

---

## 10. Riscos

1. **DISCARD é 3,6% dos segmentos** — é o que limita qualquer medição de custo; sem as alavancas, a autoridade demora meses.
2. **MERGE é 16% e o gold não tem MERGE literal** (23 UPDATE mapeados) — o ponteiro pode aprender viés do teacher sem calibração independente.
3. **Contraste é escasso**: 87 segmentos com rótulos mistos (7,5%); o treino contrastivo depende dos probes.
4. **Sem GPU**: unfreeze do encoder é inviável aqui; encerrar a v1 no artefato congelado se não houver ganho.
5. **Sem grupo no banco**: o LLM externo unifica depois, mas a v1 precisa entregar ponteiros confiáveis antes disso.
6. **Licença LFM v1.0**: revisar antes de distribuir.
7. **Serviço futuro**: 350M não cabe no container de 2 GB; quando sair do offline, usar serviço separado ou ONNX int8 com pool de threads.

---

## 11. Flags e documentação

Novas flags seguem a regra do projeto: **ativas por padrão**, opt-out com `=0`, e documentadas em `README.md`.

| Flag | Default | Função |
|---|---|---|
| `AVA_MEMORY_TRIAGE_V1` | `1` | liga export/treino da v1 |
| `AVA_MEMORY_TRIAGE_MAX_TEXT_CHARS` | `0` | texto completo (0 = sem corte) |
| `AVA_MEMORY_TRIAGE_CANDIDATES_LOG` | `1` | grava `candidates_json` completo no turno |
| `AVA_MEMORY_TRIAGE_SEGMENT_PROBE_RATE` | `0.5` | acelera rótulos de DISCARD/UPDATE |
| `AVA_TRIAGE_ENCODER` | `LiquidAI/LFM2.5-Encoder-350M` | encoder base |
| `AVA_TRIAGE_CACHE_DIR` | `Modules/memory/models/encoder_cache` | cache content-addressed |

---

## 12. Etapas (uma por vez, com gate)

1. **Logging v2** — `candidates_json` + texto completo + `sequence_reduced` + `encoder_version`. Aceite: turno novo reconstrói a sequência exata de produção (16–24 candidatos) e texto sem corte. **Feito e deployado** (repo + instalação, `docker restart ava`): migração aplicada nos 4 bancos e verificado com chamada real ao extrator — turno `live` grava snapshot completo (`sequence_reduced=0`, `encoder_version` preenchida). O histórico segue `sequence_reduced=1`. Correção tardia necessária: `_TURN_FIELDS` e o modelo `TriageTurn` também precisaram dos campos novos, senão o upsert os descartava em silêncio.
2. **Export do dataset** — episódios por turno (todos os segmentos + candidatos + rótulos + alvos), dos 4 escopos + session store. Aceite: auditoria passa com 1.145 segmentos, 184 alvos, cobertura por classe/sessão/gold. **Feito** — `scripts/export_triage_dataset.py` + builder `Modules/memory/memory_triage_seq.py`: 176 episódios, 33 sessões, 1.177 segmentos (1.164 rotulados: ADD 943 / MERGE 128 / DISCARD 93; fontes hard 465 / gate 608 / gold 91), 241 pares de ponteiro resolvidos (12 alvos não resolvidos), candidatos por episódio mediana 7 (histórico top-5 + alvos; máx. 14).
3. **Precompute** — cache content-addressed de todas as memórias e segmentos (~86 MB). Aceite: paridade de hash, zero reprocessamento, tempo medido de forward. Pré-requisito que a fatia mostrou: parada antecipada por validação interna (épocas fixas overfitam) e limiar calibrado fora da amostra. **Feito** (§4.3): 1.499 textos / 50.177 tokens / 103 MB / 135 s; reexecução com 0 computados. Fatia com encoder real treinada: autoridade `none` (1/5 folds), DISCARD recall 41%, ponteiro Recall@5 > cosine em 5/5 folds.
4. **Curva de aprendizado** — encoder congelado + 2 blocos, 25/50/75/100%, 5 seeds, extrapolação do `n`. Aceite: número estimado de segmentos/DISCARD/MERGE para o custo-alvo. **Feito** (§4.4, 2 seeds × 40 treinos com batching otimizado): curva plana/piorando — volume da mesma distribuição não atinge o alvo; o gargalo é qualidade de rótulo, protocolo e sequências reduzidas, não contagem.
5. **Gate de dados** — coleta/probe/gold até 2.500 segmentos, 50 sessões, 150 DISCARD, 400 MERGE, 200 gold em ≥15 sessões. Só então treinar o artefato candidato e medir autoridade; **nenhuma escrita automática**.
