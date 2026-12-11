# Pendências — rede de triagem de memória

Levantado em 2026-12-10 a partir dos experimentos `/tmp/exp*.py` e do
artefato instalado. Revisado e **aplicado** no mesmo dia: os itens 1 a 5 da
§1.3 saíram do papel, com os números medidos depois da mudança.

Ordem: primeiro o que está errado no modelo, depois o incidente de CPU.

> **Aplicado em 2026-12-11 (§5.6 e §5.8).** A unidade de decisão passou de par
> para segmento, com dois estágios e custo assimétrico explícito. Duas
> afirmações da §5.6 **não se sustentaram na medição** e foram corrigidas na
> §5.10: o `gate_score` não tem sinal aproveitável (existe em 11 de 1144
> segmentos, e só nos suprimidos) e a camada determinística por cosine
> **inverte** a decisão (o "já existe" tem cosine maior que o novo). O
> resultado honesto: o estágio 1 tem AUC 0,90 mas **não bate o "sempre ADD"
> sob o custo 5x** — `authority=none` no artefato.

---

## 0. O que mudou nesta revisão

| item | estado |
|---|---|
| critério de avaliação (macro-F1 + P/R + matriz) | aplicado |
| blocos de embedding removidos (1552 → 20 features) | aplicado |
| `n_candidates` + `len_ratio` no bloco escalar | aplicado |
| gold resolvido por (banco, sample_id) | aplicado |
| audit como gate do treino | aplicado |
| GBDT como challenger medido | aplicado |
| vazamento na escolha da arquitetura | corrigido |
| CV group-by-session (5 folds) | aplicado |
| modelo bate o baseline de forma útil | **não** — ver §1.6 |

---

## 1. Por que a rede não bate o baseline

### 1.1 O estado medido (v1, antes)

Artefato `triage_v1.json` (instalado em `~/.local/opt/alpha-ai/`, ainda
ausente no repositório):

| campo | valor |
|---|---|
| input_dim | 1552 (= 4 x 384 de embedding + 16 escalares) |
| head | `logreg_C1.0` |
| model_acc | 0.6248 |
| baseline_majority_acc | 0.6833 |
| macro_f1_holdout | **0.2534** |
| n_rows / n_train / n_test | 1623 / 1042 / 581 |

### 1.2 As causas

**A. O baseline não é o alvo — a métrica estava mal escolhida.** Com ~70% de
ADD, a acurácia premia quem chuta ADD. O critério passou a ser **macro-F1 no
holdout contra o mesmo baseline majoritário medido em macro-F1**, com P/R por
classe e matriz de confusão gravados no JSON do artefato.

Duas correções junto:

- `_macro_f1` contava classe **ausente no holdout como F1=0**. Num dataset de
  30 sessões isso acontece (MERGE tem 11 exemplos no total), e a média caía
  por um split, não por um erro. Agora só entram classes com suporte.
- O modelo era escolhido pelo macro-F1 **do holdout** — o número que escolhia o
  modelo era o mesmo que o avaliava. Agora a escolha e a temperatura saem de
  duas dobras internas do treino (group-by-session), e o holdout é tocado uma
  vez, só para medir.

**B. 1552 features para ~1600 linhas.** Os quatro blocos de embedding
(`seg`, `cand`, `seg*cand`, `|seg-cand|`) faziam o modelo decorar o par.
Removidos na v2: `N_BLOCKS=0`, `INPUT_DIM=20`. Os embeddings continuam
obrigatórios na assinatura porque a **cosine é calculada no builder** — se o
treino lesse a cosine do banco (gerada por uma versão antiga do embedder) e o
serviço a recalculasse, as duas escalas divergiriam no primeiro dia.

**C. O rótulo depende do contexto do turno, não do par.** Faltavam features que
existem e não eram usadas. A v2 acrescenta `n_candidates` (quantos candidatos
aquele segmento enfrentou) e `len_ratio` (comprimento candidato/segmento,
saturado em 4x), com flag de ausência própria. O `n_candidates` do banco
também é campo do **turno**, não da linha — o treino reconstrói por
`(banco, turn_id, segment_hash)` e a inferência passa `len(req.candidates)`,
que é o mesmo número.

### 1.3 Aplicado

1. `scripts/train_memory_triage.py`: critério macro-F1, `per_class`,
   `confusion`, `baseline_majority_macro_f1`, `beats_baseline_by`.
2. `Modules/memory/memory_triage_features.py`: `FEATURE_VERSION =
   triage_v2`, sem blocos de embedding, com `cosine_from_embeddings` e
   `cosines=` em `build_batch`.
3. `n_candidates` + `len_ratio` no `scalar_block`; inferência
   (`Modules/onnxManager.py`) preenche os dois.
4. Gate: o treino roda `triage_dataset_audit.audit()` antes de carregar e
   **aborta** com veredito `needs_backfill`; `--force` treina marcando
   `trained_on_failing_audit=true`.
5. GBDT (`HistGradientBoosting`) treinado e avaliado nas mesmas features,
   gravado como `challenger_gbdt` no JSON. **Não é exportado**: o exportador
   só escreve grafo linear (Gemm+Relu) a partir de `coefs_`. Exportá-lo exigiria
   `skl2onnx`, que não é dependência do projeto — promoção vira decisão
   explícita, não acidente no meio do treino.
6. `cv_by_session`: 5 partições group-by-session, média e desvio gravados no
   JSON. Um holdout único com 30 sessões mede a sorte do split.

### 1.4 Resultado depois da mudança (medido, 2026-12-10)

Dataset: 4 bancos com samples, 5226 linhas, 4671 pares após dedupe, **1678
linhas com rótulo de par**, 518 gold, 30 sessões, maior sessão 21,8%.
Features: 20. Split: treino 1529 / teste 149.

```
escolhido: logreg_C1.0 (macro_f1 val=0.292)
temperatura T=1.982   ECE 0.212 -> 0.077
baseline majoritaria (ADD): acc=0.705  macro_f1=0.207
modelo calibrado:          acc=0.443  macro_f1=0.223
GBDT (challenger):         acc=0.691  macro_f1=0.232
CV por sessao (5 folds):   macro_f1 0.271 +- 0.025   acc 0.452 +- 0.114
paridade sklearn x ONNX:   max|diff|=1.2e-07
```

**O holdout único não mede nada — e isso é uma descoberta, não um detalhe.** A
mesma base, com sementes diferentes de `split_grouped`:

| seed | teste | ADD | NOOP | UPDATE | MERGE | DISCARD |
|---|---|---|---|---|---|---|
| 13 (default) | 149 | 105 | 2 | 3 | 0 | 39 |
| 7 | 298 | 172 | 39 | 41 | 1 | 45 |
| 29 | 386 | 262 | 39 | 66 | 5 | 14 |
| 41 | 375 | 305 | 1 | 18 | 0 | 51 |

Uma sessão carrega 2/3 das classes raras. O 0,223 do holdout do seed 13 é o
**pior** dos cinco folds (0,223 / 0,287 / 0,285 / 0,269 / 0,291); a média é
0,271 ± 0,025. Publicar o número do holdout único seria escolher a semente que
convém — por isso `cv_by_session` entrou no JSON e é o número citável.

Por classe (rede calibrada, holdout):

| classe | P | R | F1 | n |
|---|---|---|---|---|
| ADD | 0.746 | 0.391 | 0.512 | 105 |
| DISCARD | 0.269 | 0.641 | 0.379 | 39 |
| NOOP | 0.000 | 0.000 | 0.000 | 2 |
| UPDATE | 0.000 | 0.000 | 0.000 | 3 |
| MERGE | — | — | — | 0 |

Matriz de confusão: **a rede só prevê ADD ou DISCARD**. Zero NOOP, zero
UPDATE, zero MERGE em 149 linhas. Ela aprendeu `KEEP vs DISCARD` — que é
literalmente a cabeça A — e não a decisão de par.

### 1.5 Hipótese testada: falta contexto do turno?

Adicionei 5 features de contexto (`n_facts`, `n_segments`, `n_suppressed`
do turno, posição do segmento, flag de contexto presente) e comparei em
experimento isolado (`/tmp/exp_ctx.py`), com a mesma partição:

| features | logreg macro-F1 | GBDT macro-F1 |
|---|---|---|
| 20 (v2) | 0,223 | 0,232 |
| 25 (+ contexto do turno) | 0,246 | 0,217 |

Ganho de 0,02 na logística, **perda** no GBDT. Dentro do desvio entre folds
(0,025): não é ganho, é ruído. E as classes previstas continuam as mesmas —
LOGREG previu ADD, NOOP e DISCARD; GBDT, só ADD e DISCARD.

### 1.6 Conclusão honesta

Tirar os embeddings **não piorou nada** e barateou o modelo em 77x
(1552 → 20 features). Mas:

- macro-F1 0,271 ± 0,025 contra 0,207 do baseline é um ganho real e
  **pequeno**. Não justifica a Fase 3.
- A rede calibrada só prevê ADD e DISCARD em 149 linhas: zero NOOP, zero
  UPDATE, zero MERGE. Ela reaprendeu a cabeça A (`KEEP vs DISCARD`) com outro
  nome. O GBDT faz o mesmo com precisão melhor.
- Adicionar contexto do turno não moveu o ponteiro (§1.5).

O gargalo não é arquitetura nem falta de contexto no vetor — é **volume de
classes raras**. 136 NOOP e 195 UPDATE em 1678 linhas, concentrados em poucas
sessões, com 26,5% dos segmentos tendo rótulos contraditórios entre turnos. Um
modelo não aprende NOOP com 136 exemplos cuja definição muda conforme o
candidato.

Próximo passo, antes de qualquer Fase 3: **coletar mais rótulos raros** —
priorizar gold review nos segmentos NOOP/UPDATE/MERGE que já estão no banco, e
só então reavaliar arquitetura. Trocar de modelo agora é escolher qual
arquitetura chuta ADD.

Duas coisas a não perder de vista: (a) o número do seed 13 é o pior de cinco —
não usar holdout único como critério; (b) `beats_baseline=true` no JSON agora
significa "bate em macro-F1 com margem maior que o desvio", não "0,62 < 0,68 na
acuracia e eu marquei false mesmo assim".

---

## 2. Descobertas de pipeline (novas, 2026-12-10)

### 2.1 O gold estava trocado entre escopos — corrigido

`memory_triage_gold` vive dentro do `ava_memory.db` de **cada escopo**, e
cada banco tem a própria sequência de `AUTOINCREMENT`. `load_rows` indexava o
gold por `sample_id` só, num dict global.

**Medido de novo em 2026-12-10, nos 4 bancos da instalação (518 golds):**

```
ids com gold em mais de um banco ......... 72
ids com RÓTULOS DIFERENTES entre bancos .. 37
entradas de gold afetadas ................ 76
```

Rodando o treino de verdade, o dano é maior do que "76 entradas": com a chave
antiga o dict global tem **444 chaves** para 518 golds (74 rótulos sobrescritos
em memória) e, depois do dedupe, **1360 linhas** recebem rótulo de gold — contra
**391** com a chave composta. Ou seja, ~970 linhas eram rotuladas pelo gold de
outro escopo, ou por um gold que não é o daquela amostra.

A chave passou a ser `(os.path.realpath(banco), sample_id)`, no treino
(`load_rows`, campo `_gold_key`) e no audit (`_db`). O `realpath` não é
cosmético: o `ava_memory.db` da raiz e o do escopo geral têm o mesmo basename,
e a chave por basename funde os dois.

**Verificado:** o audit resolve **518/518** golds; os 391 que o treino usa
depois do dedupe batem com a chave composta. Teste de regressão em
`tests/test_memory_triage_phase2.py::TestGoldScopedByDatabase` (2 casos). O
teste foi conferido ao contrário: reintroduzindo a chave por `sample_id` ele
falha (`1 != 2` chaves, e os dois bancos de basename igual se fundem).

### 2.2 O audit e o treino não achavam os bancos vivos

Rodando do repositório, `triage_dataset_audit.py` encontra 2 bancos (os do
repo) com **0 gold** e veredito `needs_backfill`. Os bancos de verdade estão na
instalação. Rodar:

```
AVA_MEMORY_DB_DIR=$HOME/.local/opt/alpha-ai/Modules/memory/db \
  python scripts/triage_dataset_audit.py
```

Sem isso, o gate novo reprova o treino por um falso negativo.

### 2.3 De 127.0.0.1:2002 para 127.9.12.22:2002

O `--onnx-url` default (`http://127.0.0.1:2002`) **não existe de dentro do
container `ava`**: o onnxManager roda no host e é alcançável por
`127.9.12.22`. O treino morre em `URLError: Connection refused` logo depois
de listar as linhas — bem depois de parecer que ia funcionar.

### 2.4 Cobertura real das features (instalação)

| feature | preenchimento |
|---|---|
| cosine | 99,9% |
| cross_encoder_score | 64,8% (backfill parcial) |
| rank | 70,5% |
| candidate_text_snapshot | 99,9% |
| used_in_answer | 100% |

`cross_encoder_score` saiu de 0% mas ainda não está em 100%: falta rodar
`scripts/triage_backfill_ce.py --all` com `AVA_ONNX_URL` correto.

### 2.5 Trava de contrato builder x artefato — aplicada

O `/v1/triage` agora compara `feature_fingerprint` do JSON com o do builder
antes de inferir. Sem isso, subir o builder v2 (20 dims) com o ONNX v1 instalado
(1552 dims) faria a inferência falhar **por linha, no meio do turno**. Agora
devolve `degraded=true` com `reason=feature_mismatch:<esperado>!=<atual>`.

Verificado:

```
artefato novo (v2): fp 08a6910bab3f685e  <- casa com o builder
artefato v1 instalado: fp 41ca98799b267cd5 (dim 1552)  <- NAO casa, degrada
```

Consequência prática: **ao instalar este código sem retreinar, a triagem fica
degradada** (silenciosa, como shadow deve ser) até rodar o treino e copiar o
artefato. Não é regressão — é a única forma de falhar de maneira visível em vez
de servir probabilidade errada.

### 2.6 Pendências de artefato

- `Modules/memory/models/` **não existe no repositório**. O par
  `triage_v1.onnx` + `.json` só existe na instalação. Um install limpo fica
  sem modelo e `/v1/triage` degrada. Decidir: versionar ou gerar no
  `install.sh`.
- `Modules/Models/memory/models/` no container é cópia de 2026-12-07 — não há
  caminho de deploy para um modelo retreinado. Falta um passo
  `train -> copiar para a instalação -> restart do onnxManager`.
- **Atenção ao promover v2**: `AVA_TRIAGE_MODEL_VERSION` default é
  `triage_v1`, e o treino grava `triage_v1.onnx` com `input_dim=20`. O
  artefato antigo (1552) precisa ser substituído junto. O `feature_fingerprint`
  detecta a inconsistência (§2.5), mas o deploy correto é copiar os DOIS
  arquivos e reiniciar o onnxManager.
- O treino lê os bancos por `AVA_MEMORY_DB_DIR`; de dentro do container é
  `/app/Modules/memory/db`. Do host, o caminho é o da instalação
  (`~/.local/opt/alpha-ai/...`) — os bancos do repositório têm 0 gold e o gate
  reprova.

---

## 3. Incidente de CPU (2026-12-10, ~15:00)

### 3.1 O que estava acontecendo

Load average **51,9** em 12 cores lógicos, com `%CPU` de sistema em 4,5% us /
93% idle *depois* da limpeza. Antes: 7 processos Python queimando CPU.

| PID | CPU | processo | onde |
|---|---|---|---|
| 167512 | 252% | `python3 exp1.py` | container `happy_leakey` |
| 168550 | 248% | `python3 exp1.py` | container `inspiring_noether` |
| 171348 | 55% | `/tmp/exp2.py` | dentro do `ava` |
| 173591 | 61% | `/tmp/exp2.py` | dentro do `ava` |
| 175156 | 40% | `/tmp/exp2.py` | dentro do `ava` |
| 187985 | 42% | `exp9.py` | dentro do `ava` |
| 194834 | 45% | `exp9.py` | dentro do `ava` |

### 3.2 As duas causas

**A. Threads demais por processo (oversubscription de BLAS).** Cada um desses
processos tinha **23–28 threads** com `OMP_NUM_THREADS`/OPENBLAS não definido
— cada um abria um pool do tamanho do host (12) mais threads do sklearn. Com 7
processos concorrentes isso vira ~150 threads runnable em 12 cores. Efeito
clássico: cada processo fica **mais lento** do que rodando sozinho, e o load
dispara sem que a CPU esteja "útil". Correção obrigatória:
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` e `n_jobs=1`.

**B. Containers e processos órfãos.** `happy_leakey` e `inspiring_noether`
eram `docker run --rm ... python3 exp1.py` esquecidos por 39 minutos (desde
14:24), cada um em ~99% de um core. Dentro do `ava`, três cópias de
`exp2.py` e duas de `exp9.py` foram disparadas por caminhos diferentes
(`docker exec`, `sh -c`, `bash -lc`) — a mesma experiência relançada sem
checar se já havia uma rodando.

### 3.3 Estado em que ficaram

Pausados/conservados (não mortos), para não perder o cálculo:

- `docker pause inspiring_noether happy_leakey` — os dois containers, 0% CPU.
- `kill -STOP` em 171348, 173591, 175156, 187985, 194834 (via PID do
  namespace do container: 3759, 3844, 3996, 5495, 5725).

Load caiu de 51,9 para 27,5 e desceu sozinho. Verificado no fim do dia
(18:31): **load 0,95** em 17 minutos de uptime, 92,6% idle, nenhum container
pausado e nenhum processo órfão — o host reiniciou e os dois containers
desapareceram. Nada a limpar.

### 3.4 Regra para a próxima bateria de experimentos

- Um experimento por vez, com `OMP_NUM_THREADS=1` e `n_jobs=1`.
- `docker run` sempre com `--rm` **e** um nome fixo; antes de rodar,
  `docker ps --filter ancestor=ava:latest` para não duplicar.
- **Nunca usar a imagem `ava:latest`** (o container de produção) para rodar
  experimentos: foi assim que `exp2`/`exp9` passaram a competir com o
  orchestrator.
- `ps %CPU` é a **média desde o início do processo**, não o uso atual — engana
  em processos longos. Usar `top -b -d 1` ou `docker stats`.
- Tunagem de treino é CPU pura: rodar dentro de um container com
  `--cpus=2` e `OMP_NUM_THREADS=1` deixa o host utilizável enquanto roda.

---

## 4. Os 5 passos para a rede e para os rótulos (2026-12-10, 22:00)

Ordem proposta na resposta ao "o que eu poderia fazer para melhorar a rede e
corrigir os rótulos contraditórios?". O diagnóstico que precede a lista: o
gargalo **não** é contradição de rótulo — é **cobertura**. 2091 de 3624 linhas
(57,7%) têm `teacher_emitted=0` (budget 1489 / policy 602), e 374 de 637
segmentos (58,7%) não têm rótulo em nenhuma variante. Contradição `probe` vs
`live` não é erro a corrigir: é sinal de que a base não tem cobertura.

| # | passo | estado |
|---|---|---|
| 1 | Corrigir o `sample_id` do gold (chave por banco) | **feito e verificado** |
| 2 | Inverter o desempate do `dedupe`: linha rotulada vence `live` vazio | **feito e verificado** |
| 3 | Recuperar os segmentos sem rótulo (re-rodar extração em batch por `turn_id`+`scope`) | **feito e verificado** (§4.3) — replay cobre segmento, não preenche linha |
| 4 | Fazer o `relaxed_random` disparar de verdade (sortear por segmento, 5,7% medido vs 10% configurado) | **feito e verificado** (§4.4) — o 5,7% era artefato de medição; o bug real era a escrita perdida |
| 5 | Decidir o destino de `CONFLICT` (0 exemplos: sintetizar ou remover da cabeça) | **feito e verificado** (§4.5) — fica no domínio, sai da cabeça B |

### 4.1 Passo 1 — `sample_id` do gold (aplicado)

Era o bloqueio de integridade: com o gold trocado entre escopos, toda
calibração estava suspeita. Detalhe medido e prova de regressão na §2.1.

Resumo do dano, medido agora nos 4 bancos vivos:

- 518 golds, 72 `sample_id` com gold em mais de um banco, 37 com rótulos
  **diferentes** entre bancos.
- Chave antiga: dict com 444 chaves (74 sobrescritas) e **1360** linhas
  rotuladas por gold após o dedupe.
- Chave composta `(realpath(banco), sample_id)`: **391** linhas rotuladas, que
  é o número correto, com 518/518 golds resolvíveis.

Falta depois disto: **retreinar** — nenhum número de calibração anterior a esta
correção vale.

**Resultado do batch (84 turnos, 1303 s, 0 falhas):**

                         linhas  rotuladas        segmentos  cobertos
    antes (4 bancos) ...   5280   2132 (40,4%)        741        274 (37,0%)
    depois .............   7628   3238 (42,4%)        868        422 (48,6%)

**369 segmentos cobertos a mais** (+36,8% relativo), 422 de 868. As linhas de
replay entram sem `cross_encoder_score` (412 do `ava_memory.db` + 226 do
`borealis_ii` + 3112 do `lumazini_tech` + 585 no escopo geral estavam NULL), o
que derrubou a cobertura da feature para 43,1% e fez o audit reprovar com
"precisa de backfill". Rodado `scripts/triage_backfill_ce.py --all` (idempotente,
sem LLM, so `/v1/score`): **4335 linhas preenchidas, 0 falhas**, e o veredito do
audit voltou para `O banco SERVE`.

Pendências que o batch **cria** e que o audit já sinaliza:

- **32 pares (segmento, candidato) existem como `live` e `replay`** —
  deduplicar antes do treino (o `dedupe` do `train_memory_triage.py` prefere a
  linha rotulada, mas o par precisa ser único no split);
- `CONFLICT` continua com 0 exemplos — decidido em §4.5: fica no domínio e sai da cabeça B;
- 4390 linhas seguem `unlabeled`: são os **834 sem turno no session store**
  (sessões compactadas/não persistidas) e o que o orçamento relaxado ainda
  suprimiu.

### 4.2 Passo 2 — desempate do `dedupe` (aplicado)

Entre linhas do MESMO par, agora vale: **linha com rótulo de par vence linha
sem rótulo**; só quando as duas têm (ou as duas não têm) é que a origem decide
(`live` > `probe` > `probe_thinking` > `replay`). A chave também passou a
incluir o banco de origem, porque `candidate_id` é local a ele.

Medido nos 4 bancos, depois do passo 1:

```
                       total   rotulados   ADD  UPDATE  NOOP  DISCARD  MERGE
antes do passo 2 ....  4692      1675      1114   293    217     26      25
depois do passo 2 ...  4692      1732      1124   293    230     59      26
```

**57 pares recuperaram rótulo, nenhum perdeu** — e o conjunto de pares é
idêntico (mesmas 4692 chaves), então não há vazamento novo no split. O ganho
está em `NOOP` (+13) e `DISCARD` (+33), exatamente as classes raras.

Eu tinha estimado 40 pares na análise anterior; o número real é 57. A
diferença vem de pares que eu não contei naquele recorte (o `_fill_n_candidates`
roda antes do dedupe e muda o conjunto de linhas candidatas).

Teste: `TestDedupePrefersLabeled`, 5 casos, incluindo o invariante "nunca
descartar um rótulo em favor de linha vazia" e o de dois bancos com o mesmo
par.

### 4.3 Passo 3 — cobertura: o que o replay pode e nao pode fazer (medido)

O passo 3 estava formulado como "re-rodar a extracao com relaxed em batch".
Medido, o enunciado estava incompleto: replay **nao preenche** a linha vazia, e
nao e falha de codigo — e a chave UNIQUE.

    idx_tri_sample_uniq ON (turn_id, segment_hash, IFNULL(candidate_id,-1), teacher_variant)

candidate_id **nao e estavel entre a extracao original e o replay**: o conjunto
de candidatos e recolhido do estado ATUAL da memoria, entao o mesmo segmento
reaparece com ids diferentes (13/21/31/35 no original, 1/13/32/35/56 no replay).
Com isso o upsert nunca casa e a extracao ACRESCENTA linhas.

Durante a investigacao o script tambem estava escrevendo no banco errado:

- nao enviava scope, entao _db_for(scope) caia no escopo **ativo** (o raiz) e as
  3148 vazias dos bancos de projeto ficavam intactas;
- mandava todas as linhas de um turno numa extracao so, embora o upsert case
  por turn_id — hits de turn_ids diferentes exigiam extracoes diferentes;
- o piso do match_turn e 20 caracteres, entao segmentos de 17-19 chars (a linha
  de [Current local time: ...], por exemplo) nunca casam. Nao mudei o piso:
  baixar para 17 pegaria a linha de timestamp sem contexto util.

Corrigido no scripts/triage_backfill_coverage.py: agrupa por (session_id, scope)
e depois por turn_id, e envia scope + turn_id no payload.

**O que o replay entrega.** O par novo nasce ja rotulado, entao a metrica certa
e **cobertura por segmento** (turn_id + segment_hash), nao "linhas preenchidas".
Num turno real (cbf6f5c8), 7 segmentos:

    antes:  3 de 7 com pelo menos um rotulo (43%)
    depois: 5 de 7 (71%)

So **5 de 3148** vazias tinham irma rotulada no mesmo (turn_id, segment_hash) —
ou seja, o dataset perdia o **segmento**, nao a linha. Por isso o passo 3 e util
mesmo sem preencher nada.

**O que o replay nao pode fazer.** Ele nao substitui o fluxo vivo: origin sai
replay (novo campo em MemoryExtractionRequest, override em
_extract_and_save_memories), e o triage_dataset_audit.py ja reporta live/replay
separados + o aviso de 18 pares duplicados a deduplicar antes do treino. Um
replay marcado como live contaminaria o split por sessao — era exatamente o que
acontecia antes da correcao.

Medido nos 4 bancos, antes do batch completo:

                           linhas  rotuladas        segmentos  cobertos
    geral .................  1602    565 (35,3%)        103        46 (44,7%)
    alpha_ai ..............   784    334 (42,6%)        129        44 (34,1%)
    borealis_ii ...........   596    199 (33,4%)        110        28 (25,5%)
    lumazini_tech .........  2298   1034 (45,0%)        399       156 (39,1%)
    TOTAL .................  5280   2132 (40,4%)        741       274 (37,0%)

O plano completo cobre **84 turnos** (1212 linhas candidatas em 3148 vazias).
834 linhas nao tem turno correspondente no session store (sessoes compactadas ou
nunca persistidas) — essas nao sao recuperaveis por replay e ficam como estao.

### 4.4 Passo 4 — o sorteio do orçamento e a escrita perdida (aplicado)

O enunciado do passo estava errado em duas frentes.

**O 5,7% não era bug de sorteio.** A taxa só é medível depois que a feature
existe; a contagem anterior misturava linhas antigas com o sorteio novo. Com a
feature em produção a contagem foi `normal=13`, `relaxed_random=2` (15 turnos,
13,3%). Para `p=0.10`, `P(X<=2 | n=15) = 0,816` — ruído, não desvio. Nada a
corrigir no sorteio em si; e ele continua **por turno**, não por segmento: o
turno é a unidade do `recall_gap` e do IPW.

**O bug real: o turno sorteado não gravava nada.** `relaxed_random` caía no
mesmo `no_write` dos probes de replay:

    no_write = is_probe_mode or is_relaxed

Como o sorteio acontece depois, `is_relaxed` vira `True` também para turno de
produção — e cerca de 10% dos turnos reais deixavam de gravar fato e episódio,
em silêncio. Perda de memória do usuário disfarçada de instrumentação.

Correção em `Modules/LLM.py`:

    sampled_budget = False
    if (... sorteio ...):
        is_relaxed = True
        budget_variant = "relaxed_random"
        propensity = MEMORY_TRIAGE_BUDGET_RANDOM_RATE
        sampled_budget = True
    no_write = (is_probe_mode or is_relaxed) and not sampled_budget

Só o probe explícito (`replay`, `segment`, `contrastive`, `synthetic`, `thinking`)
e o `probe="relaxed"` de debug continuam somente-leitura — é o que protege o
passado de ser reescrito por reprocessamento.

**Verificado depois do restart** (container `ava`, 2026-12-10 23:03), forçando a
taxa do sorteio para 100% num escopo de diagnóstico:

    rate: 1.0  log: True  shadow: True
    [MEMORY-EXTRACT] 2 fato(s) processado(s) (adds=1, discards=1)
    [MEMORY] write_batch: 1/1 memórias gravadas em 1 round-trip
    triage_turn: [('relaxed_random', 1.0, 'diag-sampled-write-2', n_facts=2, status='ok')]
    memories:    [(1, 'The user has a new Hakko FX-888D soldering iron, purchased in December 2026.')]

Ou seja: o turno sorteado é gravado e o log continua registrando
`budget_variant='relaxed_random'` com `propensity` — a base do IPW não se perde.
O escopo de diagnóstico (`triage_diag`) foi apagado depois do teste. O incidente
de CPU do §3 não reapareceu.

### 4.5 Passo 5 — destino do `CONFLICT` (decidido: sai da cabeça B)

Medições de 2026-12-10, em todos os bancos e variantes: **0 exemplos de
`CONFLICT`** em ~4400 linhas. O teacher nunca o emite; o diagnóstico explícito
de contradição (`diag-conflict-1`) devolveu `UPDATE=5`, `ADD=10`,
`unlabeled=15`, **nenhum CONFLICT**. O teacher classifica contradição como
`UPDATE` ("mesmo sujeito, valor mudou"), que é o rótulo certo.

Decisão: **não sintetizar.** Inventar exemplos de CONFLICT ensinaria a cabeça a
prever uma classe que o extrator de produção não usa, e gastaria capacidade em
algo que nunca aparece.

`CONFLICT` continua em `PAIR_CLASSES` como classe do **domínio** (o schema do
extrator ainda a admite, e `applied_reason="conflict_add_plus_update"` existe),
mas fica **fora do aprendizado**: o treino remapeia as classes presentes para
`0..k-1` e exporta `pair_classes` só com elas.

A consequência de inferência é o ponto perigoso e foi fechada em
`Modules/onnxManager.py`. Antes, sem metadado, o código inferia os nomes pelo
prefixo de `PAIR_CLASSES` — com uma classe ausente o sklearn renumera e o
prefixo nomeia as probabilidades **trocadas**: o modelo "parece funcionar" e
rotula tudo errado. Agora a inferência degrada em vez de adivinhar:

- `pair_classes` ausente no JSON → `degraded=True`, `reason="pair_classes_missing"`, `pairs=[]`;
- tamanho divergente da saída → `degraded=True`, `reason="pair_classes_mismatch:<k>!=<colunas>"`.

O `triage_v1.json` é, por isso, **obrigatório** ao lado do `.onnx`: o JSON
carrega o nome das colunas na ordem exata da exportação.

Testes (`tests/test_memory_triage_phase2.py`): `TestBudgetSamplingKeepsWriting`
(o sorteio não implica `no_write`; probe explícito continua read-only) e
`TestPairClassesNeverGuessed` (sem metadado degrada, nunca infere nome). Suíte
completa depois do restart: **36 testes, OK**.

---

## 5. A unidade de decisão está errada (medido, 2026-12-11)

Investigação feita depois do treino de 2026-12-11 (`logreg_C0.05`, 5 classes,
holdout n=371, acc 0,329 / macro-F1 0,279 contra 0,582 / 0,147 do "sempre ADD").
O modelo bate o baseline no critério declarado do artefato e **perde em
acurácia**, com custo assimétrico: **72,7% dos ADD reais viram não-ADD**
(memória perdida) contra 12,3% de falso ADD.

> **Correção de 2026-12-11 00:50.** A primeira versão desta seção trazia números
> de uma bateria de experimentos que **não se reproduzem** com o código e o banco
> atuais (não há script versionado que os gere). Os valores abaixo foram
> remedidos com `scripts/triage_diagnose.py` sobre os 4 bancos de produção
> (7786 linhas, 3212 pares rotulados, 552 segmentos, 31 sessões). Onde a versão
> anterior divergia, o texto foi reescrito e a divergência está anotada — em
> especial `role_is_user`, que **não** é feature morta.

### 5.1 O rótulo é do segmento, não do par

Base: 3212 pares rotulados em 552 segmentos (**5,82 pares por segmento**).

**72,8% dos segmentos têm o MESMO rótulo em todos os candidatos** (402 de 552).
O modelo é treinado por par `(segmento, candidato)`, mas o rótulo não depende do
candidato na maioria dos casos: o mesmo segmento entra ~6 vezes com rótulo
idêntico, e o modelo aprende a **ignorar o candidato** — justamente a informação
que a tarefa pede.

O desbalanceamento também é artefato da contagem: **62,5% ADD por segmento**
(345/552) contra **58,2% ADD por par** (1869/3212). A diferença é menor do que a
versão anterior desta seção afirmava (64% vs 26%), mas a duplicação de rótulo
continua real e é o argumento que importa.

Testado e descartado: agregar as probabilidades dos pares por segmento
(max/mean) **não** recupera o recall de ADD. Agregar depois do fato não conserta
um modelo treinado na unidade errada.

### 5.2 As features de dedup não carregam a informação que o rótulo exige

Separação medida por AUC, no nível do par (n=3212):

| feature | AUC ADD vs resto | AUC DISCARD vs resto |
|---|---|---|
| `cosine` | **0,442** | 0,684 |
| `ce_score` | **0,495** | 0,473 |
| `len_ratio` | 0,388 | **0,766** |
| `role_is_user` | 0,401 | 0,684 |
| `n_chars_norm` | 0,628 | 0,249 |
| `position_norm` | 0,612 | 0,354 |

Cosine média por classe: ADD 0,740 · UPDATE 0,740 · NOOP 0,772 · MERGE 0,820 ·
DISCARD 0,844. ADD e UPDATE são **indistinguíveis** (0,740 nos dois), e o
DISCARD — que deveria ser o mais distante — é o mais alto de todos. Ou seja: a
feature que deveria decidir "isto já existe?" **não decide nada**, e a que
deveria decidir "isto é lixo?" aponta para o lado errado.

Isso é limite de informação, não de capacidade: nenhuma arquitetura conserta uma
feature que não separa.

### 5.3 Há sinal — mas só em uma das duas perguntas

Medido com `logreg` (C=0,05, `class_weight=balanced`), features agregadas por
segmento (max+mean), **CV group-by-session de 5 folds**:

| estágio | n | AUC | F1 | acc |
|---|---|---|---|---|
| **1 — ADD vs DISCARD** | 388 (345/43) | **0,714 ± 0,190** | 0,778 | 0,690 |
| **2 — ADD vs UPDATE/NOOP/MERGE** | 509 (345/164) | **0,511 ± 0,074** | 0,514 | 0,478 |

O estágio 1 tem sinal real (AUC 0,71), mas com desvio enorme — uma sessão
carrega quase todo o DISCARD, então o número depende de quem cai no teste. O
estágio 2 está **no nível do acaso** (0,511): as features não separam "novo" de
"já existe".

> A versão anterior desta seção afirmava AUC 0,888 para ADD vs DISCARD e 0,667
> para as 5 classes. **Nenhum dos dois se reproduz** — nem no nível do par, nem
> no nível do segmento, nem com max/mean. O 0,888 não existe neste dataset.

### 5.4 `role_is_user` NÃO é feature morta (correção)

A versão anterior afirmava "0 em 100% das linhas". **Errado.** Medido: 2032
user / 1180 assistant nos pares rotulados, e no gold 390 user / 128 assistant.
Ela é uma das features **mais úteis** que existem hoje: AUC 0,684 para DISCARD
(DISCARD é 93% user: 165 de 177 no gold). O bug que gerou o número errado não
existe no caminho de treino — `role` chega correto do `select *` até
`scalar_block`.

### 5.5 Features constantes — o problema real de pipeline

Quatro features entram no vetor e são **constantes em 100% das linhas**:

| feature | valor | causa |
|---|---|---|
| `gate_score` | NULL | a coluna existe, ninguém a preenche no caminho de treino |
| `gate_missing` | 1,0 | consequência do acima |
| `attempt_index_norm` | 0,0 | `attempt_index` não existe na tabela |
| `same_scope_hint` | 0,0 | o treino nunca passa `same_scope_hints` |

Constantes não quebram o modelo (o scaler as zera), mas ocupam 4 de 20
dimensões e escondem que o sinal do gate da Fase 1 **nunca chegou ao modelo**.
Preencher `gate_score` é a correção de maior retorno por esforço.

### 5.6 O que fazer (ordem de ataque)

1. **Trocar a unidade de decisão de par para segmento.** Uma linha por segmento.
   Elimina a duplicação de rótulo e o desbalanceamento artificial.
2. **Decompor em dois estágios**, porque as features sustentam só um deles:
   - **Estágio 1 — "este segmento vira memória?"** (ADD vs DISCARD). AUC 0,714.
     É o único estágio com sinal; ainda instável (desvio 0,19).
   - **Estágio 2 — "é novo ou atualiza o quê?"** (ADD vs UPDATE/MERGE/NOOP).
     AUC 0,511 = acaso. **Não treinar modelo aqui.** Usar a busca vetorial como
     camada determinística (top-1 acima de um limiar de cosine → UPDATE/MERGE;
     abaixo → ADD) e deixar o modelo só para a faixa cinzenta.
3. **Preencher `gate_score`** antes do retreino — é a única feature de dedup
   que ainda não foi testada e tem fonte pronta (`scripts/triage_backfill_ce.py`).
4. **Assimetria de custo explícita.** O critério do artefato é macro-F1, que
   trata "perder memória" e "gravar duplicata" como iguais. Não são. Definir o
   custo (perder ADD vale ~5x gravar duplicata) e otimizar isso.

### 5.7 O que NÃO fazer

Retreinar com mais dados ou mais features de embedding. O teto está na
formulação: mais linhas de pares duplicados só reforçam o ruído. A §1.6
recomendava "coletar mais rótulos raros" — continua válido para o estágio 2, mas
não desbloqueia a Fase 3 sozinho, porque o estágio 2 precisa de **feature nova**
(o `gate_score`), não de mais exemplos da mesma feature.

### 5.8 Bug de contrato encontrado no caminho

`/v1/triage` devolve `abstain: false` com confiança 0,444. O `abstain` do
`onnxManager.py` só marca falha de cross-encoder; o limiar de confiança é
aplicado depois, no `run_shadow` (`memory_triage_shadow.py`). Funciona no
caminho real, mas quem chamar `/v1/triage` direto recebe `abstain=false` num
caso que o shadow trataria como abstenção. Alinhar.

### 5.9 Como reproduzir

```bash
docker exec -e PYTHONPATH=/app ava python /app/scripts/triage_diagnose.py
```

O script imprime: contagem e pureza de segmentos, AUC por feature (par e
segmento), e a CV group-by-session dos dois estágios. É a fonte de todos os
números desta seção — se um número aqui divergir do script, o script está certo.

---

## 5.10 Aplicação de 2026-12-11 — o que foi feito e o que a medição derrubou

Os quatro itens da §5.6 e o bug da §5.8 foram atacados. Dois deles **não
sobreviveram à medição** e estão registrados aqui para não serem retentados
como se fossem boa ideia.

### 5.10.1 Item 1 — unidade de decisão: par → segmento (aplicado)

`Modules/memory/memory_triage_features.py` ganhou o layout de segmento
(`SEGMENT_FEATURE_VERSION = "triage_seg_v1"`, `SEGMENT_INPUT_DIM = 42`):
max + média de cada um dos 20 escalares, mais `n_pairs_norm` e
`has_candidate`. O layout de par continua existindo — os dois não são
intercambiáveis e o artefato declara qual usa (`unit`).

Medido nos 4 bancos (7786 linhas, 3212 pares rotulados, 543 segmentos):

| unidade | estágio 1 (ADD vs DISCARD) | estágio 2 (ADD vs UPDATE/NOOP/MERGE) |
|---|---|---|
| par (antes) | AUC 0,714 ± 0,190 | AUC 0,511 ± 0,074 |
| **segmento** | **AUC 0,848 ± 0,088** | AUC 0,564 ± 0,074 |

A unidade de segmento é o ganho real: +0,13 de AUC no estágio 1 e o desvio
cai pela metade. O estágio 2 continua perto do acaso.

### 5.10.2 Item 3 — `gate_score`: NÃO tem sinal aproveitável (derrubado)

A §5.5 dizia que preencher `gate_score` era "a correção de maior retorno por
esforço". **Medido, não é.** A coluna existe em **11 de 1144 segmentos**, e
todos os 11 são segmentos **suprimidos** — ou seja, sem rótulo de par. Não há
um único segmento com `gate_score` e rótulo ao mesmo tempo, então a feature
não pode ensinar nada à cabeça B: ela é constante em 100% das linhas de treino,
exatamente como antes.

O que existe de verdade é `gate_label` (o rótulo local do gate, não o score):
**590 dos 601 segmentos sem rótulo** têm `gate_label`. Usá-lo como rótulo
fraco (peso 0,6) é o que leva o estágio 1 de AUC 0,848 para **0,904 ± 0,046**.
Isso está implementado em `train_memory_triage_segment.py`
(`GATE_WEAK_WEIGHT`), mas com uma ressalva que a §5.10.4 explica.

### 5.10.3 Item 2 — estágio 2 determinístico por cosine: INVERTE (derrubado)

A §5.6 propunha "top-1 acima de um limiar de cosine → UPDATE/MERGE; abaixo →
ADD". **A cosine está invertida para essa tarefa.** Medido, max(cosine) por
segmento:

| classe | max(cosine) médio |
|---|---|
| ADD | 0,833 |
| UPDATE | 0,859 |
| NOOP | 0,846 |
| MERGE | 0,885 |
| DISCARD | 0,875 |

O "já existe" tem cosine **maior** que o novo — o oposto do que a regra
assume. AUC de max(cosine) para ADD vs não-ADD: **0,475** (abaixo do acaso).
Qualquer limiar que mandasse "cosine alta → UPDATE" mandaria todo ADD para
UPDATE. A camada determinística não é implementável com esses dados.

Consequência: o artefato declara `stage2.trained = false` com
`reason = "auc_at_chance_and_cosine_inverted"`, e o caminho é abstenção → LLM.

### 5.10.4 Item 4 — custo assimétrico: o modelo PERDE do baseline (medido)

O critério passou a ser custo, não macro-F1: perder um ADD vale 5x gravar uma
duplicata (`COST_FALSE_NEGATIVE = 5`). O limiar sai da varredura do custo
esperado, não de 0,5.

O resultado é o que importa e é desconfortável:

| | custo médio (5 folds) | folds ganhos |
|---|---|---|
| modelo (limiar de custo) | 0,0747 ± 0,0248 | **0 / 5** |
| baseline "sempre ADD" | 0,0721 ± 0,0240 | — |

**O modelo empata ou perde.** A razão é aritmética: DISCARD é ~6% dos
segmentos (58 de 923 out-of-fold). A 5x, o limiar ótimo é **0,01** — ou seja,
"nunca descarte", que é o baseline. Varrendo a razão de custo:

| razão | limiar ótimo | custo modelo | custo baseline | ganha? |
|---|---|---|---|---|
| 1x | 0,15 | 0,0531 | 0,0628 | sim |
| 2x | 0,08 | 0,0607 | 0,0628 | sim |
| 3x | 0,01 | 0,0628 | 0,0628 | empata |
| 5x | 0,01 | 0,0628 | 0,0628 | empata |

O sinal existe (AUC 0,90), mas **não há onde usá-lo**: com DISCARD raro e
custo 5x, a decisão ótima é não decidir. O artefato carrega
`authority = "none"` — a Fase 3 **não deve** dar poder de escrita a esta rede.

A faixa em que o modelo é útil é estreita e mensurável: descartando quando
P(ADD) < 0,10, pega 9 de 58 DISCARD e perde 4 de 865 ADD (precisão 0,69). É
uma política de veto, não de escrita — e só compensa se o custo relativo for
≤ 2x.

### 5.10.5 §5.8 — abstain alinhado (aplicado)

`/v1/triage` agora aplica `TRIAGE_MIN_CONFIDENCE` (mesma env var do shadow,
`AVA_MEMORY_TRIAGE_SHADOW_MIN_CONF`) na própria resposta, em vez de deixar o
limiar só no `run_shadow`. Quem chama o endpoint direto recebe a mesma
abstenção que o caminho real aplicaria.

### 5.10.6 Bug de exportação encontrado no caminho (corrigido)

O exportador ONNX escrevia **1 coluna** para regressão logística binária
(`coef_` com uma linha), mas o grafo termina em `Softmax(axis=1)` — que
normaliza uma coluna para 1,0 e deixa o argmax preso na mesma classe. A
paridade sklearn × ONNX falhava com `max|diff|=0,91` e argmax divergente.

A correção duplica os coeficientes negados **pela metade**:
`softmax([-z/2, z/2]) == sigmoid(z)`. Sem o fator ½ a paridade "passa"
(`max|diff|=0,15`, argmax igual) servindo probabilidade errada — o teste de
paridade só olhava argmax. Depois da correção: `max|diff|=1,9e-07`.

### 5.10.7 O que fazer agora

1. **Não promover a rede para escrita.** `authority=none` é o veredito
   medido. A Fase 3 continua bloqueada por dado, não por código.
2. **O gargalo é DISCARD raro, não arquitetura.** 58 DISCARD em 923 segmentos
   não sustentam um limiar. Coletar DISCARD (o gold humano é a única fonte
   confiável) é o que muda o número — mais linhas de ADD não mudam nada.
3. **Se o custo real for ≤ 2x**, a política de veto já é viável hoje: limiar
   0,10, precisão 0,69, perde 0,5% dos ADD. Isso é decisão de produto, não de
   modelo.
4. **O estágio 2 precisa de feature nova.** Cosine e cross-encoder não separam
   novo de existente (AUC 0,475 e 0,522). Sem uma feature que olhe o conteúdo
   do candidato contra o segmento, não há o que treinar.

### 5.10.8 Como reproduzir

```bash
# diagnóstico (fonte dos números de AUC)
docker exec -e PYTHONPATH=/app ava python /app/scripts/triage_diagnose.py

# treino da unidade de segmento (dry-run mede, não exporta)
docker exec -e PYTHONPATH=/app ava \
  python /app/scripts/train_memory_triage_segment.py --dry-run

# treino real + artefato
docker exec -e PYTHONPATH=/app ava \
  python /app/scripts/train_memory_triage_segment.py --out Modules/memory/models
```

Testes: `tests/test_memory_triage_segment.py` (18 casos). A suíte completa
fica em 94 testes com 1 falha pré-existente de `test_memory_triage.py`
(confirmada com `git stash`).
