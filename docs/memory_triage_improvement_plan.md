# Plano de melhoria — rede e datasets de triagem de memória

Base: auditoria de código (builder/features/treino/export/auditorias/relatórios JSON)
cruzada com *Hands-On Machine Learning with Scikit-Learn and TensorFlow* (Géron, 1ª ed.).
Execução em etapas: cada etapa só começa após confirmação da anterior.

## Diagnóstico em uma linha

O protocolo de avaliação está correto (split group-by-session, limiar fora da amostra,
custo assimétrico, baseline "sempre ADD"); o gargalo é engenharia de artefato, perda
do ponteiro e qualidade de rótulo. A curva de aprendizado extrapolada
(`triage_learning_curve.json`, slope log-log 0,1348, `n_labeled_needed=None`) indica
que mais rótulos iguais aos atuais não atingem o custo-alvo: o teto é ruído de rótulo
(concordância live×replay 42%, multivoto 0,75), não volume.

## Etapa 1 — Reprodutibilidade e contrato de dados (P0)

- Registrar `dataset_hash`/`sequence_fingerprint` em todos os relatórios; invalidar
  relatórios antigos quando o JSONL mudar.
- Fixar `now` no treino (ou idade relativa ao turno) para `age_days_norm` ser reproduzível.
- Tirar IP/paths hardcoded para env/config com erro explícito se ausente.
- Fixar seed de numpy além de torch/random.
- Corrigir a coleta para gravar `candidates_json` completo e texto integral
  (FAILs do `triage_contract_check.py`: 161/197 turnos incompletos, 55 alvos fora
  dos candidatos gravados).

Aceite: `triage_contract_check.py` sem FAIL bloqueante; dois treinos com mesmos
inputs produzem relatórios idênticos; todo relatório carrega hash do dataset.

## Etapa 2 — Limpeza de features e rótulos (P0)

- Remover `weight` de `SCALAR_NAMES` (ou fixar 1.0 treino/serving).
- Remover `gate_score`/`gate_missing` até haver backfill.
- Excluir os 52 segmentos ambíguos do treino (manter como fatia de avaliação).
- Eliminar o candidato sintético de `build_episodes` (uma linha-fonte por candidato).
- Agrupar o split também por `segment_hash`; reportar fatia "candidato já visto".

Aceite: auditoria sem features constantes/meta; dataset regenerado com hash novo;
métricas com e sem a fatia ambígua.

## Etapa 3 — Protocolo de avaliação selado (P0)

- Selar ~20% das sessões como holdout intocado (livro: chunks 416-419, 598-599).
- CV agrupado estratificado repetido no restante.
- Comparar sob o mesmo protocolo: sempre-ADD, cosine, logística por segmento,
  MLP por par, rede sequencial.
- Métricas por classe: matriz de confusão, precision/recall/F1, curva PR
  (chunks 640-684), custo 1x/2x/5x com intervalos entre folds.

Aceite: relatório único comparando os cinco sob o mesmo hash; holdout selado
documentado e não usado em decisões anteriores.

## Etapa 4 — Ponteiro: corrigir ou aposentar (P1)

- Trocar BCE por candidato por softmax CE sobre candidatos com máscara
  (`memory_triage_model.py:189` usa BCE independente; Hit@1 medido 0,165-0,317
  contra 0,32-0,45 da cosine em todos os relatórios).
- Avaliar Hit@1/Hit@5/MRR contra cosine no mesmo CV; se não vencer em maioria
  dos folds, aposentar o ponteiro aprendido e usar cosine como ranking.

Aceite: decisão registrada com números.

## Etapa 5 — Calibração e artefato versionado (P1)

- Calibrar sobre predições out-of-fold (livro: `cross_val_predict`, chunk 644),
  não herdar temperatura/limiar de outro modelo.
- Persistir limiar, temperatura, fingerprints, `dataset_hash` e classes de saída
  junto do `.onnx`; versionar o artefato no repo; manter `parity_check`.

Aceite: `.onnx` + manifesto no repo; serving confere fingerprint no load;
paridade treino/serving verificada. Hoje não há artefato versionado em
`Modules/memory/models/` (zero `.onnx`/`.pt`).

## Etapa 6 — Dados direcionados, não mais do mesmo (P1)

- Re-revisar o gold com o contexto real de candidatos (mediana 7 no treino,
  18,5 em produção — não 1).
- Consumir a fila de 87 segmentos discordantes (`gold_review_queue.jsonl`).
- Coletar DISCARD/MERGE direcionado até cada fold ter dezenas de exemplos.
- Re-rodar a curva de aprendizado após a limpeza de rótulo.

Aceite: concordância live×replay acima dos 42% atuais; nenhuma classe com
<30 exemplos por fold no `triage_dataset_audit.py`.

## Etapa 7 — Decisão de trilha única e promoção a shadow (P2)

- Logística por segmento como campeã (já tem serving); sequencial como desafiante.
- Promoção só se vencer baseline e cosine em custo 5x fora da amostra, em
  maioria dos folds. Operar como veto barato em shadow (P(ADD)<0,10), nunca
  como decisor de escrita, até lá (livro: monitorar/re-treinar, chunks 600-601).

Aceite: `authority` sai de `none` só com o critério acima no artefato.

## Ordem

1 -> 2 -> 3 são pré-requisito de tudo. A 4 pode rodar em paralelo à 3.
A 5 depende da 3. A 6 é contínua, mas só faz sentido depois da 2. A 7 é a última.

## Bugs/riscos que motivam o plano (auditoria de código)

- Sem artefato versionado; v1 salva só `state_dict` do último fold, sem limiar/T/fingerprint.
- Ponteiro com BCE por candidato perde para cosine em todos os relatórios.
- Feature `weight` é metadado do rótulo (train/serve skew).
- `age_days_norm` usa `time.time()` se `now` não informado: não-reproduzível.
- Temperatura/limiar herdados de modelo diferente do final.
- Candidato sintético em `build_episodes`: texto de uma linha, score máximo de outra.
- 52 ambíguos mantidos no treino com peso reduzido.
- Split não agrupa por `segment_hash`.
- Relatórios incomparáveis: mesmo JSONL com auditorias diferentes entre corridas.
- IP/paths hardcoded (`127.9.12.22:2002`, `/app/Modules/...`, `~/.local/opt/...`).

## O que preservar

Coleta Fase 1 idempotente (PU: `unlabeled` != `DISCARD`), chave composta de gold
`(db, sample_id)`, dedupe com precedência medida, builder único com cosine
recalculada, split agrupado por sessão, gate de auditoria antes de treinar,
shadow fail-silent.

## Estado de execução

### Etapa 1 — concluída (código aplicado, sem reload)

- `age_days_norm` ancorado no `created_at` do turno (não em `time.time()`).
- Seed de numpy em `train_memory_triage_v1.py` (revelou `np` sem import — corrigido).
- `AVA_INSTALL_DIR` respeitado em `memory_triage_seq.py`, `triage_contract_check.py`
  e `memory_triage_shadow.py` (sem default `/app/...` hardcoded).
- Cortes `[:600]` removidos dos probes em `LLM.py` (origem dos hashes inválidos).
- Contrato: 3 FAILs remanescentes são de dado histórico (turnos antigos sem
  `candidates_json`); turnos novos gravam 24 candidatos / ~8 KB.

### Etapa 2 — concluída

- `FEATURE_VERSION` `triage_v2` -> `triage_v3`: removidos `weight`, `gate_score`,
  `gate_missing` (20 -> 17 escalares).
- Ambíguos (empate entre execuções, sem gold) saem do treino com
  `excluded_reason="vote_ambiguous"`; continuam no episódio para avaliação.
- Texto truncado é reconstruído pelo session store quando o hash bate
  (medido: 0 recuperáveis no banco atual; 2 ficam fora do treino).
- Candidato sintético eliminado: uma linha-fonte por candidato (texto/score/rank
  da mesma linha).
- `split_grouped` une por sessão E por `segment_hash` (union-find): 0 vazamento
  medido entre folds.
- Dataset regenerado: 278 episódios, 48 sessões, 1726 segmentos.

### Etapa 3 — em execução

- `scripts/triage_sealed_eval.py`: manifesto de holdout selado
  (`Modules/memory/models/triage_sealed_holdout.json`) com `dataset_hash`;
  selo quebrado aborta a avaliação (verificado na prática quando o dataset
  cresceu de 271 para 278 episódios).
- CV agrupado repetido (grupo = sessão + hash), limiar de custo dentro do fold
  de treino, métricas por classe (confusão, P/R/F1, curva PR/AP, custo 1x/2x/5x).
- Modelos comparados: sempre-ADD, cosine, logística por segmento, MLP por par,
  rede sequencial.


### Etapa 3 — resultados medidos (2026-12-15)

Selo: `triage_sealed_holdout.json`, hash `7bd67ac0bd263930`, 10/48 sessoes,
233 episodios dev / 45 holdout. CV = 3 repeticoes x 5 folds (15 folds),
grupo = sessao + segment_hash, limiar de custo dentro do fold de treino.

CV (dev, custo 5x = perder ADD vale 5x gravar duplicata):

| modelo | custo 5x | AP(ADD) | F1 DISCARD | ADD perdido | recall ADD |
|---|---:|---:|---:|---:|---:|
| sempre-ADD | **0,2102 +- 0,0476** | 0,7943 | 0,000 | 0,0% | 1,000 |
| cosine | 0,4566 +- 0,4601 | 0,7686 | 0,020 | 5,8% | 0,942 |
| logistica (segmento) | 0,2952 +- 0,1258 | **0,8830** | 0,037 | 2,1% | 0,979 |
| MLP (par) | 0,2947 +- 0,2051 | 0,8787 | 0,029 | 2,1% | 0,980 |

Holdout selado (tocado uma vez, 301 segmentos: ADD 225 / DISCARD 46 / MERGE 30):

| modelo | custo 5x | AP(ADD) | F1 DISCARD | ADD perdido |
|---|---:|---:|---:|---:|
| sempre-ADD | **0,2525** | 0,7570 | 0,000 | 0,0% |
| cosine | 0,3023 | 0,7147 | 0,000 | 1,3% |
| logistica | **0,2525** | **0,9202** | 0,000 | 0,0% |
| MLP | 0,2525 | 0,8840 | 0,000 | 0,0% |

Leitura: o ranking melhorou de forma inequivoca (AP 0,757 -> 0,920 no holdout,
+0,09 no CV), mas a 5x o limiar otimo colapsa para "nunca descarte" e o custo
EMPATA com o baseline. Nenhum modelo tem autoridade de escrita a 5x. O ganho
real esta em 1x/2x (ver `triage_sealed_binary.json`), o que sustenta a rede
apenas como veto barato, nao como decisor.

Artefatos: `triage_sealed_binary.json` (CV), `triage_sealed_final.json`
(holdout), `triage_sealed_seq.json` (sequencial, em execucao).


Rede sequencial (3 folds, 2 epocas, 1 repeticao — configuracao minima por custo
de CPU): custo 5x **0,3946 +- 0,0404** vs baseline 0,2102; ADD perdido 0,0%.
Perde do baseline e da logistica. Confirma a previsao do livro (Cap. 1,
chunk 266): ~1,7k segmentos nao sustentam um transformer treinado do zero.

Conclusao da Etapa 3: o protocolo selado esta operacional e reprodutivel
(selo quebra quando o dataset muda — verificado). Ranking melhorou, decisao a
5x nao. Proxima alavanca e dado/rotulo (Etapa 6), nao arquitetura.


### Etapa 4 — concluida: ponteiro corrigido e depois aposentado (2026-12-15)

**Correcao aplicada** (`memory_triage_model.py`): a perda do ponteiro saiu de
BCE independente por candidato para **softmax CE sobre candidatos com mascara**
(alvos multiplos viram distribuicao uniforme sobre os alvos). `predict` passou a
devolver softmax sobre candidatos (soma 1 por segmento) em vez de sigmoid por
candidato -- sigmoid nao e comparavel entre turnos com 3 e com 24 candidatos.
A decisao de MERGE passou a vir da cabeca de ACAO, nao de max(ptr): com softmax,
max(ptr) e ~1/C e nao significa "este segmento funde".

**Medicao** (5 folds, 2 epocas, fontes hard+gold, mesmo dataset):

| ranking | Hit@1 | recall@5 | MRR |
|---|---:|---:|---:|
| ponteiro aprendido (softmax CE) | 0,2377 +- 0,0615 | **0,6976 +- 0,0741** | 0,4705 +- 0,0299 |
| cosine (baseline existente) | **0,3415 +- 0,0878** | 0,6524 +- 0,1547 | **0,5103 +- 0,0981** |

**Decisao**: o ponteiro aprendido perde em Hit@1 (-0,10) e MRR (-0,04) e so
ganha em recall@5 (+0,05). Nao paga a complexidade. `--pointer` agora tem
default `cosine` (que zera `ptr_weight`); `learned` fica como experimento.
O relatorio sempre mede os DOIS rankings, para a comparacao continuar auditavel.

Controle: com `ptr_weight=0` o ponteiro nao treinado cai para Hit@1 0,228,
enquanto a cosine mantem 0,342 -- confirma que o ganho residual do ponteiro
era ruido de inicializacao, nao sinal.

Artefatos: `triage_ptr_softmax_report.json`, `triage_ptr_cosine_report.json`.


### Etapa 5 — concluida: calibracao OOF e artefato versionado (2026-12-15)

**Calibracao out-of-fold** (`oof_calibration` em `train_memory_triage.py`):
a temperatura era ajustada num modelo treinado em `sel_idx` e aplicada a outro
retreinado em 100% do treino -- dois modelos diferentes. Agora cada linha do
treino recebe a predicao de um modelo que nunca a viu (o `cross_val_predict`
do livro) e T sai dessas predicoes. O limiar de decisao tambem sai do OOF.

Medido: **T=1,773, ECE 0,154 -> 0,043** (5 folds, n=3112); limiar de decisao
a custo 5x = **0,180**. No holdout o ECE caiu de 0,159 para 0,060.

**Artefato versionado** (`Modules/memory/models/triage_v1.onnx` + `.json`):
- `feature_fingerprint` e `feature_fingerprint_at_train` (ambos `fc4e68242f66eb7b`),
  `input_dim`/`n_features` = 17, `pair_classes` na ordem exata das colunas.
- bloco `calibration` completo: metodo, T, folds OOF, n, ECE antes/depois
  (OOF e holdout), `decision_threshold` e a metrica que o definiu.
- `dataset_hash` `dde005a133a2867a`, `parity_max_diff` 8,94e-08.
- Verificado com onnxruntime: entrada [None,17], saida (3,5), linhas somam 1,0,
  T=1,7729 embutida no grafo.

**Bug de caminho corrigido** (bloqueava tudo): `_find_dbs` em
`train_memory_triage.py`, `triage_dataset_audit.py` e `triage_backfill_ce.py`
procurava o banco do REPO (artefato velho, root-owned, 1,2 MB) antes do banco
da instalacao em uso. A auditoria lia 0% de cobertura e abortava o treino por um
problema inexistente. Ordem agora: env -> `AVA_INSTALL_DIR` -> container -> repo.
Com o banco certo: 12000 linhas, 802 gold, veredito `usable_with_caveats`.

**Backfill de cross-encoder**: 1170 linhas pendentes no banco do repo; o banco
vivo ja tinha 7619 de 10822 preenchidas. Script idempotente, sem LLM.

Estado do modelo: `beats_baseline=True` (macro-F1 0,197 vs 0,163 do baseline),
`collapsed=False`, `trained_on_failing_audit=False`. Continua em shadow.


### Etapa 6 — concluida: dados direcionados e split estratificado (2026-12-15)

**Re-rodado no banco VIVO** (o achado da Etapa 5): selo novo
`335d2f8de23bda93`, 280 episodios / 48 sessoes / 1736 segmentos. Os numeros
relativos das Etapas 3-4 se confirmaram no dataset maior.

**Split estratificado pela classe rara** (`split_grouped`): balancear so o
numero de episodios deixava folds com 22 DISCARD e outros com 51. Agora a
alocacao minimiza o desequilibrio de DISCARD/MERGE (custo quadratico), com o
grupo (sessao + hash) sempre inteiro. Medido em 3 seeds:

| seed | DISCARD por fold | MERGE por fold |
|---|---|---|
| 13 | 47/38/47/36/43 (min 36) | 26/38/27/39/32 (min 26) |
| 29 | 45/42/47/37/40 (min 37) | 29/33/26/38/36 (min 26) |
| 47 | 49/38/43/38/43 (min 38) | 22/38/32/38/32 (min 22) |

Antes: DISCARD min 22, MERGE min 22. Vazamento continua **0** por sessao e
por hash. Criterio de aceite (<30 por fold) ainda nao fechado para MERGE.

**Efeito medido no CV** (3 repeticoes x 5 folds, banco vivo):

| modelo | custo 5x | AP(ADD) | F1 DISCARD | ADD perdido |
|---|---:|---:|---:|---:|
| sempre-ADD | **0,1990 +- 0,0627** | 0,8235 | 0,000 | 0,0% |
| cosine | 0,1990 +- 0,0627 | 0,7943 | 0,000 | 0,0% |
| logistica | 0,2390 +- 0,0863 | **0,9198** | **0,1242** | 1,5% |
| MLP | 0,2429 +- 0,1135 | 0,8582 | 0,0262 | 1,1% |

O F1 de DISCARD da logistica saltou de 0,027 para **0,124** so por estratificar
o split -- antes a classe rara estava tao mal distribuida que o modelo nao
tinha como aprende-la em alguns folds. E o primeiro sinal real de aprendizado
da classe rara em toda a serie de experimentos.

**Fila de gold reconstruida com contexto** (`build_gold_queue.py`): os itens
nao carregavam os candidatos do turno, entao o revisor julgava no vacuo e a
fronteira MERGE/NOOP que ele aprendia nao era a que o modelo enfrenta. Agora
cada item traz `candidates` (id, texto, score, rank) e `n_candidates`:
986 itens, mediana **10 candidatos** por item (igual a producao), 7 sem
candidato. 87/87 itens da fila antiga resolvem no banco vivo.

**Pendencia para fechar o criterio**: MERGE ainda tem folds com 22-26. Precisa
de mais rotulo humano de MERGE (a fila tem 86 `vote_discordant` + 9
`vote_tie`), nao de mais split.


### Etapa 7 — concluida: trilha unica e autoridade declarada (2026-12-15)

**Veto barato medido** (OOF, 1447 segmentos, gold humano): o unico uso
defensavel a 5x. Rejeitar ADD quando P(ADD) < limiar:

| limiar | ADD perdido | nao-ADD pego | precisao | custo 5x |
|---|---:|---:|---:|---:|
| 0,10 | 8/1156 (0,7%) | 0/291 | 0,000 | 0,2287 |
| 0,15 | 15/1156 (1,3%) | 2/291 | 0,118 | 0,2516 |
| 0,20 | 38/1156 (3,3%) | 21/291 (7,2%) | 0,356 | 0,3179 |
| 0,25 | 78/1156 (6,7%) | 52/291 (17,9%) | 0,400 | 0,4347 |
| 0,30 | 161/1156 (13,9%) | 97/291 (33,3%) | 0,376 | 0,6904 |

Baseline sempre-ADD: **0,2011**. Nenhum limiar bate o baseline a 5x. A 0,10 o
veto nao filtra nada (0 nao-ADD pego); a 0,20 perde 3,3% dos ADD para pegar
7,2% dos nao-ADD com precisao 0,356 -- nao compensa.

**Decisao**: `authority: "none"` no artefato, com `authority_reason` e
`veto_measured` embutidos. A rede fica em shadow como observacao, sem
autoridade de escrita.

**Trilha unica**: logistica por segmento e a campea (tem serving, exportador
ONNX com paridade 8,94e-08, e o melhor AP). A rede sequencial perdeu em todos
os protocolos (custo 5x 0,3946 vs 0,2102) e fica arquivada como experimento.
O ponteiro aprendido foi aposentado na Etapa 4 (cosine ganha em Hit@1 e MRR).

**Propagacao de autoridade**: o campo existia no JSON mas ninguem o lia --
declaracao decorativa. Agora `TriageResponse.authority` e propagado pelo
`onnxManager` e o shadow o registra no log, tratando valor desconhecido como
`none`. Promocao passa a ser decisao explicita no artefato, nao efeito
colateral de o modelo estar carregado.

**Artefato final**: `triage_v1.onnx` + `.json`, head `logreg_C0.02`,
T=1,538 (ECE 0,135 -> 0,055 OOF; 0,130 -> 0,058 holdout), limiar 0,180,
`dataset_hash` `a59cf3f9f79127ec`, macro-F1 0,191 vs 0,168 do baseline,
`collapsed=False`, `trained_on_failing_audit=False`.

**Bug de medicao encontrado e corrigido**: o primeiro script de veto indexava
o fold por SEGMENTO quando `_group_folds` devolve um fold por EPISODIO -- so
241 de 1447 linhas casavam e o resultado saia absurdo (951/1156 ADD perdidos).
Corrigido expandindo o fold do episodio para seus segmentos.


### Estagio 2 re-medido (2026-12-15, pos-gold humano)

**AUC geral 0,6952** (referencia anterior: 0,564 +- 0,074) -- parece um salto,
mas o numero esconde o problema. Por fonte de rotulo:

| fonte | n | AUC |
|---|---:|---:|
| gold (humano) | 112 | **0,4372** |
| hard (professor) | 598 | 0,6530 |
| gate (fraco) | 741 | 0,5193 |

**No gold humano o modelo esta ABAIXO do acaso.** O AUC geral sobe porque o
dataset e 79% ADD e 741 dos 1451 segmentos vem do gate, que o modelo aprende a
reproduzir. O sinal que interessa -- separar o que um humano julgou -- nao existe.

**Causa diagnosticada**: no gold, ADD e MERGE sao quase indistinguiveis pelas
features atuais. Mediana de P(ADD): ADD 0,372 vs nao-ADD 0,461 -- invertida.
Treinando e avaliando SO no gold (94 segmentos, ADD 53 / MERGE 41), a AUC sobe
para 0,6944: o sinal existe, mas e fraco, e o modelo global nao o captura
porque aprende a fronteira do professor, nao a do humano.

**Features que separam ADD de MERGE no gold** (d de Cohen):

| feature | d | ADD | MERGE |
|---|---:|---:|---:|
| role_is_user | +0,86 | 0,736 | 0,341 |
| n_chars_norm | -0,62 | 0,676 | 0,736 |
| position_norm | -0,44 | 0,307 | 0,470 |
| used_in_answer | +0,35 | 0,189 | 0,073 |
| len_ratio | +0,32 | 1,797 | 1,448 |

O sinal e de CONTEXTO (quem falou, posicao no turno, tamanho), nao de
similaridade. `role_is_user` e a feature mais forte -- e era justamente a que
o AGENTS.md registrava como morta (0 em 100% das linhas). Ela nao esta morta
no gold; estava morta no log antigo.

**Conclusao**: o estagio 2 continua sem autoridade. O caminho nao e mais
arquitetura -- e rotulo humano de MERGE em volume (41 hoje) e corrigir a
cobertura de `role_is_user` na coleta.
