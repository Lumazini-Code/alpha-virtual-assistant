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
