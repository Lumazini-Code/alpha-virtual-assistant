# Plano de remoção completa do sistema de projetos

## Estado atual (verificado em 2026-12-15)

A fusão física dos bancos **já aconteceu** (manifesto
`Modules/memory/db/merge_project_scopes_manifest.json`, executado 11:24):

- Os 3 bancos de escopo (`alpha_ai`, `borealis_ii`, `lumazini_tech`) foram
  fundidos no geral com remapeamento de ids, backups `.bak-premerge` e
  tarball `_premerge-backup-20251215.tar.gz`; integridade pós-fusão com
  0 órfãos em todas as chaves.
- Hoje existe **um único** `ava_memory.db` (geral), com 4.480 memórias
  (3.707 são átomos do sistema de livros importados depois da fusão).
- **Não há `resource/projects.json` na instalação** — mas o do repo ainda
  existe, com um projeto cadastrado.

O que restou é o **conceito** espalhado pelo código — e um risco ativo:
chats antigos com `project` ainda chamam `/project/ensure` a cada turno,
o que pode **recriar diretórios de escopo vazios** e desviar escritas para
um banco novo e vazio.

## Inventário do que existe

| Camada | Onde | O que é |
|---|---|---|
| WebUI | `Manager/index.html` seção "Projetos" (#addp, loadProj, pact) | Lista/criação/ativação de projetos na sidebar; `chat.project` em localStorage |
| WebUI (cwd) | `/fs/cwd?project=` (tray) | cwd persistido por projeto no tray |
| Orchestrator | `orchestrator.py` ~L1822, ~L9829 | Registry `resource/projects.json`; rotas `GET/POST /projects`, `/{slug}/activate`, `/deactivate`, `DELETE`; `_resolve_turn_project`, `_ensure_memory_scope(project)`, `ExecuteRequest.project`, `_session_ensure(project_id)` |
| Sessões | `Modules/session/db.py` | Coluna `project_id` (53 sessões: alpha_ai 18, general 15, lumazini_tech 12, borealis_ii 1, null 7) |
| Memory API | `memory_api.py` rotas `/project/*`; `memory_ops_scope.py` | current/switch/ensure/delete de escopo |
| Memory state | `memory_state.py`, `memory_config.py` | Registry de escopos, `scope_ids.json` (bandas `GENERAL_ID_OFFSET`), `scoped_scope()`, `lt_views()` com ids compostos `decode_ref/encode_ref`, agregação cross-scope no `/read` |
| Triage | `memory_triage.py` | Agregação multi-DB em stats/gold (`_scope_db_sources`) — funciona com 1 DB, mas o maquinário de escopos fica |
| Dados | `resource/projects.json` (repo), `scope_ids.json`, `.bak-premerge`, tarball | Resíduos da fase anterior |

## Fases

### Fase 0 — Estancar a recriação de escopos (fazer primeiro) — **feito em 2026-12-15**

- `memory_state`: `_effective_scope()` resolve qualquer nome para
  `general` em `switch_scope`/`ensure_scope`/`scoped_scope` — nenhum
  caminho abre mais `db/<slug>/`.
- `memory_ops_scope`: switch/ensure de escopo nomeado → **410**.
- Orchestrator: `_resolve_turn_project` → sempre `general`;
  `_ensure_memory_scope` normaliza para `general`;
  `POST /projects` e `/{slug}/activate` → **410**.
- Verificado ao vivo: 410 nos quatro endpoints, switch para `general`
  segue 200, extração com `scope=alpha_ai` grava no DB geral e nenhum
  diretório de escopo reaparece. Backups pré-deploy em
  `/tmp/opencode/backup_fase0_20261215140558`.

- `_ensure_memory_scope` vira no-op para qualquer projeto ≠ general
  (ou o orchestrator resolve todo turno para `general`), e
  `POST /projects` + `/project/ensure|switch` com slug ≠ general
  respondem `410` ou são ignorados.
- Verificação: conversar num chat antigo de projeto e conferir que
  nenhum diretório `db/<slug>/` reaparece e que a escrita cai no geral.

### Fase 1 — UI e registry — **feita em 2026-12-15**

- WebUI: seção Projetos removida (sidebar, `loadProj/pact/pdel/pnew`,
  atalhos Ctrl+P e `/projects`); chats restaurados migram para
  `project='general'` na carga; badge de projeto removido.
- Tray: `/fs/cwd` com chave única `general` (parâmetro legado ignorado;
  leitura com fallback determinístico para valores legados por projeto;
  escrita colapsa o store).
- `resource/projects.json` apagado do repo (na instalação já não existia).
- Verificado: index servido sem referências à UI removida, sintaxe JS OK,
  `/fs/cwd?project=alpha_ai` responde o cwd geral, testes do tray verdes.

- Remover a seção Projetos da sidebar, `loadProj/pact`, o botão `#addp`
  e o atalho Ctrl+P.
- `chat.project` deixa de ser lido: chats migram para `general` na carga
  (o campo em localStorage é ignorado/tolerado, não quebra sessões salvas).
- Tray: `/fs/cwd` passa a usar uma chave única (sem `project`); migrar
  cwd salvo por projeto para a chave única (o cwd do projeto ativo vence).
- Apagar `resource/projects.json` (repo e instalação).

### Fase 2 — Backend sem projetos — **feita em 2026-12-15**

- Orchestrator: registry e rotas `/projects*` removidos;
  `_resolve_turn_project`/`_ensure_memory_scope` sempre resolvem para
  `general` (assinaturas mantidas); `ExecuteRequest.project` aceito e
  ignorado (compatibilidade).
- Memory API: rotas `/project/*` removidas; `memory_ops_scope.py` apagado
  (fachada atualizada).
- `memory_state`: `known_scope_names()` = `['general']`, `delete_scope`
  removido; `switch/ensure/scoped_scope` seguem como passthroughs para o
  geral (Fase 0).
- `lt_views` colapsada para a view única geral (ids reais, sem código de
  bandas); triage lê o DB único pelo caminho de agregação já existente.
- Verificado ao vivo: `/projects*` e `/project/*` → 404, stats de triage
  íntegros (10.105 amostras, 802 gold), fato do antigo `borealis_ii`
  recuperado pelo recall geral, nenhum diretório de escopo recriado.
  Testes: suíte triage 60/61 (1 falha pré-existente de ambiente, confirmada
  via `git stash`); escopos/fatia 12/12.

### Fase 2 — Backend sem projetos (texto original do plano)

- Orchestrator: remover rotas `/projects*` e o registry;
  `ExecuteRequest.project` aceito-e-ignorado por um release (compat);
  `_resolve_turn_project` retorna `general`; `_CURRENT_SCOPE` vira
  constante implícita (sem switch por turno).
- Memory API: remover rotas `/project/*`; `memory_ops_scope` sai.
- `memory_state`: um único escopo — `scoped_scope()` vira passthrough,
  `lt_views()` devolve a view geral, e a agregação cross-scope do `/read`
  é aposentada (os dados já estão fundidos).
- Triage: `triage_stats`/gold passam a ler só o DB geral
  (`_scope_db_sources` com um item); `owner_scope` vira sempre o geral.

### Fase 3 — Limpeza de dados e ids compostos — **feita em 2026-12-15** (drop da coluna adiado)

- Backfill: 31 sessões com `project_id` de projeto → `'general'`
  (restam 46 `general` + 7 null; a coluna segue dormente — dropar exige
  migração de schema separada, sem ganho funcional).
- Auditoria completa: **0 ids compostos** em memories/edges/block_members/
  blocks parent/episodes/triage candidate+gate/gold e nas tabelas Lance
  (máx. 4.487 ≪ faixa 10¹³).
- Maquinário de bandas removido: `decode_ref/encode_ref/scope_index` e o
  registry de escopos saíram de `memory_config`; usos em
  `memory_search`/`memory_blocks`/`memory_ops_plans`/`memory_ops_memory`/
  `memory_ops_files` simplificados para ids reais; `scope_ids.json` já
  não existia (removido na fusão). O teste dedicado ao maquinário foi
  apagado com ele.
- Verificado ao vivo: stats íntegros, recall do antigo `borealis_ii`
  funcionando, nenhum diretório de escopo recriado. Backups
  `.bak-premerge`/tarball **mantidos** até o fim da janela de validação.

### Fase 4 — Arquivo morto e documentação — **feita em 2026-12-15** (arquivos mortos retidos de propósito)

- `AGENTS.md`: bullets de escopo/projetos reescritos para o modelo
  single-scope (turno, memória, triage, WebUI de chats).
- Grafo atualizado (`graphify update .`).
- Backups pré-fusão retidos até o fim da janela de validação (Fase 3);
  remoção deles é decisão posterior do usuário, não parte do código.

### Fase 3 — Limpeza de dados e ids compostos (texto original do plano)

- Backfill: `UPDATE session SET project_id='general' WHERE project_id IS NOT NULL`;
  depois, opcionalmente, dropar a coluna (migração de schema separada).
- Auditar ids compostos remanescentes (bandas ≥ 10^13) em tabelas
  persistidas (`memory_edges`, `memory_block_member`, LanceDB,
  `memory_episodes`, amostras de triage já normalizadas na fusão):
  remapear para ids reais usando os `maps` do manifesto, com contagem
  antes/depois.
- Apagar `scope_ids.json` e o maquinário `decode_ref/encode_ref`
  (mantendo apenas se a auditoria achar referência viva).

### Fase 4 — Arquivo morto e documentação

- Remover backups `.bak-premerge` e o tarball após a janela de validação
  das fases 1–3 (manter fora do repo, arquivados pelo usuário).
- Reescrever as seções de escopo/projetos do `AGENTS.md` para o modelo
  single-scope; atualizar o mapa de rotas.
- `graphify update .` e suíte de testes.

## Verificação por fase (gates)

- **Paridade de dados**: contagens do manifesto (`after_general`:
  698 memórias na época da fusão, 9.232 amostras, 802 gold) + crescimento
  posterior conhecido — nenhuma perda tolerada em qualquer fase.
- **Recall**: fatos nascidos nos escopos antigos (ex.: lumazini_tech)
  continuam recuperáveis no chat geral.
- **Triage**: `/triage/stats` com totais idênticos antes/depois;
  gold continua escrevendo no DB único.
- **Smoke**: criar chat novo, conversar, trocar de provedor não existe
  mais na UI; reiniciar a stack e repetir.

## Riscos

- **Chats antigos recriando escopos** (Fase 0 é urgente por isso).
- **Ids compostos esquecidos** em vectors/Lance ou episódios —
  a auditoria da Fase 3 é obrigatória antes de aposentar `decode_ref`.
- **cwd por projeto no tray**: perder o cwd de um chat antigo se a
  migração da Fase 1 for descuidada (mitigar migrando a chave ativa).
- **Rollback**: backups `.bak-premerge` + tarball cobrem a Fase 3;
  as fases 0–2 revertem por git nos arquivos de código.

## Fora de escopo

- Blocos de memória, livros e o sistema de triage continuam como estão —
  só perdem o parâmetro `scope` onde ele era plumbing de projeto.
