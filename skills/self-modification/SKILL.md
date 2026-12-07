---
name: self-modification
description: Use quando o usuário pedir para a Alpha adicionar, corrigir ou alterar um recurso DELA MESMA (código do orchestrator, Modules, MCP alpha-mcp, WebUI) e aplicar a mudança sem reiniciar por fora. Explica o ciclo editar → aplicar → reiniciar com a tool self_update do alpha-mcp e como confirmar que o código novo subiu.
---

# Auto-modificação da Alpha

A Alpha pode editar a própria instalação, aplicar o código novo e reiniciar os serviços sozinha.
O ciclo tem três etapas: **editar → `self_update` → `self_update_status`**.

## Onde editar

| O que mudar | Onde |
|---|---|
| Orquestrador, loop, tools nativas, prompt | `orchestrator.py` |
| Memória, sessão, LLM, serviços Python | `Modules/` |
| Tools MCP do `alpha-mcp` (busca, host, artefatos...) | `mcp_servers/alpha-mcp/server.py` |
| WebUI, tray, Manager (Rust) | `Manager/` (exige `build`/`release`) |
| Dockerfile ou dependências | `Dockerfile`, `requirements.txt`, `mcp_servers/*/Dockerfile` |

A instalação ativa é `~/.local/opt/alpha-ai` (o container `ava` monta
`orchestrator.py`, `Modules/` e `mcp_servers/` dessa pasta). No modo de
desenvolvimento, o repositório-fonte é apontado por `.alpha-source`.

Use `host_read_file`/`host_grep` para localizar o trecho e
`host_edit`/`host_write_file` para alterar. Sempre mostre o diff/trecho ao usuário.

## Aplicar: `self_update(mode=...)`

O fluxo é **resume durável do turno**: o orchestrator detecta a chamada,
persiste o resultado da tool e reinicia o processo. No boot, o MESMO turno
continua do ponto onde parou (histórico durável, terminando no resultado da
tool) — já com o código novo. Não existe bolha de "usuário" nova: é a mesma
resposta continuando.

- Chame `self_update` e **pare** ali. Não produza resposta final depois dela:
  o turno é retomado automaticamente com o código novo.
- O restart é controlado pelo orchestrator (a tool só valida e devolve
  `queued`); `restart_delay_s` é ignorado.
- Se o turno não puder ser retomado (store indisponível), o loop continua no
  processo antigo — confira `self_update_status` na próxima conversa.


| Mode | Quando | Custo |
|---|---|---|
| `reload` | Padrão. Mudou código que é bind mount (`orchestrator.py`, `Modules/`, `mcp_servers/alpha-mcp/*.py`) | segundos |
| `build` | Mudou Dockerfile, `requirements.txt`, dependências ou o Manager (Rust) | minutos |
| `release` | Mudanças no repositório-fonte; roda `scripts/local-release.sh --local-only` (build + zips + reinstalação) | 5–15 min |

Parâmetros úteis: `install_dir` (default `~/.local/opt/alpha-ai`), `source`
(repo para `release`; default vem de `.alpha-source`), `services`
(default `ava alpha-mcp`).

**Regra de ouro:** depois de `self_update`, **não** escreva a resposta final — o
turno é interrompido ali e retomado no boot com o código novo. O WebUI acompanha
a retomada pelo `/conversation/stream` (evento `meta` com `resumed: true`).

## Confirmar: `self_update_status`

Na conversa seguinte ao restart, chame `self_update_status(lines=120)` para ver o
tail de `logs/self-update.log` (`reload`/`build`/`release` concluído, sync do
mcp_manager, erros). Se o log mostrar falha de build, corrija e repita.

## Armadilhas

- O resume tem no máximo 2 tentativas (`AVA_SELF_RESUME_MAX_ATTEMPTS`): se o
  código novo quebrar o boot, o turno não entra em loop.
- `reload` não instala dependências novas. Erro de `ModuleNotFoundError` no log →
  use `build`.
- `release` só funciona com um repositório git em `source` (o `local-release.sh`
  precisa de `git ls-files`).
- Alterações no Manager (Rust) não entram com `reload`: o binário precisa de
  `build`/`release` e o tray reinicia junto.
- Nunca edite `Modules/.env` para "resolver" rápido — ele é preservado e contém os
  tokens internos.
