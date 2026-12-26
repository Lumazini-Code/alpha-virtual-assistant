---
name: self-modification
description: Use quando for preciso alterar o código da própria Alpha (orchestrator, Modules, MCPs, WebUI, scripts, Docker) com segurança. Explica o ciclo em dois ambientes — editar e validar no diretório de desenvolvimento com um stack isolado (nomes, portas e endereço base próprios), sem reiniciar a produção; depois copiar somente o que passou para a instalação ativa e agendar o reload/rebuild do container para depois do turno.
---

# Auto-modificação com validação isolada

Nunca edite diretamente a instalação em produção e nunca reinicie o container `ava` enquanto estiver validando uma mudança. O fluxo é sempre:

```
editar no diretório de desenvolvimento
  → subir um stack de desenvolvimento separado
  → validar contra o endereço base de desenvolvimento
  → copiar os arquivos aprovados para a produção
  → agendar reload ou rebuild do container de produção
```

## 1. Ambientes

| Papel | Diretório | Stack / endereço |
|---|---|---|
| Desenvolvimento | repositório-fonte (`$AVA_DEV_DIR`, ex.: `~/Documentos/Projetos/Alpha AI/Alpha AI`) | projeto Docker `ava-dev`, containers `ava-dev-*`, base `http://127.0.0.1:19000` |
| Produção | `~/.local/opt/alpha-ai` (ou `$AVA_PROD_DIR`; o marcador `.alpha-source` aponta o repo) | containers `ava`, `ava-alpha-mcp`, base `http://127.9.12.22:9000` |

Use `host_shell`/`host_read_file`/`host_write_file`/`host_edit` para trabalhar NO HOST. O orchestrator roda dentro do container e não enxerga os arquivos do host diretamente. Em `host_shell` sempre informe `timeout_s` explicitamente (não há default); em `execute` (Code Mode) informe sempre `timeout_ms` cobrindo todo o script e as tools longas chamadas nele.

## 2. Editar e validar no desenvolvimento

1. Trabalhe somente no repositório-fonte. Rode lint/compilação (`python3 -m py_compile ...`) e os testes relevantes antes de subir o container:
   ```bash
   python3 -m py_compile orchestrator.py Modules/LLM.py
   python3 -m unittest tests.test_xxx -v
   ```
2. Suba um stack de desenvolvimento com **nome de projeto e containers diferentes**, em rede bridge (sem `docker-compose.linux.yml`, que usa `network_mode: host`) e com **portas/endereço base próprios**:
   ```yaml
   # docker-compose.dev.yml — arquivo efêmero, não versionar
   services:
     ava:
       container_name: ava-dev
       environment:
         AVA_BIND_HOST: "0.0.0.0"
       ports:
         - "127.0.0.1:19000:9000"
         - "127.0.0.1:13000:3000"
         - "127.0.0.1:14003:4003"
         - "127.0.0.1:12002:2002"
     alpha-mcp:
       container_name: ava-dev-alpha-mcp
       ports:
         - "127.0.0.1:14010:4010"
   ```
   ```bash
   cd "$AVA_DEV_DIR"
   docker compose -p ava-dev --env-file Modules/.env \
     -f docker-compose.yml -f docker-compose.dev.yml \
     up -d --build ava alpha-mcp
   ```
   O `AVA_BIND_HOST=0.0.0.0` é necessário para as portas publicadas alcançarem os serviços dentro da bridge; dentro do próprio container os serviços continuam se falando em `127.9.12.22:3000/4003/2002`.
3. Valide sempre pelo endereço de desenvolvimento, nunca pelo de produção:
   ```bash
   curl -fsS http://127.0.0.1:19000/status
   curl -fsS http://127.0.0.1:14010/health
   docker logs ava-dev --tail 150
   ```
   Para mudanças no fluxo de tools/LLM, exercite os endpoints de desenvolvimento correspondentes (ex.: `POST http://127.0.0.1:19000/execute` ou um teste direto no serviço alterado) e confirme que não há `FATAL`, `CRITICAL`, `SyntaxError` ou serviço OFFLINE no log.
4. Quando terminar, derrube só o stack de desenvolvimento:
   ```bash
   docker compose -p ava-dev --env-file Modules/.env \
     -f docker-compose.yml -f docker-compose.dev.yml down --remove-orphans
   ```

Não copie para produção nada que não tenha sido validado no stack `ava-dev`.

## 3. Publicar na produção

Copie somente os arquivos alterados/novos aprovados do diretório de desenvolvimento para `~/.local/opt/alpha-ai`:

```bash
rsync -av --relative \
  --exclude 'Modules/.env' --exclude 'logs/' --exclude '**/__pycache__/' \
  --exclude 'Modules/Models/' --exclude 'Modules/memory/db/' --exclude 'Modules/session/db/' \
  "$AVA_DEV_DIR/./orchestrator.py" \
  "$AVA_DEV_DIR/./Modules/LLM.py" \
  "$HOME/.local/opt/alpha-ai/"
```

Liste antes com `git status --short` / `git diff --name-only` e copie um caminho por vez ou em lista explícita. Nunca sobrescreva `Modules/.env`, bancos, modelos, logs ou caches. Se um arquivo foi removido no desenvolvimento, remova-o explicitamente na produção.

## 4. Agendar reload ou rebuild (depois do turno)

Nunca reinicie o container de produção de forma síncrona durante a resposta: isso mata o próprio turno. Agende em background NO HOST pelo `host_shell`, com atraso suficiente para a resposta final chegar ao usuário:

**Reload** (mudanças em Python/configuração montada via bind mount: `orchestrator.py`, `Modules/`, `mcp_servers/alpha-mcp/*.py`):

```bash
nohup bash -c 'sleep 10; cd "$HOME/.local/opt/alpha-ai" && ./docker-start.sh up -d --force-recreate ava alpha-mcp' \
  >/tmp/ava-prod-reload.log 2>&1 </dev/null &
```

**Rebuild** (mudou `Dockerfile`, `requirements.txt`, dependências ou `mcp_servers/*/Dockerfile`):

```bash
nohup bash -c 'sleep 10; cd "$HOME/.local/opt/alpha-ai" && ./docker-start.sh build ava alpha-mcp && ./docker-start.sh up -d --force-recreate ava alpha-mcp' \
  >/tmp/ava-prod-reload.log 2>&1 </dev/null &
```

Regras:
- `docker-start.sh up -d --force-recreate` recria com os bind mounts atuais; `docker restart ava` não aplica mudanças de compose/env e não substitui o reload.
- Mudanças no Manager (Rust) não entram com reload de container: exigem recompilar o binário e reiniciar o tray.
- Não use `docker compose down -v` na produção: os volumes guardam cache/logs.
- Na próxima oportunidade, confira `tail -n 80 /tmp/ava-prod-reload.log`, `docker logs ava --tail 100` e `curl -fsS http://127.9.12.22:9000/status` para confirmar que a produção subiu com a versão nova.
