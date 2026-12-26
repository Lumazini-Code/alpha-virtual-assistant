# Alpha móvel — APK Android + Tailscale Serve + notificações próprias

> Status: **plano aprovado, execução não iniciada**. Este documento é a fonte
> única do desenho; cada etapa é implementada e validada separadamente.

## 1. Objetivo

Acessar a Alpha pelo celular fora de casa, ver o que ela está fazendo, receber
notificações e (opcionalmente) dar à Alpha acesso a dados do aparelho
(localização, bateria, notificações de outros apps).

Restrições de projeto:

- **Mesmo HTML da WebUI.** O celular carrega a `Manager/index.html` servida
  pelo Manager; nada de uma segunda UI.
- **Sem TTS, sem transcrição, sem as configurações de desktop** no celular.
- **Endereço configurável** numa seção "Conexão" que só aparece no celular.
- **Nada de túnel público.** O `:9001` dá shell no host; o acesso externo é
  privado (Tailscale) e autenticado.

## 2. Arquitetura

```
Celular (APK Kotlin)                         Sua máquina
┌──────────────────────────┐                ┌──────────────────────────────────┐
│ MainActivity             │                │ tailscaled                       │
│  WebView → https://ava.  │──HTTPS────────▶│  tailscale serve → 127.0.0.1:9011│
│  ts.net (same-origin)    │  (tailnet)     │                                  │
│  AvaBridge (WebMessage)  │                │ Manager :9011  (listener móvel)  │
│  AvaLinkService (SSE)    │◀──SSE──────────│  auth de dispositivo obrigatória │
│  Keystore: device token  │                │  pareamento, revoke, grants      │
└──────────────────────────┘                │ Manager :9001  (inalterado)      │
                                            │  desktop / tray / orchestrator   │
                                            │ orchestrator :9000               │
                                            │  Modules/device/ (novo)          │
                                            └──────────────────────────────────┘
```

**Por que um listener separado (`:9011`) e não abrir o `:9001`:** o desktop
continua exatamente como está (loopback, sem token, zero regressão) e o
listener móvel nasce com autenticação obrigatória. O `:9011` escuta só em
`127.0.0.1`; o Tailscale Serve é o único caminho de entrada.

## 3. Modelo de ameaça

### 3.1 O que existe hoje (levantado no código)

- O `:9001` **não autentica** as rotas da WebUI. O proxy `/orch` injeta o
  `AVA_INTERNAL_TOKEN` no servidor, então quem alcança a porta tem o mesmo
  poder que o desktop: `host_shell`, `host_write_file`, `/providers/config`.
- O `cfg.token` do `index.html` é opcional e vazio por padrão.
- `AVA_INTERNAL_TOKEN` é **fail-open** (só fecha com `AVA_REQUIRE_AUTH=1`).
- O Tailscale Serve conecta ao upstream **a partir de loopback**, então os
  guards `require_loopback` do Manager (`/fs/cwd`, `/preview/register`,
  `/providers/config`, `/settings/system`) passam a aceitar qualquer
  requisição vinda pela tailnet. O guard deixa de ser fronteira de segurança.

### 3.2 Ativos

| Ativo | Impacto se vazar |
|---|---|
| Shell no host (`host_shell`) | Execução arbitrária na sua máquina |
| Escrita no host (`host_write_file`/`host_edit`) | Persistência, exfiltração |
| `Modules/.env` | Chaves de provider, `AVA_INTERNAL_TOKEN` |
| Memória de longo prazo | Dados pessoais |
| Telemetria do celular | Localização, notificações |

### 3.3 Adversários

1. **Celular perdido/roubado** — alguém com o aparelho desbloqueado.
2. **Outro dispositivo na tailnet** — nó comprometido ou convidado.
3. **Página comprometida** — XSS no HTML ou origem estranha chamando o bridge.
4. **Rede** — interceptação (mitigada por HTTPS do Tailscale).
5. **Modelo** — a própria Alpha tentando escalar privilégio (prompt injection
   vindo de conteúdo lido).

### 3.4 Contramedidas (resumo)

| Ameaça | Contramedida |
|---|---|
| Porta aberta | `:9011` só em loopback; Tailscale Serve é a única entrada |
| Dispositivo sem token | Middleware exige Bearer em todas as rotas do `:9011` |
| Token vazado | Hash SHA-256 no servidor, revogação na UI, escopo mínimo |
| Celular perdido | Revogar dispositivo; shell exige desbloqueio por biometria/senha |
| Página comprometida | Bridge restrito à origem; grant de shell só emitido pelo Manager |
| Modelo escalando | Shell exige grant por chat; o modelo não consegue emitir grant |
| Fail-open | `AVA_REQUIRE_AUTH=1` no `Modules/.env` |
| Loopback forjado | Rotas sensíveis do `:9011` simplesmente não existem |

## 4. Autenticação

### 4.1 Token de dispositivo

- 32 bytes aleatórios (base64url), gerado no pareamento.
- O Manager guarda só o **SHA-256**; comparação em tempo constante.
- Guardado no APK em `EncryptedSharedPreferences` (Android Keystore).
- Injetado no `localStorage["ava-web"]` (`cfg.token`) — o `H()` do
  `index.html` já manda `Authorization: Bearer`.

### 4.2 Pareamento

1. No desktop: Configurações → **Dispositivos** → "Parear celular" gera um
   código de 6 dígitos com TTL de 2 min, exibido uma vez.
2. No APK: tela de pareamento envia `POST /pair {code, device_name, pubkey}`.
3. O Manager valida o código (uso único, 3 erros invalidam), cria o registro
   em `devices` e devolve o token.
4. O APK guarda o token e abre a WebView.

Rate limit: 5 tentativas/min por IP; código de uso único.

### 4.3 Escopos

| Escopo | O que libera |
|---|---|
| `chat` | Conversar, ver sessões, jobs, uso, grafo |
| `device` | Enviar telemetria e receber comandos do stream |
| `shell` | **Não é escopo estático.** Só via grant (4.4) |

O token móvel nasce com `chat` + `device`. `shell` nunca é gravado no
token: é concedido por grant, por chat, e expira.

### 4.4 Desbloqueio de shell (biometria ou senha do host)

O shell é a operação mais perigosa. Ele não é liberado pelo token: exige um
**grant** emitido pelo Manager depois de uma prova do usuário.

**Quando é pedido:** na primeira vez que um chat originado do celular chama uma
tool de shell. Vale para `host_shell`, `host_shell_kill`, `host_write_file` e
`host_edit` (decidido: escrita no host é tão perigosa quanto o shell).

**Toda tool MCP também exige o grant.** Decidido: não faria sentido proteger só
as tools de host e deixar os MCPs (que também rodam no host: boardview,
cadquery, playwright, alpha-mcp) burlarem a autenticação. O gate é por
**categoria de tool**, não por nome de servidor:

| Categoria | Exemplos | Exige grant? |
|---|---|---|
| Leitura pura | `host_read_file`, `host_list_dir`, `host_glob`, `host_grep`, `view_image` | não |
| Execução/escrita | `host_shell`, `host_shell_kill`, `host_write_file`, `host_edit` | **sim** |
| Qualquer tool MCP | `boardview__*`, `cadquery-3d-printing__*`, `playwright__*`, `alpha-mcp__*` | **sim** |

O gate vive no orchestrator, no ponto único de execução (`_run_one`), antes de
despachar para o snapshot/registry — assim cobre nativo e MCP sem depender de
cada handler.

**Fluxo:**

1. O orchestrator vê que a sessão tem `origin='mobile'` e que a tool é de
   shell. Sem grant válido, **não executa**.
2. Emite SSE `shell_unlock_required {challenge_id, nonce, methods, expires_in:120}`
   e suspende o tool call (fica pendente, não falha).
3. A WebUI mobile abre o modal de desbloqueio com dois caminhos:
   - **Biometria (recomendado):** `AvaNative.unlockShell(challenge_id, nonce)`
     → `BiometricPrompt` → chave EC P-256 do Android Keystore, criada no
     pareamento com `setUserAuthenticationRequired(true)` e
     `setInvalidatedByBiometricEnrollment(true)`, assina
     `nonce || challenge_id` → `POST /device/shell-grant {challenge_id, signature}`.
   - **Senha do host:** campo de senha → `POST /device/shell-grant
     {challenge_id, password}`. A senha é definida no desktop
     (Configurações → Dispositivos → "Senha de desbloqueio de shell") e
     guardada como hash **argon2id** no SQLite do Manager. Nunca vai para o
     celular; o celular só envia o que foi digitado, por HTTPS.
4. O Manager verifica (assinatura com a pubkey registrada no pareamento, ou
   argon2id da senha) e emite um **grant** assinado por HMAC
   (`AVA_DEVICE_GRANT_KEY`, compartilhada entre Manager e orchestrator):
   `{device_id, session_id, app_instance_id, exp}`.
5. O orchestrator valida o grant (HMAC, exp, device, sessão, instância) e
   executa o tool call pendente.
6. **Escopo do grant:** um chat (`session_id`), um aparelho, uma instância do
   app. TTL de 15 min de inatividade; cada novo chat pede de novo.
7. **Reinício do app invalida:** o APK gera um `app_instance_id` aleatório a
   cada processo; o grant carrega esse id. App reiniciou → id novo → o
   orchestrator recusa e pede desbloqueio de novo.
8. **O modelo não emite grant.** O grant só sai do Manager depois da prova; a
   página não tem como forjar (HMAC) nem como pedir em nome do usuário sem o
   modal.

Rate limit na senha: 5 tentativas/min, bloqueio de 5 min após 5 erros.
Auditoria: todo desbloqueio e todo comando de shell ficam em `device_audit`.

### 4.5 SSE e cookie

`EventSource` não manda header. O pareamento também seta um cookie
`HttpOnly; Secure; SameSite=Strict` com o token; o middleware aceita cookie
**apenas** nas rotas SSE (`/orch/execute`, `/graph/events`,
`/orch/device/stream`). Nada de token em query string (vaza em log).

## 5. Etapas

### Etapa 0 — Infraestrutura (manual, ~30 min)

- Tailscale na máquina e no celular, mesma tailnet.
- `tailscale serve --bg --https=443 http://127.0.0.1:9011` → certificado
  Let's Encrypt automático para `ava.<tailnet>.ts.net`.
- ACL da tailnet restringindo o nó da máquina aos seus dispositivos.
- `AVA_REQUIRE_AUTH=1` no `Modules/.env`.
- **Não** expor `:9001` nem `:9000` em `0.0.0.0`.

### Etapa 1 — Autenticação de dispositivo no Manager (~2 dias)

- `Manager/src/device_auth.rs`: tabelas `devices`, `pair_codes`,
  `shell_grants`, `device_audit`; pareamento; middleware Bearer; HMAC de
  grant; argon2id da senha do host.
- Listener `:9011` em `api.rs` com o subconjunto de rotas do celular.
- Rotas que **não** existem no `:9011`: `/host/*`, `/providers/config`,
  `/fs/cwd`, `/preview/register`, `/settings/system`.
- UI desktop: seção **Dispositivos** (parear, listar, revogar, definir senha
  de shell).
- Orchestrator: checagem de grant antes de tool de shell em sessão mobile.

### Etapa 2 — Casca PWA e layout mobile no HTML existente (~2 dias)

- `Manager/manifest.webmanifest`, `Manager/sw.js` (shell cache-first;
  `/orch`, `/memory`, `/mcpapi`, `/graph/events` **nunca** em cache),
  ícones 192/512, `theme-color`, `viewport-fit=cover`.
- `@media (max-width: 820px)` + `body.mobile` (detectado por
  `matchMedia('(pointer:coarse)')`): sidebar em gaveta, composer fixo,
  `100dvh`, `env(safe-area-inset-*)`, alvos de toque ≥ 40 px.
- Em `body.mobile`: esconde TTS, voz, transcrição e todas as seções de
  Configurações exceto **Conexão** e **Dispositivos**.
- Nada é removido do código — só oculto por classe. O desktop fica idêntico.

### Etapa 3 — APK Kotlin base (~2 dias)

`mobile/android/`, Gradle + Kotlin, minSdk 26, targetSdk 35.

- `MainActivity`: `WebView` em `https://ava.<tailnet>.ts.net`,
  `domStorageEnabled`, `setAllowFileAccess(false)`,
  `setAllowContentAccess(false)`, `setMixedContentMode(NEVER_ALLOW)`,
  `setSafeBrowsingEnabled(true)`, `setWebContentsDebuggingEnabled(false)`
  em release.
- `WebViewClient`: bloqueia navegação para fora da origem do Alpha (links
  externos abrem no navegador do sistema); 401 → tela de pareamento.
- `network_security_config.xml`: sem `cleartextTrafficPermitted`.
- Token em `EncryptedSharedPreferences`; `app_instance_id` por processo.
- Tela de pareamento nativa (código de 6 dígitos).

### Etapa 4 — Bridge nativo (~3 dias)

- `WebViewCompat.addWebMessageListener(webView, "AvaNative",
  setOf("https://ava.<tailnet>.ts.net"))` — nunca `addJavascriptInterface`.
- Métodos: `location`, `battery`, `network`, `notifications_recent`,
  `device_info`, `unlockShell`.
- Cada método exige permissão Android concedida e um toggle no app; resposta
  JSON com timestamp.
- Shim no `index.html` (só quando `window.AvaNative` existe).
- Auditoria: toda chamada do bridge vira `POST /device/audit`.

### Etapa 5 — Serviço persistente e notificações (~3 dias)

- `AvaLinkService` (foreground service, tipo `dataSync` no Android 14+):
  SSE em `/orch/device/stream` com o device token; reconexão com backoff.
- Evento `notify` do orchestrator → notificação local no canal "Alpha".
  Sem FCM, sem Google.
- Comandos permitidos pelo stream: **allowlist** (`notify`,
  `request_location`, `request_battery`). Nada de execução arbitrária.
- Notificação permanente "Alpha conectada" com botão "desconectar".
- Permissões: `POST_NOTIFICATIONS` (13+), `ACCESS_FINE_LOCATION`
  (opcional), `FOREGROUND_SERVICE_DATA_SYNC`.

### Etapa 6 — Módulo `Modules/device/` no orchestrator (~2 dias)

- `POST /device/telemetry`, `GET /device/stream`, `POST /device/audit`.
- Tools nativas: `phone_location`, `phone_battery`, `phone_notifications`,
  `phone_notify`.
- Telemetria com TTL (localização expira em 15 min; não vira memória).
- Sessões de dispositivo marcadas com `origin='mobile'`.

### Etapa 7 — Endurecimento e validação (~2 dias)

- Testes: token ausente/errado/revogado → 401 em todas as rotas do `:9011`;
  SSE sem cookie → 401; navegação externa bloqueada; bridge recusa origem
  errada; shell negado sem grant; grant expirado/instância trocada → negado;
  senha errada 5x → bloqueio.
- `cargo build` do Manager, `node --check` no JS, APK assinado (keystore
  fora do repo).
- Conferir que o desktop não mudou (mesma porta, mesmo HTML, sem token).

## 6. Endpoints novos

| Método | Rota | Onde | Auth |
|---|---|---|---|
| POST | `/pair` | Manager `:9011` | código de pareamento |
| GET | `/devices` | Manager `:9011` | device token (chat) |
| DELETE | `/devices/{id}` | Manager `:9011` | device token (chat) |
| POST | `/device/shell-grant` | Manager `:9011` | device token + prova |
| POST | `/device/telemetry` | orchestrator | device token |
| GET | `/device/stream` | orchestrator | device token (cookie SSE) |
| POST | `/device/audit` | orchestrator | device token |

## 7. Variáveis de ambiente

| Variável | Default | O que faz |
|---|---|---|
| `AVA_MOBILE_BIND` | `127.0.0.1` | Bind do listener móvel `:9011` |
| `AVA_MOBILE_PORT` | `9011` | Porta do listener móvel |
| `AVA_DEVICE_GRANT_KEY` | — | HMAC compartilhada Manager↔orchestrator |
| `AVA_SHELL_GRANT_TTL` | `900` | TTL do grant de shell (s) |
| `AVA_REQUIRE_AUTH` | `1` (novo) | Fecha o fail-open do token interno |

## 8. Modelo de dados (SQLite do Manager)

```
devices(id, name, token_hash, pubkey, scopes, created_at, last_seen, revoked_at)
pair_codes(code_hash, expires_at, used_at, device_id)
shell_grants(id, device_id, session_id, app_instance_id, exp, created_at)
device_audit(id, device_id, kind, detail, created_at)
```

Senha do host: `host_shell_password_hash` (argon2id) em tabela `settings`.

## 9. Decisões tomadas e riscos

Decidido:

1. **`host_write_file`/`host_edit` exigem grant de shell** — sim, junto com
   `host_shell`/`host_shell_kill`.
2. **Toda tool MCP exige grant** — o gate é por categoria (leitura pura de host
   passa; execução/escrita e qualquer MCP exigem grant). Ver §4.4.
3. **Escopo padrão do token móvel:** `chat` + `device` (sem shell).
4. **Onde fica o APK:** `mobile/android/` no mesmo repositório.

Riscos que permanecem:

5. **Biometria sem senha:** se o usuário nunca definir a senha do host, só a
   biometria funciona; se o celular não tiver biometria, o shell fica
   indisponível no celular (comportamento desejado).
6. **Tailscale ACL:** restringir o nó da máquina aos seus dispositivos; sem
   isso, qualquer nó da tailnet alcança o `:9011` (e o token ainda barra).
7. **O gate de MCP é por categoria, não por lista de tools.** Uma tool MCP nova
   nasce exigindo grant — o default é negar, não liberar.
