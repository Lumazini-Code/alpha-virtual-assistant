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

### Etapa 1 — Autenticação de dispositivo no Manager (~2 dias) — **IMPLEMENTADA**

Arquivos:

| Arquivo | O que faz |
|---|---|
| `Manager/src/device_auth.rs` | SQLite `Modules/mobile/devices.db`: pareamento, tokens (SHA-256), grants HMAC, senha argon2id, auditoria, rate limit |
| `Manager/src/mobile_api.rs` | Listener `:9011` (loopback): rotas públicas (`/`, assets, `/pair`) + protegidas (middleware Bearer/cookie SSE) |
| `Manager/src/api.rs` | Rotas do desktop (loopback-only): `/devices`, `/devices/pair-code`, `/devices/shell-password`, `/devices/audit`, `DELETE /devices/{id}` |
| `Modules/device_gate.py` | Gate no orchestrator: categoria da tool, verificação HMAC, cache de grant por sessão, challenges pendentes |
| `orchestrator.py` | `device_id`/`app_instance_id` no `ExecuteRequest`, `_CURRENT_MOBILE` ContextVar, gate em `_run_one`, `POST /device/shell-grant`, evento SSE `shell_unlock_required` |
| `Manager/index.html` | Seção "Dispositivos móveis" em Configurações: gerar código, listar/revogar, definir senha de shell |

Fluxo implementado:

1. Desktop gera código de 6 dígitos (`POST /devices/pair-code`, TTL 2 min, uso único).
2. App envia `POST /pair` no `:9011` → recebe `device_id` + token (guardado só como SHA-256) e cookie `HttpOnly` para SSE.
3. Toda rota do `:9011` exige Bearer (ou cookie, só em SSE). Sem token → 401.
4. `/orch/execute` no `:9011` **injeta o `device_id` autenticado** no corpo — o cliente não forja nem omite a origem móvel.
5. No orchestrator, tool de execução/escrita ou MCP em sessão móvel sem grant → emite `shell_unlock_required` e suspende o call.
6. App prova (biometria: assinatura ECDSA P-256 sobre `challenge_id:session_id`; ou senha do host) → `POST /device/shell-grant` no `:9011`.
7. Manager valida, emite grant HMAC `{device_id, session_id, app_instance_id, exp, jti}`, avisa o orchestrator (`POST /device/shell-grant`) e guarda o grant na sessão (próximas tools do mesmo chat não pedem de novo até expirar).
8. Challenge é consumido só depois da prova válida (senha errada não queima o challenge).

Testes: `cargo test --bin ava-tray` → 22 passam (7 novos: pareamento/auth, grant HMAC, senha argon2id + rate limit, challenge single-use, middleware 401/200).

**Publicado e validado em produção (2026-12-26):**

- `cargo test --bin ava-tray` → 22/22 (7 novos).
- `python3 -m unittest discover -s tests` → 179 testes, 1 falha pré-existente (`test_memory_triage` — DB do container é root, host não escreve).
- Stack de dev (`ava-dev`, :19000) validou `POST /device/shell-grant`: 403 grant inválido, 404 challenge inexistente.
- Binário `ava-tray` recompilado em release e instalado; tray reiniciado; listener `:9011` no ar.
- E2E em produção: `/devices` sem token → 401; `/` → 200; `/host/shell` → 404 (rota não existe no listener móvel); pareamento com código válido → token; `/devices` e `/status` com token → 200; código reutilizado → 401; dispositivo revogado → `revoked: true`.
- `AVA_DEVICE_GRANT_KEY` gerada em `Modules/.env` (dev e produção) — o Manager e o orchestrator leem a mesma chave.
- Reload do container `ava` agendado (o `orchestrator.py` é bind mount; o processo precisa recarregar para o gate valer).

Pendente: o app Android (Etapa 3) para exercitar o fluxo de desbloqueio de shell de ponta a ponta.

#### Detalhes da implementação

- `Manager/src/device_auth.rs`: tabelas `devices`, `pair_codes`,
  `shell_grants`, `device_audit`; pareamento; middleware Bearer; HMAC de
  grant; argon2id da senha do host.
- Listener `:9011` em `api.rs` com o subconjunto de rotas do celular.
- Rotas que **não** existem no `:9011`: `/host/*`, `/providers/config`,
  `/fs/cwd`, `/preview/register`, `/settings/system`.
- UI desktop: seção **Dispositivos** (parear, listar, revogar, definir senha
  de shell).
- Orchestrator: checagem de grant antes de tool de shell em sessão mobile.

### Etapa 2 — Casca PWA e layout mobile no HTML existente (~2 dias) — **IMPLEMENTADA**

Arquivos:

| Arquivo | O que faz |
|---|---|
| `Manager/manifest.webmanifest` | Manifest do PWA (standalone, ícones 192/512, tema escuro) |
| `Manager/sw.js` | Service worker: shell cache-first; `/orch`, `/memory`, `/mcpapi`, `/graph/events`, `/preview`, `/device`, `/pair`, `/devices` **nunca** em cache |
| `Manager/assets/icon-192.png`, `icon-512.png` | Ícones gerados do `icon.png` (180×180) |
| `Manager/src/api.rs` | Rotas `/manifest.webmanifest`, `/sw.js` (com `Service-Worker-Allowed: /` e `no-cache`), `/assets/icon-192.png`, `/assets/icon-512.png` |
| `Manager/src/mobile_api.rs` | As mesmas rotas no listener `:9011` (públicas, sem token — o shell precisa delas para instalar) |
| `Manager/index.html` | `<head>`: manifest, theme-color, viewport-fit, apple meta; CSS `@media (max-width:820px)` + `.monly`/`.donly`; JS: `body.mobile` por `matchMedia('(pointer:coarse)')`, registro do SW, seção **Conexão** (endereço do Alpha) e `BASE.mem`/`BASE.mcp` derivados de `cfg.api` |

Comportamento:

- `body.mobile` (toque ou tela ≤ 820px) esconde as seções de desktop das Configurações (`.donly`) e mostra **Conexão** (`.monly`). O desktop não muda.
- A seção Conexão grava `cfg.api`/`cfg.orch` no `localStorage["ava-web"]`; vazio = mesma origem. `/memory` e `/mcpapi` derivam de `apiOrigin()`.
- O service worker só registra em contexto seguro (https/localhost) — em LAN http ele não registra, mas a página funciona.

**Correções de layout no celular (2026-12-26, medidas com Chrome headless 393×851):**

- `body.mobile #drawer{right:-100%}` (especificidade 1,1,1) vencia `#drawer.open{right:0}` (1,1,0) — o drawer nunca abria e o ✕ ficava em x=728. Corrigido com `body.mobile #drawer.open{right:0}`.
- `aside` media 1702px (2× o viewport) e o rodapé (consumo/logs/config) ficava em y=1483: faltava `height:100dvh;max-height:100dvh;overflow:hidden` no `aside` e `#chats{min-height:0}` (o `min-height:64px` do `#chats` impedia o flex de encolher).
- `sw.js`: HTML passou a ser **network-first** (era cache-first, então uma correção do `index.html` ficava presa no cache do celular); assets seguem cache-first; cache `ava-shell-v3`.
- `/sw.js` lê do disco (era `include_bytes!`), então editar o SW vale sem recompilar o tray.

- Drawer fechado com `right:-100%` ainda contava no `scrollWidth` (786 num viewport de 393) e criava scroll horizontal; trocado por `transform:translateX(100%)` + `html.mobile,html.mobile body{overflow:hidden;height:100dvh;overscroll-behavior:none}`. `scrollW` caiu para 393 e `scrollH` para 851.

Medição final (toque emulado, 393×851): `scrollW: 393`, `scrollH: 851` (sem scroll), `aside` 851px, rodapé em y=632 (`footVisible: true`), drawer abre em x=0 com ✕ em x=335 e fecha. Desktop conferido: `body`/`html` sem classe, aside 264px, drawer em `right:-390px`.

Validado em produção (2026-12-26): `/manifest.webmanifest` → 200 `application/manifest+json`; `/sw.js` → 200 `application/javascript` com `service-worker-allowed: /` e `no-cache`; ícones 192/512 → 200 `image/png`; HTML servido contém manifest, `body.mobile`, `c-addr` e `serviceWorker`. `cargo test --bin ava-tray` → 23/23 (1 novo: rotas PWA sem token).

#### Detalhes da implementação

- `Manager/manifest.webmanifest`, `Manager/sw.js` (shell cache-first;
  `/orch`, `/memory`, `/mcpapi`, `/graph/events` **nunca** em cache),
  ícones 192/512, `theme-color`, `viewport-fit=cover`.
- `@media (max-width: 820px)` + `body.mobile` (detectado por
  `matchMedia('(pointer:coarse)')`): sidebar em gaveta, composer fixo,
  `100dvh`, `env(safe-area-inset-*)`, alvos de toque ≥ 40 px.
- Em `body.mobile`: esconde TTS, voz, transcrição e todas as seções de
  Configurações exceto **Conexão** e **Dispositivos**.
- Nada é removido do código — só oculto por classe. O desktop fica idêntico.

### Etapa 3 — APK Kotlin base (~2 dias) — **IMPLEMENTADA (build debug validado)**

Projeto em `mobile/android/` (Gradle 8.11 + Kotlin 2.0.21, AGP 8.7.3, minSdk 26,
targetSdk 35, `ai.alpha.mobile`).

| Arquivo | O que faz |
|---|---|
| `MainActivity.kt` | WebView na URL do Alpha; `domStorageEnabled`, `allowFileAccess=false`, `allowContentAccess=false`, `MIXED_CONTENT_NEVER_ALLOW`, `safeBrowsingEnabled`, debugging off em release; navegação fora da origem abre no navegador; 401 na navegação principal → tela de pareamento |
| `PairActivity.kt` | Tela nativa: endereço + código de 6 dígitos → `POST /pair` no `:9011` → guarda token/device_id |
| `Prefs.kt` | `EncryptedSharedPreferences` (Android Keystore) para endereço, token e device_id; `appInstanceId` aleatório por processo |
| `AndroidManifest.xml` | `usesCleartextTraffic=false`, `allowBackup=false`, permissões só INTERNET/ACCESS_NETWORK_STATE |
| `network_security_config.xml` | Só HTTPS (trust anchors do sistema) |
| `res/layout/activity_pair.xml`, `res/values/*`, `res/mipmap-anydpi-v26/ic_launcher.xml` | UI do pareamento, tema escuro, ícone adaptativo |

Decisões de implementação:

- **Token e `app_instance_id` entram antes de qualquer script da página** via
  `WebViewCompat.addDocumentStartJavaScript(web, js, setOf(origin))` — restrito
  à origem do Alpha. Sem `addJavascriptInterface` (nada de ponte JS exposta).
- O `index.html` envia `app_instance_id` no corpo do `/execute` quando
  `window.__AVA_APP_INSTANCE__` existe (injetado pelo app). O `device_id` é
  injetado pelo Manager no proxy `/orch/execute` do `:9011` — o cliente não
  forja nem omite a origem móvel.
- `app_instance_id` aleatório por processo: reiniciar o app invalida o grant de
  shell (o desbloqueio é pedido de novo).

Build validado (2026-12-26): `gradle --no-daemon assembleDebug` → BUILD
SUCCESSFUL; `app-debug.apk` 6,5 MB; `aapt2 dump badging` confirma
`ai.alpha.mobile`, minSdk 26, targetSdk 35, label "Alpha".

Toolchain usada (fora do repo, em `~/.cache/ava-android`): JDK 17 Temurin
(o JDK 21 do sistema é só JRE — sem `javac` o Gradle falha), Gradle 8.11.1,
Android SDK em `~/Android/Sdk` (platform 35 + build-tools 35.0.0).

Pendente: instalar o APK num aparelho e exercitar o pareamento + o fluxo de
desbloqueio de shell (depende da Etapa 4/5 para o modal e o bridge).

### Etapa 3 — detalhes originais do plano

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

### Etapa 4 — Bridge nativo (~3 dias) — **IMPLEMENTADA**

Arquivos novos no APK:

| Arquivo | O que faz |
|---|---|
| `NativeBridge.kt` | Métodos `device_info`, `battery`, `network`, `location`, `notifications_recent`, `permissions`; cada um devolve JSON com `ts`; sem permissão → `{error:"permission"}` (o app nunca pede sozinho) |
| `BiometricKey.kt` | Chave EC P-256 no Android Keystore (`setUserAuthenticationRequired(true)`, `setInvalidatedByBiometricEnrollment(true)`); pubkey SEC1 vai no `/pair`; assina `challenge_id:session_id` |
| `AlphaNotificationListener.kt` + `NotificationStore.kt` | Lê notificações de outros apps (permissão manual em Configurações do Android) e guarda as últimas 100 em memória |
| `MainActivity.kt` | `WebViewCompat.addWebMessageListener("AvaNative", setOf(origin))` (5 args, com `isMainFrame`); `unlockShell` abre o `BiometricPrompt` com `CryptoObject`; `requestLocationPermission` |
| `PairActivity.kt` | Envia a pubkey biométrica no `/pair` |
| `AndroidManifest.xml` | Permissões opcionais (localização, POST_NOTIFICATIONS, USE_BIOMETRIC) + `AlphaNotificationListener` com `BIND_NOTIFICATION_LISTENER_SERVICE` |

No `index.html`:

- Shim `avaNative` (`available`, `call(method,args)` com id por chamada e timeout de 20 s) sobre `window.AvaNative.postMessage`; resposta chega em `window.__avaNativeReply(id, json)`.
- `nativeCall()` audita toda chamada em `POST /device/audit` (best-effort).
- Modal `#unlock` aberto pelo evento SSE `shell_unlock_required`: botão de biometria (só quando `avaNative.available`) e campo de senha do host; ambos chamam `POST /device/shell-grant`.
- `POST /device/audit` no listener `:9011` (autenticado, grava em `device_audit`).

Validado: `cargo test --bin ava-tray` → 24/24 (1 novo: `post_audit_records_bridge_call`); `node --check` OK; APK debug 7,7 MB com as permissões novas; em produção o HTML tem o shim e o modal (11 ocorrências), `POST /device/audit` sem token → 401, e o shim resolveu uma chamada `battery` com o bridge simulado no Chrome.

**Ajuste pós-teste em aparelho (2026-12-26):** o Play Protect bloqueou a instalação
("O app foi bloqueado para proteger seu dispositivo — esse app pode pedir acesso a
dados sensíveis"). A causa eram as permissões da Etapa 4: `ACCESS_FINE_LOCATION`/
`ACCESS_COARSE_LOCATION` e o `NotificationListenerService` (acesso a notificações).
Removidas do manifest e do código (`AlphaNotificationListener.kt`/`NotificationStore.kt`
apagados; `NativeBridge` ficou com `device_info`, `battery`, `network`, `biometric`).
O APK agora só pede INTERNET, ACCESS_NETWORK_STATE, POST_NOTIFICATIONS e USE_BIOMETRIC.

Biometria mais tolerante: a chave do Keystore não é mais presa ao sensor
(`setUserAuthenticationRequired(false)`) — em aparelho sem digital cadastrada uma
chave presa não assina nada. Quem exige a prova é o `BiometricPrompt` com
`BIOMETRIC_WEAK or DEVICE_CREDENTIAL` (biometria fraca OU PIN/padrão do aparelho).
O modal só mostra o botão de biometria quando `AvaNative.biometric()` diz que há
biometria/PIN; senão fica só a senha do host.

**Instalação via adb (2026-12-26):** o Play Protect bloqueia o APK com permissões
sensíveis, então a instalação é por `adb install` (ignora o Play Protect). As
permissões de localização e o `NotificationListenerService` foram **restauradas**
(`NativeBridge` voltou com `location`, `notifications_recent`, `permissions`,
`requestLocationPermission`; manifest com `ACCESS_FINE_LOCATION`,
`ACCESS_COARSE_LOCATION` e o serviço `AlphaNotificationListener`).

```bash
adb install -r mobile/android/app/build/outputs/apk/debug/app-debug.apk
```

Pré-requisito: aceitar o diálogo "Permitir depuração USB?" na tela do celular
(`adb devices` precisa mostrar `device`, não `unauthorized`).

**Instalado em 2026-12-26** (Redmi Note 14, `24117RN76L`, `adb install -r` → Success).
Permissões concedidas por adb (o app não pede sozinho):

```bash
adb shell pm grant ai.alpha.mobile android.permission.ACCESS_FINE_LOCATION
adb shell pm grant ai.alpha.mobile android.permission.ACCESS_COARSE_LOCATION
adb shell pm grant ai.alpha.mobile android.permission.POST_NOTIFICATIONS
adb shell cmd notification allow_listener ai.alpha.mobile/ai.alpha.mobile.AlphaNotificationListener
```

O `allow_listener` exige o nome COMPLETO do componente
(`pacote/pacote.Classe`); com `pacote/.Classe` o comando sai sem erro e não
habilita nada. Conferir com `adb shell settings get secure enabled_notification_listeners`.

App aberto: WebUI carregou no layout mobile, pareamento ativo
(`dev_qVQjg67IAGL8`, escopos `chat,device`).

**Bridge validado no aparelho (2026-12-26, Redmi Note 14, Android 16):**

- **Bug do shim corrigido.** O shim esperava uma função global
  `window.__avaNativeReply(id, json)` que nunca é chamada. O contrato real do
  `WebViewCompat.addWebMessageListener` é `window.AvaNative.onmessage = (ev) => ...`
  com `ev.data` (string). Era isso que dava `bridge:biometric falha — timeout`
  no audit e escondia o botão de biometria. O `onmessage` agora é ligado na
  primeira chamada (o objeto injetado pode aparecer depois do parse do script).
- **Todos os métodos responderam com dados reais**: `device_info` (Xiaomi
  24117RN76L, Android 16, sdk 36), `battery` (66%, carregando), `network`
  (wifi+vpn), `biometric` (available: true), `permissions` (location,
  notifications, post_notifications todos true), `location` (lat/lon reais,
  provider network, accuracy 22 m), `notifications_recent`.
- **Listener de notificações**: depois do `allow_listener` o componente fica na
  lista de habilitados mas o sistema pode não vinculá-lo (não aparece em "Live
  notification listeners"). Um ciclo `disallow_listener` → `allow_listener`
  força o bind; a partir daí as notificações chegam ao buffer (testado com
  `cmd notification post`).

Teste via CDP no aparelho (build debug tem WebView debugging):
`adb forward tcp:9222 localabstract:webview_devtools_remote_<pid>` e
`Runtime.evaluate` com `awaitPromise` em `avaNative.call(...)`.

**Desbloqueio por biometria validado (2026-12-26, 18:16):** audit mostra
`bridge:biometric ok` → `bridge:unlockShell ok` → `shell_grant` na mesma
sequência, e o shell executou. Três correções foram necessárias:

1. `BiometricKey.sign()` não chamava `ensureKey()` — `getKey()` devolvia null e o
   cast estourava ("null cannot be cast to non-null type PrivateKey"). Agora
   `sign()` garante a chave antes de assinar.
2. A pubkey do dispositivo pareado era NULL (o pareamento aconteceu antes de a
   chave existir). Novo `POST /device/pubkey` no `:9011` + `registerPubkey()` no
   boot da WebUI: o app reenvia a pubkey do Keystore ao abrir.
3. **O Android assina em DER** (`SEQUENCE { r, s }`) e o `p256` espera raw r||s.
   `verify_biometric_signature` agora aceita os dois (DER quando o primeiro byte
   é `0x30`). Teste Rust `verifies_der_and_raw_ecdsa_signatures` cobre os dois
   formatos.

UI do desbloqueio: virou **popup** (`body.mobile dialog#unlock` com
`width:min(92vw,420px);height:auto`), não tela cheia. O leitor de biometria abre
**automaticamente** ao abrir o popup; o campo de senha só aparece se a biometria
falhar, for cancelada ou não existir no aparelho.

### Etapa 4 — detalhes originais do plano

- `WebViewCompat.addWebMessageListener(webView, "AvaNative",
  setOf("https://ava.<tailnet>.ts.net"))` — nunca `addJavascriptInterface`.
- Métodos: `location`, `battery`, `network`, `notifications_recent`,
  `device_info`, `unlockShell`.
- Cada método exige permissão Android concedida e um toggle no app; resposta
  JSON com timestamp.
- Shim no `index.html` (só quando `window.AvaNative` existe).
- Auditoria: toda chamada do bridge vira `POST /device/audit`.

### Correções pós-instalação no aparelho (2026-12-26)

1. **Seletor de modelo dava HTTP 404 no catálogo.** O listener `:9011` não tinha
   `/providers`, `/providers/config` nem `/providers/profiles` — só o desktop tinha.
   As três foram expostas em **leitura** no `:9011` (devolvem só `key_hint`
   mascarado; a chave nunca sai do host). O `PUT /providers/config` continua só
   no desktop, e no celular o diálogo de provedor mostra um aviso em vez do
   catálogo (o botão "Cadastrar / trocar provedor" virou `.donly`).
2. **Chats do computador não apareciam (e todo o proxy `/orch` dava 401).** O
   proxy do `:9011` repassava o `Authorization: Bearer <token de dispositivo>`
   ao orchestrator, que espera o token INTERNO. Agora `strip_device_auth()`
   remove o header antes do `proxy_upstream` (que injeta o interno) — vale para
   `/orch`, `/memory` e `/mcpapi`.

Verificado: `/providers`, `/providers/config`, `/providers/profiles` e
`/orch/sessions` → 200 com token de dispositivo.

### Etapa 5 — Serviço persistente e notificações (~3 dias) — **IMPLEMENTADA**

| Arquivo | O que faz |
|---|---|
| `AvaLinkService.kt` | Foreground service (`dataSync`) com SSE em `/orch/device/stream`; reconexão com backoff exponencial (2s → 60s); notificação permanente "Alpha conectada" com botão "Desconectar"; canal `ava_alpha` para as notificações recebidas |
| `orchestrator.py` | `DeviceHub` (fila por device_id, em RAM) + `GET /device/stream` (SSE com keepalive de 20s), `POST /device/notify` (empurra `notify`), `GET /device/connected` |
| `Manager/src/mobile_api.rs` | `GET /orch/device/stream` injeta o `device_id` AUTENTICADO na query (o cliente não escolhe o próprio id) e repassa o SSE sem buffer |
| `AndroidManifest.xml` | `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_DATA_SYNC`, `<service .AvaLinkService foregroundServiceType="dataSync">` |
| `MainActivity.kt` | `AvaLinkService.start(this)` ao abrir |

Allowlist de comandos no stream: `notify`, `request_location`, `request_battery` — nada de execução arbitrária.

Validado no aparelho (2026-12-26): `GET /device/connected` → `{"dev_qVQjg67IAGL8":1}`;
`POST /device/notify` → `{"ok":true,"delivered":1}`; a notificação apareceu no painel do
Redmi Note 14 ("Teste Alpha — notificacao via SSE proprio") junto da permanente
"Alpha conectada". Sem FCM, sem Google.

### Etapa 5 — detalhes originais do plano

- `AvaLinkService` (foreground service, tipo `dataSync` no Android 14+):
  SSE em `/orch/device/stream` com o device token; reconexão com backoff.
- Evento `notify` do orchestrator → notificação local no canal "Alpha".
  Sem FCM, sem Google.
- Comandos permitidos pelo stream: **allowlist** (`notify`,
  `request_location`, `request_battery`). Nada de execução arbitrária.
- Notificação permanente "Alpha conectada" com botão "desconectar".
- Permissões: `POST_NOTIFICATIONS` (13+), `ACCESS_FINE_LOCATION`
  (opcional), `FOREGROUND_SERVICE_DATA_SYNC`.

### Etapa 6 — Módulo `Modules/device/` no orchestrator (~2 dias) — **IMPLEMENTADA**

| Arquivo | O que faz |
|---|---|
| `Modules/device/store.py` | `DeviceStore` em RAM: última telemetria por device_id com TTL (location 15 min, battery 5 min, notifications 30 min) + `wait_for` (espera a resposta do aparelho) |
| `orchestrator.py` | `POST /device/telemetry`, `GET /device/telemetry/{id}`, `POST /device/request` (pede ao aparelho pelo stream); tools nativas `phone_location`, `phone_battery`, `phone_notifications`, `phone_notify` |
| `Manager/src/mobile_api.rs` | `POST /orch/device/telemetry` injeta o `device_id` AUTENTICADO no corpo (o app não escolhe o próprio id) |
| `AvaLinkService.kt` | responde a `request_location`/`request_battery`/`request_notifications` coletando e empurrando a telemetria |
| `NativeBridge.kt` | passou a receber `Context` (o serviço não é Activity) |
| `Modules/device_gate.py` | `phone_*` **não** exigem grant de shell (leem o próprio aparelho, não executam no host) |

Fluxo: a tool lê o store com TTL; se o dado está velho ou ausente, publica
`request_<kind>` no stream do aparelho e espera a telemetria chegar (12 s).
Cache **vazio** não vale (`_telemetry_has_data`): uma lista de notificações
vazia não pode ficar 30 min impedindo o pedido ao aparelho.

Validado no aparelho (2026-12-26): `phone_battery` → 67% carregando;
`phone_location` → lat/lon reais (age 0.0, pediu na hora); `phone_notify` →
`delivered: 1`; `phone_notifications` → item real do buffer.
Testes: `tests/test_device_module.py` (7 casos: TTL, wait_for, snapshot, gate).

### Etapa 6 — detalhes originais do plano

- `POST /device/telemetry`, `GET /device/stream`, `POST /device/audit`.
- Tools nativas: `phone_location`, `phone_battery`, `phone_notifications`,
  `phone_notify`.
- Telemetria com TTL (localização expira em 15 min; não vira memória).
- Sessões de dispositivo marcadas com `origin='mobile'`.

### Notificação de fim de turno + ícone branco (2026-12-26)

- **Notificação ao terminar a resposta**: no `_execute_stream_generator`, antes do
  `done`, quando `req.device_id` está presente (turno veio do celular), o
  orchestrator publica `notify` no `DEVICE_HUB` com título "Alpha respondeu" e
  o começo da resposta (160 chars, tag `turn-done`). O `AvaLinkService` recebe
  pelo SSE e posta a notificação local. Best-effort (try/except).
- **Ícone do app**: o foreground é preto e o fundo do adaptive icon era
  `#1c1c1b` (quase preto) — o glifo sumia. `ic_launcher_background` virou
  `#ffffff`.

Validado: `POST /device/notify` → `delivered: 1` com o aparelho conectado ao
stream; `aapt2 dump resources` confirma `ic_launcher_background = #ffffffff`.
APK compilado (19:58) — falta instalar no aparelho (adb desconectado).

### Grafo vazio no celular (2026-12-26)

As rotas do grafo existiam no listener móvel, mas o front as chamava SEM
autorização: `EventSource('/graph/events')` (não manda header) e
`fetch('/graph/snapshot')` / `fetch('/graph/replay')` sem `H()`. No desktop não
há auth; no celular o middleware exige o token de dispositivo → 401 e o grafo
ficava vazio.

Corrigido: `startEvents()` virou `fetch('/graph/events', {headers: H()})` + o
helper `sse()` com reconexão (AbortController), e os dois `fetch` do grafo
passaram a mandar `H()`. Validado: `/graph/snapshot` e `/graph/status` → 200
com token de dispositivo.

### Logs do ambiente davam 404 no celular (2026-12-26)

A aba "Logs do ambiente" chama GET /docker/logs?tail=200, que só existia no
listener do desktop (:9001). O listener móvel (:9011) não tinha a rota → 404.
Exposta em leitura no :9011 (autenticada pelo token de dispositivo, como as
demais): `get_docker_logs` e `LogsQuery` viraram pub(crate) em api.rs e a rota
foi registrada no router protegido do mobile_api.rs.

Validado: /docker/logs sem token → 401; com token de dispositivo → 200 com as
linhas reais do container ava.

### Fotos não carregavam no APK (2026-12-26)

O file chooser abria (DocumentsUI), mas o anexo nunca chegava: o WebView
estava com `allowContentAccess = false` e o picker devolve URIs `content://`.
Com o acesso a content desligado o `FileReader` falha e o `rd.onerror`
removia o anexo em silêncio. Corrigido: `allowContentAccess = true` (a
navegação continua restrita à origem do Alpha por `shouldOverrideUrlLoading`),
e o `rd.onerror` agora mostra um toast em vez de falhar calado.

### Ajustes do composer no celular (2026-12-26)

1. **Menu de anexos**: o botão 📎 agora abre um menu com "📄 Arquivos" e
   "📂 Pasta inteira" (o botão 📂 separado saiu do composer).
2. **Pasta de trabalho (cwd) escolhida NO COMPUTADOR**: no celular, o botão 📁
   abre o diálogo #cwddlg, que navega as pastas do host pelo listener móvel.
   Rotas novas no :9011:
   - POST /device/cwd-grant — emite um grant de cwd (mesma prova do shell:
     biometria ou senha do host). O grant é um HMAC com escopo cwd
     (session_id/app_instance_id = "cwd"), TTL 15 min.
   - GET /host/dirs?path= — lista subpastas do host (só diretórios, sem
     ocultos). Exige o header X-Ava-Cwd-Grant.
   - PUT /host/cwd — grava a pasta de trabalho no mesmo store do desktop
     (cache/webui_cwd.json, chave general). Exige o mesmo grant.
   Sem grant → 403. O celular nunca lê arquivos do host por essas rotas, só
   lista diretórios e grava o cwd.
3. **Carregamento de arquivos no APK**: o WebView não tinha WebChromeClient,
   então <input type=file> não abria nada. Adicionado onShowFileChooser +
   onActivityResult (múltipla seleção quando o input é multiple).

Validado: /host/dirs sem grant → 403; cwd-grant com senha errada → 403;
com grant válido /host/dirs → 200 (lista de /home/felipe) e PUT /host/cwd
→ 200 gravando cache/webui_cwd.json.

### Otimização de desempenho no celular (2026-12-26)

Sintoma: o app travava ao enviar mensagem (o teclado fechava no meio do congelamento).

Medido no aparelho (Chrome DevTools via CDP, 393×851):

| Antes | Depois |
|---|---|
| chat com 687–790 mensagens, **35.585 nós DOM**, 1,7 MB de HTML | 61 bolhas, **1.507 nós**, 121 KB |
| `draw(true)` **3.994 ms** | 274 ms |
| `draw()` (delta) **227 ms** | 1,5 ms |
| envio completo **285 ms** | **37 ms** |
| hydrate **5,5 s / 4,9 MB** | 573 ms / 755 KB |

Causas e correções:

1. **Renderização sem janela** — `draw(true)` repintava o chat inteiro (687 mensagens).
   Agora só as últimas `WIN_STEP=60` bolhas viram DOM, com botão "Carregar N mensagens
   anteriores" (preserva o scroll ao crescer a janela).
2. **`draw()` reconstruía tudo a cada delta** — comparava `box.children.length` com
   `ms.length`; com a janela isso nunca batia. Agora compara com o esperado
   (`shown.length + botão`), e o `appendMsg` mantém o botão `#ms-more` no lugar
   (o `while` de poda parava no botão e a janela crescia de volta).
3. **`appendMsg`** — o envio chamava `draw(true)` só para mostrar a bolha nova;
   agora acrescenta as duas bolhas (usuário + assistente) sem repintar.
4. **`HISTORY_LIMIT` 100000 → 400** — o hydrate baixava o ledger inteiro (4,9 MB,
   1522 mensagens). O `send` fazia `await hydrate(c)` sempre; agora só espera se
   houver hidratação em voo (`c._hydrating`).
5. **`max_tool_chars=4000`** no `/session/{id}/messages` — o corpo das mensagens de
   tool dominava o payload (695 KB de 1 MB; uma única tool tinha 226 KB). O corte
   cobre `content` string E lista multi-part, e troca part `image_url` (base64,
   221 KB) por `[imagem]`.

### Etapa 7 — Endurecimento e validação (~2 dias) — **IMPLEMENTADA**

Testes adicionados:

| Suíte | Casos novos |
|---|---|
| `Manager/src/mobile_api.rs` (Rust) | token revogado → 401; cookie aceito SÓ em rota SSE (em `/devices` → 401); SSE sem token nem cookie → 401 |
| `tests/test_device_module.py` (Python) | grant expirado rejeitado; assinatura adulterada rejeitada; grant preso a device/sessão/instância (instância nova = app reiniciou → negado); cache de grant por sessão |

Resultado: `cargo test --bin ava-tray` → **28/28**; `python -m unittest discover -s tests`
→ 191 testes, 1 falha pré-existente (`test_memory_triage` — DB do container é root).

**APK assinado**: keystore de release fora do repo
(`~/.cache/ava-android/ava-release.jks`, alias `ava`), lida por env
(`AVA_ANDROID_KEYSTORE`/`AVA_ANDROID_STORE_PASS`/`AVA_ANDROID_KEY_ALIAS`/`AVA_ANDROID_KEY_PASS`)
com fallback para o caminho padrão. `assembleRelease` → `app-release.apk` 5,5 MB,
`apksigner verify` confirma `CN=Alpha AI`, e o release **não** é debuggable
(`WebView.setWebContentsDebuggingEnabled(false)`).

**Desktop conferido**: `:9001` sem token → 200 (inalterado); `:9011` sem token → 401;
`:9011/` → 200 (WebUI servida).

**Sessão marcada com `origin`**: coluna nova em `session` (migração guardada por
`PRAGMA table_info`), `origin='mobile'` quando o turno vem do celular
(`req.device_id` presente), `'desktop'` caso contrário.

### Etapa 7 — detalhes originais do plano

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
