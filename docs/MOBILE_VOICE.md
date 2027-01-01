# Alpha móvel — voz no celular (wake word local, ASR no PC)

> Status: **plano aprovado, Etapas 0–7 concluídas**. Fonte única do desenho.
> Complementa `docs/MOBILE.md` (APK + Tailscale + notificações). O
> `docs/MOBILE.md` continua valendo para o resto; a restrição "sem TTS, sem
> transcrição" era sobre as **configurações** de desktop, não sobre este
> recurso.

## 1. Objetivo

O celular vira assistente de voz: wake word e VAD rodam no aparelho (nada sai
do telefone antes da ativação), ASR e embedding de locutor rodam no PC, e a
resposta volta em texto + áudio pelo mesmo SSE.

Decisões tomadas:

- **Modelo do KWS embutido no APK** (nunca mudou desde que o módulo de voz
  existe; 13 MB). Sem download em runtime.
- **Wake words**: "Alpha", "hey Alpha" e "ô Alpha" — as três no mesmo
  `keywords.txt` (fonemas do modelo gigaspeech).
- **Overlay de ativação** no estilo Google Assistente (tela que abre quando a
  wake word dispara). O desenho visual entra na Etapa 5, com a foto de
  exemplo do usuário.

## 2. Arquitetura

```
Celular (APK Kotlin)                      Sua máquina
┌────────────────────────────┐           ┌─────────────────────────────────────┐
│ AvaVoiceService (FGS mic)  │           │ Manager :9011                       │
│  AudioRecord 16k mono      │           │  /orch/voice/utterance (proxy SSE)  │
│  silero VAD + KWS sherpa   │──HTTPS───▶│        │                            │
│  wake → VoiceOverlay       │  tailnet  │        ▼                            │
│  PCM da frase ─────────────┼──────────▶│ orchestrator :9000                  │
│  ◀── SSE: transcript,      │           │  POST /voice/utterance              │
│      delta, audio (PCM)    │           │   ├─ transcribe :9100 /utterance    │
│  AudioTrack (TTS)          │           │   ├─ /voice-dict/read (kNN CAM++)   │
└────────────────────────────┘           │   └─ turno normal, tts_output=client│
                                         │ transcribe (host)                   │
                                         │  ASR nemotron + CAM++ (sessão nova) │
                                         └─────────────────────────────────────┘
```

O celular faz só o que precisa ser local: VAD, wake word e endpointing. ASR,
embedding e o turno ficam no PC. O áudio só sai do aparelho depois da wake
word.

## 3. Contrato

### 3.1 transcribe `:9100` — `POST /utterance`

- body: PCM s16le mono 16 kHz
- header `X-Sample-Rate: 16000` (recusa outro, como o `/speaker/embed`)
- teto do body: 60 s (1.920.000 bytes)
- resposta 200:
  ```json
  {"ok":true,"text":"...","embedding":[192 floats],"duration_ms":1234,"asr_ms":800,"embed_ms":150}
  ```
- `embedding` vazio se o CAM++ não estiver carregado ou o áudio for degenerado
- erros: 400 (body vazio/curto/longo, sample rate errado), 503 (ASR não
  carregado), 500 (falha do ASR)
- `GET /health` ganha `"asr": true`

### 3.2 orchestrator `:9000` — `POST /voice/utterance`

- body: PCM s16le mono 16 kHz
- headers: `X-Sample-Rate`, `X-Wake-Word`, `X-Session-Id`
- resposta: SSE com `transcript` `{text, speaker:{name, score}|null}` e
  depois os eventos normais do `/execute` (`delta`, `tool_call`,
  `audio_start`, `audio`, `done`)
- reusa `_ingest_voice_context` (kNN em `/voice-dict/read`) e
  `_execute_stream_generator` com `tts_output=client`

### 3.3 Manager `:9011`

- `POST /orch/voice/utterance` — injeta `device_id` autenticado, resposta em
  streaming (handler dedicado, no molde do `proxy_orch_execute`; o
  `proxy_upstream` genérico faz `to_bytes` e engoliria o SSE)
- `GET /orch/voice/kws-model` — zip com encoder/decoder/joiner + `tokens.txt`
  + `keywords.txt` (opcional; o APK embute o modelo, a rota serve para
  inspecionar/atualizar sem rebuild)

## 4. Wake words

`Modules/Models/sherpa-onnx/keywords.txt` (fonemas do modelo gigaspeech):

```
AO1 L F AE1 :2
HH EY1 EH1 L F ER0 :2
OW1 AO1 L F AE1 :2
```

- "Alpha" → `AO1 L F AE1`
- "hey Alpha" → `HH EY1 EH1 L F ER0`
- "ô Alpha" → `OW1 AO1 L F AE1`

O mesmo arquivo vai embutido no APK. O boost `:2` é o que já estava em uso.

**Por que não são os fonemas "de dicionário"**: o modelo zipformer gigaspeech
foi treinado em inglês, e o ASR do próprio modelo transcreve "Alpha" falado em
português como `AO1 L F AE1` (não `AE1 L F AH0`, que é a pronúncia inglesa).
Com os fonemas ingleses o KWS nunca disparava (0 hits, medido com áudio TTS e
com o wav oficial do modelo). Os fonemas acima foram obtidos rodando o próprio
modelo como ASR sobre o áudio em pt-BR e confirmados com o KWS (hits=1 nas
três). Para mudar a wake word, faça o mesmo: rode o modelo como ASR no áudio
alvo e use os fonemas que ele emitir.

## 5. Etapas

### Etapa 0 — Contrato e doc — **CONCLUÍDA**

Este documento.

### Etapa 1 — transcribe: rota de utterance — **CONCLUÍDA**

`Modules/transcribe/main.cpp`:

- modelo carregado em dois passos (`transcribe_model_load_file` +
  `transcribe_session_init`) para a sessão do microfone e a do HTTP
  compartilharem o modelo;
- `POST /utterance` numa thread por conexão, com mutex na sessão de ASR
  (o servidor era um accept loop serial e um ASR de 5 s bloquearia o
  `/health`);
- `TRANSCRIBE_NO_MIC=1` para subir sem capturar o microfone (teste headless).

Testes executados (2026-12-27):

- `./build.sh linux` e `./build.sh windows` — ambos compilam;
- `TRANSCRIBE_NO_MIC=1 TRANSCRIBE_HTTP_PORT=19100 ./transcript` sobe e
  `GET /health` devolve `{"ok":true,"speaker":true,"asr":true}`;
- WAV de `alpha-mess/assets/vo1.wav` convertido para 16k PCM em Python puro
  (não há ffmpeg/sox no host) → `POST /utterance` devolve
  `text="Toda conversa tem cem coisas só três merecem ser lembradas."`,
  embedding de 192 dims, `asr_ms≈1100`, `embed_ms≈40`;
- `X-Sample-Rate: 44100` → 400; body vazio → 400; áudio de 6 ms → 200 com
  `text=""` e `embedding=[]`;
- `GET /health` responde em 3 ms durante um `/utterance` em andamento
  (thread por conexão funcionando);
- SIGINT encerra limpo.

Pitfall encontrado: responder 400 com o body ainda não lido faz o kernel
mandar RST e o cliente perde a resposta (`ConnectionResetError`). O handler
lê o body inteiro antes de validar.

### Etapa 2 — orchestrator: `POST /voice/utterance` — **CONCLUÍDA**

`orchestrator.py`:

- body PCM s16le mono 16 kHz (teto 60 s); `X-Sample-Rate` diferente de 16000 → 400;
- chama `POST /utterance` no transcribe (ASR + CAM++), alimenta o cache de voz
  via `_ingest_voice_context` e emite `event: transcript`
  (`{text, speaker, wake_word, duration_ms, asr_ms, embed_ms}`);
- texto vazio → `done` com `reason=empty_transcript`, sem turno;
- texto válido → `_execute_stream_generator` com `tts_output=client`,
  `source=voice`, `session_id` do header `X-Session-Id`;
- `X-Device-Id`/`X-App-Instance-Id` (injetados pelo Manager) viram
  `device_id`/`app_instance_id` do turno, então o gate móvel de shell vale aqui;
- transcribe fora → 503; transcribe 5xx → 502; 4xx → 400.

Testes executados (2026-12-27):

- `tests/test_voice_utterance.py` — 8 casos (body vazio, sample rate errado,
  teto, transcribe offline, 503→502, texto vazio, turno com tts_output=client,
  embedding alimenta o contexto e o speaker aparece no transcript): 8/8 OK;
- e2e no orchestrator de desenvolvimento (`:19000`, banco de sessão temporário)
  com o transcribe real em `:19100`: WAV `vo1.wav` → 16k PCM →
  `transcript` com o texto correto (`asr_ms≈1095`, `embed_ms≈40`) e o turno
  completo em SSE (meta, reasoning, tool_call, nested_tool, step_done).

### Etapa 3 — Manager: proxy da rota — **CONCLUÍDA**

`Manager/src/mobile_api.rs`:

- `POST /orch/voice/utterance` — handler dedicado (corpo binário, teto 2 MiB),
  injeta `X-Device-Id`/`X-App-Instance-Id` autenticados, repassa
  `X-Sample-Rate`/`X-Wake-Word`/`X-Session-Id` e devolve o SSE sem buffer;
- `GET /orch/voice/kws-model` — ZIP "stored" (CRC32 próprio, sem dependência
  nova) com encoder/decoder/joiner + `tokens.txt` + `keywords.txt` de
  `Modules/Models/sherpa-onnx`; 404 se faltar arquivo.

Testes executados (2026-12-27):

- `cargo test --bin ava-tray` → 34/34 (6 novos: CRC32 vetor conhecido, ZIP
  com headers local/central, 401 sem token, injeção de device_id + SSE
  preservado, ZIP com os 5 arquivos, 404 quando ausente);
- ZIP gerado validado com `zipfile` do Python (`testzip()` = None, conteúdo
  de 100 kB íntegro).

### Etapa 4 — APK: captura + KWS + VAD — **CONCLUÍDA**

`mobile/android`:

- `AvaVoiceService` (foreground service `microphone`): `AudioRecord` 16 kHz
  mono → silero VAD (janela 512) → `KeywordSpotter` do sherpa-onnx com o
  MESMO modelo gigaspeech e o MESMO `keywords.txt` do host. O KWS só é
  alimentado dentro de segmentos de fala (em silêncio o custo é zero);
- `VoiceEndpoint` — máquina de estados pura (preroll 7 frames, onset 2,
  silêncio 400 ms / 1500 ms após a wake word, teto 30 s), testável em JVM;
- AAR do sherpa-onnx 1.12.14 em `app/libs/` com `abiFilters` só
  `arm64-v8a`; modelo KWS + `tokens.txt` + `keywords.txt` + `silero_vad.onnx`
  em `app/src/main/assets/`;
- permissões `RECORD_AUDIO` e `FOREGROUND_SERVICE_MICROPHONE`; bridge
  `voice_status`/`voice_start`/`voice_stop`; toggle "Escutar wake word" na
  seção Conexão (só no APK);
- versão 0.2.0 (versionCode 2).

Testes executados (2026-12-27):

- `gradle testDebugUnitTest` → 7/7 (silêncio não abre segmento, onset com
  preroll, frase sem wake word descartada, wake word entrega o PCM, limite
  maior depois da wake word, reset, teto de duração);
- `gradle assembleDebug` e `assembleRelease` compilam; APK debug instalado
  no aparelho (Xiaomi, Android 16, arm64-v8a) via `adb install -r -g`;
- no aparelho: toggle liga → `AvaVoiceService` em foreground, AudioRecord
  16 kHz mono ativo, notificação "Alpha escutando", sherpa-onnx carrega VAD e
  KWS sem erro; toggle desliga → serviço para e o processo sobrevive.

Pitfall encontrado: `onDestroy` chamava `releaseEngine()` enquanto a thread do
loop ainda estava dentro de `read()`/`compute()` — dois threads liberando os
mesmos objetos nativos = double free (Scudo aborta o processo com SIGABRT).
Agora `onDestroy` só para o `AudioRecord` e faz `join` na thread; o
`releaseEngine()` roda apenas no `finally` do loop.

### Etapa 5 — APK: overlay + envio + reprodução — **CONCLUÍDA**

Desenho (docs/print 1.png e print 2.png): **popup deitado** de cantos
arredondados ancorado na parte inferior da tela (o resto da tela fica
transparente — tema `windowIsTranslucent`, sem dim). Ícone branco da Alpha
meio "fora" da borda superior do cartão, 5 barras que reagem à voz à esquerda
e a transcrição em tempo real à direita. Quando a frase fecha, as barras
encolhem até sumir e a mensagem do usuário aparece como bolha de chat; a
resposta da Alpha entra abaixo. O cartão cresce com o texto (wrap_content).

`mobile/android`:

- `VoiceOverlayActivity` (`showWhenLocked`, `turnScreenOn`, tema escuro):
  barras animadas (repouso + nível de voz), transcrição parcial, transição
  (barras encolhem → bolha do usuário → bolha da resposta);
- `VoiceSession`: manda o PCM em pedaços para
  `POST /orch/voice/utterance/stream` (texto parcial a cada pedaço; o último
  com `X-Final=1`), depois dispara o turno em `POST /orch/execute` e lê o SSE
  (`delta` → resposta, `audio_start`/`audio` → TTS);
- `VoiceAudio`: `AudioTrack` PCM s16le mono 44,1 kHz (streaming);
- `VoiceCoordinator`: liga o `AvaVoiceService` ao overlay (abre na wake word,
  repassa nível e chunks; buffer para os chunks que chegam antes da sessão);
- `ic_alpha_white.png` gerado do canal alfa do ícone do launcher.

Rotas novas no PC:

- transcribe `POST /utterance/stream` (headers `X-Stream-Id`, `X-Final`,
  `X-Sample-Rate`): sessão de ASR por id, texto parcial a cada pedaço e
  embedding no final;
- orchestrator `POST /voice/utterance/stream`: repassa ao transcribe e, no
  final, alimenta o cache de voz e devolve o speaker;
- Manager `POST /orch/voice/utterance/stream`: proxy com injeção do
  `device_id` autenticado.

Testes executados (2026-12-27):

- `gradle testDebugUnitTest` → 7/7 (máquina de estados do endpointing);
- streaming no transcribe (porta 19100) e pelo orchestrator/Manager:
  `vo1.wav` em 5 pedaços → texto parcial crescendo ("Toda con" → "Toda
  conversa tem cem" → ...) e no final o texto completo + embedding de 192 dims;
- no aparelho: overlay renderiza (ícone branco sobre o cartão, 5 barras,
  "Ouvindo…"), transição validada com o gancho de debug
  (`--es debug_text`/`--es debug_answer`, só em build debug): barras somem,
  bolha do usuário aparece e a resposta entra abaixo.

Barge-in: `AcousticEchoCanceler` no `AudioRecord` (cancela o eco do TTS) e
`AvaVoiceService.setBargeIn(true)` enquanto o áudio toca — o KWS volta a
ouvir durante a resposta e, se a wake word disparar, a frase em andamento é
descartada e o overlay recomeça. Validado no aparelho: o AEC abre
(`AudioALSACaptureHandlerAEC`, `aec: 1`).

### Etapa 6 — assistente padrão — **CONCLUÍDA**

- `VoiceOverlayActivity` ganhou os intent filters `android.intent.action.ASSIST`
  e `VOICE_COMMAND` (exported=true) — o gesto do sistema (segurar home/botão
  power) abre o overlay já escutando, sem wake word;
- `AssistantRole`: `isDefault()` e `request()` via `RoleManager`
  (`ROLE_ASSISTANT`, API 29+); bridge `assistant_status`/`assistant_request`;
  botão "Tornar assistente padrão" na seção Conexão (só no APK);
- `VoiceEndpoint.forceWake()` abre a escuta imediata (sem KWS) e
  `AvaVoiceService.forceListen()` dispara isso quando o overlay vem do gesto;
- lint limpo (o `AudioRecord` do `initEngine` precisou de checagem explícita
  de `RECORD_AUDIO` + `@SuppressLint("MissingPermission")`).

Testes executados (2026-12-28):

- `gradle testDebugUnitTest` → 8/8 (novo: `force_wake_abre_escuta_sem_wake_word`);
- `gradle lintDebug` → BUILD SUCCESSFUL;
- no aparelho: `cmd package query-activities -a android.intent.action.ASSIST`
  lista `ai.alpha.mobile.VoiceOverlayActivity`; o diálogo do sistema
  (`RequestRoleActivity`) abre; com o papel concedido
  (`cmd role add-role-holder android.app.role.ASSISTANT ai.alpha.mobile`) a UI
  mostra "Sim" e o `am start -a android.intent.action.ASSIST` abre o overlay
  já escutando (ícone de microfone ativo).

Nota do aparelho: no HyperOS o diálogo `RequestRoleActivity` abriu e fechou em
~50 ms sem conceder o papel (comportamento do OEM). O papel foi concedido por
`adb shell cmd role add-role-holder`; no uso normal o usuário escolhe o Alpha
no diálogo do sistema.

### Etapa 7 — validação no aparelho — **CONCLUÍDA**

Medições no aparelho (Xiaomi 24117RN76L, Android 16, arm64-v8a):

- **Consumo de CPU em repouso**: 27% de um core com silero VAD + AEC sempre
  ligado. Três correções: (1) TEN VAD int8 (129 KB) no lugar do silero;
  (2) janela de 512 amostras (32 ms) em vez de 256 — o TEN VAD aceita até 768;
  (3) AEC só durante o barge-in (deixá-lo sempre ativo custa ~12% de um core).
  Resultado: **5% de um core** em repouso (o KWS sozinho custa 5%; o VAD era
  o gargalo).
- **Limiar do voice-dict**: o embedding de uma voz diferente deu score 0.10
  contra o limiar 0.45 — margem folgada, o limiar de PC continua válido.
- **Enrollment pelo microfone do celular**: o `recordPcm` da WebUI usa
  `getUserMedia`, que o WebView negava em silêncio; `MainActivity` ganhou
  `onPermissionRequest` (concede `RESOURCE_AUDIO_CAPTURE` quando
  `RECORD_AUDIO` está concedido).
- **OEM**: o app está na whitelist de bateria (`deviceidle whitelist`), o
  serviço sobrevive em background e o papel de assistente padrão persiste
  entre reinícios. `force-stop` mata o serviço (esperado: START_STICKY não
  sobrevive a force-stop); reabrir o app e ligar o toggle o traz de volta.
- **Queda de energia**: o LanceDB ficou com um manifest de 0 bytes
  (`vectors_384.lance/_versions/...24037.manifest`) e a memory API entrou em
  crash loop; mover o manifest corrompido para fora restaurou tudo (19476
  memórias).

## 6. O que não dá para testar sem o celular

Captura real do microfone, taxa de falso positivo/negativo do KWS em campo,
latência de ponta a ponta, consumo de bateria, comportamento do foreground
service por fabricante e a qualidade do speaker ID com áudio de celular.
Tudo o mais — build, rotas, ASR, embedding, SSE, proxy — fecha no host.
