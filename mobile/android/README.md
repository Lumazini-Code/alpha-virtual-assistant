# Alpha Mobile (APK Android)

WebView Kotlin que carrega a WebUI servida pelo Alpha. Não empacota HTML: a
página vem do próprio Alpha (same-origin), então `/orch`, `/memory` e
`/mcpapi` funcionam sem CORS e o Bearer é injetado pelo proxy no servidor.

## Requisitos de build

- JDK 17 (o JDK 21 do sistema pode ser só JRE — sem `javac` o Gradle falha)
- Android SDK com `platforms;android-35` e `build-tools;35.0.0`
- Gradle 8.11+

```bash
export ANDROID_HOME=$HOME/Android/Sdk
export JAVA_HOME=$HOME/.cache/ava-android/jdk-17.0.21.1+2
cd mobile/android
~/.cache/ava-android/gradle-8.11.1/bin/gradle --no-daemon assembleDebug
# saída: app/build/outputs/apk/debug/app-debug.apk
```

## Fluxo

1. No desktop: Configurações → Dispositivos móveis → "Gerar código de pareamento".
2. No app: informe o endereço do Alpha (ex.: `https://ava.<tailnet>.ts.net`) e o
   código de 6 dígitos. O app chama `POST /pair` no listener `:9011` e guarda
   o token em `EncryptedSharedPreferences`.
3. A WebView abre o endereço; o token e o `app_instance_id` são injetados no
   `localStorage["ava-web"]` antes de qualquer script da página
   (`addDocumentStartJavaScript`, restrito à origem do Alpha).
4. 401 na navegação principal → volta para a tela de pareamento.

## Voz no aparelho (Etapa 4)

O APK escuta a wake word localmente (AudioRecord 16 kHz → silero VAD →
KeywordSpotter do sherpa-onnx) e só envia o áudio ao PC depois da ativação.
O ASR e o embedding de locutor continuam no PC (`docs/MOBILE_VOICE.md`).

Binários necessários (não versionados — `.gitignore`):

```bash
# AAR do sherpa-onnx (arm64-v8a)
curl -sL -o app/libs/sherpa-onnx.aar \
  https://huggingface.co/csukuangfj/sherpa-onnx-libs/resolve/main/android/aar/sherpa-onnx-1.12.14.aar

# Modelo KWS + tokens + keywords (os mesmos do host)
cp ../../Modules/Models/sherpa-onnx/*.onnx ../../Modules/Models/sherpa-onnx/tokens.txt \
   ../../Modules/Models/sherpa-onnx/keywords.txt app/src/main/assets/sherpa-onnx/

# silero VAD
curl -sL -o app/src/main/assets/silero_vad.onnx \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
```

Testes JVM da máquina de estados de endpointing:

```bash
~/.cache/ava-android/gradle-8.11.1/bin/gradle --no-daemon testDebugUnitTest
```

## Segurança

- `usesCleartextTraffic="false"` e `network_security_config` só HTTPS.
- `allowFileAccess`/`allowContentAccess` desligados, mixed content nunca.
- Navegação para fora da origem do Alpha abre no navegador do sistema.
- Sem `addJavascriptInterface` (nada de ponte JS exposta a frames).
- `app_instance_id` aleatório por processo: reiniciar o app invalida o grant
  de shell (o desbloqueio é pedido de novo).
