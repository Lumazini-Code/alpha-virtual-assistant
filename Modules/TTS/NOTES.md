# TTS — notas de implementação (ZONOS3-Mini como substituto do Supertonic)

Estado em 2026-12-15: **integrado** (Etapas 1–5 concluídas). O `Modules/TTS/TTS.py`
é cliente HTTP do `zonos3-server` (`:1919`), o Supertonic foi removido, os pesos estão em
`Modules/Models/zonos3/` (via `Models.zip`) e o binário em `Modules/TTS/bin/` (overlay do
release). O servidor sobe pelo `start.sh` atrás de `AVA_TTS_ENABLED=1`. Números e metodologia
completos estão em `bench/REPORT.md`.

## Decisão

Trocar o engine do `Modules/TTS/TTS.py` de **Supertonic** (ONNX, 10 vozes fixas) para
**ZONOS3-Mini** (Zyphra, Apache 2.0, GGUF/ggml, Vulkan na iGPU Vega).

| Métrica (8 frases pt-BR, 69 s de áudio) | Supertonic (atual) | OmniVoice | ZONOS3-Mini |
|---|---|---|---|
| RTF médio | **0,186** | 2,277 | 0,274 |
| Tempo total | 12,9 s | 124,6 s | 19,0 s |
| WER (faster-whisper small) | 9,19 % | 2,12 % | 6,31 %* |
| Sample rate real | 44,1 kHz | 24 kHz | 44,1 kHz |
| RAM residente | ~470 MB | — | 460 MB |
| Streaming | sim | não | sim (1º chunk 0,37 s) |
| Voz | 10 fixas (M1–M5, F1–F5) | clonagem/atributos | 27 padrão (2 pt) + clonagem + steering |

\* Os 6,31 % do ZONOS3 são formatação do ASR ("12,5%", "18h", "1.8GHz"), não erro de fala:
ele leu os números corretamente. O Supertonic errou "12,5 por cento" → "12GB a 5%" e
"3.480" → "3 geocoasses". Semanticamente o ZONOS3 empata com o OmniVoice.

Motivos da escolha: qualidade de números, controle de voz (clonagem + 65 direções de
steering), streaming real e roda na máquina atual (Ryzen 5 5600G, iGPU Vega via Vulkan,
15 GB RAM). O OmniVoice é 8x mais lento (RTF 2,28) e não tem streaming; o Supertonic não
tem controle de voz nem clonagem.

## O que está versionado em `Modules/TTS/`

- `TTS.py` — a API pública (:3004), cliente HTTP do `zonos3-server`.
- `NOTES.md` — este arquivo.
- `bench/REPORT.md` — benchmark completo (Supertonic vs OmniVoice vs ZONOS3-Mini).
- `bench/corpus.json` — 8 frases pt-BR usadas no benchmark.
- `bench/bench_zonos3_server.py` — runner do benchmark (RTF por frase).
- `bench/bench_asr.py` — WER via faster-whisper.
- `bench/zonos3/dl.sh` — baixa os pesos do ZONOS3-Mini do Hugging Face.

Fora do git (ignorados por `.gitignore`): `bin/` (binário + libs ggml, overlay do release),
`voices.json` (vozes clonadas), `bench/zonos3/gguf/` (pesos), `bench/out/`, `.venv-asr/`,
`bench/zonos3/repo/` (clone do repo para recompilar) e `bench/vulkan-sdk/`.

### Como subir o servidor (testado)

```bash
cd Modules/TTS/bin
LD_LIBRARY_PATH=$PWD ./zonos3-server /app/Modules/Models/zonos3/backbone-ptq.gguf \
  --tts-default-voices-dir /app/Modules/Models/zonos3/voices \
  --spk-encoder /app/Modules/Models/zonos3/spk-encoder.gguf --port 1919 --gpu
```

- `--gpu` usa Vulkan na iGPU (log: `zonos3: backend = Vulkan0 | AMD Radeon Graphics (RADV RENOIR)`);
  `--cpu` força CPU. Sem flag, o default é CPU fora do Apple Silicon.
- Startup ~6 s (warmup do backbone 1,9 s + decoder). Escuta em `127.0.0.1:1919`.
- O decoder `zac-keep2.gguf` é achado ao lado do backbone; `spk-encoder.gguf` e `steer.gguf` idem.
- No fluxo normal quem sobe é o `start.sh` (gate `AVA_TTS_ENABLED=1`).

### Como recompilar (se precisar)

O repo `Zyphra/ZONOS3-Mini` e o SDK Vulkan local não ficam no git; clone/baixe de novo
(`git clone --recursive https://github.com/Zyphra/ZONOS3-Mini`) e compile com
`-DGGML_VULKAN=ON` apontando `Vulkan_GLSLC_EXECUTABLE`/`Vulkan_INCLUDE_DIR`/`Vulkan_LIBRARY`/
`SPIRV-Headers_DIR` para o SDK. Requer Rust (cargo 1.99.1 usado) para o normalizador
`zyphra-textnorm` e cmake 3.31. O binário resultante vai para `Modules/TTS/bin/` junto com
`libggml*.so*` e `libggml-vulkan.so*` (RUNPATH `$ORIGIN`).

## API do zonos3-server (contrato verificado)

- `GET /v2/capabilities` — `text_norm_languages` inclui `pt_br`; `laci_languages` e
  `phonemize_languages` vazios; `steer_release` null.
- `GET /v2/speakers` — vozes padrão. Em pt-BR:
  - `default_e11f53895cad62fa` — "Leonor pt F 1" (feminina)
  - `default_4562e98e005b69cc` — "Thiago pt M 1" (masculina)
  - `speaker_modes`: `["reference", "embedding"]`
- `GET /v2/controls` — 65 direções de steering, ex.: `identity.gender`, `identity.age`,
  `pitch.pitch`, `texture.deep`, `delivery.tempo`, `delivery.whisper`, `mood.valence`,
  `emotions.happy`, `emotions.sad`, `accents_l1.por`, `emphasis_nv_nodur.emphasis`.
  Dose vai no request em `controls: {"<set>.<direction>": dose}`.
- `POST /v1/audio/speech` (OpenAI-compatível):
  `{"model": "zonos3-mini", "input": "...", "voice": "<speaker id>", "response_format": "wav"|"pcm", "language": "pt_br", "seed": 42, "controls": {...}}`
  - `response_format: "wav"` → WAV 16-bit mono 44,1 kHz (buffered).
  - `response_format: "pcm"` → **float32 little-endian mono 44,1 kHz** (não é s16le!).
  - `voice` é o id de `/v2/speakers`; não pode ser combinado com campos `speaker_*`.
- `POST /v2/generate` (nativo):
  `{"text": "...", "stream": true|false, "format": "wav"|"pcm", "seed": 1, "speaker_embedding_id": "...", "language": "pt_br", "controls": {...}}`
  - `stream: true` devolve PCM float32 44,1 kHz em chunks (1º chunk ~0,37 s; 7,9 s de áudio em 2,55 s).
  - `stream: true` + `format: "wav"` → 400.
  - `speaker_audio_base64` / `speaker_embedding_base64` / `speaker_reference_codes` para clonar inline.
- `POST /v2/speakers` — registra voz clonada (áudio ou embedding) na sessão (`X-TTS-Session-ID`).
- `GET /v2/health`, `GET /v1/models`.

### Pegadinhas verificadas

1. **`language` default é `en_us`** — sempre passar `"pt_br"` para a normalização de texto
   (NeMo) e prosódia corretas. O benchmark sem `language` ainda funcionou, mas o default é inglês.
2. **PCM do servidor é float32**, não int16. O `TTS.py` trabalha com `np.int16` s16le
   (`(clip(wav,-1,1)*32767).astype(np.int16)`). Converter no cliente.
3. **`TTS.py` declara `SAMPLE_RATE = 48000`, mas o Supertonic gera 44100** — bug pré-existente
   (o WAV sai com header 48000 e áudio 44100, ~8,8 % rápido). O ZONOS3 também é 44100:
   corrigir `SAMPLE_RATE` para `44100` na integração.
4. **Streaming do ZONOS3 é por frames do decoder**, não por sentença. O `TTS.py` já fatia por
   sentença (`split_chunks`) e o orchestrator (`_StreamedTTS`) chama `/synthesize` por chunk —
   dá para manter esse fluxo e só trocar o worker, ou usar `stream: true` para o primeiro chunk
   mais cedo.
5. **`/v2/generate` valida schema estrito** (campo desconhecido → 422). Não mandar campos extras.
6. **Voz clonada por embedding** não precisa de encoder nem ffmpeg; `.embedding.npy` (float32 [192])
   ou `speaker_embedding_base64` direto.
7. **RSS 460 MB** residente (backbone + decoder + encoder). O Supertonic era ~470 MB.
8. **O servidor não tem rota de cancelamento** — para `/cancel` do `TTS.py`, descartar a resposta
   no cliente (fechar a conexão) e limpar a fila, como já é feito com o pool atual.

## Plano de integração no `Modules/TTS/TTS.py`

O `TTS.py` é FastAPI em `:3004` com: `normalizar_texto` → `split_chunks` → `TTSPool` (workers
Supertonic) → `HeapPlayer` (miniaudio) / `/synthesize` (WAV/PCM base64 para o orchestrator) /
`/speak` / `/stream` / `/cancel` / `/voices` / `/status`.

1. **Trocar o worker**: `TTSWorker._load/_synth` viram um cliente HTTP do `zonos3-server`
   (`httpx` ou `urllib`), sem carregar modelo no processo Python. `TTSPool` pode virar 1 cliente
   (o servidor já é residente e faz batching interno; `--batch 8`).
2. **Config**: `ZONOS3_URL = "http://127.0.0.1:1919"` (ou `AVA_ZONOS3_URL`), `SAMPLE_RATE = 44100`,
   `DEFAULT_VOICE = "default_e11f53895cad62fa"` (Leonor) ou Thiago.
3. **Vozes**: `AVAILABLE_VOICES` deixa de ser a lista fixa M1–F5. `GET /voices` deve consultar
   `GET /v2/speakers` do servidor (ou cachear) e devolver `{id, label}`. A validação
   `req.voice not in AVAILABLE_VOICES` em `/speak`, `/stream`, `/synthesize` precisa aceitar
   ids do servidor (e opcionalmente vozes clonadas registradas via `POST /v2/speakers`).
4. **`_synth`**: `POST /v1/audio/speech` com `response_format: "wav"` (mais simples: devolve WAV
   pronto; decodificar com `wave` para `np.float32` e converter para int16) ou `"pcm"` (float32
   → int16). Passar `language: "pt_br"`, `seed` fixo (reprodutibilidade) e `controls` opcional.
5. **`normalizar_texto`**: o ZONOS3 já tem normalização NeMo para `pt_br` (números, datas, etc.).
   Manter a limpeza de Markdown/LaTeX/HTML do `TTS.py` (o servidor não faz isso), mas o
   `.replace("%", " por cento")` e a expansão de números podem ficar redundantes — testar se
   atrapalham (o ZONOS3 leu "12,5%" e "3.480" corretamente com o texto cru).

   **Recomendação: trocar a limpeza de Markdown/HTML/LaTeX por `markdown-it-py` + `texmath`**
   (já instalados no container: `markdown-it-py` 4.3.0 e `mdit-py-plugins` 0.7.0, vindos via
   `textual`/`rich`; declarar explicitamente no `requirements.txt`). O regex atual tem bugs
   verificados: `R$ 10,00 e US$ 5` → `R10,00 e US 5` (o `$...$` do LaTeX engole o `R$`),
   `a < b e c > d` → `a d` (o `<...>` do HTML come o meio), `snake_case` → `snakecase`,
   `C#` → `C`, `email@x.com` → `emailx.com`, tabelas colam células (`a b1 2`).

   Abordagem: `MarkdownIt('gfm-like').use(texmath_plugin)` → percorrer os tokens:
   - `text` / `code_inline` → conteúdo
   - `strong_open`/`em_open`/`s_open`/`link_open` → ignora marcação, mantém texto
   - `fence` / `code_block` → descarta (código não se fala)
   - `math_inline` / `math_block` → passa pelo `_latex_para_fala` existente
   - `html_inline` → só `<br>` vira espaço; resto descarta; `html_block` → descarta
   - `paragraph_close`/`heading_close`/`list_item_close`/`tr_close`/`blockquote_close` → `\n`
   - `td_open`/`th_open` → espaço entre células

   Custo medido: 0,43 ms por chunk de ~300 chars (vs 0,086 ms do regex) — irrelevante.
   Limitações: LaTeX sem `$` continua precisando do fallback `_RE_LATEX_CMD_BARE`; `2*3*4`
   ainda vira `234` (CommonMark interpreta `*3*` como itálico, igual ao regex); `html_block`
   (`<div>x</div>`) descarta o bloco inteiro (decidir se quer manter o texto de dentro).
   A parte PT-BR (R$ → reais, % → por cento, dimensões, emojis) fica como está.
6. **`/synthesize`**: manter o contrato (`mime`, `sample_rate`, `duration_s`, `latency_ms`,
   `text`, `chunks`, `audio_b64`). Só o `sample_rate` muda para 44100.
7. **`/speak` e `/stream`**: o `HeapPlayer` (miniaudio) continua igual; só o sample rate do
   device muda para 44100.
8. **`/status`**: reportar engine `zonos3`, backend (Vulkan/CPU), URL do servidor.
9. **Supervisão do processo**: seguir o padrão do `Modules/transcribe` — binário no **host**,
   supervisionado pelo tray (`Manager/src/transcript.rs` é o modelo: `discover`/`start`/`health_check`).
   Alternativa: rodar dentro do container `ava` (ele tem `/dev/dri` montado e ICD `radeon_icd.json`,
   então Vulkan funciona lá também), mas o padrão do projeto para binários nativos de voz é host.
   O `start.sh` sobe o `TTS.py` atrás de `AVA_TTS_ENABLED=1`; o servidor ZONOS3 precisa do mesmo gate.
10. **`start.sh`**: o pre-download do Supertonic (`from supertonic import TTS`) sai; no lugar,
    checar os GGUFs em `Modules/TTS/gguf/` (ou onde forem instalados) e subir o `zonos3-server`.
11. **Instalação**: os pesos (1,16 GB) e o binário (34 MB) não vão para o git (`*.gguf` já está no
    `.gitignore`; o binário precisa de regra ou de download no `install.sh`). Decidir onde ficam
    na instalação (`~/.local/opt/alpha-ai/Modules/TTS/`?) e como o `install.sh`/`install.ps1`
    os obtêm (download do HF + build, ou artefato pré-compilado por plataforma como o transcribe).
12. **Windows**: o build do `servers/ggml` é C++/ggml com backend CPU/Vulkan; o README diz que
    builds Windows/Vulkan dependem da toolchain. O transcribe já tem o padrão de binários
    pré-compilados por plataforma (`Modules/transcribe/windows/`); seguir o mesmo se for suportar
    Windows.

## Configuração de geração com melhor qualidade (medido em 2026-12-14)

**Voz e prosódia — usar este preset.** É o que deu o menor WER no corpus de 8 frases pt-BR
(faster-whisper small) e corrige o timbre "robótico" (f0 p10–p90 de ~45 Hz para ~110 Hz,
perto dos ~91 Hz da voz de referência):

```json
{
  "language": "pt_br",
  "speaker_embedding_id": "default_e11f53895cad62fa",
  "speaker_mode": "embedding",
  "controls": {
    "expressive.expressive": 2.0,
    "delivery.conversational": 2.0,
    "pitch.pitch_range": 1.5
  }
}
```

- WER **2,1 %** (baseline sem controls: 6,3 %); RTF médio **0,26**, máx **0,31** — custo zero
  em relação ao baseline. (Referência: Supertonic 9,19 %, OmniVoice 2,12 %.)
- `pitch.pitch_range` (e `texture.*`, `pitch.*`) **exigem** `speaker_mode: "embedding"` —
  com `reference` o servidor devolve 400 ("move the speaker embedding and need
  speaker_mode=embedding").
- `controls` só existem porque `steer.gguf` está ao lado do backbone (o servidor acha sozinho).
- Streaming: usar o padrão (`stream_decode: "prefix"`), primeiro chunk ~0,25 s.
  `stream_codebooks: 1` + `stream_codebooks_scope: "all"` antecipa para ~0,18 s sem custo.

### O que foi testado e NÃO deve ser usado

- **Combo de amostragem `temperature: 1.0, top_p: 0.95, topk: 0, repetition_penalty: 1.3`**:
  degrada a fala. `repetition_penalty: 1.3` (o default do modelo é 2.4) tira a trava de
  repetição e a geração entra em loop (WER 93 % em "Olá, tudo bem?", 8,7 s de áudio para 1,2 s).
  Com `repetition_penalty: 1.8` ainda deu WER 22,5 % (artefatos como "LookyTube no Pang!").
  Valores 1.5–2.4 sozinhos dão WER 0–2 %, mas o combo inteiro não traz benefício.
- `speaker_cfg_scale: 1.5`: dobra a passada do backbone, sem ganho de prosódia.
- `speaker_mode: "reference"`: mais plano (f0 p10–p90 ~64 Hz) que o embedding.
- Decoder grande `zac.gguf` / `full_mr` (2,2 GB): decode sozinho dá RTF 1,55 no Vulkan
  (estoura o orçamento de 1,5x); além disso carregava corrompido (dois `curl -C -` concorrentes)
  e devolvia NaN — o arquivo foi apagado.

## Referências

- `bench/REPORT.md` — benchmark completo (Supertonic vs OmniVoice vs ZONOS3-Mini)
- Repo `Zyphra/ZONOS3-Mini` (não versionado): `servers/ggml/README.md` (flags do CLI/servidor,
  API, build), `servers/api/openapi.yaml` (contrato HTTP completo),
  `model/src/zonos3/registries/languages.json` (códigos de idioma, `pt_br`) e
  `generation.json` (defaults de geração).
