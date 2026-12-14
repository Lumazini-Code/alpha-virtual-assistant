# Benchmark TTS — Supertonic (atual) vs OmniVoice (candidato)

> Notas de implementação (decisão, API do servidor, pegadinhas, plano de integração): `../NOTES.md`.

Data: 2026-12-14 · máquina: host Linux, AMD Radeon integrada (RADV/RENOIR) via Vulkan, 12 threads CPU.

## Resumo

| Métrica | Supertonic (atual) | OmniVoice (candidato) |
|---|---|---|
| RTF médio (tempo/áudio) | **0,186** | 2,277 |
| RTF mediano | 0,185 | 2,265 |
| Tempo total (8 frases, 69 s de áudio) | **12,9 s** | 124,6 s |
| WER médio em pt-BR (faster-whisper small) | 9,19 % | **2,12 %** |
| Sample rate | 44,1 kHz | 24 kHz |
| Modelo em disco | 386 MB | 1,33 GB (base Q8_0 626 MB + tokenizer F32 701 MB) |
| Backend | ONNX Runtime (CPU) | GGML Vulkan (iGPU) |
| Voz | 10 vozes fixas (M1–M5, F1–F5) | design por atributos / clonagem por WAV de referência |

## Conclusão

- **Velocidade**: o Supertonic é ~12x mais rápido (RTF 0,19 vs 2,28). O OmniVoice não serve para
  resposta interativa nesta máquina: uma frase curta leva ~4 s e a frase longa (296 chars) leva 45 s.
  O gargalo é o forward do LLM Qwen3 (28 camadas) na iGPU; reduzir `--steps` de 32 para 8 não mudou
  o tempo (3,85 s vs 3,89 s na frase curta).
- **Qualidade/inteligibilidade**: o OmniVoice ganha em pt-BR, e a diferença está concentrada em
  **números**. O Supertonic leu "12,5 por cento" como "12GB a 5%" e "3.480" como "3 geocoasses de
  uveito e tinta" (WER 0,50 na frase s05); o OmniVoice acertou "12,5%" e "3.480" (WER 0,11, só a
  normalização de "%" vs "por cento"). Nas demais 6 frases os dois empatam em WER 0.
- **Streaming**: o `tts-server` do OmniVoice com `response_format=pcm` só entrega o primeiro chunk
  no fim da síntese (3,84 s = tempo total), então não há ganho de latência percebida por streaming.
- **Veredito**: manter o Supertonic como engine padrão. O OmniVoice é viável como opção
  "qualidade máxima" (voz clonada, números corretos) se aceitar espera de vários segundos por frase,
  ou em máquina com GPU dedicada (CUDA/ROCm), onde o RTF deve cair bastante.

## Metodologia

- Corpus: `corpus.json` — 8 frases em pt-BR (curta, média, números, técnico, longa, pontuação).
- Supertonic: `bench_supertonic.py` rodando dentro do container `ava` (onde o pacote está
  instalado), voz M1, lang `pt`, com warmup de "." antes de medir (mesmo padrão do `Modules/TTS.py`).
- OmniVoice: `bench_omnivoice_server.py` contra `tts-server` residente (modelo carregado uma vez),
  `--lang Portuguese`, seed 42, steps 32. O CLI `omnivoice-tts` (processo novo por frase) deu
  RTF 2,41 — praticamente igual ao servidor residente (2,28), porque o custo dominante é a síntese.
- Inteligibilidade: `bench_asr.py` transcreve cada WAV com faster-whisper `small` (CPU, int8,
  language=pt) e calcula WER normalizado (minúsculas, sem acento, sem pontuação).

## ZONOS3-Mini (candidato 2, medido em 2026-12-14)

Build: `servers/ggml` do repo `Zyphra/ZONOS3-Mini` com `-DGGML_VULKAN=ON` (SDK Vulkan local em `vulkan-sdk/`),
Rust 1.99.1 para o normalizador de texto. Pesos: `backbone-ptq.gguf` (663 MB) + `zac-keep2.gguf` (452 MB) +
`spk-encoder.gguf` (45 MB) + `steer.gguf` (0,2 MB) = **1,16 GB**. Vozes pt-BR padrão: Leonor (F) e Thiago (M).

| Métrica | Supertonic (atual) | OmniVoice | ZONOS3-Mini |
|---|---|---|---|
| RTF médio | **0,186** | 2,277 | 0,274 |
| Tempo total (8 frases, 69 s) | 12,9 s | 124,6 s | 19,0 s |
| WER médio (faster-whisper small) | 9,19 % | **2,12 %** | 6,31 % |
| Sample rate | 44,1 kHz | 24 kHz | 44,1 kHz |
| RAM residente | ~470 MB | — | 460 MB |
| Streaming | sim | não (1º chunk no fim) | **sim: 1º chunk 0,37 s** (7,9 s de áudio em 2,55 s) |
| Voz | 10 fixas | clonagem/atributos | 27 padrão (2 pt) + clonagem + steering |

- **Velocidade**: 3,6x mais rápido que tempo real (RTF 0,27), ~1,5x mais lento que o Supertonic, mas com
  streaming real (o Supertonic também faz streaming). Frase curta: 0,76 s; longa (296 chars): 5,7 s.
- **WER**: os 6,31 % são quase todos formatação do ASR ("12,5%", "18h", "1.8GHz"), não erro de fala — o
  ZONOS3 leu os números corretamente (o Supertonic errou "12,5 por cento" e "3.480"). Semanticamente
  empata com o OmniVoice.
- **Controle**: 2 vozes pt-BR prontas, clonagem por embedding (até 60 s de referência) e `steer.gguf`
  (65 direções: idade, sotaque, emoção, ritmo, inclusive por trecho).
- **Veredito**: é o substituto viável. Perde ~1,5x em velocidade para o Supertonic, mas ganha em
  qualidade de números, controle de voz e mantém streaming interativo. Custo: 1,16 GB em disco e
  um binário nativo (sem Python em runtime).

## Arquivos

- `corpus.json` — frases do teste
- `bench_supertonic.py` — runner do Supertonic (roda no container `ava`)
- `bench_omnivoice.sh` — runner do OmniVoice via CLI
- `bench_omnivoice_server.py` — runner do OmniVoice via `tts-server`
- `bench_zonos3_server.py` — runner do ZONOS3 via `zonos3-server`
- `bench_asr.py` — WER via faster-whisper
- `zonos3/` — clone do repo ZONOS3-Mini, build Vulkan em `repo/servers/ggml/build/`, pesos em `gguf/`
- `run_bench.sh` — reproduz o benchmark inteiro
- `out/supertonic/`, `out/omnivoice_server/` — WAVs + `metrics.json`
- `out/asr_wer.json` — transcrições e WER por frase
- `omnivoice.cpp/` — clone do upstream (build em `build-vulkan/`)
- `models/` — GGUFs do OmniVoice (1,3 GB)
- `vulkan-sdk/` — headers + glslc extraídos localmente (sem sudo) para compilar o backend Vulkan
- `.venv-asr/` — venv com faster-whisper
