#!/usr/bin/env bash
# Reproduz o benchmark TTS Supertonic vs OmniVoice.
# Requisitos: build do omnivoice.cpp em build-vulkan/, models/ baixados, .venv-asr criado.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
mkdir -p out

# 1) Supertonic (dentro do container ava)
docker exec ava mkdir -p /tmp/bench
docker cp corpus.json ava:/tmp/bench/corpus.json
docker cp bench_supertonic.py ava:/tmp/bench/bench_supertonic.py
docker exec ava python3 /tmp/bench/bench_supertonic.py /tmp/bench/corpus.json /tmp/bench/out M1 pt
docker cp ava:/tmp/bench/out/supertonic out/supertonic

# 2) OmniVoice via tts-server residente
./omnivoice.cpp/build-vulkan/tts-server \
  --model models/omnivoice-base-Q8_0.gguf \
  --codec models/omnivoice-tokenizer-F32.gguf --port 8089 > out/server.log 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for i in $(seq 1 60); do
  curl -s --max-time 2 localhost:8089/v1/models >/dev/null && break
  sleep 1
done
python3 bench_omnivoice_server.py corpus.json out 8089 Portuguese 42 32

# 3) WER
.venv-asr/bin/python bench_asr.py corpus.json out small
