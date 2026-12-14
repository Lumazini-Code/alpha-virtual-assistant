#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
B=https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main
for f in zac-encoder.gguf ssl-teacher.gguf; do
  [ -s gguf/$f ] || curl -sL -C - -o gguf/$f "$B/gguf/$f"
done
echo DONE
