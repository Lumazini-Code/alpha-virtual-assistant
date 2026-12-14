#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
B=https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main
for f in backbone-ptq.gguf zac-keep2.gguf spk-encoder.gguf steer.gguf; do
  [ -s gguf/$f ] || curl -sL -C - -o gguf/$f "$B/gguf/$f"
done
for f in Leonor_pt_F_1.embedding.npy Thiago_pt_M_1.embedding.npy Leonor_pt_F_1.codes.npy Thiago_pt_M_1.codes.npy Leonor_pt_F_1.wav Thiago_pt_M_1.wav; do
  [ -s "gguf/voices/Portuguese/$f" ] || curl -sL -C - -o "gguf/voices/Portuguese/$f" "$B/gguf/voices/Portuguese/$f"
done
echo DONE
