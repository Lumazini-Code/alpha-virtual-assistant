#!/usr/bin/env bash
# Benchmark runner — omnivoice.cpp (candidato).
# Uso: ./bench_omnivoice.sh <corpus.json> <out_dir> [lang] [seed] [steps] [device]
# Gera <out_dir>/omnivoice/<id>.wav e <out_dir>/omnivoice/metrics.json
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CORPUS="${1:?corpus.json}"
OUT_DIR="${2:?out_dir}"
LANG="${3:-Portuguese}"
SEED="${4:-42}"
STEPS="${5:-32}"
DEVICE="${6:-}"

BIN="$HERE/omnivoice.cpp/build-vulkan/omnivoice-tts"
MODEL="$HERE/models/omnivoice-base-Q8_0.gguf"
CODEC="$HERE/models/omnivoice-tokenizer-F32.gguf"
OUT="$OUT_DIR/omnivoice"
mkdir -p "$OUT"

DEV_ARGS=()
[ -n "$DEVICE" ] && DEV_ARGS=(--device "$DEVICE")

# extrai itens do corpus com python3 stdlib
python3 - "$CORPUS" "$OUT" "$BIN" "$MODEL" "$CODEC" "$LANG" "$SEED" "$STEPS" "${DEV_ARGS[*]:-}" <<'PY'
import json, os, subprocess, sys, time, wave

corpus_path, out, binp, model, codec, lang, seed, steps, dev = sys.argv[1:10]
corpus = json.load(open(corpus_path, encoding="utf-8"))
dev_args = dev.split() if dev.strip() else []

def wav_duration(path):
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate()), w.getframerate()

items = []
for it in corpus["items"]:
    wav = os.path.join(out, it["id"] + ".wav")
    cmd = [binp, "--model", model, "--codec", codec, "--lang", lang,
           "--seed", seed, "--steps", steps, "-o", wav] + dev_args
    t0 = time.perf_counter()
    p = subprocess.run(cmd, input=it["text"].encode("utf-8"),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - t0
    if p.returncode != 0:
        print(p.stdout.decode("utf-8", "replace")[-2000:], file=sys.stderr)
        raise SystemExit(f"falhou em {it['id']}")
    audio_s, sr = wav_duration(wav)
    items.append({
        "id": it["id"], "category": it["category"], "chars": len(it["text"]),
        "elapsed_s": round(elapsed, 4), "audio_s": round(audio_s, 4),
        "rtf": round(elapsed / audio_s, 4) if audio_s > 0 else None,
        "sr": sr, "wav": wav,
    })
    print(f"[omnivoice] {it['id']} {elapsed:.2f}s audio={audio_s:.2f}s rtf={elapsed/audio_s:.2f}", flush=True)

total_elapsed = sum(i["elapsed_s"] for i in items)
total_audio = sum(i["audio_s"] for i in items)
rtfs = sorted(i["rtf"] for i in items)
n = len(rtfs)
median = rtfs[n // 2] if n % 2 else (rtfs[n // 2 - 1] + rtfs[n // 2]) / 2
metrics = {
    "engine": "omnivoice", "lang": lang, "seed": int(seed), "steps": int(steps),
    "device": dev.strip() or "auto", "sample_rate": items[0]["sr"] if items else None,
    "items": items,
    "summary": {
        "n": len(items), "total_elapsed_s": round(total_elapsed, 3),
        "total_audio_s": round(total_audio, 3),
        "rtf_mean": round(total_elapsed / total_audio, 4) if total_audio else None,
        "rtf_median": round(median, 4),
    },
}
json.dump(metrics, open(os.path.join(out, "metrics.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("SUMMARY", json.dumps(metrics["summary"]))
PY
