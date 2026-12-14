#!/usr/bin/env python3
"""Mede inteligibilidade (WER) dos WAVs gerados por cada engine usando faster-whisper.

Uso: .venv-asr/bin/python bench_asr.py <corpus.json> <out_dir> [model]
Gera <out_dir>/asr_wer.json
"""
import json, os, re, sys, unicodedata, wave
import numpy as np

def load_audio(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate(); ch = w.getnchannels(); sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        a = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        a = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        n = int(round(len(a) * 16000 / sr))
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
    return a

def norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return [w for w in s.split() if w]

def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev = d[0]; d[0] = i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j-1] + 1, prev + (r[i-1] != h[j-1]))
            prev = cur
    return d[len(h)] / max(1, len(r))

def main():
    corpus_path, out_dir = sys.argv[1], sys.argv[2]
    model_name = sys.argv[3] if len(sys.argv) > 3 else "small"
    corpus = json.load(open(corpus_path, encoding="utf-8"))
    from faster_whisper import WhisperModel
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=8)

    results = {}
    for engine in ("supertonic", "omnivoice_server", "zonos3"):
        d = os.path.join(out_dir, engine)
        if not os.path.isdir(d):
            continue
        rows = []
        for it in corpus["items"]:
            wav = os.path.join(d, it["id"] + ".wav")
            if not os.path.exists(wav):
                continue
            segs, _ = model.transcribe(load_audio(wav), language="pt", beam_size=5)
            hyp = " ".join(s.text.strip() for s in segs)
            w = wer(it["text"], hyp)
            rows.append({"id": it["id"], "wer": round(w, 4), "ref": it["text"], "hyp": hyp})
            print(f"[{engine}] {it['id']} wer={w:.3f} :: {hyp[:80]}", flush=True)
        results[engine] = {
            "items": rows,
            "wer_mean": round(sum(r["wer"] for r in rows) / len(rows), 4) if rows else None,
        }
    json.dump({"model": model_name, "engines": results},
              open(os.path.join(out_dir, "asr_wer.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    for e, v in results.items():
        print(e, "WER medio:", v["wer_mean"])

if __name__ == "__main__":
    main()
