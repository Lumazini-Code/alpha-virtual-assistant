#!/usr/bin/env python3
"""Benchmark runner — ZONOS3-Mini via zonos3-server (modelo residente).

Uso: python3 bench_zonos3_server.py <corpus.json> <out_dir> [port] [voice_id] [seed]
Gera <out_dir>/zonos3/<id>.wav e metrics.json
"""
import json, os, sys, time, urllib.request, wave

def main():
    corpus_path, out_dir = sys.argv[1], sys.argv[2]
    port = sys.argv[3] if len(sys.argv) > 3 else "1919"
    voice = sys.argv[4] if len(sys.argv) > 4 else "default_e11f53895cad62fa"
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 42
    out = os.path.join(out_dir, "zonos3")
    os.makedirs(out, exist_ok=True)
    corpus = json.load(open(corpus_path, encoding="utf-8"))
    url = f"http://127.0.0.1:{port}/v1/audio/speech"

    def synth(text):
        body = json.dumps({"model": "zonos3-mini", "input": text, "voice": voice,
                           "response_format": "wav", "seed": seed}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read()

    # warmup
    synth(".")

    items = []
    for it in corpus["items"]:
        t0 = time.perf_counter()
        data = synth(it["text"])
        elapsed = time.perf_counter() - t0
        path = os.path.join(out, it["id"] + ".wav")
        open(path, "wb").write(data)
        with wave.open(path, "rb") as w:
            audio_s = w.getnframes() / float(w.getframerate())
            sr = w.getframerate()
        items.append({
            "id": it["id"], "category": it["category"], "chars": len(it["text"]),
            "elapsed_s": round(elapsed, 4), "audio_s": round(audio_s, 4),
            "rtf": round(elapsed / audio_s, 4) if audio_s > 0 else None,
            "sr": sr, "wav": path,
        })
        print(f"[zonos3] {it['id']} {elapsed:.2f}s audio={audio_s:.2f}s rtf={elapsed/audio_s:.2f}", flush=True)

    total_elapsed = sum(i["elapsed_s"] for i in items)
    total_audio = sum(i["audio_s"] for i in items)
    rtfs = sorted(i["rtf"] for i in items)
    n = len(rtfs)
    median = rtfs[n // 2] if n % 2 else (rtfs[n // 2 - 1] + rtfs[n // 2]) / 2
    metrics = {
        "engine": "zonos3", "voice": voice, "seed": seed,
        "sample_rate": items[0]["sr"] if items else None,
        "items": items,
        "summary": {
            "n": len(items), "total_elapsed_s": round(total_elapsed, 3),
            "total_audio_s": round(total_audio, 3),
            "rtf_mean": round(total_elapsed / total_audio, 4) if total_audio else None,
            "rtf_median": round(median, 4),
        },
    }
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    print(json.dumps(metrics["summary"], indent=2))

if __name__ == "__main__":
    main()
