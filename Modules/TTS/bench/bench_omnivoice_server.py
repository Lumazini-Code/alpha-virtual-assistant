#!/usr/bin/env python3
"""Benchmark runner — omnivoice.cpp via tts-server (modelo residente).

Uso: python3 bench_omnivoice_server.py <corpus.json> <out_dir> [port] [lang] [seed] [steps]
Gera <out_dir>/omnivoice_server/<id>.wav e metrics.json
"""
import json, os, sys, time, urllib.request, wave

def main():
    corpus_path, out_dir = sys.argv[1], sys.argv[2]
    port = sys.argv[3] if len(sys.argv) > 3 else "8089"
    lang = sys.argv[4] if len(sys.argv) > 4 else "Portuguese"
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 42
    steps = int(sys.argv[6]) if len(sys.argv) > 6 else 32
    out = os.path.join(out_dir, "omnivoice_server")
    os.makedirs(out, exist_ok=True)
    corpus = json.load(open(corpus_path, encoding="utf-8"))
    url = f"http://127.0.0.1:{port}/v1/audio/speech"

    def synth(text):
        body = json.dumps({"input": text, "language": lang, "response_format": "wav",
                           "seed": seed, "steps": steps}).encode("utf-8")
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
        print(f"[omnivoice-server] {it['id']} {elapsed:.2f}s audio={audio_s:.2f}s rtf={elapsed/audio_s:.2f}", flush=True)

    total_elapsed = sum(i["elapsed_s"] for i in items)
    total_audio = sum(i["audio_s"] for i in items)
    rtfs = sorted(i["rtf"] for i in items)
    n = len(rtfs)
    median = rtfs[n // 2] if n % 2 else (rtfs[n // 2 - 1] + rtfs[n // 2]) / 2
    metrics = {
        "engine": "omnivoice_server", "lang": lang, "seed": seed, "steps": steps,
        "sample_rate": items[0]["sr"] if items else None,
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

if __name__ == "__main__":
    main()
