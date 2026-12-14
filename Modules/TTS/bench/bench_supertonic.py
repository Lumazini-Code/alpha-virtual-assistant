#!/usr/bin/env python3
"""Benchmark runner — Supertonic (TTS atual do Alpha AI).

Roda dentro do container 'ava' (onde o pacote supertonic está instalado).
Uso: python3 bench_supertonic.py <corpus.json> <out_dir> [voice]
Gera <out_dir>/supertonic/<id>.wav e <out_dir>/supertonic/metrics.json
"""
import json, os, sys, time, wave
import numpy as np

def write_wav(path, samples, sr):
    s = np.asarray(samples, dtype=np.float32).reshape(-1)
    s = np.clip(s, -1.0, 1.0)
    pcm = (s * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm.tobytes())

def main():
    corpus_path, out_dir = sys.argv[1], sys.argv[2]
    voice = sys.argv[3] if len(sys.argv) > 3 else "M1"
    lang = sys.argv[4] if len(sys.argv) > 4 else "pt"
    out = os.path.join(out_dir, "supertonic")
    os.makedirs(out, exist_ok=True)
    corpus = json.load(open(corpus_path, encoding="utf-8"))

    from supertonic import TTS
    t0 = time.perf_counter()
    tts = TTS()
    load_s = time.perf_counter() - t0
    sr = int(getattr(tts, "sample_rate", 44100))
    style = tts.get_voice_style(voice)

    # warmup (mesmo padrão do TTS.py: sintetiza "." antes de medir)
    tts.synthesize(text=".", voice_style=style, lang=lang)

    items = []
    for it in corpus["items"]:
        t0 = time.perf_counter()
        wav, dur = tts.synthesize(text=it["text"], voice_style=style, lang=lang)
        elapsed = time.perf_counter() - t0
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        audio_s = len(arr) / sr
        path = os.path.join(out, it["id"] + ".wav")
        write_wav(path, arr, sr)
        items.append({
            "id": it["id"], "category": it["category"], "chars": len(it["text"]),
            "elapsed_s": round(elapsed, 4), "audio_s": round(audio_s, 4),
            "rtf": round(elapsed / audio_s, 4) if audio_s > 0 else None,
            "sr": sr, "wav": path,
        })
        print(f"[supertonic] {it['id']} {elapsed:.2f}s audio={audio_s:.2f}s rtf={elapsed/audio_s:.2f}", flush=True)

    total_elapsed = sum(i["elapsed_s"] for i in items)
    total_audio = sum(i["audio_s"] for i in items)
    metrics = {
        "engine": "supertonic", "voice": voice, "lang": lang, "sample_rate": sr,
        "load_s": round(load_s, 3),
        "items": items,
        "summary": {
            "n": len(items), "total_elapsed_s": round(total_elapsed, 3),
            "total_audio_s": round(total_audio, 3),
            "rtf_mean": round(total_elapsed / total_audio, 4) if total_audio else None,
            "rtf_median": round(float(np.median([i["rtf"] for i in items])), 4),
        },
    }
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("SUMMARY", json.dumps(metrics["summary"]))

if __name__ == "__main__":
    main()
