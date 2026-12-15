"""Amadeus Editor transcription sidecar (faster-whisper).

Usage:
  python transcribe.py --audio in.wav --out result.json [--model large-v3]
                       [--device cuda|cpu|auto] [--compute-type float16]
                       [--language pt] [--no-vad]

Protocol (stdout): "PROGRESS <0..1>", "STATUS <text>", "ERROR <text>".
The transcript JSON is written to --out:
  {"language": "pt", "engine": "...", "segments": [
     {"start": s, "end": e, "text": "...", "speaker": null,
      "words": [{"start": s, "end": e, "word": "...", "prob": p}, ...]}]}

CUDA float16 is tried first; on any CUDA/cuDNN failure it falls back to
CPU int8. Models come from the Hugging Face cache (Systran/faster-whisper-*).
"""
import argparse
import json
import os
import sys
import wave


def say(kind, msg):
    sys.stdout.write(f"{kind} {msg}\n")
    sys.stdout.flush()


def add_cuda_dll_dirs():
    """CTranslate2 on Windows needs cuBLAS 12 / cuDNN 9 DLLs. pip installs
    them under site-packages/nvidia/*/bin, which is not on the DLL search
    path: add those folders (and torch/lib) before importing faster_whisper."""
    if os.name != "nt":
        return
    import site

    roots = []
    try:
        roots += site.getsitepackages()
    except Exception:
        pass
    try:
        roots.append(site.getusersitepackages())
    except Exception:
        pass
    dirs = []
    for r in roots:
        nv = os.path.join(r, "nvidia")
        if os.path.isdir(nv):
            for sub in os.listdir(nv):
                b = os.path.join(nv, sub, "bin")
                if os.path.isdir(b):
                    dirs.append(b)
    for d in dirs:
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
    if dirs:
        os.environ["PATH"] = os.pathsep.join(dirs) + os.pathsep + os.environ.get("PATH", "")


def wav_duration(path):
    try:
        with wave.open(path, "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return 0.0


def load_model(name, device, compute_type):
    from faster_whisper import WhisperModel

    tries = []
    if device in ("cuda", "auto"):
        tries.append(("cuda", compute_type if compute_type != "int8" else "float16"))
        tries.append(("cuda", "int8_float16"))
    tries.append(("cpu", "int8"))
    last = None
    for dev, ct in tries:
        try:
            say("STATUS", f"Carregando modelo {name} ({dev} {ct})…")
            m = WhisperModel(name, device=dev, compute_type=ct, cpu_threads=max(1, (os.cpu_count() or 4) // 2))
            return m, dev, ct
        except Exception as e:  # CUDA libs missing, OOM, ...
            last = e
            say("STATUS", f"{dev} {ct} indisponível: {str(e)[:120]}")
    raise RuntimeError(f"não foi possível carregar o modelo: {last}")


def run(model, args, total):
    segments, info = model.transcribe(
        args.audio,
        language=args.language,
        word_timestamps=True,
        vad_filter=not args.no_vad,
        vad_parameters={"min_silence_duration_ms": 400},
        beam_size=5,
        condition_on_previous_text=False,
    )
    out = []
    say("STATUS", f"Transcrevendo ({info.language}, {info.language_probability:.0%})…")
    for s in segments:
        # Whisper hallucinates short phrases ("You", "Obrigado.") on non-speech:
        # drop segments the model itself rates as probably silent
        if s.no_speech_prob > 0.6 and s.avg_logprob < -0.5:
            continue
        ws = s.words or []
        if ws and len(ws) <= 2 and max(w.probability for w in ws) < 0.35:
            continue
        words = [
            {"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word.strip(), "prob": round(w.probability, 3)}
            for w in (s.words or [])
        ]
        out.append({"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip(), "words": words, "speaker": None})
        if total > 0:
            say("PROGRESS", f"{min(0.99, 0.1 + 0.9 * s.end / total):.4f}")
    return out, info.language


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="small")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--language", default=None)
    ap.add_argument("--no-vad", action="store_true")
    args = ap.parse_args()

    total = wav_duration(args.audio)
    say("PROGRESS", "0.01")
    add_cuda_dll_dirs()
    model, dev, ct = load_model(args.model, args.device, args.compute_type)
    say("PROGRESS", "0.1")
    try:
        segs, lang = run(model, args, total)
    except Exception as e:
        if dev != "cpu":
            # cuDNN/cuBLAS errors often only show up at inference time
            say("STATUS", f"Falha na GPU ({str(e)[:100]}), tentando CPU…")
            from faster_whisper import WhisperModel

            model = WhisperModel(args.model, device="cpu", compute_type="int8")
            dev, ct = "cpu", "int8"
            segs, lang = run(model, args, total)
        else:
            raise
    res = {"language": lang or "", "engine": f"faster-whisper {args.model} ({dev} {ct})", "segments": segs}
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    os.replace(tmp, args.out)
    say("PROGRESS", "1")
    say("STATUS", f"{len(segs)} segmentos")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        say("ERROR", str(e).replace("\n", " ")[:500])
        sys.exit(1)
