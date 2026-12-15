"""Amadeus Editor source separation sidecar (Demucs HTDemucs).

Usage:
  python separate.py --audio in.wav --outdir stems/ [--model htdemucs]
                     [--device cuda|cpu|auto] [--chunk 60]

Input: a 44.1 kHz stereo 16-bit WAV (the app extracts it). Output WAVs in
--outdir: vocals.wav, drums.wav, bass.wav, other.wav and instrumental.wav
(drums+bass+other), plus stems.json listing them.
The audio is processed in chunks with a short crossfade so progress can be
reported and memory stays bounded.
Protocol (stdout): "PROGRESS <0..1>", "STATUS <text>", "ERROR <text>".
"""
import argparse
import json
import os
import sys
import wave


def say(kind, msg):
    sys.stdout.write(f"{kind} {msg}\n")
    sys.stdout.flush()


def read_wav(path):
    import numpy as np

    with wave.open(path, "rb") as w:
        ch, rate, sw, n = w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getnframes()
        if sw != 2:
            raise RuntimeError("esperado WAV 16-bit")
        data = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    data = data.reshape(-1, ch).T
    if ch == 1:
        data = np.concatenate([data, data], 0)
    return data[:2], rate


def write_wav(path, x, rate):
    import numpy as np

    x = np.clip(x.T, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--model", default="htdemucs")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--chunk", type=float, default=60.0)
    args = ap.parse_args()

    say("STATUS", "Carregando Demucs…")
    import numpy as np
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    model = get_model(args.model)
    model.eval()
    sr = model.samplerate
    x, rate = read_wav(args.audio)
    if rate != sr:
        raise RuntimeError(f"taxa {rate} Hz, esperado {sr} Hz")
    say("STATUS", f"Separando ({args.model}, {dev})…")
    n = x.shape[1]
    chunk = int(args.chunk * sr)
    fade = int(1.0 * sr)
    names = list(model.sources)
    out = np.zeros((len(names), 2, n), dtype=np.float32)
    weight = np.zeros(n, dtype=np.float32)
    ref = x.mean(0)
    mean, std = float(ref.mean()), float(ref.std()) or 1.0
    start = 0
    while start < n:
        end = min(n, start + chunk)
        a = max(0, start - fade)
        seg = torch.from_numpy((x[:, a:end] - mean) / std)[None]
        try:
            with torch.no_grad():
                y = apply_model(model, seg, device=dev, split=True, overlap=0.25, progress=False)[0]
        except RuntimeError as e:
            if dev == "cuda":
                say("STATUS", f"GPU falhou ({str(e)[:80]}), usando CPU…")
                dev = "cpu"
                with torch.no_grad():
                    y = apply_model(model, seg, device=dev, split=True, overlap=0.25, progress=False)[0]
            else:
                raise
        y = y.cpu().numpy() * std + mean
        L = end - a
        w = np.ones(L, dtype=np.float32)
        if a < start:  # crossfade in over the overlap
            k = start - a
            w[:k] = np.linspace(0.0, 1.0, k, dtype=np.float32)
        if end < n:
            pass  # next chunk fades in over our tail
        out[:, :, a:end] += y * w
        weight[a:end] += w
        say("PROGRESS", f"{end / n:.4f}")
        start = end
    weight[weight == 0] = 1.0
    out /= weight
    os.makedirs(args.outdir, exist_ok=True)
    files = {}
    for i, name in enumerate(names):
        p = os.path.join(args.outdir, f"{name}.wav")
        write_wav(p, out[i], sr)
        files[name] = p
    inst = sum(out[i] for i, nme in enumerate(names) if nme != "vocals")
    p = os.path.join(args.outdir, "instrumental.wav")
    write_wav(p, inst, sr)
    files["instrumental"] = p
    with open(os.path.join(args.outdir, "stems.json"), "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "device": dev, "stems": files}, f, ensure_ascii=False)
    say("PROGRESS", "1")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        say("ERROR", str(e).replace("\n", " ")[:500])
        sys.exit(1)
