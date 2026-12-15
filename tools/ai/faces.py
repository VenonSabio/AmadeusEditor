"""Amadeus Editor face detection sidecar (for auto-reframe).

Usage:
  python faces.py --video in.mp4 --out faces.json [--step 0.25]

Detectors, in order: mediapipe legacy FaceDetection (model bundled with the
package), then OpenCV's Haar cascade (bundled with opencv-python). The video
is decoded with OpenCV.

Output JSON: {"detector": "...", "frames": [{"t": s, "faces":
  [{"x": l, "y": t, "w": w, "h": h, "score": p}]}]}  (normalised 0..1)
Protocol (stdout): "PROGRESS <0..1>", "STATUS <text>", "ERROR <text>".
"""
import argparse
import json
import os
import sys


def say(kind, msg):
    sys.stdout.write(f"{kind} {msg}\n")
    sys.stdout.flush()


def make_detector():
    import cv2

    try:
        from mediapipe.python.solutions import face_detection as mpfd

        det = mpfd.FaceDetection(model_selection=1, min_detection_confidence=0.5)

        def run(bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            r = det.process(rgb)
            out = []
            for d in r.detections or []:
                b = d.location_data.relative_bounding_box
                out.append({"x": max(0.0, b.xmin), "y": max(0.0, b.ymin), "w": b.width, "h": b.height, "score": float(d.score[0])})
            return out

        return run, "mediapipe"
    except Exception as e:
        say("STATUS", f"mediapipe indisponível ({str(e)[:80]}), usando OpenCV Haar")
    path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    casc = cv2.CascadeClassifier(path)
    if casc.empty():
        raise RuntimeError("nenhum detector de rostos disponível")

    def run(bgr):
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = casc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(max(24, w // 40), max(24, w // 40)))
        return [{"x": x / w, "y": y / h, "w": fw / w, "h": fh / h, "score": 0.8} for (x, y, fw, fh) in faces]

    return run, "opencv-haar"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--max-width", type=int, default=640)
    args = ap.parse_args()
    import cv2

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"não foi possível abrir {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = n / fps if n > 0 else 0.0
    run, name = make_detector()
    say("STATUS", f"Detectando rostos ({name})…")
    frames = []
    t = 0.0
    while dur <= 0 or t <= dur:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, img = cap.read()
        if not ok:
            break
        h, w = img.shape[:2]
        if w > args.max_width:
            s = args.max_width / w
            img = cv2.resize(img, (args.max_width, int(h * s)), interpolation=cv2.INTER_AREA)
        frames.append({"t": round(t, 3), "faces": run(img)})
        if dur > 0:
            say("PROGRESS", f"{min(0.99, t / dur):.4f}")
        t += args.step
    res = {"detector": name, "frames": frames}
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(tmp, args.out)
    say("PROGRESS", "1")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        say("ERROR", str(e).replace("\n", " ")[:500])
        sys.exit(1)
