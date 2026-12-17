"""Detection-rate + accuracy benchmark for the PC vision path.

    py -3.12 tests/bench_detection.py            # 640x480 sent, all 4 variants
    py -3.12 tests/bench_detection.py --sample 2 # 320x240 sent (phone downsamples)

Why it exists
-------------
"Boxes that sit on the objects" has two failure modes: a box that is not found at
all (low detection rate) and a box that is found but offset. Both were suspected
in this project, so this script measures them instead of guessing.

Reference
---------
The best possible run of the SAME model on the SAME photo - full resolution,
aspect-preserving letterbox, fp32 - is treated as ground truth. Every other
variant is scored against it:

  recall    : share of reference objects found (IoU >= 0.5)
  centre px : mean |dx|+|dy| of the matched box centre, in SENT-frame pixels
  area %    : mean relative area error of the matched box
  boxes     : how many boxes the variant produced (spurious ones included)

Variants (all through the real preprocess -> ONNX -> postprocess code)
  stretch   : 4:3 squeezed into 416x416  (the old path - distorts proportions)
  letterbox : aspect kept, padded to 416x416, boxes mapped back
  fp32/fp16 : input tensor precision
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "server"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import server  # noqa: E402

cv2.setNumThreads(1)
np.seterr(divide="ignore", invalid="ignore")

WEIGHTS = os.path.join(ROOT, "server", "yolov8n.onnx")
OBJECT_CLASSES = set(range(0, 9))   # person + vehicles: what this project tracks


def load_scene(size):
    """bus.jpg centre-cropped to 4:3, scaled to `size` wide, JPEG q45 round trip."""
    scene = cv2.imread(os.path.join(HERE, "assets", "bus.jpg"))
    if scene is None:
        raise SystemExit("tests/assets/bus.jpg missing")
    h, w = scene.shape[:2]
    crop_h = min(h, int(round(w * 0.75)))
    y0 = (h - crop_h) // 2
    scene = scene[y0:y0 + crop_h, :]
    out_h = int(round(size * 0.75))
    scene = cv2.resize(scene, (size, out_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    ok, buf = cv2.imencode(".jpg", gray, [int(cv2.IMWRITE_JPEG_QUALITY), 45])
    if not ok:
        raise SystemExit("cannot JPEG-encode the scene")
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-9, aa + ab - inter)


def run_engine(engine, gray, letterbox, half):
    """One inference. Returns pixel boxes, per-class ids, and elapsed ms."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    engine.letterbox = letterbox
    engine.half = half
    t0 = time.perf_counter()
    dets = engine.run(rgb)
    ms = (time.perf_counter() - t0) * 1e3
    h, w = gray.shape[:2]
    return [(d.x1 * w, d.y1 * h, d.x2 * w, d.y2 * h, d.cls) for d in dets], ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=1,
                    help="1 = 640x480 sent, 2 = 320x240, 4 = 160x120")
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()

    engine = server.OnnxBackend(WEIGHTS, 416, ["CPUExecutionProvider"], 0.35, 0.45)
    engine.calibrated = True
    engine.model_wants_bgr = False          # grayscale: channel order is moot

    size = 640 // args.sample
    gray = load_scene(size)
    print(f"sent frame {gray.shape[1]}x{gray.shape[0]} (sample 1/{args.sample})")

    # Reference: full-res, letterbox, fp32, best of N (stable, no warm-up noise).
    res = [run_engine(engine, gray, True, False) for _ in range(3)]
    fast = min(res, key=lambda r: r[1])
    ref = [b for b in fast[0] if b[4] in OBJECT_CLASSES]
    print(f"reference objects: {len(ref)}  ({fast[1]:.1f} ms)")
    print(f"{'variant':10} {'tensor':7} {'recall':>7} {'centre px':>10} {'area %':>7} "
          f"{'boxes':>6} {'ms':>7}")
    print("-" * 54)

    for letterbox in (False, True):
        for half in (False, True):
            best_ms = 1e9
            hits, cerr, serr, nboxes = 0, [], [], 0
            for _ in range(args.runs):
                pred, ms = run_engine(engine, gray, letterbox, half)
                best_ms = min(best_ms, ms)
                pred = [b for b in pred if b[4] in OBJECT_CLASSES]
                nboxes = len(pred)
                hits, cerr, serr = 0, [], []
                for r in ref:
                    match, match_iou = None, 0.0
                    for p in pred:
                        v = iou(r, p)
                        if v > match_iou:
                            match_iou, match = v, p
                    if match is not None and match_iou >= 0.5:
                        hits += 1
                        cerr.append(abs((match[0] + match[2] - r[0] - r[2]) / 2) +
                                    abs((match[1] + match[3] - r[1] - r[3]) / 2))
                        ra = (r[2] - r[0]) * (r[3] - r[1])
                        pa = (match[2] - match[0]) * (match[3] - match[1])
                        serr.append(abs(pa - ra) / max(1e-9, ra) * 100)
            recall = hits / max(1, len(ref))
            print(f"{'letterbox' if letterbox else 'stretch':10} "
                  f"{'fp16' if half else 'fp32':7} {recall:7.2f} "
                  f"{(np.mean(cerr) if cerr else float('nan')):10.2f} "
                  f"{(np.mean(serr) if serr else float('nan')):7.1f} "
                  f"{nboxes:6d} {best_ms:7.1f}")


if __name__ == "__main__":
    main()
