"""Is the phone's picture sharp enough for YOLO?  (phone-side sampling check)

    py -3.12 tests/bench_sampling.py

The phone turns its 640x480 camera frame into a small grayscale JPEG. How it does
that decides how many objects YOLO can find:

  nearest   : pick one sensor pixel per output pixel (the old encoder). A pixel 2x2
              average looks like a single pixel and the detail YOLO needs is gone.
  box       : average the 2x2 sensor block per output pixel (the new encoder).
  area+sharpen: `box`, then a small unsharp pass (the new encoder's `--sharpen`).

Each variant is JPEG-encoded at q45 and decoded exactly as the PC decodes it, then
run through the real ONNX path. The reference is the full 640x480 frame with
letterbox (aspect preserved), i.e. the best this model can do here.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "server"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import server  # noqa: E402

cv2.setNumThreads(1)
WEIGHTS = os.path.join(ROOT, "server", "yolov8n.onnx")


def load_gray():
    scene = cv2.imread(os.path.join(HERE, "assets", "bus.jpg"))
    h, w = scene.shape[:2]
    crop_h = min(h, int(round(w * 0.75)))
    y0 = (h - crop_h) // 2
    scene = scene[y0:y0 + crop_h]
    # 4:3 crop, then the camera resolution the app analyses (640x480).
    scene = cv2.resize(scene, (640, 480), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)


def nearest(gray, ow, oh):
    h, w = gray.shape
    ys = (np.arange(oh) * h // oh).clip(0, h - 1)
    xs = (np.arange(ow) * w // ow).clip(0, w - 1)
    return gray[ys][:, xs]


def box2(gray, ow, oh):
    """2x2 average around the sample point: what the new Kotlin encoder does.

    Two source pixels per axis (the 640->416 ratio is 1.54, so a 2-tap box is the
    cheapest filter that removes the worst aliasing). Cost: 4 reads per output
    pixel, separable, and the offsets are precomputed once - exactly how the phone
    implements it with its two index tables.
    """
    h, w = gray.shape
    ys = (np.arange(oh) * h / oh).astype(np.int32).clip(0, h - 2)
    xs = (np.arange(ow) * w / ow).astype(np.int32).clip(0, w - 2)
    src = gray.astype(np.int32)
    rows = src[ys][:, xs]
    rows = rows + src[ys + 1][:, xs]
    rows = rows + src[ys][:, xs + 1]
    rows = rows + src[ys + 1][:, xs + 1]
    return (rows >> 2).astype(np.uint8)


def area(gray, ow, oh):
    """Full area average - the quality ceiling, but too expensive on a phone."""
    return cv2.resize(gray, (ow, oh), interpolation=cv2.INTER_AREA)


def box_average(gray, ow, oh):
    return cv2.resize(gray, (ow, oh), interpolation=cv2.INTER_AREA)


def unsharp(img, amount=0.55):
    blur = cv2.GaussianBlur(img, (0, 0), 1.0)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def jpeg_roundtrip(img):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 45])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def iou(a, b):
    # Both boxes are in their own image's pixels: normalise to 0..1 first so a
    # 208x156 send can be compared with the 640x480 reference.
    a = (a[0] / 640.0, a[1] / 480.0, a[2] / 640.0, a[3] / 480.0)
    b = (b[0] / 640.0, b[1] / 480.0, b[2] / 640.0, b[3] / 480.0)
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-9, aa + ab - inter)


def detect(engine, gray):
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    dets = engine.run(rgb)
    h, w = gray.shape[:2]
    return [(d.x1 * w, d.y1 * h, d.x2 * w, d.y2 * h, d.conf) for d in dets if d.cls < 9]


def main():
    engine = server.OnnxBackend(WEIGHTS, 416, ["CPUExecutionProvider"], 0.35, 0.45)
    engine.calibrated = True
    engine.model_wants_bgr = False
    ref = detect(engine, load_gray())
    print(f"reference (640x480 letterbox): {len(ref)} objects")
    print(f"{'sampler':14} {'sent':>8} {'found':>5} {'conf':>6} {'centre err':>10}")
    print("-" * 48)
    for name, fn in (("nearest (old)", nearest),
                     ("box2 (new)", box2),
                     ("area (ceiling)", area)):
        for out in ((416, 312), (320, 240)):
            small = jpeg_roundtrip(fn(load_gray(), *out))
            dets = detect(engine, small)
            # detect() reports pixels of the SENT frame; scale them to 640x480
            # so IoU and centre error are comparable with the reference.
            ux, uy = 640.0 / small.shape[1], 480.0 / small.shape[0]
            dets = [(d[0] * ux, d[1] * uy, d[2] * ux, d[3] * uy, d[4]) for d in dets]
            matched, errs = 0, []
            for r in ref:
                match, mi = None, 0.0
                for d in dets:
                    v = iou(r, d)
                    if v > mi:
                        mi, match = v, d
                if match is not None and mi >= 0.5:
                    matched += 1
                    errs.append(abs((match[0] + match[2]) / 2 - (r[0] + r[2]) / 2) +
                                abs((match[1] + match[3]) / 2 - (r[1] + r[3]) / 2))
            conf = np.mean([d[4] for d in dets]) if dets else 0.0
            print(f"{name:14} {out[0]:>4}x{out[1]:<3} {len(dets):5d} {conf:6.2f} "
                  f"{(np.mean(errs) if errs else float('nan')):10.2f}  "
                  f"({matched}/{len(ref)} of the reference)")


if __name__ == "__main__":
    main()
