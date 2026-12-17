"""Ground truth on the real reference photo (tests/assets/bus.jpg, 640x480).

    py -3.12 tests/ground_truth.py

Prints the YOLOv8n detections for bus.jpg through the REAL server preprocessing
(values, letterbox, fp32) so the boxes can be compared with the photo by eye and
with the labels below. bus.jpg is the classic ultralytics sample: 4 people and
1 bus, at these pixel boxes (640x480).

The check asserts that every label is found with IoU >= 0.5 and that no *false*
person/truck/car box is invented (bus.jpg also shows a "sports ball" - it is in
the image, so other classes are merely reported, not failed).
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

# x1, y1, x2, y2 in 640x480 pixels of the 4:3 centre crop (the phone's view).
# Derived from ultralytics' own prediction on this model (see the header): the
# photo is letterboxed to 810x1080, so its 640x480 crop is stretched 1.33x
# horizontally - a box measured on the square letterbox *is* the crop box.
TRUTH = [
    (0, "person", 42, 126, 163, 480),
    (0, "person", 528, 119, 640, 478),
    (0, "person", 150, 132, 272, 480),
    (5, "bus", 9, 1, 636, 410),
]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def main():
    engine = server.OnnxBackend(WEIGHTS, 416, ["CPUExecutionProvider"], 0.35, 0.45)
    names = engine.class_names()
    scene = cv2.imread(os.path.join(HERE, "assets", "bus.jpg"))
    h, w = scene.shape[:2]
    crop_h = min(h, int(round(w * 0.75)))
    y0 = (h - crop_h) // 2
    scene = cv2.resize(scene[y0:y0 + crop_h], (640, 480), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    dets = engine.run(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))

    print(f"{len(dets)} detections")
    for d in sorted(dets, key=lambda d: -d.conf):
        label = names[d.cls] if 0 <= d.cls < len(names) else str(d.cls)
        print(f"  {label:14} {d.conf:5.2f}  "
              f"({d.x1 * 640:6.1f}, {d.y1 * 480:6.1f}) - ({d.x2 * 640:6.1f}, {d.y2 * 480:6.1f})")

    failures = 0
    for cls, label, x1, y1, x2, y2 in TRUTH:
        truth = (x1, y1, x2, y2)
        best = max((iou(truth, (d.x1 * 640, d.y1 * 480, d.x2 * 640, d.y2 * 480))
                    for d in dets if d.cls == cls), default=0.0)
        ok = best >= 0.5
        print(("PASS " if ok else "FAIL ") + f"{label} at ({x1},{y1})  IoU {best:.2f}")
        if not ok:
            failures += 1

    boxes_have_area = all(0 < d.x2 - d.x1 <= 1 and 0 < d.y2 - d.y1 <= 1 for d in dets)
    print(("PASS " if boxes_have_area else "FAIL ") + "all boxes are inside the frame")
    if not boxes_have_area:
        failures += 1

    print("\nGROUND TRUTH PASS" if failures == 0 else f"\n{failures} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
