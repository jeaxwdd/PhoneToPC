import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # project root
sys.path.insert(0, os.path.join(ROOT, "server"))

import cv2
import numpy as np

import server

cv2.setNumThreads(1)
img = cv2.imread(os.path.join(HERE, "assets", "bus.jpg"))
print("bus", img.shape)
img = cv2.resize(img, (416, 312))  # what the phone sends

grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
ok, enc = cv2.imencode(".jpg", grey, [int(cv2.IMWRITE_JPEG_QUALITY), 45])
jpeg = enc.tobytes()
print(f"phone JPEG {len(jpeg)} bytes, chunks={-(-len(jpeg) // (server.CHUNK_SIZE - server.HEADER_SIZE))}")

decoder = server.JpegDecoder(False)
rgb = decoder.decode(jpeg)

# ---- Reference: ultralytics on the colour original at the same size ----
from ultralytics import YOLO

ref_model = YOLO(os.path.join(ROOT, "server", "yolov8n.onnx"), task="detect")
ref = ref_model.predict(img, imgsz=416, conf=0.35, iou=0.45, verbose=False)[0]
ref_boxes = (ref.boxes.xyxy.cpu().numpy() / 416).clip(0, 1)
ref_conf = ref.boxes.conf.cpu().numpy()
ref_cls = ref.boxes.cls.cpu().numpy().astype(int)
print(f"reference (colour): {len(ref_boxes)} detections")
for b, c, k in zip(ref_boxes, ref_conf, ref_cls):
    print(f"  cls={k:2d} conf={c:.3f} box={np.round(b, 3)}")

# ---- Ours on the grayscale JPEG the phone produced ----
engine = server.OnnxBackend(os.path.join(ROOT, "server", "yolov8n.onnx"), 416,
                            ["CPUExecutionProvider"], 0.35, 0.45)
ours = engine.run(rgb)
names = server.load_class_names(engine) or []
print(f"server (grey JPEG): {len(ours)} detections, wants BGR={engine.model_wants_bgr}")


def label_of(class_id):
    """COCO name from the ONNX metadata, falling back to the numeric id."""
    return names[class_id] if 0 <= class_id < len(names) else f"cls{class_id}"


def iou(a, b):
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


matched = 0
for d in ours:
    best = max((iou((r[0][0], r[0][1], r[0][2], r[0][3]), (d.x1, d.y1, d.x2, d.y2)) for r in
                zip(ref_boxes, ref_conf, ref_cls) if r[2] == d.cls), default=0.0)
    if best > 0.5:
        matched += 1
    print(f"  {label_of(d.cls):12s} cls={d.cls:2d} conf={d.conf:.3f} "
          f"box=({d.x1:.3f},{d.y1:.3f},{d.x2:.3f},{d.y2:.3f}) IoU_vs_ref={best:.2f}")
print(f"matched {matched}/{len(ours)} against the colour reference (IoU>0.5, same class)")

# ---- Timing ----
import time

engine.run(rgb)  # calibrated now
n = 30
t0 = time.perf_counter()
for _ in range(n):
    engine.run(rgb)
print(f"server pipeline (resize+1x1 conv normalise+infer+NMS): {(time.perf_counter() - t0) / n * 1000:.2f} ms/frame")

canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
for d in ours:
    x1, y1 = int(d.x1 * 416), int(d.y1 * 312)
    x2, y2 = int(d.x2 * 416), int(d.y2 * 312)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
    text = f"{label_of(d.cls)} {d.conf:.2f}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    ty = max(0, y1 - th - 5)
    cv2.rectangle(canvas, (x1, ty), (x1 + tw + 4, ty + th + 5), (0, 255, 0), -1)
    cv2.putText(canvas, text, (x1 + 2, ty + th + 1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
out = os.path.join(HERE, "gray_detections.png")
cv2.imwrite(out, cv2.resize(canvas, (832, 624)))
print("saved", out)
