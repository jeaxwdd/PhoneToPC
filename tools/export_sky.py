"""Makes server/sky.onnx, the airplane / helicopter detector: py -3.12 tools/export_sky.py
Ultralytics' YOLOv8s trained on Open Images V7 (AGPL-3.0, like yolov8s.onnx), 601 classes cut down
to what is seen in the sky. Needs ultralytics and onnx; downloads the weights (22 MB)."""
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from ultralytics import YOLO

KEEP = ("Airplane", "Helicopter", "Bird", "Eagle", "Kite", "Balloon", "Parachute", "Rocket", "Missile")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server", "sky.onnx")

yolo = YOLO("yolov8s-oiv7.pt")
ids = {name: i for i, name in yolo.names.items()}
model = onnx.load(yolo.export(format="onnx", imgsz=640, opset=17, simplify=True))
g = model.graph
g.initializer.append(numpy_helper.from_array(np.array([0, 1, 2, 3] + [4 + ids[n] for n in KEEP], np.int64), "keep"))
g.node.append(helper.make_node("Gather", [g.output[0].name, "keep"], ["sky"], axis=1))
del g.output[:]
g.output.append(helper.make_tensor_value_info("sky", TensorProto.FLOAT, [1, 4 + len(KEEP), 8400]))
for p in model.metadata_props:
    if p.key == "names":
        p.value = str({i: n.lower() for i, n in enumerate(KEEP)})
onnx.checker.check_model(model)
onnx.save(model, OUT)
print("wrote", OUT)
