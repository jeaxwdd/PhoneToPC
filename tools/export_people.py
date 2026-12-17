"""Makes the models of the people analysis (server/people.py): py -3.12 tools/export_people.py
  pose.onnx          YOLOv8s-pose, 17 body points (Ultralytics, AGPL-3.0 like yolov8s.onnx)
  items.onnx         YOLOv8s on Open Images V7 (the same), cut down to what people hold or wear
  face.onnx          MediaPipe face landmarks, 478 points     (Google, Apache-2.0)
  face_shapes.onnx   MediaPipe blendshapes: smile, blink, gaze (Google, Apache-2.0)
  hand.onnx          MediaPipe hand landmarks, 21 points      (Google / OpenCV Zoo, Apache-2.0)
Needs ultralytics and onnx; downloads about 60 MB."""
import os
import shutil
import urllib.request

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from ultralytics import YOLO

# Open Images name -> key in server/people.py ITEMS
KEEP = {
    "Mobile phone": "phone", "Telephone": "phone", "Corded phone": "phone", "Tablet computer": "tablet",
    "Laptop": "laptop", "Camera": "camera", "Microphone": "microphone", "Remote control": "remote",
    "Book": "book", "Pen": "pen", "Bottle": "bottle", "Coffee cup": "cup", "Mug": "cup", "Wine glass": "cup",
    "Snack": "food", "Sandwich": "food", "Hamburger": "food", "Pizza": "food", "Ice cream": "food",
    "Apple": "food", "Banana": "food", "Fork": "cutlery", "Spoon": "cutlery", "Knife": "knife",
    "Kitchen knife": "knife", "Scissors": "scissors", "Umbrella": "umbrella", "Handbag": "bag",
    "Plastic bag": "bag", "Briefcase": "suitcase", "Backpack": "backpack", "Suitcase": "suitcase", "Box": "box",
    "Flower": "flower", "Ball": "ball", "Football": "ball", "Racket": "racket", "Tennis racket": "racket",
    "Teddy bear": "toy", "Toy": "toy", "Doll": "toy", "Guitar": "guitar", "Hammer": "tool", "Drill (Tool)": "tool",
    "Wrench": "tool", "Glasses": "glasses", "Sunglasses": "sunglasses", "Hat": "hat", "Fedora": "hat",
    "Sun hat": "hat", "Cowboy hat": "hat", "Helmet": "helmet", "Bicycle helmet": "helmet",
    "Headphones": "headphones", "Tie": "tie", "Scarf": "scarf", "Watch": "watch"}
HF = "https://huggingface.co/"
FACE = HF + "t9749/mediapipe-face-landmarker-onnx/resolve/5c3cc92b90fee044d05504404ed52983b3fd8eab/"
FILES = {"face.onnx": FACE + "face_landmarks_detector.onnx", "face_shapes.onnx": FACE + "face_blendshapes.onnx",
         "hand.onnx": HF + "opencv/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx"}
SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server")

for name, url in FILES.items():
    urllib.request.urlretrieve(url, os.path.join(SERVER, name))
shutil.move(YOLO("yolov8s-pose.pt").export(format="onnx", imgsz=640, opset=17, simplify=True),
            os.path.join(SERVER, "pose.onnx"))

yolo = YOLO("yolov8s-oiv7.pt")
ids = {name: i for i, name in yolo.names.items()}
model = onnx.load(yolo.export(format="onnx", imgsz=640, opset=17, simplify=True))
g = model.graph
g.initializer.append(numpy_helper.from_array(np.array([0, 1, 2, 3] + [4 + ids[n] for n in KEEP], np.int64), "keep"))
g.node.append(helper.make_node("Gather", [g.output[0].name, "keep"], ["items"], axis=1))
del g.output[:]
g.output.append(helper.make_tensor_value_info("items", TensorProto.FLOAT, [1, 4 + len(KEEP), 8400]))
for p in model.metadata_props:
    if p.key == "names":
        p.value = str(dict(enumerate(KEEP.values())))
onnx.checker.check_model(model)
onnx.save(model, os.path.join(SERVER, "items.onnx"))
print("wrote pose, items, face, face_shapes and hand")
