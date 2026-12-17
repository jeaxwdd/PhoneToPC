"""Plate reader self-check on real Turkish street photos (Wikimedia Commons,
tests/media/plates) through the real chain: yolov8s vehicles -> plate detector
-> plate_ocr.onnx -> plate_rules (country from the model + text).
    py -3.12 tests/plate_probe.py
Rule cases (TR + 41 EU countries, shared with TrafficAI): py -3.12 server/plate_rules.py
"""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "server"))
import cv2  # noqa: E402
import server  # noqa: E402
from plate_rules import read_plate  # noqa: E402
from plates import REGIONS, PlateReader  # noqa: E402
from tracking import vote_plate  # noqa: E402

assert len(REGIONS) == 66                     # plate_ocr.onnx region head size
assert read_plate("TR 34 CAH 11") == ("34CAH11", "TR")
assert read_plate("AB-123-CD") == ("AB123CD", "FR")
assert vote_plate([("34HB1499", "TR"), ("34H81499", "TR"), ("34HB1499", "TR")])[0] == "34HB1499"

# photo -> plates that must be among the reads (all read as TR)
cases = {
    "07_citroen.jpg": {"34GEU105"},
    "08_fiat.jpg": {"34CAH11"},
    "11_dolmus.jpg": {"09M4117"},
    "12_farabi.jpg": {"34HP9183"},
    "13_elazig.jpg": {"23FZ352"},          # its blurry 2nd plate (~40 px) reads 23LV799 / 23LV7999
    "14_mb800.jpg": {"34GNG57"},
}
engine = server.OnnxBackend(os.path.join(here, "..", "server", "yolov8s.onnx"), 640,
                            ["CPUExecutionProvider"], 0.35, 0.45)
engine.model_wants_bgr = False
r = PlateReader()
assert r.enabled, "plate_model.onnx / plate_ocr.onnx missing"
ok = 0
for name, want in cases.items():
    img = cv2.resize(cv2.imread(os.path.join(here, "media", "plates", name)), (960, 720))[:, :, ::-1].copy()
    cars = [(i, (d.x1, d.y1, d.x2, d.y2))
            for i, d in enumerate(engine.run(img))
            if d.cls in (2, 3, 5, 7)]
    got = {(t, c) for _id, _rel, t, c in r.read(img, cars)}
    hit = {(p, "TR") for p in want} <= got
    ok += hit
    print(f"{name}: {sorted(got)} [{'OK' if hit else 'MISSING ' + str(want)}] {r.last_ocr_ms:.0f} ms")
print(f"{ok}/{len(cases)} photos read")
assert ok == len(cases)
print("PLATE PROBE PASS")
