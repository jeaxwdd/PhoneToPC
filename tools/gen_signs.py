"""Puts the sign names of tools/sign_names.txt (key=20 languages) into server/signs/signs.json,
which the PC and the phone read. Run after changing a name: py -3.12 tools/gen_signs.py
The order of "classes" belongs to server/sign_read.onnx and is left alone."""
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FILE = os.path.join(ROOT, "server", "signs", "signs.json")

with open(os.path.join(ROOT, "tools", "sign_names.txt"), encoding="utf-8") as fh:
    names = dict(line.rstrip("\n").split("=", 1) for line in fh if "=" in line)
names = {k: v.split("|") for k, v in names.items()}
with open(FILE, encoding="utf-8") as fh:
    classes = json.load(fh)["classes"]

need = {"speed" if k.rpartition("speed_")[2].isdigit() else k.removeprefix("us_") for k in classes[2:]}
assert need == set(names), need ^ set(names)
assert all(len(v) == 20 and all(v) for v in names.values()), [k for k, v in names.items() if len(v) != 20 or not all(v)]
missing = [k for k in classes[2:] if not os.path.exists(os.path.join(ROOT, "server", "signs", k + ".png"))]
with open(FILE, "w", encoding="utf-8") as fh:
    json.dump({"classes": classes, "names": names}, fh, ensure_ascii=False, indent=0)
print(len(classes), "classes,", len(names), "names; no picture:", missing)
