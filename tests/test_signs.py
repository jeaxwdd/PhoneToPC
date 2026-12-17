"""Traffic signs: the signs' own pictures, pasted into a street photo, must come back with their names.
py -3.12 tests/test_signs.py"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import signs  # noqa: E402
from i18n import LANGS  # noqa: E402

WANT = ["speed_30", "speed_50", "speed_90", "speed_130", "stop", "give_way", "no_entry", "no_overtaking", "end_all",
        "children", "curve_left", "curve_right", "roundabout", "priority", "crosswalk", "no_parking",
        "us_speed_35", "us_speed_65", "us_curve_left", "us_signals", "us_no_overtaking"]


class Det:
    def __init__(self, x1, y1, x2, y2, conf, cls):
        self.x1, self.y1, self.x2, self.y2, self.conf, self.cls = x1, y1, x2, y2, conf, cls


def main():
    failures = 0

    def check(name, ok, detail=""):
        nonlocal failures
        failures += not ok
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))

    first = signs.FIRST
    check("every class has a picture and 20 names", all(
        os.path.exists(signs.icon(first + i)) and all(signs.name(first + i, n) for n in range(len(LANGS)))
        for i in range(signs.IGNORED, len(signs.CLASSES))))
    speed = first + signs.CLASSES.index("speed_50")
    check("names", signs.name(speed, 0) == "Hız sınırı 50" and signs.name(first + signs.CLASSES.index("us_speed_35"), 1)
          == "Speed limit 35" and signs.name(first + signs.CLASSES.index("speed_camera"), 1) == "Speed camera"
          and signs.name(first, 1) is None and signs.name(first + 999, 1) is None)

    street = cv2.cvtColor(cv2.imread(os.path.join(HERE, "assets", "bus.jpg")), cv2.COLOR_BGR2RGB)
    k = 960 / max(street.shape[:2])
    street = cv2.resize(street, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    detector, wrong, missed = signs.SignDetector(Det), [], []
    for key in WANT:
        view = street.copy()
        h, w = view.shape[:2]
        pic = cv2.imread(os.path.join(signs.FOLDER, key + ".png"), cv2.IMREAD_UNCHANGED)
        f = 46 / max(pic.shape[:2])
        pic = cv2.resize(pic, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32)
        ph, pw = pic.shape[:2]
        x, y = int(w * 0.62), int(h * 0.30)
        view[y + ph:y + ph + 90, x + pw // 2 - 2:x + pw // 2 + 2] = 120         # its pole
        a = pic[:, :, 3:] / 255
        view[y:y + ph, x:x + pw] = view[y:y + ph, x:x + pw] * (1 - a) + pic[:, :, 2::-1] * a * 0.9
        view = cv2.GaussianBlur(view, (3, 3), 0)
        got = None
        for _ in range(3 * detector.EVERY):
            if detector.due():
                for d in detector.add(view):
                    if abs((d.x1 + d.x2) / 2 * w - x - pw / 2) < 12 and abs((d.y1 + d.y2) / 2 * h - y - ph / 2) < 12:
                        got = signs.CLASSES[int(d.sign.argmax())]
        if got is None:
            missed.append(key)
        elif got != key:
            wrong.append((key, got))
    check(f"{len(WANT)} signs read in a street", len(missed) <= 2 and not wrong, f"missed {missed}, wrong {wrong}")
    print("ALL SIGN TESTS PASSED" if not failures else f"{failures} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
