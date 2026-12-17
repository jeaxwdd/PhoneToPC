"""Traffic signs of Turkey, Europe and the USA.

sign_find.onnx  finds any sign (tinylens/traffic-sign-light-detector-small, Apache-2.0); it looks at
                the whole picture, then at two enlarged parts of the road ahead, in turn.
sign_read.onnx  says which one it is (trained for this project with tools/sign_training on the open
                Panoramax sign photos).
signs/signs.json  the signs: "classes" in the order of sign_read.onnx, "names" in 20 languages. What
                travels to the phone is FIRST + the place in "classes".
"""
import json
import os

import cv2
import numpy as np

from plates import GPU, make_session
from tracking import SIGN

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "signs")
FIRST = SIGN                # class numbers on the wire: FIRST + index
IGNORED = 2                 # "none" (back of a sign, shop...) and "other" (direction signs...) come first

with open(os.path.join(FOLDER, "signs.json"), encoding="utf-8") as fh:
    _DATA = json.load(fh)
CLASSES, NAMES = _DATA["classes"], _DATA["names"]


def key(cls):
    """Wire class number -> "speed_50", or None."""
    i = cls - FIRST
    return CLASSES[i] if IGNORED <= i < len(CLASSES) else None


def name(cls, lang):
    """Wire class number -> "Hız sınırı 50" (lang: index in i18n.LANGS)."""
    k = key(cls)
    if k is None:
        return None
    k = k.removeprefix("us_")
    if k[6:].isdigit():
        return NAMES["speed"][lang].replace("#", k[6:])
    return NAMES[k][lang]


def icon(cls):
    k = key(cls)
    return k and os.path.join(FOLDER, k + ".png")


class SignDetector:
    EVERY = 2               # frames; three looks = the whole picture seen in all sizes
    MIN_CONF = 0.30
    SURE_NONE = 0.60        # clearly no road sign: no track for it
    MIN_PX = 9
    CUT = 0.60              # enlarged part: this share of the shorter side
    SIZE = 64               # what sign_read.onnx looks at
    PAD = 0.14              # the photos it learned from show a little around the sign

    def __init__(self, make_detection, provider="auto"):
        self.make_detection = make_detection
        self.finder = make_session(os.path.join(HERE, "sign_find.onnx"), provider)
        self.reader = make_session(os.path.join(HERE, "sign_read.onnx"), "cpu")       # < 1 ms each, leaves the GPU alone
        self.count = 0

    def due(self):
        self.count += 1
        return self.count % self.EVERY == 0

    def regions(self, w, h):
        side = int(min(w, h) * self.CUT)
        top = max(0, int(h * 0.5 - side * 0.62))
        return [(0, 0, w, h),
                (max(0, w // 2 - int(side * 0.95)), top, side, side),
                (min(w - side, w // 2 - int(side * 0.05)), top, side, side)]

    def find(self, rgb, region):
        """[(x1, y1, x2, y2, conf)] in pixels of the whole picture."""
        ox, oy, rw, rh = region
        part = rgb[oy:oy + rh, ox:ox + rw]
        x = cv2.resize(part, (640, 640), interpolation=cv2.INTER_AREA if rw > 640 else cv2.INTER_LINEAR)
        x = x.transpose(2, 0, 1)[None].astype(np.float32) / 255
        with GPU:
            scores, boxes = self.finder.run(None, {"pixel_values": x})
        conf = scores[0, :, 0]                      # column 1: traffic lights, YOLO does those
        keep = np.where(conf > self.MIN_CONF)[0]
        cx, cy, bw, bh = boxes[0, keep].T
        found = np.stack([(cx - bw / 2) * rw, (cy - bh / 2) * rh, bw * rw, bh * rh], 1)
        out = []
        for i in np.array(cv2.dnn.NMSBoxes(found.tolist(), conf[keep].tolist(), self.MIN_CONF, 0.5)).ravel().astype(int):
            x1, y1, bw, bh = found[i]
            if max(bw, bh) < self.MIN_PX:
                continue
            # Cut through by the enlarged part's own edge: another look sees it whole.
            if (ox and x1 < 2) or (oy and y1 < 2) or (ox + rw < rgb.shape[1] and x1 + bw > rw - 2) or (
                    oy + rh < rgb.shape[0] and y1 + bh > rh - 2):
                continue
            out.append((ox + x1, oy + y1, ox + x1 + bw, oy + y1 + bh, float(conf[keep][i])))
        return out

    def read(self, rgb, boxes):
        """One row of class probabilities per box."""
        crops = []
        h, w = rgb.shape[:2]
        for x1, y1, x2, y2, *_ in boxes:
            px, py = (x2 - x1) * self.PAD, (y2 - y1) * self.PAD
            # replicated border instead of a shifted crop at the picture's edge
            xs = np.clip(np.linspace(x1 - px, x2 + px, self.SIZE * 2), 0, w - 1).astype(np.float32)
            ys = np.clip(np.linspace(y1 - py, y2 + py, self.SIZE * 2), 0, h - 1).astype(np.float32)
            big = cv2.remap(rgb, *np.meshgrid(xs, ys), cv2.INTER_LINEAR)
            crops.append(cv2.resize(big, (self.SIZE, self.SIZE), interpolation=cv2.INTER_AREA))
        x = np.stack(crops).transpose(0, 3, 1, 2).astype(np.float32) / 255
        z = self.reader.run(None, {"x": x})[0]
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def add(self, rgb):
        """This frame's signs as detections of class SIGN, .sign = probabilities of CLASSES."""
        h, w = rgb.shape[:2]
        regions = self.regions(w, h)
        boxes = self.find(rgb, regions[self.count // self.EVERY % len(regions)])
        out = []
        for (x1, y1, x2, y2, conf), p in zip(boxes, self.read(rgb, boxes) if boxes else ()):
            if p[0] > self.SURE_NONE:
                continue
            d = self.make_detection(x1 / w, y1 / h, x2 / w, y2 / h, max(conf, 0.5), SIGN)
            d.sign = p
            out.append(d)
        return out
