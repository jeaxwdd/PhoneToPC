"""People analysis, only while the phone asks for it (its "Person" button): for everyone in the
picture the body's posture, the face's outline and what it does, the hands, what they hold, what
the person wears. Says nothing about who somebody is, how old they are or what they feel.

    pose.onnx   17 body points of everybody, every pass
    face.onnx, face_shapes.onnx, hand.onnx   the DETAILED biggest people, every pass
    items.onnx + the main COCO model         one person per pass, cut out of the full picture
(made by tools/export_people.py). Runs on its own thread and always takes the newest frame, so the
boxes never wait for it. The models are loaded at the first use.

One datagram per person (see pack), points relative to the person's box on that frame; the phone
draws them on the box it follows. Must stay in sync with PersonInfo.kt.

    py -3.12 people.py picture.jpg [out.jpg]      # shows what it finds
"""
import os
import struct
import threading
import time
import traceback
from collections import Counter, deque

import numpy as np

# ---- what can be said about a person; the index is the code on the wire --------------------
ITEMS = ("phone", "tablet", "laptop", "camera", "microphone", "remote", "book", "pen", "bottle", "cup", "food",
         "cutlery", "knife", "scissors", "umbrella", "bag", "backpack", "suitcase", "box", "flower", "ball",
         "racket", "toy", "guitar", "tool", "toothbrush",
         "glasses", "sunglasses", "hat", "helmet", "headphones", "tie", "scarf", "watch")
STATES = ("standing", "walking", "sitting", "crouching", "lying",
          "front", "back", "left", "right",
          "hands_up", "hand_up", "on_phone",
          "smiling", "mouth_open", "eyes_closed",
          "look_camera", "look_left", "look_right", "look_up", "look_down",
          "open_hand", "fist", "thumbs_up", "victory", "pointing")
COLORS = ("black", "white", "grey", "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "beige")
HELD, WORN, STATE, TOP, BOTTOM = 0, 64, 128, 192, 208          # tag = one of these + index

HEAD_ITEMS = {"glasses", "sunglasses", "hat", "helmet", "headphones"}
CARRIED = {"bag", "backpack", "suitcase"}
WORN_ITEMS = HEAD_ITEMS | CARRIED | {"tie", "scarf", "watch"}
SMALL_ITEMS = HEAD_ITEMS | {"tie", "watch", "pen", "cutlery", "toothbrush", "phone"}
COCO_ITEMS = {24: "backpack", 25: "umbrella", 26: "bag", 27: "tie", 28: "suitcase", 32: "ball", 38: "racket",
              39: "bottle", 40: "cup", 41: "cup", 42: "cutlery", 43: "knife", 44: "cutlery", 63: "laptop",
              65: "remote", 67: "phone", 73: "book", 76: "scissors", 77: "toy", 79: "toothbrush",
              **{i: "food" for i in (46, 47, 48, 49, 51, 52, 53, 54, 55)}}

NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = range(17)

# The face points that are sent, outline after outline (lengths and closed/open: PersonInfo.kt).
FACE_POINTS = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,     # face 36
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,   # lips 20
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,   # mouth 20
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,                 # eyes 16, 16
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276,  # brows 10, 10
    168, 6, 197, 195, 5, 4, 98, 97, 2, 326, 327,                                                 # nose 6, 5
    469, 470, 471, 472, 474, 475, 476, 477)                                                      # irises 4, 4
SHAPE_POINTS = (                                  # the 146 points face_shapes.onnx reads
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80,
    81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153,
    154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249,
    251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314,
    317, 318, 321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382,
    384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473,
    474, 475, 476, 477)
BLINK, LOOK_DOWN, LOOK_IN, LOOK_OUT, LOOK_UP, SMILE = (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (44, 45)
JAW_OPEN = 25

DETAILED = 3               # people whose face and hands are measured
SEEN = 0.35                # a body point below this confidence is not used
MIN_FACE_PX = 26           # narrower faces give no honest outline
MIN_EXPRESSION_PX = 50     # ... and need this much to tell smile, eyes and gaze
MIN_HAND_PX = 26
ITEM_CONF = 0.25           # low: a thing must also be seen twice, see describe
ITEMS_EVERY_S = 0.3        # things take up to 8 looks: not on every pass, the body must stay quick
BIG_CONF = 0.4             # ... what is not small must be clearer (hair is no backpack)
HISTORY = 9                # passes a state is voted over
FORGET_S = 2.0
PERSON_M, FOCAL = 1.7, 0.75
MARK = 0xFFFF              # box count of a person datagram: no real reply has it


class Person:
    """One analysed person; everything in pixels of the picture."""

    def __init__(self, track_id, box, body):
        self.id, self.box, self.body = track_id, box, body      # body: 17 x (x, y, confidence)
        self.face = None            # 478 x 2
        self.hands = []             # 21 x 2 each
        self.tags = []
        self.metres = 0.0


class Memory:
    """What is remembered of a tracked person between passes."""

    def __init__(self):
        self.states = deque(maxlen=HISTORY)
        self.colors = deque(maxlen=15)
        self.items = deque(maxlen=4)
        self.steps = deque()        # (time, ankles' distance / torso)
        self.items_at = 0.0
        self.seen = 0.0


# ------------------------------------------------------------------------------ geometry
def unit(v):
    n = float(np.hypot(*v))
    return (v / n, n) if n > 1e-6 else (np.array([0.0, -1.0]), 0.0)


class Crop:
    """A turned square cut-out: `up` of the picture points up in it."""

    def __init__(self, center, side, up, out):
        self.c, self.up, self.scale = np.asarray(center, float), np.asarray(up, float), out / max(side, 1e-3)
        self.right, self.half, self.out = np.array([-self.up[1], self.up[0]]), out / 2, out

    def cut(self, image):
        import cv2
        a = np.stack([self.right, -self.up]) * self.scale
        m = np.c_[a, self.half - a @ self.c]
        return cv2.warpAffine(image, m, (self.out, self.out), flags=cv2.INTER_LINEAR)

    def back(self, points):
        d = (np.asarray(points, float) - self.half) / self.scale
        return self.c + d[:, :1] * self.right - d[:, 1:2] * self.up


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def angle(a, b, c):
    """Degrees at b."""
    u, v = unit(a - b)[0], unit(c - b)[0]
    return float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))


# ------------------------------------------------------------------------------ meaning
def posture(k, sides=(0, 0)):
    """One of the first five STATES or None. k: 17 x (x, y, conf), sides: picture width, height."""
    ok = k[:, 2] > SEEN
    if not (ok[L_SH] or ok[R_SH]) or not (ok[L_HIP] or ok[R_HIP]):
        return None
    xy = k[:, :2]
    sh = xy[[i for i in (L_SH, R_SH) if ok[i]]].mean(0)
    hip = xy[[i for i in (L_HIP, R_HIP) if ok[i]]].mean(0)
    trunk, torso = unit(sh - hip)
    if torso < 8:
        return None
    if abs(trunk[0]) > 0.82:                       # more than 55 degrees off upright
        return "lying"
    bends, drops, shins = [], [], []
    for h, n, a in ((L_HIP, L_KN, L_AN), (R_HIP, R_KN, R_AN)):
        if ok[h] and ok[n]:
            drops.append((xy[n][1] - xy[h][1]) / torso)
            if ok[a]:
                bends.append(angle(xy[h], xy[n], xy[a]))
                shins.append((xy[a][1] - xy[h][1]) / torso)
    if not drops:
        return None
    if shins and max(shins) < 0.75 and min(bends) < 100:
        return "crouching"
    if max(drops) < 0.55 or (bends and max(bends) < 125):
        return "sitting"
    return "standing" if bends and min(drops) > 0.55 else None


def facing(k):
    ok = k[:, 2] > SEEN
    if not (ok[L_SH] and ok[R_SH]):
        return None
    l, r = k[L_SH, :2], k[R_SH, :2]
    width = l[0] - r[0]                            # > 0: we look at the chest
    hips = [k[i, :2] for i in (L_HIP, R_HIP) if ok[i]]
    torso = abs(np.mean(hips, 0)[1] - (l[1] + r[1]) / 2) if hips else 0.0
    if torso and abs(width) < 0.28 * torso:        # narrow: seen from the side
        if ok[NOSE]:
            ears = [k[i, 0] for i in (L_EAR, R_EAR) if ok[i]]
            turn = k[NOSE, 0] - (np.mean(ears) if ears else (l[0] + r[0]) / 2)
            return "left" if turn < 0 else "right"
        return None
    if width > 0 and ok[NOSE]:
        return "front"
    return "back" if width < 0 and not ok[NOSE] else None


def hand_gesture(h):
    """h: 21 x 2. Fingers are stretched when the tip is farther from the wrist than the middle joint."""
    far = lambda i, j: float(np.hypot(*(h[i] - h[j])))
    size = far(0, 9)
    up = [far(t, 0) > 1.18 * far(t - 2, 0) for t in (8, 12, 16, 20)]
    thumb = far(4, 17) > 1.15 * far(3, 17) and far(4, 5) > 0.45 * size
    if all(up):
        return "open_hand"
    if up == [True, True, False, False]:
        return "victory"
    if up == [True, False, False, False]:
        return "pointing"
    if not any(up):
        if thumb and h[4][1] < h[3][1] < h[2][1] and h[4][1] < h[:, 1].min() + 0.1 * size and \
                far(4, 5) > 0.6 * size:
            return "thumbs_up"
        return "fist"
    return None


def look(face, shapes):
    """Where the head and the eyes point, as seen in the picture."""
    s = lambda pair: float(min(shapes[pair[0]], shapes[pair[1]]))
    nose, a, b = face[1], face[234], face[454]
    side = float(np.hypot(*(nose - a)) / max(1e-3, np.hypot(*(nose - b))))
    if side < 0.45:
        return "look_left"
    if side > 2.2:
        return "look_right"
    if min(shapes[LOOK_OUT[0]], shapes[LOOK_IN[1]]) > 0.5:      # the person's own left = our right
        return "look_right"
    if min(shapes[LOOK_OUT[1]], shapes[LOOK_IN[0]]) > 0.5:
        return "look_left"
    if s(LOOK_UP) > 0.4:
        return "look_up"
    if s(LOOK_DOWN) > 0.6:
        return "look_down"
    return "look_camera" if 0.65 < side < 1.55 else None


def color_name(pixels):
    """Most common colour name of RGB pixels (n x 3), None when there is no clear one."""
    import cv2
    if len(pixels) < 30:
        return None
    h, s, v = cv2.cvtColor(pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV)[:, 0].astype(int).T
    name = np.select(
        [v < 50, (s < 38) & (v > 175), (s < 48) | ((s < 70) & (v < 85)),
         (h > 5) & (h < 28) & (s < 115) & (v > 140),
         (h < 18) & (v < 150) & (s > 60), (h < 8) | (h > 167), h < 20, h < 34, h < 86, h < 130, h < 150],
        [0, 1, 2, 11, 10, 3, 4, 5, 6, 7, 8], 9)
    index, n = Counter(name.tolist()).most_common(1)[0]
    return COLORS[index] if n > 0.38 * len(name) else None


def quad_pixels(image, corners):
    """Pixels inside a convex shape given by its corners."""
    import cv2
    h, w = image.shape[:2]
    pts = np.clip(np.round(corners), 0, [w - 1, h - 1]).astype(np.int32)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0) + 1
    if x1 - x0 < 5 or y1 - y0 < 5:
        return np.empty((0, 3), np.uint8)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts - [x0, y0]), 1)
    step = max(1, int(min(mask.shape) / 40))
    return image[y0:y1:step, x0:x1:step][mask[::step, ::step] > 0]


def clothes(image, k):
    ok, xy, out = k[:, 2] > 0.5, k[:, :2], []
    if ok[[L_SH, R_SH]].all():
        q = xy[[L_SH, R_SH, R_HIP, L_HIP]]
        if not ok[[L_HIP, R_HIP]].all():             # the picture ends above the hips
            q[2:] = q[1::-1] + [0, 0.8 * np.hypot(*(q[0] - q[1]))]
        mid = q.mean(0)
        name = color_name(quad_pixels(image, mid + (q - mid) * 0.62))
        if name:
            out.append(TOP + COLORS.index(name))
    legs = []
    for h, n in ((L_HIP, L_KN), (R_HIP, R_KN)):
        if ok[h] and ok[n]:
            along, length = unit(xy[n] - xy[h])
            side = np.array([-along[1], along[0]]) * length * 0.10
            a, b = xy[h] + along * length * 0.3, xy[h] + along * length * 0.9
            legs.append(quad_pixels(image, np.stack([a - side, a + side, b + side, b - side])))
    if legs:
        name = color_name(np.concatenate(legs))
        if name:
            out.append(BOTTOM + COLORS.index(name))
    return out


def hand_places(k, hands):
    """[(middle of the hand, length of the forearm)] for every hand that is seen."""
    out = []
    ok = k[:, 2] > SEEN
    shoulders = np.hypot(*(k[L_SH, :2] - k[R_SH, :2])) if ok[L_SH] and ok[R_SH] else 0.0
    torso = max([np.hypot(*(k[s, :2] - k[h, :2])) for s, h in ((L_SH, L_HIP), (R_SH, R_HIP)) if ok[s] and ok[h]],
                default=0.0)
    for e, w in ((L_EL, L_WR), (R_EL, R_WR)):
        if not ok[w]:
            continue
        along, arm = unit(k[w, :2] - k[e, :2]) if ok[e] else (np.array([0.0, 1.0]), 0.0)
        arm = max(arm, 0.45 * torso, 0.5 * shoulders)      # an arm stretched towards us looks short
        if arm > 4:
            out.append((k[w, :2] + along * arm * 0.35, arm, along))
    return out


def sort_items(found, person):
    """[(name, conf, box)] near a person -> (held names, worn names)."""
    k, (bx1, by1, bx2, by2) = person.body, person.box
    ok = k[:, 2] > SEEN
    places = hand_places(k, person.hands)
    head = [k[i, :2] for i in (NOSE, L_EYE, R_EYE, L_EAR, R_EAR) if ok[i]]
    span = max([np.hypot(*(k[L_SH, :2] - k[R_SH, :2])) if ok[L_SH] and ok[R_SH] else 0.0,
                0.13 * (by2 - by1)] + [1.5 * a[1] for a in places])
    neck = k[[L_SH, R_SH], :2].mean(0) if ok[L_SH] and ok[R_SH] else None
    held, worn, taken = {}, {}, []
    for name, conf, box in sorted(found, key=lambda f: -f[1]):
        if conf < BIG_CONF and name not in SMALL_ITEMS:
            continue
        if any(iou(box, t) > 0.45 for t in taken):         # one thing, two names: the surer one
            continue
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        size = max(box[2] - box[0], box[3] - box[1])
        gap = min([float(np.hypot(max(box[0] - p[0], 0, p[0] - box[2]), max(box[1] - p[1], 0, p[1] - box[3]))) / a
                   for p, a, _ in places], default=9.0)
        if name in HEAD_ITEMS:
            if head and np.hypot(*(np.mean(head, 0) - (cx, cy))) < 0.75 * span and size < 1.8 * span:
                worn[name] = max(conf, worn.get(name, 0))
                taken.append(box)
        elif name == "watch":
            if gap < 0.35 and size < 0.5 * span:
                worn[name] = max(conf, worn.get(name, 0))
        elif name in ("tie", "scarf"):
            if neck is not None and abs(cx - neck[0]) < 0.7 * span and box[1] < neck[1] + 0.6 * span < box[3] + span:
                worn[name] = max(conf, worn.get(name, 0))
        elif gap < 0.30 and size < 1.2 * (by2 - by1) and name != "backpack":
            held[name] = max(conf, held.get(name, 0))
            taken.append(box)
        elif name in CARRIED and bx1 < cx < bx2 and by1 < cy < by2:
            worn[name] = max(conf, worn.get(name, 0))
            taken.append(box)
    for a, b in (("glasses", "sunglasses"), ("hat", "helmet"), ("bag", "backpack")):   # one or the other
        if a in worn and b in worn:
            worn.pop(a if worn[b] >= worn[a] else b)
    return held, worn


# ------------------------------------------------------------------------------ wire
def pack(frame_id, seq, person):
    """[frame u32][seq u32][0xFFFF][track id u16][dm u16][n u8][n tags u8]
    [17 x (x, y, conf) u8][points u8: 0 or 147][frame, x y u8 each][hands u8]{[frame][21 x (x, y) u8]}
    Body points 0..255 = -0.25..1.25 of the person's box. A "frame" is 4 x i16: left, top, width,
    height in 1/10000 of the box; the points in it are 0..255 of that frame."""
    x1, y1, x2, y2 = person.box
    origin, size = np.array([x1, y1], float), np.array([max(1, x2 - x1), max(1, y2 - y1)], float)

    def cloud(points):
        rel = (points - origin) / size
        low = rel.min(0)
        span = np.maximum(rel.max(0) - low, 1e-4)
        frame = np.clip(np.round(np.r_[low, span] * 10000), -32768, 32767).astype(">i2").tobytes()
        return frame + np.round((rel - low) / span * 255).astype(np.uint8).tobytes()

    body = np.clip(((person.body[:, :2] - origin) / size + 0.25) / 1.5, 0, 1)
    body = np.round(np.c_[body, np.clip(person.body[:, 2:3], 0, 1)] * 255).astype(np.uint8).tobytes()
    tags = bytes(person.tags[:24])
    out = struct.pack(">IIHHHB", frame_id & 0xFFFFFFFF, seq & 0xFFFFFFFF, MARK, person.id & 0xFFFF,
                      min(65535, int(person.metres * 10)), len(tags)) + tags + body
    if person.face is None:
        out += b"\0"
    else:
        out += bytes([len(FACE_POINTS)]) + cloud(person.face[list(FACE_POINTS)])
    out += bytes([len(person.hands)])
    for hand in person.hands:
        out += cloud(hand)
    return out


# ------------------------------------------------------------------------------ worker
class PeopleAnalyzer(threading.Thread):
    def __init__(self, make_engine, coco="yolov8s.onnx"):
        """make_engine(onnx file, threshold) -> server.OnnxBackend"""
        super().__init__(name="people", daemon=True)
        self.make_engine, self.coco_file = make_engine, coco
        self.out = deque(maxlen=16)          # datagrams for the sender thread
        self.memory = {}
        self.seq = 0
        self.ms = 0.0
        self.items_at = 0.0
        self._ready = False
        self._job = None
        self._wake = threading.Event()

    @staticmethod
    def available():
        here = os.path.dirname(os.path.abspath(__file__))
        return all(os.path.exists(os.path.join(here, f)) for f in
                   ("pose.onnx", "items.onnx", "face.onnx", "face_shapes.onnx", "hand.onnx"))

    def submit(self, image, frame_id, people):
        """people: [(track id, (x1, y1, x2, y2) in 0..1)] on that frame."""
        self._job = (image, frame_id, people)
        self._wake.set()

    def clear(self):
        self._job = None
        self.out.clear()
        self.memory = {}

    def run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            job, self._job = self._job, None
            if job is None:
                continue
            try:
                t = time.perf_counter()
                found = self.analyse(job[0], job[2])
                self.ms = (time.perf_counter() - t) * 1000
                for person in found:
                    self.seq += 1
                    self.out.append(pack(job[1], self.seq, person))
            except Exception:
                print("[people] analysis error (stream continues):")
                traceback.print_exc(limit=3)
                time.sleep(0.5)

    def load(self):
        import onnxruntime as ort
        t = time.perf_counter()
        self.pose = self.make_engine("pose.onnx", 0.35)
        self.items = self.make_engine("items.onnx", ITEM_CONF)
        self.item_names = self.items.class_names()
        self.coco = self.make_engine(self.coco_file, ITEM_CONF)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.small = {}
        for f in ("face.onnx", "face_shapes.onnx", "hand.onnx"):
            s = ort.InferenceSession(f, sess_options=so, providers=["CPUExecutionProvider"])
            self.small[f] = (s, s.get_inputs()[0].name)
        self._ready = True
        print(f"[people] models loaded in {time.perf_counter() - t:.1f} s")

    def _small(self, name, x):
        s, node = self.small[name]
        return s.run(None, {node: x[None].astype(np.float32)})

    def analyse(self, image, people):
        """[Person] for the tracked people ([(id, box 0..1)]) of this RGB picture."""
        if not self._ready:
            self.load()
        h, w = image.shape[:2]
        image = np.ascontiguousarray(image)
        now = time.monotonic()
        memory = self.memory                 # clear() may put a new one in its place meanwhile
        boxes = [(i, (b[0] * w, b[1] * h, b[2] * w, b[3] * h)) for i, b in people]
        out = []
        pairs = sorted(((iou(box, p[0]), n, m) for n, (_, box) in enumerate(boxes)
                        for m, p in enumerate(bodies)), reverse=True) if (bodies := self.bodies(image)) else []
        used, done = set(), set()
        for score, n, m in pairs:
            if score < 0.4 or n in done or m in used:
                continue
            done.add(n)
            used.add(m)
            out.append(Person(boxes[n][0], boxes[n][1], bodies[m][1]))
        out.sort(key=lambda p: -(p.box[2] - p.box[0]) * (p.box[3] - p.box[1]))
        for p in out:
            mem = memory.setdefault(p.id, Memory())
            mem.seen = now
        detailed = out[:DETAILED]
        if detailed and now - self.items_at > ITEMS_EVERY_S:
            self.items_at = now
            p = min(detailed, key=lambda q: memory[q.id].items_at)
            mem = memory[p.id]
            mem.items_at = now
            mem.items.append(sort_items(self.things(image, p), p))
        for p in out:
            shapes = None
            if p in detailed:
                shapes = self.measure_face(image, p)
                self.measure_hands(image, p)
            self.describe(image, p, shapes, memory[p.id], now)
        for i in [i for i, m in memory.items() if now - m.seen > FORGET_S]:
            del memory[i]
        return out

    def bodies(self, image):
        """[(box, 17 x (x, y, conf))] in pixels."""
        import cv2
        e, (h, w) = self.pose, image.shape[:2]
        _, _, ox, oy, r = e._compute_output_map(w, h)
        raw = e._run(e._preprocess(image, False))
        raw = raw[:, raw[4] > 0.35].astype(np.float32)
        if not raw.shape[1]:
            return []
        cx, cy, bw, bh = (raw[0] - ox) / r, (raw[1] - oy) / r, raw[2] / r, raw[3] / r
        b = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
        out = []
        for j in np.ravel(cv2.dnn.NMSBoxes(np.stack([b[0], b[1], bw, bh], 1).tolist(), raw[4].tolist(), 0.35, 0.6)):
            k = raw[5:, j].reshape(17, 3).copy()
            k[:, :2] = (k[:, :2] - (ox, oy)) / r
            out.append((tuple(float(v) for v in b[:, j]), k))
        return out

    def things(self, image, p):
        """[(item name, conf, box in pixels)]: in the person's cut-out, then closer at head and hands."""
        k, (x1, y1, x2, y2) = p.body, p.box
        m = 0.12 * max(x2 - x1, y2 - y1)
        found = self.look_at(image, (x1 - m, y1 - m, x2 + m, y2 + m), True)
        head = k[:5, :2][k[:5, 2] > SEEN]
        if len(head):
            half = 0.8 * max(np.ptp(head[:, 0]) * 1.6, 0.16 * (y2 - y1))
            cx, cy = head.mean(0)
            found += self.look_at(image, (cx - half, cy - half, cx + half, cy + half), False)
        for (cx, cy), arm, _ in hand_places(k, ()):
            found += self.look_at(image, (cx - arm, cy - arm, cx + arm, cy + arm), True)
        return found

    def look_at(self, image, area, coco):
        h, w = image.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in (max(0, area[0]), max(0, area[1]), min(w, area[2]), min(h, area[3])))
        if min(x2 - x1, y2 - y1) < 24:
            return []
        part = np.ascontiguousarray(image[y1:y2, x1:x2])
        ph, pw = part.shape[:2]
        found = [(self.item_names[d.cls], d) for d in self.items.run(part)]
        if coco:
            found += [(COCO_ITEMS[d.cls], d) for d in self.coco.run(part) if d.cls in COCO_ITEMS]
        return [(n, float(d.conf), (x1 + d.x1 * pw, y1 + d.y1 * ph, x1 + d.x2 * pw, y1 + d.y2 * ph)) for n, d in found]

    def measure_face(self, image, p):
        """Sets p.face, returns the 52 face shapes if the face is big enough for them."""
        k = p.body
        ok = k[:, 2] > 0.5
        if not (ok[NOSE] and (ok[L_EYE] or ok[R_EYE])):
            return None
        nose = k[NOSE, :2].astype(float)
        eyes = k[L_EYE, :2] - k[R_EYE, :2]
        side = max([2.6 * np.hypot(*(k[i, :2] - nose)) for i in (L_EAR, R_EAR) if ok[i]] +
                   [4.2 * np.hypot(*eyes) if ok[L_EYE] and ok[R_EYE] else 0.0])
        r, dist = unit(eyes)
        up = np.array([r[1], -r[0]]) if dist > 0.16 * side and r[0] > 0.3 else np.array([0.0, -1.0])
        for _ in range(2):                                   # the second cut-out fits the found face
            if side < 1.5 * MIN_FACE_PX:
                return None
            crop = Crop(nose, side, up, 256)
            points, sure = self._small("face.onnx", crop.cut(image) / 255.0)[:2]
            if float(sure.ravel()[0]) < 0.5:
                return None
            face = crop.back(points.reshape(478, 3)[:, :2])
            low, high = face.min(0), face.max(0)
            nose, side = (low + high) / 2, 1.5 * float((high - low).max())
            r, _ = unit(face[263] - face[33])
            up = np.array([r[1], -r[0]])
        p.face = face
        if (high - low).max() < MIN_EXPRESSION_PX:
            return None
        return self._small("face_shapes.onnx", face[list(SHAPE_POINTS)])[0].ravel()

    def measure_hands(self, image, p):
        for middle, arm, along in hand_places(p.body, ()):
            center, side, up = middle, 1.5 * arm, along
            for _ in range(2):
                if side < 1.6 * MIN_HAND_PX:
                    break
                crop = Crop(center, side, up, 224)
                points, sure = self._small("hand.onnx", crop.cut(image) / 255.0)[:2]
                if float(sure.ravel()[0]) < 0.6:
                    break
                hand = crop.back(points.reshape(21, 3)[:, :2])
                low, high = hand.min(0), hand.max(0)
                center, side = (low + high) / 2, 1.9 * float((high - low).max())
                up = unit(hand[9] - hand[0])[0]
            else:
                # It must be THIS hand, not the other one or a face.
                if np.hypot(*(center - middle)) < 0.8 * arm and (high - low).max() < 1.5 * arm and \
                        all(np.hypot(*(hand.mean(0) - o.mean(0))) > 0.3 * arm for o in p.hands):
                    p.hands.append(hand)

    def describe(self, image, p, shapes, mem, now):
        """Fills p.tags: what is true now, voted over the last passes."""
        k, ok = p.body, p.body[:, 2] > SEEN
        states = [posture(k), facing(k)]
        wrists = [i for i in (L_WR, R_WR) if ok[i]]
        if ok[NOSE] and (ok[L_SH] or ok[R_SH]) and states[0] != "lying":
            high = sum(k[i, 1] < k[NOSE, 1] - 0.1 * abs(k[NOSE, 1] - k[L_SH if ok[L_SH] else R_SH, 1]) for i in wrists)
            states.append({1: "hand_up", 2: "hands_up"}.get(high))
        votes = Counter(n for held, _ in mem.items for n in held)
        sure = {n for held, _ in mem.items for n, c in held.items() if c > 0.6}
        held = [n for n, c in votes.most_common() if c >= 2 or n in sure]
        if "phone" in held and any(ok[e] and ok[w] and np.hypot(*(k[e, :2] - k[w, :2])) <
                                   0.35 * abs(p.box[2] - p.box[0]) and k[w, 1] < k[s, 1]
                                   for e, w, s in ((L_EAR, L_WR, L_SH), (R_EAR, R_WR, R_SH))):
            states.append("on_phone")
        if shapes is not None:
            if min(shapes[SMILE[0]], shapes[SMILE[1]]) > 0.4:
                states.append("smiling")
            if shapes[JAW_OPEN] > 0.35:
                states.append("mouth_open")
            if min(shapes[BLINK[0]], shapes[BLINK[1]]) > 0.55:
                states.append("eyes_closed")
            else:
                states.append(look(p.face, shapes))
        if not held:
            states += [hand_gesture(h) for h in p.hands if np.ptp(h, axis=0).max() > 1.3 * MIN_HAND_PX]

        # Walking: the feet pass each other again and again.
        torso = np.hypot(*(k[[L_SH, R_SH], :2].mean(0) - k[[L_HIP, R_HIP], :2].mean(0)))
        if ok[[L_SH, R_SH, L_HIP, R_HIP, L_AN, R_AN]].all() and torso > 8:
            mem.steps.append((now, (k[L_AN, :2] - k[R_AN, :2]) / torso))
        while mem.steps and now - mem.steps[0][0] > 1.4:
            mem.steps.popleft()
        if states[0] == "standing" and len(mem.steps) > 5:
            swing = np.ptp(np.array([s for _, s in mem.steps]), axis=0)
            if swing[0] > 0.45 or swing[1] > 0.22:
                states[0] = "walking"

        mem.states.append({s for s in states if s})
        mem.colors.append(clothes(image, k))
        seen = Counter(s for past in mem.states for s in past)
        need = 0.45 * len(mem.states)
        tags = [HELD + ITEMS.index(n) for n in held[:4]]
        for group in (STATES[:5], STATES[5:9], STATES[9:11], STATES[11:12], STATES[12:13], STATES[13:14],
                      STATES[14:20], STATES[20:]):                     # at most one of each group
            best = max(group, key=lambda s: seen[s])
            if seen[best] > need:
                tags.append(STATE + STATES.index(best))
        worn = Counter(n for _, w in mem.items for n in w)
        sure = {n for _, w in mem.items for n, c in w.items() if c > 0.6}
        worn = [n for n, c in worn.most_common() if c >= 2 or n in sure]
        # What is seen of somebody's back behind a backpack is the backpack.
        for base in (BOTTOM,) if "backpack" in worn and STATE + STATES.index("back") in tags else (TOP, BOTTOM):
            c = Counter(t for past in mem.colors for t in past if base <= t < base + 16).most_common(1)
            if c and c[0][1] > 0.4 * len(mem.colors):
                tags.append(c[0][0])
        tags += [WORN + ITEMS.index(n) for n in worn]
        p.tags = tags

        # Distance from the body's height; ponytail: 1.7 m for everybody, +-15 %, only when all of it is seen.
        feet = [k[i, 1] for i in (L_AN, R_AN) if ok[i]]
        if feet and ok[NOSE] and tags and any(t - STATE in (0, 1) for t in tags):
            tall = (max(feet) - k[NOSE, 1]) / 0.87          # nose to ankle
            if tall > 10:
                p.metres = FOCAL * PERSON_M * max(image.shape[:2]) / tall


def tag_name(t):
    if t >= BOTTOM:
        return "bottom:" + COLORS[t - BOTTOM]
    if t >= TOP:
        return "top:" + COLORS[t - TOP]
    if t >= STATE:
        return STATES[t - STATE]
    return ("wears:" if t >= WORN else "holds:") + ITEMS[t % 64]


BONES = ((L_SH, R_SH), (L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR), (L_SH, L_HIP), (R_SH, R_HIP),
         (L_HIP, R_HIP), (L_HIP, L_KN), (L_KN, L_AN), (R_HIP, R_KN), (R_KN, R_AN))


if __name__ == "__main__":
    import argparse
    import sys

    import cv2

    from server import make_analyzer
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    a = make_analyzer(argparse.Namespace(provider="auto", nms_iou=0.45, letterbox=True, half=None, device="0"))
    picture = cv2.imread(sys.argv[1])
    rgb = picture[:, :, ::-1]
    a.load()
    hh, ww = rgb.shape[:2]
    ids = [(n, (b[0] / ww, b[1] / hh, b[2] / ww, b[3] / hh)) for n, (b, _) in enumerate(a.bodies(rgb))]
    for _ in range(8):
        a.items_at = 0.0
        t0 = time.perf_counter()
        found_people = a.analyse(rgb, ids)
        took = (time.perf_counter() - t0) * 1000
    for q in found_people:
        print(q.id, f"{q.metres:.1f} m", [tag_name(t) for t in q.tags], "face" if q.face is not None else "",
              len(q.hands), "hands,", len(pack(1, 1, q)), "bytes")
        for a1, b1 in BONES:
            if q.body[a1, 2] > SEEN and q.body[b1, 2] > SEEN:
                cv2.line(picture, tuple(q.body[a1, :2].astype(int)), tuple(q.body[b1, :2].astype(int)), (160, 220, 60), 2)
        for x, y in (q.face[list(FACE_POINTS)] if q.face is not None else ()):
            cv2.circle(picture, (int(x), int(y)), 1, (255, 255, 0), -1)
        for hand_points in q.hands:
            for x, y in hand_points:
                cv2.circle(picture, (int(x), int(y)), 2, (0, 170, 255), -1)
        cv2.putText(picture, str(q.id), (int(q.box[0]), int(q.box[1]) + 20), 0, 0.8, (0, 0, 255), 2)
    print(f"{took:.0f} ms per pass")
    if len(sys.argv) > 2:
        cv2.imwrite(sys.argv[2], picture)
