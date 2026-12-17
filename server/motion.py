"""Measured motion between two frames (optical flow), per object and for the scene.

Boxes used to be moved by a velocity derived from the detector's own jittery boxes,
so they slid around on the cars. Here the car's own pixels are followed instead, and
compared with the street around it: a parked car moves exactly like the road next to
it, whatever the camera does.
"""

import math

import cv2
import numpy as np

from road import STILL_PX, RoadSpeed

WIDTH = 720                 # analysis size (longer side): far cars are ~20 px wide here
OBJ_POINTS = 24             # per object
MIN_POINTS = 5
DARK = 70                   # mean grey level below which the picture is a night picture
NIGHT_MIN = 20               # px: at night the noise outweighs anything smaller: no verdict
MAX_GAP = 0.35              # s: older frames are not comparable
LK = dict(winSize=(15, 15), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03))


class SceneMotion:
    def __init__(self):
        self.clahe = cv2.createCLAHE(3.0, (8, 8))
        self.prev = None
        self.prev_t = 0.0
        self.road = RoadSpeed()
        self.own_speed = None       # m/s we drive, seen on the road; None = not known

    def step(self, rgb, boxes, t, horizons=()):
        """boxes: [(id, x1, y1, x2, y2)] (0..1) where the objects were on the previous
        frame. Returns {id: (dx, dy, scale, rel)}: displacement in frame units, size
        ratio, and rel = (x, y, zoom): motion against the surrounding street in frame
        widths and how much the whole picture grew (the camera itself drives)
        (None when the street there shows nothing to compare with)."""
        h, w = rgb.shape[:2]
        W, H = [max(8, int(round(n * WIDTH / max(w, h)))) for n in (w, h)]
        small = cv2.resize(np.ascontiguousarray(rgb), (W, H), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        dark = gray.mean() < DARK
        plain = gray
        if dark:              # night: lift the faint asphalt and dark bodies
            gray = self.clahe.apply(cv2.GaussianBlur(gray, (5, 5), 0))
        prev, gap = self.prev, t - self.prev_t
        self.prev, self.prev_t = gray, t
        if prev is None or prev.shape != gray.shape or not 0.0 < gap < MAX_GAP:
            self.road.reset()
            self.own_speed = None
            return {}

        size = np.float32([W, H, W, H])
        px = [(b[0], np.float32(b[1:5]) * size) for b in boxes]
        street = np.full((H, W), 255, np.uint8)
        for _id, (x1, y1, x2, y2) in px:
            mx, my = (x2 - x1) * 0.06 + 2, (y2 - y1) * 0.06 + 2
            street[max(0, int(y1 - my)):max(0, int(y2 + my)), max(0, int(x1 - mx)):max(0, int(x2 + mx))] = 0
        # The street as a whole is searched at half size: a quarter of the work, same answer.
        half = (W // 2, H // 2)
        p = cv2.goodFeaturesToTrack(cv2.resize(prev, half, interpolation=cv2.INTER_AREA), 220, 0.006, 5,
                                    mask=cv2.resize(street, half, interpolation=cv2.INTER_NEAREST), blockSize=3)
        groups = [None if p is None else p * 2 + 0.5]
        for _id, (x1, y1, x2, y2) in px:
            mx, my = (x2 - x1) * 0.08, (y2 - y1) * 0.08     # box corners show the background
            a, b = max(0, int(x1 + mx)), max(0, int(y1 + my))
            roi = prev[b:max(b, int(y2 - my)), a:max(a, int(x2 - mx))]
            p = None
            if min(roi.shape) >= 6:
                p = cv2.goodFeaturesToTrack(roi, OBJ_POINTS, 0.02, max(2, min(roi.shape) // 8), blockSize=3)
                if p is not None:
                    p = p + np.float32([a, b])
            groups.append(p)
            # the street at its wheels: asphalt is faint, so it needs its own search
            gx1, gx2 = max(0, int(x1 - (x2 - x1) * 0.8)), max(0, int(x2 + (x2 - x1) * 0.8))
            gy1, gy2 = max(0, int(y2 - (y2 - y1) * 0.35)), max(0, int(y2 + (y2 - y1) * 0.35) + 2)
            roi, p = prev[gy1:gy2, gx1:gx2], None
            if min(roi.shape) >= 6:
                p = cv2.goodFeaturesToTrack(roi, OBJ_POINTS, 0.02, max(2, min(roi.shape) // 8),
                                            mask=street[gy1:gy2, gx1:gx2], blockSize=3)
                if p is not None:
                    p = p + np.float32([gx1, gy1])
            groups.append(p)
        groups = [np.empty((0, 1, 2), np.float32) if g is None else g.astype(np.float32) for g in groups]
        pts = np.concatenate(groups)
        if not len(pts):
            return {}
        new, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **LK)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, new, None, **LK)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(back - pts).max(axis=(1, 2)) < 0.8)
        pts, new = pts[:, 0], new[:, 0]
        move = new - pts

        n0 = len(groups[0])
        sp, sm = pts[:n0][good[:n0]], move[:n0][good[:n0]]
        cam = None
        still = len(sm) >= 12 and float(np.percentile(np.abs(sm).max(axis=1), 75)) < STILL_PX
        self.own_speed = self.road.step(plain, t, [b for _id, b in px], horizons, still)
        if len(sp) >= 12:
            cam, inl = cv2.estimateAffinePartial2D(sp, sp + sm, ransacReprojThreshold=1.2)
            if cam is not None and inl.mean() < 0.35:
                cam = None

        out = {}
        at = n0
        for (oid, (x1, y1, x2, y2)), g in zip(px, zip(groups[1::2], groups[2::2])):
            sel = slice(at, at + len(g[0]))
            road = slice(sel.stop, sel.stop + len(g[1]))
            at = road.stop
            p, m = pts[sel][good[sel]], move[sel][good[sel]]
            c = np.float32([(x1 + x2) / 2, (y1 + y2) / 2])
            cam_c = None if cam is None else cam[:, :2] @ c + cam[:, 2] - c
            if len(p) >= MIN_POINTS:
                med = np.median(m, axis=0)
                keep = np.abs(m - med).max(axis=1) < 1.5 + 0.05 * (x2 - x1)
                p, m = p[keep], m[keep]
            if len(p) < MIN_POINTS:
                if cam_c is not None:       # no texture on the object: at least follow the camera
                    out[oid] = (float(cam_c[0] / W), float(cam_c[1] / H), 1.0, None)
                continue
            d, scale = np.median(m, axis=0), 1.0
            spread = p - p.mean(axis=0)
            var = float((spread ** 2).sum())
            if var > 40.0:                  # growth of the point cloud = growth of the object
                s = 1.0 + float((spread * (m - m.mean(axis=0))).sum()) / var
                scale = min(1.15, max(0.87, s))
                d = np.median(m - (scale - 1.0) * (p - c), axis=0)

            rel = None
            if cam_c is not None and not (dark and x2 - x1 < NIGHT_MIN):
                # The street right at the wheels is at the same distance. A parked object
                # moves and grows together with it, so carry the object's own motion and
                # growth out to each street point and compare there (parallax included).
                rp, rm = pts[road][good[road]], move[road][good[road]]
                if len(rp) >= 4:
                    off = np.median(d + (scale - 1.0) * (rp - c) - rm, axis=0)
                else:
                    off = d - cam_c
                rel = (float(off[0] / W), float(off[1] / W),
                       math.log(max(1e-3, math.hypot(cam[0, 0], cam[1, 0]))))
            out[oid] = (float(d[0] / W), float(d[1] / H), scale, rel)
        return out
