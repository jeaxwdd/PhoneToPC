"""Our own speed from the picture, for when the phone has no GPS.

The lane ahead is drawn as seen from above (every row = 10 cm of road). Between two frames
that view only slides towards us, and how far it slid is the way we drove. One pair of
frames shows little on plain asphalt, so the matches of about a second are added up.

Standing patterns (a lane line along the road, the bonnet, reflections) look the same slid
forwards and backwards; the road moves one way only. Subtracting the backward match
from the forward one therefore leaves just the motion.

Needed: where the horizon is. The vehicles tell: one of known size stands at a known
distance, and its wheels are that much below the horizon (see horizon_from).

    py -3.12 road.py      # self-check on a drawn road
"""

import math
from collections import deque

import cv2
import numpy as np

FOCAL = 0.75                # focal length / longer side of the picture (as in tracking.py)
CAMERA_M = 1.25             # height of a phone on the windscreen. Speeds scale with it.
STEP = 0.1                  # m per row
NEAR, FAR = 5.5, 19.5       # m of road used
HALF_LANE = 3.5
ROWS, COLS = int(round((FAR - NEAR) / STEP)), 44
LAG = 0.10                  # s between the compared frames: enough shift even when slow
MEMORY = 1.2                # s of matches added up
SPEEDS = np.arange(0.0, 60.0, 0.25)     # m/s
MIN_PEAK = 0.06             # share of the match that must agree on one speed
HOLD = 6.0                  # s the last speed stays while the road shows nothing
STILL_PX = 0.12             # the whole street moves less than this per frame: we stand


def horizon_from(cy_bottom, gap_m):
    """Horizon height (longer sides from the top) told by one vehicle."""
    return cy_bottom - FOCAL * CAMERA_M / gap_m


class RoadSpeed:
    def __init__(self):
        self.z = FAR - (np.arange(ROWS) + 0.5) * STEP
        self.x = ((np.arange(COLS) + 0.5) / COLS * 2 - 1) * HALF_LANE
        self.window = np.sqrt(np.hanning(ROWS + 2)[1:-1, None]).astype(np.float32)
        self.horizon = None
        self.reset()

    def reset(self):
        self.seen = deque(maxlen=12)        # (time, spectrum, energy)
        self.mean = None
        self.match = np.zeros(len(SPEEDS))
        self.weight = 0.0
        self.speed, self.speed_t = None, 0.0
        self.drawn = None                   # horizon the maps were made for

    def _maps(self, w, h):
        if self.drawn is None or abs(self.drawn[0] - self.horizon) > 0.004 or self.drawn[1:3] != (w, h):
            side = max(w, h)
            y = np.repeat(((self.horizon + FOCAL * CAMERA_M / self.z) * side)[:, None], COLS, 1)
            x = w / 2 + FOCAL * self.x[None, :] / self.z[:, None] * side
            self.drawn = (self.horizon, w, h, x.astype(np.float32), y.astype(np.float32))
            self.seen.clear()
            self.mean = None
        return self.drawn[3:]

    def step(self, gray, t, boxes, horizons, still):
        """gray: the frame taken at t (s); boxes: [(x1, y1, x2, y2)] in pixels, left out of the
        road; horizons: what the vehicles on it say. Returns our speed in m/s or None."""
        h, w = gray.shape
        for y in horizons:
            if 0.1 < y * max(w, h) / h < 0.8:
                self.horizon = y if self.horizon is None else self.horizon + (y - self.horizon) * 0.03
        if still:
            self.match *= 0.8
            self.speed, self.speed_t = 0.0, t
        if self.horizon is None:
            return self.speed if t - self.speed_t < HOLD else None
        mx, my = self._maps(w, h)
        top = cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        top = np.log(top + 4.0)
        top -= cv2.GaussianBlur(top, (0, 0), 8)
        self.mean = top if self.mean is None else self.mean + (top - self.mean) * 0.07
        d = np.clip(top - self.mean, -0.15, 0.15) * self.window
        for x1, y1, x2, y2 in boxes:
            d[(mx > x1) & (mx < x2) & (my > y1) & (my < y2 + 0.1 * (y2 - y1))] = 0.0
        spectrum, energy = np.fft.rfft(d, 2 * ROWS, axis=0), float((d * d).sum())
        old = min(self.seen, key=lambda s: abs(t - s[0] - LAG), default=None)
        if old is not None and 0.5 * LAG < t - old[0] < 2 * LAG:
            c = np.fft.irfft((spectrum * np.conj(old[1])).sum(1), 2 * ROWS)
            c = (c[:ROWS // 2] - np.r_[c[0], c[:-(ROWS // 2):-1]]) / (math.sqrt(energy * old[2]) + 1e-6)
            keep = math.exp(-(t - self.seen[-1][0]) / MEMORY)
            self.match = self.match * keep + np.interp(SPEEDS * (t - old[0]) / STEP, np.arange(ROWS // 2), c, right=0.0)
            self.weight = self.weight * keep + 1.0
            if not still and self.weight > 8:
                i = int(np.argmax(self.match))
                if self.match[i] / self.weight > MIN_PEAK and 0 < i < len(SPEEDS) - 1:
                    fresh = self.speed is None or t - self.speed_t > HOLD
                    self.speed = SPEEDS[i] if fresh else self.speed + (SPEEDS[i] - self.speed) * 0.15
                    self.speed_t = t
        self.seen.append((t, spectrum, energy))
        return self.speed if self.speed is not None and t - self.speed_t < HOLD else None


if __name__ == "__main__":
    # A road with random spots, a solid line and a lamp-post shadow that moves with us.
    rnd = np.random.default_rng(2)
    W, H, Y0 = 720, 405, 0.27
    road = cv2.GaussianBlur(rnd.normal(0, 1, (6000, 80)).astype(np.float32), (0, 0), 1.2) * 25 + 100
    road[:, 22:24] = 220
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    below = yy / W - Y0
    dist = np.where(below > 0.01, FOCAL * CAMERA_M / np.maximum(below, 0.01), 1e4).astype(np.float32)
    side = (xx / W - 0.5) * dist / FOCAL
    for v in (3.0, 14.0, 33.0):
        est = RoadSpeed()
        for i in range(90):
            z = v * i / 28
            f = cv2.remap(road, side * 10 + 40, (dist + z) * 10, cv2.INTER_LINEAR, borderValue=120)
            f = np.clip(f + rnd.normal(0, 4, f.shape), 0, 255).astype(np.uint8)
            got = est.step(f, i / 28, [], [Y0], False)
        assert got is not None and abs(got - v) < 0.05 * v + 0.5, (v, got)
    for i in range(90, 100):
        got = est.step(f, i / 28, [], [Y0], True)
    assert got == 0.0
    print("ROAD SPEED PASS")
