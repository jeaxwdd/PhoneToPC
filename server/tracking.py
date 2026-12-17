#!/usr/bin/env python3
"""
PhoneToPC - velocity-aware detection tracker.

Purpose
-------
YOLO runs once per received frame (~25-60 Hz depending on the PC). The phone
draws boxes at its own display rate (60 Hz). To make boxes look attached to the
vehicles instead of "teleporting" every inference, the server converts raw
detections into *tracks* that carry a velocity, then streams predicted boxes at a
fixed 60 Hz. Every prediction is a normalised box, exactly the same format as an
inference result, so the protocol does not change.

Model per track (axis aligned, constant velocity)
------------------------------------------------
    cx(t) = px + vx * (t - t_seen)
    cy(t) = py + vy * (t - t_seen)
    w(t), h(t) = low-passed width and height (not extrapolated)

One object -> one box
---------------------
* Duplicate detections on the same pixels (person over bicycle, bus that is also
a truck) are merged before tracking - see `deduplicate_detections`.
* A new track is only streamed after it has been confirmed on two consecutive
  detection frames. A single weak detection (conf 0.36 on a shadow) can therefore
  never put a second box on a real object.
* The snapshot step removes overlapping boxes as a final guard.

Everything here is pure Python + math: no numpy, no Android types. It runs at the
prediction rate (60-120 Hz) on a handful of objects, so it must stay cheap.
"""

import math
import threading
import time
from collections import Counter

from road import horizon_from

# time.monotonic() ticks every 15.6 ms on Windows: a 120 Hz snapshot would then
# see the same "now" two or three times in a row (boxes move in steps) and two
# measurements could look 0 ms apart (velocity x15). perf_counter is sub-us.
now_s = time.perf_counter

# Tuning constants (all times in seconds, distances in normalised frame units).
# alpha-beta filter gains (per measurement). alpha corrects the position towards
# the detection, beta corrects the velocity by the prediction error. A moving
# object follows closely; a still one is filtered hard (no jitter).
FOLLOW_MOVING = 0.55       # alpha, moving object
FOLLOW_STILL = 0.18        # alpha, still object
BETA_MOVING = 0.22         # beta, moving object
BETA_STILL = 0.04          # beta, still object
FOLLOW_SIZE = 0.20         # width/height blend per measurement (slower = no pulsing)
MAX_EXTRAPOLATION = 0.30   # never predict further than 300 ms ahead
STILL_SPEED = 0.06         # box-widths/s below which an object is "still"
MATCH_IOU = 0.20           # minimum IoU to reuse a track
MATCH_DISTANCE = 0.22      # ... or maximum centre distance (normalised)
# ---- what is drawn -------------------------------------------------------
# A track is drawn when its confidence is at least MIN_STREAM_CONFIDENCE. That is
# the whole ghost guard: a one-frame shadow/reflection/blur lands at ~0.36, below
# the threshold, so it can never add a second box on a real object. The moment an
# object IS detected above it, it is drawn - on the very first frame it appears.
# (The old rule required two hits for every track: every real object showed up one
# inference late and vanished entirely whenever the next frame missed it.)
MIN_STREAM_CONFIDENCE = 0.30
# Kept for the record only: a track measured once is now judged by confidence
# alone, so this never hides a detection that passed the threshold above.
TENTATIVE_HITS = 2
CONFIRM_CONF = MIN_STREAM_CONFIDENCE
TRACK_TTL = 0.45           # seconds without a hit before a track is dropped
PAIRED_DISTANCE = 0.11     # two tracks closer than this are flagged as a pair
MAX_TRACKS = 48            # hard cap: keeps the reply inside one datagram

# A class flicker on the SAME object (car<->truck<->bus) must not end the track:
# the box would blink out and come back as a new id, which reads as a stutter and
# inflates the object count. Only a near-identical predicted box may switch, and
# only for a class seen consistently.
CLASS_SWITCH_IOU = 0.50
CLASS_SWITCH_HITS = 3

# A box covering more than this share of the frame AREA is a detector merge, not
# an object. (Per side 0.60 used to hide a bus or a close car filling the view.)
MAX_BOX_AREA = 0.80

# Classes streamed to the phone: people, vehicles and animals (COCO ids).
PERSON_CLASSES = {0}
VEHICLE_CLASSES = {1, 2, 3, 5, 7}            # bicycle, car, motorcycle, bus, truck
ANIMAL_CLASSES = set(range(14, 24))          # bird, cat, dog, horse, sheep, cow,
                                             # elephant, bear, zebra, giraffe
AIRPLANE, HELICOPTER = 4, 80                 # 80: our own number, COCO knows no helicopter
HELI_SURE = 2.0                              # added-up confidence that settles the name
AIRCRAFT = {AIRPLANE, HELICOPTER}            # one class in here, told apart on the way out
TRAFFIC_LIGHT = 9
SIGN = 100                                   # any traffic sign; leaves as SIGN + its place in signs.CLASSES
SMALL = {TRAFFIC_LIGHT, SIGN}
LIGHT_MATCH_DISTANCE = 0.05                  # lights hang side by side: never swap them
LIGHT_HOLD = 0.8                             # s a colour survives unreadable frames (LED
                                             # flicker, blinking lamp) before it is unknown
SIGN_KEEP = 0.85                             # share of the old readings kept per new one
SIGN_SURE = 0.55                             # share of the votes a sign needs to be shown
SIGN_READS = 1.6                             # ... and this many sure readings added up
PLATE_VEHICLES = {2, 3, 5, 7}                # vehicles that carry a licence plate
PLATE_READS_KEPT = 12                        # OCR readings voted per track

# Measured motion (motion.py). The box follows the object's pixels; detections only
# correct the drift, so their jitter hardly reaches the screen.
FLOW_CORRECT = 0.25          # share of the detection error corrected per frame
FLOW_FAR = 0.5              # ... when the box is clearly off (> 15 % of its size)
FLOW_MATCH_IOU = 0.35        # a detection must fit a followed box at least this well
FLOW_VELOCITY = 0.5          # smoothing of the streamed velocity
MOTION_UNKNOWN, STOPPED, MOVING = 0, 1, 2
MOTION_WINDOW = 0.6          # s over which the motion against the street is added up
MOVING_AT = 0.08             # ... in box widths: above = moving, below = stopped,
APPROACH_WINDOW = 1.5        # s over which the box's growth is judged, only while the camera
NOISE = 0.003                # frame widths the measurement may wander in that time
STOP_AFTER = 1.0             # s without motion before "moving" turns into "stopped"
APPROACH_AT = 0.12           # itself stands (its own growth below CAMERA_STILL)
CAMERA_STILL = 0.012
STOPPED_AT = 0.04            # in between = keep the last answer

# Warning for the vehicle ahead. One camera knows no speed, but a box that grows by x %
# per second is reached in 100/x seconds, whoever brakes and whatever the lens.
TOO_CLOSE, CLOSING = 1, 2
CLOSING_S = 2.5             # s until contact: warn
CLOSING_NEAR_S = 4.0        # ... already when the gap is below CLOSING_NEAR_M
CLOSING_NEAR_M = 12.0
CLOSE_M = 5.5               # m: too close at any speed (ends at CLOSE_END_M)
CLOSE_END_M = 7.0
DANGER_WINDOW = 0.6         # s over which the growth is measured
DANGER_HOLD = 1.0           # s a warning stays after its last proof
DANGER_FRAMES = 3           # in a row before the first warning
DANGER_MIN_W = 0.03         # of the longer side: smaller boxes wobble too much (~45 m)
# ponytail: distances assume a usual main camera (26 mm) and usual vehicle sizes, about
# +-25 %. Calibrate FOCAL per phone if metres ever matter; the time to contact needs neither.
FOCAL = 0.75                # focal length / longer side of the picture
SIZE_M = {2: (1.8, 1.5), 3: (0.8, 1.2), 5: (2.5, 3.0), 7: (2.3, 2.6)}     # width, height in m
# People and animals right in front. Their width changes with every step and turn, so the
# distance comes from the height. ponytail: one height per kind, a child reads 1.4 x too far.
LIVING_M = {0: 1.7, 15: 0.3, 16: 0.6, 17: 1.6, 18: 0.8, 19: 1.4, 20: 3.0, 21: 1.3, 22: 1.4, 23: 4.5}
PATH_M = 1.4                # m left or right of the camera's middle that our car sweeps
LIVING_S = 2.0              # s of driving ahead that must be free
LIVING_NEAR_M = 6.0         # ... at least this far, even when standing
LIVING_M_UNKNOWN = 15.0     # own speed unknown
LIVING_FAR_M = 40.0         # farther away the side distance is too rough

# Coasting (no measurement on this detection frame): the velocity and the
# confidence fade instead of being held forever, so a lost object glides to a stop
# and its box fades out rather than flying on or popping off.
COAST_DECAY = 0.80          # velocity kept per missed detection frame
COAST_CONF_DECAY = 0.92     # confidence kept per missed detection frame


def _iou_xyxy(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
    """IoU of two boxes given as coordinates (cheap, no object allocation)."""
    ix1 = ax1 if ax1 > bx1 else bx1
    iy1 = ay1 if ay1 > by1 else by1
    ix2 = ax2 if ax2 < bx2 else bx2
    iy2 = ay2 if ay2 < by2 else by2
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0.0 else 0.0


class Track:
    """One object followed over time. Coordinates are normalised 0..1."""

    # Per-class size smoothing: small/distant objects (persons far away) wobble a
    # lot in the detector, so their size filter must be slower than a close car's.
    CLASS_SIZE_ALPHA = {0: 0.12, 1: 0.20, 2: 0.20, 3: 0.20, 5: 0.20, 7: 0.20}

    __slots__ = (
        "id", "cls", "conf", "cx", "cy", "w", "h", "vx", "vy",
        "hits", "misses", "last_seen", "last_measure", "paired", "generation",
        "other_ms", "other_cls", "plate_rel", "plate_reads", "prev_rx", "prev_ry",
        "light", "light_next", "light_t", "flow", "moving", "rel", "rel_t", "move_t",
        "danger", "danger_t", "danger_n", "sizes", "heli", "sign",
    )

    def __init__(self, track_id, detection, now):
        x1, y1, x2, y2 = detection.x1, detection.y1, detection.x2, detection.y2
        self.id = track_id
        self.cls = detection.cls
        self.conf = float(detection.conf)
        self.cx = (x1 + x2) * 0.5
        self.cy = (y1 + y2) * 0.5
        self.w = max(0.01, x2 - x1)
        self.h = max(0.01, y2 - y1)
        self.vx = 0.0
        self.vy = 0.0
        self.hits = 1
        self.misses = 0
        self.last_seen = now
        self.last_measure = now
        self.paired = False
        self.generation = 0
        # Class-switch bookkeeping: frames since the same object was seen as
        # another class, and which class that was (see CLASS_SWITCH_*).
        self.other_ms = 0
        self.other_cls = -1
        # Licence plate: box relative to this track's box (so it rides along with
        # the vehicle at stream rate) and the OCR readings that are voted on.
        self.plate_rel = None
        self.plate_reads = []
        self.prev_rx = 0.0          # last prediction error (motion consistency)
        self.prev_ry = 0.0
        # Traffic light: shown colour (lights.RED...), last raw reading, when confirmed.
        self.light = self.light_next = getattr(detection, "light", 0)
        self.light_t = now
        self.flow = None            # measured motion since the previous frame (motion.py)
        self.moving = 0             # MOTION_UNKNOWN / STOPPED / MOVING
        self.rel = None             # recent (t, x, y) motion against the street
        self.rel_t = now
        self.move_t = now           # last time it was clearly seen moving
        self.danger = 0             # 0 / TOO_CLOSE / CLOSING
        self.danger_t = now
        self.danger_n = 0           # frames in a row that asked for a warning
        self.heli = getattr(detection, "heli", 0.0)     # > 0 helicopter, < 0 airplane, 0 unconfirmed
        self.sizes = []             # recent (t, log width, log height)
        self.sign = getattr(detection, "sign", None)    # readings of a traffic sign, added up

    def follow(self, dt):
        """Move with the object's own pixels: no guess, no detector jitter."""
        dx, dy, scale, _rel = self.flow
        self.cx += dx
        self.cy += dy
        self.w = min(1.0, self.w * scale)
        self.h = min(1.0, self.h * scale)
        self.vx += (dx / dt - self.vx) * FLOW_VELOCITY
        self.vy += (dy / dt - self.vy) * FLOW_VELOCITY

    def correct(self, det):
        """Pull the followed box gently onto the detection (it only has to stop drift)."""
        mine = self.box_at(0.0)
        seen = (det.x1, det.y1, det.x2, det.y2)
        size = (self.w, self.h, self.w, self.h)
        off = max(abs(m - s) / z for m, s, z in zip(mine, seen, size))
        a = FLOW_FAR if off > 0.15 else FLOW_CORRECT
        if off > 0.40:                  # too far for the same object: judge its motion anew
            self.moving, self.rel, self.sizes = 0, None, []
        # A side on the picture's edge is cut off there, it does not move with the object.
        x1, y1, x2, y2 = (s if s < 0.004 or s > 0.996 else m + (s - m) * a for m, s in zip(mine, seen))
        self.cx, self.cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        self.w, self.h = max(0.01, x2 - x1), max(0.01, y2 - y1)

    def judge_motion(self, now):
        """Stopped or moving, from the motion against the street over MOTION_WINDOW."""
        rel = self.flow[3] if self.flow else None
        if self.moving and (self.cx - self.w / 2 < 0.01 or self.cx + self.w / 2 > 0.99):
            self.rel_t = now            # cut off by the picture's edge: keep the last answer
            return
        if rel is None:
            if now - self.rel_t > 1.0:
                self.moving, self.rel = 0, None
            return
        self.rel_t = now
        self.rel = [r for r in self.rel or () if now - r[0] < APPROACH_WINDOW] + [(now, *rel, math.log(self.w))]
        span = now - self.rel[0][0]
        if span < MOTION_WINDOW * 0.7:
            return
        near = [r for r in self.rel if now - r[0] < MOTION_WINDOW]
        gone = math.hypot(sum(r[1] for r in near), sum(r[2] for r in near)) / self.w
        # A car that comes straight at a standing camera stays in place but grows. The box
        # shows that far better than the pixels do; it has to grow all the way through, and
        # more clearly the smaller (= shakier) it is.
        grown, need, third = 0.0, max(APPROACH_AT, 0.008 / self.w), len(self.rel) // 3
        if span > 0.6 * APPROACH_WINDOW and third >= 3 and abs(sum(r[3] for r in self.rel)) < CAMERA_STILL:
            a, b, c = (sum(r[4] for r in part) / third for part in
                       (self.rel[:third], self.rel[third:2 * third], self.rel[-third:]))
            if (b - a) * (c - b) > 0 and min(abs(b - a), abs(c - b)) > 0.2 * abs(c - a):
                grown = abs(c - a)
        # A tiny far car: a pixel or two of noise is not motion yet.
        if gone > max(MOVING_AT, NOISE / self.w) or grown > need:
            self.moving, self.move_t = 2, now
        elif (gone < STOPPED_AT and grown < need / 2
              and (self.moving != 2 or now - self.move_t > STOP_AFTER)):
            self.moving = 1

    def gap(self, fw, fh):
        """(metres to the vehicle, which of width and height are whole). 0 m = fills the picture."""
        # A side cut off by the picture's edge tells nothing about the size.
        whole = [self.cx - self.w / 2 > 0.01 and self.cx + self.w / 2 < 0.99,
                 self.cy - self.h / 2 > 0.01 and self.cy + self.h / 2 < 0.99]
        # Seen from the side a car is too wide, half hidden it is too low: believe the farther.
        return max((FOCAL * m / s for m, s, ok in
                    zip(SIZE_M[self.cls], (self.w * fw, self.h * fh), whole) if ok), default=0.0), whole

    def living_ahead(self, fw, own_speed, fh):
        """A person or animal stands or walks right in front of us."""
        # Feet below the picture: the body is cut off, so it is nearer than its height says.
        gap = FOCAL * LIVING_M[self.cls] / (self.h * fh)
        near = LIVING_M_UNKNOWN if own_speed is None else max(LIVING_NEAR_M, own_speed * LIVING_S)
        slack = 1.2 if self.danger else 1.0
        return (gap < min(near, LIVING_FAR_M) * slack
                and abs(self.cx - 0.5) * fw / FOCAL * gap < PATH_M * slack)

    def judge_living(self, now, fw, fh, own_speed, riding):
        if self.misses:
            if now - self.danger_t > DANGER_HOLD:
                self.danger = 0
        elif riding or not self.living_ahead(fw, own_speed, fh):
            self.danger_n = 0
            if riding or now - self.danger_t > DANGER_HOLD / 2:
                self.danger = 0
        else:
            self.danger_n += 1
            if self.danger or self.danger_n >= DANGER_FRAMES:
                self.danger, self.danger_t = TOO_CLOSE, now

    def judge_danger(self, now, fw, fh):
        """The vehicle ahead is too close, or the gap is closing fast (it brakes, or we do not).
        fw, fh: the picture's sides relative to its longer one."""
        if self.misses:                 # not seen on this frame: no new verdict
            if now - self.danger_t > DANGER_HOLD:
                self.danger = 0
            return
        self.sizes = [s for s in self.sizes if now - s[0] < DANGER_WINDOW] + [
            (now, math.log(self.w), math.log(self.h))]
        # Beside our lane, or our own bonnet: it ends at the bottom of the picture and its top
        # is below the horizon. A car ahead is as high as the camera, however close it is.
        if abs(self.cx - 0.5) > 0.7 * self.w or (self.cy + self.h / 2 > 0.97 and self.cy - self.h / 2 > 0.5):
            self.danger = self.danger_n = 0
            return
        gap, whole = self.gap(fw, fh)
        growth, third = 0.0, len(self.sizes) // 3
        if third and any(whole) and now - self.sizes[0][0] > 0.6 * DANGER_WINDOW and self.w * fw > DANGER_MIN_W:
            old, new = self.sizes[:third], self.sizes[-third:]
            t = sum(b[0] - a[0] for a, b in zip(old, new))
            growth = min(sum(b[i] - a[i] for a, b in zip(old, new)) / t for i in (1, 2) if whole[i - 1])
        level = 0
        if growth > 1 / CLOSING_S or (gap < CLOSING_NEAR_M and growth > 1 / CLOSING_NEAR_S):
            level = CLOSING
        elif gap < (CLOSE_END_M if self.danger else CLOSE_M):
            level = TOO_CLOSE
        self.danger_n = self.danger_n + 1 if level else 0
        if level >= self.danger and (self.danger_n >= DANGER_FRAMES or (level and self.danger)):
            self.danger, self.danger_t = level, now
        elif now - self.danger_t > DANGER_HOLD:
            self.danger = level if self.danger_n >= DANGER_FRAMES else 0

    def read_light(self, state, now):
        """A new colour needs two equal readings in a row; one bad frame changes nothing."""
        if state and state in (self.light, self.light_next):
            self.light, self.light_t = state, now
        elif not state and now - self.light_t > LIGHT_HOLD:
            self.light = 0
        self.light_next = state

    def sign_class(self):
        """The sign most readings agree on (index in signs.CLASSES), 0 = not sure yet."""
        best, total = max(range(len(self.sign)), key=self.sign.__getitem__), sum(self.sign)
        return best if self.sign[best] >= SIGN_READS and self.sign[best] > SIGN_SURE * total else 0

    # ---- plate ----------------------------------------------------------
    def add_plate(self, rel, text, country):
        if self.plate_rel is None:
            self.plate_rel = rel
        else:   # smooth: one jumpy detection must not throw the plate off the car
            self.plate_rel = tuple(a + (b - a) * 0.35 for a, b in zip(self.plate_rel, rel))
        self.plate_reads.append((text, country))
        if len(self.plate_reads) > PLATE_READS_KEPT:
            del self.plate_reads[0]

    def plate(self):
        """(text, country, agreement 0..1) voted over the readings, or None."""
        return vote_plate(self.plate_reads)

    # ---- geometry -------------------------------------------------------
    def box(self, t):
        """Predicted xyxy at absolute time t (seconds, monotonic)."""
        dx = 0.0
        dy = 0.0
        if self.vx or self.vy:
            dt = min(max(0.0, t - self.last_seen), MAX_EXTRAPOLATION)
            dx = self.vx * dt
            dy = self.vy * dt
        hw = self.w * 0.5
        hh = self.h * 0.5
        cx = self.cx + dx
        cy = self.cy + dy
        # Keep the box's centre inside the frame instead of clipping the result
        # (clipping would squash the box and make it look like it shrinks).
        cx = min(1.0 - hw, max(hw, cx)) if hw < 0.5 else 0.5
        cy = min(1.0 - hh, max(hh, cy)) if hh < 0.5 else 0.5
        return (cx - hw, cy - hh, cx + hw, cy + hh)

    def speed(self):
        """Estimated speed in box-widths per second (resolution independent)."""
        if self.w <= 0.0:
            return 0.0
        return math.hypot(self.vx, self.vy) / self.w

    def iou(self, det):
        """IoU of this track's current box against a detection."""
        return _iou_xyxy(self.cx - self.w * 0.5, self.cy - self.h * 0.5,
                         self.cx + self.w * 0.5, self.cy + self.h * 0.5,
                         det.x1, det.y1, det.x2, det.y2)

    def iou_at(self, x1, y1, x2, y2, det):
        """IoU of an arbitrary box against a detection (association test)."""
        return _iou_xyxy(x1, y1, x2, y2, det.x1, det.y1, det.x2, det.y2)

    def centre_distance(self, det):
        dx = (det.x1 + det.x2) * 0.5 - self.cx
        dy = (det.y1 + det.y2) * 0.5 - self.cy
        return math.hypot(dx, dy)

    def centre_distance_to(self, x, y, det):
        return math.hypot((det.x1 + det.x2) * 0.5 - x, (det.y1 + det.y2) * 0.5 - y)

    def box_at(self, dt):
        """Where the object is expected to be dt seconds from the last measurement.

        This is what the detector will report NEXT, so it is what a detection has
        to be compared with. Comparing against the raw filtered state instead (the
        old `iou`) ignores the object's motion and, for anything moving faster
        than ~1/10 of the frame per detection interval, makes tracks drop their
        detection and be rebuilt as new ids - the box apparently jumping.

        NOT clamped to the frame: an object leaving the picture still has its
        detection at the edge, and a clamped prediction would stick to the border
        and lose it. `box()` is the clamped, drawn version.
        """
        hw = self.w * 0.5
        hh = self.h * 0.5
        cx = self.cx + self.vx * max(0.0, dt)
        cy = self.cy + self.vy * max(0.0, dt)
        return (cx - hw, cy - hh, cx + hw, cy + hh)

    # ---- update ---------------------------------------------------------
    def update(self, det, now, dt_hint=0.0):
        """alpha-beta filter step: predict to `now`, correct by the residual.

        (The old version low-passed the position and derived the velocity from
        the filtered steps divided by 1.5 frame intervals: the velocity came out
        ~35 % low and the box trailed every moving car by ~40 ms. A predict /
        correct filter has no steady-state lag at constant velocity.)
        """
        if self.flow is not None:
            self.correct(det)
            self._seen(det, now)
            return
        # cx/cy are valid at last_seen (predict_only may have advanced them).
        dt = min(max(1e-3, now - self.last_seen), MAX_EXTRAPOLATION)
        meas_cx = (det.x1 + det.x2) * 0.5
        meas_cy = (det.y1 + det.y2) * 0.5
        meas_w = max(0.01, det.x2 - det.x1)
        meas_h = max(0.01, det.y2 - det.y1)

        pred_cx = self.cx + self.vx * dt
        pred_cy = self.cy + self.vy * dt
        rx = meas_cx - pred_cx
        ry = meas_cy - pred_cy

        # Moving = it is predicted to move, or the detection is far from where
        # a still object would be. Still objects get strong filtering.
        # Thresholds are fractions of the box size, not speeds: detector jitter on
        # a parked car is a few % of its width per frame at any frame rate. Jitter
        # also flips direction every frame; real motion keeps it.
        err = math.hypot(rx, ry)
        consistent = rx * self.prev_rx + ry * self.prev_ry > 0.0
        moving = (math.hypot(self.vx, self.vy) > 2.0 * STILL_SPEED * self.w
                  or err > 0.12 * self.w
                  or (err > 0.04 * self.w and consistent))
        self.prev_rx, self.prev_ry = rx, ry
        alpha = FOLLOW_MOVING if moving else FOLLOW_STILL
        beta = BETA_MOVING if moving else BETA_STILL
        self.cx = pred_cx + alpha * rx
        self.cy = pred_cy + alpha * ry
        if moving and self.vx == 0.0 and self.vy == 0.0:
            # first sign of motion: seed the velocity from the error directly
            # (beta alone would take ~5 frames to catch up with a moving car)
            self.vx = rx / dt * 0.8
            self.vy = ry / dt * 0.8
        else:
            self.vx += beta * rx / dt
            self.vy += beta * ry / dt

        sa = self.CLASS_SIZE_ALPHA.get(det.cls, FOLLOW_SIZE)
        self.w += (meas_w - self.w) * sa
        self.h += (meas_h - self.h) * sa
        self._seen(det, now)

    def _seen(self, det, now):
        # Confidence: quick up, slow down (avoids flicker in the label). A track
        # only drops when it stays weak for several frames.
        if det.conf > self.conf:
            self.conf = float(det.conf)
        else:
            self.conf = self.conf * 0.85 + float(det.conf) * 0.15

        self.hits += 1
        self.misses = 0
        self.last_seen = now
        self.last_measure = now
        self.generation += 1

    def predict_only(self, now):
        """Called when no measurement was associated with this track."""
        self.misses += 1
        if self.flow is not None:       # still followed on its own pixels
            self.conf *= COAST_CONF_DECAY
            return
        # Integrate the velocity so the box keeps moving between detections.
        dt = min(now - self.last_seen, MAX_EXTRAPOLATION)
        if self.vx or self.vy:
            hw = self.w * 0.5
            hh = self.h * 0.5
            cx = min(1.0 - hw, max(hw, self.cx + self.vx * dt)) if hw < 0.5 else 0.5
            cy = min(1.0 - hh, max(hh, self.cy + self.vy * dt)) if hh < 0.5 else 0.5
            self.cx, self.cy = cx, cy
            self.last_seen = now
        # Coasting decays the velocity: an object that is gone must glide to a
        # stop, not keep flying off the screen. Constant velocity would have the
        # box predict further and further from anything it could be measured on.
        self.vx *= COAST_DECAY
        self.vy *= COAST_DECAY
        # Confidence slowly erodes while unconfirmed, so the box fades out of the
        # stream instead of vanishing at the TTL edge (a visible "pop").
        self.conf *= COAST_CONF_DECAY


class TrackOutput:
    """What the sender needs per streamed packet."""
    __slots__ = ("x1", "y1", "x2", "y2", "conf", "cls", "track_id", "speed", "flags",
                 "vx", "vy", "plate")

    def __init__(self, x1, y1, x2, y2, conf, cls, track_id, speed, flags,
                 vx=0.0, vy=0.0, plate=None):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.conf = conf
        self.cls = cls
        self.track_id = track_id
        self.speed = speed
        self.flags = flags
        self.vx = vx              # normalised frame units / second
        self.vy = vy
        self.plate = plate        # None or (x1, y1, x2, y2, text, country, agreement)


# Bits 2-3 carry a traffic light's colour: 0 unknown, 1 red, 2 yellow, 3 green.
# Flag bits travel in the low 16 bits of the "track id + flags" word.
FLAG_ESTIMATED = 1 << 0     # no measurement on the latest detection frame
FLAG_PAIRED = 1 << 1        # another track is very close (trees, crowds, two cars)
LIGHT_SHIFT = 2
MOTION_SHIFT = 4            # bits 4-5: vehicle 0 unknown, 1 stopped, 2 moving
DANGER_SHIFT = 6            # bits 6-7: 0 none, TOO_CLOSE, CLOSING. These are the last free bits:
                            # flags * 65536 + id must stay below 2^24 (float32 on the wire)


class Tracker:
    """Associates detections to tracks and predicts their positions over time."""

    def __init__(self, tick_hz=120.0):
        self.tracks = []
        self.next_id = 1
        self.frame_id = 0               # frame the tracks were last updated with
        self.tick_period = 1.0 / max(1.0, tick_hz)
        self.own_speed = None               # m/s the camera drives, seen on the road (road.py)
        self.frame_sides = (1.0, 0.5625)    # the picture's sides relative to its longer one
        self.signs_looked = True            # False: nobody looked for signs on this frame
        self.last_detection_time = 0.0
        self.last_detection_count = 0
        self.predicted_packets = 0
        # Statistics for the status line.
        self.matched_now = 0
        self.created_now = 0
        # Target classes: person(0), bicycle(1), car(2), motorcycle(3), bus(5), truck(7)
        # Other classes are tracked internally but never streamed to the phone.
        self.target_classes = PERSON_CLASSES | VEHICLE_CLASSES | ANIMAL_CLASSES | AIRCRAFT | {TRAFFIC_LIGHT, SIGN}
        self.class_min_conf = {0: 0.25, 1: 0.22, 2: 0.28, 3: 0.25, 5: 0.28, 7: 0.28}
        # update() runs on the vision thread, snapshot() on the 120 Hz sender: a
        # snapshot taken half way through an update would mix two states.
        self.lock = threading.Lock()

    def reset(self):
        """Drop every track (a different phone/stream took over)."""
        with self.lock:
            self.tracks = []
            self.last_detection_time = 0.0
            self.last_detection_count = 0

    # ------------------------------------------------------------------
    USES_FLOW = True

    def boxes_for_flow(self):
        """[(id, x1, y1, x2, y2)] on the last frame, for motion.SceneMotion.step."""
        with self.lock:
            return [(t.id, *t.box_at(0.0)) for t in self.tracks]

    def unnamed_aircraft(self):
        """Something flies whose name is not sure yet, or that the main model just missed."""
        with self.lock:
            return any(t.cls == AIRPLANE and (abs(t.heli) < HELI_SURE or t.misses) for t in self.tracks)

    def horizons(self):
        """Where the cars (their size varies least) say the horizon is, for road.RoadSpeed."""
        fw, fh = self.frame_sides
        out = []
        with self.lock:
            for t in self.tracks:
                if t.cls == 2 and t.hits > 5 and not t.misses and t.conf > 0.5 and 0.8 < t.w * fw / (t.h * fh) < 1.6:
                    gap, whole = t.gap(fw, fh)
                    if all(whole) and gap > 6:
                        out.append(horizon_from((t.cy + t.h / 2) * fh, gap))
        return out

    def update(self, detections, now=None, flow=None, frame_id=0):
        """Consume one inference result. Returns the number of live tracks.

        `now` is when the frame was CAPTURED/received (perf_counter seconds), not
        when inference finished: inference time jitters, the camera clock does
        not, so velocities come out clean.
        """
        now = now_s() if now is None else now
        with self.lock:
            self.frame_id = frame_id
            return self._update(detections, now, flow or {})

    def _update(self, detections, now, flow):
        # --- duplicate detections -------------------------------------------
        # Suppression happens ONCE, in server._process (deduplicate_detections),
        # before the tracker. It used to run here as well with different thresholds;
        # two chains of near-duplicates collapsed differently depending on which
        # ran first, which is how a second box could still appear on one object.
        detections = detections if detections is not None else []

        # --- association to the PREDICTED position -------------------------
        # A detection is where the object IS NOW; the track's last measurement is
        # where it was one interval ago. Comparing the two directly (the old code)
        # throws away the velocity it worked so hard to estimate, and a fast object
        # then fails to match its own track. dt_next is the interval towards the
        # next detection, so the prediction lands exactly on it.
        # (Bug fixed: last_detection_time used to be overwritten BEFORE this, so the
        # gap was always 0 and every prediction looked only 1 ms ahead.)
        gap = now - self.last_detection_time if self.last_detection_time else 0.0
        self.last_detection_time = now
        self.dt_next = min(MAX_EXTRAPOLATION, max(1e-3, gap))
        for track in self.tracks:
            track.flow = flow.get(track.id)
            if track.flow is not None:
                track.follow(max(1e-3, self.dt_next))
                track.last_seen = now
        candidates = []
        for di, det in enumerate(detections):
            for ti, track in enumerate(self.tracks):
                same_class = track.cls == det.cls
                pred = track.box_at(0.0 if track.flow else self.dt_next)
                iou = track.iou_at(pred[0], pred[1], pred[2], pred[3], det)
                px = (pred[0] + pred[2]) * 0.5
                py = (pred[1] + pred[3]) * 0.5
                dist = track.centre_distance_to(px, py, det)
                if same_class and track.flow and det.cls not in SMALL:
                    # The followed box is already on its object: a far-off detection is
                    # another one (a parked car next to the one that just drove past).
                    ok = iou >= FLOW_MATCH_IOU or dist <= max(0.025, 0.5 * min(track.w, det.x2 - det.x1))
                    score = iou * 2.0 - dist + det.conf * 0.25
                elif same_class:
                    ok = iou >= MATCH_IOU or dist <= (
                        LIGHT_MATCH_DISTANCE if det.cls in SMALL else MATCH_DISTANCE)
                    score = iou * 2.0 - dist + det.conf * 0.25
                else:
                    # A class flicker on the SAME object (car<->truck<->bus). Only
                    # for a near-identical predicted box, and only after the track
                    # has been consistent for a few frames; a crowded scene must
                    # never let two objects swap ids.
                    ok = (SIGN not in (det.cls, track.cls) and iou >= CLASS_SWITCH_IOU and track.hits >= CLASS_SWITCH_HITS
                          and track.other_cls == det.cls)
                    score = iou * 2.0 - dist - 0.10
                if ok:
                    candidates.append((score, di, ti, same_class))
        # Inside one track the velocity decides: a detection that continues an
        # existing motion wins over one that would make the box jump backwards,
        # which is what keeps a track attached to a car instead of flickering
        # between a car and a nearby person.
        candidates.sort(key=lambda c: (c[0] + self._motion_bonus(detections[c[1]],
                                                                 self.tracks[c[2]])),
                        reverse=True)

        used_det = set()
        used_track = set()
        matched_pairs = []
        for _score, di, ti, _same_class in candidates:
            if di in used_det or ti in used_track:
                continue
            used_det.add(di)
            used_track.add(ti)
            matched_pairs.append((di, ti))

        for di, ti in matched_pairs:
            det = detections[di]
            track = self.tracks[ti]
            if det.cls != track.cls:
                # Count the evidence; the switch itself happens on the next one so
                # a single flickering label cannot repaint a whole track.
                track.other_ms += 1
                if track.other_ms >= 2:
                    track.cls = det.cls
                    track.other_ms = 0
                    track.other_cls = -1
            else:
                track.other_ms = 0
            track.update(det, now, dt_hint=self.dt_next)
            if det.cls == TRAFFIC_LIGHT:
                track.read_light(getattr(det, "light", 0), now)
            elif det.cls == SIGN:
                track.sign = track.sign * SIGN_KEEP + det.sign
            elif det.cls == AIRPLANE:
                track.heli = max(-5.0, min(5.0, track.heli + getattr(det, "heli", 0.0)))
        self.matched_now = len(matched_pairs)

        # An unmatched detection that sits almost exactly on an existing track of
        # another class is that track flickering its label: remember the class so
        # one consistent frame is enough to accept the switch next time.
        for di, det in enumerate(detections):
            if di in used_det:
                continue
            nearest = None
            for track in self.tracks:
                pred = track.box_at(0.0 if track.flow else self.dt_next)
                iou = track.iou_at(pred[0], pred[1], pred[2], pred[3], det)
                if iou >= CLASS_SWITCH_IOU and (nearest is None or iou > nearest[0]):
                    nearest = (iou, track)
            if nearest is not None:
                nearest[1].other_cls = det.cls

        # Unmatched tracks keep moving on their own for a short while.
        for ti, track in enumerate(self.tracks):
            if ti not in used_track:
                if track.cls == SIGN and not self.signs_looked and track.flow:
                    continue                        # carried by its own pixels meanwhile
                track.predict_only(now)
                # Drop stale and never-confirmed tracks.
                if now - track.last_measure > TRACK_TTL or track.misses > 6:
                    track.misses = 999  # mark for removal below

        # New tracks for unmatched detections (a parked car appearing).
        created = 0
        for di, det in enumerate(detections):
            if di in used_det:
                continue
            if len(self.tracks) >= MAX_TRACKS:
                break
            self.tracks.append(Track(self.next_id, det, now))
            self.next_id += 1
            created += 1
            if self.next_id > 1_000_000:
                self.next_id = 1
        self.created_now = created

        self.tracks = [t for t in self.tracks if t.misses != 999]
        for track in self.tracks:
            if track.cls in VEHICLE_CLASSES:
                if self._covered(track):    # its pixels are partly the other one's: keep the answer
                    track.rel, track.rel_t = None, now
                else:
                    track.judge_motion(now)
                if track.cls in SIZE_M:
                    track.judge_danger(now, *self.frame_sides)
            elif track.cls in LIVING_M:
                track.judge_living(now, *self.frame_sides, self.own_speed, self._riding(track))
        self.last_detection_count = len(detections)
        self._mark_pairs()
        return len(self.tracks)

    # ------------------------------------------------------------------
    @staticmethod
    def _motion_bonus(det, track):
        """Reward a detection that lies where the track's velocity predicts it."""
        if not (track.vx or track.vy):
            return 0.0  # a fresh track has no direction yet
        # Predicted centre one measurement (33 ms) ahead.
        px = track.cx + track.vx * 0.033
        py = track.cy + track.vy * 0.033
        cmx = (det.x1 + det.x2) * 0.5
        cmy = (det.y1 + det.y2) * 0.5
        err = math.hypot(cmx - px, cmy - py)
        # 0.15 normalised units of error cancels the bonus entirely.
        return max(0.0, 0.15 - err) * 2.0

    # ------------------------------------------------------------------
    def _covered(self, track):
        """Something nearer (its wheels are lower in the picture) hides part of the vehicle."""
        limit = 0.15 if track.moving else 0.40      # no answer yet: a partly hidden car may still get one
        x1, y1, x2, y2 = track.box_at(0.0)
        for o in self.tracks:
            if o is track or o.cls in SMALL or o.misses:
                continue
            a1, b1, a2, b2 = o.box_at(0.0)
            if b2 > y2 and max(0.0, min(x2, a2) - max(x1, a1)) * max(0.0, min(y2, b2) - max(y1, b1)) > limit * track.w * track.h:
                return True
        return False

    def _riding(self, track):
        """Inside or on a vehicle, or behind it: its wheels are nearer to us than the feet."""
        x1, y1, x2, y2 = track.box_at(0.0)
        for o in self.tracks:
            if o.cls in SIZE_M:
                a1, b1, a2, b2 = o.box_at(0.0)
                if a1 < track.cx < a2 and b1 < y2 and b2 >= y2 - 0.02 * (y2 - y1):
                    return True
        return False

    def _mark_pairs(self):
        live = self.tracks
        for i, a in enumerate(live):
            a.paired = False
        n = len(live)
        for i in range(n):
            a = live[i]
            for j in range(i + 1, n):
                b = live[j]
                dx = a.cx - b.cx
                dy = a.cy - b.cy
                if dx * dx + dy * dy < PAIRED_DISTANCE * PAIRED_DISTANCE:
                    a.paired = True
                    b.paired = True

    # ------------------------------------------------------------------
    def snapshot(self, now=None):
        """Boxes predicted at `now`. Used by the 120 Hz streaming thread."""
        now = now_s() if now is None else now
        with self.lock:
            return self._snapshot(now)

    def frame_snapshot(self):
        """(frame_id, boxes exactly where the objects are ON that frame): the phone and the
        dashboard carry them on to the picture they show."""
        with self.lock:
            return self.frame_id, self._snapshot(self.last_detection_time)

    def attach_plates(self, readings):
        """OCR results [(track_id, rel_box, text, country)] from the plate worker."""
        if not readings:
            return
        with self.lock:
            by_id = {t.id: t for t in self.tracks}
            for track_id, rel, text, country in readings:
                track = by_id.get(track_id)
                if track is not None:
                    track.add_plate(rel, text, country)

    def _snapshot(self, now):
        out = []
        for track in self.tracks:
            if now - track.last_measure > TRACK_TTL:
                continue  # nothing seen for too long: it is gone, not coasting
            if track.conf < MIN_STREAM_CONFIDENCE:
                # Weak (shadow, reflection, blur): kept internally so it can firm up,
                # never drawn. This is the ghost guard.
                continue
            if track.hits < TENTATIVE_HITS and track.conf < CONFIRM_CONF:
                # Seen once, not clearly confident: wait for one more inference.
                continue
            # Class filter: only stream person, bicycle, car, motorcycle, bus, truck
            if track.cls not in self.target_classes or (track.cls == AIRPLANE and not track.heli):
                continue
            sign = track.sign_class() if track.cls == SIGN else 0
            if track.cls == SIGN and sign < 2:      # not sure yet, or no sign we have a name for
                continue
            min_conf = self.class_min_conf.get(track.cls, 0.35)
            if track.conf < min_conf:
                continue
            if track.w * track.h > MAX_BOX_AREA and not track.danger:
                continue  # a merged/absurd box would cover the whole scene (not the car we run into)
            x1, y1, x2, y2 = track.box(now)
            flags = 0
            if track.misses > (3 if sign else 0):       # a far sign shows up in one look out of three
                flags |= FLAG_ESTIMATED
            if track.paired:
                flags |= FLAG_PAIRED
            if track.cls == TRAFFIC_LIGHT:
                flags |= track.light << LIGHT_SHIFT
            elif track.cls in VEHICLE_CLASSES:
                flags |= track.moving << MOTION_SHIFT
            flags |= track.danger << DANGER_SHIFT
            plate = None
            if track.plate_rel is not None:
                voted = track.plate()
                if voted is not None:
                    rx1, ry1, rx2, ry2 = track.plate_rel
                    bw, bh = x2 - x1, y2 - y1
                    plate = (x1 + rx1 * bw, y1 + ry1 * bh, x1 + rx2 * bw, y1 + ry2 * bh) + voted
            # A coasting track's velocity is decaying; tell the phone the same.
            out.append(TrackOutput(
                x1=x1, y1=y1, x2=x2, y2=y2,
                conf=min(1.0, track.conf), cls=HELICOPTER if track.cls == AIRPLANE and track.heli > 0 else track.cls + sign,
                track_id=track.id & 0xFFFF,
                speed=min(20.0, track.speed()),
                flags=flags, vx=track.vx, vy=track.vy, plate=plate,
            ))
        if len(out) > MAX_TRACKS:
            out.sort(key=lambda t: t.conf, reverse=True)
            out = out[:MAX_TRACKS]

        # Final guard for the phone: never stream two boxes that sit on top of each
        # other (a duplicate track that is still consolidating).
        # A box without a detection goes sooner: it is mostly the old track of a car that
        # just got a new one. Measured boxes come first.
        out.sort(key=lambda t: (not t.flags & FLAG_ESTIMATED, t.conf), reverse=True)
        unique = []
        for box in out:
            limit = 0.40 if box.flags & FLAG_ESTIMATED else 0.65
            if any(_overlap(box, other) > limit and not _separate(box, other) for other in unique):
                continue
            unique.append(box)
        return unique

    def vehicles_for_plates(self, limit=4):
        """[(track_id, (x1,y1,x2,y2))] at the last measurement, biggest first,
        preferring vehicles whose plate is not settled yet."""
        with self.lock:
            cands = []
            for t in self.tracks:
                if t.cls not in PLATE_VEHICLES or t.misses:
                    continue
                settled = len(t.plate_reads) >= 6 and (t.plate() or ("", "", 0))[2] >= 0.7
                area = t.w * t.h
                cands.append((settled, -area, t.id,
                              (t.cx - t.w * 0.5, t.cy - t.h * 0.5,
                               t.cx + t.w * 0.5, t.cy + t.h * 0.5)))
        cands.sort()
        return [(tid, box) for _s, _a, tid, box in cands[:limit]]

    def summary(self):
        moving = sum(1 for t in self.tracks if t.speed() > STILL_SPEED)
        return f"tracks {len(self.tracks)} ({moving} moving)"


def _separate(a, b):
    """Two real objects however much their boxes overlap: a traffic light in front of a bus,
    or someone standing in front of a car, bus or truck (feet at or below its wheels; a
    driver's box ends far higher)."""
    if (a.cls == TRAFFIC_LIGHT) != (b.cls == TRAFFIC_LIGHT) or (a.cls >= SIGN) != (b.cls >= SIGN):
        return True
    for living, vehicle in ((a, b), (b, a)):
        if (living.cls == 0 or 14 <= living.cls <= 23) and vehicle.cls in (2, 5, 7):
            return living.y2 > vehicle.y2 - 0.15 * (vehicle.y2 - vehicle.y1)
    return False


def _overlap(a, b):
    """Intersection over the SMALLER area (how much of each box is shared)."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    area_a = max(1e-9, (a.x2 - a.x1) * (a.y2 - a.y1))
    area_b = max(1e-9, (b.x2 - b.x1) * (b.y2 - b.y1))
    return inter / min(area_a, area_b)


# ---------------------------------------------------------------------------
# Class-agnostic duplicate suppression
# ---------------------------------------------------------------------------
def box_iou(a, b):
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    aa = max(1e-9, (a.x2 - a.x1) * (a.y2 - a.y1))
    ab = max(1e-9, (b.x2 - b.x1) * (b.y2 - b.y1))
    return inter / (aa + ab - inter)


def containment(a, b):
    """Fraction of the SMALLER box that lies inside the larger one."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    aa = max(1e-9, (a.x2 - a.x1) * (a.y2 - a.y1))
    ab = max(1e-9, (b.x2 - b.x1) * (b.y2 - b.y1))
    return inter / min(aa, ab)


def deduplicate_detections(detections, iou_threshold=0.55, containment_threshold=0.80):
    """One physical object must produce exactly one detection.

    YOLOv8's per-class NMS still returns two boxes for one object when the two
    classes are plausible at the same pixels ("person" over a "bicycle", a
    "truck" that is also a "bus"). Both would become separate tracks and the
    phone would draw two boxes on one vehicle. Keep the highest-confidence box
    and drop any other whose box overlaps it almost completely.

    Deliberately conservative: two real people standing side by side have IoU
    ~0.1 and containment ~0.3, so they both survive. Only near-identical boxes
    (IoU > 0.55) or fully nested ones (>= 80% of the smaller box inside the
    larger) are merged.
    """
    if len(detections) < 2:
        return detections
    ordered = sorted(detections, key=lambda d: d.conf, reverse=True)
    kept = []
    for det in ordered:
        duplicate = False
        for other in kept:
            if det.cls == other.cls:
                # Same class: plain NMS territory, but YOLO already did that;
                # still guard against near-identical boxes.
                if box_iou(det, other) > iou_threshold:
                    duplicate = True
                    break
                continue
            if _separate(det, other):
                continue
            # Different classes: only merge when the boxes are practically the
            # same object (one nested in the other, or IoU very high).
            if box_iou(det, other) > iou_threshold or containment(det, other) > containment_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    return kept


def vote_plate(reads):
    """Character-level majority vote over OCR readings of one plate.

    OCR on a moving, low-resolution plate is noisy: one frame reads "34HB1499",
    the next "34H81499". Readings of the most common length are aligned and each
    position takes its most frequent character, so single-frame errors vanish.
    Returns (text, country, agreement) or None.
    """
    if not reads:
        return None
    length = Counter(len(t) for t, _ in reads).most_common(1)[0][0]
    same = [(t, c) for t, c in reads if len(t) == length]
    chars = []
    agree = 0
    for i in range(length):
        ch, n = Counter(t[i] for t, _ in same).most_common(1)[0]
        chars.append(ch)
        agree += n
    text = "".join(chars)
    countries = Counter(c for t, c in same if c)
    country = countries.most_common(1)[0][0] if countries else ""
    return text, country, agree / float(length * len(same)) * min(1.0, len(same) / 3.0)
