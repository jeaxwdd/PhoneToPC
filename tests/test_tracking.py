"""Tracker behaviour checks.

    py -3.12 tests\test_tracking.py

A synthetic car drives across the frame at a known speed while YOLO "detects" it
at only 30 Hz with noisy boxes. We assert that:

  * the track keeps the detected object (no id churn, no swapping),
  * boxes move monotonically and at the right speed between detections,
  * a still object does not jitter (filtered, not raw),
  * extrapolation stops when detections stop (no runaway boxes).
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server"))

import numpy as np  # noqa: E402
from tracking import SIGN, LIGHT_SHIFT, Tracker, FLAG_ESTIMATED, deduplicate_detections  # noqa: E402


class Det:
    """Mirror of server.Detection (x1, y1, x2, y2, conf, cls)."""

    __slots__ = ("x1", "y1", "x2", "y2", "conf", "cls")

    def __init__(self, x1, y1, x2, y2, conf, cls):
        self.x1, self.y1, self.x2, self.y2, self.conf, self.cls = x1, y1, x2, y2, conf, cls


class LightDet(Det):
    """A traffic light also carries its lit lamp."""

    __slots__ = ("light",)


class SignDet(Det):
    """A traffic sign also carries how likely each kind is."""

    __slots__ = ("sign",)


def car(cx, cy, w=0.12, h=0.20, conf=0.85, cls=2):
    return Det(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, conf, cls)


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if not detail else f"  ({detail})"))
    return 0 if ok else 1


def main():
    failures = 0

    # ---- 1. moving car: tracks are continuous and predictions interpolate ----
    tracker = Tracker(tick_hz=120)
    speed_x = 0.35               # normalised units per second
    dt_detect = 1 / 30.0
    t = 0.0
    ids = set()
    positions = []
    for i in range(30):
        cx = 0.15 + speed_x * t
        tracker.update([car(cx, 0.55)], now=t)
        snap = tracker.snapshot(t)
        if snap:
            ids.add(snap[0].track_id)
            positions.append((t, (snap[0].x1 + snap[0].x2) / 2))
        # Predictions between two detections (this is what the phone draws).
        for k in range(1, 4):
            tp = t + dt_detect * k / 4.0
            snap = tracker.snapshot(tp)
            if snap:
                positions.append((tp, (snap[0].x1 + snap[0].x2) / 2))
        t += dt_detect

    failures += check("one stable track id while moving", len(ids) == 1, f"ids={ids}")
    # Speed recovered from the streamed boxes should match the true speed.
    # Use the first and last samples (after the filter has settled).
    steady = [p for p in positions if p[0] > 0.3]
    measured = (steady[-1][1] - steady[1][1]) / (steady[-1][0] - steady[1][0])
    failures += check("box speed matches the real speed",
                      abs(measured - speed_x) < 0.03, f"{measured:.3f} vs {speed_x:.3f}")
    xs = [p[1] for p in positions]
    failures += check("positions increase monotonically",
                      all(b >= a - 1e-6 for a, b in zip(xs, xs[1:])))
    # Between two detections the box must move (not hold still and jump). The
    # first ~5 frames are excluded: motion can only be known after 2-3 boxes.
    xs_steady = [p[1] for p in positions if p[0] > 0.15]
    steps = [b - a for a, b in zip(xs_steady, xs_steady[1:])]
    failures += check("motion is continuous (no staircase)",
                      max(steps) < speed_x / 30.0 * 0.9, f"max step {max(steps):.4f}")

    # ---- 2. still object is filtered, not raw ----
    tracker = Tracker()
    raw_boxes = []
    t = 0.0
    for i in range(40):
        jitter = 0.004 if i % 2 else -0.004
        tracker.update([car(0.5 + jitter, 0.5)], now=t)
        snap = tracker.snapshot(t)
        if snap:
            raw_boxes.append(snap[0].x1)
        t += 1 / 30.0
    spread_raw = max(raw_boxes) - min(raw_boxes) if raw_boxes else 0
    failures += check("stationary box does not jitter", spread_raw < 0.006,
                      f"spread {spread_raw:.4f} (raw jitter 0.008)")

    # ---- 3. extrapolation stops when detections stop ----
    tracker = Tracker()
    t = 0.0
    for i in range(10):
        tracker.update([car(0.2 + 0.3 * t, 0.5)], now=t)
        t += 1 / 30.0
    last_seen = t - 1 / 30.0
    after = tracker.snapshot(last_seen + 5.0)     # 5 seconds without detections
    failures += check("lost track stops instead of flying away",
                      after == [], f"{len(after)} boxes")

    # ---- 4. no track churn for noisy detections at high speed ----
    tracker = Tracker()
    t = 0.0
    ids = set()
    for i in range(60):
        cx = 0.1 + 0.6 * t
        noise = 0.01 if i % 3 == 0 else 0.0
        tracker.update([car(cx + noise, 0.5 + noise)], now=t)
        for s in tracker.snapshot(t):
            ids.add(s.track_id)
        t += 1 / 30.0
    failures += check("no id churn under noise", len(ids) <= 2, f"ids={sorted(ids)}")

    # ---- 5. two nearby objects stay separate ----
    tracker = Tracker()
    t = 0.0
    for i in range(30):
        # Two vehicles side by side, ~4% of the frame apart (touching boxes).
        tracker.update([car(0.30 + 0.2 * t, 0.50), car(0.34 + 0.2 * t, 0.53)], now=t)
        t += 1 / 30.0
    snapshot = tracker.snapshot(t)
    failures += check("two boxes tracked separately", len(snapshot) == 2,
                      f"{len(snapshot)} boxes")
    failures += check("close pair flagged", all(s.flags & 2 for s in snapshot))

    # ---- 6. a single detection is shown immediately, exactly once ----
    tracker = Tracker()
    tracker.update([car(0.7, 0.3, conf=0.4)], now=0.0)
    once = tracker.snapshot(0.0)
    failures += check("first detection is drawn at once", len(once) == 1, f"{len(once)} boxes")

    # ---- 6b. duplicates on the same object are collapsed ----
    tracker = Tracker()
    dupes = [car(0.5, 0.5, conf=0.8), car(0.505, 0.5, conf=0.7)]
    tracker.update(dupes, now=0.0)
    failures += check("duplicate boxes on one object collapse",
                      len(tracker.snapshot(0.0)) == 1, f"{len(tracker.snapshot(0.0))} boxes")

    # ---- 7. class-agnostic duplicate suppression ----
    person = Det(0.30, 0.30, 0.45, 0.90, 0.80, 0)        # person
    bicycle = Det(0.305, 0.36, 0.447, 0.88, 0.62, 1)     # same pixels, class 1
    keep = deduplicate_detections([person, bicycle])
    failures += check("person + bicycle on one object -> one box",
                      len(keep) == 1 and keep[0].cls == 0, f"kept {len(keep)}")

    a = Det(0.20, 0.30, 0.30, 0.90, 0.80, 0)
    b = Det(0.32, 0.32, 0.42, 0.92, 0.70, 0)
    failures += check("two people side by side survive",
                      len(deduplicate_detections([a, b])) == 2)

    bus = Det(0.10, 0.30, 0.90, 0.95, 0.90, 5)
    truck = Det(0.12, 0.32, 0.89, 0.94, 0.55, 7)
    failures += check("bus + truck on the same vehicle -> one box",
                      len(deduplicate_detections([bus, truck])) == 1)

    # ---- 8. estimated flag while coasting ----
    tracker = Tracker()
    t = 0.0
    for i in range(5):
        tracker.update([car(0.2 + 0.5 * t, 0.5)], now=t)
        t += 1 / 30.0
    tracker.update([], now=t)                     # detection frame with nothing
    snap = tracker.snapshot(t + 0.02)
    failures += check("coasting track flagged ESTIMATED",
                      bool(snap) and bool(snap[0].flags & FLAG_ESTIMATED))

    # ---- 9. association looks one real frame ahead (gap bug regression) ----
    tracker = Tracker()
    tracker.update([car(0.2, 0.5)], now=10.0)
    tracker.update([car(0.21, 0.5)], now=10.0 + 1 / 30.0)
    failures += check("prediction horizon = frame interval",
                      abs(tracker.dt_next - 1 / 30.0) < 1e-6, f"dt_next={tracker.dt_next:.4f}")

    # ---- 10. velocity streamed + animals streamed + plate rides on the car ----
    tracker = Tracker()
    t = 0.0
    for i in range(8):
        tracker.update([car(0.2 + 0.3 * t, 0.5), Det(0.6, 0.6, 0.7, 0.75, 0.8, 16)], now=t)
        t += 1 / 30.0
    car_track = next(tr for tr in tracker.tracks if tr.cls == 2)
    tracker.attach_plates([(car_track.id, (0.3, 0.7, 0.7, 0.85), "34HB1499", "TR")])
    snap = tracker.snapshot(t)
    car_out = next(s for s in snap if s.cls == 2)
    failures += check("velocity streamed", abs(car_out.vx - 0.3) < 0.08, f"vx={car_out.vx:.3f}")
    failures += check("dog (animal) streamed", any(s.cls == 16 for s in snap))
    failures += check("plate attached to the car",
                      car_out.plate is not None and car_out.plate[4] == "34HB1499"
                      and car_out.x1 < car_out.plate[0] < car_out.plate[2] < car_out.x2)

    # ---- 11. traffic lights: colour is steady, neighbours never swap ----
    def light(cx, state, conf=0.7):
        d = LightDet(cx - 0.01, 0.2, cx + 0.01, 0.27, conf, 9)
        d.light = state
        return d

    def shown(tr, now):
        return [(s.flags >> LIGHT_SHIFT) & 3 for s in sorted(tr.snapshot(now), key=lambda s: s.x1)]

    tracker = Tracker()
    t = 0.0
    seen = []
    for a, b in [(1, 3), (1, 3), (0, 3), (2, 3), (1, 3), (3, 3), (3, 1), (3, 1)]:
        tracker.update([light(0.40, a), light(0.48, b)], now=t)
        seen.append(shown(tracker, t))
        t += 1 / 25.0
    failures += check("light colour ignores single bad frames, then follows",
                      seen == [[1, 3]] * 6 + [[3, 3], [3, 1]], str(seen))
    tracker.update([light(0.48, 1)], now=t)      # left one missed: right must stay itself
    failures += check("missed light does not take its neighbour's colour", shown(tracker, t) == [3, 1])
    for _ in range(30):
        t += 1 / 25.0
        tracker.update([light(0.48, 0)], now=t)
    failures += check("dark lamp becomes unknown", shown(tracker, t) == [0])
    tracker = Tracker()
    bus, walker, driver = Det(0.0, 0.2, 0.9, 0.7, 0.9, 5), Det(0.3, 0.4, 0.4, 0.72, 0.8, 0), Det(0.1, 0.3, 0.2, 0.45, 0.6, 0)
    failures += check("a person in front of a bus: both stay, its driver does not",
                      deduplicate_detections([bus, walker, driver]) == [bus, walker])
    tracker.update([bus, walker], now=0.0)
    failures += check("... and both reach the phone", len(tracker.snapshot(0.0)) == 2)
    tracker = Tracker()
    both = deduplicate_detections([Det(0.2, 0.1, 0.8, 0.9, 0.9, 5), light(0.5, 1)])
    tracker.update(both, now=0.0)
    failures += check("light in front of a bus keeps its own box", len(tracker.snapshot(0.0)) == 2)

    # ---- warning for the vehicle ahead: a car of 1.8 x 1.5 m seen by a 16:9 camera ----
    from tracking import CLOSING, DANGER_SHIFT, TOO_CLOSE
    noise = np.random.default_rng(5)

    def drive(gap_at, seconds=4.0, side=0.0, cls=2, fps=28):
        """{warning level: gap at which it first came}"""
        tr, first = Tracker(), {}
        for i in range(int(seconds * fps)):
            t = i / fps
            z = gap_at(t)
            w, h, cx = 0.75 * 1.8 / z, 0.75 * 1.5 / z / 0.5625, 0.5 + 0.75 * side / z
            j = noise.normal(0, 0.012, 4) * (w, h, w, h)
            tr.update([Det(max(0, cx - w / 2 + j[0]), max(0, 0.55 - h / 2 + j[1]),
                           min(1, cx + w / 2 + j[2]), min(1, 0.55 + h / 2 + j[3]), 0.9, cls)], now=t)
            for b in tr.frame_snapshot()[1]:
                first.setdefault(b.flags >> DANGER_SHIFT, z)
        first.pop(0, None)
        return first
    calm = [drive(lambda t: 25), drive(lambda t: 9), drive(lambda t: 30 - 2 * t), drive(lambda t: 8 + 3 * t)]
    failures += check("steady gap, slow approach, pulling away: no warning", not any(calm), str(calm))
    brake = drive(lambda t: max(2.5, 20 - 0.5 * 7 * max(0, t - 1) ** 2), 3.2)      # full braking 20 m ahead
    failures += check("car ahead brakes hard: warned in time", brake.get(CLOSING, 0) > 7, str(brake))
    near = drive(lambda t: 4.0)
    failures += check("standing 4 m behind a car: too close, not closing", list(near) == [TOO_CLOSE], str(near))
    beside = drive(lambda t: max(3, 20 - 5 * t), side=3.5)
    failures += check("car in the next lane: no warning", not beside, str(beside))

    tracker = Tracker()
    for i in range(30):
        tracker.update([Det(0.0, 0.69, 0.99, 0.99, 0.8, 2)], now=i / 28)
    failures += check("our own bonnet is no car ahead", not tracker.snapshot(1.0)[0].flags >> DANGER_SHIFT)

    # ---- a person or animal right in front of us ----
    def ahead(gap_at, side_at=lambda t: 0.0, cls=0, tall=1.7, own=10.0, others=(), seconds=2.0):
        """Gap at which the first warning came, None = no warning."""
        tr = Tracker()
        tr.own_speed = own
        for i in range(int(seconds * 28)):
            t = i / 28
            z = gap_at(t)
            h, w, cx = 0.75 * tall / z / 0.5625, 0.75 * 0.5 / z, 0.5 + 0.75 * side_at(t) / z
            feet = 0.5 + 0.75 * 1.2 / z / 0.5625
            j = noise.normal(0, 0.012, 4) * (w, h, w, h)
            tr.update([Det(cx - w / 2 + j[0], max(0, feet - h + j[1]), cx + w / 2 + j[2], min(1, feet + j[3]), 0.8, cls),
                       *others], now=t)
            if any(b.cls == cls and b.flags >> DANGER_SHIFT for b in tr.frame_snapshot()[1]):
                return round(z, 1)
        return None
    got = ahead(lambda t: 30 - 10 * t)
    failures += check("person ahead at 36 km/h: warned about 2 s before", got is not None and got > 15, str(got))
    got = ahead(lambda t: 12, lambda t: 6 - 3 * t, seconds=3)
    failures += check("person steps from the side into our way: warned", got == 12, str(got))
    failures += check("dog ahead: warned", ahead(lambda t: 10, cls=16, tall=0.6) == 10)
    calm = [ahead(lambda t: 12, lambda t: 3.0), ahead(lambda t: 35), ahead(lambda t: 12, own=0.0),
            ahead(lambda t: 12, others=[Det(0.4, 0.3, 0.6, 0.95, 0.9, 3)])]
    failures += check("pavement, far away, standing still 12 m off, rider on a motorcycle: no warning",
                      calm == [None] * 4, str(calm))
    failures += check("someone right in front while we stand: warned", ahead(lambda t: 4, own=0.0) == 4)

    # ---- airplane or helicopter: the second detector confirms and names ----
    class AirDet(Det):
        __slots__ = ("heli",)

    def flying(x, heli, conf=0.8):
        d = AirDet(x, 0.1, x + 0.05, 0.13, conf, 4)
        d.heli = heli
        return d
    tracker, seen = Tracker(), []
    for i, heli in enumerate((0, 0.8, 0.7, 0, 0.8, -0.5, 0, 0)):     # one wrong name among the right ones
        tracker.update([flying(0.3 + i / 100, heli), flying(0.7, -0.8), flying(0.1, 0)], now=i / 28)
        seen.append(sorted(b.cls for b in tracker.frame_snapshot()[1]))
    failures += check("helicopter and airplane keep their names, an unconfirmed one stays hidden",
                      seen == [[4]] + [[4, 80]] * 7, str(seen))

    # ---- stopped / moving, and the box on the object's pixels (motion.py) ----
    # A filmed street: the hand shakes, one car is parked, one drives past it.
    import cv2
    from motion import SceneMotion
    from tracking import MOTION_SHIFT
    rnd = np.random.default_rng(3)

    def texture(h, w, cell):
        return cv2.resize(rnd.integers(30, 226, (h // cell + 2, w // cell + 2, 3), np.uint8), (w, h),
                          interpolation=cv2.INTER_CUBIC)
    street, skins = texture(700, 1200, 14), [texture(90, 150, 12), texture(90, 150, 11)]
    tracker, motion, states, off = Tracker(), SceneMotion(), {}, []
    for i in range(45):
        t, sx, sy = i / 30.0, int(60 + 14 * np.sin(i * 0.9)), int(60 + 9 * np.cos(i * 1.3))
        view = street[sy:sy + 540, sx:sx + 960].copy()
        spots = [(300 + 60 - sx, 300 + 60 - sy), (560 + 60 - sx + 5 * i, 120 + 60 - sy)]
        for (x, y), skin in zip(spots, skins):
            view[y:y + 90, x:x + 150] = skin
        jitter = rnd.normal(0, 3, (2, 4))       # the detector's boxes wobble by 3 px
        dets = [Det((x + j[0]) / 960, (y + j[1]) / 540, (x + 150 + j[2]) / 960, (y + 90 + j[3]) / 540, 0.9, 2)
                for (x, y), j in zip(spots, jitter)]
        tracker.update(dets, now=t, flow=motion.step(view, tracker.boxes_for_flow(), t), frame_id=i)
        fid, boxes = tracker.frame_snapshot()
        for b in boxes:
            states[b.track_id] = (b.flags >> MOTION_SHIFT) & 3
        if i > 10:
            off += [min(abs((b.x1 + b.x2) * 480 - x - 75) for x, _y in spots) for b in boxes]
    failures += check("parked car = stopped, passing car = moving, hand shaking",
                      fid == 44 and sorted(states.values()) == [1, 2], str(states))
    failures += check("boxes ride on the cars' pixels", max(off) < 4.0, f"(max {max(off):.1f} px of 960)")

    # Night, a standing camera, one car parked and one coming straight at it (it only grows).
    tracker, motion, states = Tracker(), SceneMotion(), {}
    for i in range(60):
        t = i / 30.0
        view = street[60:600, 60:1020].copy()
        w2 = int(40 * 1.2 ** t) * 2
        dets = []
        for (cx, cy, w, h), skin in zip(((250, 300, 150, 90), (650, 300, w2, int(w2 * 0.6))), skins):
            x, y = cx - w // 2, cy - h // 2
            view[y:y + h, x:x + w] = cv2.resize(skin, (w, h), interpolation=cv2.INTER_AREA)
            j = rnd.normal(0, 1, 4)
            dets.append(Det((x + j[0]) / 960, (y + j[1]) / 540, (x + w + j[2]) / 960, (y + h + j[3]) / 540, 0.9, 2))
        view = np.clip((view / 255.0) ** 1.6 * 70 + rnd.normal(0, 4, view.shape), 0, 255).astype(np.uint8)
        tracker.update(dets, now=t, flow=motion.step(view, tracker.boxes_for_flow(), t), frame_id=i)
        for b in tracker.frame_snapshot()[1]:
            states["near" if b.x1 > 0.45 else "parked"] = (b.flags >> MOTION_SHIFT) & 3
    failures += check("night: parked = stopped, coming straight at us = moving",
                      states == {"parked": 1, "near": 2}, str(states))

    # A sign: looked for in every second frame, found in two looks out of three, misread once;
    # a car drives past behind it. One steady box, the right name, its own id.
    tracker, shown, flicker = Tracker(), set(), 0
    for i in range(60):
        t = i / 30.0
        dets = [car(0.2 + t * 0.3, 0.5)]
        tracker.signs_looked = look = i % 2 == 0
        if look and i % 6:
            d = SignDet(0.58, 0.40, 0.62, 0.47, 0.6, SIGN)
            d.sign = np.full(10, 0.02)
            d.sign[7 if i == 20 else 5] = 0.82
            dets.append(d)
        tracker.update(dets, now=t)
        found = [(b.track_id, b.cls) for b in tracker.frame_snapshot()[1] if b.cls >= SIGN]
        shown.update(found)
        flicker += i > 12 and len(found) != 1
    failures += check("sign: one box with the name read most", {c for _, c in shown} == {SIGN + 5} and
                      len(shown) == 1 and not flicker, f"{shown} {flicker}")
    tracker, seen = Tracker(), 0
    for i in range(30):         # the back of a sign, a shop: nothing to show
        d = SignDet(0.58, 0.40, 0.62, 0.47, 0.8, SIGN)
        d.sign = np.array([0.5, 0.3, 0.1, 0.1])
        tracker.signs_looked = True
        tracker.update([d], now=i / 30.0)
        seen += len(tracker.frame_snapshot()[1])
    failures += check("sign without a name is not shown", seen == 0, str(seen))

    print(f"\n{'ALL TRACKING TESTS PASSED' if failures == 0 else f'{failures} FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
