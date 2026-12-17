"""Saved plates + PC settings.

Every confirmed plate (voted agreement >= CONFIRM, i.e. 2+ consistent reads) is
written to Documents/PhoneToPC/Plakalar: plakalar.csv (time;plate;country;photo)
and a JPEG of the vehicle. The same plate is not saved again within 60 s.
With auto delete on, entries older than 48 h are removed (checked hourly).
Settings (language, auto delete) live in settings.json (see paths.py).
"""
import csv
import json
import os
import threading
import time

import cv2

from paths import data_file

SETTINGS_PATH = data_file("settings.json")
STORE_DIR = os.path.join(os.path.expanduser("~"), "Documents", "PhoneToPC", "Plakalar")
CONFIRM = 0.66
REPEAT_S = 600          # same plate is not saved again within 10 min
KEEP_S = 48 * 3600


def load_settings():
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as fh:
            s = json.load(fh)
    except (OSError, ValueError):
        s = {}
    return {"language": s.get("language", "en"), "auto_delete": bool(s.get("auto_delete", False))}


def save_settings(s):
    with open(SETTINGS_PATH, "w", encoding="utf-8") as fh:
        json.dump(s, fh, ensure_ascii=False, indent=1)


class PlateStore:
    def __init__(self, folder=STORE_DIR):
        self.dir = folder
        self.csv = os.path.join(folder, "plakalar.csv")
        os.makedirs(folder, exist_ok=True)
        self.lock = threading.Lock()
        self.last = {}            # plate -> time saved
        self.auto_delete = load_settings()["auto_delete"]
        self._last_purge = 0.0

    def consider(self, rgb, tracks, now=None):
        """Save the confirmed plates of this frame's tracks (TrackOutput list)."""
        now = now or time.time()
        for t in tracks:
            if t.plate is None or t.plate[6] < CONFIRM:
                continue
            text, country = t.plate[4], t.plate[5]
            if now - self.last.get(text, 0) < REPEAT_S:
                continue
            self.last[text] = now
            self._save(text, country, rgb, (t.x1, t.y1, t.x2, t.y2), now)
        if now - self._last_purge > 3600:
            self.purge(now)

    def _save(self, text, country, rgb, box, now):
        h, w = rgb.shape[:2]
        x1, y1 = max(0, int(box[0] * w)), max(0, int(box[1] * h))
        x2, y2 = min(w, int(box[2] * w)), min(h, int(box[3] * h))
        name = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{text}.jpg"
        if x2 - x1 > 8 and y2 - y1 > 8:
            cv2.imwrite(os.path.join(self.dir, name), rgb[y1:y2, x1:x2, ::-1])
        else:
            name = ""
        with self.lock:
            new = not os.path.exists(self.csv)
            with open(self.csv, "a", newline="", encoding="utf-8") as fh:
                wr = csv.writer(fh, delimiter=";")
                if new:
                    wr.writerow(["time", "plate", "country", "photo"])
                wr.writerow([int(now), text, country, name])

    def entries(self):
        """[(unix time, plate, country, photo path or '')], newest first."""
        with self.lock:
            try:
                with open(self.csv, encoding="utf-8") as fh:
                    rows = list(csv.reader(fh, delimiter=";"))[1:]
            except OSError:
                return []
        return [(int(r[0]), r[1], r[2], os.path.join(self.dir, r[3]) if r[3] else "")
                for r in reversed(rows) if len(r) == 4]

    def purge(self, now=None):
        """Drop entries (and photos) older than 48 h when auto delete is on."""
        now = now or time.time()
        self._last_purge = now
        if not self.auto_delete:
            return 0
        keep, gone = [], 0
        for e in reversed(self.entries()):
            if now - e[0] > KEEP_S:
                gone += 1
                if e[3] and os.path.exists(e[3]):
                    os.remove(e[3])
            else:
                keep.append(e)
        if gone:
            with self.lock, open(self.csv, "w", newline="", encoding="utf-8") as fh:
                wr = csv.writer(fh, delimiter=";")
                wr.writerow(["time", "plate", "country", "photo"])
                for t, p, c, ph in keep:
                    wr.writerow([t, p, c, os.path.basename(ph)])
        return gone


if __name__ == "__main__":
    import tempfile
    import numpy as np

    class T:
        x1, y1, x2, y2 = 0.1, 0.1, 0.5, 0.5
        plate = (0, 0, 1, 1, "34CAH11", "TR", 1.0)
    d = tempfile.mkdtemp()
    s = PlateStore(d)
    s.auto_delete = False                            # whatever this PC is set to
    img = np.zeros((100, 100, 3), np.uint8)
    s.consider(img, [T()], now=1000)
    s.consider(img, [T()], now=1030)                 # within 60 s: not again
    assert len(s.entries()) == 1 and os.path.exists(s.entries()[0][3])
    s.consider(img, [T()], now=1000 + KEEP_S + 100)
    s.auto_delete = True
    assert s.purge(now=1000 + KEEP_S + 200) == 1     # the old one goes, the new stays
    assert [e[0] for e in s.entries()] == [1000 + KEEP_S + 100]
    print("PLATE STORE PASS")
