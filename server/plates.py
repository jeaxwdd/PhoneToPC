#!/usr/bin/env python3
"""
PhoneToPC - license plate reader (detect + OCR + country).

Same OCR as TrafficAI (plate_ocr.onnx = fast-plate-ocr cct_s_v2_global, MIT;
TrafficAI tried Tesseract and ML Kit first: neither read real plates).

Pipeline (own worker thread - never blocks the vision thread)
-------------------------------------------------------------
1. DETECT:  a YOLOv8n plate detector (plate_model.onnx) runs inside the vehicle
            boxes of TRACKED vehicles; the crop is letterboxed up to 416 px, so
            the detector sees the plate several times larger than in the frame.
            A plate nearer another overlapping vehicle's centre is skipped.
2. OCR:     every plate crop of one job goes through plate_ocr.onnx in ONE batch
            (128x64 RGB uint8, 10 character slots, argmax per slot).
3. COUNTRY: the model's own region head (66 regions) names the country when it
            is sure; plate_rules (TrafficAI's TR + 41 European formats) then
            validates the text under that country's rules, else the country is
            picked from the text itself (plate_rules.read_plate).
4. RESULT:  (track_id, plate box relative to the vehicle box, text, country).
            The tracker votes the readings per vehicle and moves the plate with
            the vehicle at stream rate, so the text never lags or flickers.
"""

import os
import threading
import time

import cv2
import numpy as np
import onnxruntime as _ort

from plate_rules import FORMATS, US_FORMATS, parse_plate, read_plate


# Two threads on the graphics card at once (DirectML) end in random errors and a dead process,
# also with a session each: every run and every new session goes through this one lock.
GPU = threading.Lock()


def make_session(path, provider="auto"):
    """Small helper so the plate model uses the same provider as the main one."""
    if provider == "dml":
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    elif provider == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif provider == "cpu":
        providers = ["CPUExecutionProvider"]
    else:
        providers = ["DmlExecutionProvider", "CUDAExecutionProvider",
                     "CPUExecutionProvider"]
    available = _ort.get_available_providers()
    for p in [x for x in providers if x in available] or ["CPUExecutionProvider"]:
        try:
            so = _ort.SessionOptions()
            so.log_severity_level = 3
            with GPU:
                return _ort.InferenceSession(path, sess_options=so, providers=[p])
        except Exception:
            continue
    return _ort.InferenceSession(path, providers=["CPUExecutionProvider"])


MIN_PLATE_H = 9           # plate height in frame px: below this OCR is noise
MIN_PLATE_CONF = 0.30     # plate detector score
PLATE_MODEL_SZ = 416
VEHICLE_PAD = 0.04        # grow the vehicle crop: plates sit on the box edge
OCR_W, OCR_H = 128, 64
OCR_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
OCR_MIN_CONF = 0.4        # weakest character slot (as TrafficAI)
REGION_MIN_CONF = 0.5     # trust the model's country above this

# plate_ocr.onnx region head, in its config order -> ISO code ("" = no rule set).
REGIONS = [
    "AL", "AD", "AR", "AM", "AU", "AT", "AZ", "BH", "BY", "BE", "BA", "BR", "BG", "KH", "CA", "HR",
    "CY", "CZ", "DK", "EE", "FI", "FR", "GE", "DE", "GI", "GR", "GG", "HU", "IS", "ID", "IE", "IL",
    "IT", "LV", "LI", "LT", "LU", "MY", "MT", "MX", "MD", "MC", "ME", "NL", "NZ", "MK", "NO", "PL",
    "PT", "QA", "RO", "SM", "RS", "SG", "SK", "SI", "ES", "SE", "CH", "TH", "TR", "US", "UA", "GB",
    "VN", "",
]


def plate_text(raw, region, region_conf):
    """(plate, country) from the raw OCR text and the model's region guess."""
    if region_conf >= REGION_MIN_CONF and region == "US":
        for state in US_FORMATS:                       # most specific state layout first
            p = parse_plate(raw, state)
            if p:
                return p, state
    elif region_conf >= REGION_MIN_CONF and (region == "TR" or region in FORMATS):
        p = parse_plate(raw, region)
        if p:
            return p, region
    return read_plate(raw)


class PlateReader:
    """Detect + read licence plates of tracked vehicles on a worker thread."""

    def __init__(self, weights_dir=None, provider="auto"):
        here = weights_dir or os.path.dirname(os.path.abspath(__file__))
        onnx_path = os.path.join(here, "plate_model.onnx")
        ocr_path = os.path.join(here, "plate_ocr.onnx")
        self.enabled = os.path.exists(onnx_path) and os.path.exists(ocr_path)
        self.last_ocr_ms = 0.0
        self.plates_read = 0
        self.busy = False
        if not self.enabled:
            return
        # CPU on purpose: a second DirectML session running concurrently with
        # the main detector crashes the AMD driver (access violation). 16 ms/crop.
        self.session = make_session(onnx_path, "cpu")
        self.ocr = make_session(ocr_path, "cpu")
        self.ocr_input = self.ocr.get_inputs()[0].name
        self.input_name = self.session.get_inputs()[0].name
        self.in_sz = PLATE_MODEL_SZ
        self._cv = threading.Condition()
        self._job = None            # newest (image, vehicles) waiting for the worker
        self._results = []          # readings not yet collected by take()
        threading.Thread(name="plate-ocr", target=self._loop, daemon=True).start()

    # ---- worker -----------------------------------------------------------
    def submit(self, image, vehicles):
        """vehicles: [(track_id, (x1,y1,x2,y2) normalised)]. Dropped if busy:
        the next frame is only 33 ms away, a queue would only add latency."""
        if not self.enabled or self.busy or not vehicles:
            return
        with self._cv:
            self._job = (image, vehicles)
            self.busy = True
            self._cv.notify()

    def take(self):
        """Readings finished since the last call: [(track_id, rel_box, text, country)]."""
        if not self.enabled or not self._results:
            return []
        with self._cv:
            out, self._results = self._results, []
        return out

    def _loop(self):
        while True:
            with self._cv:
                while self._job is None:
                    self._cv.wait()
                image, vehicles = self._job
                self._job = None
            try:
                found = self.read(image, vehicles)
                if found:
                    with self._cv:
                        self._results.extend(found)
            except Exception as exc:                       # never kill the worker
                print(f"[plate] read failed: {exc}")
            finally:
                self.busy = False

    # ---- detection -------------------------------------------------------
    def _detect_plate(self, crop):
        """Best plate box (x1, y1, x2, y2, conf) in crop pixels, or None."""
        h, w = crop.shape[:2]
        s = min(self.in_sz / h, self.in_sz / w)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = (self.in_sz - nh) // 2, (self.in_sz - nw) // 2
        canvas = np.full((self.in_sz, self.in_sz, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = rs
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, swapRB=False)   # frames are RGB
        with GPU:
            out = np.squeeze(self.session.run(None, {self.input_name: blob})[0])   # (5, N)
        conf = out[4]
        best = int(conf.argmax())            # (was: first anchor above 0.01)
        if conf[best] < MIN_PLATE_CONF:
            return None
        px, py, pw, ph = out[:4, best]
        x1 = max(0.0, (px - pw * 0.5 - left) / s)
        y1 = max(0.0, (py - ph * 0.5 - top) / s)
        x2 = min(float(w), (px + pw * 0.5 - left) / s)
        y2 = min(float(h), (py + ph * 0.5 - top) / s)
        if y2 - y1 < MIN_PLATE_H or x2 - x1 < 2 * MIN_PLATE_H:
            return None
        return x1, y1, x2, y2, float(conf[best])

    # ---- OCR ---------------------------------------------------------------
    def _ocr(self, plates):
        """(plate, country) per crop, one batched model run; (None, '') if unread."""
        batch = np.stack([cv2.resize(p, (OCR_W, OCR_H),          # RGB in, as the model wants
                                     interpolation=cv2.INTER_LINEAR) for p in plates])
        with GPU:
            chars, regions = self.ocr.run(None, {self.ocr_input: batch})
        out = []
        for probs, reg in zip(chars, regions):
            best = probs.argmax(axis=1)
            keep = [i for i, k in enumerate(best) if OCR_ALPHABET[k] != "_"]
            if not keep or min(probs[i, best[i]] for i in keep) < OCR_MIN_CONF:
                out.append((None, ""))
                continue
            raw = "".join(OCR_ALPHABET[best[i]] for i in keep)
            r = int(reg.argmax())
            out.append(plate_text(raw, REGIONS[r], float(reg[r])))
        return out

    # ---- one job ---------------------------------------------------------------
    def read(self, frame, vehicles, now=None):
        """[(track_id, (rx1, ry1, rx2, ry2) relative to the vehicle box, text, country)]."""
        if not self.enabled or not vehicles:
            return []
        t0 = time.perf_counter()
        fh, fw = frame.shape[:2]
        found = []          # (track_id, rel, plate crop)
        for track_id, (nx1, ny1, nx2, ny2) in vehicles:
            pad_w, pad_h = (nx2 - nx1) * VEHICLE_PAD, (ny2 - ny1) * VEHICLE_PAD
            px1, py1 = max(0, int((nx1 - pad_w) * fw)), max(0, int((ny1 - pad_h) * fh))
            px2, py2 = min(fw, int((nx2 + pad_w) * fw)), min(fh, int((ny2 + pad_h) * fh))
            if px2 - px1 < 40 or py2 - py1 < 30:
                continue
            crop = frame[py1:py2, px1:px2]
            hit = self._detect_plate(crop)
            if hit is None:
                continue
            x1, y1, x2, y2, _conf = hit
            # Overlapping vehicles: a plate whose centre is also inside another
            # vehicle's box, nearer to that box's centre, is the neighbour's.
            pcx, pcy = (px1 + (x1 + x2) * 0.5) / fw, (py1 + (y1 + y2) * 0.5) / fh
            mine = (pcx - (nx1 + nx2) * 0.5) ** 2 + (pcy - (ny1 + ny2) * 0.5) ** 2
            if any(o != track_id and ox1 <= pcx <= ox2 and oy1 <= pcy <= oy2
                   and (pcx - (ox1 + ox2) * 0.5) ** 2 + (pcy - (oy1 + oy2) * 0.5) ** 2 < mine
                   for o, (ox1, oy1, ox2, oy2) in vehicles):
                continue
            # margin as TrafficAI: a tight detector box cuts the first/last glyph
            mx, my = (x2 - x1) * 0.08, (y2 - y1) * 0.20
            plate = crop[max(0, int(y1 - my)):int(y2 + my), max(0, int(x1 - mx)):int(x2 + mx)]
            # plate box relative to the (unpadded) vehicle box
            vw, vh = max(1e-6, nx2 - nx1), max(1e-6, ny2 - ny1)
            rel = (((px1 + x1) / fw - nx1) / vw, ((py1 + y1) / fh - ny1) / vh,
                   ((px1 + x2) / fw - nx1) / vw, ((py1 + y2) / fh - ny1) / vh)
            found.append((track_id, rel, plate))
        results = []
        if found:
            reads = self._ocr([p for _t, _r, p in found])
            for (track_id, rel, _p), (text, country) in zip(found, reads):
                if not text:
                    continue
                results.append((track_id, rel, text, country))
                self.plates_read += 1
        self.last_ocr_ms = (time.perf_counter() - t0) * 1000.0
        return results
