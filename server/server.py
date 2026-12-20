#!/usr/bin/env python3
"""
PhoneToPC - ultra-low-latency UDP object detection server.

Wire protocol (must stay in sync with the Android app)
------------------------------------------------------
Android -> PC : one colour JPEG frame (960 wide, screen aspect, q60, ~25-60 KB) split into
                <=1300-byte datagrams. Every datagram starts with an 8-byte header
                (network byte order, big-endian):
                    [frame_id: uint32][chunk_index: uint16][total_chunks: uint16]
                Chunk 0 carries the JPEG SOI marker (FF D8) in its payload.

PC -> Android : tracked boxes streamed at 120 Hz, one datagram each (see
                encode_reply): header, N boxes of 9 float32 (geometry, conf,
                class, track id + flags, velocity), then the plate records.
                Always <= 1240 bytes, so it never fragments, not even inside
                Tailscale's 1280-byte tunnel MTU. N == 0 is a heartbeat.

Why big-endian? Python's struct has no native float32 big-endian mode, and the
phone would need a branch for every field. Network byte order + one vectorised
byteswap on each side is faster on both ends and removes any ambiguity.

Threads
-------
* Socket thread  : recvfrom() -> arrival buffer -> frame reassembly -> frame slot
* Vision thread  : frame slot -> JPEG decode -> YOLO -> result slot
* Sender thread  : result slot -> binary UDP send
The main thread only prints statistics and owns the optional preview window.

Both slots keep ONLY the newest item (Zero-Queue). A slow frame never delays a
newer one and an incomplete frame is dropped the moment a newer frame_id shows.
"""

import argparse
import os
import socket
import struct
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

import video
from lights import light_state
from motion import SceneMotion
from tracking import AIRPLANE, box_iou, Tracker, FLAG_ESTIMATED, FLAG_PAIRED, TRAFFIC_LIGHT, deduplicate_detections
from plates import GPU, PlateReader

# Modern dashboard (optional, falls back to legacy ui.py)
try:
    import ui_modern as dashboard_ui
    USE_MODERN_UI = True
except Exception:
    try:
        import ui as dashboard_ui
        USE_MODERN_UI = False
    except Exception:
        dashboard_ui = None
        USE_MODERN_UI = False

CHUNK_HEADER = struct.Struct(">IHH")   # frame_id u32, chunk_index u16, total_chunks u16
CHUNK_SIZE = 1300                      # max bytes the phone sends per datagram
HEADER_SIZE = 8
MAX_CHUNKS = 160                       # 160 x 1200 B = 192 KB: room for a detailed 960-wide colour q60 frame
                                       # frame is 15-30 KB (~20 chunks); busy scenes can
                                       # climb, so keep some headroom.
# The phone adds this behind a picture while its "Person" button is on: analyse the people
# (people.py), show nothing else. A JPEG itself always ends in FF D9. Stateless, so a lost picture or a restart changes nothing.
PEOPLE_MARK = b"PPL"
NIGHT_MARK = b"NGT"                    # comes first: very dark, the phone brightened it
SOI_MARKER = b"\xff\xd8"               # JPEG Start-Of-Image: proves chunk 0 is genuine (video: video.START)
MIN_JPEG_BYTES = 64
MAX_JPEG_BYTES = 256 * 1024

# Reply (PC -> phone), network byte order:
#   [frame_id u32][stream_seq u32][box_count u16][plate_count u16]
#   box_count  x 9 float32: x1, y1, x2, y2, conf, class_id, meta, vx, vy
#   plate_count x record  : [box_index u8][rx1 ry1 rx2 ry2 u8 (x/255 of the
#                           vehicle box)][agreement u8 %][len u8][text][len u8][country]
# meta = flags * 65536 + track_id (exact in float32; flag bits 2-3 = colour of a
# traffic light: 0 unknown, 1 red, 2 yellow, 3 green; bits 4-5 = vehicle: 0 unknown,
# 1 stopped, 2 moving). Boxes are where the objects are ON frame_id; the phone finds
# them again in the picture it is showing (BoxFollower.kt). vx/vy: normalised units/s,
# so the phone can move a box between packets on the PC's own motion estimate.
REPLY_HEADER = struct.Struct(">IIHH")
REPLY_HEADER_SIZE = 12
DETECTION_FIELDS = 9
DETECTION_SIZE = DETECTION_FIELDS * 4  # 36 bytes
MAX_DETECTIONS = 28
MAX_PLATES = 8
# Tailscale's tunnel MTU is 1280 (minus 28 B IP/UDP): stay below it, always.
REPLY_MAX_BYTES = 1240
# Streamed box rate. 120 Hz gives the phone a fresh prediction every other
# display frame, so a box never has to be extrapolated by the renderer.
STREAM_HZ = 120.0        # how often it looks for a new answer; unchanged boxes are not sent again

# Vision scheduling. The vision thread does NOT take the newest frame blindly: it
# starts the next inference only when the camera's frame *pacing* says a new frame
# is about to exist (arrival + 1/FPS). Taking the newest frame right after finishing
# meant losing one whole frame interval per inference (the frame that arrived while
# the previous one was being processed was already too old), which showed up as
# "stream 120 Hz but YOLO 48/s at 60 FPS capture". With pacing the steady state is
# inference rate = capture rate. If inference is slower than capture the newest frame
# is taken immediately, so nothing piles up (zero-queue is preserved).
DEFAULT_FRAME_HZ = 60.0      # assumed camera rate until the arrivals tell us better
FRAME_HZ_MAX = 120.0         # sanity clamp for the measured arrival rate
PACE_SLACK_NS = 2_000_000    # 2 ms head start: arrive just before the frame, not after
STARVE_NS = 80_000_000       # no new frame for 80 ms: stop pacing, go back to polling

# Image / tensor tuning (see _preprocess and tests/bench_detection.py)
# The frame is NOT squeezed into a square any more: a 4:3 picture keeps its aspect
# and is padded (letterboxed) to imgsz x imgsz, which is what YOLO was trained on
# and what keeps a person's proportions - and therefore a person's box - correct.
LETTERBOX_DEFAULT = True
# fp16 input halves the tensor that has to be built and uploaded to the GPU on
# every frame. It is NOT free on the CPU (no AVX512-FP16 here: measured ~7 ms
# slower) and a graph without a leading Cast rejects it outright, so it is off by
# default and only enabled for GPU providers or with --half.
HALF_DEFAULT = False
# Letterbox pad value: the average brightness of a phone street frame. A black pad
# is a hard edge the network can react to; grey blends into sky and road alike.
PAD_VALUE = 114
# Input normalisation. The ultralytics ONNX metadata (`args`) carries what the
# export expects: with a float image it is `img/255`, unless a training run used
# mean/std, in which case the values are written there too. The first version of
# this file ASSUMED no normalisation - wrong for an export that was trained with
# /255 only: the tensor then arrives ~2.6x too bright and the network answers with
# boxes scaled by the same factor (real people detected, boxes 72x too big, so no
# usable box survived). The values are read from the model, never guessed.
DEFAULT_MEAN = (0.0, 0.0, 0.0)
DEFAULT_STD = (255.0, 255.0, 255.0)       # img / 255

# Frame ids restart at 1 whenever the app reconnects, so the server must tell a
# restarted stream from a late straggler. Three independent signals are used:
#   * the sender address/port changed  (a new DatagramSocket -> new source port)
#   * no complete frame for RESTART_IDLE_NS (the stream stopped and came back)
#   * the id is more than RESTART_GAP behind the newest delivered one
RESTART_GAP = 300
RESTART_IDLE_NS = 750_000_000

# A partially received frame older than this is discarded (its last chunk is lost).
STALL_TIMEOUT_NS = 500_000_000


class Frame:
    """A fully reassembled picture plus what is needed to answer it."""

    __slots__ = ("frame_id", "jpeg", "addr", "arrival_ns", "picture")

    def __init__(self, frame_id, jpeg, addr, arrival_ns):
        self.frame_id = frame_id
        self.jpeg = jpeg
        self.addr = addr
        self.arrival_ns = arrival_ns
        self.picture = None         # jpeg is an H.264 frame: this is what it decoded to


class Detection:
    __slots__ = ("x1", "y1", "x2", "y2", "conf", "cls", "light", "heli", "sign")

    def __init__(self, x1, y1, x2, y2, conf, cls):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.conf = conf
        self.cls = cls
        self.light = 0          # lit lamp of a traffic light (lights.RED...)
        self.heli = 0.0         # something that flies: > 0 helicopter, < 0 airplane (SkyDetector)


class Reply:
    """Detection result for one frame plus the sender it must go back to."""

    __slots__ = ("frame_id", "addr", "detections", "arrival_ns")

    def __init__(self, frame_id, addr, detections, arrival_ns=0):
        self.frame_id = frame_id
        self.addr = addr
        self.detections = detections
        self.arrival_ns = arrival_ns


class LatestSlot:
    """Mailbox holding only the newest value.

    put() never blocks and never fails - the previous value is simply discarded,
    which is exactly the "keep only the latest frame" semantics we need.
    The lock is held for two assignments, never across a decode or a syscall.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._value = None

    def put(self, value):
        with self._lock:
            self._value = value

    def waiting(self):
        return self._value is not None

    def take(self):
        with self._lock:
            value = self._value
            self._value = None
        return value


class FpsMeter:
    """Measures events per second over a 1-second window."""

    def __init__(self):
        self._lock = threading.Lock()
        self._count = 0
        self._t0 = time.perf_counter()
        self.fps = 0.0

    def tick(self):
        with self._lock:
            self._count += 1

    def sample(self):
        with self._lock:
            now = time.perf_counter()
            dt = now - self._t0
            if dt >= 1.0:
                self.fps = self._count / dt
                self._count = 0
                self._t0 = now
            return self.fps

    def rate(self):
        """Current value computed over the elapsed window WITHOUT resetting it
        (used by the status line so several meters stay in sync)."""
        with self._lock:
            dt = time.perf_counter() - self._t0
            if dt <= 0:
                return 0.0
            return self._count / dt


class Stats:
    """Simple counters. Only the vision thread writes the latency lists and only
    the main thread reads them, so they need no locking."""

    def __init__(self):
        self.pkts = 0
        self.nbytes = 0
        self.frames = 0
        self.dropped = 0            # incomplete / missing frames abandoned
        self.bad = 0                # malformed header / JPEG
        self.stale = 0              # chunks of already-abandoned frames
        self.replies = 0
        self.superseded = 0         # frames/replies skipped because a newer one existed
        self.predicted = 0          # tracker snapshots streamed to the phone
        self.det_fps = 0.0          # YOLO results per second (set by the vision thread)
        self.kbps = 0.0             # incoming video rate, KB/s (set by the receiver)
        self._fps_window_t = 0.0
        self._fps_window_n = 0
        self._speed_window_t = 0.0
        self._speed_window_bytes = 0
        self.last_decode_ms = 0.0
        self.last_infer_ms = 0.0
        self.last_plate_ms = 0.0
        self.last_frame_bytes = 0
        self.last_detections = 0
        self.last_addr = None
        self.latency_ms = []        # rolling server-side e2e (first chunk -> inference done)

    @staticmethod
    def _push(bucket, value):
        bucket.append(value)
        if len(bucket) > 240:
            del bucket[: len(bucket) - 240]

    def add_latency(self, ms):
        self._push(self.latency_ms, ms)

    def tick_detection(self):
        """Count one processed frame and update the detection rate once a second."""
        now = time.perf_counter()
        if self._fps_window_t == 0.0:
            self._fps_window_t = now
        self._fps_window_n += 1
        dt = now - self._fps_window_t
        if dt >= 1.0:
            self.det_fps = self._fps_window_n / dt
            self._fps_window_n = 0
            self._fps_window_t = now

    def add_bytes(self, n):
        """Count received bytes and update the KB/s figure once a second."""
        now = time.perf_counter()
        if self._speed_window_t == 0.0:
            self._speed_window_t = now
        self._speed_window_bytes += n
        dt = now - self._speed_window_t
        if dt >= 1.0:
            self.kbps = self._speed_window_bytes / dt / 1024.0
            self._speed_window_bytes = 0
            self._speed_window_t = now

    def avg(self, bucket):
        return sum(bucket) / len(bucket) if bucket else 0.0

    def p95(self, bucket):
        if not bucket:
            return 0.0
        ordered = sorted(bucket)
        return ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]


class OnnxBackend:
    """YOLOv8n exported to ONNX, executed by ONNX Runtime (DirectML/CUDA/CPU)."""

    def __init__(self, model_path, imgsz, providers, box_threshold, iou_threshold,
                 letterbox=LETTERBOX_DEFAULT, half=None):
        import numpy as np
        import onnxruntime as ort

        self.np = np
        self.box_threshold = float(box_threshold)
        self.iou_threshold = float(iou_threshold)
        self.name = "ONNX"
        # Letterbox: keep the 4:3 aspect inside the square input (see _preprocess).
        self.letterbox = bool(letterbox)
        # Placeholder output mapping, replaced by _compute_output_map() below.
        self.out_w = self.out_h = 1.0
        self.x_off = self.y_off = 0.0

        available = ort.get_available_providers()
        requested = [p for p in providers if p in available]
        if not requested:
            requested = ["CPUExecutionProvider"]
        if "CPUExecutionProvider" not in requested:
            requested.append("CPUExecutionProvider")

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = True
        so.enable_cpu_mem_arena = True
        so.intra_op_num_threads = 2   # keep a core for the socket thread

        session = None
        error = None
        for idx, provider in enumerate(requested):
            try:
                with GPU:
                    session = ort.InferenceSession(model_path, sess_options=so, providers=[provider])
                self.name = provider.replace("ExecutionProvider", "")
                if idx:
                    self.name += " (fallback)"
                break
            except Exception as exc:  # driver / GPU problem -> try the next provider
                error = exc
                print(f"[vision] provider {provider} not usable: {exc}")
        if session is None:
            raise RuntimeError(f"cannot create ONNX session: {error}")

        self.session = session
        node = session.get_inputs()[0]
        self.input_name = node.name
        self.dynamic_input = any(not isinstance(d, int) for d in node.shape)
        self.input_dtype = np.float16 if node.type == "tensor(float16)" else np.float32
        # Half precision is only a *wire* format for the first node. GPU EP wins
        # (halves the upload); CPU loses (measured slower) unless asked for. If a
        # graph rejects fp16 input, the first run falls back to fp32 for good.
        # A stock export takes fp32 input: feeding it fp16 only raised an error on
        # every start before falling back. fp16 is used when the graph wants it.
        if half is None:
            half = False
        self.half = bool(half) and self.input_dtype == np.float32
        self._converted = dict()          # (w, h) -> (out_w, out_h, x_off, y_off, r)
        self.out_w = self.out_h = 1.0
        self.x_off = self.y_off = 0.0
        self.scale = 1.0
        self.src_w = self.src_h = 1.0
        # Normalisation read from the export metadata (never guessed).
        self.mean, self.std, self.norm_256 = self._read_normalisation()
        # The export size is authoritative: a 320 model rejects 416x416 input.
        self.imgsz = imgsz
        if len(node.shape) == 4 and isinstance(node.shape[2], int):
            self.imgsz = int(node.shape[2])
            if imgsz and imgsz != self.imgsz:
                print(f"[vision] model input is {self.imgsz}x{self.imgsz}, using that instead of --imgsz {imgsz}")
        # ultralytics exports take RGB (its own preprocess flips OpenCV's BGR to
        # RGB before the network). The old one-frame "calibration" guessed this
        # from two confidences and could pick either on a colour frame.
        self.model_wants_bgr = False
        out_shape = session.get_outputs()[0].shape
        self.anchors = out_shape[2] if len(out_shape) == 3 and isinstance(out_shape[2], int) else 8400
        print(f"[vision] ONNX input={node.shape} output={out_shape} anchors={self.anchors} "
              f"size={self.imgsz}")
        self._warmup()
        how = ("letterbox (aspect kept, padded)" if self.letterbox
               else "stretch (4:3 squeezed into the square input)")
        print(f"[vision] input {how}, {'fp16' if self.half else 'fp32'} tensor, "
              f"normalise /{256 if self.norm_256 else 255} "
              f"mean={tuple(round(m, 3) for m in self.mean)} std={tuple(round(s_, 3) for s_ in self.std)}")

    def _read_normalisation(self):
        """(mean, std) the export expects, from the ONNX metadata `args`/`imgsz`.

        ultralytics writes the prediction arguments into the model:
            {'imgsz': 416, ..., 'half': False, ...}
        plus the dataset mean/std ONLY when training changed them. A stock
        yolov8n export therefore means: pixels / 255, no mean, no std.
        """
        try:
            import ast

            meta = self.session.get_modelmeta().custom_metadata_map
            raw = meta.get("args")
            carried = ast.literal_eval(raw) if raw else {}
            if not isinstance(carried, dict):
                carried = {}
        except Exception:
            carried = {}
        mean = carried.get("mean") or DEFAULT_MEAN
        std = carried.get("std") or DEFAULT_STD
        norm_256 = bool(carried.get("normalize_256", False))
        try:
            mean = tuple(float(v) for v in mean)[:3]
            std = tuple(float(v) for v in std)[:3]
        except (TypeError, ValueError):
            mean, std = DEFAULT_MEAN, DEFAULT_STD
        if len(mean) != 3:
            mean = DEFAULT_MEAN
        if len(std) != 3:
            std = DEFAULT_STD
        return mean, std, norm_256

    def class_names(self):
        """COCO names embedded in the ONNX metadata by the ultralytics export.
        Falls back to numeric ids, so a label is never wrong - just generic."""
        try:
            import ast
            import json

            meta = self.session.get_modelmeta().custom_metadata_map
            raw = meta.get("names")
            if raw:
                try:
                    # ultralytics stores a Python dict literal: {0: 'person', ...}
                    names = ast.literal_eval(raw)
                except (ValueError, SyntaxError):
                    names = json.loads(raw)
                if isinstance(names, dict) and names:
                    return [str(v) for _, v in sorted(names.items(), key=lambda kv: int(kv[0]))]
                if isinstance(names, (list, tuple)) and names:
                    return [str(v) for v in names]
        except Exception:
            pass
        return [f"class {i}" for i in range(80)]

    def _run(self, tensor):
        try:
            with GPU:
                out = self.session.run(None, {self.input_name: tensor})[0]
        except Exception as exc:
            if not self.half:
                raise
            # A graph that cannot take fp16 input: fall back once and stay there.
            print(f"[vision] fp16 input rejected ({exc}); using fp32")
            self.half = False
            with GPU:
                out = self.session.run(None, {self.input_name: tensor.astype(self.input_dtype)})[0]
        out = self.np.asarray(out)
        # Squeeze the batch: some exports give (1, 84, N) and some (84, N).
        return out[0] if out.ndim == 3 else out

    def _warmup(self):
        import numpy as np

        # Two passes: the first one builds GPU kernels / JIT plans, the second
        # one touches the real data path. After this, per-frame cost is stable.
        dummy = np.zeros((1, 3, self.imgsz, self.imgsz), np.float32)
        self._run(dummy)
        self._run(dummy)

    def _compute_output_map(self, src_w, src_h):
        """Geometry from model input pixels back to the SENT frame (0..1).

        letterbox: the frame was scaled by `r` and placed at (pad_x, pad_y), so a
                   model box is mapped back as (x - pad)/r. Nothing is squeezed.
        stretch  : the square input IS the frame, so a plain 1/imgsz scale applies
                   (this keeps --no-letterbox working as the old path did).
        """
        key = (src_w, src_h)
        cached = self._converted.get(key)
        if cached is not None:
            return cached
        size = float(self.imgsz)
        if self.letterbox:
            r = min(size / src_w, size / src_h)
            out_w, out_h = src_w * r, src_h * r
            off_x, off_y = (size - out_w) * 0.5, (size - out_h) * 0.5
        else:
            r, out_w, out_h, off_x, off_y = 1.0, size, size, 0.0, 0.0
        mapped = (out_w, out_h, off_x, off_y, r)
        if len(self._converted) > 8:
            self._converted.clear()          # resolution changes are rare
        self._converted[key] = mapped
        return mapped

    def _preprocess(self, rgb, to_bgr: bool, shape=None):
        """RGB uint8 (H,W,3) -> NCHW tensor of the model's input size.

        IMPORTANT: ultralytics' ONNX export does NOT include normalisation, so
        the model expects pixels scaled to 0..1 - NOT ImageNet mean/std. A stock
        yolov8n export was trained on BGR; custom exports may want RGB, which is
        why the caller can choose the channel order.

        With letterbox on (the default) the frame keeps its aspect ratio and is
        padded to a square - the same thing ultralytics' LetterBox does for
        training: a person's proportions survive, so the network recognises people
        and vehicles at the same rate as in training, and the box it returns is
        where the object really is. Without it the 4:3 picture is squeezed into a
        square (the old behaviour), which distorts every object by 1.33x.
        """
        np = self.np
        import cv2

        size = self.imgsz
        src_h, src_w = rgb.shape[:2]
        if not shape:
            if not self.letterbox:
                resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
            else:
                r = min(size / src_w, size / src_h)
                new_w, new_h = max(1, int(round(src_w * r))), max(1, int(round(src_h * r)))
                resized_img = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                canvas = np.full((size, size, 3), PAD_VALUE, np.uint8)
                top, left = (size - new_h) // 2, (size - new_w) // 2
                canvas[top:top + new_h, left:left + new_w] = resized_img
                resized = canvas
        else:
            resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)

        # HWC -> CHW first (a contiguous, writable layout), then scale in place:
        # no second full-size temporary. Order does not matter for the model.
        if to_bgr:
            x = resized[:, :, ::-1].transpose(2, 0, 1)
        else:
            x = resized.transpose(2, 0, 1)
        tensor = np.ascontiguousarray(x, dtype=np.float32).reshape((1, 3, size, size))
        # Values the export was trained with: x/255, then (x - mean)/std per channel.
        # A grayscale frame has the same value in all three channels, so a
        # channel-wise mean/std would still keep it gray - but doing it per channel
        # makes the result identical to what ultralytics does on a colour image.
        # The export's metadata says plain /255 (std 255). ultralytics' *predict*
        # path on an image does exactly that, so this reproduces the reference.
        div = np.float32(256.0 if self.norm_256 else 255.0)
        tensor *= np.float32(1.0) / div
        mean = self.mean
        std = self.std
        if mean != (0.0, 0.0, 0.0) or std != (255.0, 255.0, 255.0):
            m = np.asarray(mean, np.float32).reshape(1, 3, 1, 1) / div
            s = np.asarray(std, np.float32).reshape(1, 3, 1, 1) / div
            tensor -= m
            tensor /= s
        if self.half:
            tensor = tensor.astype(np.float16)
        return tensor

    def _best_confidence(self, detections):
        return max((d.conf for d in detections), default=0.0)

    def run(self, rgb):
        src_h, src_w = rgb.shape[:2]
        self.src_w, self.src_h = float(src_w), float(src_h)
        self._set_output_map(src_w, src_h)
        return self._postprocess(self._run(self._preprocess(rgb, self.model_wants_bgr)))

    def _set_output_map(self, src_w, src_h):
        self.out_w, self.out_h, self.x_off, self.y_off, self.scale = \
            self._compute_output_map(src_w, src_h)

    def _postprocess(self, raw):
        """raw shape (84, anchors): rows 0..3 = cx,cy,w,h in INPUT pixels,
        rows 4..83 = class scores. Returns Detection list in 0..1 space of the
        sent frame (letterbox padding removed, aspect preserved)."""
        np = self.np
        import cv2

        raw = np.asarray(raw)
        if raw.shape[0] == 4:
            # Non-YOLOv8 layouts put the class scores before the boxes; the export
            # here is (84, N). Be loud rather than return nonsense boxes.
            raise RuntimeError(f"unexpected ONNX output layout {raw.shape}")
        cls_scores = raw[4:]
        best = cls_scores.max(axis=0)
        idx = np.flatnonzero(best > self.box_threshold)
        if idx.size == 0:
            return []

        box = raw[:4, idx]
        cls_ids = cls_scores[:, idx].argmax(axis=0)
        confs = cls_scores[cls_ids, idx]

        # Model pixels -> frame pixels (subtract the pad, divide by the scale).
        # Model pixels -> frame pixels (subtract the pad, divide by the scale),
        # then normalise to 0..1 over the SENT frame. out_w/out_h are the size of
        # the letterboxed picture in model pixels, so they divide by the scale too.
        k = np.float32(self.scale)
        pad_x = np.float32(self.x_off)
        pad_y = np.float32(self.y_off)
        norm_x = np.float32(1.0) / np.float32(self.src_w)
        norm_y = np.float32(1.0) / np.float32(self.src_h)
        cx = (box[0] - pad_x) / k * norm_x
        cy = (box[1] - pad_y) / k * norm_y
        hw = box[2] * np.float32(0.5) / k * norm_x
        hh = box[3] * np.float32(0.5) / k * norm_y
        x1 = np.clip(cx - hw, 0.0, 1.0)
        y1 = np.clip(cy - hh, 0.0, 1.0)
        x2 = np.clip(cx + hw, 0.0, 1.0)
        y2 = np.clip(cy + hh, 0.0, 1.0)

        keep = nms_numpy(np, x1, y1, x2, y2, confs, self.iou_threshold)
        return [Detection(float(x1[j]), float(y1[j]), float(x2[j]), float(y2[j]),
                          float(confs[j]), int(cls_ids[j])) for j in keep]


class UltralyticsBackend:
    """Fallback: run the .pt model directly through ultralytics (PyTorch)."""

    def __init__(self, model, imgsz, box_threshold, iou_threshold, device):
        from ultralytics import YOLO

        self.model = YOLO(model)
        self.imgsz = imgsz
        self.box_threshold = float(box_threshold)
        self.iou_threshold = float(iou_threshold)
        self.device = device
        self.name = f"Ultralytics ({device})"
        self._warmup()

    def _warmup(self):
        import numpy as np

        dummy = np.zeros((self.imgsz, self.imgsz, 3), np.uint8)
        for _ in range(2):
            self.model.predict(dummy, imgsz=self.imgsz, conf=self.box_threshold,
                               device=self.device, verbose=False)

    def run(self, rgb):
        import numpy as np

        result = self.model.predict(
            np.ascontiguousarray(rgb[:, :, ::-1]),  # ultralytics expects BGR
            imgsz=self.imgsz, conf=self.box_threshold, iou=self.iou_threshold,
            device=self.device, verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        scale = np.float32(1.0) / np.float32(self.imgsz)
        xyxy = boxes.xyxy.cpu().numpy() * scale
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        return [Detection(*map(float, b), float(c), int(k)) for b, c, k in zip(xyxy, conf, cls)]


class MockBackend:
    """No model, no download: one box that follows scene brightness. Use it to
    verify the whole UDP path in seconds before touching YOLO."""

    name = "MOCK"

    def __init__(self, imgsz):
        self.imgsz = imgsz

    def run(self, rgb):
        small = rgb[::16, ::16, 1]            # coarse green-channel sample
        lum = max(0.05, min(0.90, float(small.mean()) / 255.0))
        w = 0.45
        return [Detection(lum - w / 2, 0.30, lum + w / 2, 0.75, lum, 0)]


def nms_numpy(np, x1, y1, x2, y2, confs, iou_threshold):
    """Greedy non-maximum suppression on normalised xyxy boxes."""
    order = np.argsort(-confs)
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        w = np.clip(xx2 - xx1, 0.0, None)
        h = np.clip(yy2 - yy1, 0.0, None)
        inter = w * h
        union = (x2[i] - x1[i]) * (y2[i] - y1[i]) + (x2[rest] - x1[rest]) * (y2[rest] - y1[rest]) - inter
        order = rest[inter / np.maximum(union, 1e-9) <= iou_threshold]
    return keep


def prepare_engine(args):
    """Create the backend and force all one-time costs (export, GPU init, JIT,
    buffer allocation) to happen BEFORE the first packet arrives."""
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

    if args.engine == "mock":
        return MockBackend(args.imgsz)

    import cv2
    import numpy as np

    np.seterr(divide="ignore", invalid="ignore")
    cv2.setNumThreads(1)   # no busy-waiting OpenCV pool stealing the GIL

    from pathlib import Path

    weights = Path(args.weights)
    if not weights.exists() and weights.name == "yolov8s.onnx" and Path("yolov8n.onnx").exists():
        print("[model] yolov8s.onnx not found - using yolov8n.onnx "
              "(export: py -3.12 -c \"from ultralytics import YOLO; "
              "YOLO('yolov8s.pt').export(format='onnx', imgsz=640)\")")
        weights = Path("yolov8n.onnx")
    if args.engine == "ultralytics":
        return UltralyticsBackend(str(weights), args.imgsz, args.box_threshold,
                                  args.nms_iou, args.device)

    if not weights.exists():
        try:
            from ultralytics import YOLO
        except ImportError:
            raise SystemExit(f"{weights} not found and ultralytics is not installed.\n"
                             f"Run: pip install ultralytics   (then start server.py again)")
        print(f"[model] {weights} missing - exporting YOLOv8n -> ONNX (one time, ~30 s)...")
        produced = Path(YOLO(weights.stem + ".pt").export(
            format="onnx", imgsz=args.imgsz or 640, opset=17, simplify=True, nms=False, dynamic=False))
        if produced != weights:
            produced.replace(weights)

    if args.provider == "dml":
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    elif args.provider == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif args.provider == "cpu":
        providers = ["CPUExecutionProvider"]
    else:  # auto: DirectML (Windows) -> CUDA (Linux) -> CPU
        providers = ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

    return OnnxBackend(str(weights), args.imgsz, providers, args.box_threshold, args.nms_iou,
                       letterbox=args.letterbox, half=args.half)


class SkyDetector:
    """Airplane or helicopter? The main model (COCO) sees both well but calls both "airplane", and
    now and then a road sign too. A second YOLOv8 (trained on Open Images, cut down to what flies by
    tools/export_sky.py) confirms and names them: det.heli > 0 helicopter, < 0 airplane, 0 not asked.
    It looks at every EVERYth frame, and at each one while something in the sky has no sure name.
    The other things it knows (bird, kite, balloon...) keep it from calling those a plane."""

    EVERY = 5
    MIN_CONF = 0.40
    NAMES = {"airplane": -1, "helicopter": 1}

    def __init__(self, args):
        self.engine = prepare_engine(argparse.Namespace(**{
            **vars(args), "engine": "onnx", "weights": "sky.onnx", "imgsz": None, "box_threshold": 0.25}))
        self.names = self.engine.class_names()
        self.count = 0

    def add(self, rgb, detections, asked):
        """The main model's detections with everything that flies named, missed ones added."""
        self.count += 1
        if not asked and self.count % self.EVERY:
            return detections
        planes = [d for d in detections if d.cls == AIRPLANE]
        for d in self.engine.run(rgb):
            side = self.NAMES.get(self.names[d.cls], 0)
            if d.conf < self.MIN_CONF:
                continue
            same = [p for p in planes if box_iou(p, d) > 0.3]
            for p in same:
                p.heli = side * d.conf
                if not side:                    # a bird or a kite after all
                    detections = [o for o in detections if o is not p]
            if side and not same:
                d.cls, d.heli = AIRPLANE, side * d.conf
                detections = detections + [d]
        return detections


def make_analyzer(args):
    from people import PeopleAnalyzer
    return PeopleAnalyzer(lambda weights, threshold: prepare_engine(argparse.Namespace(**{
        **vars(args), "engine": "onnx", "weights": weights, "imgsz": None, "box_threshold": threshold})))


def load_class_names(engine):
    """Labels for the server preview window. Read from the model itself so no
    extra download (and no PyTorch dependency) is needed."""
    names = getattr(engine, "class_names", None)
    if callable(names):
        names = names()
    if names:
        return list(names)
    try:
        from ultralytics import YOLO

        return list(YOLO("yolov8n.pt").names.values())
    except Exception:
        return None


def more_contrast(rgb):
    """Picture of a very dark street for the detector: +5 to 10 % more objects found."""
    import cv2

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


class JpegDecoder:
    """TurboJPEG decodes 416x312 in ~0.2-0.5 ms; cv2.imdecode is the fallback.

    Library lookup order:
      1. TURBOJPEG_LIB env var (set it if you installed a standalone build),
      2. the libturbojpeg bundled with OpenCV 4.x (required by requirements.txt),
      3. automatic search by PyTurboJPEG.
    """

    def __init__(self, use_turbojpeg):
        self.mode = "opencv.imdecode"
        self.decoder = None
        if not use_turbojpeg:
            return
        try:
            from turbojpeg import TurboJPEG
        except ImportError:
            print("[jpeg] PyTurboJPEG not installed; using cv2.imdecode")
            return

        candidates = []
        if os.environ.get("TURBOJPEG_LIB"):
            candidates.append(os.environ["TURBOJPEG_LIB"])
        candidates.append(None)   # let PyTurboJPEG search by itself
        for lib in candidates:
            try:
                self.decoder = TurboJPEG(lib_path=lib)
                self.mode = f"TurboJPEG {self.decoder.version}"
                return
            except Exception:
                self.decoder = None
        print("[jpeg] libturbojpeg not found (OpenCV 4.x ships one; OpenCV 5 does not). "
              "Using cv2.imdecode - still fast enough at 416x312.")

    def decode(self, jpeg):
        if self.decoder is not None:
            return self.decoder.decode(jpeg, pixel_format=0)   # 0 = RGB888
        import cv2
        import numpy as np

        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        return None if img is None else img[:, :, ::-1]         # BGR -> RGB


class FrameAssembler:
    """Pure reassembly logic, kept separate from networking so it is easy to read
    and to unit-test. One reused buffer set per client; no per-packet allocation
    beyond the received payload copy."""

    def __init__(self, stats):
        self.stats = stats
        self.cur_id = 0
        self.last_done_id = 0      # highest frame id fully delivered
        self.last_done_ns = 0      # when that frame completed (restart detection)
        self.last_addr = None      # sender of the newest stream
        self.total = 0
        self.chunks = []
        self.spares = {}
        self.got = 0
        self.mask = 0
        self.first_ns = 0
        self.addr = None

    def _begin(self, frame_id, total, addr, now_ns):
        self.cur_id = frame_id
        self.total = total
        self.chunks = [None] * total
        self.spares = {}           # video only: group -> spare packet
        self.got = 0
        self.mask = 0
        self.first_ns = now_ns
        self.addr = addr

    def feed(self, data, addr):
        """Returns a Frame when a complete frame was assembled, else None."""
        if len(data) < HEADER_SIZE:
            self.stats.bad += 1
            return None
        frame_id, index, total = CHUNK_HEADER.unpack_from(data)
        if total == 0 or total > MAX_CHUNKS or index >= total + video.spares(total):
            self.stats.bad += 1
            return None
        if index >= total and frame_id <= self.last_done_id:
            return None                    # spare packet of a picture that is complete
        now_ns = time.perf_counter_ns()
        if frame_id <= self.last_done_id:
            # This id is behind one we already answered. Either a late straggler
            # (ignore it) or the client restarted and its ids began at 1 again
            # (adopt the new stream). See the RESTART_* constants for the signals.
            restarted = (
                (self.last_addr is not None and addr != self.last_addr)
                or (self.last_done_ns and now_ns - self.last_done_ns > RESTART_IDLE_NS)
                or (self.last_done_id - frame_id > RESTART_GAP)
            )
            if not restarted:
                self.stats.stale += 1
                return None
            print(f"[udp] new client stream detected (frame_id {frame_id} after "
                  f"{self.last_done_id}) - reassembly reset")
            self.last_done_id = 0
            self.cur_id = 0

        if frame_id > self.cur_id:
            # A newer frame started: abandon the partial one immediately.
            if self.cur_id and self.got < self.total:
                self.stats.dropped += 1
            self._begin(frame_id, total, addr, now_ns)
        elif frame_id < self.cur_id:
            self.stats.stale += 1          # late chunk, old news
            return None
        elif total != self.total:
            self.cur_id = 0                # inconsistent header: start over
            return None

        payload = data[HEADER_SIZE:]
        if index >= total:
            group = index - total
            self.spares[group] = payload
        else:
            if self.chunks[index] is not None:
                return None                # duplicate chunk (Wi-Fi retransmit)
            if index == 0 and not payload.startswith((SOI_MARKER, video.START)):
                self.stats.bad += 1        # no picture: ignore the whole frame
                self._begin(0, 0, None, 0)
                return None
            self.chunks[index] = payload
            self.got += 1
            self.mask |= 1 << index
            group = index % video.spares(total)
        if group in self.spares:
            restored = video.restore(self.chunks, group, self.spares[group])
            if restored is not None:
                self.got += 1
                self.mask |= 1 << restored

        if self.got == self.total:
            jpeg = b"".join(self.chunks)
            frame = Frame(self.cur_id, jpeg, self.addr, self.first_ns)
            size = len(jpeg)
            self.last_done_id = self.cur_id
            self.last_done_ns = time.perf_counter_ns()
            self.last_addr = self.addr
            self.cur_id = 0
            self.chunks = []
            self.spares = {}
            self.got = 0
            self.total = 0
            self.mask = 0
            if size < MIN_JPEG_BYTES or size > MAX_JPEG_BYTES:
                self.stats.bad += 1
                return None
            self.stats.last_frame_bytes = size
            return frame
        return None


class SocketReceiver(threading.Thread):
    """Owns recvfrom() and reassembly. Does no decoding and never waits on
    inference, so the kernel receive buffer stays short."""

    def __init__(self, sock, frame_slot, stats, vision=None):
        super().__init__(name="udp-rx", daemon=True)
        self.sock = sock
        self.frame_slot = frame_slot
        self.stats = stats
        self.running = True
        self.vision = vision        # told about arrival times (pacing clock)
        self.assembler = FrameAssembler(stats)
        # Set by main() when the dashboard is active; None in headless mode.
        self.ui_state = None
        self._last_client = None
        # One phone stream at a time: a new sender takes over at once (and the
        # tracker is cleared); senders it replaced are ignored while it is alive,
        # so a stale app instance cannot mix its frames into the live tracks.
        self.active = None
        self.active_ns = 0
        self.retired = set()
        self.video = video.VideoDecoder() if video.av is not None else None
        self._told = 0.0            # when the phone last heard what this PC can do

    def _accept(self, addr, now_ns):
        if addr == self.active:
            self.active_ns = now_ns
            return True
        if addr in self.retired and now_ns - self.active_ns < 1_000_000_000:
            return False
        if self.active is not None:
            self.retired.add(self.active)
        self.retired.discard(addr)
        self.active, self.active_ns = addr, now_ns
        tracker = getattr(self.vision, "tracker", None)
        if tracker is not None:
            tracker.reset()
        if self.video is not None:
            self.video.reset()
        return True

    def _tell(self, addr):
        """Say that video is understood, how many pictures are of use, and ask for a whole one."""
        if self.video is None or self.vision is None:
            return
        ask = self.video.ask()
        now = time.monotonic()
        if ask or now - self._told > 0.5:
            self._told = now
            try:
                self.sock.sendto(video.control(self.vision.useful_fps(), ask), addr)
            except OSError:
                pass

    def _decode(self, frame):
        """Video is decoded here, in order; a JPEG waits until somebody wants it."""
        if frame.jpeg.startswith(SOI_MARKER):
            return True
        if self.video is None:
            return False
        data = frame.jpeg
        while data.endswith((PEOPLE_MARK, NIGHT_MARK)):
            data = data[:-3]
        frame.picture = self.video.decode(frame.frame_id, data)
        return frame.picture is not None

    def _publish(self, frame):
        """Tell the dashboard who is connected (the picture comes from the vision thread)."""
        ui = self.ui_state
        if ui is None:
            return
        client = (display_addr(frame.addr), frame.addr[1]) if frame.addr else None
        if client != self._last_client:
            self._last_client = client
            ui.push(client=client)
            if client:
                ui.event(f"← {client[0]}:{client[1]}")

    def run(self):
        print("[udp] receiver thread running")
        sock_recv = self.sock.recvfrom
        while self.running:
            try:
                data, addr = sock_recv(4096)   # any larger datagram is truncated & rejected
            except socket.timeout:
                continue
            except OSError:
                if not self.running:
                    break
                continue

            now_ns = time.perf_counter_ns()
            if not self._accept(addr, now_ns):
                continue
            self.stats.pkts += 1
            self.stats.nbytes += len(data)
            self.stats.add_bytes(len(data))
            # A frame whose last chunk is lost must not keep the slot busy forever:
            # after STALL_TIMEOUT the partial frame is discarded. A newer frame
            # would replace it anyway; this keeps the counters and the "first
            # chunk" timestamp honest.
            a = self.assembler
            if (a.cur_id and a.got < a.total and a.first_ns
                    and now_ns - a.first_ns > STALL_TIMEOUT_NS):
                self.stats.dropped += 1
                a.cur_id = 0
                a.got = 0
                a.total = 0

            # Restart detection (frame ids starting again at 1) lives inside
            # FrameAssembler.feed(), which sees every header exactly once.
            frame = self.assembler.feed(data, addr)
            whole = frame is not None and self._decode(frame)
            self._tell(addr)
            if whole:
                self.stats.frames += 1
                if self.vision is not None:
                    self.vision.note_arrival(now_ns)
                # Latest-slot: if inference is busy, this frame replaces the one
                # still waiting there. Nothing queues up, nothing is delayed.
                self.frame_slot.put(frame)
                self._publish(frame)
        print("[udp] receiver thread stopped")

    def stop(self):
        self.running = False


class VisionWorker(threading.Thread):
    """JPEG decode + YOLO inference + tracking. Never touches the network.

    Scheduling
    ----------
    Taking "the newest frame" right after an inference finishes is subtly wrong:
    at 60 FPS a frame arrives every 16.7 ms while inference takes ~12 ms, so the
    frame that arrived *during* the inference is already one interval old when it
    is taken - and the next take is a whole inference later, after yet another
    frame has been skipped. Measured on this project: 48 YOLO/s at 60 FPS capture,
    i.e. a track that is one frame (~17 ms) older than it needs to be.

    So the thread starts the next inference just before the camera's next frame is
    *due* (`arrival + 1/fps`), which makes the steady state inference rate = capture
    rate. If inference is slower than capture, the wait is already over and the
    newest frame is taken immediately - zero-queue is untouched, nothing can pile
    up. The rate is measured from the arrivals themselves, not assumed.
    """

    def __init__(self, engine, decoder, frame_slot, reply_slot, stats, class_names,
                 tracker=None, plate_reader=None):
        super().__init__(name="vision", daemon=True)
        self.engine = engine
        self.decoder = decoder
        self.frame_slot = frame_slot
        self.reply_slot = reply_slot
        self.stats = stats
        self.tracker = tracker
        self.motion = SceneMotion()
        self.sky = None             # set by main(): SkyDetector
        self.signs = None           # set by main(): signs.SignDetector
        self.people = None          # set by main(): PeopleAnalyzer
        self.people_mode = False
        self.ui_state = None        # set by main(): picture + its own boxes
        self._last_ui_frame = 0
        self.plate_reader = plate_reader
        self.plate_store = None     # set by main(): saves confirmed plates
        self.labels = list(class_names) if class_names else None
        self.fps = FpsMeter()
        self.motion_pool = ThreadPoolExecutor(1, "motion")
        self.shape = None            # height, width of the last picture
        self.running = True
        self.pacing = True
        # Frame timing, written by the receiver thread (ints are atomic enough).
        self.seq = 0                 # frames assembled so far
        self.last_arrival_ns = 0     # when the newest frame completed
        self.period_ns = int(1e9 / DEFAULT_FRAME_HZ)
        self.busy_s = 1 / DEFAULT_FRAME_HZ      # what one picture takes, averaged
        # Shared with the main thread for the optional preview window.
        self.preview_enabled = False
        self.preview_ready = threading.Event()
        self.preview_frame = None
        self.preview_lock = threading.Lock()

    def note_arrival(self, now_ns: int):
        """Called by the receiver for every complete frame."""
        previous = self.last_arrival_ns
        self.last_arrival_ns = now_ns
        self.seq += 1
        if previous and now_ns > previous:
            gap = now_ns - previous
            # Only sane gaps feed the pacing clock (a reconnect is not a frame).
            if 1_000_000 < gap < STARVE_NS:
                target = gap
                if target > 1e9 / FRAME_HZ_MAX:
                    target = int(1e9 / FRAME_HZ_MAX)
                # Light smoothing: one late packet must not shift every schedule.
                self.period_ns = int(self.period_ns * 0.75 + target * 0.25)

    def useful_fps(self):
        """Pictures per second worth sending: what gets done, and some more so that there is
        always a new one waiting."""
        return 1.25 / self.busy_s + 1

    def _wait_for_next_frame(self):
        """Block until the camera's next frame is due (or a frame is already here)."""
        if not self.pacing or self.last_arrival_ns == 0:
            return
        start_seq = self.seq
        if time.perf_counter_ns() - self.last_arrival_ns > STARVE_NS:
            return                       # camera stopped: do not sleep on a stale clock
        while self.running and self.seq == start_seq:
            left = self.last_arrival_ns + self.period_ns - PACE_SLACK_NS \
                - time.perf_counter_ns()
            if left <= 0:
                return                   # the next frame is due: take the newest now
            if left > self.period_ns / 2 and self.frame_slot.waiting():
                return                   # one came in while the last was worked on and is still fresh
            if left > 4_000_000:
                time.sleep(0.002)
            else:
                time.sleep(0.0002)

    def run(self):
        print("[vision] inference thread running")
        while self.running:
            self._wait_for_next_frame()
            frame = self.frame_slot.take()
            if frame is None:
                time.sleep(0.0005)   # 0.5 ms nap instead of burning a core
                continue
            # If another frame was already waiting, the newest one wins.
            newer = self.frame_slot.take()
            if newer is not None:
                frame = newer
                self.stats.superseded += 1
            started = time.perf_counter()
            try:
                self._process(frame)
                self.busy_s += 0.05 * (time.perf_counter() - started - self.busy_s)
            except Exception:
                print("\n[vision] frame error (stream continues):")
                traceback.print_exc(limit=2)
        print("[vision] inference thread stopped")

    def _process(self, frame):
        stats = self.stats
        t0 = time.perf_counter_ns()
        people_mode = frame.jpeg.endswith(PEOPLE_MARK)
        if people_mode:
            frame.jpeg = frame.jpeg[:-3]
        if people_mode != self.people_mode:
            self.people_mode = people_mode
            print(f"[people] analysis {'on' if people_mode else 'off'}")
            if self.tracker is not None:
                self.tracker.reset()     # only people from here on, or everything again
            if self.people is not None:
                self.people.clear()
        night = frame.jpeg.endswith(NIGHT_MARK)
        if night:
            frame.jpeg = frame.jpeg[:-3]
        image = self.decoder.decode(frame.jpeg) if frame.picture is None else video.to_rgb(frame.picture)
        if image is None:
            stats.bad += 1
            return
        t1 = time.perf_counter_ns()
        # Scene motion needs only the picture and the boxes already known, so it
        # runs beside the detector instead of after it. The tracker is not touched
        # until both are done.
        # The frame's ARRIVAL time (perf_counter clock, same as the tracker's):
        # inference time jitters, the camera clock does not.
        now = frame.arrival_ns / 1e9
        flow = None
        if self.tracker is not None and image.shape[:2] != self.shape:
            self.tracker.reset()     # phone turned or panel hidden: nothing is where it was
        self.shape = image.shape[:2]
        if self.tracker is not None:
            self.tracker.frame_sides = tuple(n / max(self.shape) for n in self.shape[::-1])
        if self.tracker is not None:
            flow = self.motion_pool.submit(
                self.motion.step, image, self.tracker.boxes_for_flow(), now, self.tracker.horizons())
        detections = self.engine.run(more_contrast(image) if night else image)
        if people_mode:
            detections = [d for d in detections if d.cls == 0]
        elif self.sky is not None and self.tracker is not None:
            detections = self.sky.add(image, detections, self.tracker.unnamed_aircraft())
        # YOLO can report the same object twice with different classes (a person
        # straddling a bicycle). Both would get a track and the phone would draw
        # two boxes on one person - suppress at the source, before tracking.
        detections = deduplicate_detections(detections)
        if self.tracker is not None:
            self.tracker.signs_looked = bool(self.signs is not None and not people_mode and self.signs.due())
            if self.tracker.signs_looked:
                detections = detections + self.signs.add(image)
        h, w = image.shape[:2]
        for d in detections:
            if d.cls == TRAFFIC_LIGHT:
                d.light = light_state(image[int(d.y1 * h):int(d.y2 * h) + 1,
                                            int(d.x1 * w):int(d.x2 * w) + 1])
        t2 = time.perf_counter_ns()

        if flow is not None:
            flow = flow.result()
            self.tracker.own_speed = self.motion.own_speed
            self.tracker.update(detections, now=now, flow=flow,
                                frame_id=frame.frame_id)
        self._publish(frame, image)
        if people_mode and self.people is not None and self.tracker is not None:
            self.people.submit(image, frame.frame_id, [
                (t.track_id, (t.x1, t.y1, t.x2, t.y2)) for t in self.tracker.frame_snapshot()[1]])

        # --- licence plates: OCR worker, never blocks vision. Readings come back
        # with the vehicle's track id; the tracker votes them and carries the
        # plate along with the vehicle.
        reader = self.plate_reader
        if not people_mode and reader is not None and reader.enabled and self.tracker is not None:
            self.tracker.attach_plates(reader.take())
            if not reader.busy:
                reader.submit(image, self.tracker.vehicles_for_plates())
            if self.plate_store is not None:
                self.plate_store.consider(image, self.tracker.snapshot())
        t3 = time.perf_counter_ns()

        stats.last_decode_ms = (t1 - t0) / 1e6
        stats.last_infer_ms = (t2 - t1) / 1e6
        stats.last_plate_ms = (t3 - t2) / 1e6
        stats.last_detections = len(detections)
        stats.last_addr = frame.addr
        self.stats.add_latency((t2 - frame.arrival_ns) / 1e6)
        self.stats.tick_detection()
        self.fps.tick()

        # Hand over to the sender. The 120 Hz stream thread does the sending, so
        # a slow socket can never stall inference.
        self.reply_slot.put(Reply(frame.frame_id, frame.addr, detections, frame.arrival_ns))

        if self.preview_enabled:
            self._draw_preview(image, detections)

    def _publish(self, frame, image):
        """Picture and the boxes found ON it go to the dashboard together (~30 per second),
        so a box cannot run ahead of or behind its car there."""
        ui = self.ui_state
        now_ns = time.monotonic_ns()
        if ui is None or now_ns - self._last_ui_frame < 30_000_000:
            return
        self._last_ui_frame = now_ns
        ui.push(jpeg=frame.jpeg if frame.picture is None else Image.fromarray(image),
                boxes=self.tracker.frame_snapshot()[1] if self.tracker is not None else [])

    def _draw_preview(self, image, detections):
        import cv2
        import numpy as np

        with self.preview_lock:
            canvas = np.copy(image)   # preview copy: main thread may read it
            h, w = canvas.shape[:2]
            for d in detections:
                x1, y1 = int(d.x1 * w), int(d.y1 * h)
                x2, y2 = int(d.x2 * w), int(d.y2 * h)
                color = (60, 220, 60) if d.cls % 2 == 0 else (255, 160, 0)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                label = self.labels[d.cls] if self.labels and d.cls < len(self.labels) else str(d.cls)
                text = f"{label} {d.conf:.2f}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                top = max(0, y1 - th - 6)
                cv2.rectangle(canvas, (x1, top), (x1 + tw + 4, top + th + 4), color, -1)
                cv2.putText(canvas, text, (x1 + 2, top + th + 1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (10, 10, 10), 1, cv2.LINE_AA)
            self.preview_frame = canvas
        self.preview_ready.set()

    def stop(self):
        self.running = False


def _u8(v):
    return max(0, min(255, int(round(v * 255.0))))


def encode_reply(frame_id, stream_seq, boxes, plates=(), own_speed=None):
    """One stream datagram (layout above REPLY_HEADER).

    boxes : [(x1, y1, x2, y2, conf, cls, meta, vx, vy)] best first
    plates: [(box_index, (rx1, ry1, rx2, ry2), text, country, agreement)]
    own_speed: m/s we drive as seen on the road; two bytes (cm/s) at the very end, or nothing.
    Boxes are cut from the tail and plates dropped so the datagram never
    exceeds REPLY_MAX_BYTES.
    """
    import numpy as np

    records = []
    used = REPLY_HEADER_SIZE
    n = min(len(boxes), MAX_DETECTIONS)
    used += n * DETECTION_SIZE
    for index, rel, text, country, agreement in plates[:MAX_PLATES]:
        if index >= n:
            continue
        t = text.encode("ascii", "ignore")[:12]
        c = country.encode("ascii", "ignore")[:6]
        rec = (bytes((index, _u8(rel[0]), _u8(rel[1]), _u8(rel[2]), _u8(rel[3]),
                      max(0, min(100, int(agreement * 100))), len(t))) + t
               + bytes((len(c),)) + c)
        if used + len(rec) + 2 > REPLY_MAX_BYTES:
            break
        records.append(rec)
        used += len(rec)
    body = np.asarray(boxes[:n], dtype=np.float32).reshape(n, DETECTION_FIELDS)
    return (REPLY_HEADER.pack(frame_id & 0xFFFFFFFF, stream_seq & 0xFFFFFFFF, n, len(records))
            + body.astype(">f4").tobytes() + b"".join(records)
            + (b"" if own_speed is None else min(65535, int(own_speed * 100)).to_bytes(2, "big")))


def decode_reply(data):
    """Inverse of encode_reply (tests, fake client). Returns
    (frame_id, seq, boxes[[9 floats]], plates[(index, rel, text, country, agree)])."""
    import numpy as np

    frame_id, seq, n, n_plates = REPLY_HEADER.unpack_from(data, 0)
    end = REPLY_HEADER_SIZE + n * DETECTION_SIZE
    boxes = np.frombuffer(data, ">f4", n * DETECTION_FIELDS, REPLY_HEADER_SIZE)
    boxes = boxes.astype(np.float32).reshape(n, DETECTION_FIELDS).tolist()
    plates = []
    pos = end
    for _ in range(n_plates):
        index, r1, r2, r3, r4, agree, tlen = data[pos:pos + 7]
        text = data[pos + 7:pos + 7 + tlen].decode("ascii")
        pos += 7 + tlen
        clen = data[pos]
        country = data[pos + 1:pos + 1 + clen].decode("ascii")
        pos += 1 + clen
        plates.append((index, (r1 / 255, r2 / 255, r3 / 255, r4 / 255), text, country, agree / 100))
    return frame_id, seq, boxes, plates


class ReplySender(threading.Thread):
    """Streams tracked boxes at a fixed rate (the inference thread never blocks
    on a socket, and the phone receives a fresh prediction every few millisecs)."""

    def __init__(self, sock, reply_slot, stats, tracker=None, stream_hz=STREAM_HZ):
        super().__init__(name="udp-tx", daemon=True)
        self.sock = sock
        self.reply_slot = reply_slot
        self.stats = stats
        self.tracker = tracker
        self.stream_hz = max(1.0, stream_hz)
        self.running = True
        self.fps = FpsMeter()
        self.stream_seq = 0
        # Last sender: predictions are streamed to whoever sent the last frame.
        self.target = None
        self.frame_id = 0
        self._prediction_hz = 0.0
        self.people = None           # set by main(): PeopleAnalyzer, its datagrams are sent too
        # Set by main() when the dashboard is active.
        self.ui_state = None
        self._last_ui_stats = 0.0

    @property
    def prediction_fps(self):
        return self._prediction_hz

    def run(self):
        print(f"[udp] reply thread running ({self.stream_hz:.0f} Hz box stream)")
        period = 1.0 / self.stream_hz
        next_tick = time.perf_counter()
        last_measure = next_tick
        last_id, repeats, last_sent = None, 0, 0.0
        sent_in_window = 0
        while self.running:
            # Pick up the newest detection frame (if any) without blocking: the
            # stream must keep running at a fixed rate even when inference lags.
            reply = self.reply_slot.take()
            if reply is not None:
                self.target = reply.addr
                self.frame_id = reply.frame_id

            # The boxes belong to a picture: between two pictures nothing about them changes. Each
            # answer goes out twice (a packet may get lost), then ten a second as a sign of life.
            if self.tracker is not None:
                fresh = self.tracker.frame_id != last_id
                last_id = self.tracker.frame_id
                repeats = 1 if fresh else repeats - 1
                due = fresh or repeats == 0 or next_tick - last_sent > 0.1
            else:
                due = reply is not None
            if self.target is not None and due:
                last_sent = next_tick
                try:
                    if self.tracker is not None:
                        self._send_snapshot()
                    else:   # --no-track: raw detections, one packet per inference
                        self._send_raw(reply)
                    sent_in_window += 1
                except OSError:
                    # Windows may report ICMP "port unreachable" from a closed
                    # phone socket as WSAECONNRESET. UDP stays usable.
                    pass
            while self.target is not None and self.people is not None and self.people.out:
                try:
                    self.sock.sendto(self.people.out.popleft(), self.target)
                except OSError:
                    pass

            now = time.perf_counter()
            if now - last_measure >= 1.0:
                self._prediction_hz = sent_in_window / (now - last_measure)
                sent_in_window = 0
                last_measure = now

            # Absolute schedule: no drift accumulation, no busy spin.
            next_tick += period
            sleep = next_tick - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            elif sleep < -1.0:
                next_tick = time.perf_counter()    # recovered from a long stall
        print("[udp] reply thread stopped")

    def _send_raw(self, reply):
        self.stream_seq = (self.stream_seq + 1) & 0xFFFFFFFF
        boxes = sorted(((d.x1, d.y1, d.x2, d.y2, d.conf, d.cls, 0, 0.0, 0.0)
                        for d in reply.detections), key=lambda b: -b[4])
        self.sock.sendto(encode_reply(reply.frame_id, self.stream_seq, boxes), self.target)
        self.stats.replies += 1

    def _send_snapshot(self):
        frame_id, tracks = self.tracker.frame_snapshot()
        self.stream_seq = (self.stream_seq + 1) & 0xFFFFFFFF
        boxes = []
        plates = []
        for t in tracks[:MAX_DETECTIONS]:
            meta = (t.flags << 16) | (t.track_id & 0xFFFF)
            boxes.append((t.x1, t.y1, t.x2, t.y2, t.conf, t.cls, meta, t.vx, t.vy))
            if t.plate is not None:
                px1, py1, px2, py2, text, country, agreement = t.plate
                bw, bh = max(1e-6, t.x2 - t.x1), max(1e-6, t.y2 - t.y1)
                rel = ((px1 - t.x1) / bw, (py1 - t.y1) / bh, (px2 - t.x1) / bw, (py2 - t.y1) / bh)
                plates.append((len(boxes) - 1, rel, text, country, agreement))
        self.sock.sendto(encode_reply(frame_id, self.stream_seq, boxes, plates,
                                      self.tracker.own_speed), self.target)
        self.stats.replies += 1
        self.stats.predicted += 1
        self.fps.tick()

        # Dashboard statistics (boxes are drawn from the tracker by the UI itself,
        # at its own frame rate, so they move as smoothly as on the phone).
        ui = self.ui_state
        if ui is not None:
            now = time.perf_counter()
            if now - self._last_ui_stats >= 0.25:
                self._last_ui_stats = now
                latency = self.stats.latency_ms
                ui.push(
                    det_fps=self.stats.det_fps,
                    infer_ms=self.stats.last_infer_ms,
                    decode_ms=self.stats.last_decode_ms,
                    stream_hz=self._prediction_hz,
                    rtt_ms=self.stats.avg(latency),
                    rtt_p95=self.stats.p95(latency),
                    tracks=len(tracks),
                    moving=sum(1 for t in tracks if t.speed > 0.05),
                    kbps=self.stats.kbps,
                    dropped=self.stats.dropped,
                    frame_kb=self.stats.last_frame_bytes / 1024.0,
                    plates=sum(1 for t in tracks if t.plate is not None),
                )

    def stop(self):
        self.running = False


def open_socket(host, port):
    """Bind one socket.

    * host 0.0.0.0: one dual-stack IPv6 socket - Tailscale delivers IPv4 as
      ::ffff:100.x.y.z, replies then leave through the same interface.
    * host 100.x.y.z: plain IPv4 socket pinned to the Tailscale interface.
    """
    if host in ("", "0.0.0.0", "::"):
        sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except OSError:
            pass
        bind_addr = ("::", port)
    else:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        bind_addr = (host, port)

    # A 60 FPS stream is ~600 small datagrams/s; big buffers absorb Wi-Fi bursts.
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024 * 1024)
    sock.bind(bind_addr)
    sock.settimeout(0.25)   # periodic wake-up so stop() is honoured
    return sock


def display_addr(addr):
    ip = addr[0]
    return ip[7:] if ip.startswith("::ffff:") else ip


def status_line(stats, vision_fps, send_fps, started, tracker=None):
    if stats.last_addr is None:
        return f"[wait] no client yet - listening for {time.perf_counter() - started:0.0f}s"
    fps = vision_fps
    infer_ms = stats.last_infer_ms
    budget_left = 1000.0 / fps - infer_ms if fps > 0 else 0.0
    latency = stats.latency_ms
    tracks = tracker.summary() if tracker is not None else ""
    return (
        f"[{display_addr(stats.last_addr)}] "
        f"YOLO {fps:5.1f}/s | infer {infer_ms:5.1f} ms | dec {stats.last_decode_ms:4.1f} ms | "
        f"e2e {stats.avg(latency):5.1f}/{stats.p95(latency):5.1f} ms | "
        f"stream {send_fps:5.0f} Hz | {tracks} | "
        f"{stats.last_frame_bytes / 1024:5.1f} KB | drop {stats.dropped:4d} | "
        f"headroom {budget_left:6.1f} ms"
    )


def print_listening_hint(_port):
    """Show the PC's Tailscale IPv4 so it can be typed into the phone."""
    try:
        import subprocess

        exe = "tailscale.exe" if sys.platform == "win32" else "tailscale"
        out = subprocess.run([exe, "ip", "-4"], capture_output=True, text=True, timeout=3)
        ip = out.stdout.strip().splitlines()
        if ip:
            print(f"[tailscale] this PC is reachable at {ip[0]} -> enter that IP on the phone")
            return
    except Exception:
        pass
    print("[tailscale] run 'tailscale ip -4' in a terminal and enter that 100.x.y.z on the phone")


def main():
    parser = argparse.ArgumentParser(description="PhoneToPC UDP object detection server")
    parser.add_argument("--host", default="0.0.0.0",
                        help="0.0.0.0 = every interface (recommended). Or e.g. 100.101.102.103")
    parser.add_argument("--port", type=int, default=9999)
    parser.add_argument("--engine", choices=("onnx", "ultralytics", "mock"), default="onnx",
                        help="onnx = ONNX Runtime, ultralytics = .pt model, mock = no model")
    parser.add_argument("--provider", choices=("auto", "dml", "cuda", "cpu"), default="auto")
    # yolov8s @640: ~12 ms on a mid-range GPU (DirectML), clearly better on small
    # and far objects than yolov8n @416. Falls back to yolov8n.onnx if missing.
    parser.add_argument("--weights", default="yolov8s.onnx")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="Network input size (320 or 416). Default: read it from the ONNX "
                             "model file, so --imgsz only has to match the export when exporting")
    parser.add_argument("--box-threshold", type=float, default=0.35)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--no-letterbox", dest="letterbox", action="store_false",
                        help="Squeeze the 4:3 frame into the square input (old behaviour; "
                             "distorts proportions and box geometry - only for comparison)")
    parser.add_argument("--half", dest="half", action="store_true", default=None,
                        help="Send the input tensor as fp16 (default: on for GPU providers). "
                             "Some CPU builds are slower with it")
    parser.add_argument("--no-half", dest="half", action="store_false",
                        help="Force fp32 input")
    parser.add_argument("--no-pace", dest="pace", action="store_false", default=True,
                        help="Do not align inference with the camera's frame pacing")
    parser.add_argument("--device", default="0", help="GPU id for the ultralytics backend")
    parser.add_argument("--no-turbojpeg", action="store_true")
    parser.add_argument("--no-preview", action="store_true", help="No OpenCV debug window")
    parser.add_argument("--no-ui", action="store_true",
                        help="Run headless (no dashboard window). The default shows the dashboard.")
    parser.add_argument("--no-reply", action="store_true", help="Detect but never answer (debug)")
    parser.add_argument("--stream-hz", type=float, default=STREAM_HZ,
                        help="How often tracked boxes are streamed to the phone (default 120)")
    parser.add_argument("--no-track", action="store_true",
                        help="Disable motion tracking (send raw detections only)")
    parser.add_argument("--preview", action="store_true",
                        help="Also open the OpenCV debug window (off by default; the dashboard "
                             "window is the normal interface)")
    parser.add_argument("--no-pair", action="store_true",
                        help="No pairing code and no internet connection; only Tailscale / LAN by IP")
    parser.add_argument("--stats-every", type=float, default=1.0)
    args = parser.parse_args()

    print("=" * 78)
    print(" PhoneToPC - YOLOv8 over raw UDP  |  Ctrl+C stops")
    print("=" * 78)
    if sys.version_info < (3, 9):
        raise SystemExit("Python 3.9+ required")

    # 1) Model, inference backend, decoder: everything slow happens now.
    engine = prepare_engine(args)
    decoder = JpegDecoder(not args.no_turbojpeg)
    class_names = load_class_names(engine) if args.engine != "mock" else ["object"]
    print(f"[jpeg] decoder: {decoder.mode}")

    # 2) Network socket.
    sock = open_socket(args.host, args.port)
    shown_host = args.host if args.host not in ("", "0.0.0.0", "::") else "0.0.0.0 (Tailscale + LAN)"
    print(f"[udp] listening on {shown_host}:{args.port}")
    link = None
    if args.no_pair:
        print_listening_hint(args.port)
    else:
        from pairing import Link
        link = sock = Link(sock)      # same recvfrom/sendto; encrypted phones + plain LAN/Tailscale
        link.start()
        # the code itself stays on screen only: log.txt is often shared when asking for help
        print(f"[pair] code ready, see Settings > Connection  ({len(link.phones)} phone(s) already paired)")

    # 3) Threads. The tracker turns per-frame detections into moving tracks; the
    # sender streams those tracks at --stream-hz so the phone sees 60/120 Hz motion.
    frame_slot = LatestSlot()
    reply_slot = LatestSlot()
    stats = Stats()
    tracker = None if args.no_track else Tracker(tick_hz=args.stream_hz)
    if tracker is not None:
        print(f"[track] velocity-aware tracking on, streaming at {args.stream_hz:.0f} Hz")
    plate_reader = None
    try:
        plate_reader = PlateReader(provider=args.provider)
        if plate_reader.enabled:
            print("[plate] reader on (YOLOv8 plate ONNX + plate_ocr ONNX, TR + 41 EU formats, voted per vehicle)")
        else:
            print("[plate] reader DISABLED (missing plate_model.onnx or plate_ocr.onnx)")
    except Exception as exc:
        print(f"[plate] reader init failed: {exc}")

    receiver = SocketReceiver(sock, frame_slot, stats)
    vision = VisionWorker(engine, decoder, frame_slot, reply_slot, stats, class_names,
                          tracker, plate_reader=plate_reader)
    vision.pacing = args.pace
    if args.engine == "onnx" and os.path.exists("sky.onnx"):
        vision.sky = SkyDetector(args)
        print("[sky] airplane and helicopter detector on")
    if args.engine == "onnx" and os.path.exists("sign_find.onnx") and os.path.exists("sign_read.onnx"):
        from signs import SignDetector
        vision.signs = SignDetector(Detection, args.provider)
        print("[sign] traffic signs on (Turkey, Europe, USA)")
    if plate_reader is not None and plate_reader.enabled:
        from plate_store import PlateStore
        vision.plate_store = PlateStore()
        vision.plate_store.purge()
        print(f"[plate] saving confirmed plates to {vision.plate_store.dir}")
    receiver.vision = vision          # arrival timing feeds the pacing clock
    sender = (None if args.no_reply
              else ReplySender(sock, reply_slot, stats, tracker, args.stream_hz))
    if args.engine == "onnx" and tracker is not None and sender and os.path.exists("pose.onnx"):
        vision.people = sender.people = make_analyzer(args)
        vision.people.start()
        print("[people] analysis ready (runs only while the phone asks for it)")
    receiver.start()
    vision.start()
    if sender:
        sender.start()

    # 4) Dashboard (default) or headless. The window only reads state that the
    # worker threads publish; closing it never stops the stream.
    ui_state = None
    if not args.no_ui:
        try:
            ui_state = dashboard_ui.UiState(class_names or ["object"])
            ui_state.tracker = tracker
            ui_state.plate_store = vision.plate_store
            ui_state.link = link
            if link is not None:
                link.on_event = ui_state.event
            ui_state.engine_name = getattr(engine, "name", "?")
            receiver.ui_state = ui_state
            vision.ui_state = ui_state
            if sender:
                sender.ui_state = ui_state
            ui_state.event(f"UDP {args.port}")
            print(f"[ui] {'modern' if USE_MODERN_UI else 'legacy'} dashboard opened")
        except Exception as exc:
            print(f"[ui] dashboard unavailable ({exc}); running headless")
            ui_state = None

    # 5) Optional OpenCV debug window (off unless explicitly requested).
    show_preview = args.preview and not args.no_preview
    cv2 = None
    if show_preview:
        try:
            import cv2 as _cv2

            cv2 = _cv2
            vision.preview_enabled = True
        except Exception:
            show_preview = False

    if ui_state is not None:
        # Tk must own the main thread; the worker threads keep running while the
        # window is open, and this call returns when the user closes it.
        try:
            dashboard_ui.attach(ui_state, class_names, "PhoneToPC - dashboard")
            print("[ui] window closed; stopping")
        except Exception as exc:
            print(f"[ui] dashboard stopped: {exc}")
        finally:
            receiver.stop()
            vision.stop()
            if sender:
                sender.stop()
            try:
                sock.close()
            except OSError:
                pass
        return

    started = time.perf_counter()
    last_status = started
    try:
        while True:
            if show_preview:
                if vision.preview_ready.is_set():
                    vision.preview_ready.clear()
                    with vision.preview_lock:
                        picture = vision.preview_frame
                    if picture is not None:
                        cv2.imshow("PhoneToPC - detections (press q to hide)", picture)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    cv2.destroyAllWindows()
                    vision.preview_enabled = False
                    show_preview = False
                time.sleep(0.001)
            else:
                time.sleep(0.02)
            now = time.perf_counter()
            if now - last_status >= args.stats_every:
                last_status = now
                print("\r" + status_line(stats, vision.fps.rate(),
                                          sender.prediction_fps if sender else 0.0, started,
                                          tracker)
                      + "     ", end="", flush=True)
    except KeyboardInterrupt:
        print("\n[main] shutting down")
    finally:
        receiver.stop()
        vision.stop()
        if sender:
            sender.stop()
        try:
            sock.close()
        except OSError:
            pass
        if cv2 is not None:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


if __name__ == "__main__":
    main()
