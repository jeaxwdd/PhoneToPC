#!/usr/bin/env python3
"""
PhoneToPC - PC dashboard.

A single window that shows what the system is doing, live:

  * LEFT  - the frame the phone just sent, with the tracked boxes drawn on it
            exactly as the phone receives them (same normalised coordinates, same
            4:3 geometry, one box per object),
  * RIGHT - a stats panel (client, detections/s, inference, decode, box stream
            rate, round-trip latency, objects tracked, moving objects, video rate,
            dropped frames) and the last events,
  * FOOTER- a hint line.

Design notes
------------
* No extra dependency: Tkinter ships with Python; Pillow comes with any OpenCV
  install. If Pillow is missing the video area simply shows the stats.
* The dashboard is a pure reader. Worker threads write into [UiState]; a Tk
  `after()` timer repaints ~30 times per second from the main thread, so no
  background thread ever touches a widget. Closing the window never affects the
  stream (`server.py --no-ui` skips it entirely).
* Boxes are drawn on a Canvas above the video label with the same colour scheme
  as the phone: green = person, blue = vehicle, amber = other.
"""

import io
import threading
import time

BG = "#0E1014"
PANEL = "#171A20"
TEXT = "#E6EAF0"
MUTED = "#8A93A0"
ACCENT = "#2ED573"
VEHICLE = "#FFFFFF"
OTHER = "#FFB020"
WARN = "#E85A5A"

VIDEO_W = 416
VIDEO_H = 312


def class_color(cls):
    if cls == 0:
        return ACCENT
    if 1 <= cls <= 8:
        return VEHICLE
    return OTHER


class UiState:
    """Settings shared with the server threads. All access is locked."""

    def __init__(self, class_names=None):
        self._lock = threading.Lock()
        self.generation = 0
        self.jpeg = None
        self.detections = []          # (x1, y1, x2, y2, conf, cls, track_id, flags)
        self.client = None
        self.det_fps = 0.0
        self.infer_ms = 0.0
        self.decode_ms = 0.0
        self.stream_hz = 0.0
        self.rtt_ms = 0.0
        self.rtt_p95 = 0.0
        self.tracks = 0
        self.moving = 0
        self.kbps = 0.0
        self.dropped = 0
        self.events = []
        self.class_names = list(class_names or [])

    # ---- writer side (server threads) ---------------------------------
    def push(self, **fields):
        with self._lock:
            self.generation += 1
            for key, value in fields.items():
                setattr(self, key, value)

    def event(self, message, level="info"):
        with self._lock:
            self.events.append((time.time(), level, message))
            if len(self.events) > 6:
                del self.events[:-6]

    # ---- reader side (Tk thread) --------------------------------------
    def snapshot(self):
        with self._lock:
            return {
                "gen": self.generation,
                "jpeg": self.jpeg,
                "dets": list(self.detections),
                "client": self.client,
                "det_fps": self.det_fps,
                "infer_ms": self.infer_ms,
                "decode_ms": self.decode_ms,
                "stream_hz": self.stream_hz,
                "rtt_ms": self.rtt_ms,
                "rtt_p95": self.rtt_p95,
                "tracks": self.tracks,
                "moving": self.moving,
                "kbps": self.kbps,
                "dropped": self.dropped,
                "events": list(self.events),
                "class_names": list(self.class_names),
            }


class Dashboard:
    """The Tk window. Create it on the main thread and call `run()`."""

    def __init__(self, state, title="PhoneToPC"):
        import tkinter as tk

        self.tk = tk
        self.state = state
        self.closed = False
        self.last_gen = -1

        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg=BG)
        self.root.geometry("1180x700")
        self.root.minsize(980, 620)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self._build()

    # ------------------------------------------------------------------
    def _build(self):
        tk = self.tk
        outer = tk.Frame(self.root, bg=BG)
        outer.pack(fill="both", expand=True, padx=12, pady=12)

        # ================= LEFT: video + boxes =================
        left = tk.Frame(outer, bg=BG)
        left.pack(side="left", fill="both", expand=True)

        self.canvas = tk.Canvas(left, bg="#000000", highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        # Re-render on resize: the first tick happens before Tk has laid the canvas
        # out (winfo_width() == 1), so the frame must be drawn again once it has a
        # real size - otherwise only the boxes are visible on a black canvas.
        self.canvas.bind("<Configure>", lambda _e: self._redraw_all())

        self.status_line = tk.Label(
            left, text="waiting for the phone...", bg=BG, fg=MUTED,
            font=("Consolas", 10), anchor="w",
        )
        self.status_line.pack(fill="x", pady=(8, 0))

        # ================= RIGHT: stats =================
        right = tk.Frame(outer, bg=PANEL, width=330)
        right.pack(side="right", fill="y", padx=(12, 0))
        right.pack_propagate(False)

        header = tk.Frame(right, bg=PANEL)
        header.pack(fill="x", padx=16, pady=(16, 4))
        tk.Label(header, text="PhoneToPC", bg=PANEL, fg=TEXT,
                 font=("Segoe UI Semibold", 16)).pack(side="left")
        self.dot = tk.Label(header, text="●", bg=PANEL, fg=MUTED,
                            font=("Segoe UI", 14))
        self.dot.pack(side="right")

        self.client_label = tk.Label(
            right, text="not connected", bg=PANEL, fg=MUTED,
            font=("Consolas", 10), anchor="w",
        )
        self.client_label.pack(fill="x", padx=16)

        tk.Frame(right, bg="#262B33", height=1).pack(fill="x", padx=16, pady=12)

        self.stat_vars = {}
        rows = [
            ("det_fps", "Detections / s"),
            ("infer", "Inference"),
            ("decode", "Decode"),
            ("stream", "Box stream"),
            ("rtt", "Round trip"),
            ("tracks", "Objects tracked"),
            ("moving", "Moving"),
            ("kbps", "Video rate"),
            ("dropped", "Dropped frames"),
        ]
        for key, label in rows:
            row = tk.Frame(right, bg=PANEL)
            row.pack(fill="x", padx=16, pady=4)
            tk.Label(row, text=label, bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 10), anchor="w").pack(side="left")
            value = tk.Label(row, text="-", bg=PANEL, fg=TEXT,
                             font=("Consolas", 11, "bold"), anchor="e")
            value.pack(side="right")
            self.stat_vars[key] = value

        tk.Frame(right, bg="#262B33", height=1).pack(fill="x", padx=16, pady=(12, 8))
        tk.Label(right, text="RECENT EVENTS", bg=PANEL, fg=TEXT,
                 font=("Segoe UI Semibold", 10), anchor="w").pack(fill="x", padx=16)
        self.event_label = tk.Label(
            right, text="(none yet)", bg=PANEL, fg=MUTED, justify="left", anchor="nw",
            font=("Consolas", 9), wraplength=300,
        )
        self.event_label.pack(fill="both", expand=True, padx=16, pady=(6, 12))

        self._dets = []
        self._size = (VIDEO_W, VIDEO_H)
        self._photo = None
        self._last_jpeg = None

    # ------------------------------------------------------------------
    def run(self):
        self.root.after(30, self._tick)
        self.root.mainloop()

    def _tick(self):
        if self.closed:
            return
        snap = self.state.snapshot()
        if snap["gen"] != self.last_gen:
            self.last_gen = snap["gen"]
            self._render_frame(snap)
            self._render_stats(snap)
        self.root.after(30, self._tick)

    def _redraw_all(self):
        """Repaint image and boxes with the canvas' current size."""
        jpeg = self._last_jpeg
        if jpeg:
            self._draw_frame(jpeg)
        self._draw_boxes(self._dets, self._size)

    # ------------------------------------------------------------------
    def _render_frame(self, snap):
        dets = snap["dets"]
        self._dets = dets
        jpeg = snap["jpeg"]
        if jpeg:
            self._last_jpeg = jpeg
            self._draw_frame(jpeg)
        self._draw_boxes(dets, self._size)

    def _draw_frame(self, jpeg):
        """Scale the 4:3 frame into the canvas, preserving the aspect ratio."""
        try:
            from PIL import Image, ImageTk

            image = jpeg if isinstance(jpeg, Image.Image) else Image.open(io.BytesIO(jpeg)).convert("RGB")
            self._size = image.size
            cw = max(1, self.canvas.winfo_width())
            ch = max(1, self.canvas.winfo_height())
            scale = min(cw / image.width, ch / image.height)
            size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
            self._photo = ImageTk.PhotoImage(image.resize(size))
            self.canvas.delete("backdrop")
            self.canvas.create_image(
                cw // 2, ch // 2, image=self._photo, tags=("frame", "backdrop")
            )
            self.canvas.tag_lower("backdrop")
        except Exception:
            pass

    def _draw_boxes(self, dets, size):
        self.canvas.delete("box")
        if not dets:
            return
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        fw, fh = size if size and size[0] else (VIDEO_W, VIDEO_H)
        scale = min(cw / fw, ch / fh)
        draw_w, draw_h = fw * scale, fh * scale
        off_x, off_y = (cw - draw_w) / 2, (ch - draw_h) / 2

        names = self.state.class_names
        for (x1, y1, x2, y2, conf, cls, _tid, _flags) in dets:
            color = class_color(int(cls))
            px1, py1 = off_x + x1 * draw_w, off_y + y1 * draw_h
            px2, py2 = off_x + x2 * draw_w, off_y + y2 * draw_h
            self.canvas.create_rectangle(px1, py1, px2, py2, outline=color,
                                         width=2, tags="box")
            name = names[int(cls)] if 0 <= int(cls) < len(names) else f"cls{int(cls)}"
            text = f"{name} {conf * 100:.0f}%"
            tid = self.canvas.create_text(px1 + 5, max(off_y + 9, py1 - 9), text=text,
                                          anchor="w", fill="#0B120C",
                                          font=("Consolas", 9, "bold"), tags="box")
            bbox = self.canvas.bbox(tid)
            if bbox:
                self.canvas.create_rectangle(bbox[0] - 3, bbox[1] - 1, bbox[2] + 3,
                                             bbox[3] + 1, fill=color, outline="",
                                             tags="box")
                self.canvas.tag_raise(tid)

        # Canvas items are stacked by creation order and Tk has no z-index, so the
        # picture (created before the boxes on the next tick) must be pushed back
        # explicitly every time, otherwise it covers or is covered by the wrong
        # items.
        if self.canvas.find_withtag("backdrop"):
            self.canvas.tag_lower("backdrop")

    # ------------------------------------------------------------------
    def _render_stats(self, snap):
        client = snap["client"]
        if client:
            self.client_label.configure(text=f"{client[0]}:{client[1]}", fg=ACCENT)
            self.dot.configure(fg=ACCENT)
            self.status_line.configure(
                text=f"live  |  {snap['tracks']} objects tracked  |  "
                     f"{snap['det_fps']:.0f} detections/s  |  "
                     f"{snap['stream_hz']:.0f} Hz box stream"
            )
        else:
            self.client_label.configure(text="not connected", fg=WARN)
            self.dot.configure(fg=WARN)
            self.status_line.configure(
                text="waiting for the phone - open the app and press Connect"
            )

        self.stat_vars["det_fps"].configure(text=f"{snap['det_fps']:.1f} /s")
        self.stat_vars["infer"].configure(text=f"{snap['infer_ms']:.1f} ms")
        self.stat_vars["decode"].configure(text=f"{snap['decode_ms']:.1f} ms")
        self.stat_vars["stream"].configure(text=f"{snap['stream_hz']:.0f} Hz")
        self.stat_vars["rtt"].configure(
            text=f"{snap['rtt_ms']:.0f} ms  (p95 {snap['rtt_p95']:.0f})"
        )
        self.stat_vars["tracks"].configure(text=str(snap["tracks"]))
        self.stat_vars["moving"].configure(text=str(snap["moving"]))
        self.stat_vars["kbps"].configure(text=f"{snap['kbps']:.0f} KB/s")
        self.stat_vars["dropped"].configure(
            text=str(snap["dropped"]),
            fg=WARN if snap["dropped"] else TEXT,
        )

        lines = [
            f"{time.strftime('%H:%M:%S', time.localtime(t))}  {msg}"
            for (t, level, msg) in snap["events"]
        ]
        self.event_label.configure(text="\n".join(lines) if lines else "(none yet)")

    # ------------------------------------------------------------------
    def close(self):
        self.closed = True
        try:
            self.root.destroy()
        except Exception:
            pass


def attach(state, class_names=None, title="PhoneToPC"):
    """Create the dashboard on the calling (main) thread."""
    if class_names:
        state.class_names = list(class_names)
    dashboard = Dashboard(state, title)
    dashboard.run()


def run_self_test():
    """Opens the window with one sample frame: checks layout without a phone."""
    import cv2
    import numpy as np

    img = np.zeros((312, 416, 3), np.uint8)
    cv2.rectangle(img, (60, 70), (250, 260), (150, 160, 170), -1)
    cv2.rectangle(img, (260, 150), (380, 250), (120, 130, 200), -1)
    ok, buf = cv2.imencode(".jpg", img)
    state = UiState(["person", "bicycle", "car", "motorcycle", "airplane", "bus"])
    state.push(
        jpeg=buf.tobytes(),
        detections=[
            (0.144, 0.224, 0.601, 0.833, 0.91, 0, 1, 0),
            (0.625, 0.480, 0.913, 0.801, 0.84, 2, 2, 0),
            (0.30, 0.10, 0.40, 0.60, 0.55, 5, 3, 2),
        ],
        client=("100.64.0.15", 9999),
        det_fps=55.0, infer_ms=11.2, decode_ms=0.3, stream_hz=120.0,
        rtt_ms=17.0, rtt_p95=24.0, tracks=3, moving=2, kbps=730.0, dropped=0,
    )
    state.event("client connected 100.64.0.15:9999")
    state.event("tracking: 3 objects (2 moving)")
    attach(state, title="PhoneToPC - dashboard self test")


if __name__ == "__main__":
    run_self_test()
