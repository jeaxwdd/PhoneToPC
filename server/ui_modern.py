#!/usr/bin/env python3
"""
PhoneToPC - PC analysis dashboard (Tkinter, no extra dependency besides Pillow).

Left : the phone's live picture with the tracked boxes, labels and read plates.
       Boxes come straight from the tracker every UI frame (~60 FPS), predicted to
       "now" exactly like the phone draws them - not a 2 Hz copy.
Right: the phone, speed and latency over the last 30 seconds, object counts, the
       plates being read and the event log.
Settings (language, pairing code, saved plates) open in place of the live view.

The window is a pure reader: worker threads write into UiState, a Tk after()
loop repaints on the main thread, closing it never stops the stream.

    py -3.12 ui_modern.py            # demo with a still image and fake tracks
"""

import io
import os
import threading
import time
import tkinter as tk
from collections import deque
from tkinter import font as tkfont
from tkinter import ttk

from PIL import Image, ImageDraw, ImageEnhance, ImageOps, ImageTk

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "art")


class UiState:
    """Thread-safe state shared between the server threads and the window."""

    def __init__(self, class_names=None):
        self._lock = threading.Lock()
        self.generation = 0
        self.jpeg = None
        self.boxes = None             # tracks on that very picture (None: live tracker)
        self.jpeg_gen = 0
        self.client = None            # (ip, port)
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
        self.frame_kb = 0.0
        self.plates = 0
        self.events = []
        self.class_names = list(class_names or [])
        self.tracker = None           # set by server.main: live boxes for the canvas
        self.plate_store = None       # set by server.main: saved plates (button)
        self.link = None              # set by server.main: pairing code
        self.engine_name = ""

    def push(self, **fields):
        with self._lock:
            self.generation += 1
            if "jpeg" in fields:
                self.jpeg_gen += 1
            for key, value in fields.items():
                setattr(self, key, value)

    def event(self, message, level="info"):
        with self._lock:
            self.events.append((time.time(), level, message))
            if len(self.events) > 60:
                del self.events[:-60]

    def snapshot(self):
        with self._lock:
            return {k: getattr(self, k) for k in (
                "generation", "jpeg", "boxes", "jpeg_gen", "client", "det_fps", "infer_ms", "decode_ms",
                "stream_hz", "rtt_ms", "rtt_p95", "tracks", "moving", "kbps", "dropped",
                "frame_kb", "plates", "engine_name")} | {"events": list(self.events)}


# ---------------------------------------------------------------- look
BG = "#0B0E12"
CARD = "#151A21"
RAISED = "#212832"
HOVER = "#2C3541"
LINE = "#2A323D"
TEXT = "#EEF1F5"
MUTED = "#98A2B0"
GREEN = "#34D399"
SKY = "#38BDF8"
AMBER = "#FBBF24"
RED = "#F87171"
INK = "#0B0F14"
WHITE = "#FFFFFF"

import i18n  # noqa: E402
import signs  # noqa: E402
from tracking import AIRCRAFT, DANGER_SHIFT, LIGHT_SHIFT, MOTION_SHIFT, SIGN, TRAFFIC_LIGHT, VEHICLE_CLASSES  # noqa: E402
from plate_store import load_settings, save_settings  # noqa: E402

SETTINGS = load_settings()


def use_language(lang):
    """Load every text of the window in this language (chosen in Settings)."""
    global TXT, LABELS, LIGHT_NAMES, MOTION_NAMES, CAT_NAMES
    TXT = i18n.table(lang)
    LABELS = {cls: TXT[key] for cls, key in i18n.LABEL_KEYS.items()}
    LIGHT_NAMES = (TXT["traffic_light"], TXT["light_red"], TXT["light_yellow"], TXT["light_green"])
    MOTION_NAMES = ("", " · " + TXT["stopped"], " · " + TXT["moving"])
    CAT_NAMES = (TXT["cat_person"], TXT["cat_vehicle"], TXT["cat_animal"], TXT["object"])


use_language(SETTINGS["language"])


def category(cls):
    if cls == 0:
        return 0
    if cls in VEHICLE_CLASSES or cls in AIRCRAFT:
        return 1
    if 14 <= cls <= 23:
        return 2
    return 3


CAT_COLORS = (GREEN, WHITE, AMBER, "#E5E7EB")
# Traffic light by lit lamp: unknown, red, yellow, green.
LIGHT_COLORS = ("#9CA3AF", "#FF2D2D", "#FFC400", "#00E05A")
# Vehicle: unknown, stopped, moving.
DANGER_COLOR = "#FF2D2D"        # too close, or closing in fast
MOTION_COLORS = (WHITE, AMBER, GREEN)


def format_plate(text):
    """'34HB1499' -> '34 HB 1499' (space at every letter/digit change)."""
    out = []
    for i, ch in enumerate(text):
        if i and ch.isdigit() != text[i - 1].isdigit():
            out.append(" ")
        out.append(ch)
    return "".join(out)


def pick_family(root, *names):
    have = set(tkfont.families(root))
    for n in names:
        if n in have:
            return n
    return "TkDefaultFont"


# ---------------------------------------------------------------- widgets
# Tk has no rounded shapes: they are drawn with Pillow and shown as images.
def _rounded_mask(w, h, r):
    r = max(1, min(r, w // 2, h // 2))
    disc = Image.new("L", (r * 8, r * 8), 0)
    ImageDraw.Draw(disc).ellipse((0, 0, r * 8 - 1, r * 8 - 1), fill=255)
    disc = disc.resize((r * 2, r * 2), Image.LANCZOS)
    mask = Image.new("L", (w, h), 255)
    for x, u in ((0, 0), (w - r, r)):
        for y, v in ((0, 0), (h - r, r)):
            mask.paste(disc.crop((u, v, u + r, v + r)), (x, y))
    return mask


def rounded(w, h, r, fill, bg, outline=None):
    w, h = max(8, int(w)), max(8, int(h))
    img = Image.new("RGB", (w, h), bg)
    img.paste(outline or fill, (0, 0, w, h), _rounded_mask(w, h, r))
    if outline:
        img.paste(fill, (2, 2, w - 2, h - 2), _rounded_mask(w - 4, h - 4, r - 2))
    return ImageTk.PhotoImage(img)


class Card(tk.Frame):
    """Rounded panel; put the content into .body."""

    def __init__(self, parent, padx=16, pady=12):
        super().__init__(parent, bg=parent["bg"])
        self._back = tk.Label(self, bd=0, bg=parent["bg"])
        self._back.place(x=0, y=0, relwidth=1, relheight=1)
        self.body = tk.Frame(self, bg=CARD)
        self.body.pack(fill="both", expand=True, padx=padx, pady=pady)
        self.bind("<Configure>", self._paint)

    def _paint(self, e):
        self._img = rounded(e.width, e.height, 14, CARD, self["bg"])
        self._back.configure(image=self._img)


class Button(tk.Label):
    """Rounded button: mouse, Tab + Enter/Space."""

    def __init__(self, parent, text, command, font, width=None, height=36, fill=RAISED, fg=TEXT, hover=HOVER,
                 outline=None):
        super().__init__(parent, text=text, bg=parent["bg"], fg=fg, font=font, bd=0, compound="center",
                         cursor="hand2", takefocus=1)
        self.command = command
        w = width or tkfont.Font(parent, font=font).measure(text) + 30
        bg = parent["bg"]
        up, over, focus = [rounded(w, height, 10, c, bg, o) for c, o in (
            (fill, outline), (hover, outline), (hover, SKY))]
        self.configure(image=up)
        for event, img in (("<Enter>", over), ("<Leave>", up), ("<FocusIn>", focus), ("<FocusOut>", up)):
            self.bind(event, lambda _e, i=img: self.configure(image=i))
        for event in ("<ButtonRelease-1>", "<Return>", "<space>"):
            self.bind(event, lambda _e: self.command())


class Switch(tk.Label):
    def __init__(self, parent, on, command):
        super().__init__(parent, bg=parent["bg"], bd=0, cursor="hand2", takefocus=1, highlightthickness=2,
                         highlightbackground=parent["bg"], highlightcolor=SKY)
        self.on, self.command = on, command
        self._imgs = [self._draw(parent["bg"], v) for v in (False, True)]
        self.configure(image=self._imgs[on])
        for event in ("<ButtonRelease-1>", "<Return>", "<space>"):
            self.bind(event, self._flip)

    @staticmethod
    def _draw(bg, on):
        img = Image.new("RGB", (46, 26), bg)
        img.paste(GREEN if on else HOVER, (0, 0, 46, 26), _rounded_mask(46, 26, 13))
        x = 23 if on else 3
        img.paste(INK if on else TEXT, (x, 3, x + 20, 23), _rounded_mask(20, 20, 10))
        return ImageTk.PhotoImage(img)

    def _flip(self, _e):
        self.on = not self.on
        self.configure(image=self._imgs[self.on])
        self.command(self.on)


def draw_code(cv, cx, cy, code, cell, family, bg):
    """The pairing code as 4 + 4 cells, the same picture the phone shows for typing it."""
    cv.delete("code")
    gap, mid = cell * 0.14, cell * 0.55
    cv.code_img = rounded(cell, cell * 1.22, int(cell * 0.2), RAISED, bg)
    x = cx - (8 * cell + 6 * gap + mid) / 2 + cell / 2
    for i, ch in enumerate(code):
        cv.create_image(x, cy, image=cv.code_img, tags="code")
        cv.create_text(x, cy, text=ch, fill=TEXT, font=(family, -int(cell * 0.66)), tags="code")
        x += cell + (mid if i == 3 else gap)
    cv.create_line(cx - cell * 0.12, cy, cx + cell * 0.12, cy, fill=MUTED, width=3, tags="code")


class BoxItems:
    """Canvas items of one drawn object, reused frame after frame (coords only)."""

    def __init__(self, cv, fonts):
        self.cv = cv
        self.halo = cv.create_rectangle(0, 0, 0, 0, outline="#000000", width=4)
        self.rect = cv.create_rectangle(0, 0, 0, 0, width=1)
        self.corners = [cv.create_line(0, 0, 0, 0, 0, 0, width=2, capstyle="projecting",
                                       joinstyle="miter") for _ in range(4)]
        self.chip = cv.create_polygon(0, 0, 0, 0, smooth=True, fill=INK, outline="")
        self.dot = cv.create_oval(0, 0, 0, 0, outline="")
        self.text = cv.create_text(0, 0, anchor="w", fill="white", font=fonts["label"])
        self.plate_text = cv.create_text(0, 0, anchor="w", fill="white", font=fonts["plate"])
        self.sign = cv.create_image(0, 0, anchor="nw", state="hidden")      # picture of the sign read
        self.all = [self.halo, self.rect, *self.corners, self.chip, self.dot, self.text]
        self.visible = True
        self.label_visible = True
        self.style = None        # (cls, flags) the colours/label were last set for
        self.plate_shown = ""    # text last written, "" = hidden
        self.hide()

    def hide(self):
        if self.visible:
            for i in self.all:
                self.cv.itemconfigure(i, state="hidden")
            self.visible = False
        self.cv.itemconfigure(self.sign, state="hidden")
        self.set_plate("")

    def set_plate(self, text):
        if text != self.plate_shown:
            self.plate_shown = text
            self.cv.itemconfigure(self.plate_text, text=text)

    def show(self):
        if not self.visible:
            for i in self.all:
                self.cv.itemconfigure(i, state="normal")
            self.visible = True
            self.label_visible = True


class Dashboard:
    FRAME_MS = 16            # ~60 FPS box animation
    STATS_MS = 250
    SIDE = 348               # right column, px

    def __init__(self, state, class_names=None, title="PhoneToPC - Analiz"):
        self.state = state
        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg=BG)
        try:
            self._logo = Image.open(os.path.join(ART, "icon.png")).convert("RGBA")
            self._icons = [ImageTk.PhotoImage(self._logo.resize((s, s), Image.LANCZOS)) for s in (64, 32, 16)]
            self.root.iconphoto(True, *self._icons)
            if os.name == "nt":
                self.root.iconbitmap(os.path.join(ART, "icon.ico"))     # title bar, task bar
            self._logo = ImageTk.PhotoImage(self._logo.resize((34, 34), Image.LANCZOS))
            self._backdrop = ImageEnhance.Brightness(
                Image.open(os.path.join(ART, "photo.jpg")).convert("RGB")).enhance(0.24)
        except (OSError, tk.TclError):      # the pictures are decoration
            self._logo = self._backdrop = None
        w = min(1480, self.root.winfo_screenwidth() - 40)
        h = min(880, self.root.winfo_screenheight() - 100)
        self.root.geometry(f"{w}x{h}")
        self.root.minsize(1040, 800)

        fam = pick_family(self.root, "Bahnschrift", "Segoe UI", "Helvetica")
        fam_semi = pick_family(self.root, "Bahnschrift SemiBold", "Segoe UI Semibold", fam)
        fam_cond = pick_family(self.root, "Bahnschrift SemiBold Condensed", fam_semi)
        self.fonts = {
            "title": (fam_semi, 18),
            "h1": (fam_semi, 20),
            "button": (fam_semi, 11),
            "big": (fam_semi, 26),
            "value": (fam_semi, 14),
            "cap": (fam, 9),
            "row": (fam, 11),
            "label": tkfont.Font(self.root, family=fam_semi, size=10),
            "plate": tkfont.Font(self.root, family=fam_cond, size=-16),
            "plate_list": (fam_cond, 15),
            "log": ("Consolas", 9),
        }
        self._family = fam_semi
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.layout("Dark.Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
            ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
        style.configure("Dark.Vertical.TScrollbar", background=HOVER, troughcolor=CARD, bordercolor=CARD,
                        lightcolor=HOVER, darkcolor=HOVER, width=10, relief="flat")
        style.map("Dark.Vertical.TScrollbar", background=[("active", MUTED), ("disabled", CARD)])
        self._history = deque(maxlen=120)   # (det_fps, rtt_ms) every 250 ms = 30 s
        self._last_stats = 0.0
        self._draw_frames = 0
        self._draw_t0 = time.perf_counter()
        self.draw_fps = 0.0
        self.closed = False
        self._tab = None                    # open settings tab, None = live view
        self._sign_photos = {}              # (wire class, px) -> PhotoImage
        self._sign_ids = {}                 # track id -> sign last noted for it
        self._signs_seen = deque(maxlen=5)  # wire classes, newest first
        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Escape>", lambda _e: self._open(None))
        if hasattr(__import__("ctypes"), "windll"):
            # Windows' default 15.6 ms timer turns after(16) into ~31 ms: 1 ms
            # resolution lets the box animation really run at ~60 FPS.
            try:
                import ctypes
                ctypes.windll.winmm.timeBeginPeriod(1)
                self.root.update_idletasks()
                top = ctypes.windll.user32.GetParent(self.root.winfo_id())     # dark title bar
                ctypes.windll.dwmapi.DwmSetWindowAttribute(top, 20, ctypes.byref(ctypes.c_int(1)), 4)
            except Exception:
                pass
        self._next_tick = time.perf_counter()
        self.root.after(self.FRAME_MS, self._tick)

    # ------------------------------------------------------------ layout
    def _build(self):
        """The whole window in the current language (again after a language change)."""
        for child in self.root.winfo_children():
            child.destroy()
        self._label_w = {}
        self._placed = []
        self._pool = []
        self._photo = self._jpeg = self._boxes = None
        self._img_box = (0, 0, 1, 1)        # x, y, w, h of the picture on the canvas
        self._jpeg_gen = -1
        self._waiting = self._plates_shown = self._signs_shown = self._last_event = None
        self.page = None

        r, f = self.root, self.fonts
        r.columnconfigure(0, weight=1)
        r.rowconfigure(1, weight=1)

        head = tk.Frame(r, bg=BG)
        head.grid(row=0, column=0, columnspan=2, sticky="ew", padx=20, pady=(14, 10))
        if self._logo is not None:
            tk.Label(head, image=self._logo, bg=BG, bd=0).pack(side="left", padx=(0, 10))
        tk.Label(head, text="PhoneToPC", bg=BG, fg=TEXT, font=f["title"]).pack(side="left")
        self.pill = tk.Label(head, bg=BG, font=f["button"])
        self.pill.pack(side="left", padx=(16, 0), pady=(3, 0))
        self.settings_btn = Button(head, TXT["settings"], lambda: self._open(None if self._tab else "language"),
                                   f["button"], width=130)
        self.settings_btn.pack(side="right")
        Button(head, TXT["saved_plates"], lambda: self._open("saved_plates"), f["button"]).pack(
            side="right", padx=(0, 8))
        self.code_lbl = tk.Label(head, text="", bg=BG, fg=AMBER, font=f["button"])
        self.code_lbl.pack(side="right", padx=(0, 16))

        self.cv = tk.Canvas(r, bg="#050709", highlightthickness=0, bd=0)
        self.cv.grid(row=1, column=0, sticky="nsew", padx=(20, 6), pady=(0, 20))
        self.img_item = self.cv.create_image(0, 0, anchor="nw")
        self.fps_text = self.cv.create_text(0, 0, anchor="ne", fill=MUTED, font=f["cap"])
        # Re-fit the picture when the window is resized (the first frame usually
        # arrives before the canvas has its real size).
        self.cv.bind("<Configure>", self._resized)

        side = tk.Frame(r, bg=BG, width=self.SIDE)
        side.grid(row=1, column=1, sticky="ns", padx=(6, 20), pady=(0, 20))
        side.grid_propagate(False)
        side.columnconfigure(0, weight=1)
        side.rowconfigure(5, weight=1)
        cards = [Card(side) for _ in range(6)]
        for i, c in enumerate(cards):
            c.grid(row=i, column=0, sticky="nsew", pady=(0 if i == 0 else 10, 0))
        phone, speed, scene, plates, sign_card, events = [c.body for c in cards]

        self.client_lbl = tk.Label(phone, bg=CARD, font=f["value"], anchor="w")
        self.client_lbl.pack(fill="x")
        self.engine_lbl = tk.Label(phone, text="", bg=CARD, fg=MUTED, font=f["cap"], anchor="w")
        self.engine_lbl.pack(fill="x")

        # Two numbers that matter, over their last 30 seconds; the rest small below.
        self.stat = {}
        top = tk.Frame(speed, bg=CARD)
        top.pack(fill="x")
        for i, (key, color) in enumerate((("det", SKY), ("rtt", AMBER))):
            box = tk.Frame(top, bg=CARD)
            box.grid(row=0, column=i, sticky="w")
            top.columnconfigure(i, weight=1, uniform="n")
            self.stat[key] = tk.Label(box, text="–", bg=CARD, fg=color, font=f["big"], anchor="w")
            self.stat[key].pack(fill="x")
            tk.Label(box, text=TXT["c_" + key], bg=CARD, fg=MUTED, font=f["cap"], anchor="w").pack(fill="x")
        self.graph = tk.Canvas(speed, bg=CARD, height=64, width=10, highlightthickness=0)
        self.graph.pack(fill="x", pady=(8, 6))
        self.g_base = self.graph.create_line(0, 0, 0, 0, fill=LINE)
        self.g_det = self.graph.create_line(0, 0, 0, 0, fill=SKY, width=2, smooth=True)
        self.g_rtt = self.graph.create_line(0, 0, 0, 0, fill=AMBER, width=2, smooth=True)
        for key in ("stream", "infer", "kbps", "drop"):
            line = tk.Frame(speed, bg=CARD)
            line.pack(fill="x", pady=1)
            tk.Label(line, text=TXT["c_" + key], bg=CARD, fg=MUTED, font=f["cap"]).pack(side="left")
            self.stat[key] = tk.Label(line, text="–", bg=CARD, fg=TEXT, font=f["button"])
            self.stat[key].pack(side="right")

        self.count_lbls = []
        for i in range(3):
            box = tk.Frame(scene, bg=CARD)
            box.grid(row=0, column=i, sticky="w")
            scene.columnconfigure(i, weight=1, uniform="n")
            v = tk.Label(box, text="0", bg=CARD, fg=CAT_COLORS[i], font=f["big"], anchor="w")
            v.pack(fill="x")
            tk.Label(box, text=CAT_NAMES[i], bg=CARD, fg=MUTED, font=f["cap"], anchor="w").pack(fill="x")
            self.count_lbls.append(v)

        self._caption(plates, TXT["s_plates"])
        self.plates_box = tk.Frame(plates, bg=CARD)
        self.plates_box.pack(fill="x")

        self._caption(sign_card, TXT["s_signs"])
        self.signs_box = tk.Frame(sign_card, bg=CARD, height=72)
        self.signs_box.pack(fill="x")
        self.signs_box.pack_propagate(False)

        self._caption(events, TXT["s_events"])
        self.log = tk.Text(events, bg=CARD, fg="#B6BEC9", font=f["log"], height=3, width=10,
                           wrap="word", bd=0, highlightthickness=0, state="disabled")
        self.log.pack(fill="both", expand=True)
        if self._tab:
            self._open(self._tab)

    def _caption(self, parent, text):
        tk.Label(parent, text=text, bg=CARD, fg=MUTED, font=self.fonts["cap"], anchor="w").pack(
            fill="x", pady=(0, 6))

    def _resized(self, _e):
        self._waiting = None
        if self._jpeg:
            self._draw_frame(self._jpeg)

    def _draw_waiting(self):
        """No picture yet: the code to type into the phone, as large as fits."""
        link, cv = self.state.link, self.cv
        now = (link.code if link else "", self._photo is None)
        if now == self._waiting:
            return
        self._waiting = now
        cv.delete("wait", "code")
        if self._photo is not None:
            return
        x, y = cv.winfo_width() / 2, cv.winfo_height() / 2
        wide = cv.winfo_width() - 60
        if self._backdrop is not None:
            self._wait_img = ImageTk.PhotoImage(ImageOps.fit(
                self._backdrop, (max(1, cv.winfo_width()), max(1, cv.winfo_height())), Image.BILINEAR))
            cv.create_image(0, 0, image=self._wait_img, anchor="nw", tags="wait")
        if link is None:
            cv.create_text(x, y, text=TXT["press_connect"], fill=MUTED, font=self.fonts["row"], width=wide,
                           tags="wait")
            return
        cell = min(76, wide / 10)
        cv.create_text(x, y - cell * 1.25, text=TXT["pair_hint"], fill=TEXT, font=self.fonts["h1"], width=wide,
                       anchor="s", justify="center", tags="wait")
        draw_code(cv, x, y, link.code, cell, self._family, cv["bg"])
        cv.create_text(x, y + cell * 1.1, text=TXT["code_permanent"], fill=MUTED, font=self.fonts["row"],
                       width=wide, anchor="n", justify="center", tags="wait")

    # ------------------------------------------------------------ loop
    def _tick(self):
        if self.closed:
            return
        try:
            snap = self.state.snapshot()
            if self._tab is None:
                if snap["jpeg"] is not None and snap["jpeg_gen"] != self._jpeg_gen:
                    self._jpeg_gen = snap["jpeg_gen"]
                    self._draw_frame(snap["jpeg"])
                    self._boxes = snap["boxes"]
                self._draw_boxes()
            now = time.perf_counter()
            if now - self._last_stats >= self.STATS_MS / 1000.0:
                self._last_stats = now
                self._draw_stats(snap)
            self._draw_frames += 1
            if now - self._draw_t0 >= 1.0:
                self.draw_fps = self._draw_frames / (now - self._draw_t0)
                self._draw_frames = 0
                self._draw_t0 = now
        except Exception as exc:                 # never kill the window on bad data
            print(f"[ui] {exc}")
        # Absolute schedule: the time spent drawing is not added to the period.
        self._next_tick += self.FRAME_MS / 1000.0
        delay = self._next_tick - time.perf_counter()
        if delay < -0.1:
            self._next_tick = time.perf_counter()
        self.root.after(max(1, int(delay * 1000)), self._tick)

    def _fit(self, iw, ih):
        cw = max(1, self.cv.winfo_width())
        ch = max(1, self.cv.winfo_height())
        s = min(cw / iw, ch / ih)
        w, h = max(1, int(iw * s)), max(1, int(ih * s))
        return (cw - w) // 2, (ch - h) // 2, w, h

    def _draw_frame(self, jpeg):
        self._jpeg = jpeg
        if isinstance(jpeg, Image.Image):           # already decoded (video)
            img = jpeg
        else:
            img = Image.open(io.BytesIO(jpeg))
            img.draft("RGB", img.size)
        img = img.convert("RGB")
        x, y, w, h = self._fit(*img.size)
        self._img_box = (x, y, w, h)
        img = img.resize((w, h), Image.BILINEAR)
        if self._photo is not None and (self._photo.width(), self._photo.height()) == (w, h):
            self._photo.paste(img)
        else:
            self._photo = ImageTk.PhotoImage(img)
            self.cv.itemconfigure(self.img_item, image=self._photo)
        self.cv.coords(self.img_item, x, y)

    def _label_width(self, text):
        w = self._label_w.get(text)
        if w is None:
            w = self.fonts["label"].measure(text)
            if len(self._label_w) > 500:
                self._label_w.clear()
            self._label_w[text] = w
        return w

    def _draw_boxes(self):
        cv = self.cv
        cv.coords(self.fps_text, cv.winfo_width() - 8, 6)
        cv.itemconfigure(self.fps_text, text=f"{self.draw_fps:.0f} fps")
        self._draw_waiting()
        tracker = self.state.tracker
        if self._boxes is not None:
            tracks = self._boxes
        else:
            tracks = tracker.snapshot() if tracker is not None and self._photo is not None else []
        ox, oy, w, h = self._img_box
        while len(self._pool) < len(tracks):
            self._pool.append(BoxItems(cv, self.fonts))
        self._placed = []
        for i, t in enumerate(tracks):
            self._draw_one(self._pool[i], t, ox, oy, w, h)
        for items in self._pool[len(tracks):]:
            items.hide()

    def _draw_one(self, it, t, ox, oy, w, h):
        cv = self.cv
        x1, y1 = ox + t.x1 * w, oy + t.y1 * h
        x2, y2 = ox + t.x2 * w, oy + t.y2 * h
        light = t.cls == TRAFFIC_LIGHT
        if t.cls >= SIGN:
            color, label = SKY, signs.name(t.cls, self._lang()) or TXT["object"]
        elif light:       # own look: solid square-cornered frame in the lamp's colour
            lamp = (t.flags >> LIGHT_SHIFT) & 3
            color, label = LIGHT_COLORS[lamp], LIGHT_NAMES[lamp]
            x1, y1, x2, y2 = x1 - 4, y1 - 4, x2 + 4, y2 + 4
        else:
            color = SKY if t.cls in AIRCRAFT else CAT_COLORS[category(t.cls)]
            label = LABELS.get(t.cls, TXT["object"])
        dot = color
        if t.cls in VEHICLE_CLASSES:
            motion = (t.flags >> MOTION_SHIFT) & 3
            dot, label = MOTION_COLORS[motion], label + MOTION_NAMES[motion]
        if t.flags >> DANGER_SHIFT:
            color = DANGER_COLOR
        if not it.visible:
            it.style = None         # its sign picture was hidden with it
        it.show()
        cv.coords(it.halo, x1, y1, x2, y2)
        cv.coords(it.rect, x1, y1, x2, y2)
        style = (t.cls, t.flags & ~2)           # ~2: "paired" does not change the look
        restyle = it.style != style
        if restyle:
            it.style = style
            cv.itemconfigure(it.rect, outline=color, width=4 if light else 3 if color == DANGER_COLOR else 1,
                             dash=(4, 3) if t.flags & 1 and not light else ())
            cv.itemconfigure(it.halo, width=8 if light else 3)
            cv.itemconfigure(it.chip, fill=color if light else INK)
            cv.itemconfigure(it.dot, fill=INK if light else dot)
            cv.itemconfigure(it.text, text=label, fill=INK if light else "white")
        photo = self._sign_photo(t.cls, 44) if t.cls >= SIGN else None
        if photo:
            right = x2 + 6 + 44 <= ox + w
            cv.coords(it.sign, x2 + 6 if right else x1 - 50, y1)
        if restyle:
            cv.itemconfigure(it.sign, image=photo or "", state="normal" if photo else "hidden")
        c = 0 if light else min(6, (x2 - x1) * 0.2, (y2 - y1) * 0.2)      # short corner ticks
        for line, pts in zip(it.corners, (
                (x1, y1 + c, x1, y1, x1 + c, y1), (x2 - c, y1, x2, y1, x2, y1 + c),
                (x1, y2 - c, x1, y2, x1 + c, y2), (x2 - c, y2, x2, y2, x2, y2 - c))):
            cv.coords(line, *pts)
            if restyle:
                cv.itemconfigure(line, fill=color)
        tw = self._label_width(label)
        plate = format_plate(t.plate[4]) if t.plate is not None else ""
        # plate text in the bold plate font right after the name (no plate graphic)
        pw = self.fonts["plate"].measure(plate) + 10 if plate else 0
        chip_h = 22
        cx = min(x1, ox + w - tw - pw - 32)
        cx2 = cx + tw + pw + 30
        cy = y1 - chip_h - 3
        if cy < oy or self._overlaps(cx, cy, cx2, cy + chip_h):
            cy = y1 + 3                          # no room above: inside the box
        show = not self._overlaps(cx, cy, cx2, cy + chip_h)   # crowd: box only
        if light and not lamp:
            show = False        # seen from behind: frame only, keep its lit neighbours readable
        if show != it.label_visible:
            for i in (it.chip, it.dot, it.text):
                cv.itemconfigure(i, state="normal" if show else "hidden")
            it.label_visible = show
        it.set_plate(plate if show else "")
        if not show:
            return
        self._placed.append((cx, cy, cx2, cy + chip_h))
        r = chip_h / 2
        cv.coords(it.chip, cx + r, cy, cx2 - r, cy, cx2, cy, cx2, cy + chip_h, cx2 - r, cy + chip_h,
                  cx + r, cy + chip_h, cx, cy + chip_h, cx, cy)
        cv.coords(it.dot, cx + 8, cy + 8, cx + 14, cy + 14)
        cv.coords(it.text, cx + 20, cy + chip_h / 2)
        if plate:
            cv.coords(it.plate_text, cx + 30 + tw, cy + chip_h / 2)
            cv.tag_raise(it.plate_text)

    def _lang(self):
        return i18n.LANGS.index(SETTINGS["language"])

    def _sign_photo(self, cls, px):
        if (cls, px) not in self._sign_photos:
            try:
                pic = Image.open(signs.icon(cls)).convert("RGBA")
                self._sign_photos[cls, px] = ImageTk.PhotoImage(ImageOps.contain(pic, (px, px), Image.LANCZOS))
            except (OSError, AttributeError, TypeError):
                self._sign_photos[cls, px] = None
        return self._sign_photos[cls, px]

    def _overlaps(self, l, t, r, b):
        return any(l < pr and r > pl and t < pb and b > pt for pl, pt, pr, pb in self._placed)

    # ------------------------------------------------------------ settings page
    def _open(self, tab):
        """Show a settings tab in place of the live view; None goes back to it."""
        if self.page is not None:
            self.page.destroy()
            self.page = None
        self._tab = tab
        self.settings_btn.configure(text=TXT["close"] if tab else TXT["settings"])
        if tab is None:
            return
        f = self.fonts
        page = self.page = tk.Frame(self.root, bg=BG)
        page.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=20, pady=(0, 20))
        page.columnconfigure(1, weight=1)
        page.rowconfigure(0, weight=1)
        nav = tk.Frame(page, bg=BG)
        nav.grid(row=0, column=0, sticky="n", padx=(0, 16))
        for key in ("language", "connection", "power_off", "saved_plates"):
            on = key == tab
            Button(nav, TXT[key], lambda k=key: self._open(k), f["button"], width=210, height=44,
                   fill=RAISED if on else BG, fg=TEXT if on else MUTED).pack(pady=(0, 6))
        card = Card(page, 28, 24)
        card.grid(row=0, column=1, sticky="nsew")
        tk.Label(card.body, text=TXT[tab], bg=CARD, fg=TEXT, font=f["h1"], anchor="w").pack(fill="x", pady=(0, 16))
        {"language": self._tab_language, "connection": self._tab_connection, "power_off": self._tab_power,
         "saved_plates": self._tab_plates}[tab](card.body)

    def _tab_language(self, body):
        grid = tk.Frame(body, bg=CARD)
        grid.pack(anchor="w")
        for i, (lang, name) in enumerate(zip(i18n.LANGS, i18n.NAMES)):
            on = lang == SETTINGS["language"]
            Button(grid, name, lambda v=lang: self._set_language(v), self.fonts["button"], width=166, height=48,
                   fg=GREEN if on else TEXT, outline=GREEN if on else None).grid(
                row=i // 4, column=i % 4, padx=(0, 8), pady=(0, 8))

    def _set_language(self, lang):
        SETTINGS["language"] = lang
        save_settings(SETTINGS)
        use_language(lang)
        self._build()

    def _tab_connection(self, body):
        link, f = self.state.link, self.fonts
        if link is None:
            tk.Label(body, text=TXT["press_connect"], bg=CARD, fg=MUTED, font=f["row"]).pack(anchor="w")
            return
        tk.Label(body, text=TXT["pair_hint"], bg=CARD, fg=TEXT, font=f["row"]).pack(anchor="w")
        cells = tk.Canvas(body, bg=CARD, highlightthickness=0, width=470, height=76)
        cells.pack(anchor="w", pady=(10, 8))
        draw_code(cells, 235, 38, link.code, 50, self._family, CARD)
        tk.Label(body, text=TXT["code_permanent"], bg=CARD, fg=MUTED, font=f["row"]).pack(anchor="w")

        row = tk.Frame(body, bg=CARD)
        row.pack(anchor="w", pady=(14, 0))

        def copy():
            self.root.clipboard_clear()
            self.root.clipboard_append(f"{link.code[:4]}-{link.code[4:]}")
            copy_btn.configure(text=TXT["copied"])
        copy_btn = Button(row, TXT["copy"], copy, f["button"], width=150)
        copy_btn.pack(side="left", padx=(0, 10))
        self._asking_button(row, TXT["change_code"], TXT["change_code_ask"], link.change_code)

        tk.Frame(body, bg=LINE, height=1).pack(fill="x", pady=22)
        tk.Label(body, text=TXT["paired_phones"], bg=CARD, fg=TEXT, font=f["value"]).pack(anchor="w", pady=(0, 8))
        for phone in link.phones[-8:]:
            tk.Label(body, text=phone["name"], bg=CARD, fg=TEXT, font=f["row"]).pack(anchor="w", pady=2)
        row = tk.Frame(body, bg=CARD)
        row.pack(anchor="w", pady=(10, 0))
        if link.phones:
            self._asking_button(row, TXT["forget_phones"], TXT["forget_ask"], link.forget_all)
        else:
            tk.Label(row, text=TXT["no_phones"], bg=CARD, fg=MUTED, font=f["row"]).pack()

    def _tab_power(self, body):
        link, f = self.state.link, self.fonts
        if link is None:
            tk.Label(body, text=TXT["press_connect"], bg=CARD, fg=MUTED, font=f["row"]).pack(anchor="w")
            return
        tk.Label(body, text=TXT["off_info"], bg=CARD, fg=TEXT, font=f["row"], wraplength=620, justify="left").pack(
            anchor="w")
        tk.Label(body, text=("✓  " + TXT["off_set"]) if link.off else TXT["off_unset"], bg=CARD,
                 fg=GREEN if link.off else AMBER, font=f["value"]).pack(anchor="w", pady=(18, 22))
        hint = tk.Label(body, text=TXT["off_new"], bg=CARD, fg=MUTED, font=f["row"])
        hint.pack(anchor="w", pady=(0, 6))
        row = tk.Frame(body, bg=CARD)
        row.pack(anchor="w")
        # Readable while typing: a typo would only be noticed far away from this PC.
        field = tk.Entry(row, width=26, bg=RAISED, fg=TEXT, insertbackground=TEXT, font=f["value"], bd=0,
                         highlightthickness=2, highlightbackground=LINE, highlightcolor=SKY)
        field.pack(side="left", ipady=6, padx=(0, 10))

        def save(_e=None):
            password = field.get()
            if not 6 <= len(password) <= 64 or password != password.strip():
                hint.configure(fg=RED)
                return
            link.set_off_password(password)
            self._open(self._tab)
        field.bind("<Return>", save)
        Button(row, TXT["save"], save, f["button"], fill=GREEN, fg=INK, hover="#6EE7B7").pack(side="left")
        if link.off:
            row = tk.Frame(body, bg=CARD)
            row.pack(anchor="w", pady=(26, 0))
            self._asking_button(row, TXT["off_remove"], TXT["off_remove_ask"], lambda: link.set_off_password(None))

    def _asking_button(self, row, text, question, action):
        """A button that cannot be undone: it first says what will happen."""
        f = self.fonts["button"]

        def ask():
            for child in row.winfo_children():
                child.destroy()
            tk.Label(row, text=question, bg=CARD, fg=AMBER, font=self.fonts["row"], wraplength=620,
                     justify="left").pack(anchor="w", pady=(0, 10))
            Button(row, text, lambda: (action(), self._open(self._tab)), f, fill=RED, fg=INK, hover="#FCA5A5").pack(
                side="left", padx=(0, 10))
            Button(row, TXT["cancel"], lambda: self._open(self._tab), f).pack(side="left")
        Button(row, text, ask, f).pack(side="left")

    def _tab_plates(self, body):
        store, f = self.state.plate_store, self.fonts
        row = tk.Frame(body, bg=CARD)
        row.pack(fill="x", pady=(0, 14))

        def auto_delete(on):
            SETTINGS["auto_delete"] = on
            save_settings(SETTINGS)
            if store is not None:
                store.auto_delete = on
                store.purge()
                self._open(self._tab)
        Switch(row, SETTINGS["auto_delete"], auto_delete).pack(side="left")
        tk.Label(row, text=TXT["auto_delete"], bg=CARD, fg=TEXT, font=f["row"]).pack(side="left", padx=12)
        if store is not None:
            Button(row, TXT["open_folder"], lambda: os.startfile(store.dir), f["button"]).pack(side="right")

        entries = store.entries() if store is not None else []
        if not entries:
            tk.Label(body, text=TXT["no_saved"], bg=CARD, fg=MUTED, font=f["row"]).pack(anchor="w")
            return
        view = tk.Canvas(body, bg=CARD, highlightthickness=0)
        bar = ttk.Scrollbar(body, command=view.yview, style="Dark.Vertical.TScrollbar")
        view.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        view.pack(fill="both", expand=True)
        inner = tk.Frame(view, bg=CARD)
        item = view.create_window(0, 0, window=inner, anchor="nw")
        inner.bind("<Configure>", lambda _e: view.configure(scrollregion=view.bbox("all")))
        view.bind("<Configure>", lambda e: view.itemconfigure(item, width=e.width))
        view.bind_all("<MouseWheel>", lambda e: view.winfo_exists() and inner.winfo_height() > view.winfo_height()
                      and view.yview_scroll(-e.delta // 60, "units"))
        view.thumbs = []                     # keep PhotoImages alive
        for when, plate, country, photo in entries[:300]:
            line = tk.Frame(inner, bg=CARD)
            line.pack(fill="x")
            thumb = tk.Frame(line, bg=CARD, width=132, height=84)
            thumb.pack_propagate(False)
            thumb.pack(side="left")
            try:
                im = Image.open(photo)
                im.thumbnail((120, 76))
                view.thumbs.append(ImageTk.PhotoImage(im))
                tk.Label(thumb, image=view.thumbs[-1], bg=CARD).pack(side="left")
            except (OSError, AttributeError):
                pass
            tk.Label(line, text=format_plate(plate), bg=CARD, fg=TEXT, font=f["plate_list"], width=14,
                     anchor="w").pack(side="left", padx=12)
            tk.Label(line, text=country, bg=CARD, fg=MUTED, font=f["row"], width=5).pack(side="left")
            tk.Label(line, text=time.strftime("%d.%m.%Y  %H:%M", time.localtime(when)), bg=CARD, fg=MUTED,
                     font=f["row"]).pack(side="right", padx=12)
            tk.Frame(inner, bg=LINE, height=1).pack(fill="x")

    # ------------------------------------------------------------ side column
    def _draw_stats(self, snap):
        client = snap["client"]
        live = client is not None and snap["stream_hz"] > 1
        self.pill.configure(text="●  " + (TXT["live"] if live else TXT["waiting_phone"]),
                            fg=GREEN if live else AMBER)
        link = self.state.link
        if link is not None:        # big code while nothing was shown yet, afterwards in the header
            self.code_lbl.configure(text="" if live or self._photo is None or self._tab else
                                    f"{TXT['pair_hint']}:  {link.code[:4]}-{link.code[4:]}")
        name = link.live.name if link is not None and getattr(link, "live", None) else client and client[0]
        self.client_lbl.configure(text=f"{TXT['phone']}  {name}" if client else TXT["no_client"],
                                  fg=TEXT if client else MUTED)
        if snap["engine_name"]:
            self.engine_lbl.configure(text=f"YOLOv8 · {snap['engine_name']} · {snap['frame_kb']:.0f} KB")
        for key, text in (("det", f"{snap['det_fps']:.0f}"), ("rtt", f"{snap['rtt_ms']:.0f} ({snap['rtt_p95']:.0f})"),
                          ("stream", f"{snap['stream_hz']:.0f}"), ("infer", f"{snap['infer_ms']:.1f}"),
                          ("kbps", f"{snap['kbps']:.0f}"), ("drop", f"{snap['dropped']}")):
            self.stat[key].configure(text=text)

        tracker = self.state.tracker
        tracks = tracker.snapshot() if tracker is not None else []
        counts = [0, 0, 0, 0]
        for t in tracks:
            counts[category(t.cls)] += 1
        for lbl, n in zip(self.count_lbls, counts):
            lbl.configure(text=str(n))
        self._draw_plates([t for t in tracks if t.plate is not None])
        self._draw_signs({t.track_id: t.cls for t in tracks if t.cls >= SIGN})

        self._history.append((snap["det_fps"], snap["rtt_ms"]))
        self._draw_graph()
        events = snap["events"]
        if events and events[-1] != self._last_event:
            self._last_event = events[-1]
            self.log.configure(state="normal")
            self.log.delete("1.0", "end")
            self.log.insert("end", "\n".join(
                f"{time.strftime('%H:%M:%S', time.localtime(t))}  {msg}" for t, _lvl, msg in events[-30:]))
            self.log.configure(state="disabled")
            self.log.see("end")

    def _draw_plates(self, with_plates):
        with_plates.sort(key=lambda t: -t.plate[6])
        now = [(format_plate(t.plate[4]), f"{t.plate[5]}  {t.plate[6] * 100:.0f}%") for t in with_plates[:3]]
        if now == self._plates_shown:
            return
        self._plates_shown = now
        for child in self.plates_box.winfo_children():
            child.destroy()
        if not now:
            tk.Label(self.plates_box, text=TXT["no_plates"], bg=CARD, fg=MUTED, font=self.fonts["row"],
                     anchor="w").pack(fill="x")
        for plate, meta in now:
            row = tk.Frame(self.plates_box, bg=CARD)
            row.pack(fill="x")
            tk.Label(row, text=plate, bg=CARD, fg=TEXT, font=self.fonts["plate_list"]).pack(side="left")
            tk.Label(row, text=meta, bg=CARD, fg=MUTED, font=self.fonts["cap"]).pack(side="right")

    def _draw_signs(self, now):
        """The last signs passed, newest first."""
        for tid, cls in now.items():
            if self._sign_ids.get(tid) == cls:
                continue
            if cls in self._signs_seen:
                self._signs_seen.remove(cls)
            self._signs_seen.appendleft(cls)
        self._sign_ids = now
        seen = list(self._signs_seen)
        if seen == self._signs_shown:
            return
        self._signs_shown = seen
        for child in self.signs_box.winfo_children():
            child.destroy()
        if not seen:
            tk.Label(self.signs_box, text=TXT["no_signs"], bg=CARD, fg=MUTED, font=self.fonts["row"],
                     anchor="w").pack(fill="x")
            return
        pics = tk.Frame(self.signs_box, bg=CARD)
        pics.pack(fill="x")
        for i, cls in enumerate(seen):
            tk.Label(pics, image=self._sign_photo(cls, 48 if i == 0 else 38) or "", bg=CARD, bd=0).pack(
                side="left", padx=(0, 10))
        tk.Label(self.signs_box, text=signs.name(seen[0], self._lang()), bg=CARD, fg=TEXT, font=self.fonts["row"],
                 anchor="w").pack(fill="x")

    def _draw_graph(self):
        g = self.graph
        gw, gh = max(10, g.winfo_width()), max(10, g.winfo_height())
        g.coords(self.g_base, 0, gh - 2, gw, gh - 2)
        hist = list(self._history)
        if len(hist) < 2:
            return
        top_det = max(30.0, max(d for d, _ in hist) * 1.15)
        top_rtt = max(50.0, max(r for _, r in hist) * 1.15)
        step = gw / (self._history.maxlen - 1)
        x0 = gw - step * (len(hist) - 1)
        det_pts, rtt_pts = [], []
        for i, (d, r) in enumerate(hist):
            x = x0 + i * step
            det_pts += [x, gh - 4 - (gh - 8) * d / top_det]
            rtt_pts += [x, gh - 4 - (gh - 8) * r / top_rtt]
        g.coords(self.g_det, *det_pts)
        g.coords(self.g_rtt, *rtt_pts)

    # ------------------------------------------------------------ lifecycle
    def run(self):
        self.root.mainloop()

    def close(self):
        self.closed = True
        try:
            self.root.destroy()
        except Exception:
            pass


def attach(state, class_names=None, title="PhoneToPC - Analiz"):
    """Entry point used by server.py."""
    if class_names:
        state.class_names = list(class_names)
    window = Dashboard(state, class_names, title)
    try:
        import pyi_splash               # only inside the exe: its start picture
        pyi_splash.close()
    except Exception:
        pass
    window.run()


if __name__ == "__main__":
    # Demo: a still frame, a moving car with a plate, a person and a dog.
    import math
    import sys

    from tracking import Tracker

    class Det:
        def __init__(self, x1, y1, x2, y2, conf, cls):
            self.x1, self.y1, self.x2, self.y2, self.conf, self.cls = x1, y1, x2, y2, conf, cls

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "assets", "bus.jpg")
    crowd = "--crowd" in sys.argv          # 20 cars of mixed size, all with plates
    args = [a for a in sys.argv[1:] if a != "--crowd"]
    with open(args[0] if args else path, "rb") as fh:
        jpeg = fh.read()
    st = UiState()
    st.tracker = Tracker()
    st.engine_name = "Dml (demo)"
    st.push(jpeg=jpeg, client=("100.64.0.7", 50123))
    st.event("demo started")

    def feed():
        t0 = time.perf_counter()
        n = 0
        while True:
            t = time.perf_counter() - t0
            cx = 0.3 + 0.2 * math.sin(t * 0.6)
            if crowd:
                dets, k = [], 0
                for row, (y, s) in enumerate(((0.08, 0.07), (0.25, 0.10), (0.45, 0.14), (0.68, 0.19))):
                    for c in range(5):
                        x = 0.02 + c * 0.195 + 0.01 * math.sin(t + k)
                        dets.append(Det(x, y, x + s * 1.3, y + s, 0.8, 2))
                        k += 1
                st.tracker.update(dets, now=time.perf_counter())
                if n % 30 == 0:
                    st.tracker.attach_plates([(tr.id, (0.3, 0.7, 0.7, 0.85), f"{34 + i:02d}ABC{100 + i}", "TR")
                                              for i, tr in enumerate(st.tracker.tracks)])
                st.push(det_fps=30.0, tracks=20, stream_hz=120)
                n += 1
                time.sleep(1 / 30)
                continue
            st.tracker.update([Det(cx - 0.12, 0.45, cx + 0.12, 0.75, 0.91, 2),
                               Det(0.70, 0.30, 0.80, 0.80, 0.84, 0),
                               Det(0.82, 0.70, 0.95, 0.88, 0.66, 16)], now=time.perf_counter())
            if n % 30 == 0:
                car = next(tr for tr in st.tracker.tracks if tr.cls == 2)
                st.tracker.attach_plates([(car.id, (0.32, 0.70, 0.68, 0.84), "34HB1499", "TR")])
            st.push(det_fps=30.0, infer_ms=6.2, decode_ms=0.4, stream_hz=120, rtt_ms=38 + 5 * math.sin(t),
                    rtt_p95=52, kbps=640, dropped=3, frame_kb=21.4, tracks=3)
            n += 1
            time.sleep(1 / 30)

    threading.Thread(target=feed, daemon=True).start()
    attach(st, None)
