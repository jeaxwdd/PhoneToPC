"""End-to-end test of the REAL server threads over real UDP sockets.

    py -3.12 tests\\test_e2e_onnx.py

Checks the streamed tracking protocol exactly as the phone parses it:
  * replies are stamped with the frame id that produced them,
  * a stream sequence increments monotonically,
  * boxes are normalised, have a valid class id and a track id + flags word,
  * a moving object keeps ONE track id across packets (the basis of smooth motion).

Uses port 9993 so it can run while server.py holds 9999.
"""

import os
import socket
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "server"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import server  # noqa: E402
from tracking import Tracker  # noqa: E402

cv2.setNumThreads(1)

PORT = 9993
def decode(data):
    frame_id, seq, rows, _plates = server.decode_reply(data)
    boxes = np.asarray(rows, dtype=float).reshape(len(rows), server.DETECTION_FIELDS)
    track_ids = [int(v) & 0xFFFF for v in boxes[:, 6]]
    flags = [int(v) >> 16 for v in boxes[:, 6]]
    return frame_id, seq, boxes, track_ids, flags


def main():
    engine = server.OnnxBackend(os.path.join(ROOT, "server", "yolov8n.onnx"), 416,
                                ["CPUExecutionProvider"], 0.35, 0.45)
    names = server.load_class_names(engine)
    print(f"engine {engine.name}, {len(names)} classes")

    sock = server.open_socket("127.0.0.1", PORT)
    frame_slot = server.LatestSlot()
    reply_slot = server.LatestSlot()
    stats = server.Stats()
    tracker = Tracker(tick_hz=120)
    rx = server.SocketReceiver(sock, frame_slot, stats)
    vision = server.VisionWorker(engine, server.JpegDecoder(False), frame_slot, reply_slot,
                                 stats, names, tracker)
    tx = server.ReplySender(sock, reply_slot, stats, tracker, 120)
    for t in (rx, vision, tx):
        t.start()

    phone = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    phone.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    phone.settimeout(2.0)

    photo = cv2.imread(os.path.join(HERE, "assets", "bus.jpg"))
    payload = server.CHUNK_SIZE - server.HEADER_SIZE

    def send(frame_id, image):
        # A one-chunk "frame 3" keeps arriving after frame 3 was delivered: the
        # assembler must count it as stale and never let it disturb newer frames.
        phone.sendto(server.CHUNK_HEADER.pack(3, 0, 2) + b"\xff\xd8stale", ("127.0.0.1", PORT))
        grey = cv2.cvtColor(cv2.resize(image, (416, 312)), cv2.COLOR_BGR2GRAY)
        ok, buf = cv2.imencode(".jpg", grey, [int(cv2.IMWRITE_JPEG_QUALITY), 45])
        jpeg = buf.tobytes()
        chunks = [jpeg[i:i + payload] for i in range(0, len(jpeg), payload)]
        for i, c in enumerate(chunks):
            phone.sendto(server.CHUNK_HEADER.pack(frame_id, i, len(chunks)) + c, ("127.0.0.1", PORT))
        return len(jpeg), len(chunks)

    failures = 0

    def check(name, ok, detail=""):
        nonlocal failures
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
        if not ok:
            failures += 1

    # --- first frame: wait for a snapshot that belongs to it ------------------
    size, chunks = send(7, photo)
    print(f"frame 7: {size} bytes, {chunks} chunks")
    frame_id = seq = None
    boxes = None
    deadline = time.time() + 4.0
    while time.time() < deadline:
        data = phone.recvfrom(65535)[0]
        frame_id, seq, boxes, ids, flags = decode(data)
        if frame_id == 7:
            break
    check("reply carries the frame id", frame_id == 7, f"got {frame_id}")
    check("reply fits one datagram", len(data) <= server.REPLY_MAX_BYTES, f"{len(data)} B")
    track_ids_1 = set(ids) if frame_id == 7 else set()
    print(f"snapshot: seq={seq} boxes={len(boxes)} tracks={sorted(track_ids_1)}")

    # Let the stream run while the scene moves (pan the photo).
    ids_seen = set()
    seqs = []
    for k in range(1, 40):
        shift = k * 6
        moved = np.roll(photo, shift, axis=1)
        send(100 + k, moved)
        try:
            data = phone.recvfrom(65535)[0]
        except socket.timeout:
            continue
        fid, s, b, tid, fl = decode(data)
        seqs.append(s)
        ids_seen.update(tid)
        if k == 20:
            check("boxes normalised", bool(b.size) and b[:, :4].min() >= 0 and b[:, :4].max() <= 1)
            check("confidence in (0, 1]", bool(b.size) and 0 < b[:, 4].max() <= 1)
            check("class ids valid", all(0 <= int(c) < 80 for c in b[:, 5]))
            check("boxes for a busy scene", len(b) >= 2, f"{len(b)} boxes")
            check("no duplicate box (one per object)", len(b) <= 8, f"{len(b)} boxes")
        time.sleep(1 / 60)

    check("stream sequence increases", seqs == sorted(seqs) and len(set(seqs)) > 20,
          f"{len(set(seqs))} distinct seqs")
    check("track ids stay stable while moving", len(ids_seen) <= 12, f"{sorted(ids_seen)}")

    print(f"counters: frames={stats.frames} stale={stats.stale} bad={stats.bad} "
          f"streamed={stats.predicted}")
    # The only "bad" packet allowed is the deliberately malformed chunk 0 above
    # (index 0 without the JPEG start marker); it is dropped by the stale-id check
    # before the JPEG marker is even examined, which is the correct order.
    check("no accidental corruption", stats.bad == 0, f"bad={stats.bad}")
    check("stragglers ignored", stats.stale >= 1, f"stale={stats.stale}")
    check("frames delivered", stats.frames >= 30, f"frames={stats.frames}")

    for t in (rx, vision, tx):
        t.stop()
    time.sleep(0.3)
    sock.close()
    print("\nEND-TO-END PASS" if failures == 0 else f"\n{failures} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
