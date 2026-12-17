#!/usr/bin/env python3
"""Synthetic Android client: renders a moving scene, encodes 416x312 JPEG q45,
splits it exactly like UdpClient.kt and verifies the binary replies.

    py -3.12 tools/fake_client.py                                  # local mock test
    py -3.12 tools/fake_client.py --host 100.101.102.103 --port 9999
    py -3.12 tools/fake_client.py --loss 0.05 --seconds 10          # packet loss test
"""

import argparse
import os
import socket
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server import CHUNK_HEADER, CHUNK_SIZE, HEADER_SIZE, REPLY_HEADER_SIZE, decode_reply  # noqa: E402


def build_packets(frame_id, jpeg):
    payload = CHUNK_SIZE - HEADER_SIZE
    chunks = [jpeg[i:i + payload] for i in range(0, len(jpeg), payload)]
    total = len(chunks)
    return [CHUNK_HEADER.pack(frame_id, i, total) + c for i, c in enumerate(chunks)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9999)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--loss", type=float, default=0.0, help="probability of dropping one chunk")
    args = ap.parse_args()

    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    rng = np.random.default_rng(1)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    sock.setblocking(False)   # the stream loop must never wait on a reply
    target = (args.host, args.port)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), 45]

    width, height = 416, 312
    interval = 1.0 / args.fps
    frame_id = 0
    sent = replies = 0
    last_drawn = -1
    rtts = []
    sizes = []
    det_counts = []
    deadline = time.perf_counter() + args.seconds

    while time.perf_counter() < deadline:
        t0 = time.perf_counter()
        frame_id += 1

        # White square sweeping across a dark 416x312 canvas.
        canvas = np.zeros((height, width, 3), np.uint8)
        x = int((0.5 + 0.5 * np.sin(frame_id * 0.06)) * (width - 90))
        cv2.rectangle(canvas, (x, 120), (x + 90, 210), (255, 255, 255), -1)
        ok, buf = cv2.imencode(".jpg", canvas, params)
        jpeg = buf.tobytes()
        size_kb = len(jpeg) / 1024.0
        sizes.append(size_kb)

        for packet in build_packets(frame_id, jpeg):
            if args.loss and rng.random() < args.loss:
                continue
            sock.sendto(packet, target)
        sent += 1

        # Non-blocking drain: keep the newest pending reply, never wait for one.
        # (The phone does the same: a late reply is simply skipped.)
        got = None
        try:
            while True:
                got = sock.recvfrom(65535)[0]
        except (BlockingIOError, socket.timeout):
            pass
        if got is not None and len(got) >= REPLY_HEADER_SIZE:
            rid, _seq, rows, _plates = decode_reply(got)
            n = len(rows)
            if rid > last_drawn:
                last_drawn = rid
                replies += 1
                det_counts.append(n)
                rtts.append((time.perf_counter() - t0) * 1000.0)

        rest = interval - (time.perf_counter() - t0)
        if rest > 0:
            time.sleep(rest)

    avg = sum(rtts) / len(rtts) if rtts else 0.0
    js = sum(sizes) / len(sizes)
    print()
    print(f"frames sent      : {sent}")
    print(f"replies received : {replies}  (last frame_id {last_drawn})")
    print(f"avg reply RTT    : {avg:.2f} ms")
    print(f"avg JPEG size    : {js:.1f} KB, chunks/frame ~ {int(js / (CHUNK_SIZE - HEADER_SIZE) * 1024) + 1}")
    print(f"avg detections   : {sum(det_counts) / len(det_counts) if det_counts else 0:.1f}")
    if rtts:
        print(f"max reply RTT    : {max(rtts):.2f} ms")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
