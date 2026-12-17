#!/usr/bin/env python3
"""Loopback harness: drive server.py's real threads with the exact wire format
and assert on FPS, drop behaviour, latency and reply layout.

    py -3.12 _scratch/harness.py --engine mock --loss 0
    py -3.12 _scratch/harness.py --engine onnx --loss 0.03
"""

import argparse
import os
import socket
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # project root
sys.path.insert(0, os.path.join(ROOT, "server"))

import numpy as np  # noqa: E402

import server  # noqa: E402

REQ = server.CHUNK_HEADER


class Harness:
    def __init__(self, engine_name, imgsz, loss, fps, seconds, target=(127, 0, 0, 1, 9997)):
        self.engine_name = engine_name
        self.imgsz = imgsz
        self.loss = loss
        self.fps = fps
        self.seconds = seconds
        self.addr = target

    def build_packets(self, frame_id, jpeg):
        payload = server.CHUNK_SIZE - server.HEADER_SIZE
        chunks = [jpeg[i:i + payload] for i in range(0, len(jpeg), payload)]
        total = len(chunks)
        return [REQ.pack(frame_id, i, total) + c for i, c in enumerate(chunks)]

    def run(self):
        rng = np.random.default_rng(7)
        import cv2

        cv2.setNumThreads(1)

        # ---- engine (same code path as the real server) ----
        if self.engine_name == "mock":
            engine = server.MockBackend(self.imgsz)
        else:
            engine = server.OnnxBackend(
                os.path.join(ROOT, "server", "yolov8n.onnx"), self.imgsz, ["CPUExecutionProvider"],
                0.35, 0.45,
            )

        sock = server.open_socket("127.0.0.1", self.addr[4])
        frame_slot = server.LatestSlot()
        reply_slot = server.LatestSlot()
        stats = server.Stats()
        receiver = server.SocketReceiver(sock, frame_slot, stats)
        vision = server.VisionWorker(engine, server.JpegDecoder(False), frame_slot, reply_slot, stats, None)
        sender = server.ReplySender(sock, reply_slot, stats)
        receiver.start()
        vision.start()
        sender.start()

        sender_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sender_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        sender_sock.settimeout(0.002)

        base = cv2.imread(os.path.join(HERE, "assets", "bus.jpg"))
        frames_sent = 0
        replies = 0
        last_drawn = -1
        latencies = []
        sizes = []
        n_det = []

        interval = 1.0 / self.fps
        t_end = time.perf_counter() + self.seconds
        frame_id = 1000
        while time.perf_counter() < t_end:
            t0 = time.perf_counter()
            frame_id += 1
            frames_sent += 1
            # Moving scene: shift the image so boxes keep changing.
            shift = int((frame_id * 7) % 60)
            view = cv2.resize(base, (416, 312))[:, :]
            view = np.roll(view, shift, axis=1)
            ok, enc = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 45])
            jpeg = enc.tobytes()
            sizes.append(len(jpeg))
            packets = self.build_packets(frame_id, jpeg)
            for p in packets:
                if self.loss and rng.random() < self.loss:
                    continue
                sender_sock.sendto(p, ("127.0.0.1", self.addr[4]))
            # drain
            newest = None
            while True:
                try:
                    newest = sender_sock.recvfrom(65535)[0]
                except socket.timeout:
                    break
            if newest is not None and len(newest) >= server.REPLY_HEADER_SIZE:
                rid, _seq, rows, _plates = server.decode_reply(newest)
                n = len(rows)
                boxes = np.asarray(rows, np.float32).reshape(n, server.DETECTION_FIELDS)
                assert np.all(boxes[:, :4] >= 0) and np.all(boxes[:, :4] <= 1), boxes
                assert np.all((boxes[:, 4] > 0) & (boxes[:, 4] <= 1))
                assert np.all(boxes[:, 0] <= boxes[:, 2]) and np.all(boxes[:, 1] <= boxes[:, 3])
                if rid > last_drawn:
                    last_drawn = rid
                    replies += 1
                    n_det.append(n)
                    latencies.append((time.perf_counter() - t0) * 1000)
            rest = interval - (time.perf_counter() - t0)
            if rest > 0:
                time.sleep(rest)
            elif frames_sent % 30 == 0:
                print(f"  slow loop: {((time.perf_counter() - t0) * 1000):.1f} ms per frame")

        time.sleep(0.4)
        receiver.stop()
        vision.stop()
        sender.stop()
        time.sleep(0.2)
        sock.close()

        elapsed = self.seconds
        lat = np.array(latencies) if latencies else np.array([0.0])
        print()
        print(f"engine          : {engine.name}")
        print(f"sent {frames_sent} frames in {elapsed:.1f}s ({frames_sent / elapsed:.1f}/s), "
              f"replies {replies} ({replies / elapsed:.1f}/s)")
        print(f"server counters : frames={stats.frames} dropped={stats.dropped} bad={stats.bad} "
              f"stale={stats.stale} replies={stats.replies} superseded={stats.superseded}")
        print(f"jpeg size       : avg {np.mean(sizes) / 1024:.1f} KB, chunks/frame "
              f"~{int(np.mean(sizes) / 1292) + 1}")
        print(f"detections      : avg {np.mean(n_det) if n_det else 0:.1f}, max {max(n_det) if n_det else 0}")
        print(f"round trip      : avg {lat.mean():.2f} ms, p50 {np.percentile(lat, 50):.2f}, "
              f"p95 {np.percentile(lat, 95):.2f}, max {lat.max():.2f}")
        print(f"server e2e      : avg {stats.avg(stats.latency_ms):.2f} ms "
              f"p95 {stats.p95(stats.latency_ms):.2f}")
        if stats.dropped == 0 and self.loss > 0:
            print("NOTE: loss was requested but server reported no drops")
        if self.loss == 0 and stats.dropped > 0:
            print("FAIL: drops without packet loss")
        ok_speed = replies / elapsed >= self.fps * 0.9
        print("RESULT:", "PASS" if ok_speed else "SLOW", f"({replies / elapsed:.1f} replies/s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=("mock", "onnx"), default="mock")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--loss", type=float, default=0.0)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--port", type=int, default=9997)
    a = ap.parse_args()
    os.chdir(HERE)
    Harness(a.engine, a.imgsz, a.loss, a.fps, a.seconds, (127, 0, 0, 1, a.port)).run()

