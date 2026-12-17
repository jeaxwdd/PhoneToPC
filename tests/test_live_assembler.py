"""Feed the *real* FrameAssembler with the bytes a phone sends and count frames.

If this reports 30 fps but the live server reported 1 fps, the difference is in
the server's threading/hand-off, not in the parser.
"""

import os
import socket
import struct
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import server  # noqa: E402

cv2.setNumThreads(1)


def main():
    h, w = 312, 416
    sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind(("::", 9999))
    sock.settimeout(0.5)

    frame_slot = server.LatestSlot()
    stats = server.Stats()
    rx = server.SocketReceiver(sock, frame_slot, stats)
    rx.start()

    time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 8.0)
    rx.stop()
    time.sleep(0.4)
    sock.close()

    print(f"frames={stats.frames} dropped={stats.dropped} stale={stats.stale} "
          f"bad={stats.bad} pkts={stats.pkts}")
    print(f"=> {stats.frames / 8.0:.1f} frames/s")


if __name__ == "__main__":
    main()
