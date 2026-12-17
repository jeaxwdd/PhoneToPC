#!/usr/bin/env python3
"""Reassembly unit checks: stragglers, loss, duplicates, gaps, corrupt chunk 0.

    py -3.12 _scratch\test_assembler.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # project root
sys.path.insert(0, os.path.join(ROOT, "server"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import server  # noqa: E402


def packets(frame_id, jpeg, drop=()):
    payload = server.CHUNK_SIZE - server.HEADER_SIZE
    chunks = [jpeg[i:i + payload] for i in range(0, len(jpeg), payload)]
    out = []
    for i, c in enumerate(chunks):
        if i in drop:
            continue
        out.append(server.CHUNK_HEADER.pack(frame_id, i, len(chunks)) + c)
    return out


def main():
    ok, buf = cv2.imencode(".jpg", np.random.default_rng(0).integers(
        0, 255, (312, 416, 3), dtype=np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), 45])
    jpeg = buf.tobytes()
    ok, buf2 = cv2.imencode(".jpg", np.random.default_rng(1).integers(
        0, 255, (312, 416, 3), dtype=np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), 45])
    jpeg2 = buf2.tobytes()
    addr = ("10.0.0.5", 40000)

    stats = server.Stats()
    fa = server.FrameAssembler(stats)
    results = []

    # 1. intact frame -> frame with matching id and bytes
    for p in packets(1, jpeg):
        out = fa.feed(p, addr)
    results.append(("intact frame", out is not None and out.frame_id == 1 and out.jpeg == jpeg))

    # 2. frame with a missing middle chunk -> never completes; newer frame wins
    fa = server.FrameAssembler(stats := server.Stats())
    for p in packets(2, jpeg, drop={3}):
        r = fa.feed(p, addr)
    results.append(("incomplete frame not delivered", r is None))
    out = None
    for p in packets(3, jpeg2):
        out = fa.feed(p, addr)
    results.append(("newer frame delivered intact",
                    out is not None and out.frame_id == 3 and out.jpeg == jpeg2))
    results.append(("incomplete old frame counted as dropped", stats.dropped >= 1))

    # 3. late chunk of the abandoned frame is ignored, does not corrupt current
    fa = server.FrameAssembler(stats2 := server.Stats())
    for p in packets(10, jpeg, drop={0}):
        fa.feed(p, addr)
    results.append(("incomplete headerless frame not delivered", fa.cur_id == 10 and fa.got == fa.total - 1))
    for p in packets(11, jpeg2):
        out11 = fa.feed(p, addr)
    late = packets(10, jpeg)[0]
    results.append(("late chunk ignored", fa.feed(late, addr) is None and stats2.stale == 1
                    and out11 is not None and out11.frame_id == 11))

    # 4. duplicate chunks do not break completion
    fa = server.FrameAssembler(stats3 := server.Stats())
    pk = packets(20, jpeg)
    out = None
    for p in pk + pk:
        r = fa.feed(p, addr)
        out = out or r
    results.append(("duplicates tolerated", out is not None and out.frame_id == 20))

    # 5. corrupt chunk 0 (no SOI) rejects the whole frame
    fa = server.FrameAssembler(stats4 := server.Stats())
    bad = list(packets(30, jpeg))
    bad[0] = bad[0][:8] + b"\x00\x00" + bad[0][10:]
    outs = [fa.feed(p, addr) for p in bad]
    results.append(("corrupt chunk 0 rejected", all(o is None for o in outs) and stats4.bad >= 1))

    # 6. zero/invalid headers
    fa = server.FrameAssembler(server.Stats())
    results.append(("zero total rejected", fa.feed(server.CHUNK_HEADER.pack(1, 0, 0) + b"x", addr) is None))
    results.append(("index >= total rejected", fa.feed(server.CHUNK_HEADER.pack(1, 5, 4) + b"x", addr) is None))
    results.append(("short datagram rejected", fa.feed(b"\x00\x00", addr) is None))

    failed = 0
    for name, passed in results:
        print(("PASS " if passed else "FAIL ") + name)
        failed += 0 if passed else 1
    print(f"\n{len(results) - failed}/{len(results)} passed")


if __name__ == "__main__":
    main()
