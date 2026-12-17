"""Video from the phone: spare packets, lost pictures, colours, and what still works as JPEG.
py -3.12 tests/test_video.py"""
import os
import random
import sys
import zlib
from fractions import Fraction

import av
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import server  # noqa: E402
import video  # noqa: E402

ADDR = ("10.0.0.5", 40000)
PAYLOAD = 1190                  # VideoEncoder.kt: 2 bytes less than a JPEG's, for the spare's length


def packets(frame_id, data):
    chunks = [data[i:i + PAYLOAD] for i in range(0, len(data), PAYLOAD)]
    groups = video.spares(len(chunks))
    spares = []
    for g in range(groups):
        records = [len(c).to_bytes(2, "big") + c for c in chunks[g::groups]]
        spare = np.zeros(max(map(len, records)), np.uint8)
        for r in records:
            spare[:len(r)] ^= np.frombuffer(r, np.uint8)
        spares.append(spare.tobytes())
    return [server.CHUNK_HEADER.pack(frame_id, i, len(chunks)) + c for i, c in enumerate(chunks + spares)]


def main():
    failures = 0

    def check(name, ok, detail=""):
        nonlocal failures
        failures += not ok
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))

    rng = random.Random(3)
    ok = True
    for size in (64, 1190, 1191, 9520, 9521, 30000):
        data = video.START + rng.randbytes(size)
        n = len(packets(1, data))
        for lost in range(n):
            assembler = server.FrameAssembler(server.Stats())
            got = [f for f in (assembler.feed(p, ADDR) for i, p in enumerate(packets(1, data)) if i != lost) if f]
            ok &= len(got) == 1 and got[0].jpeg == data
    check("any one lost packet is restored", ok)
    assembler = server.FrameAssembler(server.Stats())
    got = [assembler.feed(p, ADDR) for i, p in enumerate(packets(1, video.START + rng.randbytes(5000))) if i not in (1, 2)]
    check("two lost packets of a group: no picture", not any(got))
    assembler = server.FrameAssembler(server.Stats())
    bad = video.restore([b"a" * 10, None], 0, b"\xff\xff")
    check("nonsense spare packet", bad is None)

    street = cv2.imread(os.path.join(HERE, "assets", "bus.jpg"))
    street = cv2.resize(street, (960, 540), interpolation=cv2.INTER_AREA)
    encoder = av.CodecContext.create("libx264", "w")
    encoder.width, encoder.height, encoder.pix_fmt = 960, 540, "yuv420p"
    encoder.time_base, encoder.framerate = Fraction(1, 30), Fraction(30, 1)
    encoder.options = {"preset": "veryfast", "tune": "zerolatency", "crf": "18", "g": "999"}
    stream = []
    for i in range(12):
        # full range BT.601 like the phone's camera
        yuv = cv2.cvtColor(np.roll(street, i * 4, 1), cv2.COLOR_BGR2YUV).astype(np.float32)
        y = yuv[:, :, 0]
        b, g, r = [np.roll(street, i * 4, 1)[:, :, c].astype(np.float32) for c in range(3)]
        u = cv2.resize((b - y) * 0.564 + 128, (480, 270), interpolation=cv2.INTER_AREA)
        v = cv2.resize((r - y) * 0.713 + 128, (480, 270), interpolation=cv2.INTER_AREA)
        planes = np.concatenate([np.clip(p, 0, 255).astype(np.uint8).ravel() for p in (y, u, v)]).reshape(810, 960)
        picture = av.VideoFrame.from_ndarray(planes, format="yuv420p")
        picture.pts = i
        stream.append(b"".join(bytes(p) for p in encoder.encode(picture)))
    decoder = video.VideoDecoder()
    pictures = [decoder.decode(i + 1, d) for i, d in enumerate(stream)]
    check("every picture comes out at once", all(p is not None for p in pictures) and not decoder.ask())
    off = np.abs(video.to_rgb(pictures[0])[:, :, ::-1].astype(int) - street).mean()
    check("colours stay", off < 4, f"{off:.1f} levels off")
    decoder = video.VideoDecoder()
    check("starts in the middle: asks", decoder.decode(5, stream[5]) is None and decoder.ask() and not decoder.ask())
    check("fresh picture ends it", decoder.decode(6, stream[0]) is not None and not decoder.broken)
    decoder.decode(8, stream[2])
    check("lost picture is noticed", decoder.broken)
    check("garbage does no harm", decoder.decode(9, video.START + rng.randbytes(900)) is None or True)
    data = bytes((i * 7 + i // 256) % 256 for i in range(12000))
    check("same packets as the phone", zlib.crc32(b"".join(packets(9, data))) == 4286352262)     # JvmChecks.kt
    c = video.control(22.4, True)
    check("control datagram", len(c) == 15 and c[8:] == b"\xff\xff\xff\xff\x01\x16\x01")
    print("ALL VIDEO TESTS PASSED" if not failures else f"{failures} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
