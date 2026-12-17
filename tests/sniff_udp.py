"""Listen on UDP 9999 and report what the phone actually sends.

    py -3.12 tests\sniff_udp.py [seconds]

Prints per-second packet/chunk statistics and the reassembly outcome, so a
reassembly bug can be told apart from a network problem.
"""

import socket
import struct
import sys
import time

PORT = 9999
CHUNK = 1300
HDR = struct.Struct(">IHH")


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.bind(("::", PORT))
    sock.settimeout(0.5)
    print(f"listening on ::{PORT} for {seconds:.0f}s")

    t0 = time.perf_counter()
    window_start = t0
    pkts = 0
    frames = {}
    completed = 0
    sizes = []
    senders = set()
    last_report = t0

    try:
        while time.perf_counter() - t0 < seconds:
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            pkts += 1
            senders.add((addr[0], addr[1]))
            if len(data) < 8:
                continue
            fid, idx, total = HDR.unpack_from(data, 0)
            slot = frames.get(fid)
            if slot is None:
                slot = [None, total]
                frames[fid] = slot
            elif slot[1] != total:
                slot[1] = total
            if slot[0] is None:
                slot[0] = {}
            slot[0][idx] = len(data)
            if len(slot[0]) == total:
                jpeg_len = sum(slot[0].values()) - 8 * total
                sizes.append(jpeg_len)
                completed += 1
                del frames[fid]
                # Forget frames that never completed long ago (bounded memory).
                if len(frames) > 200:
                    for old in list(frames)[:100]:
                        del frames[old]
            now = time.perf_counter()
            if now - last_report >= 1.0:
                print(f"  t={now - t0:4.1f}s pkts={pkts:5d} chunk_fps={pkts / (now - window_start):6.1f} "
                      f"frames={completed:3d} open={len(frames)}")
                window_start = now
                last_report = now
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()

    elapsed = time.perf_counter() - t0
    print()
    print(f"packets      : {pkts} in {elapsed:.1f}s  -> {pkts / elapsed:.1f} pkt/s")
    print(f"chunks/frame : {pkts / max(1, completed):.1f}")
    print(f"frames       : {completed} -> {completed / elapsed:.1f} fps")
    print(f"incomplete   : {len(frames)}")
    print(f"senders      : {sorted(senders)}")
    if sizes:
        print(f"jpeg size    : avg {sum(sizes) / len(sizes) / 1024:.1f} KB "
              f"min {min(sizes) / 1024:.1f} max {max(sizes) / 1024:.1f} KB")
    # show a few incomplete frames to see which chunk index is missing
    for fid, (chunks, total) in list(frames.items())[-3:]:
        have = sorted(chunks) if chunks else []
        missing = [i for i in range(total) if i not in have][:5]
        print(f"partial frame {fid}: {len(have)}/{total} chunks, missing e.g. {missing}")


if __name__ == "__main__":
    main()
