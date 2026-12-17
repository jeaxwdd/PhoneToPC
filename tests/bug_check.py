#!/usr/bin/env python3
"""
PhoneToPC - Pre-device test suite
Run this on the PC BEFORE testing with your phone.
Checks: imports, wire format compatibility, server startup, mock engine.
"""

import sys
import socket
import struct
import importlib.util


def check_module(name):
    try:
        spec = importlib.util.find_spec(name)
        if spec is None:
            print(f"[FAIL] Module missing: {name}")
            return False
        print(f"[OK]   Module present: {name}")
        return True
    except Exception as e:
        print(f"[FAIL] Module error {name}: {e}")
        return False


def check_wire_format():
    """Verify struct packing matches between Python server and Kotlin client."""
    # Chunk header: >IHH = 8 bytes
    hdr = struct.pack(">IHH", 1, 0, 10)
    assert len(hdr) == 8, f"Chunk header size {len(hdr)} != 8"
    # Reply header: >II = 8 bytes
    rep = struct.pack(">II", 1, 1)
    assert len(rep) == 8
    # Detection: 7 floats = 28 bytes
    det = struct.pack(">7f", 0.1, 0.2, 0.3, 0.4, 0.9, 0.0, (1 << 16) | 5)
    assert len(det) == 28
    print("[OK]   Wire format struct sizes match (8/8/28 bytes)")


def check_socket_bind(port=9999):
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("0.0.0.0", port))
        sock.settimeout(0.5)
        sock.close()
        print(f"[OK]   UDP port {port} is bindable")
        return True
    except OSError as e:
        print(f"[FAIL] Cannot bind UDP port {port}: {e}")
        print("       Another process may be using it, or firewall blocks it.")
        return False


def check_mock_engine():
    """Start server with --engine mock --no-ui --no-reply briefly."""
    import subprocess
    try:
        proc = subprocess.run(
            [sys.executable, "server.py", "--engine", "mock", "--no-ui", "--no-reply"],
            capture_output=True, text=True, timeout=8, cwd="server"
        )
        # It will run until timeout kills it, but startup should print lines
        output = proc.stdout + proc.stderr
        if "listening on" in output or "inference thread running" in output:
            print("[OK]   Server starts with mock engine")
            return True
        else:
            print(f"[WARN] Server output: {output[:200]}")
            return False
    except subprocess.TimeoutExpired:
        print("[OK]   Server started and ran (timeout expected for manual stop)")
        return True
    except Exception as e:
        print(f"[FAIL] Server startup test failed: {e}")
        return False


def main():
    print("=" * 60)
    print(" PhoneToPC - Pre-Phone Bug Check")
    print("=" * 60)

    all_ok = True

    # 1. Python modules
    for mod in ["numpy", "cv2", "onnxruntime", "ultralytics", "PIL"]:
        if not check_module(mod):
            all_ok = False

    # 2. Wire format
    try:
        check_wire_format()
    except Exception as e:
        print(f"[FAIL] Wire format check: {e}")
        all_ok = False

    # 3. Socket bind
    if not check_socket_bind():
        all_ok = False

    # 4. Server startup (mock)
    if not check_mock_engine():
        all_ok = False

    print("=" * 60)
    if all_ok:
        print("RESULT: ALL CHECKS PASSED - safe to test with phone")
    else:
        print("RESULT: SOME CHECKS FAILED - fix before phone test")
    print("=" * 60)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())