#!/usr/bin/env python3
"""
PhoneToPC - Tailscale helper
Auto-detects Tailscale IPv4 on PC, verifies connectivity, and suggests the IP
to type into the Android app. Run this before starting server.py.
"""

import subprocess
import socket
import sys
import time
from typing import Optional


def get_tailscale_ipv4(timeout: int = 5) -> Optional[str]:
    """Return the first Tailscale 100.x.y.z IPv4 address, or None."""
    exe = "tailscale.exe" if sys.platform == "win32" else "tailscale"
    try:
        out = subprocess.run(
            [exe, "ip", "-4"], capture_output=True, text=True, timeout=timeout
        )
        for line in out.stdout.splitlines():
            line = line.strip()
            if line.startswith("100."):
                return line
    except Exception:
        pass
    return None


def is_tailscale_running(timeout: int = 3) -> bool:
    """Check if tailscale is connected by trying 'tailscale status'."""
    exe = "tailscale.exe" if sys.platform == "win32" else "tailscale"
    try:
        out = subprocess.run(
            [exe, "status"], capture_output=True, text=True, timeout=timeout
        )
        return "Connected" in out.stdout or "online" in out.stdout.lower()
    except Exception:
        return False


def ping_host(host: str, port: int = 9999, timeout: float = 2.0) -> bool:
    """Quick UDP ping: send empty datagram, wait for ICMP or timeout."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(timeout)
        sock.sendto(b"\x00", (host, int(port)))
        try:
            sock.recvfrom(1024)
        except socket.timeout:
            pass
        except ConnectionRefusedError:
            # ICMP port unreachable means host is alive but port closed
            return True
        sock.close()
        return True
    except Exception:
        return False


def verify_connection(host: str = "", port: int = 9999) -> dict:
    """Full connection check. Returns dict with status and hints."""
    result = {
        "tailscale_running": is_tailscale_running(),
        "tailscale_ip": get_tailscale_ipv4(),
        "host_reachable": False,
        "port_open": False,
        "hint": "",
    }

    if not result["tailscale_running"]:
        result["hint"] = (
            "Tailscale is NOT running. Start Tailscale on this PC and sign in, "
            "then run this check again."
        )
        return result

    if not result["tailscale_ip"]:
        result["hint"] = (
            "Tailscale is running but no 100.x.y.z IPv4 was found. "
            "Run 'tailscale up' and wait for connection."
        )
        return result

    target = host if host else result["tailscale_ip"]
    result["host_reachable"] = ping_host(target, port, timeout=2.0)
    result["port_open"] = result["host_reachable"]

    if result["host_reachable"]:
        result["hint"] = (
            f"Tailscale active. PC IP: {result['tailscale_ip']}. "
            f"Enter this IP in the Android app, port {port}."
        )
    else:
        result["hint"] = (
            f"Tailscale active (IP: {result['tailscale_ip']}) but {target}:{port} "
            "did not respond. Check Windows Firewall (UDP 9999) and that server.py is running."
        )
    return result


def print_status_report():
    """Pretty print for CLI usage."""
    r = verify_connection("")
    print("=" * 60)
    print(" PhoneToPC - Tailscale Connection Report")
    print("=" * 60)
    print(f"Tailscale running : {'YES' if r['tailscale_running'] else 'NO'}")
    print(f"Tailscale IPv4    : {r['tailscale_ip'] or '-'}")
    print(f"Host reachable    : {'YES' if r['host_reachable'] else 'NO'}")
    print(f"Hint              : {r['hint']}")
    print("=" * 60)
    return r


if __name__ == "__main__":
    print_status_report()