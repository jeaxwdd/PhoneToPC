"""Read the two address/port fields as the app would, without guessing.

Kept out of MainActivity so the parsing rules are unit-testable:
    py -3.12 tests\test_endpoint.py   (mirror of the Kotlin logic)
"""

# The Kotlin implementation (Endpoint.kt) is the source of truth; this Python
# mirror documents the same rules and is exercised by test_endpoint().

DEFAULT_PORT = 9999


def read_port(raw: str | None, fallback: int = DEFAULT_PORT) -> int:
    """Blank -> default. Non-numeric -> -1 (invalid). Out of range stays as is."""
    typed = (raw or "").strip()
    if not typed:
        return fallback
    try:
        return int(typed)
    except ValueError:
        return -1


def is_valid_ipv4(value: str) -> bool:
    parts = value.split(".")
    if len(parts) != 4:
        return False
    for part in parts:
        if not part or len(part) > 3 or not part.isdigit():
            return False
        if not 0 <= int(part) <= 255:
            return False
    return True


def validate(ip: str | None, port_raw: str | None):
    """Returns (ip, port, error) where error is None, 'ip_empty', 'ip_format' or 'port'."""
    ip = (ip or "").strip()
    port = read_port(port_raw)
    if not ip:
        return ip, port, "ip_empty"
    if not is_valid_ipv4(ip):
        return ip, port, "ip_format"
    if not 1000 <= port <= 65535:
        return ip, port, "port"
    return ip, port, None


def main():
    cases = [
        ("100.64.0.15", "9999", ("100.64.0.15", 9999, None)),
        ("100.64.0.15", "", ("100.64.0.15", 9999, None)),       # blank = default
        ("100.64.0.15", None, ("100.64.0.15", 9999, None)),
        ("100.64.0.15", "abc", ("100.64.0.15", -1, "port")),
        ("100.64.0.15", "80", ("100.64.0.15", 80, "port")),
        ("", "9999", ("", 9999, "ip_empty")),
        ("100.64.0", "9999", ("100.64.0", 9999, "ip_format")),
        ("100.64.0.256", "9999", ("100.64.0.256", 9999, "ip_format")),
        ("100.64.0.15.1", "9999", ("100.64.0.15.1", 9999, "ip_format")),
        ("abc.example", "9999", ("abc.example", 9999, "ip_format")),
    ]
    failures = 0
    for ip, port, expected in cases:
        got = validate(ip, port)
        ok = got == expected
        failures += 0 if ok else 1
        print(("PASS " if ok else "FAIL ") + f"validate({ip!r}, {port!r}) -> {got}"
              + ("" if ok else f"  expected {expected}"))
    print("all endpoint checks passed" if failures == 0 else f"{failures} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
