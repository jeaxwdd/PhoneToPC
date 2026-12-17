"""Where the PC app keeps what must outlive an update: pairing keys, settings, log."""
import os
import shutil

DATA = os.environ.get("PHONETOPC_DATA") or os.path.join(
    os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share"), "PhoneToPC")


def data_file(name):
    """Full path in DATA. A file from before DATA existed (next to the scripts) is taken over,
    so the pairing code and the phones stay the same."""
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    old = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    if not os.path.exists(path) and os.path.exists(old):
        shutil.copy2(old, path)
    return path
