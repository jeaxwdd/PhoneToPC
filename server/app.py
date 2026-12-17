"""Entry point of PhoneToPC.exe (installer/PhoneToPC.spec): no console, so the output goes to
a log file, errors to a message box, and a second start only says that it already runs."""
import ctypes
import os
import socket
import sys
import traceback

from paths import DATA, data_file


def message(text):
    close_splash()
    ctypes.windll.user32.MessageBoxW(None, text, "PhoneToPC", 0x10040)     # info icon, in front


def close_splash():
    try:
        import pyi_splash
        pyi_splash.close()
    except Exception:
        pass


def port_taken(port):
    with socket.socket(socket.AF_INET6, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        try:
            s.bind(("::", port))
        except OSError:
            return True
    return False


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))       # the models lie next to the code
    sys.stdout = sys.stderr = open(data_file("log.txt"), "w", encoding="utf-8", buffering=1)
    import i18n
    from plate_store import load_settings
    args = sys.argv[1:]
    if port_taken(int(args[args.index("--port") + 1]) if "--port" in args else 9999):
        message(i18n.table(load_settings()["language"])["already_running"])
        return
    try:
        import server
        sys.argv[1:] = ["--no-preview", *args]
        server.main()
    except BaseException as exc:
        traceback.print_exc()
        if not (isinstance(exc, SystemExit) and exc.code in (None, 0)):
            message(f"{exc}\n\n{os.path.join(DATA, 'log.txt')}")


if __name__ == "__main__":
    main()
    os._exit(0)         # waiting network threads must not keep a closed app alive
