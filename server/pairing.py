"""Direct phone <-> PC connection over the internet, without Tailscale.

1. Pairing (once): the PC shows a code, the phone types it. The PC answers with a
   random 256-bit key that both keep (paired.json on this side, see paths.py). The code is
   permanent too: it changes only when the user presses "Change code".
2. Meeting (every connect): phone and PC swap their public addresses through an
   ntfy topic. Only this ~300-byte message passes through ntfy, encrypted with the
   pairing key; the topic name is derived from the key too.
3. Hole punching: the PC sends small packets to the ports the carrier may have
   given the phone, the phone sends to the PC; the first that gets through is the
   path. Video and boxes then travel directly, AES-256-GCM encrypted.

Link wraps the server's UDP socket and has the same recvfrom()/sendto(), so the
receiver and sender threads know nothing about any of this. Plain (unencrypted)
packets are still accepted from private addresses: Tailscale and the LAN.

Switching the PC off from the phone (power_off) needs no direct path: the password
travels through the meeting point, encrypted with the key of an already paired phone.

Must stay in sync with PcLink.kt / SecureSession.kt on the phone.
    py -3.12 pairing.py      # self-check
"""
import base64
import functools
import hashlib
import hmac
import ipaddress
import itertools
import json
import os
import random
import secrets
import socket
import struct
import subprocess
import threading
import time
import unicodedata
import urllib.request

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from paths import data_file

RELAY = "https://ntfy.sh"          # any ntfy server; must match PcLink.RELAY
STUN = (("stun.l.google.com", 19302), ("stun.cloudflare.com", 3478))
STUN_COOKIE = 0x2112A442
PAIRED_PATH = data_file("paired.json")
CODE_CHARS = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"      # no I L O 0 1
CODE_LEN = 8                       # ~40 bits behind PBKDF2: not guessable offline
MAGIC = b"P2P1"                    # [magic 4][session id 4][counter 8][ciphertext + tag 16]
HEAD = struct.Struct(">4s4sQ")
CLOCK_SLACK_S = 300
PUNCH_S = 12
SPRAY_MARGIN = 400                 # ports tried around the ones the phone measured
SPRAY_RATE = 2000                  # packets per second
SILENT_S = 5                       # stop sending to a phone not heard from for this long
OFF_TRIES = 5                      # wrong shutdown passwords in a row, then a pause of OFF_LOCK_S
OFF_LOCK_S = 900
OFF_DELAY_S = 30                   # Windows shows its notice for this long first


def mac(key, label):
    return hmac.new(key, label, hashlib.sha256).digest()


def new_code():
    return "".join(secrets.choice(CODE_CHARS) for _ in range(CODE_LEN))


def code_key(code):
    return hashlib.pbkdf2_hmac("sha256", code.encode(), b"PhoneToPC pair v1", 200_000)


def off_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", unicodedata.normalize("NFKC", password).encode("utf-8", "surrogatepass"),
                               salt, 600_000).hex()


def power_off(name):
    """Windows shuts down in OFF_DELAY_S; False if it refused. ("shutdown /a" still stops it.)"""
    exe = os.path.join(os.environ.get("SystemRoot", "C:/Windows"), "System32", "shutdown.exe")
    try:
        code = subprocess.run([exe, "/s", "/t", str(OFF_DELAY_S), "/c", f"PhoneToPC: {name}"],
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=10).returncode
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return code in (0, 1190)           # 1190: a shutdown is already under way


def topic(key, side):
    """side: b"pc" = messages for the PC, b"phone" = messages for the phone."""
    return "p2p" + mac(key, b"topic " + side).hex()[:40]


def seal_msg(key, side, obj):
    nonce = os.urandom(12)
    return base64.b64encode(nonce + AESGCM(mac(key, b"msg")).encrypt(
        nonce, json.dumps(obj).encode(), side)).decode()


def open_msg(key, side, text):
    """The decrypted dict, or None if it is not ours / was altered / is malformed."""
    try:
        raw = base64.b64decode(text, validate=True)
        obj = json.loads(AESGCM(mac(key, b"msg")).decrypt(raw[:12], raw[12:], side))
        return obj if isinstance(obj, dict) else None
    except (ValueError, InvalidTag):
        return None


class Session:
    """One encrypted UDP conversation. role: b"pc" here, b"phone" in tests."""

    def __init__(self, key, n, m, role=b"pc", new_key=None, name=""):
        base = mac(key, b"session" + n + m)
        other = b"phone" if role == b"pc" else b"pc"
        self.sid = mac(base, b"id")[:4]
        self._tx, self._rx = AESGCM(mac(base, role)), AESGCM(mac(base, other))
        self._count = itertools.count(1)        # next() is atomic
        self.newest = 0
        self.addr = None
        self.heard = 0.0
        self.new_key, self.name = new_key, name

    def seal(self, data):
        n = next(self._count)
        head = HEAD.pack(MAGIC, self.sid, n)
        return head + self._tx.encrypt(b"\0\0\0\0" + n.to_bytes(8, "big"), data, head)

    def open(self, packet):
        """(plaintext, is_newest) or None."""
        head = packet[:HEAD.size]
        try:
            data = self._rx.decrypt(b"\0\0\0\0" + head[8:], packet[HEAD.size:], head)
        except (InvalidTag, ValueError):
            return None
        n = int.from_bytes(head[8:], "big")
        fresh = n > self.newest
        if fresh:
            self.newest = n
        return data, fresh


@functools.lru_cache(maxsize=256)
def is_public(ip):
    return ipaddress.ip_address(ip.removeprefix("::ffff:").split("%")[0]).is_global


def parse_stun(d):
    """(transaction id, (ip, port)) of a STUN binding answer, else None."""
    if len(d) < 20 or d[:2] != b"\x01\x01" or struct.unpack_from(">I", d, 4)[0] != STUN_COOKIE:
        return None
    pos = 20
    while pos + 12 <= len(d):
        kind, size = struct.unpack_from(">HH", d, pos)
        if kind == 0x20 and d[pos + 5] == 1:
            port = struct.unpack_from(">H", d, pos + 6)[0] ^ (STUN_COOKIE >> 16)
            ip = struct.unpack_from(">I", d, pos + 8)[0] ^ STUN_COOKIE
            return d[8:20], (socket.inet_ntoa(struct.pack(">I", ip)), port)
        pos += 4 + size + (-size % 4)
    return None


def spray_ports(lo, hi):
    """The phone's exact port if its NAT is stable, else the block around the samples."""
    if lo == hi:
        return [lo]
    ports = list(range(max(1024, lo - SPRAY_MARGIN), min(65535, hi + SPRAY_MARGIN) + 1))
    random.shuffle(ports)
    return ports


def lan_targets(raw, limit=16):
    """[(ip, port)] from the phone's "l" list: private IPv4 only, anything odd is dropped."""
    out = []
    for item in raw if isinstance(raw, list) else []:
        try:
            a, p = ipaddress.IPv4Address(item[0]), int(item[1])
        except (TypeError, ValueError, IndexError, ipaddress.AddressValueError):
            continue
        if a.is_private and not (a.is_loopback or a.is_link_local or a.is_unspecified) and 0 < p < 65536:
            out.append((str(a), p))
    return list(dict.fromkeys(out))[:limit]


class Link:
    def __init__(self, sock, path=PAIRED_PATH, on_event=lambda text: None):
        self.sock = sock
        self.path = path
        self.on_event = on_event
        self.online = False              # listening on the relay right now
        self.off = None                  # shutdown password: {"salt", "hash", "used": last accepted request}
        self._off_fails, self._off_until = 0, 0.0
        self.power_off = power_off
        self.code, self.phones = self._load()       # phones: [{"key": hex, "name": str}]
        self.sessions = {}               # sid -> Session (the live one and candidates)
        self.live = None
        self.secured = set()             # addresses that must never get plain packets
        self._seen = {}                  # phone nonces already answered (replay guard)
        self._stun_wait = {}
        self._gen = 0
        self._lock = threading.Lock()
        if not self.code:                # very first start
            self.code = new_code()
            self._save()
        self._code_key = code_key(self.code)

    # ------------------------------------------------------------ socket interface
    def recvfrom(self, size):
        data, addr = self.sock.recvfrom(size)
        if data[:4] == MAGIC:
            plain = self._receive(data, addr)
            if plain:
                return plain, addr
            raise socket.timeout
        answer = parse_stun(data)
        if answer is not None:
            slot = self._stun_wait.get(answer[0])
            if slot is not None:
                slot.append(answer[1])
            raise socket.timeout
        if is_public(addr[0]):
            raise socket.timeout         # strangers on the internet: encrypted only
        return data, addr

    def sendto(self, data, addr):
        s = self.live
        if s is not None and addr == s.addr:
            if time.monotonic() - s.heard < SILENT_S:
                self.sock.sendto(s.seal(data), addr)
        elif addr not in self.secured and not is_public(addr[0]):
            self.sock.sendto(data, addr)

    def close(self):
        self._gen += 1
        self.sock.close()

    def _receive(self, data, addr):
        s = self.sessions.get(data[4:8])
        opened = s.open(data) if s is not None else None
        if opened is None:
            return None
        plain, fresh = opened
        if fresh:
            s.addr, s.heard = addr, time.monotonic()
            self.secured.add(addr)
        elif addr != s.addr:
            return None                  # an old packet replayed from somewhere else
        if s is not self.live:
            self._promote(s)
        if not plain:
            self.sock.sendto(s.seal(b""), addr)      # punch: tell the phone it got through
        return plain

    def _promote(self, s):
        with self._lock:
            self.live = s
            self.sessions = {s.sid: s}
            if s.new_key is not None:
                self.phones.append({"key": s.new_key.hex(), "name": s.name})
                self._save()
        self.on_event(f"⇄ {s.name or '?'}")
        if s.new_key is not None:
            self.start()                             # listen for the new phone's topic too

    # ------------------------------------------------------------ paired phones
    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as fh:
                d = json.load(fh)
            off = d.get("off")
            if isinstance(off, dict) and len(str(off.get("salt"))) == 32 and len(str(off.get("hash"))) == 64:
                self.off = off
            code = d["code"] if len(d["code"]) == CODE_LEN and set(d["code"]) <= set(CODE_CHARS) else None
            return code, [p for p in d["phones"] if len(bytes.fromhex(p["key"])) == 32]
        except FileNotFoundError:
            return None, []
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"[pair] {self.path} unreadable ({exc}): new code, phones must pair again")
            return None, []

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"code": self.code, "phones": self.phones, "off": self.off}, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    def change_code(self):
        """Only on the user's request. Phones already paired stay paired."""
        with self._lock:
            self.code = new_code()
            self._code_key = code_key(self.code)
            self._save()
        self.start()

    def forget_all(self):
        with self._lock:
            self.phones, self.sessions, self.live = [], {}, None
            self._save()
        self.start()

    # ------------------------------------------------------------ shutdown from the phone
    def set_off_password(self, password):
        """Only on this PC; None removes it and with it the whole feature."""
        salt = os.urandom(16)
        off = {"salt": salt.hex(), "hash": off_hash(password, salt), "used": ""} if password else None
        with self._lock:
            self.off, self._off_fails, self._off_until = off, 0, 0.0
            self._save()

    def _off_request(self, key, n, password):
        """The answer to one request: ok, wrong, wait (too many tries), none (no password set), fail."""
        off, now = self.off, time.monotonic()
        if not off:
            return "none"
        if now < self._off_until:
            return "wait"
        if not isinstance(password, str) or len(password) > 64 or \
                not hmac.compare_digest(off_hash(password, bytes.fromhex(off["salt"])), off["hash"]):
            self._off_fails += 1
            if self._off_fails >= OFF_TRIES:
                self._off_fails, self._off_until = 0, now + OFF_LOCK_S
            return "wrong"
        with self._lock:
            self._off_fails, off["used"] = 0, n.hex()      # kept on disk: no replay after the restart
            self._save()
        name = next((p["name"] for p in self.phones if p["key"] == key.hex()), "?")
        self.on_event(f"⏻ {name}")
        return "ok" if self.power_off(name) else "fail"

    # ------------------------------------------------------------ meeting point
    def start(self):
        """(Re)subscribe; a stream of an older generation ends at its next line."""
        self._gen += 1
        threading.Thread(target=self._listen, args=(self._gen,), name="pair", daemon=True).start()

    def _listen(self, gen):
        wait = 5
        while gen == self._gen:
            with self._lock:
                keys = {topic(k, b"pc"): k for k in
                        [self._code_key] + [bytes.fromhex(p["key"]) for p in self.phones[-100:]]}
            try:
                with urllib.request.urlopen(f"{RELAY}/{','.join(keys)}/json", timeout=100) as stream:
                    for line in stream:
                        if gen != self._gen:
                            return
                        m = json.loads(line)
                        if m.get("event") == "open":
                            self.online, wait = True, 5
                            self._announce()
                        elif m.get("event") == "message" and m.get("topic") in keys:
                            self._hello(keys[m["topic"]], m.get("message", ""))
            except (OSError, ValueError) as exc:
                if gen == self._gen and self.online:
                    print(f"[pair] meeting point lost: {exc}")
            if gen == self._gen:
                self.online = False
                time.sleep(wait)
                wait = min(60, wait * 2)

    def _post(self, key, obj):
        req = urllib.request.Request(f"{RELAY}/{topic(key, b'phone')}", seal_msg(key, b"phone", obj).encode(),
                                     {"Cache": "no", "Content-Type": "text/plain"})
        urllib.request.urlopen(req, timeout=10).close()

    def _announce(self):
        """PC is up: a phone that was opened first is waiting for this."""
        for p in self.phones[-10:]:
            if self.live is None or time.monotonic() - self.live.heard > SILENT_S:
                try:
                    self._post(bytes.fromhex(p["key"]), {"up": 1, "t": int(time.time())})
                except OSError:
                    pass

    def _hello(self, key, text):
        msg = open_msg(key, b"pc", text)
        if msg is None:
            return
        try:
            n, now = bytes.fromhex(msg["n"]), time.time()
            if len(n) != 16 or abs(now - msg["t"]) > CLOCK_SLACK_S:
                return
            if "off" not in msg:
                ip, lo, hi = str(ipaddress.IPv4Address(msg["ip"])), int(msg["lo"]), int(msg["hi"])
                if not 0 < lo <= hi < 65536:
                    return
                lan = lan_targets(msg.get("l"))
        except (KeyError, ValueError, TypeError):
            return
        self._seen = {k: t for k, t in self._seen.items() if now - t < 2 * CLOCK_SLACK_S}
        if n in self._seen:
            return
        self._seen[n] = now
        if "off" in msg:
            if key == self._code_key or self.off and self.off.get("used") == n.hex():
                return                       # not a paired phone, or a replay
            answer = {"n": n.hex(), "t": int(now), "off": self._off_request(key, n, msg["off"])}
            for _ in range(3):
                try:
                    return self._post(key, answer)
                except OSError as exc:
                    print(f"[pair] cannot answer the phone: {exc}")
            return
        threading.Thread(target=self._meet, args=(key, n, ip, lo, hi, str(msg.get("name", ""))[:40], lan),
                         name="punch", daemon=True).start()

    def _meet(self, key, n, ip, lo, hi, name, lan=()):
        public = self.public_address()
        if public and public[0] != ip:
            lan = ()                     # not behind the same router: its LAN is not ours
        new_key =os.urandom(32) if key == self._code_key else None
        m = os.urandom(16)
        s = Session(new_key or key, n, m, new_key=new_key, name=name)
        answer = {"n": n.hex(), "m": m.hex(), "t": int(time.time()), "pc": socket.gethostname(),
                  "a": ([list(public)] if public else []) + self._local_addresses()}
        if new_key:
            answer["k"] = new_key.hex()
        with self._lock:
            keep = [x for x in self.sessions.values() if x is self.live] + \
                   [x for x in self.sessions.values() if x is not self.live][-2:]
            self.sessions = {x.sid: x for x in keep + [s]}
        try:
            self._post(key, answer)
        except OSError as exc:
            print(f"[pair] cannot answer the phone: {exc}")
            return
        self._punch(s, ip, lo, hi, lan)

    def _punch(self, s, ip, lo, hi, lan=()):
        """Open this side's NAT, and Windows Firewall, towards every port the phone may be using.

        lan: the phone's own Wi-Fi addresses. Sending there first is what lets the phone in
        on the same network even when the firewall blocks unasked-for packets (a network
        marked Public, or the firewall question answered with Cancel)."""
        six = self.sock.family == socket.AF_INET6
        dest = lambda a: "::ffff:" + a if six else a
        ports = spray_ports(lo, hi) if is_public(ip) else []
        lan = [(dest(a), p) for a, p in lan]
        if not ports and not lan:
            return
        rate = SPRAY_RATE if len(ports) > 1 else 20
        t0, sent, next_lan = time.perf_counter(), 0, 0.0
        while s.addr is None and time.perf_counter() - t0 < PUNCH_S:
            now = time.perf_counter() - t0
            if lan and now >= next_lan:
                next_lan = now + 0.15
                for a in lan:
                    try:
                        self.sock.sendto(s.seal(b""), a)
                    except OSError:
                        pass
            while ports and sent < now * rate + 1:
                try:
                    self.sock.sendto(s.seal(b""), (dest(ip), ports[sent % len(ports)]))
                except OSError:
                    pass
                sent += 1
            time.sleep(0.004)
        print(f"[pair] {'direct path open' if s.addr else 'NO direct path'} after "
              f"{time.perf_counter() - t0:.1f} s, {sent} punches")

    def public_address(self):
        """(ip, port) of the server socket as seen from the internet, or None."""
        tid, found = os.urandom(12), []
        self._stun_wait[tid] = found
        try:
            for _ in range(3):
                for host, port in STUN:
                    try:
                        ip = socket.gethostbyname(host)
                        dest = "::ffff:" + ip if self.sock.family == socket.AF_INET6 else ip
                        self.sock.sendto(struct.pack(">HHI", 1, 0, STUN_COOKIE) + tid, (dest, port))
                    except OSError:
                        continue
                end = time.monotonic() + 1
                while not found and time.monotonic() < end:
                    time.sleep(0.01)
                if found:
                    return found[0]
            return None
        finally:
            del self._stun_wait[tid]

    def _local_addresses(self):
        """LAN addresses: used when the phone happens to be on the same network."""
        port = self.sock.getsockname()[1]
        try:
            ips = {i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
        except OSError:
            return []
        return [[ip, port] for ip in sorted(ips) if not ip.startswith(("127.", "169.254."))][:6]


if __name__ == "__main__":
    import tempfile

    k, n, m = os.urandom(32), os.urandom(16), os.urandom(16)
    assert open_msg(k, b"pc", seal_msg(k, b"pc", {"a": 1})) == {"a": 1}
    assert open_msg(k, b"phone", seal_msg(k, b"pc", {"a": 1})) is None       # reflected message
    assert open_msg(os.urandom(32), b"pc", seal_msg(k, b"pc", {"a": 1})) is None
    assert open_msg(k, b"pc", "çöp") is None
    assert code_key("ABCD2345") != code_key("ABCD2346")

    # A phone on loopback: pairs, talks encrypted, and the key is kept.
    real = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    real.bind(("127.0.0.1", 0)); real.settimeout(1)
    phone = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    phone.bind(("127.0.0.1", 0)); phone.settimeout(1)
    path = os.path.join(tempfile.mkdtemp(), "paired.json")
    link = Link(real, path)
    link.start = lambda: None
    old_code = link.code
    pc = Session(k, n, m, new_key=k, name="test")
    link.sessions[pc.sid] = pc
    ph = Session(k, n, m, role=b"phone")

    def recv():
        try:
            return link.recvfrom(4096)
        except socket.timeout:
            return None
    to = real.getsockname()
    phone.sendto(ph.seal(b""), to)
    assert recv() is None and ph.open(phone.recv(999))[0] == b""             # punch acknowledged
    assert link.live is pc and link.code == old_code                         # pairing keeps the code
    again = Link(real, path)                                                 # and so does a restart
    assert again.code == old_code and again.phones == [{"key": k.hex(), "name": "test"}]
    first = ph.seal(b"frame")
    phone.sendto(first, to)
    assert recv() == (b"frame", phone.getsockname())
    link.sendto(b"boxes", phone.getsockname())
    wire = phone.recv(999)
    assert b"boxes" not in wire and ph.open(wire)[0] == b"boxes"
    phone.sendto(first[:-1] + bytes([first[-1] ^ 1]), to)                     # altered packet
    assert recv() is None
    thief = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    thief.sendto(first, to)                                                   # replay from elsewhere
    assert recv() is None and pc.addr == phone.getsockname()
    assert is_public("::ffff:8.8.8.8") and not is_public("100.64.0.7") and not is_public("::ffff:192.168.1.5")
    assert lan_targets([["192.168.1.23", 40000], ["10.0.0.5", "41000"], ["8.8.8.8", 1], ["127.0.0.1", 2],
                        ["169.254.1.1", 3], ["192.168.1.23", 40000], ["x", 1], [None], "junk", ["10.1.1.1", 70000]]) \
        == [("192.168.1.23", 40000), ("10.0.0.5", 41000)]
    assert lan_targets(None) == [] and lan_targets("10.0.0.1") == [] and len(lan_targets([["10.0.0.1", i] for i in range(1, 99)])) == 16
    # Same Wi-Fi behind a strict firewall: the PC must write to the phone's LAN address first.
    lan_phone = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    lan_phone.bind(("127.0.0.1", 0)); lan_phone.settimeout(1)
    s2 = Session(k, os.urandom(16), m, name="lan")
    threading.Thread(target=link._punch, args=(s2, "192.168.1.9", 5000, 5000, [lan_phone.getsockname()]),
                     daemon=True).start()
    wire = lan_phone.recv(999)
    s2.addr = ("done", 0)                                                     # ends the punch loop
    assert wire[:4] == MAGIC and wire[4:8] == s2.sid                          # an (empty) sealed punch
    p = spray_ports(62177, 62975)
    assert min(p) == 61777 and max(p) == 63375 and spray_ports(5000, 5000) == [5000]

    # Shutdown password: only a paired phone, only the right one, once, and not by guessing.
    offs, told = [], []
    link.power_off = lambda name: offs.append(name) or True
    link._post = lambda key, obj: told.append(obj["off"])

    def ask(password, key=k, nonce=None):
        link._hello(key, seal_msg(key, b"pc", {"n": (nonce or os.urandom(16)).hex(), "t": time.time(),
                                               "off": password}))
        return told.pop() if told else None
    assert ask("şifre-123") == "none"
    link.set_off_password("şifre-123")
    with open(path, encoding="utf-8") as fh:
        assert "ifre-123" not in fh.read()
    assert ask("şifre-123", link._code_key) is None and ask("sifre-123") == "wrong" and ask(None) == "wrong"
    assert not offs
    nonce = os.urandom(16)
    assert ask("s\u0327ifre-123", nonce=nonce) == "ok" and offs == ["test"]   # ş typed as s + cedilla
    assert ask("şifre-123", nonce=nonce) is None                              # replay
    before, link = link, Link(real, path)                                     # ... also after a restart
    link.power_off, link._post, link.start = before.power_off, before._post, before.start
    assert ask("şifre-123", nonce=nonce) is None and offs == ["test"]
    assert [ask("x") for _ in range(OFF_TRIES)] == ["wrong"] * OFF_TRIES and ask("şifre-123") == "wait"
    link._off_until = 0
    assert ask("şifre-123") == "ok" and len(offs) == 2
    link.set_off_password(None)
    assert ask("şifre-123") == "none" and Link(real, path).off is None

    link.change_code()
    again = Link(real, path)
    assert again.code == link.code != old_code and len(again.phones) == 1
    link.forget_all()
    again = Link(real, path)
    assert again.phones == [] and again.code == link.code and link.live is None
    print("PAIRING PASS")
