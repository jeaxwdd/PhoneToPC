"""Plate text rules: Python port of TrafficAI web/plate.js (PlateRules.kt).

TR format + current formats of 41 European countries (+ a generic rule), with
letter/digit OCR fixes only where a format says which one belongs. TrafficAI
picked the country from GPS; here there is no location, so `read_plate` picks
it from the text itself: TR first, then the country whose format fits with the
fewest fixes (the blue strip's country letters, when read, win ties).

Self-check: `python plate_rules.py` runs TrafficAI's shared cases
(tests/plate_cases.tsv) plus the auto-country cases below.
"""
import re

TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "Z": "2",
            "S": "5", "B": "8", "G": "6", "T": "7"}
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"}

_TR = re.compile(r"^\d{2}[A-Z]{1,3}\d{2,4}$")


def _clean(raw):
    return re.sub(r"[^A-Z0-9]", "", raw.upper())


def _valid_tr(p):
    city = int(p[:2])
    if not 1 <= city <= 81:
        return False
    letters = re.match(r"[A-Z]*", p[2:]).group()
    digits = len(p) - 2 - len(letters)
    if re.search(r"[QWX]", letters):
        return False
    return {1: digits == 4, 2: digits in (3, 4), 3: digits in (2, 3)}.get(len(letters), False)


def _fix_confusions(s):
    """First two chars are digits, then letters until the first digit, then digits."""
    ch = list(s)
    for i in range(min(2, len(ch))):
        ch[i] = TO_DIGIT.get(ch[i], ch[i])
    first_digit_after = -1
    for i in range(2, len(ch)):
        if ch[i].isdigit() and i > 2:
            first_digit_after = i
            break
        ch[i] = TO_LETTER.get(ch[i], ch[i])
    if first_digit_after > 0:
        for i in range(first_digit_after, len(ch)):
            ch[i] = TO_DIGIT.get(ch[i], ch[i])
    return "".join(ch)


def parse_tr(raw):
    s = _clean(raw)
    if s.startswith("TR"):            # the blue strip's "TR" stuck to the plate
        s = s[2:]
    if len(s) < 5:
        return None
    for cand in (s, _fix_confusions(s)):  # whole match only
        if _TR.match(cand) and _valid_tr(cand):
            return cand
    return None


def parse_generic(raw):
    """4-10 letters/digits with at least one of each; voting filters misreads."""
    s = _clean(raw)
    if not 4 <= len(s) <= 10 or not re.search(r"[0-9]", s) or not re.search(r"[A-Z]", s):
        return None
    return s


# L = letter, D = digit, X = either, [..] = one of these letters; {n} / {n,m} / ? = count.
FORMATS = {
    "DE": ["L{2,5}D{1,4}[EH]?"],
    "AT": ["L{1,2}D{1,5}L{1,3}", "L{2,7}D{1,3}", "L{2}D{4,5}"],
    "CH": ["L{2}D{1,6}"],
    "LI": ["L{2}D{1,5}"],
    "FR": ["L{2}D{3}L{2}", "D{1,4}L{1,3}D{2}"],
    "IT": ["L{2}D{3}L{2}"],
    "SM": ["LD{4}", "L{2}D{3}"],
    "ES": ["D{4}[BCDFGHJKLMNPRSTVWXYZ]{3}"],
    "PT": ["L{2}D{2}L{2}", "D{2}L{2}D{2}", "D{4}L{2}", "L{2}D{4}"],
    "NL": ["L{2}D{4}", "D{4}L{2}", "D{2}L{2}D{2}", "L{2}D{2}L{2}", "L{4}D{2}", "D{2}L{4}",
           "D{2}L{3}D", "DL{3}D{2}", "L{2}D{3}L", "LD{3}L{2}", "L{3}D{2}L", "DL{2}D{3}", "D{3}L{2}D"],
    "BE": ["DL{3}D{3}", "[O]L{3}D{3}", "L{3}D{3}"],
    "LU": ["L{2}D{4}"],
    "GB": ["L{2}D{2}L{3}", "LD{1,3}L{3}", "L{3}D{1,3}L", "L{3}D{1,4}"],
    "IE": ["D{2,3}L{1,2}D{1,6}"],
    "DK": ["L{2}D{5}"],
    "NO": ["L{2}D{4,5}"],
    "SE": ["L{3}D{2}X"],
    "FI": ["L{2,3}D{1,3}"],
    "IS": ["L{2}XD{2}"],
    "PL": ["L{2,3}X{4,5}"],
    "CZ": ["DLXD{4}"],
    "SK": ["L{2}D{3}L{2}"],
    "HU": ["L{3}D{3}", "L{4}D{3}", "L{2}D{4}"],
    "SI": ["L{2}X{4,5}"],
    "HR": ["L{2}D{3,4}L{1,2}"],
    "RO": ["L{1,2}D{2,3}L{3}"],
    "BG": ["L{1,2}D{4}L{1,2}"],
    "GR": ["L{3}D{4}"],
    "CY": ["L{3}D{3}"],
    "MT": ["L{3}D{3}"],
    "EE": ["D{3}L{3}"],
    "LV": ["L{2}D{1,4}"],
    "LT": ["L{3}D{3}"],
    "RS": ["L{2}D{3,5}L{2}"],
    "BA": ["LD{2}LD{3}"],
    "ME": ["L{4}D{3}"],
    "MK": ["L{2}D{4}L{2}"],
    "AL": ["L{2}D{3}L{2}"],
    "XK": ["D{5}L{2}"],
    "MD": ["L{3}D{3}"],
    "UA": ["L{2}D{4}L{2}"],
    "BY": ["D{4}L{2}D"],
}

# US states whose current standard plate has a clear layout. CA (1ABC234) is
# unique; TX/NY/PA/GA/MI/OH all use ABC1234, so those read as plain "US";
# IL AB12345, FL ABCD12, NJ/AZ ABC1234-like 3+3 issues: A12BCD -> generic.
US_FORMATS = {
    "US-CA": ["DL{3}D{3}"],
    "US-IL": ["L{2}D{5}"],
    "US-FL": ["L{4}D{2}"],
    "US": ["L{3}D{4}"],
}
FORMATS.update(US_FORMATS)

# Country letters on the blue EU strip: OCR sometimes reads them in front of the plate.
BAND = {"DE": "D", "AT": "A", "CH": "CH", "FR": "F", "IT": "I", "ES": "E", "PT": "P", "NL": "NL",
        "BE": "B", "LU": "L", "GB": "UK", "IE": "IRL", "DK": "DK", "NO": "N", "SE": "S", "FI": "FIN",
        "PL": "PL", "CZ": "CZ", "SK": "SK", "HU": "H", "SI": "SLO", "HR": "HR", "RO": "RO", "BG": "BG",
        "GR": "GR", "CY": "CY", "MT": "M", "EE": "EST", "LV": "LV", "LT": "LT", "RS": "SRB", "BA": "BIH",
        "ME": "MNE", "MK": "NMK", "AL": "AL", "MD": "MD", "UA": "UA", "BY": "BY", "IS": "IS", "XK": "RKS"}

_compiled = {}


def _compile(p):
    if p in _compiled:
        return _compiled[p]
    out, i = [], 0
    while i < len(p):
        if p[i] == "[":
            e = p.index("]", i)
            kind, cset, i = "L", p[i + 1:e], e + 1
        else:
            kind, cset, i = p[i], None, i + 1
        lo = hi = 1
        if i < len(p) and p[i] == "?":
            lo, i = 0, i + 1
        elif i < len(p) and p[i] == "{":
            e = p.index("}", i)
            parts = p[i + 1:e].split(",")
            lo, hi, i = int(parts[0]), int(parts[-1]), e + 1
        out.append((kind, cset, lo, hi))
    _compiled[p] = out
    return out


def _accepts(tok, c):
    kind, cset = tok[0], tok[1]
    if kind == "D":
        return c.isdigit()
    if kind == "L":
        return c.isalpha() and (not cset or c in cset)
    return c.isalnum()


def _match(s, toks):
    """(text, fixes) of the best fit of s to the tokens, or None."""
    def rec(i, t):
        if t == len(toks):
            return ("", 0) if i == len(s) else None
        tok = toks[t]
        kind, _cset, lo, hi = tok
        best, sb, cost, k = None, "", 0, 0
        while True:
            if k >= lo:
                r = rec(i + k, t + 1)
                if r and (best is None or cost + r[1] < best[1]):
                    best = (sb + r[0], cost + r[1])
            if k == hi or i + k >= len(s):
                break
            ch = s[i + k]
            fixed = ch if _accepts(tok, ch) else (
                TO_DIGIT.get(ch) if kind == "D" else TO_LETTER.get(ch) if kind == "L" else None)
            if fixed is None or not _accepts(tok, fixed):
                break
            if fixed != ch:
                cost += 1
            sb += fixed
            k += 1
        return best
    return rec(0, 0)


def _format_fit(raw, country):
    """(plate, fixes, strip_read) for the country's best format, or None. No fix
    under 6 characters, 1 from 6, 2 from 8 (more made random text fit)."""
    s = _clean(raw)
    if len(s) < 4:
        return None
    cands = [(s, False)]
    b = BAND.get(country)
    if b and s.startswith(b) and len(s) - len(b) >= 4:
        cands.append((s[len(b):], True))
    best = None
    for c, banded in cands:
        for f in FORMATS[country]:
            m = _match(c, _compile(f))
            if not m or m[1] > (2 if len(m[0]) >= 8 else 1 if len(m[0]) >= 6 else 0):
                continue
            if not re.search(r"[0-9]", m[0]) or not re.search(r"[A-Z]", m[0]):
                continue
            if best is None or m[1] < best[1]:
                best = (m[0], m[1], banded)
        if best and best[1] == 0:
            break                     # exact fit without dropping the strip letters wins
    return best


def parse_plate(raw, country=None):
    """TrafficAI parsePlate: the plate under one country's rules (None/TR = Turkish)."""
    if country in (None, "TR"):
        return parse_tr(raw)
    if country in FORMATS:
        fit = _format_fit(raw, country)
        return fit[0] if fit else None
    return parse_generic(raw)


# Tie order for the auto pick: most common plates on the road first.
AUTO_ORDER = ["DE", "FR", "IT", "ES", "GB", "NL", "BE", "PL", "PT", "CZ", "AT", "CH", "SE", "DK",
              "NO", "FI", "IE", "RO", "HU", "GR", "BG", "HR", "SK", "SI", "UA"]
AUTO_ORDER += [c for c in FORMATS if c not in AUTO_ORDER and c not in US_FORMATS]
AUTO_ORDER += list(US_FORMATS)      # US last: its layouts overlap European ones


def read_plate(raw):
    """(plate, country) with the country picked from the text; (None, '') if no rule fits.
    Many formats overlap (L3D3 = CY/MT/LT/MD/HU...): the first in AUTO_ORDER wins
    such ties unless the strip letters named one, so the country is a best guess."""
    tr = parse_tr(raw)
    if tr:
        return tr, "TR"
    best = None                       # (fixes, not strip_read, order, plate, country)
    for order, cc in enumerate(AUTO_ORDER):
        fit = _format_fit(raw, cc)
        if fit:
            key = (fit[1], not fit[2], order, fit[0], cc)
            if best is None or key < best:
                best = key
    if best:
        return best[3], best[4]
    g = parse_generic(raw)
    return (g, "") if g else (None, "")


CONFUSIONS = {"0O", "1I", "1L", "5S", "8B", "2Z", "6G"}


def best_plate(votes):
    """Reads that differ by one OCR-confusable char support each other with half a
    vote; at least 2 consistent reads are needed."""
    def near(a, b):
        if len(a) != len(b):
            return False
        d = [(x, y) for x, y in zip(a, b) if x != y]
        return len(d) == 1 and (d[0][0] + d[0][1] in CONFUSIONS or d[0][1] + d[0][0] in CONFUSIONS)
    best, best_s, best_v = None, -1.0, -1
    for k, v in votes.items():
        s = v + sum(0.5 * v2 for k2, v2 in votes.items() if near(k2, k))
        if s > best_s or (s == best_s and v > best_v):
            best, best_s, best_v = k, s, v
    return best if best_s >= 2 else None


if __name__ == "__main__":
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "plate_cases.tsv")
    n = bad = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            kind, raw, want = line.rstrip("\n").split("\t")
            want = None if want == "-" else want
            if kind == "parse":
                got = parse_plate(raw)
            elif kind == "parseG":
                got = parse_generic(raw)
            elif kind.startswith("parse."):
                got = parse_plate(raw, kind.split(".")[1])
            else:  # best
                got = best_plate({k: int(v) for k, v in (p.split("=") for p in raw.split(","))})
            n += 1
            if got != want:
                bad += 1
                print(f"FAIL {kind} {raw!r}: {got!r} != {want!r}")
    auto = [("TR 34 ABC 123", ("34ABC123", "TR")), ("34CAH11", ("34CAH11", "TR")),
            ("AB-123-CD", ("AB123CD", "FR")), ("1234 BCD", ("1234BCD", "ES")),
            ("NL GB123X", ("GB123X", "NL")), ("STOPSIGN", (None, "")),
            ]
    assert parse_plate("7ABC123", "US-CA") == "7ABC123"   # BE shares this layout: CA only via region head
    assert parse_plate("ABC-1234", "US") == "ABC1234"
    for raw, want in auto:
        got = read_plate(raw)
        n += 1
        if got != want:
            bad += 1
            print(f"FAIL auto {raw!r}: {got!r} != {want!r}")
    print(f"{n - bad}/{n} plate rule cases OK")
    assert bad == 0
    print("PLATE RULES PASS")
