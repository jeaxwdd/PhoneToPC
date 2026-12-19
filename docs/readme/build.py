"""Writes README.md and docs/readme/README.<language>.md from texts.txt: py docs/readme/build.py
Every language in texts.txt has the same lines in the same order; "title|text" lines have two parts."""
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
REPO = "https://github.com/jeaxwdd/PhoneToPC"
SHOTS = ("warning", "plate", "signs", "people", "animals", "numbers")
LINES = 52

langs = {}
for line in (HERE / "texts.txt").read_text(encoding="utf-8").splitlines():
    if line.startswith("@"):
        code, name, _ = line[1:].split("|")
        langs[code] = (name, [])
    elif line:
        langs[code][1].append(line)


def badge(label, message, colour, style="flat-square", logo=""):
    part = lambda s: quote(s.replace("-", "--").replace("_", "__"), safe="")
    text = f"{part(label)}-{part(message)}" if label else part(message)
    return f"https://img.shields.io/badge/{text}-{colour}?style={style}" + (f"&logo={logo}&logoColor=white" if logo else "")


def arabic(name, text, colour, width):
    """shields.io pulls Arabic letters apart, so these buttons are our own pictures."""
    (ROOT / "docs/media" / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="28" role="img" aria-label="{text}"><rect width="{width}" height="28" fill="#{colour}"/>'
        f'<text x="{width / 2}" y="19" text-anchor="middle" direction="rtl" fill="#fff" font-family="Segoe UI,Tahoma,Arial,sans-serif" font-size="14" font-weight="700">{text}</text></svg>\n',
        encoding="utf-8", newline="\n")


def page(code):
    t = iter(langs[code][1])
    n = lambda: next(t)
    two = lambda: n().split("|")
    up = "" if code == "en" else "../../"
    media = up + "docs/media/"
    files = REPO + "/releases/latest/download/"

    def link(c):
        target = ("README.md" if code == "en" else "../../README.md") if c == "en" else \
                 (f"docs/readme/README.{c}.md" if code == "en" else f"README.{c}.md")
        if c == "ar":
            return f'<a href="{target}"><img alt="{langs[c][0]}" src="{media}ar{"-on" if c == code else ""}.svg"></a>'
        return f'<a href="{target}"><img alt="{langs[c][0]}" height="28" src="{badge("", langs[c][0], "10b981" if c == code else "30363d", "for-the-badge")}"></a>'

    o = []
    p = o.append
    p("<!-- Made by docs/readme/build.py from docs/readme/texts.txt: change it there. -->")
    p('<div align="center">\n')
    p(f'<img src="{media}banner.svg" alt="PhoneToPC" width="100%">\n')
    p(f'<h3{" dir=rtl" if code == "ar" else ""}>{n()}</h3>\n')
    p(" ".join(link(c) for c in langs) + "\n")
    p(f'[![Release](https://img.shields.io/github/v/release/jeaxwdd/PhoneToPC?style=flat-square&color=10b981)]({REPO}/releases/latest) '
      f'[![Downloads](https://img.shields.io/github/downloads/jeaxwdd/PhoneToPC/total?style=flat-square&color=3b82f6)]({REPO}/releases) '
      f'[![AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-f59e0b?style=flat-square)]({up}LICENSE) '
      f'![Windows + Android](https://img.shields.io/badge/Windows-Android-6366f1?style=flat-square) '
      f'[![jeaxtech.org](https://img.shields.io/badge/download-jeaxtech.org-8dff6a?style=flat-square)](https://jeaxtech.org/apps/phonetopc)\n')
    p("</div>\n")
    rtl = code == "ar"
    if rtl:
        p('<div dir="rtl">\n')
    p(n() + "\n")
    title, text = two()
    p(("" if rtl else "> [!IMPORTANT]\n") + f"> **{title}** {text}\n")        # GitHub has no such box inside <div dir=rtl>
    win, apk = n(), n()
    src_win, src_apk = badge("", win, "0078d4", "for-the-badge"), badge("", apk, "0f9d58", "for-the-badge", "android")
    if rtl:
        src_win, src_apk = media + "ar-windows.svg", media + "ar-android.svg"
    p('<p align="center">\n'
      f'  <a href="{files}PhoneToPC-Setup.exe"><img alt="{win}" height="46" src="{src_win}"></a>\n'
      f'  <a href="{files}PhoneToPC.apk"><img alt="{apk}" height="46" src="{src_apk}"></a>\n</p>\n')
    p(f'<p align="center"><img src="{media}demo.webp" alt="PhoneToPC" width="100%"></p>\n')
    p(f"## {n()}\n")
    cells = []
    for shot in SHOTS:
        title, text = two()
        cells.append(f'<td width="33%" valign="top"><img src="{media}{shot}.webp" alt="{title}"><br><b>{title}</b><br>{text}</td>')
    p("<table>\n" + "\n".join("<tr>\n" + "\n".join(cells[i:i + 3]) + "\n</tr>" for i in (0, 3)) + "\n</table>\n")
    p(f"## {n()}\n")
    for _ in range(10):
        title, text = two()
        p(f"- **{title}**: {text}")
    p(f"\n## {n()}\n")
    p(n() + "\n")
    p(f'<p align="center"><img src="{media}flow.svg" alt="Android → Windows → Android" width="100%"></p>\n')
    p(f'<p align="center"><img src="{media}desk.webp" alt="PhoneToPC" width="80%"></p>\n')
    p(f"## {n()}\n")
    for _ in range(2):
        p(f"### {n()}\n")
        for i in range(3):
            p(f"{i + 1}. {n()}")
        p("")
    p(f"## {n()}\n")
    rows = [two() for _ in range(4)]
    p("| | |\n|---|---|\n" + "\n".join(f"| **{a}** | {b} |" for a, b in rows) + "\n")
    p(f"## {n()}\n")
    for _ in range(4):
        p(f"- {n()}")
    p(f"\n## {n()}\n")
    for _ in range(3):
        q, a = two()
        p(f"<details><summary><b>{q}</b></summary>\n\n{a}\n\n</details>\n")
    p(f"## {n()}\n")
    p(n() + "\n")
    if rtl:
        p("</div>\n")
    p(f"```powershell\ngit clone {REPO}.git\ncd PhoneToPC\\server\npy -3.12 -m pip install -r requirements.txt\npy -3.12 server.py --provider dml\n```\n")
    p(f"[docs/GUIDE.md]({up}docs/GUIDE.md) · [docs/ARCHITECTURE.md]({up}docs/ARCHITECTURE.md)\n")
    if rtl:
        p('<div dir="rtl">\n')
    p(f"## {n()}\n")
    p(f"{n()} [THIRD_PARTY.md]({up}THIRD_PARTY.md)\n")
    if rtl:
        p("</div>")
    assert next(t, None) is None
    return "\n".join(o).rstrip() + "\n"


for code, (name, lines) in langs.items():
    assert len(lines) == LINES, f"{code}: {len(lines)} lines instead of {LINES}"
    for i, line in enumerate(lines):
        assert line.count("|") == langs["en"][1][i].count("|"), f"{code}: line {i + 1} has the wrong parts"
arabic("ar.svg", langs["ar"][0], "30363d", 74)
arabic("ar-on.svg", langs["ar"][0], "10b981", 74)
arabic("ar-windows.svg", langs["ar"][1][3], "0078d4", 170)
arabic("ar-android.svg", langs["ar"][1][4], "0f9d58", 170)
for code in langs:
    target = ROOT / "README.md" if code == "en" else HERE / f"README.{code}.md"
    target.write_text(page(code), encoding="utf-8", newline="\n")
print(len(langs), "languages written")
