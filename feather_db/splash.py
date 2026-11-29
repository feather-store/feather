"""Animated terminal splash for Feather DB — `feather-up`.

Pure stdlib, no dependencies. 24-bit colour where the terminal advertises it
(``COLORTERM=truecolor``), a 256-colour cube otherwise, and plain text when
stdout is not a tty, so piping the output stays readable.

Themes
    tide        the default — sunset over four parallax bands of swell
    sundown     the sun actually sets across the loop
    noel        fairy-lit palms and snow over live surf
    horizon     almost nothing moves; wordmark, a rule, one foam line

    feather-up                       # animate, then leave the final frame
    feather-up --theme noel
    feather-up --static              # one frame, for a screenshot
    feather-up --seconds 40          # a long take to film

The motion model is deliberate: the wordmark wipes in over ~1.1s with a
travelling specular highlight, boot lines land every 0.45s, and the ambient
loop afterwards mixes incommensurable frequencies so it never visibly repeats.
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import signal
import sys
import time

COLS, ROWS = 92, 24

WORDMARK = [
    "███████╗███████╗ █████╗ ████████╗██╗  ██╗███████╗██████╗ ",
    "██╔════╝██╔════╝██╔══██╗╚══██╔══╝██║  ██║██╔════╝██╔══██╗",
    "█████╗  █████╗  ███████║   ██║   ███████║█████╗  ██████╔╝",
    "██╔══╝  ██╔══╝  ██╔══██║   ██║   ██╔══██║██╔══╝  ██╔══██╗",
    "██║     ███████╗██║  ██║   ██║   ██║  ██║███████╗██║  ██║",
    "╚═╝     ╚══════╝╚═╝  ╚═╝   ╚═╝   ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝",
]

SUNSET = [(74, 20, 140), (199, 44, 128), (255, 107, 53), (255, 196, 97)]
FUSION = [(46, 32, 120), (199, 44, 128), (255, 120, 60), (242, 193, 78)]
DAWN = [(38, 46, 96), (196, 110, 140), (250, 168, 110), (255, 226, 170)]
MONOC = [(108, 122, 140), (160, 176, 192), (214, 226, 238), (244, 249, 255)]

WATER = [(40, 120, 186), (70, 160, 205), (110, 196, 218), (150, 220, 232)]
NIGHT_WATER = [(36, 110, 170), (80, 166, 200), (128, 206, 220), (160, 226, 236)]

TEXT = (236, 238, 245)
DIM = (124, 133, 150)
OK = (122, 226, 178)
SAND = (214, 184, 140)
FOAM = (226, 240, 246)

BOOT = [
    ("engine", "hnsw · bm25 · hybrid score fusion"),
    ("memory", "heat · decay · supersession"),
    ("format", "v10 append-only · time travel"),
    ("safety", "origin tiers · datamarked recall"),
]
STATS = "1,301 tests green   ·   0.42 MB per save   ·   10 readers, one copy"

RESET = "\x1b[0m"
_TRUE = os.environ.get("COLORTERM", "") in ("truecolor", "24bit")


def _fg(rgb) -> str:
    r, g, b = (max(0, min(255, int(v))) for v in rgb)
    if _TRUE:
        return f"\x1b[38;2;{r};{g};{b}m"
    return "\x1b[38;5;%dm" % (16 + 36 * (r * 5 // 255) + 6 * (g * 5 // 255) + (b * 5 // 255))


def _lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def ramp(stops, t):
    t = max(0.0, min(1.0, t))
    u = t * (len(stops) - 1)
    i = min(int(u), len(stops) - 2)
    return _lerp(stops[i], stops[i + 1], u - i)


def mul(c, k):
    return (c[0] * k, c[1] * k, c[2] * k)


class Term:
    """A character grid with per-cell colour."""

    def __init__(self, cols=COLS, rows=ROWS, color=True):
        self.cols, self.rows, self.color = cols, rows, color
        self.reset()

    def reset(self):
        self.ch = [[" "] * self.cols for _ in range(self.rows)]
        self.co = [[DIM] * self.cols for _ in range(self.rows)]

    def put(self, x, y, s, col, over=False):
        if not (0 <= y < self.rows):
            return
        row_c, row_o = self.ch[y], self.co[y]
        for i, c in enumerate(s):
            xx = x + i
            if 0 <= xx < self.cols and (over or c != " "):
                row_c[xx] = c
                row_o[xx] = col

    def mid(self, y, s, col):
        self.put(max(0, (self.cols - len(s)) // 2), y, s, col)

    def render(self) -> str:
        if not self.color:
            return "\n".join("".join(r).rstrip() for r in self.ch)
        out = []
        for y in range(self.rows):
            line, cur = [], None
            for x in range(self.cols):
                c = self.ch[y][x]
                if c == " ":
                    if cur is not None:
                        line.append(RESET)
                        cur = None
                    line.append(" ")
                    continue
                key = tuple(int(v) for v in self.co[y][x])
                if key != cur:
                    line.append(_fg(key))
                    cur = key
                line.append(c)
            line.append(RESET + "\x1b[K")
            out.append("".join(line))
        return "\n".join(out)


# ── scene pieces ────────────────────────────────────────────────────────────
def wordmark(T, x, y, stops, t, reveal=1.0):
    w = len(WORDMARK[0])
    upto = int(w * reveal)
    for r, row in enumerate(WORDMARK):
        for c, ch in enumerate(row):
            if ch == " " or c >= upto:
                continue
            base = ramp(stops, c / (w - 1))
            shine = math.sin((c / w) * 6.0 - t * 2.4)
            b = 1.0 + 0.32 * max(0.0, shine) ** 3
            T.put(x + c, y + r, ch, mul(base, b * (1 - 0.06 * r)))


def boot_block(T, x, y, n):
    for i in range(min(n, len(BOOT))):
        name, detail = BOOT[i]
        T.put(x, y + i, "◆", OK)
        T.put(x + 2, y + i, name.ljust(8), TEXT)
        T.put(x + 11, y + i, detail, DIM)
        T.put(x + 47, y + i, "ready", OK)


def water(T, y0, rows, stops, t, left, right, speed=1.0):
    """Parallax swell: each band runs at its own rate, so the sea has depth."""
    for r in range(rows):
        y = y0 + r
        if not (0 <= y < T.rows):
            continue
        sp = (0.55 + r * 0.42) * speed
        col = mul(ramp(stops, 0.3 + r * 0.19), 1 - 0.10 * r)
        buf = []
        for x in range(left, right):
            p = (math.sin(x * 0.25 - t * 1.6 * sp + r * 1.5) * 0.6
                 + math.sin(x * 0.09 + t * 0.7 * sp + r * 0.8) * 0.4)
            buf.append("≈" if p > 0.42 else ("~" if p > -0.1 else ("-" if p > -0.5 else " ")))
        T.put(left, y, "".join(buf), col)


def foam(T, y, t, left, right, col=FOAM):
    """The waterline runs up the sand and drags back."""
    adv = math.sin(t * 0.42) * 0.5 + 0.5
    buf = []
    for x in range(left, right):
        n = math.sin(x * 0.33 + t * 0.9) * 0.5 + 0.5
        buf.append("▁" if n < adv * 0.85 else " ")
    T.put(left, y, "".join(buf), mul(col, 0.55 + 0.45 * adv))


def sun_reflection(T, cx, y0, rows, t, col):
    for r in range(rows):
        w = 1 + r
        shade = 0.35 + 0.40 * abs(math.sin(t * 2.1 + r * 1.3))
        off = int(round(math.sin(t * 1.4 + r) * 1.2))
        T.put(cx - w + off, y0 + r, "░" * (w * 2 + 1), mul(col, shade))


def palm(T, bx, by, t, ph=0.0, lit=False):
    sway = math.sin(t * 0.85 + ph) * 0.6 + math.sin(t * 1.9 + ph * 2) * 0.35
    s = int(round(sway * 1.6))
    frond = (64, 166, 100)
    T.put(bx - 5 + s, by - 5, "\\\\\\  ///", frond)
    T.put(bx - 4 + s, by - 4, "\\\\ //", frond)
    T.put(bx - 2 + s, by - 3, "\\|/", frond)
    T.put(bx + s, by - 3, "o", (255, 196, 97))
    for i in range(3):
        T.put(bx + int(round(sway * (2 - i) * 0.7)), by - 2 + i, "│", (152, 114, 82))
    if lit:
        pal = [(255, 95, 95), (255, 215, 95), (130, 235, 160), (150, 185, 255)]
        for i, (dx, dy) in enumerate([(-4, -5), (-1, -5), (2, -5), (-3, -4), (1, -4), (3, -3)]):
            p = math.sin(t * 3.1 + i * 1.7)
            if p > -0.2:
                T.put(bx + dx + s, by + dy, "*", mul(pal[i % 4], 0.5 + 0.5 * max(0.0, p)))


def pine(T, bx, by, t, ph=0.0):
    for i, r in enumerate(["▲", "▲▲▲", "▲▲▲▲▲"]):
        T.put(bx - len(r) // 2, by - 4 + i, r, (36, 130, 78))
    T.put(bx, by - 1, "║", (120, 86, 56))
    T.put(bx, by - 5, "★", mul((242, 193, 78), 0.5 + 0.5 * math.sin(t * 4 + ph)))
    pal = [(222, 64, 74), (242, 200, 92), (150, 185, 255)]
    for i, (dx, dy) in enumerate([(0, -3), (-1, -2), (1, -2), (-2, -2)]):
        if math.sin(t * 2.4 + i * 2.1 + ph) > -0.35:
            T.put(bx + dx, by + dy, "o", pal[i % 3])


_PARTICLES = None


def _particles():
    global _PARTICLES
    if _PARTICLES is None:
        s = 99
        _PARTICLES = []
        for _ in range(180):
            vals = []
            for _ in range(4):
                s = (s * 16807) % 2147483647
                vals.append(s / 2147483647)
            _PARTICLES.append(vals)
    return _PARTICLES


def snow(T, t, n, keep=(2, 15), margin=13, col=(226, 240, 252)):
    for i, f in enumerate(_particles()[:n]):
        x = int((f[0] * T.cols + math.sin(t * 0.5 + f[3] * 9) * 2.5 + T.cols) % T.cols)
        y = int(((f[1] + t * 0.035 * (0.3 + f[2])) % 1.0) * (T.rows - 3))
        if keep[0] <= y <= keep[1] and margin <= x <= T.cols - margin:
            continue
        if T.ch[y][x] != " ":
            continue
        T.put(x, y, "*·✦'"[i & 3], mul(col, 0.45 + 0.45 * f[2]))


def stars(T, t, rows, n):
    for i, f in enumerate(_particles()[:n]):
        x, y = int(f[0] * T.cols), int(f[1] * rows)
        if T.ch[y][x] != " ":
            continue
        T.put(x, y, "✦" if f[2] > 0.8 else "·",
              mul((200, 215, 245), 0.30 + 0.5 * abs(math.sin(t * 1.2 + f[3] * 9))))


def _intro(T, t, stops, sub, tag, tag_col):
    x = (T.cols - len(WORDMARK[0])) // 2
    wordmark(T, x, 2, stops, t, min(1.0, (t / 1.1) ** 0.75))
    if t > 1.00:
        T.mid(8, sub, TEXT)
    if t > 1.15 and tag:
        T.mid(9, tag, tag_col)
    boot_block(T, (T.cols - 52) // 2, 11, 0 if t < 1.25 else int((t - 1.25) / 0.45) + 1)


# ── themes ──────────────────────────────────────────────────────────────────
def scene_tide(T, t):
    stars(T, t, 2, 26)
    _intro(T, t, SUNSET, "the living context engine   ·   v0.22",
           "sunset over the arabian sea", (255, 196, 97))
    sand = T.rows - 4
    T.put(T.cols - 14, sand - 8, "▄▄▄", ramp(SUNSET, 0.88))
    T.put(T.cols - 14, sand - 7, "███", ramp(SUNSET, 0.88))
    sun_reflection(T, T.cols - 13, sand - 4, 4, t, ramp(SUNSET, 0.80))
    water(T, sand - 4, 4, WATER, t, 2, T.cols - 2)
    foam(T, sand - 1, t, 2, T.cols - 2)
    T.put(0, sand, "▁" * T.cols, SAND)
    T.mid(T.rows - 1, STATS, DIM)


def scene_sundown(T, t):
    k = math.sin(t * 0.22) * 0.5 + 0.5
    sky = [_lerp(SUNSET[i], DAWN[i], k) for i in range(4)]
    for y in range(2):
        T.put(0, y, "·" * T.cols, mul(ramp(sky, 0.1 + y * 0.1), 0.4), over=True)
    _intro(T, t, sky, "the living context engine   ·   v0.22",
           "goa  ·  december", ramp(sky, 0.9))
    sand = T.rows - 4
    sy = sand - 9 + int(round(k * 4))
    T.put(T.cols - 20, sy, "▄▄▄▄▄", ramp(sky, 0.92))
    T.put(T.cols - 20, sy + 1, "█████", ramp(sky, 0.92))
    sun_reflection(T, T.cols - 18, sand - 4, 4, t, ramp(sky, 0.85))
    water(T, sand - 4, 4, NIGHT_WATER, t, 2, T.cols - 2, 0.8)
    foam(T, sand - 1, t, 2, T.cols - 2)
    T.put(0, sand, "▁" * T.cols, SAND)
    T.mid(T.rows - 1, STATS, DIM)


def scene_noel(T, t):
    _intro(T, t, FUSION, "the living context engine   ·   v0.22",
           "christmas on the beach  ·  goa", (122, 226, 178))
    sand = T.rows - 4
    water(T, sand - 3, 3, NIGHT_WATER, t, 24, T.cols - 24, 0.85)
    foam(T, sand - 1, t, 24, T.cols - 24)
    palm(T, 9, sand, t, 0.0, lit=True)
    pine(T, T.cols - 22, sand, t, 0.6)
    palm(T, T.cols - 10, sand, t, 2.1, lit=True)
    T.put(0, sand, "▁" * T.cols, SAND)
    snow(T, t, 70)
    T.mid(T.rows - 1, STATS, DIM)


def scene_horizon(T, t):
    x = (T.cols - len(WORDMARK[0])) // 2
    wordmark(T, x, 4, MONOC, t, min(1.0, (t / 1.1) ** 0.75))
    if t > 1.0:
        T.put(x, 11, "─" * 57, (58, 66, 80))
    if t > 1.1:
        T.put(x, 12, "the living context engine", TEXT)
        T.put(x + 52, 12, "v0.22", DIM)
    if t > 1.3:
        T.put(x, 14, "embedded · single file · no server", DIM)
    sand = T.rows - 4
    T.put(T.cols - 18, sand - 5, "▄▄▄", (210, 190, 170))
    T.put(0, sand - 3, "─" * T.cols, (48, 56, 70))
    foam(T, sand - 1, t, 2, T.cols - 2, (150, 170, 190))
    T.put(0, sand, "▁" * T.cols, (92, 88, 84))


THEMES = {
    "tide": scene_tide,
    "sundown": scene_sundown,
    "noel": scene_noel,
    "horizon": scene_horizon,
}


def frame(theme: str, t: float, cols=COLS, rows=ROWS, color=True) -> str:
    """Render one frame as a string. Useful for tests and for screenshots."""
    T = Term(cols, rows, color=color)
    THEMES[theme](T, t)
    return T.render()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="feather-up", description="Feather DB — animated terminal splash")
    ap.add_argument("--theme", default="tide", choices=sorted(THEMES))
    ap.add_argument("--static", action="store_true", help="one frame, no animation")
    ap.add_argument("--seconds", type=float, default=7.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args(argv)

    tty = sys.stdout.isatty()
    color = not args.no_color and tty
    size = shutil.get_terminal_size((COLS, ROWS))
    cols = max(72, min(size.columns, 110)) if tty else COLS
    rows = ROWS

    if args.static or not tty:
        print(frame(args.theme, 2.4, cols, rows, color))
        return 0

    dt = 1.0 / max(1.0, args.fps)
    frames = max(1, int(args.seconds * args.fps))

    def _restore(*_):
        sys.stdout.write("\x1b[?25h" + RESET + "\n")
        sys.stdout.flush()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _restore)
    sys.stdout.write("\x1b[?25l\x1b[2J")
    try:
        for i in range(frames):
            t = i * dt
            sys.stdout.write("\x1b[H" + frame(args.theme, t, cols, rows, color))
            sys.stdout.flush()
            time.sleep(dt)
    finally:
        sys.stdout.write("\x1b[?25h" + RESET + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
