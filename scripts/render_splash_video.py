"""Render the terminal splash to video frames — the launch intro.

The point is that the intro is not a lookalike: it draws the SAME grid the CLI
draws, from feather_db.splash itself, so the wordmark, the palette, the snow
and the surf are the product rather than an impression of it. It reads the
Term grid directly (`T.ch` / `T.co`) instead of parsing the ANSI back out.

    python3.11 scripts/render_splash_video.py --theme noel --seconds 5 \
        --out /tmp/intro.mp4 --title "v0.22  ·  CLI LAUNCH"
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

_ROOT = Path(__file__).resolve().parent.parent
if (_ROOT / "feather_db" / "__init__.py").exists():
    sys.path.insert(0, str(_ROOT))

from feather_db import splash  # noqa: E402

# Menlo: a real terminal face with full box-drawing coverage and one advance
# width for block glyphs and ASCII alike, which the wordmark depends on.
MONO = "/System/Library/Fonts/Menlo.ttc"
BG = (11, 13, 18)


# Menlo's block glyphs do NOT tile: at size 30 the line box is 36px but U+2588
# only spans y 5..36, so drawing the wordmark as text leaves a seam on every
# row and FEATHER reads hollow instead of solid. Fill these from geometry
# instead — (top, bottom, alpha) as fractions of the cell.
BLOCKS = {
    "\u2588": (0.0, 1.0, 255),    # full
    "\u2580": (0.0, 0.5, 255),    # upper half
    "\u2584": (0.5, 1.0, 255),    # lower half
    "\u2581": (0.875, 1.0, 255),  # lower one eighth
    "\u2591": (0.0, 1.0, 64),     # light shade
    "\u2592": (0.0, 1.0, 128),    # medium shade
    "\u2593": (0.0, 1.0, 192),    # dark shade
}


def fit_font(cell_w: float):
    """The pixel size whose advance is closest to cell_w, and its line box."""
    size = max(6, int(round(cell_w / 0.6)))
    best = None
    for _ in range(24):
        f = ImageFont.truetype(MONO, size, index=0)
        adv = f.getlength("M")
        if best is None or abs(adv - cell_w) < abs(best[1] - cell_w):
            best = (f, adv, size)
        if abs(adv - cell_w) <= 0.35 or size <= 6:
            break
        size += -1 if adv > cell_w else 1
    f = best[0]
    asc, desc = f.getmetrics()
    return f, asc + desc


def render_term(T, cell_w: float, cell_h: float, alpha: float = 1.0):
    """Draw any Term grid to RGBA. Split out so callers can compose their own
    scene — the launch title overlays just the wordmark and the snow onto live
    footage, with none of the drawn scenery."""
    cols, rows = T.cols, T.rows
    font, _ = fit_font(cell_w)
    img = Image.new("RGBA", (int(round(cols * cell_w)), int(round(rows * cell_h))), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for y in range(rows):
        row_c, row_o = T.ch[y], T.co[y]
        y0 = y * cell_h
        for x in range(cols):
            ch = row_c[x]
            if ch == " ":
                continue
            r, g, b = (max(0, min(255, int(v))) for v in row_o[x])
            x0 = x * cell_w
            blk = BLOCKS.get(ch)
            if blk:
                top, bot, a = blk
                d.rectangle([x0, y0 + top * cell_h, x0 + cell_w + 1, y0 + bot * cell_h],
                            fill=(r, g, b, int(a * alpha)))
            else:
                d.text((x0, y0), ch, font=font, fill=(r, g, b, int(255 * alpha)))
    return img


def draw_grid(theme: str, t: float, cols: int, rows: int, cell_w: float, cell_h: float):
    """One splash frame as an RGBA image of exactly cols*cell_w x rows*cell_h."""
    T = splash.Term(cols, rows, color=True)
    splash.THEMES[theme](T, t)
    font, _ = fit_font(cell_w)
    img = Image.new("RGBA", (int(round(cols * cell_w)), int(round(rows * cell_h))), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for y in range(rows):
        row_c, row_o = T.ch[y], T.co[y]
        y0 = y * cell_h
        for x in range(cols):
            ch = row_c[x]
            if ch == " ":
                continue
            r, g, b = (max(0, min(255, int(v))) for v in row_o[x])
            x0 = x * cell_w
            blk = BLOCKS.get(ch)
            if blk:
                top, bot, alpha = blk
                # +1px so neighbouring cells overlap and leave no hairline seam.
                d.rectangle([x0, y0 + top * cell_h, x0 + cell_w + 1, y0 + bot * cell_h],
                            fill=(r, g, b, alpha))
            else:
                d.text((x0, y0), ch, font=font, fill=(r, g, b, 255))
    return img


def compose(theme: str, t: float, W: int, H: int, title: str, sub: str, rows: int = 0):
    """The splash centred on a portrait/landscape canvas, with a title under it."""
    # More rows than the terminal's 24 stretches the scene down the frame: the
            # wordmark stays at the top and `sand = rows - 4` carries the surf to the
    # bottom, so a 9:16 frame fills with sky and snow instead of dead space.
    cols = splash.COLS
    rows = rows or splash.ROWS
    cell_w = (W * 0.94) / cols
    _, line_box = fit_font(cell_w)             # the font's own metrics, not a guess
    cell_h = float(line_box)
    grid = draw_grid(theme, t, cols, rows, cell_w, cell_h)

    canvas = Image.new("RGB", (W, H), BG)
    gx = (W - grid.width) // 2
    # Centre the grid AND its captions as one block, not the grid alone.
    caption_h = (cell_h * 4.2) if (title or sub) else 0
    gy = int((H - grid.height - caption_h) / 2)
    canvas.paste(grid, (gx, gy), grid)

    d = ImageDraw.Draw(canvas)
    if title:
        f = ImageFont.truetype(MONO, max(14, int(cell_w * 2.0)), index=0)
        w = d.textlength(title, font=f)
        d.text(((W - w) / 2, gy + grid.height + cell_h * 1.6), title,
               font=f, fill=(255, 196, 97))
    if sub:
        f2 = ImageFont.truetype(MONO, max(11, int(cell_w * 1.15)), index=0)
        w2 = d.textlength(sub, font=f2)
        d.text(((W - w2) / 2, gy + grid.height + cell_h * 3.4), sub,
               font=f2, fill=(124, 133, 150))
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--theme", default="noel", choices=sorted(splash.THEMES))
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1920)
    ap.add_argument("--title", default="")
    ap.add_argument("--sub", default="")
    ap.add_argument("--start", type=float, default=0.0, help="splash clock offset")
    ap.add_argument("--rows", type=int, default=0, help="0 = the terminal's 24")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tmp = Path(a.out).with_suffix("")
    frames = Path(str(tmp) + "_frames")
    if frames.exists():
        shutil.rmtree(frames)
    frames.mkdir(parents=True)

    n = max(1, int(a.seconds * a.fps))
    for i in range(n):
        t = a.start + i / a.fps
        compose(a.theme, t, a.width, a.height, a.title, a.sub, a.rows).save(frames / f"f{i:05d}.png")
        if i % 30 == 0:
            print(f"  {i}/{n}", flush=True)

    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-framerate", str(a.fps),
         "-i", str(frames / "f%05d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
         "-preset", "slow", a.out],
        check=True)
    shutil.rmtree(frames)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
