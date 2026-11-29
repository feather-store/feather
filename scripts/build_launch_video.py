"""Build the v0.22 launch video from the two source clips.

Cuts a portrait 1080x1920 edit:

    0:00  intro   the `noel` splash, rendered from feather_db.splash itself
    0:05  beach   establishing shot, Goa, ambient up
    0:11  screen  the demo, cropped so the terminal text stays readable
    0:38  outro   back to the beach, with the install lines

The screen recording is 2996x1882 landscape and the beach clip is portrait, so
the screen is cropped to its content (x 30..2180) and scaled to the full 1080
width rather than letterboxed whole — at full-frame fit the terminal text would
be about 3px tall and unreadable on a phone.

    python3.11 scripts/build_launch_video.py --out ~/Desktop/feather-v0.22-launch.mp4
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_splash_video as RSV          # noqa: E402
import make_launch_music as MUSIC          # noqa: E402
from feather_db import splash              # noqa: E402

MONO = "/System/Library/Fonts/Menlo.ttc"
FPS = 30
BG = "0x0b0d12"

# Layout is per-orientation. Portrait is the social cut; landscape is for X,
# LinkedIn and YouTube, where the terminal can be bigger but the portrait
# phone footage has to be pillarboxed against a blurred copy of itself.
W = H = 0
TERM_W = TERM_H = TERM_X = TERM_Y = 0
LANDSCAPE = False

SUN = (255, 196, 97)
TEXT = (236, 238, 245)
DIM = (124, 133, 150)
OK = (122, 226, 178)

# Screen-recording crop: content lives in x 30..2180 of 2996. Everything right
# of that is empty terminal and a scrollbar.
CROP = "crop=2150:1882:30:0"
CROP_W, CROP_H = 2150, 1882


def set_layout(landscape: bool) -> None:
    global W, H, TERM_W, TERM_H, TERM_X, TERM_Y, LANDSCAPE
    LANDSCAPE = landscape
    if landscape:
        W, H = 1920, 1080
        # Terminal as tall as the frame allows; the branding lives in the side
        # margins, because stacking a header and footer would force the
        # terminal down to a size the text stops being readable at.
        TERM_H = 1030
        TERM_W = int(round(CROP_W * TERM_H / CROP_H))     # 1177
    else:
        W, H = 1080, 1920
        TERM_W = 1080
        TERM_H = int(round(CROP_H * TERM_W / CROP_W))     # 946
    TERM_X = (W - TERM_W) // 2
    TERM_Y = (H - TERM_H) // 2

# intro lands the wordmark, the beach shows where it was built, then the screen
# recording runs to the end and finishes the film. The phone footage is used as
# shot — it is already 1080x1920 after its rotation metadata, so the "crop" is
# a no-op and nothing is reframed.
# The title rides ON the live footage rather than on a black card: the shot
# opens on the real place, the wordmark and snow fade in over it, then clear so
# the last couple of seconds are just the beach before the screen recording.
SEGMENTS = dict(
    beach_a=(6.0, 7.5),      # (start, duration) — title over the first ~5s
    title=(0.4, 4.6),        # (fade-in start, fully gone by)
    screen=(3.8, 1.15),      # (start, speed-up)
    screen_end=36.63,
    outro_s=3.5,
)

# A browser window with personal tabs and a signed-in profile is on screen in
# the recording from about 31s to 34s. Cut in SOURCE seconds, deliberately
# wider than the sighting on both sides — losing half a second of demo output
# costs nothing, and a private frame surviving at a seam costs a great deal.
# Frames at 29.8 / 30.2 / 34.6 / 34.9 / 35.1 were each checked clean.
SCREEN_CUT = (30.2, 34.9)

TAGLINE = "the chillest way to handle memory for your agents"


def run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(" ".join(cmd[:8]) + " …\n" + r.stderr[-2500:] + "\n")
        raise SystemExit(f"ffmpeg failed ({r.returncode})")


def font(px: int):
    return ImageFont.truetype(MONO, px, index=0)


def centred(d, y, s, f, fill):
    d.text(((W - d.textlength(s, font=f)) / 2, y), s, font=f, fill=fill)


def title_frames(out_dir: Path, dur: float, fade_in: float, gone_by: float) -> int:
    """The opening title, as an RGBA sequence to lay over the live footage.

    Only the wordmark and the snow are drawn — none of the splash's own palms,
    pine or surf, which would fight the real ones in the shot. The scrim is
    part of the overlay because the sky in the plate is bright overcast and
    gold-on-white is unreadable.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cols, rows = splash.COLS, 30
    cell_w = (W * (0.72 if LANDSCAPE else 0.94)) / cols
    _, line_box = RSV.fit_font(cell_w)
    cell_h = float(line_box)
    wm_x = (cols - len(splash.WORDMARK[0])) // 2
    n = int(dur * FPS)

    for i in range(n):
        t = i / FPS
        if t < fade_in:
            a = 0.0
        elif t < fade_in + 0.7:
            a = (t - fade_in) / 0.7
        elif t < gone_by - 0.9:
            a = 1.0
        elif t < gone_by:
            a = max(0.0, (gone_by - t) / 0.9)
        else:
            a = 0.0

        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        if a > 0.004:
            # Scrim first, so the type below sits on something dark.
            scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            sd = ImageDraw.Draw(scrim)
            for y in range(H):
                # Dark enough for gold-on-overcast to read, light enough that
                # the place is still the shot. 0.62 muted the beach to grey.
                if LANDSCAPE:
                    k = 0.58
                else:
                    k = 0.50 if y < H * 0.62 else max(0.0, 0.50 * (1 - (y - H * 0.62) / (H * 0.38)))
                sd.line([(0, y), (W, y)], fill=(8, 10, 15, int(255 * k * a)))
            img.alpha_composite(scrim)

            T = splash.Term(cols, rows, color=True)
            reveal = min(1.0, max(0.0, (t - fade_in) / 1.0) ** 0.75)
            splash.wordmark(T, wm_x, 4, splash.SUNSET, t, reveal)
            splash.snow(T, t, 70, keep=(3, 11), margin=13)
            grid = RSV.render_term(T, cell_w, cell_h, alpha=a)
            gx = (W - grid.width) // 2
            gy = int(H * (0.06 if LANDSCAPE else 0.26))
            img.alpha_composite(grid, (gx, gy))

            d = ImageDraw.Draw(img)
            base = gy + grid.height - int(cell_h * 10.6)
            if t > fade_in + 0.8:
                ta = min(1.0, (t - fade_in - 0.8) / 0.6) * a
                f1, f2, f3 = font(38), font(24), font(28)
                s1 = "INTRODUCING  THE  FEATHER  CLI"
                s3 = "v0.22   ·   out now"
                d.text(((W - d.textlength(s1, font=f1)) / 2, base),
                       s1, font=f1, fill=TEXT + (int(255 * ta),))
                d.text(((W - d.textlength(TAGLINE, font=f2)) / 2, base + 56),
                       TAGLINE, font=f2, fill=DIM + (int(255 * ta),))
                d.text(((W - d.textlength(s3, font=f3)) / 2, base + 104),
                       s3, font=f3, fill=SUN + (int(255 * ta),))
        img.save(out_dir / f"t{i:05d}.png")
    return n


def beach_fill(src: str) -> str:
    """Fit the portrait phone plate to the frame, labelled [b].

    Portrait into landscape cannot crop — cropping a 9:16 plate to 16:9 throws
    away the palms and the sky, which is the entire reason the shot exists. So
    it is pillarboxed against a blurred, zoomed copy of itself.
    """
    if not LANDSCAPE:
        return (f"[{src}]scale={W}:{H}:force_original_aspect_ratio=increase,"
                f"crop={W}:{H},fps={FPS}[b];")
    return (f"[{src}]split=2[bg0][fg0];"
            f"[bg0]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
            f"gblur=sigma=42,eq=brightness=-0.12:saturation=0.75[bgb];"
            f"[fg0]scale=-2:{H}[fgs];"
            f"[bgb][fgs]overlay=(W-w)/2:0,fps={FPS}[b];")


def _col(d, cx, y, lines):
    """A centred stack of (text, px, colour) at column centre cx."""
    for txt, px, col in lines:
        if txt:
            f = font(px)
            d.text((cx - d.textlength(txt, font=f) / 2, y), txt, font=f, fill=col)
        y += int(px * 1.75)


def chrome_overlay(path: Path) -> None:
    """The branding around the terminal, in the same face as the splash."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if LANDSCAPE:
        lc, rc = TERM_X // 2, TERM_X + TERM_W + (W - TERM_X - TERM_W) // 2
        _col(d, lc, 300, [("F E A T H E R", 30, SUN), ("v0.22", 24, TEXT),
                          ("CLI LAUNCH", 20, DIM), ("", 10, DIM),
                          ("the chillest way", 17, DIM), ("to handle memory", 17, DIM),
                          ("for your agents", 17, DIM)])
        _col(d, rc, 360, [("pip install", 20, DIM), ("feather-db", 24, OK), ("", 14, DIM),
                          ("cargo install", 20, DIM), ("feather-db-cli", 24, OK),
                          ("", 20, DIM), ("one file", 17, DIM), ("no server", 17, DIM)])
    else:
        centred(d, TERM_Y - 190, "F E A T H E R", font(46), SUN)
        centred(d, TERM_Y - 120, "v0.22   ·   CLI LAUNCH", font(26), TEXT)
        d.line([(W * 0.22, TERM_Y - 62), (W * 0.78, TERM_Y - 62)],
               fill=(58, 66, 80, 255), width=2)
        centred(d, TERM_Y + TERM_H + 70, "pip install feather-db", font(30), OK)
        centred(d, TERM_Y + TERM_H + 122, "cargo install feather-db-cli", font(30), OK)
        centred(d, TERM_Y + TERM_H + 196, TAGLINE, font(22), DIM)
    img.save(path)


def outro_overlay(path: Path) -> None:
    """A legible card over the beach: a scrim, then the lines."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # The scrim has to be FULLY dark before the text starts, not still ramping
    # through it: the card sits over the laptop's bright silver bezel and the
    # keyboard, and a half-transparent scrim left "v0.22 — out now" invisible —
    # the one line a version launch cannot afford to lose.
    if LANDSCAPE:
        # Landscape has no room for a bottom-third card, so the whole frame
        # dims and the block sits centred.
        d.rectangle([0, 0, W, H], fill=(8, 10, 15, 214))
        base = 300
    else:
        top, ramp = H - 780, 260
        for i in range(780):
            a = int(248 * min(1.0, (i / ramp) ** 1.1))
            d.line([(0, top + i), (W, top + i)], fill=(11, 13, 18, a))
        base = H - 470
    centred(d, base, "F E A T H E R", font(58), SUN)
    centred(d, base + 94, TAGLINE, font(25), TEXT)
    centred(d, base + 140, "one file.  the whole context.  no server.", font(22), DIM)
    centred(d, base + 196, "v0.22  —  out now", font(32), SUN)
    centred(d, base + 272, "pip install feather-db", font(29), OK)
    centred(d, base + 320, "cargo install feather-db-cli", font(29), OK)
    centred(d, base + 392, "github.com/feather-store/feather", font(22), (168, 178, 196))
    img.save(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beach", default=os.path.expanduser("~/Downloads/IMG_2642.MOV"))
    ap.add_argument("--screen", default=None, help="defaults to the Desktop screen recording")
    ap.add_argument("--work", default="/tmp/feather-launch")
    ap.add_argument("--music", default=None,
                    help="an audio file to use as the bed; default is the "
                         "original cue from scripts/make_launch_music.py")
    ap.add_argument("--ambient-db", type=float, default=13.0,
                    help="gain on the clip's own beach ambient under the music; "
                         "its raw level is about -40 dBFS. 0 to drop it")
    ap.add_argument("--intro", default=None, help="pre-rendered intro.mp4")
    ap.add_argument("--orientation", choices=("portrait", "landscape"),
                    default="portrait")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    set_layout(a.orientation == "landscape")

    screen = a.screen
    if not screen:
        hits = sorted(glob.glob(os.path.expanduser(
            "~/Desktop/Screen Recording 2026-11-29 at 4.46.53*.mov")))
        if not hits:
            raise SystemExit("screen recording not found — pass --screen")
        screen = hits[0]          # the name carries a U+202F before "PM"

    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(os.path.expanduser(a.out))

    for p in (a.beach, screen):
        if not Path(p).exists():
            raise SystemExit(f"missing input: {p}")

    chrome = work / "chrome.png"
    outro = work / "outro.png"
    chrome_overlay(chrome)
    outro_overlay(outro)

    V = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         "-preset", "medium", "-r", str(FPS), "-an"]

    # ── beach + title: the opening ──────────────────────────────────────────
    bs, bd = SEGMENTS["beach_a"]
    fi, gone = SEGMENTS["title"]
    tdir = work / "title"
    if tdir.exists():
        import shutil as _sh
        _sh.rmtree(tdir)
    print("  rendering the title over the plate …")
    title_frames(tdir, bd, fi, gone)
    run(["ffmpeg", "-v", "error", "-y", "-ss", str(bs), "-t", str(bd), "-i", a.beach,
         "-framerate", str(FPS), "-i", str(tdir / "t%05d.png"),
         "-filter_complex",
         beach_fill("0:v") +
         f"[b][1:v]overlay=0:0:shortest=1,"
         f"fade=t=in:st=0:d=0.5,fade=t=out:st={bd-0.4}:d=0.4[v]",
         "-map", "[v]", "-t", str(bd), *V, str(work / "s2.mp4")])

    # ── screen: the demo, cropped to its content ────────────────────────────
    ss, speed = SEGMENTS["screen"]
    send = SEGMENTS["screen_end"]
    c0, c1 = SCREEN_CUT
    kept = (c0 - ss) + (send - c1)
    out_dur = round(kept / speed, 2)
    # No -ss on the input: the trims below use absolute source timestamps, so
    # the cut window cannot drift if the start of the segment is retimed.
    run(["ffmpeg", "-v", "error", "-y", "-i", screen, "-i", str(chrome),
         "-filter_complex",
         f"color=c={BG}:s={W}x{H}:r={FPS}:d={out_dur}[bg];"
         f"[0:v]{CROP},scale={TERM_W}:{TERM_H},fps={FPS},split=2[c1][c2];"
         f"[c1]trim={ss}:{c0},setpts=PTS-STARTPTS[p1];"
         f"[c2]trim={c1}:{send},setpts=PTS-STARTPTS[p2];"
         f"[p1][p2]concat=n=2:v=1:a=0,setpts=PTS/{speed}[t];"
         f"[bg][t]overlay={TERM_X}:{TERM_Y}:shortest=1[a];"
         f"[a][1:v]overlay=0:0,"
         f"fade=t=in:st=0:d=0.4,fade=t=out:st={out_dur-0.5}:d=0.5[v]",
         "-map", "[v]", "-t", str(out_dur), *V, str(work / "s3.mp4")])

    # ── outro: a short card, so the film still ends on a call to action ─────
    od = SEGMENTS["outro_s"]
    run(["ffmpeg", "-v", "error", "-y", "-ss", "33.0", "-t", str(od), "-i", a.beach,
         "-i", str(outro), "-filter_complex",
         beach_fill("0:v") +
         f"[b][1:v]overlay=0:0,fade=t=in:st=0:d=0.4,fade=t=out:st={od-0.8}:d=0.8[v]",
         "-map", "[v]", *V, str(work / "s4.mp4")])

    # ── concat, then lay the beach ambient under the whole thing ────────────
    lst = work / "concat.txt"
    lst.write_text("".join(f"file '{work / f}'\n" for f in
                           ("s2.mp4", "s3.mp4", "s4.mp4")))
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-c", "copy", str(work / "silent.mp4")])

    total = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
         str(work / "silent.mp4")], capture_output=True, text=True).stdout.strip())

    # ── music bed, plus a whisper of the location's own sound ──────────────
    # The cue is written rather than licensed: no rights holder, so the post
    # cannot be claimed or muted, and it is generated at the exact length of
    # the cut instead of being faded out of a three-minute track.
    if a.music:
        bed = Path(os.path.expanduser(a.music))
        if not bed.exists():
            raise SystemExit(f"music file not found: {bed}")
    else:
        bed = work / "bed.wav"
        print("  composing the music bed …")
        import wave as _w
        st = MUSIC.build(total)
        pcm = (st.clip(-1, 1) * 32767).astype("<i2")
        with _w.open(str(bed), "wb") as f:
            f.setnchannels(2); f.setsampwidth(2); f.setframerate(MUSIC.SR)
            f.writeframes(pcm.tobytes())

    # The clip's own ambient is near -40 dBFS and 37.6s against a longer cut,
    # so it is lifted and looped. It sits well under the music: it is texture,
    # not the bed — that was the previous version's mistake.
    amb = (f"[2:a]volume={a.ambient_db}dB,atrim=0:{total:.2f},asetpts=N/SR/TB,"
           f"afade=t=in:st=0:d=1.2,afade=t=out:st={total-1.5:.2f}:d=1.5[amb];"
           if a.ambient_db > 0 else "")
    mixin = "[m][amb]amix=inputs=2:normalize=0:weights=1 0.5[x];" if amb else "[m]anull[x];"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(work / "silent.mp4"),
         "-i", str(bed), "-stream_loop", "-1", "-i", a.beach,
         "-filter_complex",
         f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,"
         f"atrim=0:{total:.2f},asetpts=N/SR/TB[m];"
         + amb + mixin +
         "[x]alimiter=limit=0.95[aud]",
         "-map", "0:v", "-map", "[aud]", "-c:v", "copy",
         "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)])

    print(f"\n  {out}   {total:.1f}s   {W}x{H} @ {FPS}fps")
    for f in ("s2.mp4", "s3.mp4", "s4.mp4"):
        d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(work / f)], capture_output=True,
                           text=True).stdout.strip()
        print(f"    {f:10} {float(d):6.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
