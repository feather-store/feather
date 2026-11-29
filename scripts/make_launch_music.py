"""Synthesise the launch video's music bed.

Written rather than licensed: an original cue has no rights holder, so the post
cannot be muted or claimed, and it can be cut to the exact length of the edit
instead of faded out of a three-minute track.

A slow modal progression (Dm9 - Bbmaj9 - Fmaj9 - Am7) under a plucked arpeggio
and a soft pulse. It opens on pad alone for the title, brings the arp in when
the screen recording starts, and thins out again for the end card.

    python3.11 scripts/make_launch_music.py --seconds 39.6 --out /tmp/bed.wav
"""
from __future__ import annotations

import argparse
import struct
import wave
from pathlib import Path

import numpy as np

SR = 48_000
BPM = 80.0
BAR = 4 * 60.0 / BPM          # 3.0 s

N = {  # equal temperament, A4 = 440
    "F3": 174.61, "G3": 196.00, "A3": 220.00, "Bb3": 233.08, "C4": 261.63,
    "D4": 293.66, "E4": 329.63, "F4": 349.23, "G4": 392.00, "A4": 440.00,
    "Bb4": 466.16, "C5": 523.25, "D5": 587.33, "E5": 659.25, "F5": 698.46,
}

# (bass, [pad voices], [arp pool])
PROG = [
    ("D4",  ["D4", "F4", "A4", "C5", "E5"],  ["D4", "F4", "A4", "C5", "E5", "A4"]),
    ("Bb3", ["Bb3", "D4", "F4", "A4", "C5"], ["Bb3", "D4", "F4", "A4", "C5", "F4"]),
    ("F3",  ["F3", "A3", "C4", "E4", "G4"],  ["F4", "A4", "C5", "E5", "G4", "C5"]),
    ("A3",  ["A3", "C4", "E4", "G4", "D5"],  ["A3", "C4", "E4", "G4", "D5", "E4"]),
]


def adsr(n: int, a: float, d: float, s: float, r: float) -> np.ndarray:
    """A click-free envelope: every segment lands on the next one's value."""
    a, d, r = max(1, int(a * SR)), max(1, int(d * SR)), max(1, int(r * SR))
    sus = max(0, n - a - d - r)
    return np.concatenate([
        np.linspace(0, 1, a, endpoint=False),
        np.linspace(1, s, d, endpoint=False),
        np.full(sus, s),
        np.linspace(s, 0, n - a - d - sus),
    ])[:n]


def tone(freq: float, dur: float, kind: str = "sine", detune: float = 0.0) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    f = freq * (1.0 + detune)
    if kind == "sine":
        return np.sin(2 * np.pi * f * t)
    if kind == "tri":                      # soft, a few odd harmonics
        y = np.zeros_like(t)
        for k, h in enumerate([1, 3, 5, 7]):
            y += ((-1) ** k) * np.sin(2 * np.pi * f * h * t) / (h * h)
        return y * (8 / np.pi ** 2)
    # "warm": a sine with a touch of second and third, like a soft organ
    return (np.sin(2 * np.pi * f * t)
            + 0.30 * np.sin(2 * np.pi * 2 * f * t)
            + 0.12 * np.sin(2 * np.pi * 3 * f * t)) / 1.42


def onepole(x: np.ndarray, cutoff: float) -> np.ndarray:
    """A gentle lowpass — the raw harmonics are brittle on phone speakers."""
    a = np.exp(-2 * np.pi * cutoff / SR)
    y = np.empty_like(x)
    acc = 0.0
    for i, v in enumerate(x):
        acc = (1 - a) * v + a * acc
        y[i] = acc
    return y


def reverb(x: np.ndarray, mix: float = 0.33) -> np.ndarray:
    """Schroeder-ish: four combs into two allpasses. Cheap, and enough."""
    out = np.zeros_like(x)
    for delay_ms, g in ((29.7, 0.70), (37.1, 0.67), (41.1, 0.65), (43.7, 0.63)):
        d = int(SR * delay_ms / 1000)
        buf = np.zeros(len(x) + d)
        buf[:len(x)] = x
        for i in range(d, len(buf)):
            buf[i] += g * buf[i - d]
        out += buf[:len(x)] / 4
    for delay_ms, g in ((5.0, 0.7), (1.7, 0.7)):
        d = int(SR * delay_ms / 1000)
        y = np.zeros_like(out)
        for i in range(len(out)):
            v = out[i - d] if i >= d else 0.0
            y[i] = -g * out[i] + v + g * (y[i - d] if i >= d else 0.0)
        out = y
    return (1 - mix) * x + mix * out


def build(seconds: float) -> np.ndarray:
    total = int(seconds * SR)
    pad = np.zeros(total)
    arp = np.zeros(total)
    bass = np.zeros(total)

    # Stop scheduling new chords before the end: a fresh pad attack landing
    # inside the outro was the loudest moment in the piece (-9.9 dBFS at 36.1s
    # against -15 elsewhere). The last bars ring out through the release and
    # the reverb instead, which is what an ending should sound like.
    tail = 1.5
    bars = max(1, int(np.ceil(max(0.0, seconds - tail) / BAR)))
    for b in range(bars):
        root, voices, pool = PROG[b % len(PROG)]
        t0 = int(b * BAR * SR)

        # ── pad: the chord, held, two slightly detuned layers for width ────
        seg = int(BAR * SR * 1.08)         # overlap so chords bleed together
        env = adsr(seg, 0.55, 0.5, 0.80, 0.9)
        for v_i, name in enumerate(voices):
            for det in (-0.0016, 0.0016):
                sig = tone(N[name], seg / SR, "warm", det) * env
                end = min(total, t0 + seg)
                pad[t0:end] += sig[:end - t0] * (0.30 / len(voices))

        # ── bass: root an octave down, one note a bar ──────────────────────
        bseg = int(BAR * SR * 0.92)
        benv = adsr(bseg, 0.04, 0.35, 0.55, 0.5)
        sig = tone(N[root] / 2, bseg / SR, "sine") * benv
        end = min(total, t0 + bseg)
        bass[t0:end] += sig[:end - t0] * 0.33

        # ── arp: eighth notes, plucked, only once the demo is running ──────
        for step in range(8):
            ts = t0 + int(step * BAR / 8 * SR)
            if ts >= total:
                break
            name = pool[(step + b) % len(pool)]
            aseg = int(BAR / 8 * SR * 2.1)
            aenv = adsr(aseg, 0.006, 0.26, 0.10, 0.34)
            sig = tone(N[name] * 2, aseg / SR, "tri") * aenv
            end = min(total, ts + aseg)
            arp[ts:end] += sig[:end - ts] * 0.085

    pad = onepole(pad, 1700)
    arp = onepole(arp, 3600)
    bass = onepole(bass, 180)

    # ── arrangement: pad alone for the title, arp in for the demo, thin at
    #    the end so the closing card is calm ────────────────────────────────
    t = np.arange(total) / SR
    arp_gain = np.clip((t - 6.2) / 2.2, 0, 1) * np.clip((seconds - 5.0 - t) / 2.4, 0, 1)
    bass_gain = np.clip((t - 2.0) / 2.5, 0, 1) * np.clip((seconds - 3.5 - t) / 2.0, 0, 1)

    mix = pad + arp * arp_gain + bass * bass_gain
    mix = reverb(mix, 0.30)

    # stereo: a few ms of Haas on one side only, kept subtle so it still mono-sums
    d = int(SR * 0.011)
    left = mix.copy()
    right = np.concatenate([np.zeros(d), mix[:-d]]) * 0.97 + mix * 0.03
    st = np.stack([left, right], axis=1)

    # A 5s release carries the decay across the closing card; cutting the
    # chords earlier instead left the last four seconds in digital silence.
    st *= adsr(total, 2.0, 0.1, 1.0, 5.0)[:, None]
    st = np.tanh(st * 1.25) * 0.82                        # soft clip, no limiter pump
    peak = float(np.max(np.abs(st))) or 1.0
    return st / peak * 0.89


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=39.6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    st = build(a.seconds)
    pcm = (np.clip(st, -1, 1) * 32767).astype("<i2")
    out = Path(a.out)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"wrote {out}  {a.seconds:.1f}s  {SR} Hz stereo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
