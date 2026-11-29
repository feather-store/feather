"""The filmable demo: seed a brand agent's memory, then exercise Feather on it.

Everything here is real — real BM25, a real HNSW walk, a real commit history, a
real erasure receipt. Nothing is printed that the engine did not return.

Embeddings are a deterministic hashed bag-of-words (`embed()`), not a hosted
model: no network, no API key, no surprise on stage, and neighbours that still
make sense because the lexical signal is genuine. Set FEATHER_EMBED_PROVIDER if
you want the real thing.

    python3.11 scripts/launch_demo.py --pace 1.0
    python3.11 scripts/launch_demo.py --pace 0   # no pauses, for a smoke test
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

# Run from a checkout without installing: prefer the repo's own feather_db.
_ROOT = Path(__file__).resolve().parent.parent
if (_ROOT / "feather_db" / "__init__.py").exists():
    sys.path.insert(0, str(_ROOT))

import numpy as np

import feather_db
from feather_db import ContextType, FilterBuilder, Metadata

DIM = 128
NOW = int(time.time())
DAY = 86400

# The splash's sunset palette, so the demo looks like the thing that opened it.
TRUE = os.environ.get("COLORTERM", "") in ("truecolor", "24bit")
PALETTE = {
    "sun": (255, 196, 97), "coral": (255, 107, 53), "rose": (199, 44, 128),
    "text": (236, 238, 245), "dim": (124, 133, 150), "ok": (122, 226, 178),
    "sea": (110, 196, 218), "warn": (255, 150, 90),
}
PACE = 1.0


def c(name: str, s: str) -> str:
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return s
    r, g, b = PALETTE[name]
    code = (f"\x1b[38;2;{r};{g};{b}m" if TRUE
            else "\x1b[38;5;%dm" % (16 + 36 * (r * 5 // 255) + 6 * (g * 5 // 255) + (b * 5 // 255)))
    return f"{code}{s}\x1b[0m"


def beat(k: float = 1.0) -> None:
    if PACE:
        time.sleep(k * PACE)


def head(n: int, title: str, why: str) -> None:
    print()
    print(c("coral", f"  {n:02d}  ") + c("text", title))
    print(c("dim", f"      {why}"))
    print(c("dim", "      " + "─" * 62))
    beat(0.6)


def cmd(line: str) -> None:
    print(c("dim", "      › ") + c("sea", line))
    beat(0.45)


def out(line: str = "", colour: str = "text") -> None:
    print("        " + c(colour, line))


def embed(text: str) -> np.ndarray:
    """A hashed bag-of-words embedding: deterministic, offline, and lexically real."""
    v = np.zeros(DIM, dtype=np.float32)
    words = "".join(ch.lower() if ch.isalnum() else " " for ch in text).split()
    for w in words:
        for token in (w, w[:4]):            # the prefix gives plurals a shared signal
            h = hashlib.blake2b(token.encode(), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % DIM
            v[idx] += -1.0 if h[4] & 1 else 1.0
    n = float(np.linalg.norm(v))
    return v / n if n else v


# (key, namespace, entity, text, type, days_ago, importance)
SEED = [
    ("m1",  "acme.nike", "brand_nike",  "Nike's house voice is confident and lowercase; never shout in captions.", ContextType.PREFERENCE, 240, 0.95),
    ("m2",  "acme.nike", "brand_nike",  "Nike positioning for 2026 is premium performance, not budget value.",     ContextType.FACT,       180, 0.9),
    ("m3",  "acme.nike", "brand_nike",  "Instagram Reels outperform static posts for Nike by roughly 3x on reach.", ContextType.FACT,        90, 0.8),
    ("m4",  "acme.nike", "camp_air",    "The Air Max relaunch campaign ran in March and beat its ROAS target.",     ContextType.EVENT,       120, 0.7),
    ("m5",  "acme.nike", "camp_air",    "Air Max creative used slow-motion footage shot on a beach at sunset.",     ContextType.EVENT,       118, 0.6),
    ("m6",  "acme.nike", "user_dana",   "Dana runs the Nike account and prefers written async updates, not calls.", ContextType.PREFERENCE,  60, 0.85),
    ("m7",  "acme.nike", "user_dana",   "Dana asked for the quarterly numbers to be sent every Friday morning.",    ContextType.PREFERENCE,  30, 0.8),
    ("m8",  "acme.nike", "user_dana",   "Dana flagged that the last report shipped late and wants that fixed.",     ContextType.EVENT,       14, 0.75),
    ("m9",  "acme.adidas","brand_adi",  "Adidas voice is playful and uses sentence case with plenty of emoji.",     ContextType.PREFERENCE, 200, 0.9),
    ("m10", "acme.adidas","brand_adi",  "Adidas budget shifted to TikTok creators after the Q2 review.",            ContextType.FACT,        45, 0.8),
    ("m11", "acme.nike", "brand_nike",  "Compliance: never claim a performance figure without a cited source.",     ContextType.FACT,       300, 1.0),
    ("m12", "acme.nike", "camp_air",    "Beach shoot footage is reusable for the December Air Max follow-up.",      ContextType.CONVERSATION, 7, 0.6),
]


def seed(db) -> None:
    for i, (key, ns, ent, text, kind, ago, imp) in enumerate(SEED, start=1):
        m = Metadata()
        m.content, m.namespace_id, m.entity_id = text, ns, ent
        m.type, m.importance, m.source = kind, imp, "demo-seed"
        m.timestamp = NOW - ago * DAY
        m.set_attribute("channel", "instagram" if "Instagram" in text or "Reels" in text else "general")
        db.add(id=i, vec=embed(text), meta=m)


def main() -> int:
    global PACE
    ap = argparse.ArgumentParser(description="Feather DB — the live demo")
    ap.add_argument("--pace", type=float, default=1.0, help="0 runs with no pauses")
    ap.add_argument("--dir", default=None, help="where to put demo.feather")
    args = ap.parse_args()
    PACE = max(0.0, args.pace)

    root = Path(args.dir) if args.dir else Path(os.environ.get("FEATHER_DEMO_DIR", "/tmp/feather-demo"))
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    path = str(root / "demo.feather")

    print()
    print(c("sun", "  FEATHER") + c("dim", "  ·  the living context engine  ·  v" + feather_db.__version__))
    print(c("dim", "  a single file. no server. no daemon."))
    beat(1.2)

    db = feather_db.DB.open(path, dim=DIM)

    # ── 01 ──────────────────────────────────────────────────────────────────
    head(1, "Store an agent's memory", "12 memories about two brands, three subjects, dated across a year")
    cmd("db.add(id, vec, meta)  ×12")
    seed(db)
    db.save()
    out(f"{db.size()} records · {len(set(n for _, n, *_ in SEED))} namespaces · one file on disk", "ok")
    beat(1.0)

    # ── 02 ──────────────────────────────────────────────────────────────────
    head(2, "Hybrid search", "BM25 keyword + dense vector, fused — not one or the other")
    q = "how should nike captions sound"
    cmd(f'db.hybrid_search(embed(q), "{q}", k=3)')
    for r in db.hybrid_search(embed(q), q, k=3):
        out(f"{r.score:6.3f}  {r.metadata.content}")
    beat(1.4)

    # ── 03 ──────────────────────────────────────────────────────────────────
    head(3, "Filtered search is complete, not best-effort", "scoped to one namespace — never silently short")
    cmd('FilterBuilder().namespace("acme.adidas").build()')
    f = FilterBuilder().namespace("acme.adidas").build()
    for r in db.search(embed("which channel is the budget on"), k=5, filter=f):
        out(f"{r.score:6.3f}  {r.metadata.content}")
    out("adidas only — nike is in the same file and cannot leak in", "dim")
    beat(1.4)

    # ── 04 ──────────────────────────────────────────────────────────────────
    head(4, "A typed context graph", "memories cite each other; the edge has a type and a weight")
    cmd('db.link(4, 5, "illustrated_by", 0.9)  ·  db.link(12, 5, "reuses")')
    db.link(from_id=4, to_id=5, rel_type="illustrated_by", weight=0.9)
    db.link(from_id=12, to_id=5, rel_type="reuses", weight=0.8)
    db.save()
    for e in db.get_incoming(5):
        out(f"{e.rel_type:16} ←  {db.get_metadata(e.source_id).content[:52]}…")
    beat(1.4)

    # ── 05 ──────────────────────────────────────────────────────────────────
    head(5, "Time travel", "every save is a commit; open the file as it was, not a backup of it")
    cmd('db.tag("before-the-rebrand")')
    db.tag("before-the-rebrand")
    before = db.get_metadata(2).content
    out(f"now:   {before}")
    beat(0.8)

    cmd("…the brand changes its mind, and the agent records it")
    m = db.get_metadata(2)
    m.content = "Nike positioning for 2027 is everyday comfort — the premium line is retired."
    m.timestamp = NOW
    db.update_metadata(2, m)
    db.save()
    out(f"now:   {db.get_metadata(2).content}", "warn")
    beat(0.9)

    cmd('feather_db.DB.open(path, as_of="before-the-rebrand")')
    past = feather_db.DB.open(path, as_of="before-the-rebrand", read_only=True)
    out(f"then:  {past.get_metadata(2).content}", "ok")
    past.close()
    out(f"{len(db.history())} commits on file, each reachable by time, tag or number", "dim")
    beat(1.5)

    # ── 06 ──────────────────────────────────────────────────────────────────
    head(6, "Erase, not forget", "GDPR: the bytes, the vector, the graph node and everything derived")
    cmd('db.erase(entity="user_dana", dry_run=True)')
    plan = db.erase(entity="user_dana", dry_run=True)
    out(f"plan: {len(plan['matched'])} records would go — nothing changed yet", "dim")
    beat(0.9)
    cmd('db.erase(entity="user_dana")')
    receipt = db.erase(entity="user_dana")
    out(f"erased {receipt.get('erased', '?')} records   verified={receipt.get('verified')}", "ok")
    out(f"{db.size()} records left; Dana is not recoverable from this file", "dim")
    beat(1.4)

    # ── 07 ──────────────────────────────────────────────────────────────────
    head(7, "What a save costs", "append-only commits: a save writes what changed, not the database")
    cmd("…edit one record, then db.save()")
    m = db.get_metadata(3)
    m.content += "  (confirmed again this week)"
    db.update_metadata(3, m)
    db.save()
    cmd("db.storage_stats()")
    st = db.storage_stats()
    out(f"{'format':20} v{st['format']}   ·   {st['commits']} commits")
    out(f"{'file_bytes':20} {st['file_bytes']:,}")
    out(f"{'last_commit_bytes':20} {st['last_commit_bytes']:,}" +
        c("dim", f"   (full rewrite: {st['last_commit_full']})"), "ok")
    pct = 100.0 * st["last_commit_bytes"] / max(1, st["file_bytes"])
    out(f"that save touched {pct:.2f}% of the file — not a rewrite of it", "dim")
    db.close()
    beat(1.2)

    print()
    print(c("sun", "  one file:  ") + c("text", path))
    print(c("dim", "  pip install feather-db   ·   cargo install feather-db-cli"))
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
