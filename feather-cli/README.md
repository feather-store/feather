# feather-db-cli

The command-line interface for **[Feather](https://github.com/feather-store/feather)** —
an embedded, single-file vector database and living-context engine. A C++17 core
with Python and Rust bindings: sub-millisecond ANN search over HNSW, BM25 keyword
search, a typed context graph, adaptive decay, and `.feather` single-file
persistence (**format v10** — append-only commits behind two checksummed headers,
so a save writes only what changed, and time travel back to any earlier commit).

A `.feather` file *is* the database. There is no server and no daemon.

The CLI wraps the C ABI of the Feather core, vendored under `cpp/` and compiled by
`build.rs`, so it is self-contained — no system Feather install, no shared library
to find at runtime.

```bash
cargo install feather-db-cli      # installs a binary called `feather`
feather                           # the splash, and the command list
```

## Quick start

Vectors are read from `.npy` files — NumPy's own format — so embeddings you
already have on disk go straight in with no conversion step.

```bash
# one 128-d float32 vector to play with
python -c "import numpy as np; np.save('q.npy', np.random.rand(128).astype('float32'))"

feather new notes.feather --dim 128
feather add notes.feather 1 -n q.npy --content "user prefers dark mode" --source user
feather search notes.feather -n q.npy --k 5
```

```
ID: 1  Score: 0.0000
```

`Score` is the L2 distance, so **smaller is closer**, and results come back
nearest-first.

## Commands

| | |
|---|---|
| `feather` | the splash as a still, plus the command list |
| `feather new <PATH> --dim <N>` | create an empty database |
| `feather add <DB> <ID> -n <NPY> [meta]` | add one vector, then save |
| `feather search <DB> -n <NPY> [--k N]` | nearest neighbours of a query vector |
| `feather link <DB> <FROM> <TO>` | draw a graph edge, then save |
| `feather erase <DB> <selector>` | hard-delete records and everything derived from them |
| `feather up` | the animated splash |

`<DB>` and `<ID>` are **positional**. There is no `save` subcommand: `add` and
`link` save before they exit.

Run `feather <command> --help` for the full flag list. The useful ones:

**`add`** — `--timestamp <UNIX_SECONDS>` (default: now), `--importance <0.0-1.0>`,
`--context-type <0 fact | 1 preference | 2 event | 3 conversation>`,
`--source <STR>`, `--content <STR>` (also what keyword search indexes),
`--modality <NAME>` (default `text`; each modality is its own index with its own
dimension).

**`search`** — `--k <N>` (default 5), `--type-filter <0-3>`, `--source-filter <STR>`,
`--modality <NAME>`.

**`erase`** — select with `--namespace <ID>` (add `--prefix` to take its dotted
children too), `--entity <ID>`, or `--id <N>` repeated. `--dry-run` plans without
changing anything.

## Erasure is not `forget`

`erase` is the GDPR path, and it is the one command here worth reading twice.
It hard-deletes the selection **plus every record that cites it or was derived
from it**, prunes surviving edges that pointed into it, cuts the deleted vectors
out of the HNSW graph, rewrites the file so no byte survives, and rotates the
write-ahead log away. It prints a JSON receipt and **exits non-zero if the
erasure could not be verified**, so it is safe to use in a script:

```bash
feather erase notes.feather --entity user_842 --dry-run   # plan first
feather erase notes.feather --entity user_842
```

Two consequences to know before you run it:

- **It ends time travel.** Every kept history file is deleted, whatever the
  erasure matched, because erased data may exist only in one of them.
- **It cannot reach below the file system.** Freed blocks, SSD remapping,
  copy-on-write snapshots (APFS, btrfs, ZFS) and backups keep what a file system
  has merely freed. Encrypt the volume and bound your backup retention.

## `feather up`

The splash: the wordmark over the Goa surf, four themes, ~7 seconds.

```bash
feather up                      # tide — the default
feather up --theme noel         # fairy-lit palms and snow over live surf
feather up --theme sundown      # the sun sets across the loop
feather up --theme horizon      # almost nothing moves
feather up --static             # one frame, for a screenshot
feather up --seconds 40         # a long take to film
```

It needs no database. 24-bit colour where the terminal advertises it
(`COLORTERM=truecolor`), a 256-colour cube otherwise, and it honours
[`NO_COLOR`](https://no-color.org/). Piped or redirected it prints **one plain
frame** instead of animating, so `feather up > shot.txt` and `feather up | less`
both stay readable. Draw width follows `$COLUMNS`, clamped to 72–110, and
`--cols` overrides it.

It is the same picture `pip install feather-db && feather-up` draws.

## One writer, many readers

Opening a database takes an exclusive advisory `flock` on `<path>.lock` for the
lifetime of the handle, so if a long-running Python process holds the file,
`feather add --db …` is **refused rather than silently discarding one side**.
That is the point: before the lock, two writers each held the whole dataset in
RAM and the second save overwrote the first (measured: 20 of 20 records lost).
Readers are never blocked — a read-only open takes no lock at all, and the
append-only format means a reader always sees one whole commit.

Set `FEATHER_LOCK=0` to disable it; `flock` is unreliable on NFS and some overlay
mounts, and then the consequence is yours.

## Scope — what is Python-only

The CLI covers the core vector and graph operations plus erasure. The richer
context-engine surface is **not** exposed here yet:

- namespaces, entities and attribute filters
- hybrid search (BM25 + vector score fusion) and keyword search
- `context_chain` graph walks, `auto_link`
- time travel (`as_of`, tags, `history()`), compare-and-set and write batches
- the agent-memory layer: `Pocket`, `FeatherStore` for LangGraph, `AgentMemory`
- the MCP servers (`feather-agent`, `feather-serve`)

All of those live in the Python package:

```bash
pip install feather-db
```

Files are fully interchangeable — write with Python, read with the CLI, or the
other way round. Note that versions and idempotency keys need format v10, and
the CLI exposes neither.

## Version

`feather-db-cli` tracks the engine version: crate `0.22.0` is Feather 0.22.
See the [CHANGELOG](https://github.com/feather-store/feather/blob/master/CHANGELOG.md).

Licensed under MIT.
