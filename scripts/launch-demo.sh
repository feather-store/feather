#!/usr/bin/env bash
# The one command to film.
#
#   ./scripts/launch-demo.sh                 splash (3s) → engine → dashboard
#   ./scripts/launch-demo.sh --no-dashboard  stop after the engine
#   ./scripts/launch-demo.sh --theme noel    christmas palms, not the sunset
#   ./scripts/launch-demo.sh --pace 1.6      slower, for a steadier take
#
# Shoot at about 92x24. Bigger and the wordmark wraps; smaller and the
# scenery crowds the type. `export COLORTERM=truecolor` first if your
# terminal supports it — the 256-colour fallback is visibly flatter on camera.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

THEME=tide
PACE=1.0
SECONDS_SPLASH=3
DASHBOARD=1
while [ $# -gt 0 ]; do
  case "$1" in
    --theme) THEME="$2"; shift 2 ;;
    --pace) PACE="$2"; shift 2 ;;
    --seconds) SECONDS_SPLASH="$2"; shift 2 ;;
    --no-dashboard) DASHBOARD=0; shift ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

# A Python that can actually import the engine. The repo's built .so is
# version-specific, so "python3" is often the wrong one.
PY=""
for cand in "${FEATHER_PY:-}" python3.11 python3.12 python3.13 python3; do
  [ -n "$cand" ] || continue
  command -v "$cand" >/dev/null 2>&1 || continue
  if "$cand" -c "import sys; sys.path.insert(0,'$ROOT'); import feather_db" 2>/dev/null; then
    PY="$cand"; break
  fi
done
if [ -z "$PY" ]; then
  echo "No Python here can import feather_db." >&2
  echo "  build it:  python3 setup.py build_ext --inplace" >&2
  echo "  or point at one:  FEATHER_PY=/path/to/python ./scripts/launch-demo.sh" >&2
  exit 1
fi

clear
# ── 1. the splash ───────────────────────────────────────────────────────────
"$PY" -c "
import sys; sys.path.insert(0, '$ROOT')
from feather_db import splash
raise SystemExit(splash.main(['--theme', '$THEME', '--seconds', '$SECONDS_SPLASH']))
"

# ── 2. the engine, on dummy data ────────────────────────────────────────────
"$PY" "$ROOT/scripts/launch_demo.py" --pace "$PACE"

[ "$DASHBOARD" = "1" ] || exit 0

# ── 3. the dashboard ────────────────────────────────────────────────────────
MISSING="$("$PY" - <<'PYCHK'
mods = []
for m in ("fastapi", "uvicorn", "msgspec", "pydantic"):
    try:
        __import__(m)
    except ImportError:
        mods.append(m)
print(" ".join(mods))
PYCHK
)"
if [ -n "$MISSING" ]; then
  echo
  echo "  (skipping the dashboard — missing:$MISSING)"
  echo "   $PY -m pip install$MISSING"
  exit 0
fi

DATA_DIR="${FEATHER_DEMO_DIR:-/tmp/feather-demo}"
PORT="${FEATHER_DEMO_PORT:-8000}"
LOG="$DATA_DIR/api.log"

# The demo file becomes a namespace: DBManager keys a namespace by its file
# name, so demo.feather is the namespace "demo" and the dashboard opens on the
# data you just watched being written.
echo
echo "  starting the dashboard on http://localhost:$PORT/admin/ …"

# FEATHER_DEV_MODE=1 with no FEATHER_API_KEY disables auth. Local demo only:
# the API refuses to start unauthenticated without this, by design.
(
  cd "$ROOT/feather-api"
  FEATHER_DATA_DIR="$DATA_DIR" \
  FEATHER_DEV_MODE=1 \
  FEATHER_DB_DIM=128 \
  PYTHONPATH="$ROOT" \
  "$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" --log-level warning
) >"$LOG" 2>&1 &
API_PID=$!
trap 'kill $API_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 40); do
  if curl -fsS "http://localhost:$PORT/health" >/dev/null 2>&1; then break; fi
  sleep 0.5
done

if ! curl -fsS "http://localhost:$PORT/health" >/dev/null 2>&1; then
  echo "  the API did not come up — see $LOG" >&2
  tail -20 "$LOG" >&2 || true
  exit 1
fi

echo "  ready. /admin/ is the operator console; /app is the context workspace."
case "$(uname -s)" in
  Darwin) open "http://localhost:$PORT/admin/" ;;
  Linux)  xdg-open "http://localhost:$PORT/admin/" >/dev/null 2>&1 || true ;;
esac

echo
echo "  Ctrl-C when you have the shot."
wait $API_PID
