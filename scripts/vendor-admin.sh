#!/usr/bin/env bash
# Refresh the admin console's vendored front-end assets.
#
# The console must render with no internet — a demo on a beach, an air-gapped
# host, a customer VPN that does not reach unpkg. It used to load Tailwind,
# Alpine, Alpine-focus and D3 from four different CDNs, so offline it rendered
# as unstyled HTML with nothing interactive.
#
# Run this when you want newer versions, then commit the result and re-run
# tests/test_admin_offline.py. Needs network; everything else does not.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR="$ROOT/feather-api/static/admin/vendor"
mkdir -p "$VENDOR"

fetch() {  # fetch <dest> <url>
  echo "  $1"
  curl -fsSL -A "feather-offline-vendor" -o "$VENDOR/$1" "$2"
}

echo "vendoring into $VENDOR"
fetch tailwindcss.js   "https://cdn.tailwindcss.com"
fetch alpinejs.js      "https://unpkg.com/alpinejs@3.x.x/dist/cdn.min.js"
fetch alpinejs-focus.js "https://unpkg.com/@alpinejs/focus@3.x.x/dist/cdn.min.js"

# D3 is already vendored for the offline graph visualizer; use that exact copy
# rather than fetching a second, possibly different, v7.
cp "$ROOT/feather_db/d3.min.js" "$VENDOR/d3.v7.min.js"
echo "  d3.v7.min.js (copied from feather_db/d3.min.js)"

echo
ls -la "$VENDOR"
echo
echo "now run: pytest tests/test_admin_offline.py -q"
