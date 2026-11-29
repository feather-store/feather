"""The admin console must render with no internet.

It used to pull Tailwind, Alpine, Alpine-focus and D3 from four CDNs, so on a
machine with no network it rendered as unstyled HTML with nothing interactive —
and nothing failed, which is the worst way for it to break. These tests pin the
assets local. Refresh them with scripts/vendor-admin.sh.
"""
import re
from pathlib import Path

import pytest

ADMIN = Path(__file__).resolve().parent.parent / "feather-api" / "static" / "admin"
INDEX = ADMIN / "index.html"
VENDOR = ADMIN / "vendor"

pytestmark = pytest.mark.skipif(not INDEX.exists(), reason="admin SPA not in this tree")

EXPECTED = ["tailwindcss.js", "alpinejs.js", "alpinejs-focus.js", "d3.v7.min.js"]


def html() -> str:
    return INDEX.read_text(encoding="utf-8")


def test_no_script_is_loaded_from_the_network():
    """A remote <script> is a hard dependency: offline the page simply breaks."""
    remote = re.findall(r'<script[^>]*\bsrc\s*=\s*["\'](https?:)?//[^"\']+', html())
    assert not remote, f"admin loads script(s) from the network: {remote}"


def test_every_vendored_asset_exists_and_is_not_a_stub():
    for name in EXPECTED:
        f = VENDOR / name
        assert f.exists(), f"missing {f} — run scripts/vendor-admin.sh"
        # An error page or a truncated download is the failure that would
        # otherwise reach a demo: all four of these are >20 KB minified.
        assert f.stat().st_size > 20_000, f"{name} is {f.stat().st_size} bytes — truncated?"


def test_the_page_references_each_vendored_asset():
    page = html()
    for name in EXPECTED:
        assert f"/admin/static/vendor/{name}" in page, f"{name} is vendored but unused"


def test_a_remote_stylesheet_may_not_block_first_paint():
    """Fonts may stay remote — every font-family here falls back to a system
    face — but a render-blocking link stalls paint until DNS gives up."""
    for tag in re.findall(r"<link\b[^>]*>", html()):
        if re.search(r'href\s*=\s*["\'](https?:)?//', tag) and "stylesheet" in tag:
            assert 'media="print"' in tag or "onload=" in tag, (
                f"render-blocking remote stylesheet: {tag}"
            )


# ── the dev-mode console unlock ─────────────────────────────────────────────
# Under FEATHER_DEV_MODE with no key the server does not check X-API-Key, but
# the SPA still gates on one being in localStorage — so a local box asked for a
# token it would then ignore, which is a dead end for anyone demoing it.

def _client(monkeypatch, dev: bool, key: str = ""):
    import importlib, sys
    monkeypatch.setenv("FEATHER_DEV_MODE", "1" if dev else "")
    monkeypatch.setenv("FEATHER_API_KEY", key)
    monkeypatch.setenv("FEATHER_DATA_DIR", "/tmp/feather-admin-test")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "feather-api"))
    import app.main as m
    importlib.reload(m)
    from fastapi.testclient import TestClient
    return TestClient(m.app)


def test_dev_mode_seeds_the_key_the_console_gates_on(monkeypatch):
    pytest.importorskip("fastapi.testclient")
    with _client(monkeypatch, dev=True) as c:
        body = c.get("/admin/").text
    assert "feather_admin_key" in body and "dev-mode" in body


def test_a_configured_key_is_never_unlocked(monkeypatch):
    """The whole point: this must not weaken a server that HAS authentication."""
    pytest.importorskip("fastapi.testclient")
    with _client(monkeypatch, dev=False, key="a-real-key") as c:
        body = c.get("/admin/").text
    assert "dev-mode" not in body
