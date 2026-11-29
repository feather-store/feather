"""The `feather-up` splash renders at every theme and time without blowing up.

The splash is the first thing a new user sees, so a crash here is a crash on
`pip install feather-db && feather-up`. These tests are cheap and deliberately
paranoid about the two things that actually break: an index that walks off the
grid as the scene animates, and ANSI that is emitted when stdout is not a tty.
"""
import re

import pytest

from feather_db import splash

TIMES = [0.0, 0.3, 0.9, 1.1, 1.26, 1.7, 2.4, 7.0, 41.3, 600.0]
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


@pytest.mark.parametrize("theme", sorted(splash.THEMES))
@pytest.mark.parametrize("t", TIMES)
def test_frame_is_exactly_the_grid(theme, t):
    rows = splash.frame(theme, t, 92, 24, color=False).split("\n")
    assert len(rows) == 24, f"{theme}@{t}: {len(rows)} rows"
    for r in rows:
        assert len(r) <= 92, f"{theme}@{t}: row of {len(r)} overflows 92 cols"


@pytest.mark.parametrize("theme", sorted(splash.THEMES))
def test_colour_frame_decolourises_to_the_same_grid(theme):
    plain = splash.frame(theme, 2.4, 92, 24, color=False)
    stripped = ANSI.sub("", splash.frame(theme, 2.4, 92, 24, color=True))
    assert [r.rstrip() for r in stripped.split("\n")] == \
           [r.rstrip() for r in plain.split("\n")]


def test_no_colour_frame_has_no_escapes():
    assert "\x1b" not in splash.frame("tide", 2.4, 92, 24, color=False)


@pytest.mark.parametrize("cols", [72, 80, 92, 110])
def test_narrow_and_wide_terminals(cols):
    for theme in splash.THEMES:
        for r in splash.frame(theme, 2.4, cols, 24, color=False).split("\n"):
            assert len(r) <= cols


def test_wordmark_reveals_then_completes():
    """The intro wipe must actually wipe: less ink early, full ink later."""
    early = splash.frame("tide", 0.25, 92, 24, color=False).count("█")
    late = splash.frame("tide", 2.4, 92, 24, color=False).count("█")
    assert 0 < early < late


def test_boot_lines_land_one_by_one():
    assert splash.frame("tide", 1.0, 92, 24, color=False).count("ready") == 0
    assert splash.frame("tide", 3.5, 92, 24, color=False).count("ready") == 4


def test_main_static_is_clean_when_not_a_tty(capsys):
    assert splash.main(["--static", "--theme", "tide", "--no-color"]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "FEATHER" not in out          # it is drawn, not spelled
    assert "the living context engine" in out


def test_every_theme_is_reachable_from_the_cli(capsys):
    for theme in sorted(splash.THEMES):
        assert splash.main(["--static", "--theme", theme, "--no-color"]) == 0
        assert capsys.readouterr().out.strip()
