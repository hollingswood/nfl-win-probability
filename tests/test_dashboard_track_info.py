import re
from pathlib import Path


def test_every_paper_track_has_an_info_entry():
    """2026-12-12: the 1Q tracks were added to TRACKS but not TRACK_INFO, and the whole NFL Paper bets section
    went blank (TypeError reading .es). Every TRACKS key needs a TRACK_INFO entry (TI() also falls back now)."""
    s = (Path(__file__).resolve().parents[1] / "scripts" / "dashboard_template.html").read_text()
    def keys(name):
        body = s[s.index(f"const {name} = {{"):]
        body = body[:body.index("\n};")]
        return set(re.findall(r"^  ([a-z_0-9]+):\{", body, re.M))
    missing = keys("TRACKS") - keys("TRACK_INFO")
    assert not missing, missing
