import json
from datetime import datetime, timezone
from pathlib import Path

from cfbpred import cfp

U = timezone.utc


def _ev(spread_home, books=(("draftkings", "DraftKings"), ("pinnacle", "Pinnacle"))):
    return {"id": "ev1", "home_team": "Utah Utes", "away_team": "Miami Hurricanes", "commence_time": "2026-12-31T00:30:00Z",
            "bookmakers": [{"key": k, "title": t, "markets": [{"key": "spreads", "outcomes": [
                {"name": "Utah Utes", "point": spread_home, "price": -110}, {"name": "Miami Hurricanes", "point": -spread_home, "price": -110}]}]}
                for k, t in books]}


def test_quarterfinal_fades_the_bye_team_and_follows_a_big_move(tmp_path, monkeypatch):
    snaps = {Path("a"): [_ev(-1.0)], Path("b"): [_ev(-4.0)]}         # Utah (bye) moved from -1 to -4
    monkeypatch.setattr(cfp, "HIST", tmp_path)
    monkeypatch.setattr(cfp, "snapshots", lambda: list(snaps))
    monkeypatch.setattr(cfp, "load", lambda f: snaps[f])
    monkeypatch.setattr(cfp, "snap_time", lambda f: datetime(2026, 12, 30, 22, tzinfo=U))
    monkeypatch.setattr(cfp.SH, "grade", lambda ledger, files: ledger)
    monkeypatch.setattr(cfp, "team_matcher", lambda names: {"Utah Utes": "Utah", "Miami Hurricanes": "Miami"}.get)
    monkeypatch.setattr(cfp, "cfp_games", lambda season: [{"game_id": 9, "round": "quarterfinal", "home": "Utah", "away": "Miami",
                                                            "bye_team": "Utah", "start": "2026-12-31T00:30:00Z", "completed": False}])
    out = cfp.process(datetime(2026, 12, 30, 22, 30, tzinfo=U), books=["draftkings"])
    bets = {b["rule"]: b for b in out["new"]}
    assert bets["C1_bye_rust"]["team"] == "Miami Hurricanes" and bets["C1_bye_rust"]["point"] == 4.0
    assert bets["C3_follow_move"]["team"] == "Utah Utes" and bets["C3_follow_move"]["side"] == "home"
    # once per game per rule
    again = cfp.process(datetime(2026, 12, 30, 22, 40, tzinfo=U), books=["draftkings"])
    assert again["new"] == [] and len(json.loads((tmp_path / "paper_bets_cfb_cfp.json").read_text())) == 2
    # outside the 10 min - 4 h window: nothing
    monkeypatch.setattr(cfp, "HIST", tmp_path / "x")
    (tmp_path / "x").mkdir()
    assert cfp.process(datetime(2026, 12, 30, 12, tzinfo=U), books=["draftkings"])["new"] == []
