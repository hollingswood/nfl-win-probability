import json
from datetime import datetime, timezone

from nflpred import q1_totals as Q

U = timezone.utc
KICK = "2026-12-13T18:00:00+00:00"


def _resp(books):
    return {"id": "ev1", "bookmakers": [
        {"key": k, "title": t, "markets": [{"key": "totals_q1", "outcomes": [
            {"name": "Over", "point": pt, "price": o}, {"name": "Under", "point": pt, "price": u}]}]}
        for k, t, pt, o, u in books]}


BOARD = [("draftkings", "DraftKings", 7.5, 110, -140), ("fanduel", "FanDuel", 7.5, 125, -160),
         ("betmgm", "BetMGM", 7.5, 105, -135), ("williamhill_us", "Caesars", 7.5, 108, -138),
         ("betrivers", "BetRivers", 7.5, 104, -134), ("bovada", "Bovada", 7.5, 105, -135)]


def _pred():
    return {"upcoming": [{"game_id": "2026_15_ATL_CLE", "season": 2026, "week": 15, "gameday": "2026-12-13",
                          "kickoff_utc": KICK, "home_team": "CLE", "away_team": "ATL",
                          "context": {"live_odds": {"event_id": "ev1", "totals": {"sharp_total": 36.0},
                                                    "sharp_spreads": [[-3.0, -110, -110]]}}}]}


def test_snapshot_windows():
    kick = datetime.fromisoformat(KICK)                       # Sunday 18:00 UTC
    assert Q.snapshot_kind(datetime(2026, 12, 11, 21, 40, tzinfo=U), kick, set()) == "early"
    assert Q.snapshot_kind(datetime(2026, 12, 11, 21, 40, tzinfo=U), kick, {"early"}) is None
    assert Q.snapshot_kind(datetime(2026, 12, 8, 14, 23, tzinfo=U), kick, set()) == "tue"
    assert Q.snapshot_kind(datetime(2026, 12, 13, 13, 23, tzinfo=U), kick, set()) == "sunam"
    assert Q.snapshot_kind(datetime(2026, 12, 13, 16, 23, tzinfo=U), kick, set()) == "close"
    assert Q.snapshot_kind(datetime(2026, 12, 13, 18, 5, tzinfo=U), kick, set()) is None


def test_over_shop_picks_fanduel_and_grades_with_espn(tmp_path):
    calls = []

    def fetch(eid, markets):
        calls.append((eid, markets))
        return _resp(BOARD)
    now = datetime(2026, 12, 11, 21, 23, tzinfo=U)
    out = Q.process(_pred(), tmp_path, now=now, fetch=fetch, allowed={"draftkings", "fanduel", "espnbet"})
    assert calls == [("ev1", "totals_q1")]
    new = out["q1_over_bets"]["new"]
    assert len(new) == 1 and new[0]["book"] == "FanDuel" and new[0]["side"] == "over" and new[0]["edge"] >= 0.02
    assert new[0]["snapshot"] == "early" and new[0]["n_other"] == 5
    # the same snapshot is not fetched twice
    Q.process(_pred(), tmp_path, now=now, fetch=fetch, allowed={"draftkings", "fanduel"})
    assert len(calls) == 1
    # close snapshot, then the game: 7 + 3 = 10 1Q points -> over 7.5 wins
    Q.process(_pred(), tmp_path, now=datetime(2026, 12, 13, 16, 23, tzinfo=U), fetch=fetch, allowed={"draftkings", "fanduel"})
    assert len(calls) == 2
    espn = lambda day: {("ATL", "CLE"): (7, 3)} if day == "2026-12-13" else {}
    out = Q.process({"upcoming": []}, tmp_path, now=datetime(2026, 12, 13, 22, tzinfo=U), fetch=None, espn=espn)
    g = out["q1_over_bets"]["recent_graded"][0]
    assert g["result"] == "win" and g["q1_points"] == 10 and g["profit_units"] == 1.25 and "clv" in g
    assert out["q1_over_bets"]["record"]["graded"] == 1
    assert json.loads((tmp_path / "paper_bets_q1_over.json").read_text())[0]["status"] == "graded"


def test_under_model_shadow_needs_4pct(tmp_path):
    # a 36 total implies ~7.0 1Q points: under 7.5 at +105 is well above 4% EV; at -160 it is not
    good = [(k, t, 7.5, -125, 105) if k == "draftkings" else (k, t, pt, o, u) for k, t, pt, o, u in BOARD]
    out = Q.process(_pred(), tmp_path, now=datetime(2026, 12, 11, 21, 23, tzinfo=U), fetch=lambda e, markets: _resp(good),
                    allowed={"draftkings", "fanduel"})
    u = out["q1_under_model_bets"]["new"]
    assert len(u) == 1 and u[0]["book"] == "DraftKings" and u[0]["edge"] >= 0.04 and u[0]["model_mean"] < 7.5


def test_q1_tracks_never_alert():
    from nflpred import notify
    pred = {"q1_over_bets": {"new": [{"id": "x"}]}, "q1_under_model_bets": {"new": [{"id": "y"}]}}
    assert notify.collect(pred) == []


def test_espn_parser():
    data = {"events": [{"competitions": [{"status": {"period": 2, "type": {"completed": False}}, "competitors": [
        {"homeAway": "home", "team": {"abbreviation": "LAR"}, "linescores": [{"period": 1, "value": 7.0}]},
        {"homeAway": "away", "team": {"abbreviation": "WSH"}, "linescores": [{"period": 1, "value": 3.0}]}]}]},
        {"competitions": [{"status": {"period": 1, "type": {"completed": False}}, "competitors": [
            {"homeAway": "home", "team": {"abbreviation": "SEA"}, "linescores": [{"period": 1, "value": 0.0}]},
            {"homeAway": "away", "team": {"abbreviation": "DAL"}, "linescores": [{"period": 1, "value": 0.0}]}]}]}]}
    assert Q.espn_q1("2026-12-13", fetch_json=lambda url: data) == {("WAS", "LA"): (3, 7)}
