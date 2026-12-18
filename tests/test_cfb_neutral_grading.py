from collections import namedtuple

from cfbpred.tracks import feed_scores, find_final

Row = namedtuple("Row", "home away home_pts away_pts")


def test_bowl_listed_the_other_way_round_still_grades():
    """2026-12-17: CFBD had Buffalo @ North Texas (35-44); the odds feed had North Texas @ Buffalo, so the college shop
    over stayed open for days. The lookup now tries both orientations and returns scores in the bet's orientation."""
    r = Row("North Texas", "Buffalo", 44, 35)
    idx = {(r.home, r.away): r}
    match = {"Buffalo Bulls": "Buffalo", "North Texas Mean Green": "North Texas"}.get
    bet = {"home": "Buffalo Bulls", "away": "North Texas Mean Green"}
    gg, flip = find_final(idx, match, bet)
    assert gg is r and flip
    assert feed_scores(gg, flip) == (35.0, 44.0)          # bet's home Buffalo 35, away North Texas 44
    same = {"home": "North Texas Mean Green", "away": "Buffalo Bulls"}
    assert find_final(idx, match, same) == (r, False) and feed_scores(r, False) == (44.0, 35.0)
    assert find_final(idx, match, {"home": "Buffalo Bulls", "away": "Nobody"}) == (None, False)


def test_kalshi_college_order_on_a_flipped_bowl(monkeypatch):
    import pandas as pd
    from cfbpred import data as CD
    from nflpred import kalshi_maker as K
    G = pd.DataFrame([{"home": "Fresno State", "away": "South Alabama", "completed": True, "margin": 31.0}])
    monkeypatch.setattr(CD, "games", lambda seasons: G)
    import cfbpred.pipeline as CP
    monkeypatch.setattr(CP, "team_matcher", lambda names: {"Fresno State Bulldogs": "Fresno State",
                                                           "South Alabama Jaguars": "South Alabama"}.get)
    bet = {"sport": "cfb", "season": 2026, "home": "South Alabama Jaguars", "away": "Fresno State Bulldogs", "side": "away"}
    assert K.result_of(bet) is True                       # Fresno State won 38-7
    assert K.result_of(dict(bet, side="home")) is False


def test_college_orders_do_not_trigger_nfl_grading(tmp_path):
    import datetime as dt
    import json
    from nflpred.pipeline import watch_results
    (tmp_path / "paper_bets_kalshi_maker.json").write_text(json.dumps([
        {"status": "filled", "sport": "cfb", "ticker": "KXNCAAFGAME-X", "kickoff_utc": "2026-12-17T00:30:00+00:00"}]))
    called = []
    out = watch_results(tmp_path, dt.datetime(2026, 12, 18, tzinfo=dt.timezone.utc), loader=lambda: called.append(1))
    assert len(out) == 0 and not called
