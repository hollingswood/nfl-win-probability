from nflpred import placed as P


def _rec(market, side, point, stake=54.0, cents=54):
    return {"bet_id": None, "pick": "x", "book": "Robinhood", "odds": f"{cents}c", "decimal": round(100 / cents, 4),
            "stake": stake, "game": {"sport": "cfb", "game_id": "1", "away": "Texas", "home": "Missouri",
                                     "market": market, "side": side, "point": point}}


def test_manual_bets_graded_from_final(monkeypatch):
    monkeypatch.setitem(P._FINALS, "cfb", {"1": (24.0, 21.0)})          # Texas 24 @ Missouri 21
    r = P.score(_rec("spread", "away", -2.5), {})
    assert r["status"] == "graded" and r["result"] == "win" and r["profit"] == 46.0 and r["final"] == "24-21"
    assert P.score(_rec("spread", "away", -3.5), {})["result"] == "loss"
    assert P.score(_rec("spread", "home", 3.0), {})["result"] == "push"
    assert P.score(_rec("ml", "away", None), {})["result"] == "win"
    assert P.score(_rec("total", "under", 45.5), {})["result"] == "win"     # 45 points
    assert P.sport_of(_rec("ml", "away", None), None) == "cfb"


def test_manual_bet_open_until_final(monkeypatch):
    monkeypatch.setitem(P._FINALS, "cfb", {})
    r = P.score(_rec("ml", "home", None), {})
    assert r["status"] == "open" and r["matchup"] == "Texas @ Missouri"


def test_expired_paper_twin_falls_back_to_final(monkeypatch):
    monkeypatch.setitem(P._FINALS, "cfb", {"1": (20.0, 28.0)})
    rec = _rec("ml", "home", None, stake=64.0, cents=64) | {"bet_id": "kmk:X"}
    led = {"kmk:X": {"id": "kmk:X", "status": "expired", "track": "kalshi_maker", "price": -178, "home": "Missouri", "away": "Texas"}}
    r = P.score(rec, led)
    assert r["status"] == "graded" and r["result"] == "win" and r["track_name"] and r["profit"] == 36.0
    r2 = P.score({k: v for k, v in rec.items() if k != "game"}, led)
    assert r2["status"] == "check"


def test_total_at_other_number_from_points_final():
    assert P._result_at_point({"side": "under", "final": "23 pts"}, 37.5) == "win"
    assert P._result_at_point({"side": "over", "final": "40 pts"}, 37.5) == "win"
    assert P._result_at_point({"side": "home", "final": "23 pts"}, 3.5) is None
    assert P._result_at_point({"side": "away", "final": "10-13"}, 3.5) == "win"
