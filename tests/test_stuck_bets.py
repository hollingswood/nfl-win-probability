import json
from datetime import datetime, timezone

from nflpred import stuck_bets as S

U = timezone.utc
NOW = datetime(2026, 12, 18, 18, tzinfo=U)


def _hist(tmp_path):
    (tmp_path / "cfb").mkdir()
    # the two failures this watchdog exists for: a college shop over and a filled Kalshi order on flipped bowls
    (tmp_path / "cfb" / "paper_bets_cfb_shop.json").write_text(json.dumps([
        {"id": "a", "status": "open", "home": "Buffalo Bulls", "away": "North Texas Mean Green", "team": "Over 56.5",
         "kickoff_utc": "2026-12-16T02:00:00+00:00"},
        {"id": "b", "status": "graded", "kickoff_utc": "2026-12-10T02:00:00+00:00"},
        {"id": "c", "status": "open", "kickoff_utc": "2026-12-18T01:00:00+00:00"}]))          # 17 h: not yet
    (tmp_path / "paper_bets_kalshi_maker.json").write_text(json.dumps([
        {"id": "k", "status": "filled", "sport": "cfb", "team": "Fresno State", "kickoff_utc": "2026-12-17T00:30:00+00:00"},
        {"id": "k2", "status": "expired", "kickoff_utc": "2026-12-01T00:30:00+00:00"}]))
    # NFL ledgers that only carry the game day; futures have no game time and are never flagged
    (tmp_path / "paper_bets.json").write_text(json.dumps([
        {"id": "n1", "status": "open", "team": "BUF", "gameday": "2026-12-14"},
        {"id": "n2", "status": "open", "team": "SEA", "gameday": "2026-12-19"}]))
    (tmp_path / "paper_bets_futures_shop.json").write_text(json.dumps([{"id": "f", "status": "open"}]))


def test_flags_every_bet_still_open_a_day_after_its_game(tmp_path):
    _hist(tmp_path)
    placed = [{"status": "open", "bet_id": "x", "pick": "Iowa ML", "book": "Robinhood",
               "game": {"kickoff_utc": "2026-12-15T17:00+00:00"}},
              {"status": "graded", "pick": "old", "game": {"kickoff_utc": "2026-12-01T17:00+00:00"}}]
    ids = {s["id"] for s in S.scan(tmp_path, NOW, placed)}
    assert ids == {"a", "k", "n1", "x"}


def test_alerts_once_per_bet_and_writes_the_banner_file(tmp_path, monkeypatch):
    _hist(tmp_path)
    monkeypatch.setattr(S, "HIST", tmp_path)
    monkeypatch.setattr(S, "_placed_scored", lambda: [])
    sent = []
    S.main(NOW, send=lambda *a, **k: sent.append(a))
    S.main(NOW, send=lambda *a, **k: sent.append(a))
    assert len(sent) == 1 and "3 bet(s)" in sent[0][1]
    assert {s["id"] for s in json.loads((tmp_path / "stuck_bets.json").read_text())["stuck"]} == {"a", "k", "n1"}
