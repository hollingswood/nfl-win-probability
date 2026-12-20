"""College Football Playoff paper track (cfp_rules.json, v1 frozen 2026-12-20). Paper only, no alerts.

C1 quarterfinal: against the bye team · C2 first round: the home team · C3 any CFP game: the side the consensus spread
moved >= 2 points toward since our first saved snapshot. Bets at your books' best number then price in the first
college odds snapshot 10 min-4 h before kickoff; graded with shop.grade (orientation-safe) incl. CLV vs Pinnacle.
"""
from __future__ import annotations

import json
import math
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import data as D
from . import shop as SH
from .pipeline import team_matcher
from .tracks import HIST, load, snap_time, snapshots

ROOT = Path(__file__).resolve().parents[2]
RULES = ROOT / "cfp_rules.json"


def load_rules() -> dict:
    return json.loads(RULES.read_text())


def cfp_games(season: int) -> list[dict]:
    """CFBD postseason games of the playoff with their round and the bye teams."""
    G = [g for g in D._load(f"games_{season}_postseason.json.gz") if "playoff" in (g.get("notes") or "").lower()]
    out = []
    fr = {t for g in G if "first round" in (g.get("notes") or "").lower() for t in (g["homeTeam"], g["awayTeam"])}
    for g in G:
        n = (g.get("notes") or "").lower()
        rnd = ("first_round" if "first round" in n else "quarterfinal" if "quarterfinal" in n else
               "semifinal" if "semifinal" in n else "final" if "championship" in n else "other")
        bye = None
        if rnd == "quarterfinal" and fr:
            bye = [t for t in (g["homeTeam"], g["awayTeam"]) if t not in fr]
            bye = bye[0] if len(bye) == 1 else None
        out.append({"game_id": g["id"], "round": rnd, "home": g["homeTeam"], "away": g["awayTeam"], "bye_team": bye,
                    "start": g.get("startDate"), "completed": bool(g.get("completed"))})
    return out


def consensus_home_spread(ev: dict) -> float | None:
    pts = [o["point"] for bk in ev.get("bookmakers", []) for m in bk.get("markets", []) if m["key"] == "spreads"
           for o in m["outcomes"] if o["name"] == ev["home_team"] and o.get("point") is not None]
    return float(statistics.median(pts)) if pts else None


def best_spread(ev: dict, side_team: str, books: list[str]) -> dict | None:
    best = None
    for bk in ev.get("bookmakers", []):
        if bk.get("key") not in books:
            continue
        for m in bk.get("markets", []):
            if m["key"] != "spreads":
                continue
            for o in m["outcomes"]:
                if o["name"] == side_team and o.get("point") is not None:
                    if best is None or (o["point"], o["price"]) > (best["point"], best["price"]):
                        best = {"point": o["point"], "price": o["price"], "book": bk.get("title", bk["key"]), "book_key": bk["key"]}
    return best


def first_seen_spread(files: list[Path], ev_id: str) -> float | None:
    for f in files:                       # oldest first
        for ev in load(f):
            if ev.get("id") == ev_id:
                s = consensus_home_spread(ev)
                if s is not None:
                    return s
    return None


def record(ledger: list[dict], r: dict) -> dict:
    gr = [b for b in ledger if b.get("status") == "graded" and b.get("rules_version") == r["version"]]
    out = {}
    for rule in ["ALL"] + list(r["rules"]):
        g = [b for b in gr if rule == "ALL" or b.get("rule") == rule]
        w, l = sum(b["result"] == "win" for b in g), sum(b["result"] == "loss" for b in g)
        n = w + l
        z = (w - n * 0.5238) / math.sqrt(n * 0.5238 * 0.4762) if n else 0.0
        clv = [b["clv"] for b in g if "clv" in b]
        out[rule] = {"graded": len(g), "wins": w, "losses": l, "pushes": len(g) - n, "profit_units": round(sum(b["profit_units"] for b in g), 2),
                     "p_value": round(0.5 * math.erfc(z / math.sqrt(2)), 4) if n else 1.0,
                     "avg_clv": round(sum(clv) / len(clv), 4) if clv else None}
    a = out["ALL"]
    n = a["wins"] + a["losses"]
    checks = {"enough_bets": n >= r["validation"]["min_bets"], "cover_rate_significant": a["p_value"] < r["validation"]["cover_rate_p_below"]}
    return {**a, "by_rule": out, "checks": checks, "passed": all(checks.values()), "min_bets": r["validation"]["min_bets"]}


def process(now: datetime | None = None, books: list[str] | None = None) -> dict:
    r = load_rules()
    now = now or datetime.now(timezone.utc)
    path = HIST / r["ledger"]
    ledger = json.loads(path.read_text()) if path.exists() else []
    files = snapshots()
    ledger = SH.grade(ledger, files)
    season = now.year if now.month >= 7 else now.year - 1
    if books is None:
        books = SH.books_of({"books": "my_books"}) if hasattr(SH, "books_of") else ["draftkings", "fanduel", "espnbet"]
    games = [g for g in cfp_games(season) if not g["completed"]]
    new = []
    if games and files and now - snap_time(files[-1]) <= timedelta(hours=4):
        match = team_matcher(sorted({g["home"] for g in games} | {g["away"] for g in games}))
        by_pair = {}
        for g in games:
            by_pair[(g["home"], g["away"])] = (g, False)
            by_pair[(g["away"], g["home"])] = (g, True)
        have = {(b["game_id"], b["rule"]) for b in ledger}
        lo, hi = r["bet"]["window_hours_before_kickoff"]
        for ev in load(files[-1]):
            hit = by_pair.get((match(ev["home_team"]), match(ev["away_team"])))
            if not hit:
                continue
            g, flipped = hit
            ko = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
            hrs = (ko - now).total_seconds() / 3600
            if not (lo <= hrs <= hi):
                continue
            # CFBD team name -> the feed's team name for this event
            feed = {g["home"]: ev["away_team"] if flipped else ev["home_team"], g["away"]: ev["home_team"] if flipped else ev["away_team"]}
            picks = []
            if g["round"] == "first_round":
                picks.append(("C2_campus_home", feed[g["home"]], {}))
            if g["round"] == "quarterfinal" and g["bye_team"]:
                other = g["away"] if g["bye_team"] == g["home"] else g["home"]
                picks.append(("C1_bye_rust", feed[other], {"bye_team": g["bye_team"]}))
            s0, s1 = first_seen_spread(files, ev["id"]), consensus_home_spread(ev)
            if s0 is not None and s1 is not None and abs(s1 - s0) >= 2:
                toward = ev["home_team"] if s1 < s0 else ev["away_team"]
                picks.append(("C3_follow_move", toward, {"first_spread": s0, "bet_spread": s1}))
            for rule, team, extra in picks:
                if (g["game_id"], rule) in have:
                    continue
                best = best_spread(ev, team, books)
                if not best:
                    continue
                side = "home" if team == ev["home_team"] else "away"
                new.append({"id": f"cfp:{g['game_id']}:{rule}", "track": "cfb_cfp", "rule": rule, "rules_version": r["version"],
                            "game_id": g["game_id"], "event_id": ev["id"], "round": g["round"], "placed_at": now.isoformat(timespec="minutes"),
                            "season": season, "kickoff_utc": ko.isoformat(), "home": ev["home_team"], "away": ev["away_team"],
                            "team": team, "market": "spread", "side": side, "units": r["bet"]["units"], "status": "open", **best, **extra})
                have.add((g["game_id"], rule))
    ledger += new
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=1))
    return {"track": "cfb_cfp", "mode": "shadow", "rules_version": r["version"], "new": new,
            "upcoming": [{k: g[k] for k in ("round", "away", "home", "bye_team", "start")} for g in games],
            "open": [b for b in ledger if b.get("status") == "open"],
            "recent_graded": [b for b in ledger if b.get("status") == "graded"][-25:], "record": record(ledger, r)}
