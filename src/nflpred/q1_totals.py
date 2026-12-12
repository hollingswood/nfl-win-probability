"""NFL 1st-quarter totals paper tracks (2026-12-12, Tyler; research output/research/q1/q1_report.md).

  q1_over         (q1_over_rules.json)         1Q OVER at your books priced >= 2% better than the leave-one-out
                                               median no-vig of >= 3 other books at the SAME point (mostly FanDuel)
  q1_under_model  (q1_under_model_rules.json)  shadow: 1Q UNDER when the frozen model (q1_model.json) says EV >= 4%

Each game's totals_q1 board is fetched once per snapshot: Tue 14:10 UTC, the Friday 21:40 UTC / kick-24 h 'early'
window, kick-5 h and 45-105 min before kickoff (the close, used for CLV). One Odds API per-event call = 1 credit.
Raw responses: history/q1/q1_<UTC>.json.gz; per-game fetch state history/q1_state.json.
Graded from ESPN scoreboard line scores (period 1), nflverse play-by-play as fallback. Paper only, no alerts.
"""
from __future__ import annotations

import gzip
import json
import statistics
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import bets as ML

ROOT = Path(__file__).resolve().parents[2]
MARKET = "totals_q1"
TRACKS = {"q1_over": "q1_over_rules.json", "q1_under_model": "q1_under_model_rules.json"}
STATE = "q1_state.json"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates={}"
ESPN_ABBR = {"LAR": "LA", "WSH": "WAS"}


def load_rules(track: str) -> dict:
    return json.loads((ROOT / TRACKS[track]).read_text())


def _imp(a: float) -> float:
    return -a / (-a + 100) if a < 0 else 100 / (a + 100)


# ------------------------------------------------------------------------------------------------ model
class CountDist:
    """Key-number pmf over 0..80 (port of the research derivatives.KeyDist, kind 'count'): Normal(k; loc, sigma) *
    w(k), the location solved so the pmf MEAN equals the target; sigma = max(s0 + s1 (loc - ref), 1.5)."""

    def __init__(self, d: dict):
        self.s0, self.s1, self.ref = float(d["s0"]), float(d["s1"]), float(d["ref"])
        self.w = np.asarray(d["w"], float)
        self.K = np.arange(0, 81)
        loc = np.round(np.arange(0.0, 60.0001, 0.02), 3)
        sig = np.maximum(self.s0 + self.s1 * (loc - self.ref), 1.5)
        P = np.exp(-0.5 * ((self.K[None, :] - loc[:, None]) / sig[:, None]) ** 2) * self.w[None, :]
        P /= P.sum(1, keepdims=True)
        mean = P @ self.K
        o = np.argsort(mean)
        self.P, self.cdf, self.mean = P[o], np.cumsum(P[o], 1), mean[o]

    def _row(self, mean: float) -> int:
        return int(np.clip(np.searchsorted(self.mean, mean), 0, len(self.mean) - 1))

    def p_gt_eq(self, mean: float, x: float) -> tuple[float, float]:
        i = self._row(mean)
        j = int(np.floor(x + 1e-9))
        cdf = 0.0 if j < 0 else 1.0 if j > 80 else float(self.cdf[i, j])
        pe = float(self.P[i, int(round(x))]) if abs(x - round(x)) < 1e-9 and 0 <= round(x) <= 80 else 0.0
        return 1 - cdf, pe

    def implied_mean(self, x: float, q_over: float) -> float:
        j = int(np.floor(x + 1e-9))
        gt = 1 - self.cdf[:, min(max(j, 0), 80)]
        eq = self.P[:, int(round(x))] if abs(x - round(x)) < 1e-9 else np.zeros(len(self.mean))
        q = np.maximum.accumulate(gt / np.maximum(1 - eq, 1e-12))
        return float(np.interp(q_over, q, self.mean))


_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        m = json.loads((ROOT / "q1_model.json").read_text())
        _MODEL = (np.asarray(m["coef_p1"], float), CountDist(m["dist_p1q"]))
    return _MODEL


def model_mean(T: float, S: float) -> float:
    b, _ = model()
    return float(b[0] + b[1] * T + b[2] * abs(S))


def side_ev(side: str, price: float, point: float, mean: float) -> float:
    """EV of a 1Q over/under at `price` when the 1Q total has this mean (push refunds)."""
    _, d = model()
    gt, eq = d.p_gt_eq(mean, point)
    p = gt if side == "over" else 1 - gt - eq
    return p * ML.decimal(price) + eq - 1


# ------------------------------------------------------------------------------------------------ windows
def snapshot_kind(now: datetime, kick: datetime, done: set) -> str | None:
    """Which not-yet-taken snapshot (tue / early / sunam / close) is due for a game kicking off at `kick`."""
    left = (kick - now).total_seconds()
    if left <= 0:
        return None
    if "close" not in done and 45 * 60 <= left <= 105 * 60:
        return "close"
    if "sunam" not in done and abs(left - 5 * 3600) <= 35 * 60:
        return "sunam"
    if kick.weekday() == 6:     # Sunday (UTC): Friday 21:40 UTC
        early = (kick - timedelta(days=2)).replace(hour=21, minute=40, second=0, microsecond=0)
    else:
        early = kick - timedelta(hours=24)
    if "early" not in done and abs((now - early).total_seconds()) <= 50 * 60:
        return "early"
    if "tue" not in done and now.weekday() == 1 and left <= 7 * 86400:
        tue = now.replace(hour=14, minute=10, second=0, microsecond=0)
        if abs((now - tue).total_seconds()) <= 50 * 60:
            return "tue"
    return None


# ------------------------------------------------------------------------------------------------ quotes
def parse(resp: dict) -> list[dict]:
    """Odds API event response -> two-way 1Q total quotes {book, title, point, over, under, q_over}."""
    out = {}
    for bk in (resp or {}).get("bookmakers", []):
        for m in bk.get("markets", []):
            if m.get("key") != MARKET:
                continue
            for o in m.get("outcomes", []):
                name, pt, px = o.get("name"), o.get("point"), o.get("price")
                if name not in ("Over", "Under") or pt is None or px is None:
                    continue
                q = out.setdefault((bk.get("key"), float(pt)), {"book": bk.get("key"), "title": bk.get("title", bk.get("key")),
                                                                "point": float(pt)})
                q["over" if name == "Over" else "under"] = int(px) if float(px).is_integer() else float(px)
    quotes = []
    for q in out.values():
        o, u = q.get("over"), q.get("under")
        if o is None or u is None or not (-300 <= o <= 250 and -300 <= u <= 250 and abs(o) >= 100 and abs(u) >= 100):
            continue
        if not 3 <= q["point"] <= 20:
            continue
        ovr = _imp(o) + _imp(u)
        if not 1.0 < ovr < 1.15:
            continue
        q["q_over"] = _imp(o) / ovr
        quotes.append(q)
    return quotes


def fg_line(g: dict) -> tuple[float | None, float]:
    lo = (g.get("context") or {}).get("live_odds") or {}
    t = lo.get("totals") or {}
    T = t.get("sharp_total") or t.get("consensus_total")
    ss = lo.get("sharp_spreads") or []
    try:
        S = float(statistics.median(float(x[0]) for x in ss)) if ss else float(lo.get("consensus_home_margin") or 0)
    except (TypeError, ValueError):
        S = 0.0
    return (float(T) if T else None), S


def over_candidates(quotes, allowed, r) -> list[dict]:
    q = r["qualify"]
    out = []
    for x in quotes:
        if allowed is not None and x["book"] not in allowed:
            continue
        others = [y["q_over"] for y in quotes if y is not x and y["point"] == x["point"]]
        if len(others) < q["min_other_books_same_point"]:
            continue
        p = statistics.median(others)
        out.append(dict(x, side="over", price=x["over"], p_fair=round(p, 4), n_other=len(others),
                        ev=p * ML.decimal(x["over"]) - 1))
    return out


def under_candidates(quotes, allowed, g) -> list[dict]:
    T, S = fg_line(g)
    if T is None:
        return []
    mu = model_mean(T, S)
    return [dict(x, side="under", price=x["under"], model_mean=round(mu, 2), fg_total=T, fg_spread=S,
                 ev=side_ev("under", x["under"], x["point"], mu))
            for x in quotes if allowed is None or x["book"] in allowed]


def make_bet(track, r, g, c, now, kind, eid) -> dict:
    side = c["side"]
    b = {"id": f"{g['game_id']}:{track}", "track": track, "rules_version": r["version"],
         "placed_at": now.isoformat(timespec="minutes"), "snapshot": kind, "game_id": g["game_id"],
         "season": g.get("season"), "week": g.get("week"), "gameday": g.get("gameday"),
         "kickoff_utc": g.get("kickoff_utc"), "event_id": eid, "market": MARKET, "side": side, "point": c["point"],
         "price": c["price"], "book": c["title"], "book_key": c["book"], "edge": round(c["ev"], 4),
         "team": f"1Q {side.title()} {c['point']:g}", "opponent": f"{g['away_team']}@{g['home_team']}",
         "home_team": g["home_team"], "away_team": g["away_team"], "units": r["sizing"]["units"], "status": "open"}
    for k in ("p_fair", "n_other", "model_mean", "fg_total", "fg_spread"):
        if k in c:
            b[k] = c[k]
    return b


# ------------------------------------------------------------------------------------------------ grading
def espn_q1(day: str, fetch_json=None) -> dict:
    """{(away, home): (away_q1, home_q1)} for games on an ESPN scoreboard date (YYYY-MM-DD) whose 1st quarter is over."""
    def _get(url):
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "nflpred"}), timeout=20) as f:
            return json.loads(f.read())
    data = (fetch_json or _get)(ESPN.format(day.replace("-", "")))
    out = {}
    for e in data.get("events", []):
        comp = (e.get("competitions") or [{}])[0]
        st = (comp.get("status") or e.get("status") or {})
        if not (st.get("type", {}).get("completed") or int(st.get("period") or 0) >= 2):
            continue
        sc = {}
        for c in comp.get("competitors", []):
            ls = [x for x in c.get("linescores", []) if int(x.get("period", 0)) == 1]
            if not ls:
                break
            ab = c.get("team", {}).get("abbreviation", "")
            sc[c.get("homeAway")] = (ESPN_ABBR.get(ab, ab), int(float(ls[0].get("value", 0))))
        if "home" in sc and "away" in sc:
            out[(sc["away"][0], sc["home"][0])] = (sc["away"][1], sc["home"][1])
    return out


def pbp_q1(game_id: str) -> int | None:
    try:
        import pandas as pd
        season = int(game_id[:4])
        p = ROOT / "data" / "raw" / f"pbp_{season}.parquet"
        if not p.exists():
            return None
        x = pd.read_parquet(p, columns=["game_id", "qtr", "total_home_score", "total_away_score"])
        x = x[x.game_id == game_id]
        if x.empty or x.qtr.max() < 2:
            return None
        q = x[x.qtr == 1]
        return int(q.total_home_score.max() + q.total_away_score.max())
    except Exception:
        return None


def close_mean(bet: dict, snaps: list[dict]) -> tuple[float | None, str | None]:
    """Median implied 1Q mean over every quote in the game's close snapshot."""
    cl = [s for s in snaps if s.get("game_id") == bet["game_id"] and s.get("kind") == "close"]
    if not cl:
        return None, None
    s = max(cl, key=lambda s: s.get("fetched_at", ""))
    _, d = model()
    ms = [d.implied_mean(q["point"], q["q_over"]) for q in parse(s.get("response"))]
    if not ms:
        return None, f"no quotes at the close ({s.get('fetched_at')})"
    return float(statistics.median(ms)), f"median implied 1Q mean of {len(ms)} quotes at {s.get('fetched_at')}"


def grade(bet: dict, q1_pts: int, snaps: list[dict]) -> dict:
    pt, side = bet["point"], bet["side"]
    res = "push" if q1_pts == pt else "win" if (q1_pts > pt if side == "over" else q1_pts < pt) else "loss"
    d = ML.decimal(bet["price"])
    out = dict(bet, status="graded", result=res, final=f"{q1_pts} 1Q pts", q1_points=q1_pts)
    out["profit_units"] = round(bet["units"] * (d - 1), 3) if res == "win" else (0.0 if res == "push" else -bet["units"])
    m, src = close_mean(bet, snaps)
    if m is not None:
        out["close_mean"] = round(m, 3)
        out["clv"] = round(side_ev(side, bet["price"], pt, m), 4)
    out["clv_source"] = src or "no close snapshot"
    return out


def load_snapshots(history_dir: Path) -> list[dict]:
    out = []
    for f in sorted((history_dir / "q1").glob("q1_*.json.gz")):
        try:
            out += json.loads(gzip.open(f, "rt").read())
        except Exception:
            continue
    return out


def grade_open(ledger: list[dict], history_dir: Path, now: datetime, espn=espn_q1) -> list[dict]:
    open_ = {b["id"] for b in ledger if b.get("status") == "open" and b.get("kickoff_utc")
             and datetime.fromisoformat(b["kickoff_utc"]) + timedelta(hours=1) < now}
    if not open_:
        return ledger
    snaps, boards = load_snapshots(history_dir), {}
    et = timezone(timedelta(hours=-5))      # ESPN scoreboard dates are US (Eastern) days
    out = []
    for b in ledger:
        if b.get("id") not in open_:
            out.append(b)
            continue
        day = datetime.fromisoformat(b["kickoff_utc"]).astimezone(et).date().isoformat()
        if day not in boards:
            try:
                boards[day] = espn(day)
            except Exception as e:
                print("q1: ESPN scoreboard failed:", e)
                boards[day] = {}
        sc = boards[day].get((b["away_team"], b["home_team"]))
        pts = sum(sc) if sc else pbp_q1(b["game_id"])
        out.append(grade(b, pts, snaps) if pts is not None else b)
    return out


# ------------------------------------------------------------------------------------------------ process
def process(pred: dict, history_dir: Path, now: datetime | None = None, fetch=None, allowed: set | None | bool = False,
            espn=espn_q1) -> dict:
    """One run (full or hourly watch). fetch(event_id, markets=...) -> response; None = offline (no API calls).
    Returns {'q1_over_bets': ..., 'q1_under_model_bets': ...}."""
    from . import odds as O
    now = now or datetime.now(timezone.utc)
    allowed = O.load_allowed_books() if allowed is False else allowed
    if fetch is not None:
        try:   # low priority like the futures snapshots: paused when the Odds API month is tight
            from . import odds_budget
            if not odds_budget.allow("futures", history_dir, now):
                print("q1: Odds API budget tight, 1Q snapshots paused")
                fetch = None
        except Exception:
            pass
    rules = {t: load_rules(t) for t in TRACKS}
    ledgers = {}
    for t, r in rules.items():
        p = history_dir / r["ledger"]
        ledgers[t] = json.loads(p.read_text()) if p.exists() else []
        ledgers[t] = grade_open(ledgers[t], history_dir, now, espn)
    spath = history_dir / STATE
    state = json.loads(spath.read_text()) if spath.exists() else {}
    taken = state.setdefault("snapshots", {})
    have = {t: {b["game_id"] for b in L if b.get("status") != "void"} for t, L in ledgers.items()}
    entries, new, calls = [], {t: [] for t in TRACKS}, 0
    for g in pred.get("upcoming", []):
        eid = ((g.get("context") or {}).get("live_odds") or {}).get("event_id")
        try:
            kick = datetime.fromisoformat(g["kickoff_utc"])
        except (KeyError, TypeError, ValueError):
            continue
        done = set(taken.get(g["game_id"], {}))
        kind = snapshot_kind(now, kick, done)
        g["q1"] = {"snapshots": sorted(done), "bets": []}
        if not eid or fetch is None or not kind:
            continue
        try:
            resp = fetch(eid, markets=MARKET)
            calls += 1
        except Exception as e:
            print(f"q1: {g['game_id']} fetch failed ({e})")
            continue
        taken.setdefault(g["game_id"], {})[kind] = now.isoformat(timespec="minutes")
        entries.append({"event_id": eid, "game_id": g["game_id"], "kind": kind, "fetched_at": now.isoformat(timespec="seconds"),
                        "commence_time": g.get("kickoff_utc"), "response": resp})
        quotes = parse(resp)
        for t, cands in (("q1_over", over_candidates(quotes, allowed, rules["q1_over"])),
                         ("q1_under_model", under_candidates(quotes, allowed, g))):
            q = rules[t]["qualify"]
            if g["game_id"] in have[t]:
                continue
            ok = [c for c in cands if q["min_ev"] <= c["ev"] < q["max_ev"]]
            if ok:
                c = max(ok, key=lambda c: c["ev"])
                new[t].append(make_bet(t, rules[t], g, c, now, kind, eid))
                have[t].add(g["game_id"])
    if entries:
        d = history_dir / "q1"
        d.mkdir(parents=True, exist_ok=True)
        with gzip.open(d / f"q1_{now.strftime('%Y-%m-%dT%H%M')}.json.gz", "wt") as f:
            f.write(json.dumps(entries))
        O._write_credits(history_dir)
    # keep 21 days of fetch state
    cut = (now - timedelta(days=21)).isoformat()
    state["snapshots"] = {k: v for k, v in taken.items() if max(v.values(), default="") >= cut}
    spath.write_text(json.dumps(state, indent=1))
    out = {}
    for t, r in rules.items():
        L = ledgers[t] + new[t]
        (history_dir / r["ledger"]).write_text(json.dumps(L, indent=2))
        rec = ML.record(L, r)
        out[f"{t}_bets"] = {"track": t, "mode": "shadow", "rules_version": r["version"], "by_grade": [], "new": new[t],
                            "open": [b for b in L if b.get("status") == "open"],
                            "recent_graded": [b for b in L if b.get("status") == "graded"][-20:], "record": rec,
                            "api_calls": calls}
        for g in pred.get("upcoming", []):
            if "q1" in g:
                g["q1"]["bets"] += [f"{b['team']} {b['price']:+d} {b['book']} ({t})" for b in L
                                    if b["game_id"] == g["game_id"] and b.get("status") != "void"]
    return out
