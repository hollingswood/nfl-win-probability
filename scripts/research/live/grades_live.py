"""Live 2026 check: does a better grade mean better closing-line value? Every graded offer the site showed."""
import json, glob, collections, math, sys
from pathlib import Path
import pandas as pd
ROOT = Path("/home/claude/nfl-win-probability"); sys.path.insert(0, str(ROOT / "src"))
from nflpred import bets as B, spread_bets as SB, totals as T
ORD = ["A+", "A", "B+", "B", "C+", "C", "D"]
def summary(rows, title):
    by = collections.defaultdict(list); res = collections.defaultdict(list)
    for g, c, u in rows:
        by[g].append(c); res[g].append(u)
    print(f"== {title}")
    for g in sorted(by, key=lambda x: ORD.index(x) if x in ORD else 9):
        xs = by[g]; n = len(xs); m = sum(xs) / n
        se = (sum((x - m) ** 2 for x in xs) / (n - 1)) ** .5 / n ** .5 if n > 1 else float("nan")
        u = [x for x in res[g] if x is not None]
        print(f"  {g:3} n {n:4d}  CLV {m:+.2%} ± {se:.2%}" + (f"   units/bet {sum(u)/len(u):+.3f}" if u else ""))
    return by
# NFL: every full-run snapshot of predictions; one observation per distinct offer (game, market, side, point, price)
p = json.load(open(ROOT / "output/predictions.json"))
G = pd.DataFrame(p["season_to_date"]["games"]); G["completed"] = G.home_score.notna()
gd = {}
for f in sorted(glob.glob(str(ROOT / "history/predictions_*.json"))):
    for g in json.load(open(f)).get("upcoming", []):
        gd.setdefault(g["game_id"], g.get("gameday"))
G["gameday"] = G.game_id.map(gd)
sr = SB.load_rules(); closes_sp = SB.closing_margins(ROOT / "history", sr)
dist = T.default_dist(); closes_t = T.closing_totals(ROOT / "history", dist)
seen = set(); ml, sp, tot = [], [], []
for f in sorted(glob.glob(str(ROOT / "history/predictions_*.json"))):
    for g in json.load(open(f)).get("upcoming", []):
        gid = g["game_id"]
        if gid not in set(G.game_id[G.completed]):
            continue
        for s, o in (g.get("grade_v2_sides") or {}).items():
            k = ("ml", gid, s, o.get("price"))
            if k in seen or not o.get("grade"): continue
            seen.add(k)
            b = B.grade({"game_id": gid, "side": s, "price": o["price"], "units": 1}, G)
            if b.get("clv") is not None: ml.append((o["grade"], b["clv"], b.get("profit_units")))
        best = (g.get("spread") or {}).get("best") if isinstance(g.get("spread"), dict) else None
        if best and best.get("grade") and best.get("point") is not None:
            k = ("sp", gid, best["side"], best["point"], best["price"])
            if k not in seen:
                seen.add(k)
                b = SB.grade({"game_id": gid, "side": best["side"], "point": best["point"], "price": best["price"], "units": 1}, G, sr, closes_sp)
                if b.get("clv") is not None: sp.append((best["grade"], b["clv"], b.get("profit_units")))
        for o in list((g.get("totals_grade_sides") or {}).values()):
            if not isinstance(o, dict) or not o.get("grade"): continue
            k = ("t", gid, o.get("side"), o.get("point"), o.get("price"))
            if k in seen: continue
            seen.add(k)
            b = T.grade({"game_id": gid, "side": o["side"], "point": o["point"], "price": o["price"], "units": 1}, G.rename(columns={}), dist, closes_t)
            if b.get("clv") is not None: tot.append((o["grade"], b["clv"], b.get("profit_units")))
out = {"nfl_ml": summary(ml, "NFL moneyline grade v2 (every graded price shown, 2026)"),
       "nfl_spread": summary(sp, "NFL spread grade v1"), "nfl_totals": summary(tot, "NFL totals grade")}
# College: every snapshot (one per event per 6 h), your books' best offer per market/side, graded vs Pinnacle then
from cfbpred import shop as SH
from cfbpred.tracks import snapshots, load, snap_time
r = SH.load_rules(); books = SH.books_of(r); files = snapshots(); cache = {}
from cfbpred import data as D
cfg = D.games([2026]); cfg = cfg[cfg.completed & cfg.margin.notna()]
done_ev = set()
rows = []; lastsnap = {}
for f in files:
    t = snap_time(f)
    for ev in load(f):
        k0 = ev["id"]
        if k0 in lastsnap and (t - lastsnap[k0]).total_seconds() < 6 * 3600: continue
        kick = pd.Timestamp(ev["commence_time"]).to_pydatetime()
        if t >= kick: continue
        lastsnap[k0] = t
        try:
            S = SH.sharp(ev); offs = SH.offers(ev, books, S)
        except Exception:
            continue
        for m, sides in (offs or {}).items():
            for s, o in (sides or {}).items():
                if not o or o.get("grade") is None: continue
                k = (k0, m, s, o.get("point"), o["price"])
                if k in done_ev: continue
                done_ev.add(k)
                b = {"event_id": k0, "kickoff_utc": ev["commence_time"].replace("Z", "+00:00"), "market": m, "side": s, "point": o.get("point"), "price": o["price"]}
                pr = SH.closing_probs(b, files, cache)
                if pr is None: continue
                rows.append((o["grade"], float(SH.DI.ev(*pr, o["price"])), None))
out["cfb"] = summary(rows, "College grade (your books vs Pinnacle, every snapshot every 6 h, 2026)")
