"""Pre-registered NFL postseason tests (output/research/postseason/prereg.json). Stage: dev | holdout.
ATS at the nflverse closing spread (spread_line = expected home margin), -110, pushes dropped."""
import json, math, os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "output" / "research" / "postseason"
STAGE = sys.argv[1]
YEARS = range(2012, 2020) if STAGE == "dev" else range(2020, 2026)
if STAGE == "holdout":
    assert os.environ.get("POST_HOLDOUT") == "RUN_ONCE" and not (OUT / "nfl_holdout.json").exists(), "holdout runs once"

g = pd.read_parquet(ROOT / "data" / "raw" / "games.parquet")
g = g[g.season.isin(YEARS) & g.result.notna() & g.spread_line.notna()].copy()
st = pd.read_parquet(OUT / "nfl_stakes.parquet")
d = st.merge(g[["game_id", "result", "spread_line", "game_type"]], on="game_id")
d["home_ats"] = d.result - d.spread_line


def tally(sides):
    """sides: list of (ats_margin_for_bet_side) -> record."""
    x = np.array([v for v in sides if v != 0])
    n, w = len(x), int((x > 0).sum())
    if n == 0:
        return {"n": 0}
    p = 0.5 * math.erfc(((w - n * 0.5238) / math.sqrt(n * 0.5238 * 0.4762)) / math.sqrt(2))
    return {"n": n, "w": w, "l": n - w, "cover": round(w / n, 4), "roi": round((w * 100 / 110 - (n - w)) / n, 4), "p_one_sided": round(p, 4),
            "pushes": int(sum(1 for v in sides if v == 0))}


res = {"stage": STAGE, "years": f"{YEARS.start}-{YEARS.stop - 1}", "games_with_stakes": int(len(d))}
mot = lambda r, s: r[f"{s}_leverage"] + r[f"{s}_seed_leverage"]
n1, n2, n3 = [], [], []
for r in d.to_dict("records"):
    sgn = {"home": 1, "away": -1}
    for s, o in (("home", "away"), ("away", "home")):
        if mot(r, s) >= 0.20 and mot(r, o) <= 0.02:
            n1.append(sgn[s] * r["home_ats"])
        if r["final_week"] and r[f"{s}_clinched"] and r[f"{s}_seed_locked"] and not r[f"{o}_seed_locked"]:
            n2.append(sgn[o] * r["home_ats"])
        if r[f"{o}_eliminated"] and 0.05 < r[f"{s}_p_playoffs"] < 0.95:
            n3.append(sgn[s] * r["home_ats"])
res["N1_motivation_mismatch"] = tally(n1)
res["N2_locked_seed_fade"] = tally(n2)
res["N3_eliminated_vs_alive"] = tally(n3)
# N4: divisional round, team off the bye (>= 5 more rest days)
pg = g[g.game_type == "DIV"].copy()
pg["ats"] = pg.result - pg.spread_line
n4 = [(1 if rr.home_rest - rr.away_rest >= 5 else -1) * rr.ats for rr in pg.itertuples() if abs(rr.home_rest - rr.away_rest) >= 5]
res["N4_playoff_bye_rest"] = tally(n4)
# descriptive extras (not tested): division leverage and the market's own adjustment
res["extra_mean_line_shift_locked_final_week"] = None
(OUT / f"nfl_{STAGE}.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
