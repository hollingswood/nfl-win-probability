"""Pre-registered bowl + CFP tests (output/research/postseason/prereg.json). Stage: dev | holdout | cfp.
CFBD spread = HOME line (+ = home underdog): home ATS margin = margin + spread. -110, pushes dropped."""
import gzip, json, math, os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from cfbpred import data as D
OUT = ROOT / "output" / "research" / "postseason"
STAGE = sys.argv[1]
if STAGE == "holdout":
    assert os.environ.get("POST_HOLDOUT") == "RUN_ONCE" and not (OUT / "cfb_holdout.json").exists(), "holdout runs once"
P5 = {"ACC", "Big Ten", "Big 12", "Pac-12", "SEC"}


def load(years):
    rows = []
    for y in years:
        G = [g for g in json.load(gzip.open(D.RAW / f"games_{y}_postseason.json.gz"))
             if g.get("homeClassification") == "fbs" and g.get("awayClassification") == "fbs"]
        G.sort(key=lambda g: g.get("startDate") or "")
        # CFP games: notes say so (12-team era); in the 4-team era (notes often blank) the final is the last FBS
        # postseason game and the semifinals are each finalist's previous postseason game
        cfp_ids = {g["id"] for g in G if "playoff" in (g.get("notes") or "").lower() or g.get("playoff")}
        if y < 2024 and G:
            fin = G[-1]
            cfp_ids.add(fin["id"])
            for t in (fin["homeTeam"], fin["awayTeam"]):
                prev = [g for g in G[:-1] if t in (g["homeTeam"], g["awayTeam"])]
                if prev:
                    cfp_ids.add(prev[-1]["id"])
        for g in G:
            notes = g.get("notes") or ""
            cfp = g["id"] in cfp_ids
            p4 = lambda c, t: (c in P5 and not (c == "Pac-12" and y >= 2024)) or t == "Notre Dame"
            rows.append({"game_id": g["id"], "season": y, "notes": notes, "cfp": cfp, "home": g["homeTeam"], "away": g["awayTeam"],
                         "neutral": bool(g.get("neutralSite")), "home_pts": g.get("homePoints"), "away_pts": g.get("awayPoints"),
                         "home_elo": g.get("homePregameElo"), "away_elo": g.get("awayPregameElo"),
                         "home_p4": p4(g.get("homeConference"), g["homeTeam"]), "away_p4": p4(g.get("awayConference"), g["awayTeam"]),
                         "start": g.get("startDate")})
    df = pd.DataFrame(rows)
    L = D.lines(years, prefer=D.PREFERRED_PROVIDERS)
    df = df.merge(L, on="game_id", how="left")
    df = df[df.home_pts.notna() & df.spread_close.notna()].copy()
    df["margin"] = df.home_pts - df.away_pts
    df["home_ats"] = df.margin + df.spread_close
    return df


def tally(x):
    x = np.array([v for v in x if v == v and v != 0])
    n, w = len(x), int((x > 0).sum())
    if not n:
        return {"n": 0}
    p = 0.5 * math.erfc(((w - n * 0.5238) / math.sqrt(n * 0.5238 * 0.4762)) / math.sqrt(2))
    return {"n": n, "w": w, "cover": round(w / n, 4), "roi": round((w * 100 / 110 - (n - w)) / n, 4), "p_one_sided": round(p, 4)}


def run(df):
    b = df[~df.cfp]
    out = {"bowls": int(len(b))}
    mv = b.spread_close - b.spread_open          # negative = moved toward home
    big = b[mv.abs() >= 3]
    toward = np.where((big.spread_close - big.spread_open) < 0, 1, -1) * big.home_ats
    out["B1_bowl_line_move"] = tally(toward)
    out["B1r_bowl_line_move_fade"] = tally(-toward)
    out["n_with_opener"] = int(b.spread_open.notna().sum())
    mix = b[b.home_p4 != b.away_p4]
    out["B2_g5_vs_p4"] = tally(np.where(~mix.home_p4, 1, -1) * mix.home_ats)
    t = b[b.total_close.notna()]
    out["B3_bowl_unders"] = tally((t.total_close - (t.home_pts + t.away_pts)).values)
    e = b[b.home_elo.notna() & b.away_elo.notna()].copy()
    e["elo_margin"] = (e.home_elo - e.away_elo) / 25 + np.where(e.neutral, 0, 2.5)
    e["edge"] = e.elo_margin - (-e.spread_close)
    z = e[e.edge.abs() >= 4]
    out["B4_bowl_rating_edge"] = tally(np.sign(z.edge) * z.home_ats)
    return out


if STAGE in ("dev", "holdout"):
    years = range(2014, 2020) if STAGE == "dev" else range(2020, 2026)
    res = {"stage": STAGE, "years": f"{years.start}-{years.stop - 1}", **run(load(years))}
else:   # CFP descriptive (paper-track rules cannot be validated on ~50 games)
    df = load(range(2014, 2026))
    c = df[df.cfp].copy()
    c = c.sort_values("start")
    last = c.groupby("season").start.transform("max")
    c["round"] = np.where(c.start == last, "final",
                 np.where(c.notes.str.contains("First Round", case=False), "first_round",
                 np.where(c.notes.str.contains("Quarterfinal", case=False), "quarterfinal", "semifinal")))
    res = {"stage": "cfp_descriptive", "games": int(len(c)), "by_round": c["round"].value_counts().to_dict(),
           "fav_cover_rate": tally(np.where(c.spread_close < 0, 1, -1) * c.home_ats),
           "first_round_home_ats": tally(c[c["round"] == "first_round"].home_ats),
           "games_list": c[["season", "round", "away", "home", "spread_open", "spread_close", "away_pts", "home_pts"]].to_dict("records")}
(OUT / f"cfb_{STAGE}.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: v for k, v in res.items() if k != "games_list"}, indent=1, default=str))
