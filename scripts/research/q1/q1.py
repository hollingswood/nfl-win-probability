"""NFL FIRST-QUARTER totals research (2026-12-11, Tyler: "can we make 1Q unders profitable?").

Stages (outputs in output/research/q1/):
  python scripts/research/q1/q1.py fit      # results-only: 1Q points vs the closing full-game line, 2012-2022 fit,
                                            #   2023 check, season drift 2012-2026, key-number pmf, style screen
  python scripts/research/q1/q1.py live     # prices the newest history/q1/probe_live_*.json.gz with the fit
                                            #   (a look at this week's market, NOT a test)
Market tests (need 1Q lines) are pre-registered separately in q1_prereg.json before any line data is read.

Same protocol as the 1H/derivatives study (scripts/research/derivatives.py, whose helpers are imported unchanged):
fit 2012-2022, dev 2023, holdout 2024-2025, 2026 live. Blind vault seasons (2002-2011) are never loaded.
1Q points = scores at the end of the last 1st-quarter play (max total_*_score over qtr == 1).
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "research")]
import derivatives as D  # noqa: E402

OUT = ROOT / "output" / "research" / "q1"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "q1_games.parquet"
FIT, DEV, HOLD = range(2012, 2023), (2023,), (2024, 2025)


def games() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    g = pd.read_parquet(ROOT / "data" / "raw" / "games.parquet")
    g = g[(g.season >= 2012) & (g.season <= 2026)].copy()
    rows = []
    for s in range(2012, 2027):
        x = pd.read_parquet(ROOT / "data" / "raw" / f"pbp_{s}.parquet",
                            columns=["game_id", "qtr", "total_home_score", "total_away_score", "posteam", "home_team",
                                     "play_type", "epa", "drive", "fixed_drive_result", "game_seconds_remaining"])
        q = x[x.qtr == 1]
        a = q.groupby("game_id")[["total_home_score", "total_away_score"]].max()
        a.columns = ["q1h", "q1a"]
        plays = q[q.play_type.isin(["pass", "run"])]
        a["q1_plays"] = plays.groupby("game_id").size()
        # first 15 offensive plays of each team (scripted) EPA, and opening-drive points
        off = x[x.play_type.isin(["pass", "run"]) & x.posteam.notna()].copy()
        off["n"] = off.groupby(["game_id", "posteam"]).cumcount()
        sc = off[off.n < 15].groupby(["game_id", "posteam"]).epa.mean().rename("script_epa").reset_index()
        hm = x.groupby("game_id").home_team.first()
        sc["is_home"] = sc.posteam.values == hm.reindex(sc.game_id).values
        p = sc.pivot_table(index="game_id", columns="is_home", values="script_epa")
        a["script_h"], a["script_a"] = p.get(True), p.get(False)
        rows.append(a)
    q = pd.concat(rows)
    g = g.merge(q, left_on="game_id", right_index=True, how="inner")
    g = g[g.home_score.notna() & g.spread_line.notna() & g.total_line.notna()].copy()
    g["S"], g["T"] = g.spread_line.astype(float), g.total_line.astype(float)
    g["p1"] = (g.q1h + g.q1a).astype(int)
    g["gameday"] = pd.to_datetime(g.gameday)
    g = g.sort_values(["gameday", "gametime", "game_id"]).reset_index(drop=True)
    g.to_parquet(CACHE)
    return g


def mean_model(tr):
    b, se, r = D.ols([tr["T"].values, np.abs(tr.S.values)], tr.p1.values)
    return b, se, r


def mu_of(b, S, T):
    return b[0] + b[1] * np.asarray(T, float) + b[2] * np.abs(np.asarray(S, float))


def style_features(g: pd.DataFrame, b) -> pd.DataFrame:
    """Walk-forward team features from each team's previous 16 games (strictly earlier gamedays)."""
    g = g.copy()
    g["mu"] = mu_of(b, g.S, g["T"])
    # team-game long table
    th = pd.DataFrame({"gid": g.game_id, "day": g.gameday, "team": g.home_team, "opp": g.away_team,
                       "for": g.q1h, "agst": g.q1a, "share_mu": g.mu / 2, "plays": g.q1_plays / 2, "script": g.script_h})
    ta = pd.DataFrame({"gid": g.game_id, "day": g.gameday, "team": g.away_team, "opp": g.home_team,
                       "for": g.q1a, "agst": g.q1h, "share_mu": g.mu / 2, "plays": g.q1_plays / 2, "script": g.script_a})
    t = pd.concat([th, ta]).sort_values(["team", "day", "gid"]).reset_index(drop=True)
    t["res_for"], t["res_agst"] = t["for"] - t.share_mu, t.agst - t.share_mu
    feats = ["res_for", "res_agst", "plays", "script"]
    for f in feats:
        # shift(1): only games before this one (same team never plays twice on one day)
        t[f"pre_{f}"] = t.groupby("team")[f].transform(lambda s: s.shift(1).rolling(16, min_periods=8).mean())
    keep = t.set_index(["gid", "team"])[[f"pre_{f}" for f in feats]]
    for side, col in (("h", "home_team"), ("a", "away_team")):
        k = keep.reindex(pd.MultiIndex.from_arrays([g.game_id, g[col]])).reset_index(drop=True)
        k.columns = [f"{c}_{side}" for c in k.columns]
        g = pd.concat([g.reset_index(drop=True), k], axis=1)
    g["f_off"] = g.pre_res_for_h + g.pre_res_for_a          # both offenses' prior 1Q over-scoring
    g["f_def"] = g.pre_res_agst_h + g.pre_res_agst_a        # both defenses' prior 1Q over-allowing
    g["f_pace"] = g.pre_plays_h + g.pre_plays_a
    g["f_script"] = g.pre_script_h + g.pre_script_a
    g["f_dome"] = g.roof.isin(["dome", "closed"]).astype(float)
    g["f_wind"] = np.where(g.roof.isin(["dome", "closed"]), 0.0, g.wind.fillna(g.wind.median()))
    g["f_cold"] = np.where(g.roof.isin(["dome", "closed"]), 0.0, (g.temp.fillna(60) < 35).astype(float))
    g["f_div"] = g.div_game.astype(float)
    g["f_prime"] = g.gametime.fillna("13:00").str[:2].astype(int).ge(19).astype(float)
    g["f_wk1"] = (g.week == 1).astype(float)
    return g


STYLE = ["f_off", "f_def", "f_pace", "f_script", "f_dome", "f_wind", "f_cold", "f_div", "f_prime", "f_wk1"]


def fit_stage():
    g = games()
    tr = g[g.season.isin(FIT)]
    b, se, r = mean_model(tr)
    out = {"n_fit": len(tr), "coef_p1": b.tolist(), "se_p1": se.tolist()}
    mu = mu_of(b, tr.S, tr["T"])
    g2, _, _ = D.ols([mu - 9], np.abs(r) * math.sqrt(math.pi / 2))
    dist = D.fit_keydist("count", mu, tr.p1.values, None, g2[0], g2[1], 9.0)
    out["dist_p1q"] = dist.to_dict()
    # season drift: actual minus fitted mean, and share of the full-game total
    g["mu"] = mu_of(b, g.S, g["T"])
    out["by_season"] = {int(s): {"n": int(len(z)), "mean_p1": round(float(z.p1.mean()), 2),
                                 "resid": round(float((z.p1 - z.mu).mean()), 2),
                                 "se": round(float((z.p1 - z.mu).std() / math.sqrt(len(z))), 2),
                                 "share_of_T": round(float(z.p1.sum() / z["T"].sum()), 4),
                                 "fg_resid": round(float((z.home_score + z.away_score - z["T"]).mean()), 2),
                                 "zero_rate": round(float((z.p1 == 0).mean()), 3)}
                        for s, z in g.groupby("season")}
    out["freq_fit"] = {int(k): round(float((tr.p1 == k).mean()), 4) for k in range(0, 22)}
    # calibration of P(under x.5) at common lines, fit years and 2023
    cal = {}
    for yrs, name in ((FIT, "fit"), (DEV, "2023"), (HOLD, "2024-25"), ((2026,), "2026")):
        z = g[g.season.isin(yrs)]
        m = mu_of(b, z.S, z["T"])
        row = {}
        for x in (6.5, 7.5, 8.5, 9.5, 10.5):
            gt, eq = dist.p_gt_eq(m, np.full(len(z), x))
            row[str(x)] = [round(float((1 - gt).mean()), 3), round(float((z.p1 < x).mean()), 3)]
        cal[name] = row
    out["p_under_model_vs_actual"] = cal
    flat = D.KeyDist("count", dist.s0, dist.s1, dist.ref, np.ones_like(dist.w))
    te = g[g.season.isin(DEV)]
    mte = mu_of(b, te.S, te["T"])
    out["ll_2023"] = {"key": float(D.loglik(dist, mte, te.p1.values).mean()),
                      "plain": float(D.loglik(flat, mte, te.p1.values).mean())}
    # style screen: residual on walk-forward features, fit years then 2023 and 2024-25 (results only)
    f = style_features(g, b)
    f["res"] = f.p1 - f.mu
    scr = {}
    for yrs, name in ((FIT, "fit"), (DEV, "2023"), (HOLD, "2024-25")):
        z = f[f.season.isin(yrs)].dropna(subset=STYLE)
        row = {}
        for c in STYLE:
            x = (z[c] - z[c].mean()) / (z[c].std() or 1)
            bb, ss, _ = D.ols([x.values], z.res.values)
            row[c] = {"pts_per_sd": round(float(bb[1]), 3), "t": round(float(bb[1] / ss[1]), 2), "n": int(len(z))}
        scr[name] = row
    out["style_screen"] = scr
    (OUT / "q1_fit.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def fair(out):
    return np.asarray(out["coef_p1"]), D.KeyDist.from_dict(out["dist_p1q"])


def live_stage():
    out = json.loads((OUT / "q1_fit.json").read_text())
    b, dist = fair(out)
    f = sorted((ROOT / "history" / "q1").glob("probe_live_*.json.gz"))[-1]
    data = json.loads(gzip.open(f, "rt").read())
    rows = []
    for x in data:
        r = x["response"]
        bk = r.get("bookmakers", [])
        fg = [o for bo in bk for m in bo["markets"] if m["key"] == "totals" for o in m["outcomes"] if o["name"] == "Over"]
        if not fg:
            continue
        T = float(np.median([o["point"] for o in fg]))
        for bo in bk:
            for m in bo["markets"]:
                if m["key"] != "totals_q1":
                    continue
                o = {q["name"]: q for q in m["outcomes"]}
                if "Under" not in o or "Over" not in o:
                    continue
                pt = o["Under"]["point"]
                m_mu = float(mu_of(b, 3.0, T))           # |S| ~ 3 typical; spread not in this probe
                gt, eq = dist.p_gt_eq(np.array([m_mu]), np.array([pt]))
                pu = 1 - gt[0] - eq[0]
                d = D.dec(o["Under"]["price"])
                rows.append({"game": f"{r['away_team']} @ {r['home_team']}", "book": bo["key"], "fg_total": T, "line": pt,
                             "under": o["Under"]["price"], "over": o["Over"]["price"], "model_mean": round(float(m_mu), 2),
                             "p_under": round(float(pu), 3), "ev_under": round(float(pu * d + eq[0] - 1), 3)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "q1_live_preview.csv", index=False)
    return df


# ================================================================== market test (pre-registered: q1_prereg.json)
BET_BOOKS = ("draftkings", "fanduel")


def quotes(seasons) -> pd.DataFrame:
    """1Q total quotes with implied means, the model fair, same-point leave-one-out no-vig, close consensus, result."""
    fit = json.loads((OUT / "q1_fit.json").read_text())
    b, dist = fair(fit)
    fr = [D._read(ROOT / "data" / "historical_odds" / "derivatives" / f"totals_q1_{s}.csv.gz", s) for s in seasons]
    q = pd.concat(fr, ignore_index=True)
    q = q[q.market == "totals_q1"].copy()
    q["snap"] = np.where((q.commence - q.requested_ts).dt.total_seconds() < 3 * 3600, "close", "early")
    ok = (q.over_price.between(-300, 250) & q.under_price.between(-300, 250)
          & (q.over_price.abs() >= 100) & (q.under_price.abs() >= 100) & q.point.between(3, 20))
    q = q[ok].copy()
    q["overround"] = D.imp(q.over_price) + D.imp(q.under_price)
    q = q[(q.overround > 1.0) & (q.overround < 1.15)].copy()
    q["q_over"] = D.imp(q.over_price) / q.overround
    q["x"] = q.point.astype(float)
    g = D.load_games()
    g = g[g.season.isin(seasons)]
    q = D.attach_fg(q, D.fg_fair(list(seasons)), g)
    q["S_ref"], q["T_ref"] = q.S_sharp.fillna(q.S_all), q.T_sharp.fillna(q.T_all)
    q = q[q.T_ref.notna()].copy()
    q["imean"] = np.nan
    for xv in q.x.unique():
        s_ = (q.x == xv).values
        q.loc[s_, "imean"] = dist.implied_mean(q.x.values[s_], q.q_over.values[s_])
    q["model_mean"] = mu_of(b, q.S_ref.fillna(0), q.T_ref)
    key = ["event_id", "requested_ts"]
    # same-point leave-one-out no-vig median of OTHER books (U2)
    q["nv_ex"], q["n_ex"] = np.nan, 0
    for k, idx in q.groupby(key + ["x"]).indices.items():
        v = q.q_over.values[idx]
        if len(v) > 1:
            q.iloc[idx, q.columns.get_loc("nv_ex")] = [np.median(np.delete(v, i)) for i in range(len(v))]
            q.iloc[idx, q.columns.get_loc("n_ex")] = len(v) - 1
    c = q[q.snap == "close"].groupby("game_id").imean.median().rename("close_cons")
    q = q.merge(c, on="game_id", how="left")
    h = games()[["game_id", "p1"]]
    q = q.merge(h, on="game_id", how="left")
    # under-side numbers
    gt, eq = dist.p_gt_eq(q.model_mean.values, q.x.values)
    d_u = D.dec(q.under_price.values)
    q["ev_model"] = (1 - gt - eq) * d_u + eq - 1
    q["ev_shop"] = (1 - q.nv_ex) * d_u - 1                        # same point: pushes cancel in a two-way no-vig
    gtc, eqc = dist.p_gt_eq(q.close_cons.fillna(q.model_mean).values, q.x.values)
    q["clv"] = np.where(q.close_cons.notna(), (1 - gtc - eqc) * d_u + eqc - 1, np.nan)
    q["units"] = np.where(q.p1 < q.x, d_u - 1, np.where(q.p1 == q.x, 0.0, -1.0))
    # over side (control)
    d_o = D.dec(q.over_price.values)
    q["ev_model_o"] = gt * d_o + eq - 1
    q["ev_shop_o"] = q.nv_ex * d_o - 1
    q["clv_o"] = np.where(q.close_cons.notna(), gtc * d_o + eqc - 1, np.nan)
    q["units_o"] = np.where(q.p1 > q.x, d_o - 1, np.where(q.p1 == q.x, 0.0, -1.0))
    return q


def pick(q, books, side="under"):
    o = "" if side == "under" else "_o"
    z = q[q.book.isin(books) & q.p1.notna()].copy()
    out = {}
    c = z[z.snap == "close"]
    # U0: every game, better allowed price at the close (higher decimal under; then the higher point)
    c0 = c.assign(dd=D.dec(c.under_price if side == "under" else c.over_price),
                  pt=c.x if side == "under" else -c.x).sort_values(["pt", "dd"], ascending=False)
    out["U0_blanket"] = c0.drop_duplicates("game_id")
    m = z[z[f"ev_model{o}"] >= 0.02].copy()
    m["so"] = (m.snap == "close").astype(int)
    out["U1_model"] = m.sort_values(["so", f"ev_model{o}"], ascending=[True, False]).drop_duplicates("game_id")
    s2 = c[(c.n_ex >= 3) & (c[f"ev_shop{o}"] >= 0.01)]
    out["U2_shop"] = s2.sort_values(f"ev_shop{o}", ascending=False).drop_duplicates("game_id")
    s3 = s2[s2[f"ev_model{o}"] >= 0]
    out["U3_model_and_shop"] = s3.sort_values(f"ev_shop{o}", ascending=False).drop_duplicates("game_id")
    return out


def summarize(bets: pd.DataFrame, side="under"):
    o = "" if side == "under" else "_o"
    n = len(bets)
    if not n:
        return {"n": 0}
    cl = bets[f"clv{o}"].dropna()
    u = bets[f"units{o}"]
    se_u = u.std() / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "clv": round(float(cl.mean()), 4), "clv_t": round(float(cl.mean() / (cl.std() / math.sqrt(len(cl)))), 2)
            if len(cl) > 1 and cl.std() > 0 else None, "roi": round(float(u.mean()), 4), "roi_se": round(float(se_u), 4),
            "w_l_p": [int((u > 0).sum()), int((u < 0).sum()), int((u == 0).sum())],
            "avg_line": round(float(bets.x.mean()), 2), "books": bets.book.value_counts().to_dict()}


def market_stage(name, seasons):
    path = OUT / f"q1_{name}.json"
    if name == "holdout":
        import os
        if os.environ.get("Q1_HOLDOUT") != "I_HAVE_REGISTERED":
            raise SystemExit("holdout runs once: set Q1_HOLDOUT=I_HAVE_REGISTERED")
        if path.exists():
            raise SystemExit(f"{path} exists: the holdout was already run")
    q = quotes(seasons)
    allb = sorted(set(q.book) - {"betonlineag", "betus", "bovada", "lowvig", "circasports"})
    res = {"seasons": list(seasons), "n_quotes": int(len(q)), "games": int(q.game_id.nunique()),
           "books": q.book.value_counts().to_dict(),
           "line_dist_close": q[q.snap == "close"].x.value_counts().sort_index().to_dict(),
           "actual_under_rate_close_dk": None}
    dk = q[(q.book == "draftkings") & (q.snap == "close") & q.p1.notna()].drop_duplicates("game_id")
    res["actual_under_rate_close_dk"] = {"n": int(len(dk)), "under": round(float((dk.p1 < dk.x).mean()), 3),
                                         "push": round(float((dk.p1 == dk.x).mean()), 3),
                                         "avg_under_price_dec": round(float(D.dec(dk.under_price).mean()), 3)}
    res["market_vs_model_mean_close"] = round(float((q[q.snap == "close"].imean - q[q.snap == "close"].model_mean).mean()), 3)
    res["model_vs_actual"] = round(float((q.drop_duplicates("game_id").p1 - q.drop_duplicates("game_id").model_mean).mean()), 3)
    for label, books in (("dk_fd", BET_BOOKS), ("all_us_books_info", allb)):
        for side in ("under", "over"):
            res[f"{label}:{side}"] = {k: summarize(v, side) for k, v in pick(q, books, side).items()}
    path.write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "fit":
        print(json.dumps(fit_stage(), indent=1, default=float)[:6000])
    elif stage == "live":
        print(live_stage().to_string())
    elif stage == "dev":
        print(json.dumps(market_stage("dev", DEV), indent=1, default=str))
    elif stage == "holdout":
        print(json.dumps(market_stage("holdout", HOLD), indent=1, default=str))
