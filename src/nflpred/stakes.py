"""NFL playoff stakes: what each team is playing for, before each game (2026-12-20, Tyler: postseason models).

Simulates the rest of the regular season N times from walk-forward team ratings and applies NFL seeding:
division winners are seeds 1-4, then wild cards (3 per conference from 2020, 2 before). Tiebreakers are approximated
in NFL order where it matters most: win pct, head-to-head within the tied group, division record (division races),
conference record, then a coin flip. Output per team per game:

  p_playoffs, p_bye (seed 1; seeds 1-2 before 2020), p_division, clinched, eliminated,
  leverage      = P(playoffs | win this game) - P(playoffs | lose it)    (same simulations, split on this game)
  seed_leverage = P(bye | win) - P(bye | lose)
  seed_locked   = the team's playoff seed is the same in >= 99% of simulations (and it is in)

Ratings use only games before the week being simulated (ridge on point margin, home field 1.5, previous season's
rating regressed halfway as the prior), so historical values contain no future results.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

DIVISIONS = {
    "AFC East": ["BUF", "MIA", "NE", "NYJ"], "AFC North": ["BAL", "CIN", "CLE", "PIT"],
    "AFC South": ["HOU", "IND", "JAX", "TEN"], "AFC West": ["DEN", "KC", "LV", "LAC"],
    "NFC East": ["DAL", "NYG", "PHI", "WAS"], "NFC North": ["CHI", "DET", "GB", "MIN"],
    "NFC South": ["ATL", "CAR", "NO", "TB"], "NFC West": ["ARI", "LA", "SF", "SEA"]}
ALIAS = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA", "JAC": "JAX", "WSH": "WAS"}
TEAMS = [t for d in DIVISIONS.values() for t in d]
IDX = {t: i for i, t in enumerate(TEAMS)}
DIV_OF = np.array([k for k, v in DIVISIONS.items() for _ in v])
CONF_OF = np.array([d[:3] for d in DIV_OF])
SIGMA = 13.5          # NFL margin SD
HFA = 1.5


def norm(t: str) -> str:
    return ALIAS.get(t, t)


def ratings(played: pd.DataFrame, prior: np.ndarray | None = None, lam: float = 4.0) -> np.ndarray:
    """Ridge on point margin: margin = r_home - r_away + HFA (0 at neutral sites), shrunk toward the prior."""
    n = len(TEAMS)
    prior = np.zeros(n) if prior is None else prior
    A, y = [], []
    for g in played.itertuples():
        row = np.zeros(n)
        row[IDX[g.home]] += 1
        row[IDX[g.away]] -= 1
        A.append(row)
        y.append(g.result - (0.0 if g.neutral else HFA))
    if not A:
        return prior.copy()
    A, y = np.array(A), np.array(y)
    M = A.T @ A + lam * np.eye(n)
    r = np.linalg.solve(M, A.T @ y + lam * prior)
    return r - r.mean()


def simulate(season_games: pd.DataFrame, before: pd.Timestamp, n_sims: int = 4000, prior: np.ndarray | None = None,
             seed: int = 0) -> dict:
    """Simulate the season from games before `before`. Returns per-team arrays and the per-game conditional splits."""
    g = season_games
    season = int(g.season.iloc[0])
    n_wc = 3 if season >= 2020 else 2
    n_bye = 1 if season >= 2020 else 2
    played = g[(g.gameday < before) & g.result.notna()]
    rem = g[~g.index.isin(played.index)]
    r = ratings(played, prior)
    rng = np.random.default_rng(seed + int(before.value // 10**9) % 100000)
    T = len(TEAMS)
    # base records from played games: wins (ties 0.5), games, division/conference wins+games, head-to-head
    def records(home_i, away_i, home_res, div_game, conf_game):
        """home_res: (S, G) of 1 home win / 0.5 tie / 0 loss -> per-sim tallies."""
        S = home_res.shape[0]
        W = np.zeros((S, T)); Gm = np.zeros(T)
        DW = np.zeros((S, T)); DG = np.zeros(T); CW = np.zeros((S, T)); CG = np.zeros(T)
        H2 = np.zeros((S, T, T)); H2G = np.zeros((T, T))
        for j in range(home_res.shape[1]):
            h, a = home_i[j], away_i[j]
            x = home_res[:, j]
            W[:, h] += x; W[:, a] += 1 - x; Gm[h] += 1; Gm[a] += 1
            if div_game[j]:
                DW[:, h] += x; DW[:, a] += 1 - x; DG[h] += 1; DG[a] += 1
            if conf_game[j]:
                CW[:, h] += x; CW[:, a] += 1 - x; CG[h] += 1; CG[a] += 1
            H2[:, h, a] += x; H2[:, a, h] += 1 - x; H2G[h, a] += 1; H2G[a, h] += 1
        return W, Gm, DW, DG, CW, CG, H2, H2G

    def enc(df):
        hi = np.array([IDX[t] for t in df.home]); ai = np.array([IDX[t] for t in df.away])
        dv = DIV_OF[hi] == DIV_OF[ai]; cf = CONF_OF[hi] == CONF_OF[ai]
        return hi, ai, dv, cf

    ph, pa, pdv, pcf = enc(played)
    pres = np.where(played.result.values > 0, 1.0, np.where(played.result.values < 0, 0.0, 0.5))[None, :]
    W0, G0, DW0, DG0, CW0, CG0, H20, H2G0 = records(ph, pa, pres, pdv, pcf)
    rh, ra, rdv, rcf = enc(rem)
    hfa = np.where(rem.neutral.values, 0.0, HFA)
    p_home = np.array([0.5 * (1 + math.erf(((r[h] - r[a]) + f) / (SIGMA * math.sqrt(2)))) for h, a, f in zip(rh, ra, hfa)])
    sims = (rng.random((n_sims, len(rem))) < p_home[None, :]).astype(float)
    W1, G1, DW1, DG1, CW1, CG1, H21, H2G1 = records(rh, ra, sims, rdv, rcf)
    W = W0 + W1; Gm = G0 + G1; DW = DW0 + DW1; DG = DG0 + DG1; CW = CW0 + CW1; CG = CG0 + CG1
    H2 = H20 + H21; H2G = H2G0 + H2G1
    pct = W / np.maximum(Gm, 1); divp = DW / np.maximum(DG, 1); confp = CW / np.maximum(CG, 1)
    # strength of victory (pct of the teams you beat) and of schedule, per simulation
    sov = np.einsum("stu,su->st", H2, pct) / np.maximum(W, 1e-9)
    sos = np.einsum("tu,su->st", H2G, pct) / np.maximum(Gm, 1)
    noise = rng.random((n_sims, T))
    seed_of = np.zeros((n_sims, T), dtype=int)      # 0 = out
    divwin = np.zeros((n_sims, T), dtype=bool)
    for s in range(n_sims):
        for conf in ("AFC", "NFC"):
            winners, rest = [], []
            for dname, dteams in DIVISIONS.items():
                if not dname.startswith(conf):
                    continue
                ids = [IDX[t] for t in dteams]
                ranked = _rank(ids, s, pct, H2, H2G, divp, confp, sov, sos, noise, division=True)
                winners.append(ranked[0]); rest += ranked[1:]
            wr = _rank(winners, s, pct, H2, H2G, divp, confp, sov, sos, noise, division=False)
            rr = _rank(rest, s, pct, H2, H2G, divp, confp, sov, sos, noise, division=False)[:n_wc]
            for k, t in enumerate(wr + rr):
                seed_of[s, t] = k + 1
            for t in winners:
                divwin[s, t] = True
    inn = seed_of > 0
    bye = (seed_of >= 1) & (seed_of <= n_bye)
    out = {"season": season, "before": before, "ratings": r, "p_playoffs": inn.mean(0), "p_bye": bye.mean(0),
           "p_division": divwin.mean(0), "games": []}
    mode_share = np.array([np.bincount(seed_of[:, t], minlength=8).max() / n_sims for t in range(T)])
    out["seed_locked"] = (mode_share >= 0.99) & (inn.mean(0) >= 0.999)
    # conditional splits for this week's games (the next game day block: games within 6 days of `before`)
    wk = rem[(rem.gameday >= before) & (rem.gameday < before + pd.Timedelta(days=7))]
    pos = {ix: k for k, ix in enumerate(rem.index)}
    for ix, gg in wk.iterrows():
        k = pos[ix]
        hw = sims[:, k] == 1.0
        if hw.all() or (~hw).all():
            continue
        h, a = IDX[gg.home], IDX[gg.away]
        out["games"].append({
            "game_id": gg.game_id, "home": gg.home, "away": gg.away, "p_home_sim": float(p_home[k]),
            **{f"{side}_{m}": float(v) for side, t, win in (("home", h, hw), ("away", a, ~hw)) for m, v in (
                ("p_playoffs", inn[:, t].mean()), ("p_bye", bye[:, t].mean()), ("p_division", divwin[:, t].mean()),
                ("leverage", inn[win, t].mean() - inn[~win, t].mean()),
                ("seed_leverage", bye[win, t].mean() - bye[~win, t].mean()),
                ("clinched", float(inn[:, t].mean() >= 0.9995)), ("eliminated", float(inn[:, t].mean() <= 0.0005)),
                ("seed_locked", float(out["seed_locked"][t])))}})
    return out


def _rank(ids, s, pct, H2, H2G, divp, confp, sov, sos, noise, division: bool) -> list:
    """Order teams best-first: win pct, then for teams tied on pct the NFL steps we can compute: head-to-head pct
    within the tied group, division record (division races), record in common games (>= 4 common opponents),
    conference record, strength of victory, strength of schedule, coin flip."""
    ids = list(ids)
    p = {t: round(float(pct[s, t]), 6) for t in ids}
    groups = {}
    for t in ids:
        groups.setdefault(p[t], []).append(t)
    out = []
    for v in sorted(groups, reverse=True):
        grp = groups[v]
        if len(grp) == 1:
            out += grp
            continue
        def h2h(t):
            gp = sum(H2G[t, u] for u in grp if u != t)
            return sum(H2[s, t, u] for u in grp if u != t) / gp if gp else 0.5
        common = [c for c in range(H2G.shape[0]) if c not in grp and all(H2G[t, c] > 0 for t in grp)]

        def comm(t):
            if len(common) < 4:
                return 0.0
            gp = sum(H2G[t, c] for c in common)
            return sum(H2[s, t, c] for c in common) / gp if gp else 0.0
        if division:
            key = lambda t: (h2h(t), divp[s, t], comm(t), confp[s, t], sov[s, t], sos[s, t], noise[s, t])
        else:
            key = lambda t: (h2h(t), confp[s, t], comm(t), sov[s, t], sos[s, t], noise[s, t])
        out += sorted(grp, key=key, reverse=True)
    return out


def season_frame(games: pd.DataFrame, season: int) -> pd.DataFrame:
    g = games[(games.season == season) & (games.game_type == "REG")].copy()
    g["home"], g["away"] = g.home_team.map(norm), g.away_team.map(norm)
    g["gameday"] = pd.to_datetime(g.gameday)
    g["neutral"] = g.location.eq("Neutral")
    return g.sort_values(["gameday", "game_id"])


def prior_for(games: pd.DataFrame, season: int) -> np.ndarray:
    prev = season_frame(games, season - 1)
    prev = prev[prev.result.notna()]
    return 0.5 * ratings(prev) if len(prev) else np.zeros(len(TEAMS))


def week_states(games: pd.DataFrame, season: int, last_n_weeks: int = 4, n_sims: int = 4000) -> list[dict]:
    """Stakes for every game in the last `last_n_weeks` regular-season weeks of a season (week starts = Tuesday before)."""
    g = season_frame(games, season)
    prior = prior_for(games, season)
    maxw = int(g.week.max())
    rows = []
    for w in range(maxw - last_n_weeks + 1, maxw + 1):
        wg = g[g.week == w]
        if wg.empty:
            continue
        first = wg.gameday.min()
        before = first - pd.Timedelta(days=(first.weekday() - 1) % 7)   # the Tuesday before the week's first game
        st = simulate(g, before, n_sims, prior)
        for x in st["games"]:
            rows.append({"season": season, "week": w, "final_week": w == maxw, **x})
    return rows


def annotate(pred: dict, games: pd.DataFrame | None = None, now: pd.Timestamp | None = None, n_sims: int = 4000) -> dict:
    """Live view: g['stakes'] for upcoming games in the last 4 regular-season weeks (display + heads-up only; never a
    track input — the pre-registered stakes rules all failed, output/research/postseason/report.md)."""
    from pathlib import Path
    now = now or pd.Timestamp.now(tz="UTC").tz_localize(None)
    if games is None:
        games = pd.read_parquet(Path(__file__).resolve().parents[2] / "data" / "raw" / "games.parquet")
    season = int(now.year if now.month >= 3 else now.year - 1)
    g = season_frame(games, season)
    if g.empty:
        return pred
    maxw = int(g.week.max())
    up = g[(g.gameday >= now.normalize()) & g.result.isna()]
    if up.empty or int(up.week.min()) < maxw - 3:
        return pred
    st = simulate(g, now.normalize(), n_sims, prior_for(games, season))
    by_id = {x["game_id"]: x for x in st["games"]}
    final = int(up.week.min()) == maxw
    for gm in pred.get("upcoming", []):
        x = by_id.get(gm.get("game_id"))
        if not x:
            continue
        gm["stakes"] = {"final_week": final, **{side: {k: round(x[f"{side}_{k}"], 3) for k in (
            "p_playoffs", "p_bye", "p_division", "leverage", "seed_leverage", "clinched", "eliminated", "seed_locked")}
            for side in ("home", "away")}}
    return pred
