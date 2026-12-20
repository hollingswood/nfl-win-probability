"""N5 (pre-registered): production MarginModel rebuilt walk-forward (train on seasons before s, 2013+) for every
playoff game; bet the model side when |model margin - closing spread| >= 3. Training starts 2013, so the first test
season is 2014 (dev 2014-2019, holdout 2020-2025). Features: pipeline.build (cached to /tmp/nfl_features.parquet)."""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from nflpred import model as M
df = pd.read_parquet("/tmp/nfl_features.parquet")
rows = []
for s in range(2014, 2026):
    m = M.fit(df, "margin", before_season=s)
    te = df[(df.season == s) & (df.game_type != "REG") & df.home_score.notna()].copy()
    te["model_margin"] = m.predict_margin(te)
    rows.append(te[["game_id", "season", "game_type", "model_margin", "spread_line", "home_score", "away_score"]])
d = pd.concat(rows)
d["result"] = d.home_score - d.away_score
d["edge"] = d.model_margin - d.spread_line
d["ats"] = d.result - d.spread_line
out = {}
for name, yrs in (("dev_2014_2019", range(2014, 2020)), ("holdout_2020_2025", range(2020, 2026))):
    z = d[d.season.isin(yrs) & (d.edge.abs() >= 3)]
    x = np.sign(z.edge) * z.ats
    x = x[x != 0]
    n, w = len(x), int((x > 0).sum())
    p = 0.5 * math.erfc(((w - n * 0.5238) / math.sqrt(n * 0.5238 * 0.4762)) / math.sqrt(2)) if n else None
    out[name] = {"n": n, "w": w, "cover": round(w / n, 4) if n else None, "p_one_sided": round(p, 4) if p else None,
                 "playoff_games": int(d.season.isin(yrs).sum())}
out["mae_model_vs_result"] = round(float((d.model_margin - d.result).abs().mean()), 2)
out["mae_close_vs_result"] = round(float((d.spread_line - d.result).abs().mean()), 2)
(ROOT / "output" / "research" / "postseason" / "nfl_playoff_model.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
