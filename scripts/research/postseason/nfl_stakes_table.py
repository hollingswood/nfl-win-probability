"""Builds output/research/postseason/nfl_stakes.parquet: nflpred.stakes for every game in the last 4 regular-season
weeks, 2012-2025 (2002-2011 = sealed blind vault, never read). Results-free inputs only (walk-forward ratings)."""
import sys, time
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from nflpred import stakes as S

g = pd.read_parquet(ROOT / "data" / "raw" / "games.parquet")
rows = []
t = time.time()
for season in range(2012, 2026):
    rows += S.week_states(g, season, last_n_weeks=4, n_sims=4000)
    print(season, len(rows), round(time.time() - t), flush=True)
pd.DataFrame(rows).to_parquet(ROOT / "output" / "research" / "postseason" / "nfl_stakes.parquet")
