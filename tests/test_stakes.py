from pathlib import Path

import pandas as pd
import pytest

from nflpred import heads_up, stakes as S

GAMES = Path(__file__).resolve().parents[1] / "data" / "raw" / "games.parquet"


@pytest.mark.skipif(not GAMES.exists(), reason="nflverse schedule not cached")
def test_2023_final_week_matches_reality():
    g = pd.read_parquet(GAMES)
    st = S.simulate(S.season_frame(g, 2023), pd.Timestamp("2024-01-02"), 2000, S.prior_for(g, 2023))
    i = S.IDX
    for t in ("BAL", "SF", "KC", "CLE"):            # all four had locked seeds before Week 18, 2023
        assert st["seed_locked"][i[t]], t
    assert st["p_bye"][i["BAL"]] == 1.0 and st["p_bye"][i["SF"]] == 1.0
    assert st["p_playoffs"][i["NE"]] == 0.0


def test_rest_risk_only_in_the_final_week():
    g = {"home_team": "KC", "away_team": "LV", "stakes": {"final_week": True, "home": {"clinched": 1.0, "seed_locked": 1.0},
                                                         "away": {"clinched": 0.0, "seed_locked": 0.0}}}
    hu = heads_up.rest_risk(g)
    assert len(hu) == 1 and hu[0]["team"] == "KC"
    g["stakes"]["final_week"] = False
    assert heads_up.rest_risk(g) == []
