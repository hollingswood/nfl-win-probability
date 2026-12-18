from collections import namedtuple

from cfbpred.tracks import feed_scores, find_final

Row = namedtuple("Row", "home away home_pts away_pts")


def test_bowl_listed_the_other_way_round_still_grades():
    """2026-12-17: CFBD had Buffalo @ North Texas (35-44); the odds feed had North Texas @ Buffalo, so the college shop
    over stayed open for days. The lookup now tries both orientations and returns scores in the bet's orientation."""
    r = Row("North Texas", "Buffalo", 44, 35)
    idx = {(r.home, r.away): r}
    match = {"Buffalo Bulls": "Buffalo", "North Texas Mean Green": "North Texas"}.get
    bet = {"home": "Buffalo Bulls", "away": "North Texas Mean Green"}
    gg, flip = find_final(idx, match, bet)
    assert gg is r and flip
    assert feed_scores(gg, flip) == (35.0, 44.0)          # bet's home Buffalo 35, away North Texas 44
    same = {"home": "North Texas Mean Green", "away": "Buffalo Bulls"}
    assert find_final(idx, match, same) == (r, False) and feed_scores(r, False) == (44.0, 35.0)
    assert find_final(idx, match, {"home": "Buffalo Bulls", "away": "Nobody"}) == (None, False)
