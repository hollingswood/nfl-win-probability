# Do better grades mean better prices? Live 2026 check (2026-11-30)

Every graded price the site showed this season (NFL: 162 saved full runs, each distinct offer once; college: every
odds snapshot, one look per game per 6 h), scored by closing line value (CLV). Script: scripts/research/live/grades_live.py.
Offers of the same game repeat at different prices, so the ± (one standard error) understates the true uncertainty.

| Grade | College (vs Pinnacle) | NFL spread v1 | NFL totals | NFL moneyline v2 |
|---|---|---|---|---|
| A+ | +3.5% ±1.6 (54) | — | +3.5% ±1.4 (60) | −1.1% ±1.8 (46) |
| A | +0.7% ±1.1 (130) | +5.6% ±2.4 (35) | −1.7% ±1.1 (97) | −2.3% ±2.1 (26) |
| B+ | — | +0.6% ±1.0 (108) | — | — |
| B | −0.7% ±0.3 (859) | −1.9% ±0.7 (233) | −2.1% ±0.7 (164) | +2.4% ±2.0 (77) |
| C+ | — | −1.4% ±0.6 (244) | — | — |
| C | −3.7% ±0.1 (15,921) | −3.9% ±0.5 (293) | −3.8% ±0.3 (1,058) | −0.6% ±0.4 (553) |

Reading: college grades and NFL spread grades rank prices in order; NFL totals separate A+ from the rest but A is no
better than B; the NFL moneyline grade v2 does not rank prices this season (A+ and A below B and C). Its CLV uses the
nflverse spread-implied close, a coarser reference than the others. No grade is changed (frozen models); judged again
at season end.
