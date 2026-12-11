# NFL 1st-quarter unders (2026-12-11) — no edge; all pre-registered rules FAIL

Request: Tyler, "develop a model that makes 1Q unders profitable". Pre-registration: `q1_prereg.json` (committed
before any historical 1Q line was read). Code: `scripts/research/q1/q1.py`. Lines: Odds API historical per-event
`totals_q1`, 2023-25, early (Fri 21:40 UTC / kick-24h) + close (kick-75 min), 13,380 + 3,539 credits.

## Model (results only, 2012-2022 fit)
- E[1Q points] = -0.25 + 0.200 x full-game total + 0.030 x |spread|: the 1Q is a steady ~20% of the game total,
  2012-2026 by season with no drift (2026 to date: -0.10 +- 0.39 pts vs the model).
- Key numbers: 7 = 20.0% of games, 10 = 16.5%, 3 = 13.7%, 14 = 13.0%, 0 = 9.8%; 8 = 0.1%, 9 = 1.6%.
  Under 8.5 ~ under 7.5; under 6.5 is far worse than 7.5.
- Calibration of P(under x.5) at 6.5-10.5 within ~1-2 points in 2023, 2024-25 and 2026.
- No walk-forward team or game feature reached |t| >= 3 (prior 1Q scoring for/against, 1Q pace, scripted EPA,
  dome, wind, cold, division, primetime, week 1). Wind and primetime lean under (t ~ -2) in every period.

## Market (DraftKings + FanDuel, the books you have that post 1Q totals)
| | 2023 dev | 2024-25 holdout |
|---|---|---|
| Unders hit (DK close line) | 52.4% | 52.3% |
| Avg DK under price (decimal) | 1.902 | 1.891 (break-even ~52.9%) |
| Market mean vs model mean at the close | +0.06 pts | +0.04 pts |

| Rule (unders, DK/FD) | 2023: n, CLV, ROI | 2024-25: n | CLV (t) | ROI +- se | Verdict |
|---|---|---|---|---|---|
| U0 every game, better DK/FD price | 275, -3.8%, -0.6% | 570 | -3.8% (-49) | -1.2% +- 4.0 | FAIL |
| U1 model EV >= 2% | 33, +0.1%, +30% | 40 | +0.8% (0.8) | +8% +- 14 | FAIL (n < 50, t < 2) |
| U2 same-point shop EV >= 1% | 5, -0.6%, +11% | 8 | -0.0% | +10% +- 42 | FAIL (n) |
| U3 shop + model agrees | 3 | 3 | +1.8% | -31% | FAIL (n) |

All US books (informational): U1 61 bets, CLV +0.9% (t 1.4), ROI +3.5% +- 11.6 — still short of the bar.

Reading: 1Q unders do land a bit more than half the time, but books already charge for it (under ~-112 on
average, ~-130 at 7.5 this season). Bought blind they lose the vig; the model finds a handful of slightly
good prices a season, not enough to clear the bar. There is no structural 1Q-under edge in 2023-25.

Not tested (control, for a NEW pre-registration only): the same-point shop rule on 1Q OVERS was +1.5% CLV
(t 7.8) on 24 bets in 2024-25, 21 of them at FanDuel, ROI -2% +- 22. Small and post hoc.
