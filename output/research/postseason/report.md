# Postseason models (2026-12-20) — every pre-registered rule FAILS; CFP is a paper track by design

Request: Tyler, "post-season models for both leagues: seeding, what each team plays for, AI news on who is in/out,
anything else that drives an edge, plus a CFP-specific model". Pre-registration: `prereg.json` (committed before any
result). ATS at the closing line, -110 (break-even 52.4%). Code: `scripts/research/postseason/`, `src/nflpred/stakes.py`.

## NFL: playoff-stakes engine
`nflpred.stakes` simulates the rest of the regular season 4,000 times from walk-forward ratings with NFL seeding and the
computable tiebreakers (head-to-head, division, common games, conference, strength of victory/schedule). Spot checks:
2023 final week BAL/SF locked #1, KC #3, CLE #5; 2024 KC locked #1, BUF #2, PHI #2, HOU #4, LA clinched (needed
strength of victory). Table: `nfl_stakes.parquet` (896 games, last 4 weeks 2012-2025).

| Rule | 2012-19 dev | 2020-25 holdout | Verdict |
|---|---|---|---|
| N1 motivated team vs nothing to play for | 55.2% (134) | 50.0% (88) | FAIL |
| N2 fade a clinched, seed-locked team in the final week | 47.4% (19) | dropped in dev (64%, 14) | FAIL |
| N3 alive team vs eliminated team | 48.4% (93) | 45.3% (64) | FAIL |
| N4 divisional round: team off the bye | 51.6% (31) | 41.7% (12) | FAIL |
| N5 playoffs: model vs close >= 3 pts (dev 2014-19) | 41.2% (17) | dropped in dev (72.7%, 11) | FAIL |

In playoff games the production model's error (MAE 9.88) is worse than the closing line's (9.51).

## College bowls (2014-19 dev / 2020-25 holdout)
| Rule | Dev | Holdout | Verdict |
|---|---|---|---|
| B1 follow a 3+ pt opener-to-close move (opt-outs) | no openers before 2020 | 55.6% (63), p 0.31 | FAIL |
| B1r fade that move | — | 44.4% (63) | FAIL |
| B2 Group of 5 vs Power 4: the G5 team | 43.9% (41) | dropped (55.3%, 38) | FAIL |
| B3 bowl unders | 46.6% (219) | dropped (50.5%, 204) | FAIL |
| B4 CFBD Elo vs close >= 4 pts | 54.1% (74) | 47.0% (100) | FAIL |

## CFP (cannot be validated: 52 games 2014-25, 16 in the 12-team format)
Favorites 29-23 ATS; first-round home teams 5-3 ATS; quarterfinal bye teams 2-6 ATS and 1-7 straight up (2024-25).
Paper track `cfp_rules.json` (C1 fade the bye team in quarterfinals, C2 first-round home team, C3 follow a 2+ point
move), judged over several seasons. C1 was also suggested by the widely reported 2024 result.

## Reading
The market prices motivation, seeding, rest and bowl motivation well; the closing line already contains it. What is
left for the postseason is the same as the rest of the season: price differences between books (the shop/A+ tracks)
and fast news. Live additions: a stakes line on every NFL game card in the last 4 weeks and a heads-up when a team has
clinched with its seed locked in the final week (starters may rest: model numbers and paper bets don't know who plays).
