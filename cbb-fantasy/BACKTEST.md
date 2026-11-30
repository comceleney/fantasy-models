# cbbproj v2 backtest

Walk-forward: for each date, every rating, rate, minutes estimate and availability table is fit only on games before that date. Parameters were tuned on Nov. 8-14 and are graded here on Nov. 15-19 (held out).

Held-out player-games: 4,990

| Method | MAE | RMSE | Bias | MAE, players projected 20+ |
|---|---|---|---|---|
| Season-average FP/G | 6.81 | 8.79 | +0.04 | 8.05 |
| v1 approach (shrunk season rates, no context) | 6.45 | 8.34 | -0.37 | 7.71 |
| v2 | 6.29 | 8.22 | -0.60 | 7.65 |

P10-P90 interval coverage on held-out games: 80.1% (target 80%).

Component checks on the tuning dates (removing each one raised error): opponent adjustment, pace, blowout-minutes, home court, team-minutes constraint.

Fitted home-court effect (log scale, + home / - away) as of Nov. 20: pts +0.071, reb +0.068, ast +0.110, stl +0.087, blk +0.115, to -0.074

Known limits: projections run about 0.6 FP/game low on held-out dates (league scoring still rising); non-D-I games use a 1.17x multiplier from 35 player-games; early-season home effect likely shrinks in conference play (it is refit every run).