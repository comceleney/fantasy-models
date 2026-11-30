# Audit of the projection model

10 to 11 November 2026. Every number below is reproducible from `audit/` against the
cfbfastR archive (see `paths.py` for where it is expected).

## Verdict

The model's architecture is sound and its central thesis is half right. Four of its
components do not survive a test on eleven seasons, its matchup adjustments double
count, and its top-of-board projections run about five points hot. A revised model
that fixes those problems beats the current one in all six held-out seasons and in 84
of 86 held-out weeks, is calibrated where the current one is not, and restores floors
and ceilings that cover what they claim. On 2026, which no fit saw, it is better
overall but by less, and level with the current model over the last three weeks.

## How it was tested

The first model was validated on correlation, on one season, with tests that treat
player-weeks as independent. Three changes of method matter more than any single
finding.

**An independent test bed.** `build_archive_games.py` rebuilds player-game box scores
from plays for 2014 to 2026: 249,248 player-games through 2025. `audit/frame.py` turns
them into a frame where every feature is computed from games strictly before the one
being predicted. Nothing in it inherits a choice made by the model under audit.

**The population the board serves.** Each week, the top 50 quarterbacks, 70 running
backs, 100 receivers and 40 tight ends by prior points per game, FBS only, chosen on
prior information so selection cannot see the outcome: 37,561 player-games over 156
season-weeks, 2015 to 2025.

**Honest inference.** Parameters are fitted leave-one-season-out. Differences are
reported as squared error with a bootstrap that resamples whole weeks, because players
in the same week share game-level shocks. Clustered standard errors here run 1.1 to
2.5 times the naive ones, so every significance statement in `METHODOLOGY.md` that
came from a Williams test or a paired t-test on players is overstated by about that
factor.

One caveat on the comparison itself. "Current model" below is a replica of the
production logic on archive data. It uses receptions where production uses targets,
and it lacks the host's defensive rank. The port check at the end runs the real
production code on Fantrax scoring.

## Findings, in order of consequence

### 1. The matchup multipliers double count, and the market term is harmful as built

Production multiplies three separately fitted adjustments: opponent rating at 0.106
per SD, host rank at 0.050 per SD, and a market term of 0.4 per SD clipped at 25%.
The betting line already prices the opponent, so stacking them counts the same
information twice.

| 2020 to 2025, all on the same held-out base | MAE | RMSE | corr |
|---|---|---|---|
| no matchup adjustment | 6.158 | 8.115 | 0.599 |
| current stack: 0.106 per SD, times market clipped at 25% | 6.130 | 8.155 | 0.606 |
| opponent rating alone, coefficient fitted | 6.064 | 8.052 | 0.607 |
| opponent and market fitted jointly, linear | 6.003 | 7.976 | 0.617 |
| opponent and market fitted jointly, two-piece | 5.949 | 7.936 | 0.623 |

The current stack buys nothing in squared error over no adjustment at all (dMSE plus
0.65, interval minus 0.45 to plus 1.83): it ranks slightly better and is scaled badly
enough to give the gain back. Fitted jointly, the opponent coefficient falls from 0.78
alone to 0.24 beside a linear market term and to minus 0.02 beside the right one. `METHODOLOGY.md` calls the opponent coefficient
"the strongest single piece of evidence in the model". It is real in isolation and
redundant next to a betting line.

The right market variable is the team's implied total divided by its own scoring to
date, because the base projection already contains the team's usual output. Its
effect is not a straight line. The slope is 0.65 up to 25% above par and minus 0.22
beyond: a team implied far above its average is a heavy favourite, and heavy
favourites pull starters.

### 2. The top of the board runs hot

Slope of actual on projected, held-out seasons, and the top 12 at each position each
week:

| | current slope | current top 12 (proj / actual) | revised slope | revised top 12 |
|---|---|---|---|---|
| QB | 0.49 | 30.7 / 25.2 | 0.99 | 25.5 / 25.9 |
| RB | 0.71 | 21.1 / 17.6 | 1.11 | 17.5 / 18.4 |
| WR | 0.45 | 16.9 / 12.0 | 0.97 | 12.2 / 12.1 |
| TE | 0.44 | 9.3 / 6.8 | 1.03 | 6.6 / 6.8 |

Projections of 33 or more are the sharpest case. The current structure made 160 of
them in six seasons at a mean of 37.4, and those players averaged 26.0. Fifteen of the
34 highest were against FCS opponents at a mean spread of 32. Owen Eshelman at 44.3
this week is this failure exactly: four games, a 17.9 average, the softest defence in
the ratings, and every multiplier pointing the same way.

### 3. Points carry information the model throws away

The model's premise is that opportunity persists and efficiency does not, so realised
points add nothing once volume is known. A one-parameter competitor says otherwise:

| 2015 to 2025, no matchup terms | MAE | RMSE | corr |
|---|---|---|---|
| raw season points per game | 7.307 | 9.303 | 0.554 |
| shrunk points per game, one fitted parameter | 6.711 | 8.590 | 0.581 |
| opportunity model, documented priors | 6.605 | 8.826 | 0.546 |
| opportunity model, refit priors | 6.505 | 8.554 | 0.586 |
| refit priors, updated by realised points (held out) | 6.379 | 8.419 | 0.594 |

The opportunity model beat the raw average, which is the comparison the documentation
reports, mostly because the raw average is not shrunk. Against a shrunk average it
loses on squared error (dMSE plus 4.10, interval plus 2.84 to plus 5.32) and on
correlation, and wins only on absolute error. Treating
the opportunity projection as a prior and letting realised points update it,
`(points + k * prior) / (games + k)`, beats both. The fitted k is 2 games for
quarterbacks and 9 for running backs and receivers: a quarterback's own scoring
overtakes his opportunity profile after two games, a running back's after nine. The
thesis holds for running backs and fails for quarterbacks.

### 4. The efficiency priors were two to a hundred times too heavy

Refit by squared error on the board population, stable across all eleven folds:

| rate | documented | refit |
|---|---|---|
| yards per carry | 200 | 20 |
| rushing TD rate | 300 | 150 |
| yards per attempt | 300 | 60 |
| passing TD rate | 500 | 5 |
| interception rate | 500 | 2,000 |
| yards per reception | 40 | 14 |
| receiving TD rate | 100 | 150 |

Passing efficiency is a persistent property of a quarterback and his offence, and the
old prior erased it. Interception rate is close to pure noise and deserved more
shrinkage. The documented weights were probably fitted over all players, where
low-volume players dominate the count; on the players who matter they are wrong.
Gain from this alone: RMSE 8.826 to 8.554, dMSE minus 4.72 with a clustered interval
of minus 5.62 to minus 3.82.

### 5. Two documented effects do not replicate

**Recency.** The documentation reports the 30% last-three-games blend as significant
(t = minus 2.80, p = 0.005) on nine weeks. Over eleven seasons the plain season mean
is as good or better than every recency weighting tried, including exponential decay
at four rates, and on the corrected base the 30% blend is slightly worse (dMSE plus
0.13, interval plus 0.02 to plus 0.24). The blend is removed.

**Quarterback share bump.** Reported as t = 2.46, p = 0.016 on 108 quarterbacks in one
week. Over 7,120 quarterback-games the bump changes absolute error by plus 0.009 (interval
minus 0.015 to plus 0.034) and squared error by minus 0.29 (interval minus 0.92 to
plus 0.31). No detectable effect either way. Removed.

Both were single-season results tested without clustering. Neither was dishonest; both
are what one season looks like.

### 6. The opponent rating is rescaled after it is shrunk

`defense_ratings` shrinks each defence toward zero by n/(n+9) and then divides by the
standard deviation of the shrunk values, which stretches them back to unit variance
and undoes the shrinkage. In weeks 2 and 3 the fitted effect per unit is 0.066 against
0.08 to 0.094 later, so the published form over-applies early-season ratings by a
quarter to a third.
Immaterial in November, live every September. The revised rating is a ratio, points
allowed over expected divided by expected plus a prior, and is never rescaled.
Splitting it into pass and run defence makes it worse, not better.

### 7. Position levels were copied, not measured

`fits/pos_level.json` scales each position to match one surviving board from the
original model. It reproduces that board's levels, including whatever was wrong with
them. The revised model has one fitted slope and intercept per position, estimated on
eleven seasons.

### 8. Two data bugs, independent of either model

**Doubled games.** `data.game_logs` marked any player whose games-played rose as
having played one game. The snapshot named `through-wk8` sits two weeks after
`through-wk7`, so 1,350 players carried two games' statistics as a single "week 8"
line, including quarterbacks credited with 95 points. Those rows fed the recency blend
and any grading done on week 8. Fixed: the true difference is kept and doubled rows
drop out of every `GP == 1` filter.

**Snapshot labels.** `through-wk6` and `through-wk7` are named for the week they
precede; `through-wk8`, `-wk9` and `-wk10` for the week they follow. Confirmed by
matching each file's fixture column to the schedule. Anything that inferred the week
from the filename was a week off for the first two.

## The revised model

`cfbproj/model_v2.py`, parameters in `fits/model_v2.json`, written by
`audit/fit_v2.py` from 2015 to 2025 only. Five steps: season-to-date volume; refit
efficiency shrinkage; realised points update the opportunity prior; one calibration
per position; one jointly fitted matchup multiplier. Then a residual scale that grows
with the projection, for floors and ceilings.

**Held out, 2020 to 2025 (20,456 player-games, 86 weeks):**

| | MAE | RMSE | corr | slope |
|---|---|---|---|---|
| current, with a fitted position level | 6.092 | 8.348 | 0.585 | 0.825 |
| revised | 5.950 | 7.934 | 0.623 | 1.020 |

dMSE minus 6.74, clustered interval minus 7.81 to minus 5.72. Better in every season
and in every part of the season, weeks 10 to 11 included (minus 4.0, interval minus
5.6 to minus 2.5). The 30 highest projections each week score 0.53 more per pick than
the current model's 30 (SE 0.12). Nominal 80% intervals cover 79.9%.

**2026, untouched (2,340 player-games, weeks 2 to 10):**

| | MAE | RMSE | corr |
|---|---|---|---|
| season points per game | 7.407 | 9.210 | 0.539 |
| current | 6.081 | 8.016 | 0.598 |
| current, with fitted level | 5.942 | 8.052 | 0.604 |
| revised | 5.893 | 7.866 | 0.620 |

dMSE against current-with-level minus 2.96, interval minus 5.65 to minus 0.26.
Against the raw current model minus 2.38, interval minus 6.07 to plus 1.24, which
includes zero. The gain is in weeks 2 to 7; in weeks 8, 9 and 10 the current model is
ahead by a hair each week. Intervals: 80% covers 79.9%, 50% covers 49.6%, 90% covers
90.0%.

**Production code on Fantrax scoring, weeks 6, 9 and 10 (780 player-games):** revised
RMSE 8.075 against 8.149, correlation 0.598 against 0.585, same pattern of an early
gain and late parity. The 80% interval covers 74.7% here, lower than on the archive;
three weeks is too few to say whether that is noise or the fumbles and return scores
the archive lacks.

## What this does not establish

- The 2026 advantage is about a third the size of the backtest advantage and absent in
  the most recent three weeks. Six seasons say that is noise. One season cannot say so
  itself.
- Targets were tested on 11 November (`audit/e11_targets.py`) and add nothing. On 689
  receiver-games from this season's Fantrax snapshots, weeks 6, 9, 10 and Tuesday of
  11, targets per game predict next-game receptions slightly worse than receptions per
  game (dMSE plus 0.13, interval minus 0.02 to plus 0.29), and adding them beside
  receptions changes nothing. Projecting catches as targets times a shrunk catch rate
  moves RMSE by 0.004. The feed is complete, 97.8% of pass attempts credited with a
  target, so this is not a data-quality artefact. With four graded weeks the test
  could detect a gain of about 3% in squared error and no smaller.
- It cannot project a player with no games this season. A prior-season component is
  needed before week 1 of 2027.
- The kicker and defence streaming models were not part of this audit.
- The current-model replica omits the host rank term. If that term is good, the
  backtest understates the current model. The Fantrax port check, which runs the real
  code, shows the same ordering.

## What to change in what you have published

- "Opportunity, not points" should become "opportunity first, then points": true for
  running backs, false for quarterbacks after two games.
- Withdraw the significance claims for the recency blend and the quarterback bump.
- Stop describing the opponent coefficient as the model's strongest evidence.
- Any error bar or p-value from a player-level test should be widened by half again
  or dropped.

## Sealed for grading

`forecasts/week11c` is the revised model's week 11, built from Monday's snapshot and
Monday's lines and parameters that have never seen 2026. It was sealed Wednesday
morning after Tuesday's three MAC games, so grade it with and without those six teams.
It disagrees with the published board on 18 of the top 50.

## 16 November: week 11 graded, role-change rule added

Week 11, 260 player-games (fixed population, MAC midweek games included):

| Model | MAE | RMSE | corr | bias |
|---|---|---|---|---|
| Season FP/G | 6.99 | 8.77 | 0.463 | -2.85 |
| v1 (week11b) | 6.89 | 8.92 | 0.451 | -2.02 |
| v2 (week11c) | 6.18 | 8.03 | 0.489 | -0.32 |

v2 minus v1 MSE -14.96 [-24.78, -5.62], team-clustered. 80% band covered 76.5%
(15.0% below, 8.5% above). TE was the one position where v2 was worse (RMSE 4.72 vs 4.41).

Role change (audit/e12_role.py): when last-3 weighted opportunity is at least 1.4x the
season rate, at least 10, and the player has 4+ games, use last-3 volume. On 2015-2025
held out: 463 flagged, bias -2.17 -> +0.25, dMSE -3.27 [-8.10, +0.98], nil elsewhere.
The interval crosses zero; it went in because the bias correction was consistent at every
threshold tried and the rule touches nobody else. Week 12 flags 51 players.

## 23 November: week 12 graded

260 player-games. Season FP/G MAE 7.22 RMSE 8.78 corr 0.523 bias -1.12; week12 (Monday) 6.79 / 8.50 / 0.562 / +1.09;
week12b (Wednesday lines) 6.80 / 8.52 / 0.561 / +1.15. Wednesday re-run was no better: dMSE +0.28 [-0.31, +0.91].
80% band covered 71.5% (14.2% below, 14.2% above): two weeks running under 80% (76.5, 71.5), so the bands look narrow.
Role-change flags (34 with proj > 8): projected 12.0, scored 14.7. One week, but the same direction as the backtest.

## 30 November: week 13 graded, sealed-season summary

Weeks 11 to 13, every sealed v2 forecast, 780 player-games:

| Model | MAE | RMSE | corr |
|---|---|---|---|
| Season FP/G | 7.06 | 8.77 | 0.50 |
| v2 | 6.53 | 8.33 | 0.54 |

Squared error 9.8% lower than season FP/G, dMSE interval [-11.6, -3.6], clear of zero.
v2 beat the baseline in all three weeks and at every position. Calibration by projection
quintile lands within about 1.5 points in every group.

Weak spots carried into the off-season: 80% bands covered 73.8% (13.5% below, 12.7% above),
so they need widening rather than shifting. The top 30 were under-projected (22.1 projected,
23.5 actual), and WRs by 1.3 points a game. Bias by position (proj - actual): QB +0.1,
RB -0.3, WR -1.3, TE -0.7. Weeks 1 to 10 of the sealed record were lost, so the sealed
sample is three weeks.
