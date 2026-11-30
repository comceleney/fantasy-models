# Methodology

## What the model does

It projects fantasy points from **opportunity** rather than from past fantasy
points. Volume persists week to week; efficiency mostly does not. So carries,
targets and dropbacks are carried forward close to face value, while yards per
carry, yards per target and touchdown rates are shrunk hard toward position means
using a Bayesian prior whose weight is set per rate type.

Three specific corrections do most of the work.

### 1. Sacks are not rushing attempts

NCAA box scores charge a sack to the quarterback as a rushing attempt with negative
yards. Uncorrected, this makes every pressured quarterback look like a bad runner
and buries the scrambling quarterbacks who are the most valuable players in the
format.

Measured across quarterbacks grouped by sacks per game, raw yards per carry falls
from **5.25 to 1.65** from the least to most sacked quartile. After stripping sacks
from carries and adding back 6.5 yards each, the same figure stays flat between
**6.15 and 5.52**. The correlation between sack rate and apparent rushing efficiency
drops from **−0.384 to −0.073**.

### 2. A receiver target is worth 1.53 running-back carries

Fantasy points per opportunity, measured on this scoring system with no points per
reception:

| opportunity | FP each | relative to an RB carry |
|---|---|---|
| WR target | 1.280 | 1.53 |
| TE target | 1.132 | 1.35 |
| WR carry | 1.055 | 1.26 |
| RB target | 0.880 | 1.05 |
| RB carry | 0.839 | 1.00 |
| QB carry | 0.746 | 0.89 |
| QB pass attempt | 0.482 | 0.57 |

Target volume is systematically undervalued in non-PPR formats because managers
reason about receptions rather than about the yards and touchdowns a target buys.

### 3. Opponent strength is measured leave-one-out, and the effect size is measured too

A defense is rated by what it allowed versus what those same players produced in
their *other* games, which removes the circularity of judging a defense by the
schedule it played. The rating is fantasy points allowed above expectation per
player-game, shrunk toward neutral by a prior of **9 player-games** and expressed in
standard deviations so the number means the same thing in any league and in any week.

How far a projection should move for a given opponent is measured, not assumed, on
**186,754 FBS player-games from 2014 to 2026**. Every input uses only games played
before the game being predicted. The answer is **10.6% per standard deviation of
defense rating**, fit leave-one-season-out, and the effect is monotonic across all
ten deciles of opponent strength:

| opponent decile | defense rating | expected | actual | ratio |
|---|---|---|---|---|
| softest | +2.88 | 7.29 | 8.48 | 1.16 |
| 9th | +1.45 | 7.45 | 8.22 | 1.10 |
| 5th | −0.19 | 7.55 | 7.45 | 0.99 |
| 2nd | −2.28 | 7.95 | 6.80 | 0.86 |
| toughest | −3.75 | 8.14 | 6.38 | 0.78 |

The same coefficient, fit independently on this league's five held-out weeks, is
**+0.104 ± 0.025** against the **+0.107** measured on 13 seasons. Two samples sharing
no data agree to three decimal places.

The host platform's published defensive rank gets a second, smaller weight of **5.0%
per standard deviation**. It is an independent reading of the same quality, built on
full team defensive statistics including games against players this model never sees,
and both terms stay significant with the other in the regression. Its weight was set
leave-one-week-out.

This replaced a hand-drawn step function on that published rank, which held 82% of
the field at a flat 0.96 and ran to 1.26 against the worst defenses. Scored on the
same 186,754 games, that curve was **worse than applying no opponent adjustment at
all**, and the smooth measured form captures roughly four times as much of the
available signal. See *Where this got it wrong* below.

### 4. Efficiency is shrunk by a weight that was fit, not guessed

Every efficiency rate is estimated as `(player total + w × position average) /
(player opportunities + w)`. The weight `w` is in opportunities: a prior of 300
carries means a running back with 100 carries is projected one quarter on his own
yards per carry and three quarters on his position's.

Each weight is fit on **271,277 player-games** by the use the model puts the rate to:
estimate it from a player's earlier games, predict the next game's yards or scores as
that rate times the volume he actually got, keep the weight that predicts best,
leave-one-season-out. The chosen weight is stable across every level of accumulated
volume.

| rate | fitted weight | pure position average instead |
|---|---|---|
| yards per carry, RB | 200 carries | 1.0% worse |
| yards per attempt, QB | 300 attempts | 1.9% worse |
| yards per reception | 40 receptions | 1.8% worse |
| rushing TD rate, RB | 300 carries | 0.5% worse |
| receiving TD rate | 100 receptions | 0.3% worse |
| passing TD rate | 500 attempts | 0.9% worse |
| interception rate | 500 attempts | 0.04% worse |
| fumble rate | 1,200 touches | 0.04% worse |

The right-hand column is the honest finding. Single-game efficiency is close to pure
noise. A quarterback's own interception rate and his own fumble rate carry so little
signal that discarding them entirely and using the position average costs under a
twentieth of a percent. These weights are four to eight times heavier than the values
they replaced, which were guesses made on six weeks of one league.

Receiving rates are fit per reception and converted to per target at a 62% catch rate,
because the 13-season source does not record targets usably: the targeted receiver is
named on about a fifth of incompletions and never on completions.

### 5. A player's own history beats a league average as a prior

Every efficiency rate is shrunk toward a prior because a handful of games cannot pin
it down. The league mean is a weak prior: it says nothing about the specific player.
Where prior seasons exist, each player's own history, itself shrunk toward the league
by how much history there is, replaces it.

Two measurements set how much this is worth. Year-over-year correlation of points per
game is **0.73**. Within a single season, the first three weeks against the rest of
that season is **0.70**. A full prior season therefore carries roughly the same signal
as three weeks of the current one, which means the benefit is large in September and
close to zero by October.

The two parameters controlling it, the weight on a player's history and the weight on
his historical volume, are the only two in the model still set by hand. Both are flat
across a wide range and neither has been fit on data outside the weeks it is scored
on, so neither is claimed as measured.

## Validation

Walk-forward: for each week, the model is built only on data through the prior week
and then predicts the unseen week. Five held-out weeks, 6,708 player-games.

| | correlation | RMSE | MAE | bias |
|---|---|---|---|---|
| **model** | **0.590** | **6.35** | **4.68** | −0.27 |
| season points per game | 0.512 | 7.23 | 5.09 | −0.39 |
| last-3-game average | 0.506 | 7.32 | 5.14 | −0.36 |

The model beats both baselines in **every** held-out week, by correlation:

| week | model | season FP/G | last 3 |
|---|---|---|---|
| 2 | 0.582 | 0.420 | 0.413 |
| 3 | 0.602 | 0.527 | 0.521 |
| 4 | 0.602 | 0.541 | 0.532 |
| 5 | 0.592 | 0.562 | 0.557 |
| 6 | 0.569 | 0.562 | 0.541 |

### Does it add anything on top of the free column?

Regressing actual points on season FP/G alone and then on season FP/G plus the
model: R² rises from **0.263 to 0.355**, and the model coefficient is **0.819 ±
0.052**, comfortably significant. The model is not a repackaging of the baseline.

### Where the edge is concentrated

| games played | n | model RMSE | baseline RMSE | model r | baseline r |
|---|---|---|---|---|---|
| 1-2 | 3,274 | **6.25** | 7.68 | **0.593** | 0.467 |
| 3 | 1,468 | 6.38 | 6.91 | 0.587 | 0.539 |
| 4 | 1,268 | 6.53 | 6.63 | 0.598 | 0.599 |
| 5 | 683 | 6.44 | 6.76 | 0.562 | 0.547 |

The advantage is largest on thin samples, which is exactly the waiver-wire and
breakout population. By four games of history the free column has caught up on
correlation, and the model's remaining edge there is in calibration rather than
ranking.

### Board precision

The decision-relevant metric. Each method is ranked by its own value over
replacement, using one selection rule, and scored on how many of its top picks
actually cleared replacement at their position.

| picks | model | season FP/G | last 3 |
|---|---|---|---|
| top 10 | **72.0%** | 58.0% | 58.0% |
| top 30 | **60.0%** | 43.3% | 42.0% |
| top 50 | **56.0%** | 34.8% | 34.0% |

Base rate: **18.5%**. The margin widens with depth, which is where a projection
system should earn its keep.

### Defense and kicker

Kickers project well: correlation **0.739** on the first blind week, with the top
ten projected averaging 8.6 against 8.6 actual.

Defensive scoring is almost entirely matchup. Week-to-week correlation of DST
fantasy scores ran **+0.154, −0.010, +0.188**. A defense's own season average
against its next-week score is **r = 0.065**; its opponent's offensive rank against
that same score is **r = 0.370**. The practical rule is to stream the defense facing
the worst offense and ignore the defense's reputation. The fitted model is
`1.63 + 0.286 × own FP/G + 0.098 × opponent offense rank`, R² 0.167, which improves
leave-one-week-out RMSE from 11.24 to 9.01.

## Data integrity

Weekly game logs are reconstructed by differencing cumulative exports and audited
against the cumulative points column: **99.97%** of players reconcile on games
played and **96.5%** to the cent. Every unexplained residual is a return touchdown
or a two-point conversion, neither of which is expressible from the volume columns
or predictable in advance.

Scoring rules were derived empirically from the data rather than assumed, and
verified row by row. One worked example: interceptions were initially inferred at
−4 from a single quarterback's line that turned out to contain a lost fumble as
well. Checking all 143 quarterbacks returned an implied value of exactly −2.00.

The opponent effect and the shrinkage weights are fit on a separate 13-season
play-by-play source, 271,277 player-games, which required four corrections before it
could be used at all:

- **Roles are inverted on 18% of touchdown passes.** The quarterback is written into
  the receiver column and his receiver into the passer column. Quinn Ewers' 2024 came
  out as 18 catches, 376 yards and 18 receiving touchdowns, which were his 18
  touchdown passes. Before the fix, 69% of quarterback seasons with 150 or more
  attempts carried phantom receiving touchdowns; after it, 4%. The tell is a known
  passer sitting in the receiver column, **not** the touchdown being credited to the
  passer, which happens on 43% of correctly labelled touchdown passes.
- **Touchdown flags are missing from recent seasons.** 13% of 2025 passing touchdowns
  and all of 2026's carry no touchdown row, and fall back to geometry: a pass gaining
  at least the distance to the goal line scored. On seasons where both exist the two
  agree on 99.8% of plays.
- **The week field merges games.** 119 team-weeks in 2026 alone contain two games, so
  grouping on week produces lines like 67 attempts for 767 yards. Rows are keyed on
  game instead.
- **The team column names the defending team** on interception, sack and fumble rows,
  which splits a quarterback's picks into a phantom player-season under his opponent's
  name. Team is taken from each player's own offensive rows.

After these, every season's passing touchdown total matches its receiving touchdown
total within 2%, as it must. Known residual gaps: play-level passing yardage runs
roughly 7% short of published season totals, and at least one nine-overtime game is
duplicated in the source. Neither affects a shrinkage weight, which depends on the
ratio of between-player spread to within-player noise rather than on the scale.

## What this cannot claim

- **No injury, snap-count, route-participation, depth-chart or red-zone data.**
  The only snap proxy is quarterback dropback share. This is the single largest gap
  against commercial products.
- **Per-player error is about 6.5 points at one standard deviation.** Any gap
  smaller than roughly 3 points between two players at the same position is a tie,
  and should be presented as a tie. Most start/sit questions fall inside that band.
- **Quarterback variance is irreducible here.** Quarterbacks projected 18+ came in
  at −0.97 against a ±3.59 interval on the blind week; 21% busted under 10 points
  and 26% went over 25. The center of the distribution is right and the distribution
  is wide.
- **The model sits at 79.3% of the achievable ceiling.** Split-half reliability on
  this data gives a single-game repeatability of 0.554, so the best correlation any
  system could reach is **0.744**. Nearly half of weekly scoring variance is
  irreducible noise. Remaining gains need inputs this data does not contain, not
  better modeling.
- **Five held-out weeks is a short record.** Calibration slopes have moved week to
  week. Recency weighting, position-specific defense ratings, a quarterback form
  blend, and red-zone usage were each tested and each failed out-of-sample. Red-zone
  usage was predicted to be one of the two largest available gains and delivered
  **+0.0004 R²** on 82,402 player-games, with the wrong sign once volume was
  controlled for.
- **Strength of schedule is not retroactive.** Games already played are not
  reweighted for opponent quality.
- **FCS opponents are pooled.** All unrated opponents share one profile, backed out
  at roughly 10.3 points and 211 yards allowed per game.
- **Prior-season exports carry current team labels.** Fantrax re-keys historical
  stats to present rosters, so a player's school in a prior-season export is where he
  plays now. Transfers cannot be identified from this data, which blocks one obvious
  refinement of the historical prior.
- **Calibration is league-specific.** The slopes are fit to one scoring system. A
  different league requires a refit before the numbers mean anything.

## Where this got it wrong

The opponent adjustment and the shrinkage weights were both replaced after being
measured rather than assumed, and the record of the swap is worth keeping in full
because it cuts both ways.

**The case for the change is out of sample.** On 186,754 games neither rule had seen,
the retired step curve scored worse than making no opponent adjustment at all, and
the measured form captures about four times as much of the available signal. The
retired shrinkage weights were four to eight times too light.

**The case against it is in sample.** On the five held-out weeks of this league, where
the retired curve had been hand-tuned after two bad start/sit calls, the rebuilt model
is a hair worse on point accuracy. Restricted to the 6,131 player-weeks that both
versions project:

| | correlation | RMSE | top 10 | top 30 | top 50 |
|---|---|---|---|---|---|
| retired rules | 0.583 | **6.53** | 72.0% | 60.0% | 52.8% |
| rebuilt rules | 0.580 | 6.55 | 72.0% | 60.0% | **56.0%** |

Correlation and RMSE are flat to very slightly worse. Board precision at 50 picks is
3.2 points better, the top 10 and top 30 are identical, and 577 more players get a
usable projection. The headline RMSE in the validation table above improves from 6.48
to 6.35, but **most of that is the larger sample**, not better predictions: the heavier
priors lift low-volume players above the reporting threshold and those players are
easier to predict.

Two specific prior errors in this model's history are worth recording. The matchup
curve over-rewarded soft defenses, which produced the single worst call of the season:
a Marshall and Coastal Carolina "shootout" where two projected starters came in 51
points below projection combined. And a 1.3-point projection gap between two
quarterbacks was called noise and then allowed to drive a start/sit decision anyway,
costing 7.4 points in a week won by 8.26.

## Before charging for access

1. Publish forecasts before kickoff and let the log accumulate. Five weeks is a
   demonstration; a season is a record.
2. Check the data provider's terms. This runs on exports from a platform whose
   redistribution rights have not been established, and that is a question for
   their terms of service, not an assumption to make.
3. Refit per league, or restrict the product to one scoring system and say so.
