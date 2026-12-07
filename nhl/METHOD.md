# Method and validation

What this model does, what each constant was measured against, and where it is weak. The
validation numbers here are the leave-one-out ones, not the in-sample ones.

## The shape of it

Every quantity is a blend of this season's evidence and a prior, weighted
`w = n/(n + K)`. Every `K` is measured out of sample rather than assumed. The project's
original central error was treating a category's year-over-year stability `r` as if it
were the optimal blend weight; those are different quantities, and conflating them
over-trusted noisy categories and under-trusted stable ones.

Cross-season and within-season calibration are also different targets, and the model fits
them separately. Role categories need almost no shrinkage within a season: time on ice
reaches half signal in 1.5 games, faceoffs in 3. Scoring needs far more: goals 99 games,
blocks 148.

    BLEND (K games to half signal, within season)
    TOI 1.5   FOW 3    PPTOI 3    PKTOI 6    HIT 13.5   SOG 30   xGsh 30
    PIM 40    A 45.5   PPP 46     TK 50      A2 60      SHP 90   G 99     BLK 148

Finishing, meaning goals minus expected goals, is the least stable thing a skater does:
`K_FINISH = 550` shots to reach half signal, against a year-over-year r of 0.229. Twenty-seven
games of it is mostly noise, which is why a hot or cold finishing streak barely moves a
projection.

## Aging

Curves are fitted by the delta method, comparing the same players across consecutive
seasons. That conditions on survival, so the curves understate decline: a player who falls
off a cliff leaves the sample instead of appearing in it. Read them as a floor on decline,
not an estimate of it. Every curve is extended to zero at age 44 by continuing its observed
per-year decay, because `np.interp` otherwise holds the last fitted point flat forever and
hands 40-year-olds their age-36 value.

**There is deliberately no goalie aging curve.** Across 838 consecutive-season pairs, goalie
save work declines at every age from 21 onward, with no peak to fit. A curve through that
would be fitting the absence of a shape.

Ages are exact to the day where a birth date exists, measured to February 1 of the season's
back half. Where only an integer age exists it is treated as a truncation and half a year is
added: checked against 734 players carrying both, an integer age differs from the exact one
by Uniform[0,1), mean 0.530 and sd 0.301, so `+0.5` lands within four months. Last resort is
first NHL season plus the measured median debut age of 23.05. Nothing is imputed from a pool
median, and no player inside the top 400 currently carries an estimated age.

## Goalies

A goalie's save percentage is three things added together, and most of it is not his:

    p_SVP = league average + club (the shot quality he faces) + skill (his own work)

`skill` is goals saved above expected per 1000 shots with faced shot quality divided out.
It is public work, not original here: MoneyPuck and Evolving-Hockey have published GSAx per
unit for years. What is specific to this model is the `K_GOALIE = 9000` shots calibration and
the three-way split being carried through to value as separate columns.

9000 shots is a lot, which is the point. Save work is the least year-over-year stable
quantity the model tracks, so nine weeks of it, roughly 270 to 530 shots, is two to six
percent of the evidence and the blend barely moves. That is correct behaviour and it is also
the model's most counter-intuitive output: a goalie can lead the league in save work this
season and sit 39th in projected skill.

Team-level inputs are pooled too, because the live spread was wider than the full-season
spread, which is proof of noise rather than of spread. Faced shot quality reaches half signal
at 22 team games, shots faced per game at 24.

Start share is a three-way blend of this season's recency-weighted starts (half-life 3 team
games), career history discounted at 0.06 games per career game, and a 40-team-game league
prior at 0.42. Before that fix the model gave Hellebuyck 21.6 starts and a backup 54, with
corr(share, GP) = 0.979, which is to say it was reading the past rather than projecting. Team
shares are then water-filled to sum to 1.0 and capped at `SHARE_CAP = 0.78`, the
league-leading workload from 2022 to 2025 and the 95th percentile since 2008. Without the
water-fill 9 percent of all NHL starts were silently discarded; without the cap, normalizing
handed one goalie 78 starts because his team had exactly one qualifying goalie.

Rate categories are workload-weighted, because a 20-start goalie and a 47-start goalie do
not contribute equally to a save-percentage column.

**A removed term, recorded so it is not re-added.** Rebound control was tested and dropped:
r = -0.110 against next-season save work, joint slope -0.055, and 94 percent of the league
came out negative, which means it was mis-centred as well as backwards.

## Value

Value is worth in a format's categories against replacement level at the player's own
position. Two different pools do two different jobs, and merging them is a mistake: the
z-score baseline is everyone rostered, while replacement level is the last startable player
at that position. Pool multipliers are 1.45 for skaters and 2.05 for goalies.

Positional baselines come from the actual starting requirement. The league starts 3C/3LW/3RW/6D/
6UTIL/2G, and an earlier version had 5 defence slots rather than 6, which made replacement
level on defence 14 players too shallow and undervalued every defenceman in the league.

Goals Above Replacement from the external table is carried as `gar`, `gar_off`, `gar_def` and
`gar_regress`, and is **descriptive only**. It never enters value. It is useful as a
regression signal, which is a different job from being a projection input.

Joins are on `playerId` only, never on name. The model strips diacritics, so a name join
silently drops Brandsegg-Nygård and everyone like him. That bug has been found twice.

## Position eligibility

Two different things are called a player's position and the model needs both.

MoneyPuck carries one `position` per player, which is where he mostly lines up. The host
site carries *eligibility*, which is every slot it will let a manager put him in, and it
is frequently broader. Measured across 325 rostered players carrying both: the site
grants multi-position eligibility to **15.1 percent** of them, which MoneyPuck cannot
express at all, and for **10.5 percent** the site's eligibility does not include
MoneyPuck's position at all.

Value and projections use MoneyPuck's position, which is right, because what matters
there is how a player is deployed. Lineup construction must use the site's eligibility,
because that is the constraint a manager actually faces. Getting this backwards has a
specific and nasty failure mode: a roster whose third left wing is a MoneyPuck centre
reads one man short at left wing, the lineup builder leaves that slot empty, and then
*every* free agent at that position appears to add several category wins for filling a
hole that does not exist. On this league that artifact was worth a spurious +3.3 category
wins of 99, roughly four times the largest real skater upgrade available.

`scripts/elig.py` reads eligibility off the same roster page `parse2.py` already parses
and stores it in `rosters.json["E"]`. `pr_new.py` and `scripts/marginal_add.py` use it
when present and fall back to MoneyPuck positions with a printed warning when it is not.

## Exposure

The largest unmodelled term is not talent, it is games actually played. Measured as the
team's actual season total divided by its projected per-day rate, separately for skaters and
goalies, the spread is 1.36x across skaters and 2.35x across goalies, and it correlates +0.77
with transaction count. A manager who sets a lineup daily beats an equal roster that does not.

Exposure has no independent measurement here: the daily lineups it would be validated against
are in no file this model can read. Leave-one-out correlation with actual production is
**+0.58**, against +0.81 in sample. An earlier +0.86 was quoted in error, because time on ice
and saves are fit exactly by construction (residual 5e-05) and including them made the check
partly circular.

## Simulation

Matchups are a stochastic round robin over measured per-category week-to-week coefficients of
variation, 20,000 seasons. The deterministic version it replaced inflated the spread in team
talent by 2.7x, from a corrected 0.18 to 0.49.

The bootstrap resamples whole NHL games rather than player-games, because players on one team
share a game and independence understates team-week variance by 30 to 105 percent. Measured
cluster variance inflation factors: goals 1.30, shots 2.05, hits 1.65, blocks 1.60.

## What this model cannot do

- **n = 10 teams.** Every team-level reading is fragile. Of 11 per-category correlations
  between projection and production, only faceoffs survives a Holm correction for multiple
  comparisons. Talent against production is +0.345 with a 95 percent interval of
  [-0.36, +0.80] and p = 0.33. That interval includes zero, and any claim that a category
  "has no predictive power" is over-reading a wide interval on a tiny sample.
- **No zone-entry or RAPM data**, so possession driving is proxied by on-ice expected-goals
  share, which is mostly a team reading for forwards.
- **No quality-of-competition adjustment.**
- **No uncertainty intervals on ranks.** The ranks are point estimates and should not be read
  to one place.
- **Survivorship in the aging curves**, as above.
- **No in-season injury model.** A player on IR with games played keeps his value and loses
  only near-term games; a player with no games at all scores as zero everywhere, which
  understates him rather than describing him.
