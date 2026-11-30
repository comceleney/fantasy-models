# Portal evaluation model: method and validation

No fantasy scoring anywhere. Everything is per possession, opponent-adjusted, and graded on players the model had not seen.

## Data

CollegeBasketballData.com, 2020-21 through the current season: every D-I player-season (about 5,000 a year), team season totals, adjusted team ratings, rosters with heights. Player IDs are stable across seasons, so every transfer since 2021 is identifiable (about 4,000 transfers with 200+ minutes at both stops).

The API's 2022-23 adjusted ratings are broken (spread of 3 points instead of 12; Pittsburgh rated No. 1). They are rebuilt from game scores with a ridge offense/defense model. The same method reproduces the API's 2023-24 net ratings at r = 0.9986.

## Rates

Computed against team totals, standard definitions: usage, true shooting, 3PA rate, 3P%, free throw rate, assist rate, turnover rate, offensive and defensive rebound rates, steal rate, block rate, fouls per 40, share of team minutes.

## Box impact (points per 100 possessions)

Fit to team results: a team's opponent-adjusted offense (and defense) relative to its conference should equal the minutes-weighted sum of a function of its players' rates. Conference-season fixed effects mean the weights come from comparing teams that play the same schedule, so competition level does not leak into them.

- Offense rewards efficiency in proportion to usage, punishes turnovers in proportion to usage, and credits assists and offensive rebounding.
- Defense credits defensive rebounds, steals and blocks; fouls are close to neutral.
- Rebounds, blocks, assists, steals and 3PA rate are graded relative to a player's height, and the final number is size-neutral: a 6'9" forward is compared with 6'9" players. Box score plus team data cannot tell you what a center is worth relative to a guard, so the model does not pretend to.
- Held-out seasons (fit on five, scored on the sixth): the players' box impacts explain within-conference team net rating at r = 0.79 to 0.84. Offense r = 0.90 to 0.93; defense r = 0.51 to 0.56. Box-score defense is weak everywhere, and it is the model's weakest piece.

Two versions are kept: `box_impact` (the player's own production, size-neutral) and `national_impact` (adds his team's unexplained rating spread over minutes, BPM-style, so players on very good teams rate higher).

## Translation

For every consecutive pair of seasons (returners and transfers), predict next season's rates, offensive and defensive box impact, and minutes share from: the current-season value, its reliability (minutes), the change in conference strength and teammate quality, separate terms for moving up and moving down, experience, height, usage. Destination context uses only the destination's CURRENT-season rating and conference, which is what a staff knows in April.

Held-out transfer classes (trained only on earlier seasons), error versus the better of "same as last season" and "last season plus the average transfer change":

| Target | 2024-25 class | 2025-26 class |
|---|---|---|
| Box impact | 24% lower | 20% lower |
| Minutes share | 20% lower | 20% lower |
| Usage | 27% lower | 20% lower |
| True shooting | 21% lower | 22% lower |
| 3P% | 19% lower | 20% lower |
| Defensive rebound rate | 13% lower | 18% lower |
| Assist rate | 12% lower | 12% lower |

Calibration by size of move is close to unbiased for the 2024-25 class. For the 2025-26 class the model was about 0.3 points per 100 too pessimistic on big step-ups (low/mid-major to high-major); recent step-up transfers have beaten history.

## The market check

Using only 2025-26 stats, with no knowledge of who entered the portal or who recruited them, the model's top translated candidates from conferences rated +5 or below were the players power-conference programs actually signed:

| Model rank | Now at an SEC, Big Ten, Big 12, ACC or Big East school |
|---|---|
| Top 25 | 64% |
| Top 50 | 52% |
| Top 100 | 46% |
| All 1,072 candidates | 14% |

(Model trained only on transfer classes through 2024-25, so this is out of sample.)

## Known limits

- Defense is box-score defense. Lineup on/off data exists in the API and is the next upgrade for it.
- No injury, eligibility, academics, NIL ask or character information. Seasons on record start in 2020-21, so experience is understated for older players; check eligibility before emailing.
- Minutes share is the least certain projection (average miss about 17 points of share): it depends on a roster the model cannot see.
- Early-season numbers (like the current season in November) are small samples. Build portal boards from complete seasons.
