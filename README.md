# Fantasy and scouting models

Projection models for college football, college basketball and NHL dynasty fantasy leagues, plus a college basketball transfer portal evaluation model. Every headline number below comes from data the model had not seen: held-out dates, held-out seasons, or forecasts sealed before kickoff.

## What sets these models apart

**They show their work, misses included.** Football forecasts are sealed with a SHA-256 fingerprint before kickoff, graded against actual scores afterward, and every grade stays in the repo, bad weeks too. Each model documents where it falls short: the football ranges run narrow, the best players are under-projected, and results that did not hold up statistically are labeled that way rather than left out.

**Every headline number comes from data the model never saw.** Held-out games, held-out seasons, or forecasts sealed in advance. Nothing in the status table below is an in-sample fit.

**They fix data problems that standard models ignore.** College box scores count sacks as quarterback runs; the football model strips them out (True Rush). Heavy favourites pull their starters, so their players are marked down (Blowout Discount). A defense's opponent predicts its fantasy score far better than its own record (the Worst Offense Rule). The portal model estimates how a player's production carries over to a new level of competition, then checks that against where players actually signed.

**They cover markets the big sites underserve.** College fantasy football and basketball get far less serious modeling than the NFL, and the transfer portal model serves college staffs as well as fantasy players.

The core approach, projecting from opportunity and adjusting for matchup and betting lines, is standard good practice. The edge over the simplest benchmark is real and modest, roughly 8 to 10%. The difference is in how the models are tested and how openly they report.

## Model status

| Model | What it does | How it was tested | Headline result | Last updated |
|---|---|---|---|---|
| [`cfb/`](cfb/) | Weekly college fantasy football projections (non-PPR, superflex) with 80% ranges. Signature adjustments: True Rush, Usage Spike, Blowout Discount and the Worst Offense Rule ([details](cfb/README.md#what-sets-it-apart)) | Forecasts sealed with a SHA-256 hash before kickoff, then graded against actual scores | Weeks 11 to 13 (780 player-games): **9.8% lower mean squared error** than season points per game, and better at every position | Dec. 2026 |
| [`cbb-fantasy/`](cbb-fantasy/) | Game-level college basketball fantasy projections with opponent, pace, venue, blowout-minutes and availability adjustments | Walk-forward: every input fit only on games before the date being projected; graded on held-out dates | 4,990 held-out player-games: **7.6% lower average error** than season points per game (6.29 vs. 6.81); 80% ranges covered 80.1% | Nov. 2026 |
| [`cbb-portal/`](cbb-portal/) | Rates transfer candidates and translates their production to a new level of competition | Trained only on earlier seasons, then scored on the 2024-25 and 2025-26 transfer classes | **20 to 24% lower error** on box impact than the better of two simple baselines. Of the model's top 25 low- and mid-major candidates, 64% signed with power-conference programs | Nov. 2026 |
| [`nhl/`](nhl/) | Dynasty value rankings for skaters and goalies under several scoring formats | Every blend weight fit leave-one-out against later games or seasons | Calibration constants and their validation in `nhl/METHOD.md`. League-level checks rest on 10 teams, so they are reported with that caveat | Nov. 2026 |

Where each result is documented and reproduced:

- **cfb:** `cfb/AUDIT.md` has the full audit and the weekly grades. `cfb/forecasts/` holds every sealed forecast, and `grade_week.py` regrades any week from the log. A forecast file that was edited after sealing fails its hash check and is not scored.
- **cbb-fantasy:** `cbb-fantasy/BACKTEST.md`, produced by `backtest.py`.
- **cbb-portal:** `cbb-portal/METHOD.md`, including the out-of-sample market check.
- **nhl:** `nhl/METHOD.md`.

## Data sources

No raw source data is stored in this repo. The models download it or read local exports, and only derived outputs (fitted parameters, ratings, sealed projections) are committed.

| Source | Used for | Models |
|---|---|---|
| [CollegeFootballData.com](https://collegefootballdata.com) | Player game logs and betting lines | `cfb/` |
| [CollegeBasketballData.com](https://collegebasketballdata.com) | Game-by-game box scores, team ratings, player seasons since 2020-21 | `cbb-fantasy/`, `cbb-portal/` |
| [The Odds API](https://the-odds-api.com) | Point spreads and totals, converted to implied team scoring | `cfb/` |
| [cfbfastR](https://cfbfastR.sportsdataverse.org) (SportsDataverse) | Multi-season archive of player stats, rosters, schedules and historical lines, used in research and backtests | `cfb/` |
| [MoneyPuck.com](https://moneypuck.com) | All NHL skater, goalie and team inputs | `nhl/` |
| [Fantrax](https://www.fantrax.com) | League player exports, used for fantasy scoring and rostered status | `cfb/`, `cbb-fantasy/` |
| ESPN Fantasy | League roster pages for the league reporting scripts (local only) | `nhl/` |

Player birthdates in `nhl/data/manual_ages.csv` come from Wikipedia, Hockey-Reference and Neutral Zone, cited row by row.

Data provided by CollegeFootballData.com and CollegeBasketballData.com. NHL data from MoneyPuck.com.

## Setup

Python 3.11 or later; the football model's versions are pinned and tested on Python 3.13. Each model folder has its own `requirements.txt`:

    pip install -r cfb/requirements.txt

API keys are never stored in this repo. The football model reads `CFBD_API_KEY` and `ODDS_API_KEY`, and the basketball models read `CBBD_KEY`, all from environment variables. League exports from Fantrax and ESPN are not included. Each model's README says where they go.

## Tests

The football model has 21 automated tests that need no API keys or league data:

    cd cfb
    pip install -r requirements-dev.txt
    python3 -m pytest

They run the model on a small made-up week and compare every number with stored output, so a change that moves any projection fails. They also rehash every sealed forecast. Details in `cfb/README.md`. The other three models do not have tests yet.

## Weekly CBB fantasy run

    cd cbb-fantasy
    CBBD_KEY="..." python3 cbb_pull.py          # writes cbb_data/
    python3 -I run.py cbb_data players.csv out YYYY-MM-DD   # players.csv = Fantrax Players export with MIN/FGM/FGA/FTM/FTA/3PTM columns

## Weekly NHL run

    cd nhl
    python3 -I dynasty_model.py     # projections and per-format value -> out/
    python3 -I make_xlsx.py         # rankings workbook

Full sequence, data staging and the league reporting scripts in `nhl/README.md`. The football weekly run is in `cfb/README.md`.

## How these were built

Designed, tested and maintained by Connor McEleney. The code was written with Claude, an AI coding assistant, under my direction: I chose the questions, the methods and the validation standards, reviewed the results, and decided what shipped.

## Rights

© 2026 Connor McEleney. All rights reserved. This code is shared for review. No license is granted to copy, modify, or redistribute it.
