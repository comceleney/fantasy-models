# Fantasy and scouting models

Projection models for college football, college basketball and NHL dynasty fantasy leagues, plus a college basketball transfer portal evaluation model. Every headline number below comes from data the model had not seen: held-out dates, held-out seasons, or forecasts sealed before kickoff.

## Model status

| Model | What it does | How it was tested | Headline result | Last updated |
|---|---|---|---|---|
| [`cfb/`](cfb/) | Weekly college fantasy football projections (non-PPR, superflex) with 80% ranges | Forecasts sealed with a SHA-256 hash before kickoff, then graded against actual scores | Weeks 11 to 13 (780 player-games): **9.8% lower mean squared error** than season points per game, and better at every position | Nov. 2026 |
| [`cbb-fantasy/`](cbb-fantasy/) | Game-level college basketball fantasy projections with opponent, pace, venue, blowout-minutes and availability adjustments | Walk-forward: every input fit only on games before the date being projected; graded on held-out dates | 4,990 held-out player-games: **7.6% lower average error** than season points per game (6.29 vs. 6.81); 80% ranges covered 80.1% | Nov. 2026 |
| [`cbb-portal/`](cbb-portal/) | Rates transfer candidates and translates their production to a new level of competition | Trained only on earlier seasons, then scored on the 2024-25 and 2025-26 transfer classes | **20 to 24% lower error** on box impact than the better of two simple baselines. Of the model's top 25 low- and mid-major candidates, 64% signed with power-conference programs | Nov. 2026 |
| [`nhl/`](nhl/) | Dynasty value rankings for skaters and goalies under several scoring formats | Every blend weight fit leave-one-out against later games or seasons | Calibration constants and their validation in `nhl/METHOD.md`. League-level checks rest on 10 teams, so they are reported with that caveat | Nov. 2026 |

Where each result is documented and reproduced:

- **cfb:** `cfb/AUDIT.md` has the full audit and the weekly grades. `cfb/forecasts/` holds every sealed forecast, and `grade_week.py` regrades any week from the log. A forecast file that was edited after sealing fails its hash check and is not scored.
- **cbb-fantasy:** `cbb-fantasy/BACKTEST.md`, produced by `backtest.py`.
- **cbb-portal:** `cbb-portal/METHOD.md`, including the out-of-sample market check.
- **nhl:** `nhl/METHOD.md`.

## Setup

Python 3.11 or later. Each model folder has its own `requirements.txt`:

    pip install -r cfb/requirements.txt

API keys are never stored in this repo. The football model reads `CFBD_API_KEY` and `ODDS_API_KEY`, and the basketball models read `CBBD_KEY`, all from environment variables. League exports from Fantrax and ESPN are not included. Each model's README says where they go.

## Weekly CBB fantasy run

    cd cbb-fantasy
    CBBD_KEY="..." python3 cbb_pull.py          # writes cbb_data/
    python3 -I run.py cbb_data players.csv out YYYY-MM-DD   # players.csv = Fantrax Players export with MIN/FGM/FGA/FTM/FTA/3PTM columns

## Weekly NHL run

    cd nhl
    python3 -I dynasty_model.py     # projections and per-format value -> out/
    python3 -I make_xlsx.py         # rankings workbook

Full sequence, data staging and the league reporting scripts in `nhl/README.md`. The football weekly run is in `cfb/README.md`.

## Rights

© 2026 Connor McEleney. All rights reserved. This code is shared for review. No license is granted to copy, modify, or redistribute it.
