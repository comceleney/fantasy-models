# Fantasy and scouting models

- `cbb-fantasy/`: fantasy college basketball projections for Zack's CBB League (Fantrax). Game-level model with opponent, pace, venue, blowout-minutes and availability adjustments; walk-forward backtest in `BACKTEST.md`.
- `cbb-portal/`: transfer portal evaluation model (box impact + level translation), no fantasy scoring. Method and validation in `METHOD.md`.
- `cfb/`: college football fantasy projection model (add from its own chat).
- `nhl/`: NHL dynasty value model. Category-league valuation for skaters and goalies on MoneyPuck
  shot-level data, with aging curves, replacement level by position, a three-way goalie decomposition
  and a stochastic matchup simulation. Method and validation in `METHOD.md`.

API keys are read from environment variables (`CBBD_KEY`) and are never stored in this repo. The NHL
model needs no key: every input is a MoneyPuck file downloaded by hand.

## Weekly CBB fantasy run

    cd cbb-fantasy
    CBBD_KEY="..." python3 cbb_pull.py          # writes cbb_data/
    python3 -I run.py cbb_data players.csv out YYYY-MM-DD   # players.csv = Fantrax Players export with MIN/FGM/FGA/FTM/FTA/3PTM columns

## Weekly NHL run

    cd nhl
    python3 -I dynasty_model.py     # projections and per-format value -> out/
    python3 -I make_xlsx.py         # rankings workbook

Full sequence, data staging and the Delve reporting scripts in `nhl/README.md`.
