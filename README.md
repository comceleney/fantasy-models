# Fantasy and scouting models

- `cbb-fantasy/`: fantasy college basketball projections for a 12-team Fantrax points league. Game-level model with opponent, pace, venue, blowout-minutes and availability adjustments; walk-forward backtest in `BACKTEST.md`.
- `cbb-portal/`: transfer portal evaluation model (box impact + level translation), no fantasy scoring. Method and validation in `METHOD.md`.
- `cfb/`: college fantasy football projections (Fantrax, non-PPR superflex). Sealed weekly forecasts in `cfb/forecasts/`; setup and weekly run in `cfb/README.md`. Needs `CFBD_API_KEY` and `ODDS_API_KEY` set as environment variables.
- `nhl/`: NHL dynasty value model built on MoneyPuck data. Method and validation in `nhl/METHOD.md`.

## Weekly CBB fantasy run

    cd cbb-fantasy
    CBBD_KEY="..." python3 cbb_pull.py          # writes cbb_data/
    python3 -I run.py cbb_data players.csv out YYYY-MM-DD   # players.csv = Fantrax Players export with MIN/FGM/FGA/FTM/FTA/3PTM columns

## Weekly NHL run

    cd nhl
    python3 -I dynasty_model.py     # projections and per-format value -> out/
    python3 -I make_xlsx.py         # rankings workbook

Full sequence, data staging and the league reporting scripts in `nhl/README.md`.
