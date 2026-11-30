# Fantasy and scouting models

- `cbb-fantasy/`: fantasy college basketball projections for Zack's CBB League (Fantrax). Game-level model with opponent, pace, venue, blowout-minutes and availability adjustments; walk-forward backtest in `BACKTEST.md`.
- `cbb-portal/`: transfer portal evaluation model (box impact + level translation), no fantasy scoring. Method and validation in `METHOD.md`.
- `cfb/`: college football fantasy projection model (add from its own chat).
- `nhl/`: NHL dynasty value model (add from its own chat).

API keys are read from environment variables (`CBBD_KEY`) and are never stored in this repo.

## Weekly CBB fantasy run

    cd cbb-fantasy
    CBBD_KEY="..." python3 cbb_pull.py          # writes cbb_data/
    python3 -I run.py cbb_data players.csv out YYYY-MM-DD   # players.csv = Fantrax Players export with MIN/FGM/FGA/FTM/FTA/3PTM columns
