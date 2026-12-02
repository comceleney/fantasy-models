# cfb: college fantasy football projections

Weekly player projections for a Fantrax college fantasy football league: 10 teams, non-PPR, 2QB / 2RB / 3WR / 1TE / 1 flex / K / DST. This folder holds the model behind the Substack board.

The model projects a player from his opportunity (carries, targets and pass attempts per game), shrinks his efficiency toward position averages, and scales the result by what the betting market expects from his team that week. It then reports a projection with an 80% range. Every weekly forecast is sealed with a SHA-256 hash before kickoff and graded afterward, so accuracy claims come from the log rather than from memory.

- `AUDIT.md` describes the current model (v2) and its validation: the full audit, the week 11 to 13 grades, and the changes made each week.
- `METHODOLOGY.md` describes v1, the original model. v2 replaced it in November 2026, and the file is kept only for the record.

## What sets it apart

Four adjustments that standard projections don't make, each measured before it went in.

**True Rush.** College box scores charge a sack to the quarterback as a rushing attempt with negative yards, so pressured quarterbacks look like bad runners and scramblers get buried. True Rush strips sacks out of carries and adds back 6.5 yards per sack. Raw yards per carry falls from 5.25 to 1.65 between the least- and most-sacked quarterbacks; True Rush holds steady at 6.15 to 5.52. (`METHODOLOGY.md`, section 1; `cfbproj/data.py`)

**Usage Spike.** When a player's workload over his last three games runs at least 1.4 times his season rate (at least 10 weighted opportunities, four or more games played), the model projects from the recent workload instead of the season average. On 2015 to 2025 seasons held out, it cut the bias on flagged players from -2.17 points to +0.25. The error interval still crosses zero, so it stays on probation. In week 12, flagged players with projections over 8 points were projected for 12.0 and scored 14.7. (`AUDIT.md`, 16 November)

**Blowout Discount.** A higher betting total raises a team's projections, but only up to 25% above the team's usual scoring. Beyond that, the slope turns negative (0.65 up to that point, -0.22 past it), because heavy favourites pull their starters. (`AUDIT.md`, section 1)

**Worst Offense Rule.** Defensive fantasy scoring is almost all matchup. A defense's own season average predicts its next score at r = 0.065, while its opponent's offensive rank predicts it at r = 0.370. The streaming board picks the defense facing the worst offense and ignores reputation. (`METHODOLOGY.md`, Defense and kicker; `fit_streaming.py`)

## Keys

API keys are never stored in this repo. Scripts read them from environment variables:

- `CFBD_API_KEY`: [CollegeFootballData](https://collegefootballdata.com), for game logs, schedules and archived lines
- `ODDS_API_KEY`: [The Odds API](https://the-odds-api.com), for current spreads and totals

Keep them in a file outside the project folder and load them for the session:

    set -a; . ~/.secrets/cfb.env; set +a

## Weekly run

Each Fantrax export goes in `data/`, which is not committed:

- the Players export goes in `data/snapshots/through-wkNN.csv`
- the DST and kicker exports go in `data/fantrax/defense-wkNN.csv` and `data/fantrax/kickers-wkNN.csv`

The exports follow a naming convention:

- player snapshots are named for the last week they include
- DST and kicker files are named for the week they lead into

Then run, for week `W`:

    python3 build_cfbd_logs.py 2026 W-1         # player game logs, used for defense ratings
    python3 build_team_tables.py 2026 W         # lines, team scoring, kicker team totals
    python3 -c "import os; from cfbproj import odds as O; O.fetch(os.environ['ODDS_API_KEY'], 'data/odds/wkWW_YYYY-MM-DD.json')"
    python3 publish_v2.py W --publish           # projects and seals forecasts/weekWW.csv + .json
    cp board_weekWW_v2.csv board_weekWW.csv
    python3 fit_streaming.py                    # refits the DST and kicker models on every export so far
    python3 make_board_data.py W                # add --final in the last week, --live <export> mid-week
    python3 make_streaming.py
    python3 make_pdf.py                         # board_weekWW.pdf
    python3 make_datawrapper.py                 # CSVs for Datawrapper

**Mid-week updates:** run `publish_v2.py W --publish --variant b --note "..."`. Both versions stay in the log and both get graded.

**Grading the previous week:**

    python3 grade_week.py W-1 data/snapshots/through-wk(W-2).csv data/snapshots/through-wk(W-1).csv

**Injuries:** these are entered by hand in `data/injuries.json` before each run. Out, doubtful, benched and missed-last-game players come off the board.

## Tests

    cd cfb
    pip install -r requirements-dev.txt
    python3 -m pytest

The tests need no API keys or league exports. They run the model on a small made-up week in `tests/fixture_data.py` and compare every number with the stored output in `tests/golden/`, so any code change that moves a projection fails loudly. They also rehash every sealed forecast in `forecasts/` and check the forecast log refuses to overwrite or grade an altered file.

If a change to the projections is intended, run `python3 tests/make_golden.py` to store the new output, and say in the pull request what changed and why.

## Layout

- `cfbproj/`: the library.
  - `model_v2.py`: the projection.
  - `data.py`: loads snapshots and differences them into game lines.
  - `odds.py`: odds pulls and implied team totals.
  - `forecast_log.py`: sealing and verifying forecasts.
  - `model.py`: v1, kept for comparison.
- `fits/`: fitted parameters.
  - `model_v2.json`: shrinkage, the matchup curve, calibration and the role-change rule.
  - `streaming_fit.json`: the DST and kicker fits.
- `forecasts/`: the sealed weekly forecasts. Each `.json` header records the CSV's hash and inputs, so `forecast_log.verify` can confirm a file wasn't edited after it was published.
- `audit/`: the experiments behind v2, e1 through e12, run on held-out 2015 to 2025 seasons.
- **Production scripts:**
  - `publish_v2.py`
  - `grade_week.py`
  - the `make_*` scripts
  - `fit_streaming.py`
  - `build_cfbd_logs.py`
  - `build_team_tables.py`
  - `lookahead_week.py`
  - `lookahead_dst.py`
- **Research and one-off scripts:** the other `fit_*`, `build_*` and `check_*` files. Some of them read a multi-season archive (cfbfastR player stats and a CFBD weekly parquet) that is not in this repo. Set `CFB_ARCHIVE` to its folder or put it in `cfb/archive/`; `paths.py` has the layout.

## Known issues for the off-season

- **80% ranges are too narrow.** Coverage was 76.5% in week 11 and 71.5% in week 12.
- **TE is v2's weakest position.**
- **Listed QBs with no workload** still get about 6 points from the QB calibration intercept. The board's two-position logic guards against it; the model itself doesn't.
- **Two-position players** are valued at their primary position in the forecast. Only the board moves them to their better position.
- **The kicker model** has little predictive power.
