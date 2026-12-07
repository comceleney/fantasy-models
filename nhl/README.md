# NHL dynasty value model

Category-league dynasty valuation for NHL skaters and goalies, built on MoneyPuck
shot-level and season data. Tuned for a (10-team ESPN H2H most-categories,
11 categories, 32-man rosters, 30 keepers), with four other formats scored alongside it.

Method, calibration and the honest validation numbers are in [METHOD.md](METHOD.md).

## Layout

    nhl/
      dynasty_model.py   the model: projections, aging, replacement level, per-format value
      paths.py           where everything reads and writes (override with NHL_ROOT)
      sources.py         finds the MoneyPuck bulk downloads by name
      make_xlsx.py       the rankings workbook
      pr_new.py          League team power ranking (talent and exposure-adjusted)
      sim.py             playoff, bye, finals and title odds
      scripts/           data staging and reporting, see below
      data/              inputs; only the fitted constants and hand-kept ages are committed
      gamelogs/          per-game CSVs for the current season
      out/               everything the model writes
      raw/               MoneyPuck bulk history downloads (not committed)

Paths resolve from `nhl/` by default, so a fresh clone runs with no configuration.
Set `NHL_ROOT` to put the data and output elsewhere.

Run everything with `python3 -I`, the repo convention: the scripts read downloaded
data files, and isolated mode stops a planted module in the data directory from being
imported. Isolated mode also drops the script's own directory from `sys.path`, which is
why each entry point re-adds it on its first lines.

## Weekly run

Current-season files from MoneyPuck go in `data/` (`skaters.csv`, `goalies.csv`,
`teams.csv`, `lines.csv`, `shots_2026.csv`, `goalies_games_2026.csv`); the per-game
logs go in `gamelogs/`.

    cd nhl
    python3 -I scripts/hist_refresh.py    # replace this season's rows in the pickles
    python3 -I scripts/aux.py             # gar.csv and external_ages.csv
    python3 -I dynasty_model.py           # writes out/dynasty_*.csv and the projection pickles
    python3 -I make_xlsx.py               # out/NHL-Dynasty-Model-Rankings.xlsx

`hist_refresh.py` is the weekly path: it rebuilds only the current season's rows in the
history pickles from the files in `data/`, which is all that changes. The full rebuild
from the MoneyPuck bulk archives is a one-time job:

    python3 -I scripts/hist.py  raw/      # history pickles, run this first
    python3 -I scripts/hist2.py raw/      # adds situation splits, overwrites skaters_history.pkl

`hist2.py` must run after `hist.py`, because both write `skaters_history.pkl` and only
the second one carries the 5on5/5on4/4on5 splits. Re-run the pair only when the archive
itself changes.

## League reporting

    python3 -I scripts/parse2.py rosters.txt   # ESPN "League Rosters" page, pasted to a file
    python3 -I scripts/elig.py   rosters.txt   # position eligibility from the same paste
    python3 -I scripts/cv.py                   # measured per-category week-to-week CVs
    python3 -I pr_new.py                       # team ranking -> NEWPR.pkl
    python3 -I sim.py                          # out/Playoff-Odds.csv

    python3 -I scripts/roster_eval.py          # one team, player by player
    python3 -I scripts/pctl.py                 # positional percentiles
    python3 -I scripts/fa2.py                  # best unrostered players, skaters and goalies
    python3 -I scripts/marginal_add.py --healthy   # what one add is actually worth, in category wins
    python3 -I scripts/fa_now.py               # free-agent goalies by current workload
    python3 -I scripts/upd.py                  # standings-to-model diff
    python3 -I scripts/day.py                  # single-day box score against projection

Team names, your own team, and the league's actual category totals live in `league.json`,
which is kept out of the repo. Copy `league.example.json` to `league.json` and fill it in;
`season_totals`, `exposure_totals` and `standings_snapshot` need updating each week.

## Output

`out/dynasty_h2h_daily.csv` and its four siblings rank every modelled player by value, which is
worth in that format's categories measured against replacement level at his own position.
A points-format rank is carried alongside, because the two formats disagree sharply about
peripheral players; the gap is the useful column.

Goalies carry three separate figures, and they answer different questions:

- `g_skill`: his own save work per 1000 shots, team shot quality divided out. The goalie alone.
- `g_defence`: what his club's shot quality adds to or subtracts from his save percentage.
  Not his.
- `g_cat_rate`: what save percentage will actually show, which is the two above combined.

Conflating the first and the third is the mistake this model was rebuilt to stop making.
`g_note` flags goalies whose skill and whose job disagree by more than 25 percentile points
in either direction.

## Data

MoneyPuck, which is the source for every input: season and bulk-history player files, the
shot-level file, per-game logs and the team file. Goals Above Replacement in `gar.csv` comes
from an outside table and is descriptive only, never an input to value.

No API keys. Every input is a file downloaded by hand and dropped in `data/` or `raw/`.
