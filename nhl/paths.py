"""Where this model reads and writes.

Everything resolves from one root. By default that is this directory, so a
fresh clone works with no configuration:

    nhl/
      data/        season files, history pickles, fitted constants
      gamelogs/    per-game CSVs for the current season
      out/         model output (projection pickles, per-format CSVs)
      rosters.json league rosters, written by scripts/parse2.py
      NEWPR.pkl    team power-ranking output, written by pr_new.py

Set NHL_ROOT to keep the data and output somewhere else (a scratch
directory, a mounted volume) without editing any script:

    NHL_ROOT=/scratch/nhl python3 -I dynasty_model.py
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get('NHL_ROOT', Path(__file__).resolve().parent))

DATA     = ROOT / 'data'
GAMELOGS = ROOT / 'gamelogs'
OUT      = ROOT / 'out'

ROSTERS     = ROOT / 'rosters.json'
LEAGUE      = ROOT / 'league.json'   # team names and standings; local only, see league.example.json
POWERRANK   = ROOT / 'NEWPR.pkl'
ROSTER_EVAL = ROOT / 'roster_eval.pkl'

# Scripts join these with a filename, so keep the trailing separator that the
# string form of a directory needs.
DATA_D     = f'{DATA}{os.sep}'
GAMELOGS_D = f'{GAMELOGS}{os.sep}'
OUT_D      = f'{OUT}{os.sep}'


def ensure_dirs():
    """Make the writable directories. Safe to call repeatedly."""
    for d in (DATA, GAMELOGS, OUT):
        d.mkdir(parents=True, exist_ok=True)
