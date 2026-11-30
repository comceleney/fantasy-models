"""Where the research scripts find data that is not in this repo.

The production pipeline reads only from data/, fits/ and forecasts/ inside cfb/.
The research and one-off fit_* / build_* scripts also read a multi-season archive:
cfbfastR player stats (sportsdataverse) and a CFBD weekly game-log parquet. Point
CFB_ARCHIVE at the folder that holds them, or put them in cfb/archive/:

    archive/
      cfbfastr-data/player_stats/parquet/player_stats_YYYY.parquet
      cfbd/weekly.parquet
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.environ.get('CFB_ARCHIVE', os.path.join(ROOT, 'archive'))
SDV = os.path.join(ARCHIVE, 'cfbfastr-data')
CFBD_WEEKLY = os.path.join(ARCHIVE, 'cfbd', 'weekly.parquet')
FITS = os.path.join(ROOT, 'fits')
