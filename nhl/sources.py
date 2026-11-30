"""Finding the MoneyPuck files the history builders need.

MoneyPuck's bulk downloads arrive as CSVs or zips whose names vary a little by
route (a browser download, an API pull, a file picked out of an archive). The
builders therefore ask for a file by pattern rather than by exact name, and
search one raw directory recursively.

Put the downloads anywhere under one directory and pass it as argv[1]:

    nhl/raw/
      skaters_2008_to_2024.csv     https://moneypuck.com/moneypuck/playerData/...
      goalies_2008_to_2024.csv
      teams_2008_to_2024.csv
      skaters_2025.csv             the season before the current one
      goalies_2025.csv

The current season's files live in data/ (skaters.csv, goalies.csv,
teams.csv) and are refreshed on every run, so they are not looked up here.
"""
from pathlib import Path


def find(root, *patterns, required=True):
    """First file under `root` matching any of `patterns`, newest wins on ties.

    Patterns are shell globs matched against the file name only, so
    find(raw, 'skaters_2008_to_2024*.csv') picks up both the plain name and a
    download that arrived with a hash or a copy suffix in front of it.
    """
    root = Path(root)
    if not root.is_dir():
        if required:
            raise SystemExit(
                f'raw directory not found: {root}\n'
                f'Pass it as the first argument, or create it and put the MoneyPuck '
                f'bulk downloads in it (see nhl/sources.py for the list).')
        return None
    hits = []
    for pat in patterns:
        hits += [p for p in root.rglob(pat) if p.is_file()]
        hits += [p for p in root.rglob(f'*{pat}') if p.is_file()]
    hits = sorted(set(hits), key=lambda p: (-p.stat().st_mtime, len(p.name)))
    if hits:
        return hits[0]
    if required:
        raise SystemExit(
            f'no file under {root} matching {" or ".join(patterns)}\n'
            f'Download it from MoneyPuck and put it in that directory '
            f'(see nhl/sources.py for the list).')
    return None
