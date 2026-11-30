#!/usr/bin/env python3
"""Prior-season history, used as a per-player prior instead of the league average.

The 13-season archive this module loaded, 271,277 player-games, was lost with the
working container on 2026-11-08 and cannot be re-downloaded: it was assembled from a
source the current container's egress policy blocks. So this module reports that it
has nothing and the model falls back to shrinking toward the position average.

The cost is bounded and known. METHODOLOGY.md measures year-over-year correlation of
points per game at 0.73 and the first three weeks of a season against the rest at
0.70, so a full prior season carries roughly the same signal as three weeks of the
current one. In week 11 of a season already eleven weeks old, the prior-season
component is worth close to nothing. In week 2 of next season it would be worth a
great deal, which is why rebuilding the archive belongs on the list before August and
not before Saturday.
"""
AVAILABLE = False
LOST_UTC = '2026-11-08'
ROWS_LOST = 271277


def build(paths=None, **kw):
    """Returns None: there is no archive to build from. Callers treat None as absent."""
    return None


def load(path=None):
    return None


def prior_for(ids, **kw):
    """No per-player prior available, so the model uses the position average."""
    return {}
