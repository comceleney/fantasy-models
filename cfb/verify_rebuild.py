#!/usr/bin/env python3
"""Acceptance test for the rebuilt model.

The original container was reclaimed and the model was rebuilt from METHODOLOGY.md,
the surviving scripts, and scoring re-derived from the user's exports. The only honest
way to know whether the rebuild is faithful is to point it at a week whose published
output still exists and see whether it reproduces it.

The week-10 board survived as datawrapper_week10_thisweek.csv, which carries the 50
published names and their projections. This script projects week 10 from the week-9
snapshot, which is the same input the original build had, and compares.

  python verify_rebuild.py
"""
import sys

import numpy as np
import pandas as pd

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfbproj import data as D, model as M

# the published week-10 Datawrapper export to compare against
PUBLISHED = sys.argv[1] if len(sys.argv) > 1 else 'data/datawrapper_week10_thisweek.csv'


def main():
    # Week 10 was built from the week-9 snapshot, whose Opponent column holds the
    # week-10 matchup. Logs are restricted to weeks before 10 so nothing from the week
    # being projected leaks in.
    snaps = [p for p in D.snapshots() if 'wk10' not in p]
    logs = D.game_logs(snaps)
    cum = D.load(snaps[-1])
    # Full-season ratings rebuilt from CFBD, using only games before week 10 so
    # nothing from the week being predicted leaks into the defence it faced.
    dfn = M.season_defense(before_week=10)
    d, meta = M.project(cum, logs, defense=dfn, fixtures=D.fixtures(cum),
                        recent=M.recent_volume(logs), verbose=True)

    pub = pd.read_csv(PUBLISHED)
    m = pub.merge(d[['Player', 'Team', 'Pos', 'proj']], on=['Player', 'Team'],
                  how='left', suffixes=('_pub', '_new'))
    ok = m.dropna(subset=['proj'])
    print('\nmatched %d of the %d published names' % (len(ok), len(pub)))
    err = ok.proj - ok.Proj
    print('  correlation with the published projections  %.4f' % ok.Proj.corr(ok.proj))
    print('  mean difference  %+.2f      mean absolute  %.2f' % (err.mean(), err.abs().mean()))
    print('  within 2 points: %.0f%%    within 4: %.0f%%'
          % (100 * (err.abs() <= 2).mean(), 100 * (err.abs() <= 4).mean()))
    print('\n  by position:')
    for p in ('QB', 'RB', 'WR', 'TE'):
        s = ok[ok.Pos_pub == p]
        if len(s) > 2:
            e = s.proj - s.Proj
            print('    %-3s n=%2d  corr %+.3f  mean diff %+6.2f  mean abs %5.2f'
                  % (p, len(s), s.Proj.corr(s.proj), e.mean(), e.abs().mean()))
    ok = ok.copy(); ok['diff'] = ok.proj - ok.Proj
    print('\n  largest disagreements:')
    for _, r in ok.reindex(ok['diff'].abs().sort_values(ascending=False).index).head(6).iterrows():
        print('    %-22s %-6s %-3s published %5.1f  rebuilt %5.1f  %+6.1f'
              % (r.Player, r.Team, r.Pos_pub, r.Proj, r.proj, r['diff']))
    return ok


if __name__ == '__main__':
    main()
