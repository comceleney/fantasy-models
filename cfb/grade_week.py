#!/usr/bin/env python3
"""Grade every sealed forecast for a week against what Fantrax says players scored.

  python3 grade_week.py 11 data/snapshots/through-wk10.csv data/snapshots/through-wk11.csv

The outcome is the difference between the snapshot before the week and the one after,
kept only where games played rose by exactly one. Every forecast is checked against
its sealed hash first. Population: the players the board is for, the top 50 QB, 70 RB,
100 WR and 40 TE by points per game going in, chosen before the outcome is known.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from cfbproj import data as D, forecast_log as FL

TOPN = {'QB': 50, 'RB': 70, 'WR': 100, 'TE': 40}


def actuals(before, after):
    a, b = D.load(before), D.load(after)
    j = b[['ID', 'GP', 'FPts']].merge(a[['ID', 'GP', 'FPts', 'Pos', 'Player', 'Team']],
                                      on='ID', suffixes=('', '_p'))
    j = j[(j.GP - j.GP_p).round() == 1].copy()
    j['FP'] = j.FPts - j.FPts_p
    j['fpg'] = j.FPts_p / j.GP_p.clip(lower=1)
    return j[['ID', 'Player', 'Team', 'Pos', 'GP_p', 'fpg', 'FP']]


def boot(d, B=4000, seed=5):
    g = pd.DataFrame({'s': d.values, 't': d.index}).groupby('t').s.agg(['sum', 'size'])
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(g), (B, len(g)))
    b = g['sum'].values[i].sum(1) / g['size'].values[i].sum(1)
    return float(d.mean()), *np.percentile(b, [2.5, 97.5])


def main(week, before, after, exclude_teams=()):
    act = actuals(before, after)
    tags = sorted(os.path.basename(p)[:-5] for p in glob.glob('forecasts/week%02d*.json' % week))
    F = {}
    for t in tags:
        ok = FL.verify('forecasts/%s.json' % t)['ok']
        f = pd.read_csv('forecasts/%s.csv' % t)
        meta = json.load(open('forecasts/%s.json' % t))
        F[t] = (f, meta, ok)
        print('%-8s %s  model=%s  rows=%d' % (t, 'sealed OK' if ok else 'ALTERED',
                                             meta.get('model', 'v1 rebuild')[:44], len(f)))
    e = act[act.GP_p >= 1].copy()
    e['rk'] = e.groupby('Pos').fpg.rank(ascending=False, method='first')
    e = e[e.Pos.isin(TOPN) & (e.rk <= e.Pos.map(TOPN))]
    for t, (f, _, _) in F.items():
        e[t] = e.ID.map(f.drop_duplicates('ID').set_index('ID').proj)
        if 'floor' in f.columns:
            m = f.drop_duplicates('ID').set_index('ID')
            e[t + '_lo'], e[t + '_hi'] = e.ID.map(m.floor), e.ID.map(m.ceil)
    e = e.dropna(subset=list(F))
    pops = [('all', e)]
    if exclude_teams:
        pops.append(('excl. ' + ','.join(exclude_teams), e[~e.Team.isin(exclude_teams)]))
    out = {}
    for lab, p in pops:
        print('\n%s: %d player-games' % (lab, len(p)))
        print('  %-24s %7s %7s %7s %7s' % ('', 'MAE', 'RMSE', 'corr', 'bias'))
        rows = [('season points per game', 'fpg')] + [(t, t) for t in F]
        for name, c in rows:
            r = p[c] - p.FP
            s = dict(mae=r.abs().mean(), rmse=np.sqrt((r ** 2).mean()),
                     corr=np.corrcoef(p[c], p.FP)[0, 1], bias=-r.mean())
            out[(lab, name)] = s
            print('  %-24s %7.3f %7.3f %7.3f %+7.3f' % (name, s['mae'], s['rmse'], s['corr'], s['bias']))
        print('  by position (RMSE): ' + '  '.join(
            '%s ' % pos + '/'.join('%.2f' % np.sqrt(((q[t] - q.FP) ** 2).mean()) for t in F)
            for pos, q in p.groupby('Pos')) + '   [' + ' / '.join(F) + ']')
        for t in F:
            top = p.sort_values(t, ascending=False).head(30)
            print('  top 30 by %-8s projected %.2f  actual %.2f' % (t, top[t].mean(), top.FP.mean()))
        if len(F) >= 2:
            a, b = list(F)[-1], list(F)[-2]
            d = ((p[a] - p.FP) ** 2 - (p[b] - p.FP) ** 2)
            d.index = p.Team.values
            m, lo, hi = boot(d)
            print('  dMSE %s - %s: %+.2f, team-clustered 95%% interval [%+.2f, %+.2f]' % (a, b, m, lo, hi))
        for t in F:
            if t + '_lo' in p:
                cov = ((p.FP >= p[t + '_lo']) & (p.FP <= p[t + '_hi'])).mean()
                print('  %s 80%% range coverage: %.1f%%  (below %.1f%%, above %.1f%%)' % (
                    t, 100 * cov, 100 * (p.FP < p[t + '_lo']).mean(), 100 * (p.FP > p[t + '_hi']).mean()))
    e.to_csv('grades_week%02d.csv' % week, index=False)
    return e


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2], sys.argv[3],
         tuple(sys.argv[4].split(',')) if len(sys.argv) > 4 else ())
