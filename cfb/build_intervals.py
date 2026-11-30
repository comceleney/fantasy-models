#!/usr/bin/env python3
"""Predictive intervals for the current week's board.

Reads the published board, resimulates each player from the same volumes the point
projection was built from, and writes an interval per player to intervals.json.

The interval published is empirically calibrated, not nominal. Measured on six
held-out weeks, the raw simulation's nominal 80% interval covers 73%, so what gets
printed as an 80% interval is the nominal 84.8% one, which measures at 79.9%. The
mapping lives in fits/interval_calibration.json and is refitted whenever
validate_dist.py runs.

  python build_intervals.py 8
"""
import json
import sys

import numpy as np
import pandas as pd

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as R
from cfbproj import data as D, dist as DI, model as M, odds as O


def main(week):
    sc, lu, pm, logs, snaps, H = R._setup()
    cal = json.load(open('fits/interval_calibration.json'))
    pairs = pd.read_csv('validation_dist.csv')
    params = DI.fit_against_projection(pairs)        # all weeks: this is for a forecast

    board = pd.read_csv('board_week%02d.csv' % week)
    cum = D.load(snaps[-1])
    rec = M.recent_volume(logs, pm)
    d, _ = M.project(cum, sc, pm, H=H, recent=rec)
    dd = d.set_index('ID')
    board = board.join(dd[['des_g', 'tg_g', 'db_g', 'base']], on='ID')
    board['mult'] = (board.proj / board.ID.map(dd['base'])).clip(0.5, 2.0).fillna(1.0)
    board['pos'] = board.Pos

    h = DI.prepare(logs[logs.GP == 1])
    g = h.groupby('ID').agg(des=('des', 'sum'), ydr=('YDS-Ru', 'sum'),
                            tg=('Tgt', 'sum'), ydc=('YDS-RC', 'sum'),
                            db=('db', 'sum'), ydp=('YDS-Pa', 'sum'),
                            n=('Week', 'nunique')).reindex(board.ID.values)
    for st, vc, yc in (('rush', 'des', 'ydr'), ('rec', 'tg', 'ydc'),
                       ('pass', 'db', 'ydp')):
        vol = g[vc].values
        board['ypo_' + st] = np.where(vol >= 10, g[yc].values / np.maximum(vol, 1e-9),
                                      np.nan)
    board['n_games'] = np.nan_to_num(g['n'].values)
    for p in DI.POS:
        if p not in params:
            continue
        for st in DI.STREAMS[p]:
            q = params[p][st]
            m = board.pos == p
            board.loc[m, 'w_' + st] = DI.eb_weight(
                board.loc[m, 'n_games'].fillna(0), q['ypo_var'], q['ypo_within'])

    sub = board[board.proj > 2].copy()
    draws = DI.simulate(sub, params, sc, imp_mult=sub['mult'].values)
    out = {}
    for lab, nom in cal.items():
        lo, hi = (1 - nom) / 2 * 100, (1 - (1 - nom) / 2) * 100
        sub['lo' + lab] = np.percentile(draws, lo, axis=1)
        sub['hi' + lab] = np.percentile(draws, hi, axis=1)
    sub['sim_mean'] = draws.mean(axis=1)
    sub['sim_sd'] = draws.std(axis=1)
    sub['p_bust'] = (draws < 5).mean(axis=1)
    sub['p_boom'] = (draws > sub.proj.values[:, None] * 1.75).mean(axis=1)
    for _, r in sub.iterrows():
        out[r.ID] = dict(lo50=round(float(r.lo50), 1), hi50=round(float(r.hi50), 1),
                         lo80=round(float(r.lo80), 1), hi80=round(float(r.hi80), 1),
                         sd=round(float(r.sim_sd), 1),
                         sim_mean=round(float(r.sim_mean), 1),
                         p_bust=round(float(r.p_bust), 3),
                         p_boom=round(float(r.p_boom), 3))
    json.dump(dict(week=week, n=len(out), calibration=cal, intervals=out),
              open('intervals.json', 'w'))
    print('simulated %d players' % len(out))
    print('\ncorr(sim mean, point projection) %.4f'
          % np.corrcoef(sub.sim_mean, sub.proj)[0, 1])
    print('\nwidest and narrowest 80%% intervals among the top 25 by VOR:')
    t = sub.nlargest(25, 'VOR').copy()
    t['w'] = t.hi80 - t.lo80
    for _, r in pd.concat([t.nlargest(4, 'w'), t.nsmallest(3, 'w')]).iterrows():
        print('  %-22s %-3s proj %5.1f   80%% [%5.1f, %5.1f]  width %4.1f  P(<5) %.0f%%'
              % (r.Player, r.Pos, r.proj, r.lo80, r.hi80, r.w, 100 * r.p_bust))
    print('\nmedian 80%% width by position:')
    for p in DI.POS:
        s = sub[sub.pos == p]
        if len(s):
            print('  %-3s %.1f points (median projection %.1f)'
                  % (p, float((s.hi80 - s.lo80).median()), float(s.proj.median())))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
