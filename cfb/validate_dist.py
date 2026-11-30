#!/usr/bin/env python3
"""Walk-forward validation of the distributional layer.

Three passes, because the thing being calibrated is the projection's own error and
that cannot be measured without first making the projections.

  pass 1  walk forward and record, for every player-week, the volume projection that
          was actually made and what happened.
  pass 2  fit the negative binomial dispersion and the yardage spread against those
          projections, leaving out the week being scored.
  pass 3  simulate, then ask whether the intervals cover what they claim and whether
          the distribution beats the point forecasts on CRPS.

Fitting dispersion against a player's own season mean, which an earlier version did,
measures only outcome noise and leaves out the error in the projection itself. The
result was 80% intervals covering 59.6%.

  python validate_dist.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as R
from cfbproj import data as D, dist as DI, model as M, odds as O

STREAM_ACT = {'rush': ('des', 'YDS-Ru', 'TDRu'),
              'rec': ('Tgt', 'YDS-RC', 'TD-Rc'),
              'pass': ('db', 'YDS-Pa', 'TD-Pa')}
PROJ_COL = {'rush': 'des_g', 'rec': 'tg_g', 'pass': 'db_g'}


def pass1(sc, lu, pm, logs, snaps, H):
    """Projection and outcome for every player-week, with the volumes kept."""
    lines = R._season_lines()
    rows = []
    for k in range(2, len(snaps) + 1):
        prior = logs[logs.Week < k]
        ratings = M.defense_ratings(prior, pm)
        rec = M.recent_volume(logs, pm, before=k)
        cum = D.load(snaps[k - 2])
        d, _ = M.project(cum, sc, pm, H=H, recent=rec)
        imp = None
        if lines is not None:
            cur = lines[lines.week == k]
            if len(cur):
                imp = O.team_feature(cur.drop_duplicates('Team'),
                                     lines[lines.week < k], pm)
        board = M.weekly(d, cum.loc[d.index, 'Opponent'], ratings, pm, None, imp=imp)
        dd = d.set_index('ID')
        board = board.join(dd[['des_g', 'tg_g', 'db_g', 'base']], on='ID')
        board['mult'] = (board.proj / board.ID.map(dd['base'])).clip(0.5, 2.0).fillna(1)
        prev = cum.set_index('ID')
        hist = prior[prior.GP == 1].sort_values('Week')
        board['fpg'] = board.ID.map(prev['FPts'] / prev['GP'].replace(0, np.nan))
        board['last3'] = board.ID.map(
            hist.groupby('ID').FP.apply(lambda x: x.tail(3).mean()))
        board['games'] = board.ID.map(prev['GP'])

        act = DI.prepare(logs[logs.Week == k])
        acols = {'act_rush': 'des', 'act_rec': 'Tgt', 'act_pass': 'db',
                 'acty_rush': 'YDS-Ru', 'acty_rec': 'YDS-RC', 'acty_pass': 'YDS-Pa',
                 'acttd_rush': 'TDRu', 'acttd_rec': 'TD-Rc', 'acttd_pass': 'TD-Pa',
                 'act_int': 'Int', 'act_fl': 'FL'}
        a = act.set_index('ID')[list(dict.fromkeys(acols.values()))]
        a.columns = list(dict.fromkeys(acols.values()))
        j = board.merge(logs[(logs.Week == k) & (logs.GP == 1)][['ID', 'FP']], on='ID')
        j = j[j.proj > 2].copy()
        for new, old in acols.items():
            j[new] = j.ID.map(a[old])
        for st in ('rush', 'rec', 'pass'):
            j['proj_' + st] = j[PROJ_COL[st]]
        # the player's own efficiency to date, for the empirical-Bayes blend
        h = DI.prepare(prior) if len(prior) else None
        if h is not None and len(h):
            g = h.groupby('ID').agg(des=('des', 'sum'), ydr=('YDS-Ru', 'sum'),
                                    tg=('Tgt', 'sum'), ydc=('YDS-RC', 'sum'),
                                    db=('db', 'sum'), ydp=('YDS-Pa', 'sum'),
                                    n=('Week', 'nunique')).reindex(j.ID.values)
            for st, vc, yc in (('rush', 'des', 'ydr'), ('rec', 'tg', 'ydc'),
                               ('pass', 'db', 'ydp')):
                v = g[vc].values
                j['ypo_' + st] = np.where(v >= 10, g[yc].values / np.maximum(v, 1e-9),
                                          np.nan)
            j['n_games'] = np.nan_to_num(g['n'].values)
        else:
            for st in ('rush', 'rec', 'pass'):
                j['ypo_' + st] = np.nan
            j['n_games'] = 0.0
        j['pos'] = j.Pos
        j['Week'] = k
        rows.append(j)
        print('  pass 1, week %d: %d players' % (k, len(j)))
    return pd.concat(rows, ignore_index=True)


def attach_variance(pairs, logs):
    """Between- and within-player efficiency variance, computed once on all logs."""
    g = DI.prepare(logs)
    for p in DI.POS:
        s = g[g.pos == p]
        for st in DI.STREAMS[p]:
            vcol, ycol, _ = DI.COLS[st]
            bv = DI._between_var(s, vcol, ycol)
            wv = DI.within_var(s, vcol, ycol)
            m = pairs.pos == p
            pairs.loc[m, 'ypo_var_' + st] = bv
            pairs.loc[m, 'ypo_within_' + st] = wv
    for st in ('rush', 'rec', 'pass'):
        pairs['ypo_var_' + st] = pairs.get('ypo_var_' + st, 0.0)
        pairs['ypo_within_' + st] = pairs.get('ypo_within_' + st, 1.0)
    return pairs


def main():
    sc, lu, pm, logs, snaps, H = R._setup()
    pairs = attach_variance(pass1(sc, lu, pm, logs, snaps, H), logs)
    out = []
    for k in sorted(pairs.Week.unique()):
        params = DI.fit_against_projection(pairs, exclude_week=k)
        te = pairs[pairs.Week == k].copy()
        for p in DI.POS:
            if p not in params:
                continue
            for st in DI.STREAMS[p]:
                q = params[p][st]
                m = te.pos == p
                te.loc[m, 'w_' + st] = DI.eb_weight(
                    te.loc[m, 'n_games'].fillna(0), q['ypo_var'], q['ypo_within'])
        draws = DI.simulate(te, params, sc, imp_mult=te['mult'].values)
        te['sim_mean'] = draws.mean(axis=1)
        te['sim_sd'] = draws.std(axis=1)
        for qq in (5, 10, 25, 50, 75, 90, 95):
            te['q%d' % qq] = np.percentile(draws, qq, axis=1)
        te['crps'] = DI.crps(draws, te.FP.values)
        te['pit'] = DI.pit(draws, te.FP.values)
        out.append(te)
        print('  pass 3, week %d simulated' % k)
    v = pd.concat(out, ignore_index=True)
    v.to_csv('validation_dist.csv', index=False)

    print('\n=== 1. does the simulated mean reproduce the point projection? ===')
    print('  corr(sim mean, point proj) %.4f' % np.corrcoef(v.sim_mean, v.proj)[0, 1])
    print('  mean difference %+.3f, mean |difference| %.3f'
          % ((v.sim_mean - v.proj).mean(), (v.sim_mean - v.proj).abs().mean()))

    print('\n=== 2. are the intervals honest? ===')
    for lo, hi, want in ((25, 75, 50), (10, 90, 80), (5, 95, 90)):
        cov = ((v.FP >= v['q%d' % lo]) & (v.FP <= v['q%d' % hi])).mean()
        print('  nominal %d%% interval covers %.1f%%' % (want, 100 * cov))
    pit = v.pit.dropna()
    print('  PIT mean %.3f (want 0.500), sd %.3f (want 0.289)' % (pit.mean(), pit.std()))
    h = np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit)
    print('  PIT deciles: ' + ' '.join('%.3f' % x for x in h))
    print('  by position:')
    for p in DI.POS:
        s = v[v.pos == p]
        if len(s):
            print('    %-3s 80%% coverage %.1f%%   sim sd %.2f vs actual rmse %.2f  n=%d'
                  % (p, 100 * ((s.FP >= s.q10) & (s.FP <= s.q90)).mean(),
                     s.sim_sd.mean(),
                     float(np.sqrt(((s.proj - s.FP) ** 2).mean())), len(s)))

    print('\n=== 3. CRPS against the baselines ===')
    res = {'distribution': float(v.crps.mean())}
    for col, lab in (('proj', 'point model'), ('fpg', 'season avg'),
                     ('last3', 'last-3 avg')):
        x = v[col].astype(float)
        x = x.fillna(x.median())
        sd = float(np.sqrt(((x - v.FP) ** 2).mean()))
        res[lab] = float(np.nanmean(DI.crps_point(x, v.FP, np.full(len(v), sd))))
    for k2, val in res.items():
        print('  %-14s CRPS %.4f' % (k2, val))
    print('  improvement over the point model: %.2f%%'
          % (100 * (res['point model'] - res['distribution']) / res['point model']))
    json.dump(dict(n=int(len(v)),
                   coverage={str(w): float(((v.FP >= v['q%d' % lo]) &
                                            (v.FP <= v['q%d' % hi])).mean())
                             for lo, hi, w in ((25, 75, 50), (10, 90, 80), (5, 95, 90))},
                   pit_mean=float(pit.mean()), pit_sd=float(pit.std()), crps=res),
              open('dist_report.json', 'w'), indent=1)
    print('\nwrote validation_dist.csv and dist_report.json')


if __name__ == '__main__':
    main()
