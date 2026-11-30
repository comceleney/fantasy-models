#!/usr/bin/env python3
"""Fit the revised model on 2014-2025 and score it on 2026, which no fit has seen.

Everything the production model needs is written to fits/model_v2.json by this one
script, so there is a single place where a number can come from and a single command
that reproduces it. The structure, in the order it is applied:

  1. volume      season-to-date opportunities per game. No recency blend and no
                 quarterback share bump: neither survives eleven seasons.
  2. efficiency  each rate shrunk toward the position rate by a weight refit on the
                 players the board actually serves, by squared error.
  3. evidence    the opportunity projection is treated as a prior and the player's
                 realised points per game update it: (points + k*prior)/(games + k).
  4. calibration one slope and intercept per position, so a projection of 20 means 20.
  5. matchup     a single multiplier, 1 + b_d*defence + b_m*market, fitted jointly.
                 Defence is points allowed over expectation as a shrunk ratio; market
                 is the team's implied total against its own scoring to date.
  6. spread      a residual scale that grows with the projection, and the empirical
                 quantiles around it, for floors and ceilings.

Usage: python3 audit/fit_v2.py            fit on <=2025, test on 2026, write the file
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'audit')
from lib import POS, TOPN, add_rates, load, m0, paired, population, score  # noqa: E402

CUT = 2025
DOC = dict(ypc=200., tdru=300., ypa=300., tdpa=500., intr=500., ypr=40., tdrc=100.)
KEYS = [('ypc', 'rush_yd_b', 'rush_att_b', 'ru', .1), ('tdru', 'rush_td_b', 'rush_att_b', 'ru', 6.),
        ('ypa', 'pass_yd_b', 'pass_att_b', 'pa', .04), ('tdpa', 'pass_td_b', 'pass_att_b', 'pa', 4.),
        ('intr', 'ints_b', 'pass_att_b', 'pa', -2.), ('ypr', 'rec_yd_b', 'rec_b', 'rc', .1),
        ('tdrc', 'rec_td_b', 'rec_b', 'rc', 6.)]
GRID = (.005, .01, .02, .05, .1, .2, .35, .5, .75, 1, 1.5, 2.5, 4, 8, 16)
KD, KT = 400.0, 4.0            # defence shrinkage in expected points; team scoring in games
QS = (.05, .10, .25, .50, .75, .90, .95)


def league(train):
    r = train.groupby('pos')[['rush_yd', 'rush_att', 'rush_td', 'pass_yd', 'pass_att',
                              'pass_td', 'ints', 'rec_yd', 'rec', 'rec_td']].sum()
    c = lambda x: x.clip(lower=1)
    return pd.DataFrame(dict(ypc=r.rush_yd / c(r.rush_att), tdru=r.rush_td / c(r.rush_att),
                             ypa=r.pass_yd / c(r.pass_att), tdpa=r.pass_td / c(r.pass_att),
                             intr=r.ints / c(r.pass_att), ypr=r.rec_yd / c(r.rec),
                             tdrc=r.rec_td / c(r.rec)))


def features(g, lg):
    g = g.copy()
    gp = g.gp_b.clip(lower=1)
    g['pa'], g['ru'], g['rc'] = g.pass_att_b / gp, g.rush_att_b / gp, g.rec_b / gp
    for k in lg.columns:
        g['L_' + k] = g.pos.map(lg[k])
    g['fpg'] = g.FP_b / gp
    g['x_d'] = (g.sres / (g.sexp + KD)).fillna(0.0)
    lgi = g.groupby(['season', 'week']).implied.transform('mean')
    g['x_m'] = (g.implied / ((g.pts_b + KT * lgi) / (g.tgp_b + KT)) - 1)
    return g


def base(d, w):
    out = np.zeros(len(d))
    for k, num, den, vol, pts in KEYS:
        out += d[vol].values * pts * (d[num].values + w[k] * d['L_' + k].values) / (d[den].values + w[k])
    return out


def fit_priors(d):
    w = dict(DOC)
    y = d.FP.values
    for _ in range(3):
        for k, *_r in KEYS:
            w[k] = DOC[k] * min(GRID, key=lambda m: ((base(d, {**w, k: DOC[k] * m}) - y) ** 2).mean())
    return w


def evidence(d, k):
    return (d.FP_b.values + k * d.base.values) / (d.gp_b.values + k)


def fit_stage2(d):
    out = {}
    for p in POS:
        s = d[d.pos == p]
        best = None
        for k in (.5, 1, 1.5, 2, 3, 4, 6, 9, 14):
            x = evidence(s, k)
            b, a = np.polyfit(x, s.FP.values, 1)
            sse = ((a + b * x - s.FP.values) ** 2).sum()
            if best is None or sse < best[0]:
                best = (sse, k, float(a), float(b))
        out[p] = dict(k=best[1], a=best[2], b=best[3])
    return out


def stage2(d, S):
    out = np.zeros(len(d))
    for p in POS:
        m = (d.pos == p).values
        out[m] = S[p]['a'] + S[p]['b'] * evidence(d[m], S[p]['k'])
    return np.maximum(out, 0.0)


def mkt_basis(x, c):
    """The market term in two pieces, because it is not a straight line.

    x is the team's implied total over its own scoring to date, minus one. Up to a
    knot a little above par, skill players gain or lose in proportion. Past the knot
    the gain stops and slightly reverses: a team implied far above its own average is
    a heavy favourite, and heavy favourites take their starters out. A straight line
    over-projects the top of the board, which is where it showed: projections of 33 or
    more averaged 27 actual, and fifteen of the thirty-four were against FCS opponents
    at a mean spread of 32 points. Finer segmentations (four and five knots) put the
    slope at 0.64 to 0.80 everywhere below +15% and at zero or below everywhere above
    it, so two pieces is the shape the data has, not a simplification of it.
    """
    x = np.asarray(x, float)
    return np.c_[np.minimum(x, c), np.maximum(x - c, 0)]


def fit_matchup(d):
    y = (d.FP - d.p2).values
    hv = d.x_m.notna().values
    p2 = d.p2.values[:, None]
    best = None
    for c in (.05, .10, .15, .20, .25, .30):
        X = np.c_[d.x_d.values[:, None], mkt_basis(d.x_m.fillna(0), c)] * p2
        b = np.linalg.lstsq(X[hv], y[hv], rcond=None)[0]
        sse = ((X[hv] @ b - y[hv]) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, c, b)
    _, c, b = best
    bd = np.linalg.lstsq((d.x_d.values[:, None] * p2), y, rcond=None)[0]
    lin = np.linalg.lstsq(np.c_[d.x_d.values, d.x_m.fillna(0).values][hv] * p2[hv], y[hv], rcond=None)[0]
    return dict(def_joint=float(b[0]), knot=float(c), mkt=float(b[1]), mkt_top=float(b[2]),
                def_only=float(bd[0]), linear_mkt=float(lin[1]), linear_def=float(lin[0]))


def matchup(d, M):
    hv = d.x_m.notna().values
    B = mkt_basis(d.x_m.fillna(0), M['knot'])
    joint = 1 + M['def_joint'] * d.x_d.values + B @ np.array([M['mkt'], M['mkt_top']])
    mult = np.where(hv, joint, 1 + M['def_only'] * d.x_d.values)
    mult = np.clip(mult, 0.4, 1.6)
    return d.p2.values * mult, mult


def fit_spread(d):
    out = {}
    for p in POS:
        s = d[d.pos == p]
        r = (s.FP - s.p3).values
        c1, c0 = np.polyfit(s.p3.values, np.abs(r), 1)
        sc = np.maximum(c0 + c1 * s.p3.values, 0.5)
        out[p] = dict(c0=float(c0), c1=float(c1),
                      q={str(q): float(np.quantile(r / sc, q)) for q in QS})
    return out


def quant(d, D, q):
    out = np.zeros(len(d))
    for p in POS:
        m = (d.pos == p).values
        sc = np.maximum(D[p]['c0'] + D[p]['c1'] * d.p3.values[m], 0.5)
        out[m] = d.p3.values[m] + sc * D[p]['q'][str(q)]
    return np.maximum(out, 0.0)


def apply(g, P):
    g = features(g, pd.DataFrame(P['league']))
    g['base'] = base(g, P['priors'])
    g['p2'] = stage2(g, P['stage2'])
    g['p3'], g['mult'] = matchup(g, P['matchup'])
    return g


def main():
    raw = load()
    lg = league(raw[raw.season <= CUT])
    g = features(raw, lg)
    g['b_fpg'] = g.fpg
    pop = population(g.assign(season=g.season))        # 2015+, FBS, rosterable pool
    tr = pop[pop.season <= CUT].copy()

    P = dict(cut=CUT, league=lg.to_dict(), kd=KD, kt=KT)
    P['priors'] = fit_priors(tr)
    tr['base'] = base(tr, P['priors'])
    P['stage2'] = fit_stage2(tr)
    tr['p2'] = stage2(tr, P['stage2'])
    P['matchup'] = fit_matchup(tr)
    tr['p3'], _ = matchup(tr, P['matchup'])
    P['spread'] = fit_spread(tr[tr.x_m.notna()])
    P['n_train'] = int(len(tr))
    P['train_weeks'] = int(tr.cl.nunique())

    print('fitted on %s player-games, %d season-weeks, 2015-%d' % (f'{len(tr):,}', tr.cl.nunique(), CUT))
    print('  efficiency priors (documented -> refit): ' + '  '.join('%s %d->%g' % (k, DOC[k], P['priors'][k]) for k in DOC))
    for p in POS:
        s = P['stage2'][p]
        print('  %s  evidence k = %-4g games   calibration %.2f + %.3f x' % (p, s['k'], s['a'], s['b']))
    M = P['matchup']
    print('  matchup: defence %+.3f; market %+.3f per unit up to +%.0f%% over own scoring, %+.3f beyond'
          % (M['def_joint'], M['mkt'], 100 * M['knot'], M['mkt_top']))
    print('           (a straight line would have given market %+.3f, defence %+.3f; defence with no line %+.3f)'
          % (M['linear_mkt'], M['linear_def'], M['def_only']))

    # ------------------------------------------------------------ 2026, untouched
    old = m0(add_rates(raw.copy()))
    lvl = {}
    o_tr = population(old); o_tr = o_tr[(o_tr.season <= CUT) & o_tr.implied.notna()]
    lvl = o_tr.groupby('pos').apply(lambda x: (x.FP * x.m0).sum() / (x.m0 ** 2).sum(), include_groups=False)
    te = pop[pop.season == 2026].copy()
    te = apply(te.drop(columns=[c for c in te.columns if c.startswith('L_')]), P)
    te = te.merge(old[['pid', 'game_id', 'm0']], on=['pid', 'game_id'], how='left')
    te['m0_lvl'] = te.m0 * te.pos.map(lvl)
    te['cl'] = te.season * 100 + te.week
    print('\n2026 HOLDOUT: %s player-games, weeks %d-%d, nothing above was fitted on it'
          % (f'{len(te):,}', te.week.min(), te.week.max()))
    print('  %-34s %7s %7s %7s %7s' % ('', 'MAE', 'RMSE', 'corr', 'bias'))
    res = {}
    for lab, col in (('season points per game', 'b_fpg'), ('current model', 'm0'),
                     ('current + position level', 'm0_lvl'), ('revised model', 'p3')):
        s = score(te, col); res[col] = s
        print('  %-34s %7.3f %7.3f %7.3f %+7.3f' % (lab, s['mae'], s['rmse'], s['corr'], s['bias']))
    for b in ('m0', 'm0_lvl', 'b_fpg'):
        for met in ('mse', 'mae'):
            r = paired(te, 'p3', b, metric=met)
            print('  revised vs %-7s d%s %+.4f [%+.4f, %+.4f]' % (b, met.upper(), r['diff'], r['lo'], r['hi']))
    wk = te.groupby('week').apply(lambda q: pd.Series({c: score(q, c)['rmse'] for c in ('b_fpg', 'm0_lvl', 'p3')}), include_groups=False)
    print('\n  RMSE by week:'); print(wk.round(3).T.to_string())
    print('  calibration slope: current %.3f, revised %.3f' % (np.polyfit(te.m0_lvl, te.FP, 1)[0], np.polyfit(te.p3, te.FP, 1)[0]))
    for lab, col in (('season FP/G', 'b_fpg'), ('current+level', 'm0_lvl'), ('revised', 'p3')):
        t = te.sort_values(col, ascending=False).groupby('week').head(30)
        print('  top 30 a week by %-14s projected %.2f  actual %.2f' % (lab, t[col].mean(), t.FP.mean()))
    print('  by position (RMSE current+level / revised, bias revised):')
    for p in POS:
        q = te[te.pos == p]
        print('    %s  %.3f / %.3f   %+.2f   n=%d' % (p, score(q, 'm0_lvl')['rmse'], score(q, 'p3')['rmse'], score(q, 'p3')['bias'], len(q)))
    print('\n  interval coverage on 2026 (nominal -> observed):')
    for lo, hi in ((.10, .90), (.25, .75), (.05, .95)):
        a, b = quant(te, P['spread'], lo), quant(te, P['spread'], hi)
        cov = ((te.FP >= a) & (te.FP <= b)).mean()
        print('    %2.0f%% -> %.1f%%   (below %.1f%%, above %.1f%%), mean width %.1f'
              % (100 * (hi - lo), 100 * cov, 100 * (te.FP < a).mean(), 100 * (te.FP > b).mean(), (b - a).mean()))
    top = te.sort_values('p3', ascending=False).groupby('week').head(30)
    a, b = quant(top, P['spread'], .10), quant(top, P['spread'], .90)
    print('    80%% among the top 30 each week -> %.1f%%' % (100 * ((top.FP >= a) & (top.FP <= b)).mean()))

    P['holdout_2026'] = dict(n=int(len(te)), **{k: v for k, v in res.items()})
    json.dump(P, open('fits/model_v2.json', 'w'), indent=1)
    te.to_parquet('data/archive/holdout_2026.parquet', index=False)
    print('\nwrote fits/model_v2.json')


if __name__ == '__main__':
    main()
