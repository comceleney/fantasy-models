"""Do targets add anything over receptions? Tested on this season's Fantrax snapshots.

The archive has no targets, so this is the only data that can answer it. Each graded
interval is a pair of snapshots one game apart; the outcome is what the player did in
that game, by differencing. Intervals (snapshot before, snapshot after):
  wk6 -> wk7    week 6        wk8 -> wk9    week 9
  wk9 -> wk10   week 10       wk10 -> Tue   week 11, the three MAC games only
wk7 -> wk8 spans two weeks and is excluded.
"""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd, json
from cfbproj import data as D

S = 'data/snapshots/'
PAIRS = [(S + 'through-wk6.csv', S + 'through-wk7.csv', 6), (S + 'through-wk8.csv', S + 'through-wk9.csv', 9),
         (S + 'through-wk9.csv', S + 'through-wk10.csv', 10), (S + 'through-wk10.csv', 'data/inputs/through-wk11-tue.csv', 11)]
TOP = {'WR': 100, 'TE': 40, 'RB': 70}
rows = []
for a, b, w in PAIRS:
    x, y = D.load(a), D.load(b)
    j = x.merge(y[['ID', 'GP', 'REC', 'YDS-RC', 'TD-Rc', 'Tgt', 'FPts']], on='ID', suffixes=('', '_n'))
    j = j[(j.GP_n - j.GP).round() == 1].copy()
    j['rec_next'] = j.REC_n - j.REC
    j['tgt_next'] = j.Tgt_n - j.Tgt
    j['rfp_next'] = 0.1 * (j['YDS-RC_n'] - j['YDS-RC']) + 6 * (j['TD-Rc_n'] - j['TD-Rc'])
    j['fp_next'] = j.FPts_n - j.FPts
    j['week'] = w
    rows.append(j)
d = pd.concat(rows, ignore_index=True)
d = d[d.Pos.isin(TOP) & (d.GP >= 2)].copy()
gp = d.GP
d['rec_g'], d['tgt_g'] = d.REC / gp, d.Tgt / gp
d['ypr'] = (d['YDS-RC'] + 14 * 11.5) / (d.REC + 14)          # refit prior weight from the audit
d['fpg'] = d.FPts / gp
d['rk'] = d.groupby(['week', 'Pos']).fpg.rank(ascending=False, method='first')
d = d[(d.rk <= d.Pos.map(TOP)) & (d.Tgt > 0)].reset_index(drop=True)
print('graded receiver-games: %d  (%s)' % (len(d), d.groupby('week').size().to_dict()))
print('by position:', d.Pos.value_counts().to_dict())
print('league catch rate on these players: %.3f' % (d.REC.sum() / d.Tgt.sum()))

def lowo(cols, target):
    """Fit target ~ cols on the other weeks, predict the held-out week. Week 11 is
    three games and is never used as a training fold on its own."""
    p = np.full(len(d), np.nan)
    for w in sorted(d.week.unique()):
        tr, te = (d.week != w).values, (d.week == w).values
        X = np.c_[np.ones(len(d)), d[cols].values]
        b = np.linalg.lstsq(X[tr], d[target].values[tr], rcond=None)[0]
        p[te] = X[te] @ b
    e = p - d[target].values
    return p, float(np.sqrt((e ** 2).mean())), float(np.corrcoef(p, d[target])[0, 1])

def boot(p1, p2, target, B=4000, seed=3):
    """Player-level bootstrap, clustered by player because the same receiver recurs."""
    sq = (p1 - d[target].values) ** 2 - (p2 - d[target].values) ** 2
    g = pd.DataFrame({'s': sq, 'id': d.ID.values}).groupby('id').s.agg(['sum', 'size'])
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(g), (B, len(g)))
    bs = g['sum'].values[idx].sum(1) / g['size'].values[idx].sum(1)
    return sq.mean(), *np.percentile(bs, [2.5, 97.5])

out = {}
for target, lab in (('rec_next', 'next-game receptions'), ('rfp_next', 'next-game receiving points'), ('fp_next', 'next-game fantasy points')):
    print('\n%s' % lab)
    res = {}
    for name, cols in (('receptions per game', ['rec_g']), ('targets per game', ['tgt_g']),
                       ('both', ['rec_g', 'tgt_g'])):
        p, r, c = lowo(cols, target); res[name] = p
        print('  %-22s RMSE %.3f  corr %.3f' % (name, r, c))
    for a, b in (('targets per game', 'receptions per game'), ('both', 'receptions per game')):
        m, lo, hi = boot(res[a], res[b], target)
        print('  %s vs receptions: dMSE %+.3f [%+.3f, %+.3f]' % (a, m, lo, hi))
    X = np.c_[np.ones(len(d)), d.rec_g, d.tgt_g]; bb = np.linalg.lstsq(X, d[target].values, rcond=None)[0]
    print('  weights fitted on all weeks: receptions %+.3f, targets %+.3f' % (bb[1], bb[2]))
    out[target] = res

# The model's own form: receiving volume x yards per catch. Swap receptions for targets
# times a shrunk catch rate, with k spanning pure receptions (k=0) to pure targets.
lgcr = d.REC.sum() / d.Tgt.sum()
print('\nthe model form, receiving points = expected catches x value per catch, by catch-rate prior k:')
for k in (0, 5, 10, 20, 40, 80, 1e6):
    cr = ((d.REC + k * lgcr) / (d.Tgt + k)).fillna(lgcr)
    d['xr'] = d.tgt_g * cr * (0.1 * d.ypr + 6 * (d['TD-Rc'] + 150 * 0.105) / (d.REC + 150))
    p, r, c = lowo(['xr'], 'rfp_next')
    print('  k=%-8g RMSE %.4f  corr %.4f' % (k, r, c))
print('\nby position, correlation with next-game receptions (rec/g, tgt/g):')
for pz in TOP:
    q = d[d.Pos == pz]
    print('  %s  n=%d  %.3f  %.3f' % (pz, len(q), q.rec_g.corr(q.rec_next), q.tgt_g.corr(q.rec_next)))
print('\nreliability: correlation of a player\'s rate in the first half of his games with the rest is not available from cumulative snapshots; split-half from wk6 vs (wk10 - wk6):')
x6, x10 = D.load(S + 'through-wk6.csv').set_index('ID'), D.load(S + 'through-wk10.csv').set_index('ID')
k_ = x6.index.intersection(x10.index)
a, b = x6.loc[k_], x10.loc[k_]
m = a.Pos.isin(TOP) & (a.GP >= 4) & ((b.GP - a.GP) >= 3) & (a.Tgt > 5)
for c in ('REC', 'Tgt'):
    r1, r2 = a.loc[m, c] / a.loc[m, 'GP'], (b.loc[m, c] - a.loc[m, c]) / (b.loc[m, 'GP'] - a.loc[m, 'GP'])
    print('  %-4s per game, early vs late: r = %.3f  (n=%d)' % (c, r1.corr(r2), m.sum()))
cr1 = a.loc[m, 'REC'] / a.loc[m, 'Tgt']; cr2 = (b.loc[m, 'REC'] - a.loc[m, 'REC']) / (b.loc[m, 'Tgt'] - a.loc[m, 'Tgt']).replace(0, np.nan)
print('  catch rate, early vs late: r = %.3f' % cr1.corr(cr2))
