import sys; sys.path.insert(0, 'audit')
import numpy as np, pandas as pd
from lib import *
g = pd.read_parquet('data/archive/frame_m0.parquet')
# position mean of FP among players with prior games, from earlier seasons
e = population(g)
mu = {s: e[e.season < s].groupby('pos').FP.mean() if s > 2015 else e[e.season == s].groupby('pos').FP.mean() for s in sorted(e.season.unique())}
e['mu'] = [mu[s][p] for s, p in zip(e.season, e.pos)]
print('shrunk points-per-game baseline: (points + k*mu)/(games + k), k chosen leave-one-season-out')
ks = [0, .5, 1, 1.5, 2, 3, 4, 6]
tab = {k: ((e.FP_b + k * e.mu) / (e.gp_b + k)) for k in ks}
best = {}
for s in sorted(e.season.unique()):
    tr = e.season != s
    best[s] = min(ks, key=lambda k: ((tab[k][tr] - e.FP[tr]).abs().mean()))
e['b_shr'] = np.nan
for s in best:
    m = e.season == s
    e.loc[m, 'b_shr'] = tab[best[s]][m]
print('  k chosen per held-out season:', best)
# the same for last-3 blended with season
print('\n%-36s %7s %7s %7s %7s' % ('', 'MAE', 'RMSE', 'corr', 'bias'))
for lab, col in (('raw season points per game', 'b_fpg'), ('shrunk points per game (fitted k)', 'b_shr'),
                 ('opportunity model, no opponent', 'm0_nobump'), ('opportunity model + defence', 'm0_def')):
    s = score(e, col); print('%-36s %7.3f %7.3f %7.3f %+7.3f' % (lab, s['mae'], s['rmse'], s['corr'], s['bias']))
for a, b in (('m0_nobump', 'b_shr'), ('m0_def', 'b_shr')):
    for met in ('mae', 'mse'):
        r = paired(e, a, b, metric=met)
        print('  %s vs %s  d%s %+.4f [%+.4f, %+.4f]' % (a, b, met.upper(), r['diff'], r['lo'], r['hi']))
print('\nby games of history (MAE): shrunk FP/G vs opportunity model (no opponent)')
for lo, hi in ((1, 1), (2, 3), (4, 6), (7, 20)):
    s = e[(e.gp_b >= lo) & (e.gp_b <= hi)]
    r = paired(s, 'm0_nobump', 'b_shr')
    print('  %2d-%2d games  shr %.3f  opp %.3f  diff %+.3f [%+.3f, %+.3f]  n=%d' % (lo, hi, score(s,'b_shr')['mae'], score(s,'m0_nobump')['mae'], r['diff'], r['lo'], r['hi'], len(s)))
print('\nby position:')
for p in POS:
    s = e[e.pos == p]; r = paired(s, 'm0_nobump', 'b_shr')
    print('  %s  shr %.3f  opp %.3f  diff %+.3f [%+.3f, %+.3f]' % (p, score(s,'b_shr')['mae'], score(s,'m0_nobump')['mae'], r['diff'], r['lo'], r['hi']))
# does a blend beat both? stacking weight, leave-one-season-out
w = []
for s in sorted(e.season.unique()):
    tr = e[e.season != s]
    X = np.c_[tr.m0_nobump, tr.b_shr]; b = np.linalg.lstsq(X, tr.FP.values, rcond=None)[0]; w.append(b)
w = np.array(w); print('\nstacking weights (opportunity, shrunk points), mean over folds: %.3f, %.3f  (sd %.3f)' % (w[:,0].mean(), w[:,1].mean(), w[:,0].std()))
