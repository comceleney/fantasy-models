import sys; sys.path.insert(0, 'audit')
import numpy as np, pandas as pd, json
from lib import *
g = pd.read_parquet('data/archive/frame_m0.parquet')
e = population(g).merge(pd.read_parquet('data/archive/e4.parquet'), on=['pid', 'game_id'])
e['cl'] = e.season * 100 + e.week
e['base'] = e.p_refit
lgpa = g.drop_duplicates(['season', 'week', 'opp']).groupby(['season', 'week']).apply(lambda x: x.opa_b.sum() / max(x.ogp_b.sum(), 1), include_groups=False).rename('lg_pa')
e = e.merge(lgpa, on=['season', 'week'], how='left')
e['x_sd'] = e.dsd                                               # published form
for K in (0, 100, 200, 400, 800):
    e[f'x_r{K}'] = (e.sres / (e.sexp + K)).fillna(0)
air = e.pos.isin(['QB', 'WR', 'TE'])
for K in (100, 200, 400):
    e[f'x_s{K}'] = np.where(air, e.sres_air / (e.sexp_air + K), e.sres_gnd / (e.sexp_gnd + K))
    e[f'x_s{K}'] = e[f'x_s{K}'].fillna(0)
e['x_pa'] = ((e.opa_b + 3 * e.lg_pa) / (e.ogp_b + 3) / e.lg_pa - 1).fillna(0)   # points allowed, shrunk 3 games
e['x_elo'] = ((1500 - e.opp_elo) / 400).fillna(0).clip(-2, 2)

def loso(e, xs):
    """FP = base * (1 + sum beta x): fit on other seasons, score the held-out one."""
    pred = np.zeros(len(e)); betas = []
    for s in sorted(e.season.unique()):
        tr, te = (e.season != s).values, (e.season == s).values
        X = np.c_[[e.base.values * e[x].values for x in xs]].T
        b = np.linalg.lstsq(X[tr], (e.FP - e.base).values[tr], rcond=None)[0]
        pred[te] = e.base.values[te] + X[te] @ b; betas.append(b)
    return pred, np.array(betas)
e['p0'] = e.base
print('opponent term on top of the refit base; held-out seasons. RMSE of base alone: %.4f' % score(e, 'p0')['rmse'])
print('%-44s %8s %10s   %s' % ('form', 'RMSE', 'dMSE', 'coefficient (mean over folds, sd)'))
for lab, xs in (('published: shrink, then rescale to unit SD', ['x_sd']),
                ('ratio, pooled, K=0 (no shrinkage)', ['x_r0']), ('ratio, pooled, K=100', ['x_r100']),
                ('ratio, pooled, K=200', ['x_r200']), ('ratio, pooled, K=400', ['x_r400']), ('ratio, pooled, K=800', ['x_r800']),
                ('ratio, pass/run split, K=100', ['x_s100']), ('ratio, pass/run split, K=200', ['x_s200']), ('ratio, pass/run split, K=400', ['x_s400']),
                ('points allowed per game', ['x_pa']), ('opponent pregame Elo', ['x_elo']),
                ('ratio K=200 + points allowed', ['x_r200', 'x_pa']), ('ratio K=200 + Elo', ['x_r200', 'x_elo']),
                ('ratio K=200 + points allowed + Elo', ['x_r200', 'x_pa', 'x_elo'])):
    p, b = loso(e, xs); e['_p'] = p
    r = paired(e, '_p', 'p0', metric='mse', B=600)
    print('%-44s %8.4f %+10.4f   %s' % (lab, score(e, '_p')['rmse'], r['diff'], '  '.join('%+.3f (%.3f)' % (m, s) for m, s in zip(b.mean(0), b.std(0)))))
    e['p_' + '_'.join(xs)] = p

print('\nthe rescaling flaw: fitted effect per unit, by week of season')
print('%-8s %14s %14s %12s' % ('weeks', 'published /SD', 'ratio K=200', 'SD of ratio'))
for lo, hi in ((2, 3), (4, 5), (6, 8), (9, 11), (12, 15)):
    s = e[(e.week >= lo) & (e.week <= hi)]
    bs = np.linalg.lstsq((s.base * s.x_sd).values[:, None], (s.FP - s.base).values, rcond=None)[0][0]
    br = np.linalg.lstsq((s.base * s.x_r200).values[:, None], (s.FP - s.base).values, rcond=None)[0][0]
    print('%-8s %+14.3f %+14.3f %12.3f' % (f'{lo}-{hi}', bs, br, s.x_r200.std()))
e.to_parquet('data/archive/e5.parquet', index=False)
