import sys; sys.path.insert(0, 'audit')
import numpy as np, pandas as pd
from lib import *
e = pd.read_parquet('data/archive/e5.parquet')
e['x_d'] = e.x_r400
m = e[e.implied.notna() & (e.season >= 2020)].copy()
lg_imp = m.groupby(['season', 'week']).implied.transform('mean')
# the team's own scoring to date, shrunk four games toward the league
own = (m.pts_b + 4 * lg_imp) / (m.tgp_b + 4)
m['x_z'] = m.imp_z.fillna(0)                                    # cross-sectional z (current input)
m['x_cur'] = (0.4 * m.x_z).clip(-.25, .25)                       # current form, coefficient fixed at 1
m['x_lvl'] = m.implied / lg_imp - 1                               # level vs league
m['x_rel'] = m.implied / own - 1                                  # vs the team's own scoring
m['x_home'] = m.home - .5
m['p0'] = m.base

def loso(e, xs, fixed=None):
    pred = np.zeros(len(e)); betas = []
    for s in sorted(e.season.unique()):
        tr, te = (e.season != s).values, (e.season == s).values
        X = np.c_[[e.base.values * e[x].values for x in xs]].T
        b = np.linalg.lstsq(X[tr], (e.FP - e.base).values[tr], rcond=None)[0]
        pred[te] = e.base.values[te] + X[te] @ b; betas.append(b)
    return pred, np.array(betas)
print('2020-2025, %s player-games, %d season-weeks. base RMSE %.4f' % (f'{len(m):,}', m.cl.nunique(), score(m, 'p0')['rmse']))
m['p_cur'] = m.base * (1 + .876 * m.x_d) * (1 + m.x_cur)
print('%-46s %8s %9s  %s' % ('terms', 'RMSE', 'dMSE', 'coefficients'))
out = {}
for lab, xs in (('defence only', ['x_d']), ('market level only', ['x_lvl']), ('market vs own scoring only', ['x_rel']),
                ('defence + market z', ['x_d', 'x_z']), ('defence + market level', ['x_d', 'x_lvl']),
                ('defence + market vs own scoring', ['x_d', 'x_rel']),
                ('defence + level + vs own', ['x_d', 'x_lvl', 'x_rel']),
                ('defence + level + home', ['x_d', 'x_lvl', 'x_home']),
                ('defence + pts allowed + Elo + level', ['x_d', 'x_pa', 'x_elo', 'x_lvl']),
                ('market level + home (no defence)', ['x_lvl', 'x_home'])):
    p, b = loso(m, xs); m['_p'] = p; out[lab] = p
    r = paired(m, '_p', 'p0', metric='mse', B=600)
    print('%-46s %8.4f %+9.4f  %s' % (lab, score(m, '_p')['rmse'], r['diff'], '  '.join('%+.3f(%.3f)' % (a, c) for a, c in zip(b.mean(0), b.std(0)))))
s = score(m, 'p_cur'); print('%-46s %8.4f %9s  bias %+.3f' % ('CURRENT: defence x clip(0.4 z, 25%)', s['rmse'], '', s['bias']))
m['pa'], m['pb'] = out['defence + market level'], out['defence only']
r = paired(m, 'pa', 'pb', metric='mse'); print('\nmarket level added to defence: dMSE %+.4f [%+.4f, %+.4f]' % (r['diff'], r['lo'], r['hi']))
m['pc'] = out['market level only']; r = paired(m, 'pa', 'pc', metric='mse'); print('defence added to market level: dMSE %+.4f [%+.4f, %+.4f]' % (r['diff'], r['lo'], r['hi']))
r = paired(m, 'pa', 'p_cur', metric='mse'); print('fitted joint vs current stack:  dMSE %+.4f [%+.4f, %+.4f]' % (r['diff'], r['lo'], r['hi']))
print('\nby position, market-level coefficient (joint with defence):')
for p in POS:
    s = m[m.pos == p]; X = np.c_[s.base * s.x_d, s.base * s.x_lvl]; b = np.linalg.lstsq(X, (s.FP - s.base).values, rcond=None)[0]
    print('  %s  defence %+.3f  market %+.3f  n=%d' % (p, b[0], b[1], len(s)))
print('\nmultiplier actually applied, 1st-99th percentile:  current %.2f-%.2f   fitted %.2f-%.2f' % (
    *np.percentile((1 + .876 * m.x_d) * (1 + m.x_cur), [1, 99]), *np.percentile(m.pa / m.base, [1, 99])))
