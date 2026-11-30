"""Every number AUDIT.md cites, from one run on 2015-2025."""
import sys; sys.path.insert(0, 'audit')
import numpy as np, pandas as pd, json
from lib import *
import fit_v2 as F
P = json.load(open('fits/model_v2.json'))
raw = load(); raw = raw[raw.season <= 2025]
g = m0(add_rates(raw.copy()))
f = F.features(raw, pd.DataFrame(P['league']))[['pid', 'game_id', 'pa', 'ru', 'rc', 'x_d', 'x_m'] + ['L_' + k for k in F.DOC]]
g = g.merge(f, on=['pid', 'game_id'])
e = population(g)
e['base'] = F.base(e, P['priors'])
def show(d, rows):
    for lab, c in rows:
        s = score(d, c); print('  %-44s MAE %.3f  RMSE %.3f  corr %.3f  bias %+.3f' % (lab, s['mae'], s['rmse'], s['corr'], s['bias']))
print('population: %s player-games, %d weeks' % (f'{len(e):,}', e.cl.nunique()))
# shrunk fpg, LOSO k
ks = [1, 2, 3, 4, 6, 8, 10, 14]; e['b_shr'] = np.nan; e['p2'] = np.nan
for s in sorted(e.season.unique()):
    tr, te = e.season != s, e.season == s; mu = e[tr].groupby('pos').FP.mean()
    k = min(ks, key=lambda k: (((e.FP_b + k * e.pos.map(mu)) / (e.gp_b + k) - e.FP)[tr] ** 2).mean())
    e.loc[te, 'b_shr'] = ((e.FP_b + k * e.pos.map(mu)) / (e.gp_b + k))[te]
    S = F.fit_stage2(e[tr]); e.loc[te, 'p2'] = F.stage2(e[te], S)
show(e, (('raw season points per game', 'b_fpg'), ('shrunk points per game', 'b_shr'), ('opportunity, documented priors', 'm0_nobump'),
         ('opportunity, refit priors', 'base'), ('refit priors updated by points (held out)', 'p2')))
for a, b in (('base', 'm0_nobump'), ('p2', 'base'), ('m0_nobump', 'b_shr'), ('p2', 'b_shr')):
    r = paired(e, a, b, metric='mse'); print('  dMSE %s vs %s: %+.2f [%+.2f, %+.2f]  clustered/naive SE %.2f' % (a, b, r['diff'], r['lo'], r['hi'], r['cluster_se'] / r['naive_se']))
q = e[e.pos == 'QB']; r = paired(q, 'm0_base', 'm0_nobump'); print('QB bump: n=%d  dMAE %+.3f [%+.3f, %+.3f]' % (len(q), r['diff'], r['lo'], r['hi']))
r = paired(q, 'm0_base', 'm0_nobump', metric='mse'); print('         dMSE %+.3f [%+.3f, %+.3f]' % (r['diff'], r['lo'], r['hi']))
gp = e.gp_b.clip(lower=1)
e['rec30'] = F.base(e.assign(pa=.7 * e.pass_att_b / gp + .3 * e.pass_att_l3.fillna(e.pass_att_b / gp), ru=.7 * e.rush_att_b / gp + .3 * e.rush_att_l3.fillna(e.rush_att_b / gp)), P['priors'])
r = paired(e, 'rec30', 'base', metric='mse'); print('recency blend on refit base: dMSE %+.3f [%+.3f, %+.3f]' % (r['diff'], r['lo'], r['hi']))
print('defence coefficient per SD (published form) by weeks:', {f'{lo}-{hi}': round(float(np.linalg.lstsq((s_.base * s_.dsd).values[:, None], (s_.FP - s_.base).values, rcond=None)[0][0]), 3)
      for lo, hi in ((2, 3), (4, 5), (6, 8), (9, 15)) for s_ in [e[(e.week >= lo) & (e.week <= hi)]]})
m = e[e.x_m.notna() & (e.season >= 2020)].copy()
z = m.imp_z.fillna(0)
m['stack'] = m.p2 * (1 + .106 * m.dsd) * (1 + (0.4 * z).clip(-.25, .25))
m['lin'] = np.nan; m['two'] = np.nan; m['donly'] = np.nan; bl = []; bd = []
for s in sorted(m.season.unique()):
    tr, te = (m.season != s).values, (m.season == s).values
    X = np.c_[m.p2 * m.x_d, m.p2 * m.x_m]; b = np.linalg.lstsq(X[tr], (m.FP - m.p2).values[tr], rcond=None)[0]; m.loc[te, 'lin'] = m.p2[te] + X[te] @ b; bl.append(b)
    b1 = np.linalg.lstsq(X[tr, :1], (m.FP - m.p2).values[tr], rcond=None)[0]; m.loc[te, 'donly'] = m.p2[te] + X[te, :1] @ b1; bd.append(b1[0])
    M = F.fit_matchup(m[tr]); m.loc[te, 'two'] = F.matchup(m[te], M)[0]
print('\nmatchup, 2020-2025, %s rows, all on the same held-out base' % f'{len(m):,}')
show(m, (('no matchup adjustment', 'p2'), ('current stack: 0.106/SD x clip(0.4z)', 'stack'), ('opponent rating only, fitted', 'donly'), ('opponent + market, linear, joint', 'lin'), ('opponent + market, two-piece, joint', 'two')))
print('  opponent coefficient alone %.3f; with linear market %.3f; market %.3f' % (np.mean(bd), np.mean(bl, 0)[0], np.mean(bl, 0)[1]))
r = paired(m, 'stack', 'p2', metric='mse'); print('  stack vs none dMSE %+.2f [%+.2f, %+.2f]' % (r['diff'], r['lo'], r['hi']))
