import sys; sys.path.insert(0, 'audit')
import numpy as np, pandas as pd, json
from lib import *
import fit_v2 as F
P = json.load(open('fits/model_v2.json'))
raw = load(); lg = pd.DataFrame(P['league']); g = F.features(raw, lg); g['b_fpg'] = g.fpg
pop = population(g); pop = pop[pop.season <= 2025].copy()
pop['base'] = F.base(pop, P['priors'])
old = m0(add_rates(raw.copy()))[['pid', 'game_id', 'm0']]
pop = pop.merge(old, on=['pid', 'game_id'], how='left')
pop['p2'] = np.nan; pop['p3'] = np.nan; pop['m0_lvl'] = np.nan; pop['lo'] = np.nan; pop['hi'] = np.nan
for s in sorted(pop.season.unique()):
    tr, te = pop[pop.season != s].copy(), pop.season == s
    S = F.fit_stage2(tr); tr['p2'] = F.stage2(tr, S); M = F.fit_matchup(tr); tr['p3'], _ = F.matchup(tr, M)
    D = F.fit_spread(tr[tr.x_m.notna()])
    q = pop[te].copy(); q['p2'] = F.stage2(q, S); q['p3'], _ = F.matchup(q, M)
    pop.loc[te, 'p2'], pop.loc[te, 'p3'] = q.p2.values, q.p3.values
    pop.loc[te, 'lo'], pop.loc[te, 'hi'] = F.quant(q, D, .10), F.quant(q, D, .90)
    t2 = tr[tr.x_m.notna()]; lv = t2.groupby('pos').apply(lambda x: (x.FP * x.m0).sum() / (x.m0 ** 2).sum(), include_groups=False)
    pop.loc[te, 'm0_lvl'] = (pop.m0[te] * pop.pos[te].map(lv)).values
m = pop[pop.x_m.notna() & (pop.season >= 2020)].copy()
print('2020-2025 leave-one-season-out, production form of the revised model, %s rows' % f'{len(m):,}')
for lab, col in (('current + position level', 'm0_lvl'), ('revised', 'p3')):
    s = score(m, col); print('  %-26s MAE %.3f RMSE %.3f corr %.3f bias %+.3f' % (lab, s['mae'], s['rmse'], s['corr'], s['bias']))
r = paired(m, 'p3', 'm0_lvl', metric='mse'); print('  dMSE %+.3f [%+.3f, %+.3f]' % (r['diff'], r['lo'], r['hi']))
print('  calibration slope: current %.3f, revised %.3f' % (np.polyfit(m.m0_lvl, m.FP, 1)[0], np.polyfit(m.p3, m.FP, 1)[0]))
print('  80%% interval coverage, held out: %.1f%%' % (100 * ((m.FP >= m.lo) & (m.FP <= m.hi)).mean()))
print('\nby week of season (RMSE current+level / revised, dMSE with interval):')
for lo, hi in ((2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 15)):
    q = m[(m.week >= lo) & (m.week <= hi)]; r = paired(q, 'p3', 'm0_lvl', metric='mse', B=1000)
    print('  weeks %2d-%-2d  %.3f / %.3f   %+.2f [%+.2f, %+.2f]   n=%d' % (lo, hi, score(q, 'm0_lvl')['rmse'], score(q, 'p3')['rmse'], r['diff'], r['lo'], r['hi'], len(q)))
print('\ntop 30 by projection each week:')
for lab, col in (('current+level', 'm0_lvl'), ('revised', 'p3')):
    t = m.sort_values(col, ascending=False).groupby('cl').head(30); print('  %-14s projected %.2f actual %.2f' % (lab, t[col].mean(), t.FP.mean()))
tt = {c: m.sort_values(c, ascending=False).groupby('cl').head(30).groupby('cl').FP.mean() for c in ('m0_lvl', 'p3')}
d = tt['p3'] - tt['m0_lvl']; print('  revised minus current per pick %+.3f (SE %.3f), weeks won %d/%d' % (d.mean(), d.std(ddof=1) / np.sqrt(len(d)), (d > 0).sum(), len(d)))
late = m[m.week >= 8]; tt = {c: late.sort_values(c, ascending=False).groupby('cl').head(30).groupby('cl').FP.mean() for c in ('m0_lvl', 'p3')}
d = tt['p3'] - tt['m0_lvl']; print('  weeks 8+ only: %+.3f (SE %.3f), weeks won %d/%d' % (d.mean(), d.std(ddof=1) / np.sqrt(len(d)), (d > 0).sum(), len(d)))
# the extreme tail: projections above 35
for lab, col in (('current+level', 'm0_lvl'), ('revised', 'p3')):
    q = m[m[col] >= 33]; print('  projections of 33+ by %-14s n=%4d  projected %.1f  actual %.1f' % (lab, len(q), q[col].mean(), q.FP.mean()))
