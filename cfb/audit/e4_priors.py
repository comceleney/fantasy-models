import sys; sys.path.insert(0, 'audit')
import numpy as np, pandas as pd, json
from lib import *
g = add_rates(load())
gp = g.gp_b.clip(lower=1)
g['b_fpg'] = g.FP_b / gp
g['pa'], g['ru'], g['rc'] = g.pass_att_b / gp, g.rush_att_b / gp, g.rec_b / gp

# 1. Does true efficiency depend on role? Rates by volume tercile, relevant players.
print('realised rate in the NEXT game by tercile of prior volume per game (FBS, 2+ prior games)')
q = g[(g['div'] == 'fbs') & (g.gp_b >= 2)]
for pos, vol, num, den, lab in (('RB', 'ru', 'rush_yd', 'rush_att', 'yards per carry'), ('RB', 'ru', 'rush_td', 'rush_att', 'TD per carry'),
                                ('WR', 'rc', 'rec_yd', 'rec', 'yards per reception'), ('WR', 'rc', 'rec_td', 'rec', 'TD per reception'),
                                ('QB', 'pa', 'pass_yd', 'pass_att', 'yards per attempt'), ('QB', 'pa', 'pass_td', 'pass_att', 'TD per attempt'),
                                ('QB', 'ru', 'rush_yd', 'rush_att', 'QB yards per carry'), ('QB', 'ru', 'rush_td', 'rush_att', 'QB TD per carry')):
    s = q[(q.pos == pos) & (q[vol] > 0)].copy()
    s['t'] = pd.qcut(s[vol], 4, labels=False, duplicates='drop')
    r = s.groupby('t').apply(lambda x: x[num].sum() / max(x[den].sum(), 1), include_groups=False)
    print('  %-3s %-20s ' % (pos, lab) + '  '.join('%.4f' % v for v in r.values))

# 2. Refit the seven weights on the board population by squared error.
e = population(g)
KEYS = [('ypc', 'rush_yd_b', 'rush_att_b'), ('tdru', 'rush_td_b', 'rush_att_b'), ('ypa', 'pass_yd_b', 'pass_att_b'),
        ('tdpa', 'pass_td_b', 'pass_att_b'), ('intr', 'ints_b', 'pass_att_b'), ('ypr', 'rec_yd_b', 'rec_b'), ('tdrc', 'rec_td_b', 'rec_b')]
PTS = dict(ypc=.1, tdru=6, ypa=.04, tdpa=4, intr=-2, ypr=.1, tdrc=6)
VOL = dict(ypc='ru', tdru='ru', ypa='pa', tdpa='pa', intr='pa', ypr='rc', tdrc='rc')
def pred(d, w):
    out = np.zeros(len(d))
    for k, num, den in KEYS:
        out += d[VOL[k]].values * PTS[k] * (d[num].values + w[k] * d['lg_' + k].values) / (d[den].values + w[k])
    return out
def fit(d, w0, grid=(.02, .05, .1, .2, .35, .5, .75, 1, 1.5, 2.5, 4)):
    w = dict(w0)
    for it in range(3):
        for k, _, _ in KEYS:
            best = min(grid, key=lambda m: ((pred(d, {**w, k: PRI[k] * m}) - d.FP.values) ** 2).mean())
            w[k] = PRI[k] * best
    return w
wall = fit(e, PRI)
print('\nrefit prior weights, all seasons (documented -> refit):')
for k, _, _ in KEYS: print('  %-5s %6.0f -> %6.0f' % (k, PRI[k], wall[k]))
# honest evaluation: fit on all other seasons, predict the held-out one
e['p_doc'] = pred(e, PRI); e['p_refit'] = np.nan; folds = {}
for s in sorted(e.season.unique()):
    w = fit(e[e.season != s], PRI); folds[int(s)] = w
    e.loc[e.season == s, 'p_refit'] = pred(e[e.season == s], w)
print('\nweights across the leave-one-season-out folds (min-max):')
for k, _, _ in KEYS: print('  %-5s %6.0f - %6.0f' % (k, min(f[k] for f in folds.values()), max(f[k] for f in folds.values())))
print('\n%-34s %7s %7s %7s %7s' % ('', 'MAE', 'RMSE', 'corr', 'bias'))
for lab, col in (('documented priors', 'p_doc'), ('refit priors, held-out seasons', 'p_refit')):
    s = score(e, col); print('%-34s %7.3f %7.3f %7.3f %+7.3f' % (lab, s['mae'], s['rmse'], s['corr'], s['bias']))
for met in ('mse', 'mae'):
    r = paired(e, 'p_refit', 'p_doc', metric=met); print('  refit vs documented d%s %+.4f [%+.4f, %+.4f]' % (met.upper(), r['diff'], r['lo'], r['hi']))
json.dump(dict(all=wall, folds=folds), open('audit/priors_refit.json', 'w'), indent=1)
e[['pid', 'game_id', 'p_doc', 'p_refit']].to_parquet('data/archive/e4.parquet', index=False)
