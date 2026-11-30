"""How much should a defense rating be shrunk for sample size?

The rating is FP allowed above what the players faced averaged elsewhere, per
player-game. With few player-games behind it, most of that is noise. Fit the
multiplicative coefficient c within buckets of prior player-games; if the true
effect is constant, the fitted c traces out the reliability curve n/(n+m), and m
is the prior weight the live model should use.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as PATHS
import pandas as pd, numpy as np

d = pd.read_parquet(PATHS.CFBD_WEEKLY)
raw = []
for s in range(2014, 2027):
    p = f'{PATHS.SDV}/player_stats/parquet/player_stats_{s}.parquet'
    raw.append(pd.read_parquet(p, columns=['game_id','season','week','team','opponent'])
                 .drop_duplicates())
sched = pd.concat(raw, ignore_index=True).drop_duplicates()
mode = lambda s: s.mode().iloc[0] if len(s.mode()) else None
d = d.join(d.groupby(['pid','season']).team.agg(mode).rename('tm'), on=['pid','season'])
d = d.merge(sched.rename(columns={'team':'tm'})[['game_id','tm','opponent']],
            on=['game_id','tm'], how='left').dropna(subset=['opponent'])
d = d.sort_values(['season','week'])
d['n_prior'] = d.groupby(['pid','season']).cumcount()
cs = d.groupby(['pid','season']).FP.cumsum() - d.FP
d['E'] = np.where(d.n_prior > 0, cs/d.n_prior.replace(0, np.nan), np.nan)
w = d.dropna(subset=['E']); w = w[w.E > 1].copy()
w['exc'] = w.FP - w.E
g = w.groupby(['opponent','season'])
w['d_n'] = g.cumcount()
w['d_cs'] = g.exc.cumsum() - w.exc
w = w[w.d_n >= 3].copy()
w['R'] = w.d_cs / w.d_n

def fit_c(x):
    y = x.FP.values; b = x.E.values; R = x.R.values
    return float(((y-b)*(b*R)).sum() / ((b*R)**2).sum())

print('=== fitted multiplicative coefficient by player-games behind the rating ===')
w['bk'] = pd.cut(w.d_n, [2,10,20,35,55,80,120,400])
rows = []
for b, x in w.groupby('bk', observed=True):
    c = fit_c(x)
    rows.append((x.d_n.mean(), len(x), c))
    print('  d_n %-12s n=%7d  mean d_n %6.1f   c %+.4f' % (b, len(x), x.d_n.mean(), c))

# c(n) = c_inf * n/(n+m): solve for c_inf and m by least squares on the buckets
nn = np.array([r[0] for r in rows]); cc = np.array([r[2] for r in rows])
wt = np.array([r[1] for r in rows], float)
best = None
for m in np.arange(0, 120, 0.5):
    k = nn/(nn+m)
    ci = (wt*cc*k).sum()/(wt*k*k).sum()
    sse = (wt*(cc-ci*k)**2).sum()
    if best is None or sse < best[0]: best = (sse, m, ci)
print('\n  best fit: c_inf %.4f   prior weight m %.1f player-games  (sse %.3g)'
      % (best[2], best[1], best[0]))
for n in [10, 20, 30, 50, 80, 150]:
    print('    %3d player-games -> reliability %.2f  effective c %.4f'
          % (n, n/(n+best[1]), best[2]*n/(n+best[1])))

print('\n=== same, per position ===')
sz = d.groupby(['pid','season']).agg(pa=('pass_att','sum'), ra=('rush_att','sum'),
                                     tg=('targets','sum'), rc=('rec','sum'))
pos = np.where(sz.pa >= 20, 'QB', np.where(sz.ra > np.maximum(sz.rc, sz.tg), 'RB', 'REC'))
w = w.join(pd.Series(pos, index=sz.index, name='pos'), on=['pid','season'])
for p in ['QB','RB','REC']:
    x = w[(w.pos == p) & (w.d_n >= 20)]
    print('  %-4s c %+.4f  (n=%d, ratings with >=20 player-games)' % (p, fit_c(x), len(x)))
