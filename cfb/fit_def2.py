"""Joint fit of the opponent multiplier: mult = 1 + c * (n/(n+m)) * R

c is the effect size on a fully-observed defense rating, m is the prior weight in
player-games that shrinks a thin rating toward neutral. Fit by leave-one-season-out
so the reported gain is out of sample.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as PATHS
import pandas as pd, numpy as np, json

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
sz = d.groupby(['pid','season']).agg(pa=('pass_att','sum'), ra=('rush_att','sum'),
                                     tg=('targets','sum'), rc=('rec','sum'))
d = d.join(pd.Series(np.where(sz.pa >= 20, 'QB',
                     np.where(sz.ra > np.maximum(sz.rc, sz.tg), 'RB', 'REC')),
                     index=sz.index, name='pos'), on=['pid','season'])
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
w['R'] = w.d_cs/w.d_n
print('player-games: %d' % len(w))

def obj(x, c, m):
    k = x.d_n/(x.d_n + m)
    return ((x.FP - x.E*(1 + c*k*x.R))**2).sum()

def best(x, grid_m=np.arange(2, 80, 1.0)):
    bb = None
    for m in grid_m:
        k = (x.d_n/(x.d_n+m)).values
        z = (x.E*k*x.R).values; r = (x.FP - x.E).values
        c = float((r*z).sum()/(z*z).sum())
        s = ((r - c*z)**2).sum()
        if bb is None or s < bb[0]: bb = (s, c, m)
    return bb[1], bb[2]

print('\n=== in-sample fit ===')
fits = {}
for p in ['ALL','QB','RB','REC']:
    x = w if p == 'ALL' else w[w.pos == p]
    c, m = best(x)
    fits[p] = dict(c=round(c, 4), m=round(float(m), 1), n=len(x))
    print('  %-4s c %.4f  m %4.1f  (n=%d)' % (p, c, m, len(x)))

print('\n=== leave-one-season-out: RMSE with and without the opponent term ===')
tot0 = tot1 = totp = n = 0
for s in sorted(w.season.unique()):
    tr, te = w[w.season != s], w[w.season == s]
    e0 = ((te.FP - te.E)**2).sum()
    # pooled coefficients
    c, m = best(tr)
    p1 = te.E*(1 + c*(te.d_n/(te.d_n+m))*te.R)
    e1 = ((te.FP - p1)**2).sum()
    # per-position coefficients
    pr = te.E.copy()
    for ps in ['QB','RB','REC']:
        cc, mm = best(tr[tr.pos == ps])
        i = te.pos == ps
        pr[i] = te.E[i]*(1 + cc*(te.d_n[i]/(te.d_n[i]+mm))*te.R[i])
    e2 = ((te.FP - pr)**2).sum()
    tot0 += e0; tot1 += e1; totp += e2; n += len(te)
    print('  %d  n=%6d   none %.3f   pooled %.3f   per-pos %.3f'
          % (s, len(te), np.sqrt(e0/len(te)), np.sqrt(e1/len(te)), np.sqrt(e2/len(te))))
print('  ALL      n=%6d   none %.4f   pooled %.4f   per-pos %.4f'
      % (n, np.sqrt(tot0/n), np.sqrt(tot1/n), np.sqrt(totp/n)))
print('  variance explained vs no opponent term: pooled %+.2f%%  per-pos %+.2f%%'
      % (100*(1-tot1/tot0), 100*(1-totp/tot0)))

json.dump(fits, open(os.path.join(PATHS.FITS, 'matchup_fit.json'), 'w'), indent=1)
print('\nwrote fits/matchup_fit.json')
