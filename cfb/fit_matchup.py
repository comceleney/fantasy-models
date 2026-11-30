"""Fit the opponent adjustment on 13 seasons, by position and functional form.

Everything is computed strictly from games played BEFORE the game being predicted,
so the fit is an out-of-sample statement about what was knowable at kickoff.
Writes the coefficients to fits/matchup_fit.json for the live model.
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

# crude position label: the box score has none. TE and WR cannot be separated.
sz = d.groupby(['pid','season']).agg(pa=('pass_att','sum'), ra=('rush_att','sum'),
                                     tg=('targets','sum'), rc=('rec','sum'))
pos = np.where(sz.pa >= 20, 'QB', np.where(sz.ra > np.maximum(sz.rc, sz.tg), 'RB', 'REC'))
d = d.join(pd.Series(pos, index=sz.index, name='pos'), on=['pid','season'])

d = d.sort_values(['season','week'])
d['n_prior'] = d.groupby(['pid','season']).cumcount()
cs = d.groupby(['pid','season']).FP.cumsum() - d.FP
d['E'] = np.where(d.n_prior > 0, cs / d.n_prior.replace(0, np.nan), np.nan)

w = d.dropna(subset=['E'])
w = w[w.E > 1].copy()
w['exc'] = w.FP - w.E
g = w.groupby(['opponent','season'])
w['d_n'] = g.cumcount()
w['d_cs'] = g.exc.cumsum() - w.exc
w['R'] = np.where(w.d_n >= 20, w.d_cs / w.d_n.replace(0, np.nan), np.nan)
s = w.dropna(subset=['R'])
print('usable player-games: %d  seasons %d-%d' % (len(s), s.season.min(), s.season.max()))

def fit(df, label):
    y = df.FP.values; E = df.E.values; R = df.R.values
    sst = ((y - y.mean())**2).sum()
    out = {}
    # A: no opponent
    XA = np.c_[np.ones(len(df)), E]
    bA = np.linalg.lstsq(XA, y, rcond=None)[0]
    # B: additive with interaction
    XB = np.c_[np.ones(len(df)), E, R, E*R]
    bB = np.linalg.lstsq(XB, y, rcond=None)[0]
    # C: pure multiplicative on the no-opponent fit
    bas = XA @ bA
    c = float(((y - bas) * (bas*R)).sum() / ((bas*R)**2).sum())
    r2 = lambda p: 1 - ((y - p)**2).sum()/sst
    rm = lambda p: float(np.sqrt(((y - p)**2).mean()))
    predB, predC = XB @ bB, bas*(1 + c*R)
    res = ((y - predB)**2).sum()/(len(df)-4)
    se = np.sqrt(res*np.diag(np.linalg.inv(XB.T @ XB)))
    print(f'\n--- {label}  (n={len(df)}) ---')
    print('  no-opponent      R2 %.4f  RMSE %.3f' % (r2(bas), rm(bas)))
    print('  additive+inter   R2 %.4f  RMSE %.3f   R %+.4f+/-%.4f  ExR %+.4f+/-%.4f'
          % (r2(predB), rm(predB), bB[2], 1.96*se[2], bB[3], 1.96*se[3]))
    print('  multiplicative   R2 %.4f  RMSE %.3f   c %+.4f' % (r2(predC), rm(predC), c))
    med = float(np.median(E))
    lo, hi = np.quantile(R, [.1, .9])
    f = lambda r: (bB[0]+bB[1]*med+bB[2]*r+bB[3]*med*r)/(bB[0]+bB[1]*med)
    print('  implied x at median base %.1f: soft(%+.2f) x%.3f   tough(%+.2f) x%.3f'
          % (med, hi, f(hi), lo, f(lo)))
    out.update(b0=bB[0], b1=bB[1], b_r=bB[2], b_er=bB[3], c_mult=c, n=len(df),
               se_r=float(se[2]), se_er=float(se[3]))
    return out

fits = {'ALL': fit(s, 'ALL POSITIONS')}
for p in ['QB','RB','REC']:
    fits[p] = fit(s[s.pos == p], p)

# does the effect scale with the player's own level? bin by expected
print('\n=== opponent effect by player tier (additive points per unit of R) ===')
s2 = s.copy(); s2['tier'] = pd.qcut(s2.E, 5, labels=False)
for t, x in s2.groupby('tier'):
    y = x.FP.values; X = np.c_[np.ones(len(x)), x.E, x.R]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    print('  tier %d  E mean %5.2f   dFP/dR %+.4f' % (t, x.E.mean(), b[2]))

json.dump({k: {kk: float(vv) for kk, vv in v.items()} for k, v in fits.items()},
          open(os.path.join(PATHS.FITS, 'matchup_fit.json'), 'w'), indent=1)
print('\nwrote fits/matchup_fit.json')
