"""Refit the shrinkage weights n_td and n_yd on 13 seasons.

The live values (60 opportunities for touchdown rates, 0.5 games for yardage rates)
were guesses made on six weeks of one league. Each rate is used the same way in the
model: estimate it from a player's games so far, then multiply by projected volume. So
fit the prior weight the same way it is used. For every player-game after a player's
first, estimate the rate from his earlier games at a range of prior weights, predict
this game's numerator as rate x this game's actual denominator, and keep the weight
that predicts best. Leave-one-season-out, so the chosen weight never sees the season
it is scored on.

Receiving rates are fit per RECEPTION, not per target. This source does not record
targets usably: target_player_id is populated on a fifth of incompletions and never on
completions.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as PATHS
import pandas as pd, numpy as np, json

d = pd.read_parquet(PATHS.CFBD_WEEKLY)
sz = d.groupby(['pid','season']).agg(pa=('pass_att','sum'), ra=('rush_att','sum'),
                                     rc=('rec','sum'))
d = d.join(pd.Series(np.where(sz.pa >= 20, 'QB',
                     np.where(sz.ra > sz.rc, 'RB', 'REC')),
                     index=sz.index, name='pos'), on=['pid','season'])
d = d.sort_values(['season','week','game_id'])

RATES = [('tdru', 'td_rush', 'rush_att', 'td'),
         ('ypc',  'rush_yds', 'rush_att', 'yd'),
         ('tdpa', 'td_pass', 'pass_att', 'td'),
         ('ypa',  'pass_yds', 'pass_att', 'yd'),
         ('int',  'ints',    'pass_att', 'td'),
         ('tdrc', 'td_rec',  'rec',      'td'),
         ('ypr',  'rec_yds', 'rec',      'yd')]
POS = {'tdru': ['RB','REC','QB'], 'ypc': ['RB','REC','QB'], 'tdpa': ['QB'],
       'ypa': ['QB'], 'int': ['QB'], 'tdrc': ['REC','RB'], 'ypr': ['REC','RB']}
GRID = np.array([0, 2, 4, 7, 10, 15, 20, 30, 40, 55, 75, 100, 140, 200, 300, 500])

def panel(x, num, den):
    """Per player-season: cumulative numerator and denominator BEFORE each game."""
    g = x.groupby(['pid','season'])
    cn = g[num].cumsum() - x[num]
    cd = g[den].cumsum() - x[den]
    return pd.DataFrame({'season': x.season.values, 'pos': x.pos.values,
                         'cn': cn.values, 'cd': cd.values,
                         'num': x[num].values, 'den': x[den].values,
                         'gp': g.cumcount().values})

out = {}
for name, num, den, kind in RATES:
    for p in POS[name]:
        x = d[d.pos == p]
        t = panel(x, num, den)
        lg = t.groupby('season').apply(
            lambda s: s.num.sum()/max(s.den.sum(), 1), include_groups=False)
        t['lg'] = t.season.map(lg)
        t = t[(t.den > 0) & (t.gp >= 1) & t.lg.notna()]
        if len(t) < 2000: continue
        # per-game volume by season, which converts an opportunity-unit prior into games
        vol = x.groupby('season').apply(
            lambda s: s[den].sum()/max(len(s), 1), include_groups=False).mean()
        sse = {}
        for n0 in GRID:
            r = (t.cn + n0*t.lg)/(t.cd + n0)
            sse[n0] = float((((t.num - r*t.den))**2).sum())
        bb = min(sse, key=sse.get)
        # leave-one-season-out: pick on 12 seasons, score the 13th
        tot = {k: 0.0 for k in ['chosen','live','zero','inf']}
        n = 0
        live = 60.0 if kind == 'td' else 0.5*vol
        picks = []
        for s in sorted(t.season.unique()):
            tr, te = t[t.season != s], t[t.season == s]
            pick = min(GRID, key=lambda z: (((tr.num - ((tr.cn+z*tr.lg)/(tr.cd+z))*tr.den))**2).sum())
            picks.append(pick)
            for lab, z in [('chosen', pick), ('live', live), ('zero', 0.0), ('inf', 1e9)]:
                r = (te.cn + z*te.lg)/(te.cd + z)
                tot[lab] += float((((te.num - r*te.den))**2).sum())
            n += len(te)
        rm = {k: np.sqrt(v/n) for k, v in tot.items()}
        print('%-5s %-4s n=%7d  best n0 %5.0f (per-season picks %3.0f-%3.0f)  '
              'vol/game %5.2f  -> n_%s %6.2f   LOSO rmse: fitted %.4f  live %.4f  '
              'none %.4f  full %.4f'
              % (name, p, len(t), bb, min(picks), max(picks), vol, kind,
                 bb if kind == 'td' else bb/vol, rm['chosen'], rm['live'],
                 rm['zero'], rm['inf']))
        out[f'{name}_{p}'] = dict(n=len(t), n0=float(bb), vol=float(vol), kind=kind,
                                  n_param=float(bb if kind == 'td' else bb/vol),
                                  rmse_fitted=rm['chosen'], rmse_live=rm['live'])

json.dump(out, open(os.path.join(PATHS.FITS, 'shrink_fit.json'), 'w'), indent=1)
print('\nwrote fits/shrink_fit.json')
