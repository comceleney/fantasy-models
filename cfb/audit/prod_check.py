"""The production port, scored on this league's own points for weeks 6, 9 and 10.

Each week is projected from the snapshot before it and graded on what Fantrax says
the player scored. Small, four weeks, but it is the only test on the real scoring and
the real export, so it is the one that would catch a porting error.
"""
import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'audit')
import numpy as np, pandas as pd
from cfbproj import data as D, model as M, model_v2 as V
from lib import TOPN, POS

P = V.load_params()
tof = pd.read_parquet('data/team_offense_2026.parquet')
pg = pd.read_parquet('data/cfbd_player_games.parquet')
ref = pd.read_parquet('fits/defense_ratings_2026.parquet')
n2a = {v: k for k, v in ref.cfbd_name.items()}
snaps = D.snapshots(); logs_all = D.game_logs(snaps)
# Snapshot labels are not consistent: the first two are named for the week they
# precede, the last three for the week they follow, and none exists through week 7.
# So the (snapshot, target week, next snapshot) triples are written out rather than
# derived from filenames, each confirmed by matching the snapshot's fixture column to
# the real schedule. Weeks 7 and 8 share one interval and cannot be graded singly.
TRIPLES = [('through-wk6.csv', 6, 'through-wk7.csv'), ('through-wk8.csv', 9, 'through-wk9.csv'),
           ('through-wk9.csv', 10, 'through-wk10.csv')]
rows = []
for sp, w, nx in TRIPLES:
    cum, nxt = D.load('data/snapshots/' + sp), D.load('data/snapshots/' + nx)
    fx = D.fixtures(cum)
    t = tof[(tof.week == w) & tof.ab.notna()]; market = dict(zip(t.ab, t.impl))
    old, _ = M.project(cum, None, defense=M.season_defense(before_week=w), fixtures=fx, recent=None, market=market)
    dr = V.defense_ratio(pg, w, P['kd']); dr.index = [n2a.get(i) for i in dr.index]; dr = dr[dr.index.notna()]
    new, _ = V.project(cum, market=market, scoring=V.team_scoring(tof, w), defense=dr, fixtures=fx, P=P)
    j = nxt[['ID', 'GP', 'FPts']].merge(cum[['ID', 'GP', 'FPts']], on='ID', suffixes=('', '_p'))
    act = j[(j.GP - j.GP_p).round() == 1].assign(FP=lambda x: x.FPts - x.FPts_p).set_index('ID').FP
    x = new[['ID', 'Player', 'Pos', 'Team', 'GP', 'FPts', 'proj', 'floor', 'ceil', 'p2', 'mult']].rename(columns={'proj': 'v2'})
    x['v1'] = x.ID.map(old.set_index('ID').proj); x['FP'] = x.ID.map(act); x['week'] = w
    x['fpg'] = x.FPts / x.GP.clip(lower=1)
    x = x[x.FP.notna() & (x.GP >= 1) & x.v2.notna() & x.v1.notna()]
    x['rk'] = x.groupby('Pos').fpg.rank(ascending=False, method='first')
    rows.append(x[x.rk <= x.Pos.map(TOPN)])
e = pd.concat(rows, ignore_index=True)
def sc(d, c):
    r = d[c] - d.FP; return (r.abs().mean(), np.sqrt((r ** 2).mean()), np.corrcoef(d[c], d.FP)[0, 1], -r.mean())
print('weeks 6, 9 and 10 on Fantrax scoring: %d player-games' % len(e))
print('  %-24s %7s %7s %7s %7s' % ('', 'MAE', 'RMSE', 'corr', 'bias'))
for lab, c in (('season points per game', 'fpg'), ('current model (v1)', 'v1'), ('revised model (v2)', 'v2')):
    print('  %-24s %7.3f %7.3f %7.3f %+7.3f' % ((lab,) + sc(e, c)))
print('  by week (RMSE v1 / v2):  ' + '  '.join('wk%d %.2f/%.2f' % (w, sc(q, 'v1')[1], sc(q, 'v2')[1]) for w, q in e.groupby('week')))
print('  by position (RMSE v1 / v2, bias v1 / v2):')
for p in POS:
    q = e[e.Pos == p]; a, b = sc(q, 'v1'), sc(q, 'v2'); print('    %s  %.2f / %.2f   %+.2f / %+.2f   n=%d' % (p, a[1], b[1], a[3], b[3], len(q)))
print('  calibration slope: v1 %.3f, v2 %.3f' % (np.polyfit(e.v1, e.FP, 1)[0], np.polyfit(e.v2, e.FP, 1)[0]))
for lab, c in (('v1', 'v1'), ('v2', 'v2')):
    t = e.sort_values(c, ascending=False).groupby('week').head(30); print('  top 30 a week by %s: projected %.2f, actual %.2f' % (lab, t[c].mean(), t.FP.mean()))
print('  80%% interval coverage: %.1f%%  (below floor %.1f%%, above ceiling %.1f%%)' % (100 * ((e.FP >= e.floor) & (e.FP <= e.ceil)).mean(), 100 * (e.FP < e.floor).mean(), 100 * (e.FP > e.ceil).mean()))
d = (e.v2 - e.FP) ** 2 - (e.v1 - e.FP) ** 2
print('  dMSE v2 - v1: %+.2f  (per-week values %s)' % (d.mean(), np.round(d.groupby(e.week).mean().values, 2).tolist()))
e.to_csv('audit/prod_check.csv', index=False)
