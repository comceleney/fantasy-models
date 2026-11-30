import sys; sys.path.insert(0, 'audit')
import numpy as np, pandas as pd, json
from lib import *
e = pd.read_parquet('data/archive/e5.parquet')
e['x_d'] = e.x_r400
lg_imp = e.groupby(['season', 'week']).implied.transform('mean')
e['x_rel'] = (e.implied / ((e.pts_b + 4 * lg_imp) / (e.tgp_b + 4)) - 1)
mu = e.groupby('pos').FP.mean()
seasons = sorted(e.season.unique())

# ---- stage 2: does realised scoring still add to the refit opportunity base?
ks = [2, 4, 6, 9, 13, 20]
e['p2'] = np.nan; W = {}
for s in seasons:
    tr, te = e.season != s, e.season == s
    mus = e[tr].groupby('pos').FP.mean()
    best = None
    for k in ks:
        shr = (e.FP_b + k * e.pos.map(mus)) / (e.gp_b + k)
        for p in POS:
            a, b_ = tr & (e.pos == p), te & (e.pos == p)
            X = np.c_[e.base[a], shr[a]]; w = np.linalg.lstsq(X, e.FP[a].values, rcond=None)[0]
            sse = ((X @ w - e.FP[a].values) ** 2).sum()
            if best is None or (p, k) not in best or sse < best[(p, k)][0]:
                best = best or {}; best[(p, k)] = (sse, w)
    for p in POS:
        k = min(ks, key=lambda k: best[(p, k)][0]); w = best[(p, k)][1]
        shr = (e.FP_b + k * mus[p]) / (e.gp_b + k)
        b_ = te & (e.pos == p)
        e.loc[b_, 'p2'] = w[0] * e.base[b_] + w[1] * shr[b_]
        W[(int(s), p)] = (k, float(w[0]), float(w[1]))
print('stage 2, weights on (opportunity base, shrunk points) and k, by position, mean over folds:')
for p in POS:
    v = np.array([W[(int(s), p)] for s in seasons]); print('  %s  k=%.0f  base %.3f  points %.3f  (sd %.3f)' % (p, np.median(v[:, 0]), v[:, 1].mean(), v[:, 2].mean(), v[:, 1].std()))
print('\n2015-2025, no matchup terms      %7s %7s %7s %7s' % ('MAE', 'RMSE', 'corr', 'bias'))
for lab, col in (('current base (documented priors)', 'm0_base'), ('refit priors', 'base'), ('refit priors + shrunk points', 'p2')):
    s = score(e, col); print('  %-30s %7.3f %7.3f %7.3f %+7.3f' % (lab, s['mae'], s['rmse'], s['corr'], s['bias']))
r = paired(e, 'p2', 'base', metric='mse'); print('  blend vs refit base: dMSE %+.4f [%+.4f, %+.4f]' % (r['diff'], r['lo'], r['hi']))

# ---- stage 3: matchup, fitted jointly on the seasons with a betting line
m = e[e.implied.notna() & (e.season >= 2020)].copy()
m['p3'] = np.nan; B = []
for s in sorted(m.season.unique()):
    tr, te = (m.season != s).values, (m.season == s).values
    X = np.c_[m.p2 * m.x_d, m.p2 * m.x_rel]
    b = np.linalg.lstsq(X[tr], (m.FP - m.p2).values[tr], rcond=None)[0]; B.append(b)
    m.loc[te, 'p3'] = m.p2[te] + X[te] @ b
B = np.array(B); print('\nstage 3 coefficients: opponent %+.3f (sd %.3f), market vs own scoring %+.3f (sd %.3f)' % (B[:, 0].mean(), B[:, 0].std(), B[:, 1].mean(), B[:, 1].std()))
# current model with a per-position level fitted out of season, which is what pos_level stands in for
m['m0_lvl'] = np.nan
for s in sorted(m.season.unique()):
    f = m[m.season != s].groupby('pos').apply(lambda x: (x.FP * x.m0).sum() / (x.m0 ** 2).sum(), include_groups=False)
    m.loc[m.season == s, 'm0_lvl'] = m.m0[m.season == s] * m.pos[m.season == s].map(f)
print('\n2020-2025, full pipelines, held-out seasons   %7s %7s %7s %7s' % ('MAE', 'RMSE', 'corr', 'bias'))
for lab, col in (('season points per game', 'b_fpg'), ('CURRENT model', 'm0'), ('CURRENT + fitted position level', 'm0_lvl'), ('REVISED model', 'p3')):
    s = score(m, col); print('  %-40s %7.3f %7.3f %7.3f %+7.3f' % (lab, s['mae'], s['rmse'], s['corr'], s['bias']))
for a, b in (('p3', 'm0'), ('p3', 'm0_lvl')):
    for met in ('mse', 'mae'):
        r = paired(m, a, b, metric=met); print('  %s vs %s  d%s %+.4f [%+.4f, %+.4f]' % (a, b, met.upper(), r['diff'], r['lo'], r['hi']))
print('\nwins by season (RMSE):')
for s in sorted(m.season.unique()):
    q = m[m.season == s]; print('  %d  current %.3f  current+level %.3f  revised %.3f' % (s, score(q, 'm0')['rmse'], score(q, 'm0_lvl')['rmse'], score(q, 'p3')['rmse']))
wk = m.groupby('cl').apply(lambda q: pd.Series(dict(a=score(q, 'p3')['rmse'], b=score(q, 'm0_lvl')['rmse'])), include_groups=False)
print('  revised beats current+level in %d of %d weeks' % ((wk.a < wk.b).sum(), len(wk)))
print('\nby position (RMSE, bias):')
for p in POS:
    q = m[m.pos == p]; print('  %s  current %.3f (%+.2f)  revised %.3f (%+.2f)' % (p, score(q, 'm0_lvl')['rmse'], score(q, 'm0_lvl')['bias'], score(q, 'p3')['rmse'], score(q, 'p3')['bias']))
print('\ncalibration: mean actual by decile of projection')
for lab, col in (('current+level', 'm0_lvl'), ('revised', 'p3')):
    q = m.assign(d=pd.qcut(m[col], 10, labels=False)).groupby('d').agg(p=(col, 'mean'), a=('FP', 'mean'))
    sl = np.polyfit(m[col], m.FP, 1)[0]
    print('  %-14s slope %.3f   ' % (lab, sl) + '  '.join('%.1f/%.1f' % (x.p, x.a) for x in q.itertuples()))
print('\ntop of the board: the 30 highest projections each week, mean actual points')
for lab, col in (('season FP/G', 'b_fpg'), ('current+level', 'm0_lvl'), ('revised', 'p3')):
    t = m.sort_values(col, ascending=False).groupby('cl').head(30)
    print('  %-14s projected %.2f  actual %.2f' % (lab, t[col].mean(), t.FP.mean()))
tt = {c: m.sort_values(c, ascending=False).groupby('cl').head(30).groupby('cl').FP.mean() for c in ('m0_lvl', 'p3', 'b_fpg')}
d = (tt['p3'] - tt['m0_lvl']); print('  revised minus current, per pick: %+.3f  (week-level SE %.3f, t=%.2f, weeks won %d/%d)' % (d.mean(), d.std(ddof=1) / np.sqrt(len(d)), d.mean() / (d.std(ddof=1) / np.sqrt(len(d))), (d > 0).sum(), len(d)))
d = (tt['p3'] - tt['b_fpg']); print('  revised minus season FP/G, per pick: %+.3f  (SE %.3f, t=%.2f, weeks won %d/%d)' % (d.mean(), d.std(ddof=1) / np.sqrt(len(d)), d.mean() / (d.std(ddof=1) / np.sqrt(len(d))), (d > 0).sum(), len(d)))
m.to_parquet('data/archive/e7.parquet', index=False)
json.dump({f'{k[0]}_{k[1]}': v for k, v in W.items()}, open('audit/stage2_folds.json', 'w'))
