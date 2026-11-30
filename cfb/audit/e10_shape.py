import sys; sys.path.insert(0, 'audit')
import numpy as np, pandas as pd, json
from lib import *
import fit_v2 as F
P = json.load(open('fits/model_v2.json'))
raw = load(); g = F.features(raw, pd.DataFrame(P['league'])); g['b_fpg'] = g.fpg
pop = population(g); pop = pop[pop.season <= 2025].copy()
pop['base'] = F.base(pop, P['priors']); pop['p2'] = F.stage2(pop, P['stage2'])
m = pop[pop.x_m.notna() & (pop.season >= 2020)].copy()
y = (m.FP - m.p2).values; p2 = m.p2.values[:, None]; x = m.x_m.values; xd = m.x_d.values
def seg(x, knots):
    k = [-np.inf] + list(knots) + [np.inf]
    return np.c_[[np.clip(x, max(a, -9), min(b, 9)) - (0 if a == -np.inf else a) if True else 0 for a, b in zip(k[:-1], k[1:])]].T
def basis(name):
    if name == 'linear': return np.c_[xd, x]
    if name == 'log': return np.c_[xd, np.log1p(np.clip(x, -.9, None))]
    if name == 'tanh': return None
    if name.startswith('pw'):
        knots = [float(v) for v in name[2:].split(',')]
        cols = []; lo = -np.inf
        for hi in knots + [np.inf]:
            cols.append(np.clip(x, lo, hi) - (lo if np.isfinite(lo) else min(0, knots[0])) if np.isfinite(lo) else np.minimum(x, hi) - min(hi, 0)*0)
            lo = hi
        return np.c_[xd, np.c_[cols].T]
def loso(B):
    pred = np.zeros(len(m)); bs = []
    for s in sorted(m.season.unique()):
        tr, te = (m.season != s).values, (m.season == s).values
        b = np.linalg.lstsq((B * p2)[tr], y[tr], rcond=None)[0]; pred[te] = m.p2.values[te] + (B * p2)[te] @ b; bs.append(b)
    return pred, np.array(bs)
m['p0'] = m.p2
print('%-30s %8s %9s   slopes (mean over folds)' % ('market shape (+ defence)', 'RMSE', 'dMSE'))
for name in ('linear', 'log', 'pw0,0.1', 'pw0,0.2', 'pw-0.25,0,0.15,0.35', 'pw-0.2,0,0.1,0.25,0.5'):
    B = basis(name); p, bs = loso(B); m['_p'] = p; r = paired(m, '_p', 'p0', metric='mse', B=400)
    print('%-30s %8.4f %+9.4f   %s' % (name, score(m, '_p')['rmse'], r['diff'], ' '.join('%+.2f' % v for v in bs.mean(0))))
# saturating form: 1 + A*tanh(x/s) with separate A for each side
best = None
for s_ in (.1, .15, .2, .3, .45):
    B = np.c_[xd, np.tanh(np.minimum(x, 0) / s_), np.tanh(np.maximum(x, 0) / s_)]
    p, bs = loso(B); m['_p'] = p; sc = score(m, '_p')['rmse']
    print('%-30s %8.4f %9s   %s' % ('tanh, scale %.2f' % s_, sc, '', ' '.join('%+.3f' % v for v in bs.mean(0))))
