"""Does recent volume beat season volume for players whose role just changed?

The audit found season-to-date volume as good as any recency weighting on average.
An average can hide a subgroup: a player promoted mid-season has a season mean that
blends two jobs. Test that subgroup directly, inside the full revised pipeline, on
held-out seasons. A rule only goes in if it wins out of sample on the rows it touches
and does not cost anything elsewhere.
"""
import sys; sys.path.insert(0, 'audit')
import numpy as np, pandas as pd, json
from lib import *
import fit_v2 as F

P = json.load(open('fits/model_v2.json'))
raw = load(); raw = raw[raw.season <= 2025]
g = F.features(raw, pd.DataFrame(P['league'])); g['b_fpg'] = g.fpg
e = population(g)
# last two games, from the frame's shifted values
def last2(col):
    s = e[col + '_l3']  # mean of the last up-to-3; use it, the frame has no l2
    return s
gp = e.gp_b.clip(lower=1)
seas = dict(pa=e.pass_att_b / gp, ru=e.rush_att_b / gp, rc=e.rec_b / gp)
rec = dict(pa=e.pass_att_l3, ru=e.rush_att_l3, rc=e.rec_l3)
# opportunity in weighted units, so one ratio covers every position
w = dict(pa=0.482, ru=0.8, rc=1.2)
o_s = sum(w[k] * seas[k] for k in w); o_r = sum(w[k] * rec[k].fillna(seas[k]) for k in w)
e['ratio'] = o_r / o_s.clip(lower=0.5)
e['o_r'] = o_r
res = []
for thr in (1.4, 1.6, 1.8, 2.0, 2.5):
    for minopp in (6, 10, 14):
        flag = (e.ratio >= thr) & (e.o_r >= minopp) & (e.gp_b >= 4)
        q = e.copy()
        for k in ('pa', 'ru', 'rc'):
            q.loc[flag, k] = rec[k][flag].fillna(seas[k][flag])
        q['base'] = F.base(q, P['priors'])
        e['base'] = F.base(e, P['priors'])
        q['p2'] = np.nan; e['p2'] = np.nan
        for s in sorted(e.season.unique()):
            tr, te = e.season != s, e.season == s
            S0 = F.fit_stage2(e[tr]); S1 = F.fit_stage2(q[tr])
            e.loc[te, 'p2'] = F.stage2(e[te], S0); q.loc[te, 'p2'] = F.stage2(q[te], S1)
        a = ((q.p2 - q.FP) ** 2)[flag]; b = ((e.p2 - e.FP) ** 2)[flag]
        d = (a - b); d.index = e.cl[flag].values
        m, lo, hi = (lambda x: (x.mean(), *np.percentile([x.sample(frac=1, replace=True, random_state=i).mean() for i in range(400)], [2.5, 97.5])))(d)
        other = (((q.p2 - q.FP) ** 2) - ((e.p2 - e.FP) ** 2))[~flag].mean()
        res.append((thr, minopp, int(flag.sum()), float(e.ratio[flag].mean()), m, lo, hi, other,
                    float((e.p2 - e.FP)[flag].mean()), float((q.p2 - q.FP)[flag].mean())))
        print('ratio>=%.1f opp>=%2d  flagged %5d  mean ratio %.2f  dMSE on flagged %+.2f [%+.2f, %+.2f]  elsewhere %+.3f  bias season %+.2f -> recent %+.2f' % res[-1], flush=True)
