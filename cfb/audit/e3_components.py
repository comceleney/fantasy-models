import sys; sys.path.insert(0, 'audit')
import numpy as np, pandas as pd
from lib import *
g0 = load()
def run(c, vol):
    pri = {k: v * c for k, v in PRI.items()}
    g = add_rates(g0.copy(), pri)
    gp = g.gp_b.clip(lower=1)
    if vol == 'cur':
        pa = .7 * g.pass_att_b / gp + .3 * g.pass_att_l3.fillna(g.pass_att_b / gp)
        ru = .7 * g.rush_att_b / gp + .3 * g.rush_att_l3.fillna(g.rush_att_b / gp)
        rc = g.rec_b / gp
    elif vol == 'mean':
        pa, ru, rc = g.pass_att_b / gp, g.rush_att_b / gp, g.rec_b / gp
    else:
        pa, ru, rc = g['pass_att_' + vol], g['rush_att_' + vol], g['rec_' + vol]
    g['p'] = base_from(g, pa.fillna(0), ru.fillna(0), rc.fillna(0))
    g['b_fpg'] = g.FP_b / gp
    return population(g)
print('efficiency prior weight (multiple of documented) x volume estimator -> RMSE / MAE')
print('%-8s' % 'prior x' + ''.join('%16s' % v for v in ('cur', 'mean', 'e90', 'e80', 'e65', 'e50')))
res = {}
for c in (4, 1, .5, .25, .1, .03):
    row = []
    for v in ('cur', 'mean', 'e90', 'e80', 'e65', 'e50'):
        e = run(c, v); s = score(e, 'p'); res[(c, v)] = s; row.append('%7.3f / %5.3f' % (s['rmse'], s['mae']))
    print('%-8s' % c + ''.join('%16s' % r for r in row), flush=True)
print('\nbias at each prior weight (cur volume):', {c: round(res[(c, 'cur')]['bias'], 3) for c in (4, 1, .5, .25, .1, .03)})
