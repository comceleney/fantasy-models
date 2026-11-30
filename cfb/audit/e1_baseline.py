import sys; sys.path.insert(0, 'audit')
import numpy as np, pandas as pd, json
from lib import *
g = m0(add_rates(load()))
e = population(g)
print('evaluation population: %s player-games, %d season-weeks, seasons %d-%d'
      % (f'{len(e):,}', e.cl.nunique(), e.season.min(), e.season.max()))
print(e.groupby('pos').size().to_dict())
print()
print('%-34s %7s %7s %7s %7s' % ('', 'MAE', 'RMSE', 'corr', 'bias'))
for lab, col in (('season points per game', 'b_fpg'), ('last three games', 'b_l3'),
                 ('model: volume x shrunk rates', 'm0_nobump'),
                 ('  + QB share bump', 'm0_base'), ('  + defence term (0.106/SD)', 'm0_def')):
    s = score(e, col); print('%-34s %7.3f %7.3f %7.3f %+7.3f' % (lab, s['mae'], s['rmse'], s['corr'], s['bias']))
m = e[e.implied.notna()]
print('\n2020-2025 only, where a betting line exists (%s rows):' % f'{len(m):,}')
for lab, col in (('season points per game', 'b_fpg'), ('  model through defence', 'm0_def'), ('  + market term (current form)', 'm0')):
    s = score(m, col); print('%-34s %7.3f %7.3f %7.3f %+7.3f' % (lab, s['mae'], s['rmse'], s['corr'], s['bias']))
print('\npaired differences in MAE (negative favours the first), week-clustered 95% interval')
for a, b, pop in (('m0_def', 'b_fpg', e), ('m0_def', 'b_l3', e), ('m0_base', 'm0_nobump', e[e.pos == 'QB']),
                  ('m0_def', 'm0_base', e), ('m0', 'm0_def', m)):
    r = paired(pop, a, b)
    print('  %-10s vs %-10s %+.4f  [%+.4f, %+.4f]   naive SE %.4f, clustered SE %.4f (x%.1f)'
          % (a, b, r['diff'], r['lo'], r['hi'], r['naive_se'], r['cluster_se'], r['cluster_se'] / r['naive_se']))
print('\nby position, model through defence vs season average (MAE):')
for p in POS:
    s = e[e.pos == p]; print('  %s  model %.3f  fpg %.3f  bias %+.3f  n=%d' % (p, score(s,'m0_def')['mae'], score(s,'b_fpg')['mae'], score(s,'m0_def')['bias'], len(s)))
g.to_parquet('data/archive/frame_m0.parquet', index=False)
