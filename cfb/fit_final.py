#!/usr/bin/env python3
"""Settle the last two questions, then emit the coefficients the model will use.

1. Per-position coefficients or one pooled pair? Running backs come out with an
   implied-points coefficient half again the pooled one, which is plausible on its
   face (rushing touchdowns track team scoring closely) but plausible is not the
   test. Both are scored leave-one-season-out on the same rows.

2. What happens in week 1 and 2? The feature is this week's implied total against
   the team's own average so far, and in week 1 there is no average. Rather than
   switch the term off, the feature is shrunk toward zero by its own sample size,
   k = n/(n+m_team), with m_team fit here. A team with one game of history gets a
   fraction of the adjustment; a team with eight gets nearly all of it.
"""
import json
import numpy as np
import pandas as pd

from fit_implied import load
from fit_joint import sd_units

OUT = 'fits/final_fit.json'
POS = ('QB', 'RB', 'REC')


def main(reception=0.0, out_path=OUT):
    w = load(reception=reception)
    w = w[w.implied_z.notna()].copy()
    sd_self = float(w.implied_vs_self.std())
    w['z_self'] = w.implied_vs_self/sd_self
    # Week 1 has no prior average. Keep those rows, with the feature at zero, so the
    # comparison covers every player-game the live model will actually face.
    w['z_self'] = w.z_self.fillna(0.0)
    w['tg'] = w.team_games_prior.fillna(0.0)
    m = json.load(open('fits/implied_fit.json'))['m_opponent']
    seasons = sorted(w.season.unique())
    print(f'player-games: {len(w):,}  (week-1 rows with no prior average: '
          f'{(w.tg < 1).sum():,})')
    print(f'sd of (implied - team prior mean implied): {sd_self:.3f} points')

    def run(m_team, per_pos):
        """Leave-one-season-out SSE for a given shrink weight and coefficient scheme."""
        sse = n = 0
        coefs = []
        for s in seasons:
            tr, te = w[w.season != s], w[w.season == s]
            Rtr, Rte = sd_units(tr, te, m)
            # m_team = 0 would be 0/0 on a week-1 row, where tg is also 0.
            shrink = lambda tg: np.where(tg + m_team > 0, tg/(tg + m_team), 0.0)
            ktr = shrink(tr.tg.values)
            kte = shrink(te.tg.values)
            ztr, zte = tr.z_self.values*ktr, te.z_self.values*kte
            pred = te.E.values.copy()
            fold = {}
            groups = POS if per_pos else ('ALL',)
            for p in groups:
                itr = slice(None) if p == 'ALL' else (tr.pos == p).values
                ite = slice(None) if p == 'ALL' else (te.pos == p).values
                Etr = tr.E.values[itr]
                Z = np.c_[Etr*Rtr[itr], Etr*ztr[itr]]
                y = (tr.FP.values - tr.E.values)[itr]
                if not (np.isfinite(Z).all() and np.isfinite(y).all()):
                    raise ValueError(
                        f'non-finite design matrix at season {s}, group {p}, '
                        f'm_team={m_team}: Z has {(~np.isfinite(Z)).sum()} bad '
                        f'cells, y has {(~np.isfinite(y)).sum()}')
                b, *_ = np.linalg.lstsq(Z, y, rcond=None)
                Ete = te.E.values[ite]
                pred[ite] = Ete + np.c_[Ete*Rte[ite], Ete*zte[ite]]@b
                fold[p] = b
            sse += ((te.FP.values - pred)**2).sum(); n += len(te)
            coefs.append(fold)
        return sse, n, coefs

    s0 = sum(((w[w.season == s].FP - w[w.season == s].E)**2).sum() for s in seasons)
    n_all = len(w)

    print('\nshrink weight on the team\'s own prior games (pooled coefficients):')
    best = None
    for m_team in [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 9.0]:
        sse, n, _ = run(m_team, False)
        flag = ''
        if best is None or sse < best[0]:
            best = (sse, m_team); flag = ' <-'
        print(f'  m_team {m_team:>4.1f}   RMSE {np.sqrt(sse/n):.4f}   '
              f'variance explained {100*(1-sse/s0):+.3f}%{flag}')
    m_team = best[1]

    print(f'\npooled against per-position, at m_team = {m_team:.1f}:')
    res = {}
    for per_pos in (False, True):
        sse, n, coefs = run(m_team, per_pos)
        res[per_pos] = (sse, n, coefs)
        lab = 'per-position' if per_pos else 'pooled      '
        print(f'  {lab}  RMSE {np.sqrt(sse/n):.4f}   '
              f'variance explained {100*(1-sse/s0):+.3f}%')
    gain = 100*(1 - res[True][0]/res[False][0])
    print(f'  per-position buys {gain:+.3f}% of variance over pooled')
    per_pos = gain > 0.05
    print(f'  -> using {"per-position" if per_pos else "pooled"} coefficients')

    sse, n, coefs = res[per_pos]
    out = dict(n=int(n), seasons=[int(s) for s in seasons],
               m_opponent=float(m), m_team_games=float(m_team),
               sd_implied_vs_self=sd_self,
               per_position=bool(per_pos),
               variance_explained_pct=round(100*(1 - sse/s0), 4),
               rmse=round(float(np.sqrt(sse/n)), 4))
    groups = POS if per_pos else ('ALL',)
    out['coefficients'] = {}
    for p in groups:
        cs = np.array([f[p] for f in coefs])
        out['coefficients'][p] = dict(
            def_z=round(float(cs[:, 0].mean()), 4),
            def_z_fold_sd=round(float(cs[:, 0].std()), 4),
            imp_z=round(float(cs[:, 1].mean()), 4),
            imp_z_fold_sd=round(float(cs[:, 1].std()), 4))
    print('\nfinal coefficients, averaged over the twelve held-out folds:')
    for p, c in out['coefficients'].items():
        print(f'  {p:<4} def_z {c["def_z"]:+.4f} (sd {c["def_z_fold_sd"]:.4f})   '
              f'imp_z {c["imp_z"]:+.4f} (sd {c["imp_z_fold_sd"]:.4f})')
    out['reception'] = float(reception)
    json.dump(out, open(out_path, 'w'), indent=1)
    print(f'\nwrote {out_path}')
    return out


if __name__ == '__main__':
    import sys
    rec = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    path = sys.argv[2] if len(sys.argv) > 2 else OUT
    print(f'=== reception = {rec}  ->  {path}')
    main(reception=rec, out_path=path)
