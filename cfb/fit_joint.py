#!/usr/bin/env python3
"""Refit the opponent effect and the implied-points effect together, in live units.

The live model multiplies a neutral projection by

  mult = 1 + def_z*rating + rank_z*rank_z_score  ( + imp_z*z_self )

where `rating` is the opponent's defense rating, shrunk and then centred and
divided by its own weighted standard deviation. Every coefficient is therefore a
fractional change in the projection per standard deviation of its input, which is
what makes them transferable between leagues and scoring systems.

`def_z = 0.106` was fit that way with no implied-points term in the model. Adding
one cuts the opponent coefficient by about a third, because a soft opponent is part
of why a team's implied total is high this week. Dropping the new term in beside the
old coefficient would count that overlap twice, so both are refit together here,
leave-one-season-out.
"""
import json
import numpy as np
import pandas as pd

from fit_implied import load

OUT = 'fits/joint_fit.json'


def sd_units(tr, te, m):
    """Opponent rating in the live parameterisation: shrink, centre, scale by sd.

    Centre and scale come from the TRAINING seasons only, so the held-out season is
    scored with numbers that never saw it.
    """
    ktr = (tr.d_n/(tr.d_n + m)).values
    kte = (te.d_n/(te.d_n + m)).values
    str_, ste = ktr*tr.R.values, kte*te.R.values
    mu, sd = str_.mean(), str_.std()
    sd = sd if sd > 1e-9 else 1.0
    return (str_ - mu)/sd, (ste - mu)/sd


def main():
    w = load()
    w = w[w.implied_z.notna()].copy()
    w['z_self'] = w.implied_vs_self/w.implied_vs_self.std()
    w = w.dropna(subset=['z_self'])
    w = w[w.team_games_prior >= 1]
    print(f'player-games: {len(w):,}   seasons {int(w.season.min())}-{int(w.season.max())}')

    cfg = json.load(open('fits/implied_fit.json'))
    m = cfg['m_opponent']
    seasons = sorted(w.season.unique())

    variants = {
        'none':            dict(opp=False, imp=False),
        'opponent only':   dict(opp=True,  imp=False),
        'implied only':    dict(opp=False, imp=True),
        'both':            dict(opp=True,  imp=True),
    }
    report, keep = {}, {}
    for name, v in variants.items():
        sse = n = 0
        coefs = []
        for s in seasons:
            tr, te = w[w.season != s], w[w.season == s]
            Rtr, Rte = sd_units(tr, te, m)
            ztr, zte = tr.z_self.values, te.z_self.values
            ctr, cte = [], []
            if v['opp']:
                ctr.append(tr.E.values*Rtr); cte.append(te.E.values*Rte)
            if v['imp']:
                ctr.append(tr.E.values*ztr); cte.append(te.E.values*zte)
            r = (tr.FP - tr.E).values
            if ctr:
                Z = np.c_[tuple(ctr)]
                b, *_ = np.linalg.lstsq(Z, r, rcond=None)
                pred = te.E.values + np.c_[tuple(cte)]@b
                coefs.append(b)
            else:
                b = np.array([]); pred = te.E.values
            sse += ((te.FP.values - pred)**2).sum(); n += len(te)
        rmse = np.sqrt(sse/n)
        cm = np.mean(coefs, axis=0) if coefs else np.array([])
        cs = np.std(coefs, axis=0) if coefs else np.array([])
        report[name] = dict(rmse=rmse, sse=sse, n=n,
                            coefs=[round(float(x), 4) for x in cm],
                            coef_sd=[round(float(x), 4) for x in cs])
        keep[name] = (cm, cs)

    base = report['none']['sse']
    print(f'\nleave-one-season-out, {report["none"]["n"]:,} player-games')
    print(f'{"model":<16}{"RMSE":>9}{"var. explained":>17}   coefficients (per sd)')
    for name in variants:
        r = report[name]
        lab = {'none': '', 'opponent only': 'def_z', 'implied only': 'imp_z',
               'both': 'def_z, imp_z'}[name]
        cs = ', '.join(f'{c:+.4f}' for c in r['coefs'])
        sd = ', '.join(f'{c:.4f}' for c in r['coef_sd'])
        print(f'{name:<16}{r["rmse"]:>9.4f}{100*(1-r["sse"]/base):>16.3f}%   '
              f'{lab}: {cs}' + (f'   (fold sd {sd})' if cs else ''))

    both = report['both']
    opp = report['opponent only']
    print(f'\nimplied points on top of the opponent adjustment: '
          f'{100*(1 - both["sse"]/opp["sse"]):+.3f}% of variance')
    print(f'the opponent coefficient moves {report["opponent only"]["coefs"][0]:+.4f} '
          f'-> {both["coefs"][0]:+.4f} once implied points are in the model')

    # Per position, with both terms, to see whether one position carries it.
    print('\nby position, both terms, leave-one-season-out:')
    for p in ('QB', 'RB', 'REC'):
        x = w[w.pos == p]
        sse = s0 = n = 0
        cf = []
        for s in seasons:
            tr, te = x[x.season != s], x[x.season == s]
            if len(tr) < 500 or len(te) < 100:
                continue
            Rtr, Rte = sd_units(tr, te, m)
            Z = np.c_[tr.E.values*Rtr, tr.E.values*tr.z_self.values]
            b, *_ = np.linalg.lstsq(Z, (tr.FP - tr.E).values, rcond=None)
            pred = te.E.values + np.c_[te.E.values*Rte, te.E.values*te.z_self.values]@b
            sse += ((te.FP.values - pred)**2).sum()
            s0 += ((te.FP.values - te.E.values)**2).sum()
            n += len(te); cf.append(b)
        cm = np.mean(cf, axis=0)
        print(f'  {p:<4} n={n:>7,}  def_z {cm[0]:+.4f}  imp_z {cm[1]:+.4f}  '
              f'variance explained {100*(1-sse/s0):+.3f}%')

    cm, cs = keep['both']
    out = dict(m_opponent=m, n=int(report['both']['n']),
               seasons=[int(s) for s in seasons],
               def_z=round(float(cm[0]), 4), def_z_fold_sd=round(float(cs[0]), 4),
               imp_z=round(float(cm[1]), 4), imp_z_fold_sd=round(float(cs[1]), 4),
               def_z_without_implied=report['opponent only']['coefs'][0],
               gain_over_opponent_pct=round(100*(1 - both['sse']/opp['sse']), 4),
               variants={k: dict(rmse=round(v['rmse'], 4),
                                 var_explained_pct=round(100*(1 - v['sse']/base), 4),
                                 coefs=v['coefs']) for k, v in report.items()})
    json.dump(out, open(OUT, 'w'), indent=1)
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
