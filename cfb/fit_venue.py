#!/usr/bin/env python3
"""Refit the venue edge alongside the opponent and implied-points terms.

The model multiplies a home projection by 1.03 and an away one by 0.97, a figure
set by hand before lines were available. A betting spread already contains
home-field advantage: home teams on this data are implied for 4.20 more points than
away teams, and the implied-points feature correlates +0.249 with playing at home.
So the two terms overlap and applying both at full strength counts the venue twice,
worth about another 3.8% on a running back.

All three are therefore fit together, leave-one-season-out, and the venue
coefficient that comes out is the one to use whenever the implied term is active.
`home_edge` stays as it is for the rows where no line is available.
"""
import json
import numpy as np
import pandas as pd

from fit_implied import load
from fit_joint import sd_units

POS = ('QB', 'RB', 'REC')
OUT = 'fits/venue_fit.json'


def main(reception=0.0, out_path=OUT):
    w = load(reception=reception)
    w = w[w.implied_z.notna()].copy()
    w['z_self'] = (w.implied_vs_self/w.implied_vs_self.std()).fillna(0.0)
    w['tg'] = w.team_games_prior.fillna(0.0)

    h = pd.read_parquet('data/odds/is_home.parquet')
    w = w.merge(h, on=['game_id', 'team'], how='inner')
    # centred so the coefficient reads as the edge either side of neutral, which is
    # how home_edge is written in the config
    w['venue'] = np.where(w.is_home == 1, 1.0, -1.0)

    cfg = json.load(open('fits/final_fit.json'))
    m, m_team = cfg['m_opponent'], cfg['m_team_games']
    seasons = sorted(w.season.unique())
    print(f'player-games with a line and a resolved venue: {len(w):,}')
    print(f'  home {int((w.is_home == 1).sum()):,}  '
          f'away {int((w.is_home == 0).sum()):,}')

    def run(terms):
        sse = n = 0
        coefs = {p: [] for p in POS}
        for s in seasons:
            tr, te = w[w.season != s], w[w.season == s]
            Rtr, Rte = sd_units(tr, te, m)
            k = lambda tg: np.where(tg + m_team > 0, tg/(tg + m_team), 0.0)
            ztr, zte = tr.z_self.values*k(tr.tg.values), te.z_self.values*k(te.tg.values)
            cols = {'opp': (Rtr, Rte), 'imp': (ztr, zte),
                    'venue': (tr.venue.values, te.venue.values)}
            pred = te.E.values.copy()
            for p in POS:
                itr, ite = (tr.pos == p).values, (te.pos == p).values
                Etr, Ete = tr.E.values[itr], te.E.values[ite]
                Z = np.c_[tuple(Etr*cols[t][0][itr] for t in terms)]
                b, *_ = np.linalg.lstsq(Z, (tr.FP.values - tr.E.values)[itr],
                                        rcond=None)
                pred[ite] = Ete + np.c_[tuple(Ete*cols[t][1][ite]
                                              for t in terms)]@b
                coefs[p].append(b)
            sse += ((te.FP.values - pred)**2).sum(); n += len(te)
        return sse, n, {p: np.array(v) for p, v in coefs.items()}

    s0 = sum(((w[w.season == s].FP - w[w.season == s].E)**2).sum() for s in seasons)
    sets = [('venue',), ('opp', 'imp'), ('opp', 'venue'), ('opp', 'imp', 'venue')]
    print(f'\nleave-one-season-out, {len(w):,} player-games')
    results = {}
    for terms in sets:
        sse, n, cf = run(terms)
        results[terms] = (sse, n, cf)
        print(f'  {"+".join(terms):<22} RMSE {np.sqrt(sse/n):.4f}   '
              f'variance explained {100*(1-sse/s0):+.3f}%')

    full = results[('opp', 'imp', 'venue')]
    noimp = results[('opp', 'venue')]
    print(f'\nlines on top of opponent and venue: '
          f'{100*(1-full[0]/noimp[0]):+.3f}% of variance')

    print('\nvenue coefficient, with and without the implied term '
          '(the config\'s hand-set value is 0.0300):')
    for p in POS:
        a = results[('opp', 'venue')][2][p][:, 1].mean()
        b = full[2][p][:, 2].mean()
        sd = full[2][p][:, 2].std()
        print(f'  {p:<4} without lines {a:+.4f}   with lines {b:+.4f} '
              f'(fold sd {sd:.4f})   shrinks {100*(1-b/a) if a else 0:+.0f}%')

    out = dict(reception=float(reception), n=int(full[1]),
               seasons=[int(s) for s in seasons],
               m_opponent=m, m_team_games=m_team,
               variance_explained_pct=round(100*(1-full[0]/s0), 4),
               coefficients={})
    print('\nfinal three-term coefficients:')
    for p in POS:
        c = full[2][p]
        out['coefficients'][p] = dict(
            def_z=round(float(c[:, 0].mean()), 4),
            imp_z=round(float(c[:, 1].mean()), 4),
            venue=round(float(c[:, 2].mean()), 4),
            def_z_sd=round(float(c[:, 0].std()), 4),
            imp_z_sd=round(float(c[:, 1].std()), 4),
            venue_sd=round(float(c[:, 2].std()), 4))
        d = out['coefficients'][p]
        print(f'  {p:<4} def_z {d["def_z"]:+.4f}  imp_z {d["imp_z"]:+.4f}  '
              f'venue {d["venue"]:+.4f}')
    json.dump(out, open(out_path, 'w'), indent=1)
    print(f'\nwrote {out_path}')


if __name__ == '__main__':
    import sys
    rec = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    path = sys.argv[2] if len(sys.argv) > 2 else OUT
    main(reception=rec, out_path=path)
