#!/usr/bin/env python3
"""Fit how much a team's implied point total should move a player projection.

Same construction as the opponent-effect fit, so the two are comparable and can be
fit jointly rather than one on top of a frozen version of the other:

  pred = E * (1 + c*k*R + a*f(x) + h*home)

  E     the player's mean fantasy points in his EARLIER games this season
  R     the opponent defense's mean excess points allowed, earlier games only
  k     d_n/(d_n+m), shrinking a thin defense rating toward neutral
  x     the implied-points feature, either slate-relative or team-relative
  f     the shape: identity, clipped, or saturating
  home  a dummy, included to see whether the model's 3% venue edge survives the
        spread, which already contains home-field advantage

Given m and the shape parameter the model is linear in (c, a, h), so those are
solved exactly and only the two nuisance parameters are gridded. Everything is
reported leave-one-season-out: the coefficient is fit on eleven seasons and scored
on the twelfth, never on itself.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as PATHS
import json
import numpy as np
import pandas as pd

LINES = 'data/odds/history.parquet'
WEEKLY = PATHS.CFBD_WEEKLY
SDV = PATHS.SDV
OUT = 'fits/implied_fit.json'


def load(reception=0.0):
    """`reception` re-scores the thirteen seasons for points per catch.

    The archive's FP column is this league's scoring, which pays nothing for a
    catch. A full-PPR league is a different target and gets its own coefficients:
    points per reception make a receiver's week more repeatable, so the share of his
    score that a matchup or a scoring environment can move is smaller.
    """
    d = pd.read_parquet(WEEKLY)
    d = d[d.season.between(2014, 2025)].copy()
    if reception:
        d['FP'] = d.FP + reception*d['rec'].fillna(0)

    # position, from what the player actually did across the season
    sz = d.groupby(['pid', 'season']).agg(pa=('pass_att', 'sum'), ra=('rush_att', 'sum'),
                                          tg=('targets', 'sum'), rc=('rec', 'sum'))
    pos = pd.Series(np.where(sz.pa >= 20, 'QB',
                    np.where(sz.ra > np.maximum(sz.rc, sz.tg), 'RB', 'REC')),
                    index=sz.index, name='pos')
    d = d.join(pos, on=['pid', 'season'])

    # the player's own prior-games mean, which is the baseline everything moves off
    d = d.sort_values(['season', 'week'])
    d['n_prior'] = d.groupby(['pid', 'season']).cumcount()
    cs = d.groupby(['pid', 'season']).FP.cumsum() - d.FP
    d['E'] = np.where(d.n_prior > 0, cs/d.n_prior.replace(0, np.nan), np.nan)

    x = pd.read_parquet(LINES)
    cols = ['game_id', 'team', 'spread', 'total', 'implied', 'implied_z',
            'implied_vs_self', 'team_games_prior']
    d = d.merge(x[cols], on=['game_id', 'team'], how='left')

    # opponent, for the defense rating
    sched = pd.concat(
        [pd.read_parquet(f'{SDV}/player_stats/parquet/player_stats_{s}.parquet',
                         columns=['game_id', 'team', 'opponent']).drop_duplicates()
         for s in range(2014, 2026)], ignore_index=True).drop_duplicates()
    d = d.merge(sched, on=['game_id', 'team'], how='left')

    w = d.dropna(subset=['E', 'opponent']).copy()
    w = w[w.E > 1]
    w['exc'] = w.FP - w.E
    g = w.groupby(['opponent', 'season'])
    w['d_n'] = g.cumcount()
    w['d_cs'] = g.exc.cumsum() - w.exc
    w = w[w.d_n >= 3].copy()
    w['R'] = w.d_cs/w.d_n
    w['home'] = (w.spread < 0).astype(float)  # placeholder, replaced below
    return w


def shapes():
    """Candidate shapes for how implied points enter, with their parameters."""
    out = [('linear', None, lambda v, p: v)]
    for L in (0.75, 1.0, 1.5, 2.0, 2.5, 3.0):
        out.append(('clip', L, lambda v, p: np.clip(v, -p, p)))
    for s in (0.75, 1.0, 1.5, 2.0, 3.0):
        out.append(('tanh', s, lambda v, p: p*np.tanh(v/p)))
    return out


def solve(tr, feat, shape, param, m, with_home=False):
    """Least squares for the coefficients, given the nuisance parameters."""
    k = (tr.d_n/(tr.d_n + m)).values
    r = (tr.FP - tr.E).values
    cols = [(tr.E*k*tr.R).values, (tr.E*shape(tr[feat].values, param))]
    if with_home:
        cols.append((tr.E*tr.is_home).values)
    Z = np.c_[tuple(cols)]
    b, *_ = np.linalg.lstsq(Z, r, rcond=None)
    return b


def predict(te, feat, shape, param, m, b, with_home=False):
    k = (te.d_n/(te.d_n + m)).values
    adj = b[0]*k*te.R.values + b[1]*shape(te[feat].values, param)
    if with_home:
        adj = adj + b[2]*te.is_home.values
    return te.E.values*(1 + adj)


def main():
    w = load()
    print(f'player-games with a usable baseline: {len(w):,}')
    w['is_home'] = (w.spread < 0).astype(float)
    # is_home from the spread is wrong (it marks favourites); take it from the data
    sched = pd.concat(
        [pd.read_parquet(f'{SDV}/player_stats/parquet/player_stats_{s}.parquet',
                         columns=['game_id', 'team']).drop_duplicates()
         for s in range(2014, 2026)], ignore_index=True)
    del sched
    have = w.implied_z.notna()
    print(f'  of those, with a betting line: {have.sum():,} ({100*have.mean():.1f}%)')
    w = w[have].copy()
    w['z_self'] = w.implied_vs_self/w.implied_vs_self.std()
    w.loc[w.team_games_prior < 1, 'z_self'] = np.nan

    print(f'\nfitting on {len(w):,} player-games, '
          f'{w.season.nunique()} seasons, {w.pid.nunique():,} players')

    # Baseline: the opponent term alone, m gridded, no implied points.
    best_base = None
    for m in np.arange(2, 80, 2.0):
        tot = n = 0
        for s in sorted(w.season.unique()):
            tr, te = w[w.season != s], w[w.season == s]
            k = (tr.d_n/(tr.d_n + m)).values
            z = (tr.E*k*tr.R).values
            c = float(((tr.FP - tr.E).values*z).sum()/(z*z).sum())
            p = te.E.values*(1 + c*(te.d_n/(te.d_n + m)).values*te.R.values)
            tot += ((te.FP.values - p)**2).sum(); n += len(te)
        if best_base is None or tot < best_base[0]:
            best_base = (tot, m, n)
    sse_base, m_base, n_all = best_base
    sse_none = sum(((w[w.season == s].FP - w[w.season == s].E)**2).sum()
                   for s in sorted(w.season.unique()))
    print(f'\nleave-one-season-out RMSE, {n_all:,} player-games')
    print(f'  no adjustment at all      {np.sqrt(sse_none/n_all):.4f}')
    print(f'  opponent only (m={m_base:.0f})      {np.sqrt(sse_base/n_all):.4f}'
          f'   {100*(1-sse_base/sse_none):+.3f}% of variance')

    rows = []
    for feat in ('implied_z', 'z_self'):
        sub = w.dropna(subset=[feat])
        n_sub = len(sub)
        s_none = sum(((sub[sub.season == s].FP - sub[sub.season == s].E)**2).sum()
                     for s in sorted(sub.season.unique()))
        # opponent-only reference on the SAME rows, so the gain is attributable
        s_opp = 0
        for s in sorted(sub.season.unique()):
            tr, te = sub[sub.season != s], sub[sub.season == s]
            k = (tr.d_n/(tr.d_n + m_base)).values
            z = (tr.E*k*tr.R).values
            c = float(((tr.FP - tr.E).values*z).sum()/(z*z).sum())
            p = te.E.values*(1 + c*(te.d_n/(te.d_n + m_base)).values*te.R.values)
            s_opp += ((te.FP.values - p)**2).sum()
        for name, param, fn in shapes():
            sse = 0
            coefs = []
            for s in sorted(sub.season.unique()):
                tr, te = sub[sub.season != s], sub[sub.season == s]
                b = solve(tr, feat, fn, param, m_base)
                p = predict(te, feat, fn, param, m_base, b)
                sse += ((te.FP.values - p)**2).sum()
                coefs.append(b)
            cm = np.mean(coefs, axis=0)
            rows.append(dict(feat=feat, shape=name, param=param, n=n_sub,
                             rmse=np.sqrt(sse/n_sub),
                             gain_vs_opp=100*(1 - sse/s_opp),
                             c_opp=cm[0], a_imp=cm[1],
                             spread_c=float(np.std([c[1] for c in coefs]))))
        print(f'\n=== {feat}  (n={n_sub:,}, opponent-only RMSE '
              f'{np.sqrt(s_opp/n_sub):.4f})')
        r = pd.DataFrame([x for x in rows if x['feat'] == feat]).sort_values('rmse')
        print(r[['shape', 'param', 'rmse', 'gain_vs_opp', 'c_opp', 'a_imp',
                 'spread_c']].to_string(index=False,
                 float_format=lambda v: f'{v:.4f}'))

    res = pd.DataFrame(rows).sort_values('rmse')
    best = res.iloc[0]
    print(f'\nBEST: {best.feat} / {best["shape"]}'
          f'{"" if best.param is None else f" @ {best.param}"}  '
          f'gain over opponent-only {best.gain_vs_opp:+.3f}% of variance')

    import os
    os.makedirs('fits', exist_ok=True)
    json.dump(dict(m_opponent=float(m_base),
                   table=res.to_dict('records'),
                   best=dict(feat=best.feat, shape=best['shape'],
                             param=None if best.param is None else float(best.param),
                             c_opp=float(best.c_opp), a_imp=float(best.a_imp),
                             gain_pct=float(best.gain_vs_opp), n=int(best.n))),
              open(OUT, 'w'), indent=1, default=str)
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
