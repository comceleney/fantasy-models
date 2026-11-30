#!/usr/bin/env python3
"""A defense and special teams metric that weighs the unit against the matchup.

Sorting defenses on the opponent's implied points alone is wrong, and obviously so: it
puts a 13.8-a-game unit ahead of a 30.8-a-game unit over two points of opponent total.
The fix is to stop choosing the weight by hand and measure it.

The first attempt tried to rebuild defense fantasy points from the play-by-play, the way
the kicker model was built. That failed, and the failure is recorded here rather than
buried: the archive's defensive events are too thin to rebuild a score from. Fumble
recoveries appear in 0.1% of team-games and pass breakups in none, and half of all
team-games carry no sack at all, which is not football. A reconstruction on that basis
came out at mean 21.3 and standard deviation 24.2 a game against a real distribution of
15.0 and 5.2. Wrong scale, wrong spread, discarded.

What is measurable is a chain of three links, each fitted on data that was observed
rather than reconstructed:

  1. POINTS ALLOWED, which is the dominant term in any defense scoring system, is in the
     archive for every game. Fit it on the unit's own prior average and the opponent's
     implied points, leave-one-season-out across twelve seasons. That gives how many
     points a defense actually gives up per point of opponent expectation.
  2. FANTASY POINTS PER POINT ALLOWED comes from this season's real Fantrax totals
     against real points allowed, across every team. No reconstruction on either side.
  3. MULTIPLY THEM. The product is fantasy points per point of opponent implied, which
     is the exchange rate the metric needs.

A unit's own average is then adjusted for the schedule it has already played, using the
same exchange rate, so that a defense fattened on bad offenses is marked back down.

Writes fits/defense.json.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as PATHS
import os, json, sys
import numpy as np, pandas as pd

SDV = PATHS.SDV
SEASONS = range(2014, 2026)
# Any season-to-date Fantrax DST export works here; default to the newest weekly one.
import glob as _g
_dst = sorted(_g.glob('data/fantrax/defense-wk*.csv'))
D_CSV = sys.argv[1] if len(sys.argv) > 1 else (_dst[-1] if _dst else 'data/fantrax/defense.csv')


def points_allowed(season):
    """One row per team-game: what that defense gave up."""
    p = f'{SDV}/player_stats/parquet/player_stats_{season}.parquet'
    if not os.path.exists(p):
        return None
    A = pd.read_parquet(p, columns=['game_id', 'week', 'team', 'opponent',
                                    'opponent_score'])
    t = A.groupby(['game_id', 'team']).agg(week=('week', 'max'),
                                           opponent=('opponent', 'first'),
                                           pa=('opponent_score', 'max')).reset_index()
    t['season'] = season
    return t


def shrunk(d, col, pm=2.0):
    """The unit's own average over its earlier games this season, shrunk to the league."""
    d = d.sort_values(['season', 'week']).copy()
    mu = d[col].mean()
    g = d.groupby(['season', 'team'])[col]
    d['prior'] = (g.cumsum() - d[col] + mu * pm) / (g.cumcount() + pm)
    d['n_prior'] = g.cumcount().values
    return d


def loso(d, y, cols):
    rows = []
    for s in sorted(d.season.unique()):
        tr, te = d[d.season != s], d[d.season == s]
        mu = {c: tr[c].mean() for c in cols}
        X = np.c_[np.ones(len(tr)), *[tr[c] - mu[c] for c in cols]]
        Z = np.c_[np.ones(len(te)), *[te[c] - mu[c] for c in cols]]
        b = np.linalg.lstsq(X, tr[y].values, rcond=None)[0]
        p = Z @ b
        rows.append(dict(season=s, b=b, corr=float(np.corrcoef(p, te[y])[0, 1]),
                         rmse=float(np.sqrt(((p - te[y]) ** 2).mean()))))
    return pd.DataFrame(rows)


def link1():
    """Points allowed against the opponent's implied points, on observed data."""
    d = pd.concat([x for x in (points_allowed(s) for s in SEASONS) if x is not None],
                  ignore_index=True)
    L = pd.read_parquet('data/odds/history.parquet').rename(columns={'Team': 'team'})
    L = L[['game_id', 'team', 'implied']].drop_duplicates(['game_id', 'team'])
    opp = L.rename(columns={'team': 'opponent', 'implied': 'opp_implied'})
    d = d.merge(opp, on=['game_id', 'opponent'], how='inner')
    d = shrunk(d, 'pa')
    d = d[(d.n_prior >= 1) & d.week.between(2, 15)]
    own = loso(d, 'pa', ['prior'])
    opp_ = loso(d, 'pa', ['opp_implied'])
    both = loso(d, 'pa', ['prior', 'opp_implied'])
    b = np.mean(np.stack(both.b.values), axis=0)
    print('link 1: points allowed, %s team-games, %d seasons'
          % (f'{len(d):,}', d.season.nunique()))
    for nm, r in (('own average only', own), ('opponent line only', opp_),
                  ('both', both)):
        print('   %-19s corr %.4f  rmse %.3f' % (nm, r['corr'].mean(), r['rmse'].mean()))
    print('   PA = %.2f + %.4f*(own prior) + %.4f*(opponent implied), both centred'
          % (b[0], b[1], b[2]))
    print('   season-to-season spread of the opponent term: %.4f to %.4f'
          % (min(x[2] for x in both.b), max(x[2] for x in both.b)))
    return d, b, dict(corr_own=float(own['corr'].mean()),
                      corr_opp=float(opp_['corr'].mean()),
                      corr_both=float(both['corr'].mean()),
                      rmse_own=float(own['rmse'].mean()),
                      rmse_both=float(both['rmse'].mean()),
                      n=int(len(d)), seasons=int(d.season.nunique()),
                      w_prior=float(b[1]), w_opp=float(b[2]),
                      prior_mean=float(d.prior.mean()),
                      opp_mean=float(d.opp_implied.mean()),
                      wins=int((both['rmse'].values < own['rmse'].values).sum()))


def link2():
    """Fantasy points per point allowed, from this season's real totals."""
    A = pd.read_parquet(f'{SDV}/player_stats/parquet/player_stats_2026.parquet',
                        columns=['game_id', 'team', 'opponent_score'])
    pa = A.groupby(['game_id', 'team']).opponent_score.max().groupby('team')
    cur = pd.DataFrame(dict(pa_g=pa.mean(), gp_a=pa.size()))
    E = pd.read_csv(D_CSV)
    E['fpg'] = pd.to_numeric(E['FP/G'], errors='coerce')
    E['gp'] = pd.to_numeric(E.GP, errors='coerce')
    E['ros'] = pd.to_numeric(E.Ros.astype(str).str.rstrip('%'), errors='coerce')
    m = E.merge(cur, left_on='Player', right_index=True, how='inner')
    m = m[(m.gp == m.gp_a) & m.fpg.notna() & (m.gp >= 4)]
    X = np.c_[np.ones(len(m)), m.pa_g]
    b = np.linalg.lstsq(X, m.fpg.values, rcond=None)[0]
    r = float(np.corrcoef(m.pa_g, m.fpg)[0, 1])
    print('\nlink 2: fantasy points against points allowed, %d teams this season' % len(m))
    print('   FP/G = %.2f %+.4f * points allowed per game   (corr %.3f, R2 %.3f)'
          % (b[0], b[1], r, r * r))
    return m, b, r


if __name__ == '__main__':
    d1, b1, s1 = link1()
    m2, b2, r2 = link2()
    # link 3: the exchange rate. One point of opponent implied moves points allowed by
    # b1[2], and each point allowed moves fantasy points by b2[1].
    rate = float(b1[2] * b2[1])
    print('\nlink 3: one point of opponent implied is worth %.3f fantasy points '
          'to a defense' % rate)
    print('   (%.4f points allowed per point of line, %.4f fantasy points per point '
          'allowed)' % (b1[2], b2[1]))
    swing = rate * (d1.opp_implied.quantile(0.95) - d1.opp_implied.quantile(0.05))
    print('   across the 5th to 95th percentile of opponents that is %.1f points, '
          'against a %.1f point spread in unit quality itself (sd %.2f)'
          % (swing, m2.fpg.max() - m2.fpg.min(), m2.fpg.std()))

    # a direct cross-sectional check: does a schedule of weak offenses show up in a
    # unit's season average at roughly this rate?
    A = pd.read_parquet(f'{SDV}/player_stats/parquet/player_stats_2026.parquet',
                        columns=['game_id', 'week', 'team', 'opponent'])
    sched = A.groupby(['game_id', 'team']).agg(week=('week', 'max'),
                                               opponent=('opponent', 'first')).reset_index()
    C = pd.read_parquet('data/odds/cfbd_2026.parquet')
    from cfbproj import odds
    name = {}
    for ab, nm in odds.SCHOOLS.items():
        name[nm if isinstance(nm, str) else nm[0]] = ab
    sched['opp_ab'] = sched.opponent.map(name)
    C2 = C[['Team', 'week', 'implied']].rename(columns={'Team': 'opp_ab'})
    sched = sched.merge(C2, on=['opp_ab', 'week'], how='inner')
    faced = sched.groupby('team').implied.mean().rename('faced')
    m3 = m2.merge(faced, left_on='Player', right_index=True, how='inner')
    X = np.c_[np.ones(len(m3)), m3.faced]
    b3 = np.linalg.lstsq(X, m3.fpg.values, rcond=None)[0]
    print('\ncross-section check: %d teams, FP/G = %.2f %+.4f * average opponent '
          'implied faced (corr %.3f)'
          % (len(m3), b3[0], b3[1], float(np.corrcoef(m3.faced, m3.fpg)[0, 1])))
    print('   the chain says %.3f, the cross-section says %.3f' % (rate, b3[1]))

    json.dump(dict(rate=rate, rate_cross=float(b3[1]),
                   pa_per_line=float(b1[2]), fp_per_pa=float(b2[1]),
                   pa_prior_w=float(b1[1]), link1=s1,
                   link2=dict(n=int(len(m2)), intercept=float(b2[0]),
                              slope=float(b2[1]), corr=r2),
                   league_fpg=float(m2.fpg.mean()), league_fpg_sd=float(m2.fpg.std()),
                   league_pa=float(m2.pa_g.mean()),
                   faced_mean=float(m3.faced.mean()),
                   opp_mean=float(d1.opp_implied.mean())),
              open('fits/defense.json', 'w'), indent=1)
    print('\nwrote fits/defense.json')
