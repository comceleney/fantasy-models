#!/usr/bin/env python3
"""Is there a kicker model worth publishing?

The league scores a field goal by distance, 3 points under 40 yards, 4 from 40 to 49
and 5 from 50, with 1 for an extra point and nothing for a miss. That was recovered by
regressing the Fantrax points column on makes, extra points and misses (R2 0.9976,
3.44 per make) and then confirmed exactly against this season's archive: Purdue's
kicker at 13 makes worth 41 by distance plus 20 extra points is the 61 Fantrax shows.

The archive carries every field-goal attempt with its distance but no extra points, so
extra points are estimated from the final score as (score - 3*makes)/7. Against this
season's Fantrax totals that estimate correlates 0.92, and reconstructed season points
correlate 0.95 with a mean error of 0.5 points a game. Good enough to fit on, not good
enough to publish as a player's actual total.

The question this answers is narrow: does the betting market's implied points for a
team beat simply using the kicker's own average? If it does not, there is no kicker
model and the honest thing is to say so.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as PATHS
import os, sys
import numpy as np, pandas as pd

SDV = PATHS.SDV
SEASONS = range(2014, 2026)
COLS = ['game_id', 'season', 'week', 'team', 'team_score',
        'field_goal_attempt_player', 'field_goal_made_player', 'field_goal_made_stat']

def fg_points(dist):
    return np.where(dist >= 50, 5, np.where(dist >= 40, 4, 3))

def team_games(season):
    p = f'{SDV}/player_stats/parquet/player_stats_{season}.parquet'
    if not os.path.exists(p):
        return None
    d = pd.read_parquet(p, columns=COLS)
    # team_score is a running score on each play, so the final is the max per team-game
    fin = d.groupby(['game_id', 'team']).team_score.max().rename('score')
    made = d[d.field_goal_made_player.notna()].copy()
    made['p'] = fg_points(made.field_goal_made_stat.values)
    g = made.groupby(['game_id', 'team']).agg(fgm=('p', 'size'), fgpts=('p', 'sum'))
    t = fin.to_frame().join(g).fillna({'fgm': 0, 'fgpts': 0}).reset_index()
    # the kicker who took the most attempts for a team that season owns its games
    att = (d[d.field_goal_attempt_player.notna()]
           .groupby(['team', 'field_goal_attempt_player']).size().rename('n').reset_index()
           .sort_values('n', ascending=False).drop_duplicates('team'))
    t = t.merge(att[['team', 'field_goal_attempt_player']].rename(
        columns={'field_goal_attempt_player': 'kicker'}), on='team', how='left')
    t['xp'] = ((t.score - 3 * t.fgm) / 7).clip(lower=0).round()
    t['K'] = t.fgpts + t.xp
    t['season'] = season
    wk = d.groupby(['game_id', 'team']).week.max().rename('week').reset_index()
    return t.merge(wk, on=['game_id', 'team'], how='left')

def build():
    out = [x for x in (team_games(s) for s in SEASONS) if x is not None]
    t = pd.concat(out, ignore_index=True)
    L = pd.read_parquet('data/odds/history.parquet')
    key = [c for c in ('game_id', 'team') if c in L.columns]
    if 'Team' in L.columns and 'team' not in L.columns:
        L = L.rename(columns={'Team': 'team'}); key = ['game_id', 'team']
    t = t.merge(L[key + ['implied']].drop_duplicates(key), on=key, how='inner')
    assert 'week' in t.columns and t.week.dtype.kind in 'if', 'week lost in the merge'
    return t.dropna(subset=['K', 'implied', 'kicker'])

def shrunk_prior(d, pm_games=2.0):
    """Each kicker's average over his earlier games this season, shrunk to the league
    mean. A kicker with one game behind him is mostly the league; by week six he is
    mostly himself."""
    d = d.sort_values(['season', 'week']).copy()
    mu = d.K.mean()
    g = d.groupby(['season', 'kicker']).K
    csum = g.cumsum() - d.K
    cnt = g.cumcount()
    d['prior'] = (csum + mu * pm_games) / (cnt + pm_games)
    d['n_prior'] = cnt
    return d

def loso(d, use_implied):
    """Leave one season out. Fit on the other eleven, score the held-out one."""
    rows = []
    for s in sorted(d.season.unique()):
        tr, te = d[d.season != s], d[d.season == s]
        if use_implied:
            X = np.c_[np.ones(len(tr)), tr.prior, tr.implied - tr.implied.mean()]
            Z = np.c_[np.ones(len(te)), te.prior, te.implied - tr.implied.mean()]
        else:
            X = np.c_[np.ones(len(tr)), tr.prior]
            Z = np.c_[np.ones(len(te)), te.prior]
        b = np.linalg.lstsq(X, tr.K.values, rcond=None)[0]
        p = Z @ b
        rows.append(dict(season=s, n=len(te), b=b,
                         corr=float(np.corrcoef(p, te.K)[0, 1]),
                         rmse=float(np.sqrt(((p - te.K) ** 2).mean()))))
    return pd.DataFrame(rows)

if __name__ == '__main__':
    d = build()
    d = d[d.week.between(2, 15)]
    d = shrunk_prior(d)
    d = d[d.n_prior >= 1]
    print(f'{len(d):,} kicker-games, {d.season.nunique()} seasons, '
          f'{d.kicker.nunique():,} kickers')
    print('mean %.2f sd %.2f' % (d.K.mean(), d.K.std()))

    # shape first: is this monotone in implied points, or does it turn over when a team
    # scores enough that drives end in touchdowns instead of field goals?
    q = pd.qcut(d.implied, 8, labels=False)
    oct_ = d.assign(q=q).groupby('q').agg(
        implied=('implied', 'mean'), K=('K', 'mean'),
        fg=('fgpts', 'mean'), xp=('xp', 'mean'), n=('K', 'size')).round(2)
    print('\nby implied-points octile:')
    print(oct_.to_string())

    a, b = loso(d, False), loso(d, True)
    print('\nleave-one-season-out, kicker own average alone:')
    print('  corr %.4f  rmse %.3f' % (a['corr'].mean(), a['rmse'].mean()))
    print('own average + implied points:')
    print('  corr %.4f  rmse %.3f' % (b['corr'].mean(), b['rmse'].mean()))
    print('  implied coefficient by season: %s' %
          np.round([x[2] for x in b.b], 4).tolist())
    gain = (a['rmse'].mean() - b['rmse'].mean()) / a['rmse'].mean() * 100
    print('  error reduction %.2f%%, wins %d of %d seasons'
          % (gain, int((b['rmse'].values < a['rmse'].values).sum()), len(a)))
    coef = float(np.mean([x[2] for x in b.b]))
    inter = float(np.mean([x[0] for x in b.b])); slope = float(np.mean([x[1] for x in b.b]))
    print('\npooled: K = %.3f + %.3f*prior + %.4f*(implied - %.2f)'
          % (inter, slope, coef, d.implied.mean()))
    import json
    json.dump(dict(n=len(d), seasons=int(d.season.nunique()), mean=float(d.K.mean()),
                   sd=float(d.K.std()), implied_mean=float(d.implied.mean()),
                   # the fit is linear, so a line far outside what it was fit on gets
                   # clipped rather than extrapolated
                   implied_p99=float(d.implied.quantile(0.99)),
                   implied_max=float(d.implied.max()),
                   intercept=inter, slope=slope, implied=coef,
                   octiles=oct_.reset_index().to_dict('records'),
                   corr_own=float(a['corr'].mean()), corr_imp=float(b['corr'].mean()),
                   rmse_own=float(a['rmse'].mean()), rmse_imp=float(b['rmse'].mean()),
                   gain_pct=float(gain)),
              open('fits/kicker.json', 'w'), indent=1)
    print('wrote fits/kicker.json')
