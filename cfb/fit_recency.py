#!/usr/bin/env python3
"""Should opportunity be weighted toward recent games?

The model estimates a player's carries, targets and dropbacks from his season totals,
shrunk toward a positional prior. It has no recency term at all, which means a player
who went 8, 6, 28, 11, 41 carries is treated exactly like one who went 18.8 every week.
That is a design choice I never tested, and Navy's quarterback is the case that exposes
it: 41 carries last week against a season average of 18.8.

The test is direct. For every player-game in the archive with at least three prior games
that season, predict this game's volume from (a) the season-to-date mean, (b) the mean of
the last three games, and (c) blends of the two. Whichever predicts best is what the model
should use. Volume, not fantasy points, because volume is what the model projects.

Run on carries and on targets separately, since the answer need not be the same.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as PATHS
import os, json
import numpy as np, pandas as pd

SDV = PATHS.SDV
SEASONS = range(2014, 2026)
MIN_PRIOR = 3


def usage(season):
    """Carries and targets per player-game."""
    p = f'{SDV}/player_stats/parquet/player_stats_{season}.parquet'
    if not os.path.exists(p):
        return None
    A = pd.read_parquet(p, columns=['game_id', 'week', 'team', 'rush_player',
                                    'target_player'])
    out = []
    for col, name in (('rush_player', 'carries'), ('target_player', 'targets')):
        g = (A[A[col].notna() & (A[col] != '')]
             .groupby(['game_id', 'week', 'team', col]).size().rename(name).reset_index()
             .rename(columns={col: 'player'}))
        g['stat'] = name
        out.append(g.rename(columns={name: 'n'}))
    d = pd.concat(out, ignore_index=True)
    d['season'] = season
    return d


def test(d, stat):
    """Season-to-date mean versus last-three mean, on the next game."""
    x = d[d.stat == stat].sort_values(['season', 'player', 'week']).copy()
    g = x.groupby(['season', 'player'])['n']
    x['k'] = g.cumcount()
    # season to date, excluding the current game
    x['std_mean'] = (g.cumsum() - x.n) / x.k.replace(0, np.nan)
    # last three, excluding the current game
    x['l3'] = (g.shift(1).rolling(3, min_periods=3).mean()
               .reset_index(level=[0, 1], drop=True))
    x = x[(x.k >= MIN_PRIOR) & x.std_mean.notna() & x.l3.notna()]
    y = x.n.values
    rows = []
    for w in np.arange(0, 1.01, 0.1):
        p = (1 - w) * x.std_mean.values + w * x.l3.values
        rows.append(dict(weight_on_last3=round(float(w), 1),
                         corr=float(np.corrcoef(p, y)[0, 1]),
                         rmse=float(np.sqrt(((p - y) ** 2).mean())),
                         mae=float(np.abs(p - y).mean())))
    r = pd.DataFrame(rows)
    best = r.loc[r.rmse.idxmin()]
    print(f'\n{stat}: {len(x):,} player-games, {x.season.nunique()} seasons')
    print(r.to_string(index=False))
    print('  season-to-date alone: rmse %.4f   last three alone: rmse %.4f'
          % (r.rmse.iloc[0], r.rmse.iloc[-1]))
    print('  best blend: %.0f%% on the last three, rmse %.4f, %.2f%% better than '
          'season-to-date' % (best.weight_on_last3 * 100, best.rmse,
                              (r.rmse.iloc[0] - best.rmse) / r.rmse.iloc[0] * 100))
    return r, best


def by_volatility(d, stat, w):
    """Does recency matter more for players whose usage has been jumping around?"""
    x = d[d.stat == stat].sort_values(['season', 'player', 'week']).copy()
    g = x.groupby(['season', 'player'])['n']
    x['k'] = g.cumcount()
    x['std_mean'] = (g.cumsum() - x.n) / x.k.replace(0, np.nan)
    x['l3'] = (g.shift(1).rolling(3, min_periods=3).mean()
               .reset_index(level=[0, 1], drop=True))
    x['sd'] = (g.shift(1).rolling(3, min_periods=3).std()
               .reset_index(level=[0, 1], drop=True))
    x = x[(x.k >= MIN_PRIOR) & x.std_mean.notna() & x.l3.notna() & x.sd.notna()]
    x = x[x.std_mean > 0]
    x['cv'] = x.sd / x.std_mean               # how erratic the recent run has been
    x['q'] = pd.qcut(x.cv, 4, labels=False)
    print(f'\n{stat}, by how erratic the player has been (quartiles of recent spread):')
    for q, grp in x.groupby('q'):
        a = np.sqrt(((grp.std_mean - grp.n) ** 2).mean())
        b = np.sqrt((((1 - w) * grp.std_mean + w * grp.l3 - grp.n) ** 2).mean())
        print('  q%d  n=%6d  cv %.2f  season-to-date rmse %.3f  blended %.3f  '
              'gain %+.2f%%' % (q, len(grp), grp.cv.mean(), a, b, (a - b) / a * 100))


if __name__ == '__main__':
    d = pd.concat([x for x in (usage(s) for s in SEASONS) if x is not None],
                  ignore_index=True)
    print('%s player-game rows' % f'{len(d):,}')
    out = {}
    for stat in ('carries', 'targets'):
        r, best = test(d, stat)
        out[stat] = dict(table=r.to_dict('records'),
                         best_weight=float(best.weight_on_last3),
                         rmse_season=float(r.rmse.iloc[0]),
                         rmse_best=float(best.rmse),
                         gain_pct=float((r.rmse.iloc[0] - best.rmse) / r.rmse.iloc[0] * 100))
        by_volatility(d, stat, float(best.weight_on_last3))
    json.dump(out, open('fits/recency.json', 'w'), indent=1)
    print('\nwrote fits/recency.json')
