#!/usr/bin/env python3
"""Rebuild data/odds/history.parquet from the cfbfastR betting archive.

Lost with the container on 2026-11-08 along with everything else under data/odds
except this season's pulls. The archive was recovered from GitHub on 2026-11-09, and
it carries 1.18 million book-level lines back to 2006, which is more than the file it
replaces had.

One row per team-game with the implied points the market gave that team, defined the
way the rest of the model defines it: total/2 - spread/2, median across books so one
stale book cannot move it. A negative spread is the favourite, which is why it is
subtracted.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as PATHS
import os
import numpy as np
import pandas as pd

SDV = PATHS.SDV
OUT = 'data/odds/history.parquet'
SEASONS = range(2014, 2026)


def main():
    b = pd.read_parquet(f'{SDV}/betting/parquet/cfb_line_odds.parquet',
                        columns=['game_id', 'season', 'week', 'market_type', 'abbr',
                                 'lines'])
    b = b[b.season.isin(SEASONS) & b.lines.notna() & b.game_id.notna()]
    b = b.copy()
    b['game_id'] = b.game_id.astype('int64')

    # one total per game, median across books
    tot = (b[(b.market_type == 'total') & (b.abbr == 'over')]
           .groupby('game_id').lines.median().rename('total'))
    # one spread per team-game, median across books
    spr = (b[b.market_type == 'spread']
           .groupby(['game_id', 'abbr']).lines.median().rename('spread')
           .reset_index().rename(columns={'abbr': 'team'}))

    d = spr.merge(tot, on='game_id', how='inner')
    d['implied'] = d.total / 2.0 - d.spread / 2.0
    wk = (b.drop_duplicates('game_id').set_index('game_id')[['season', 'week']])
    d = d.join(wk, on='game_id')

    # Older seasons label the team with a short code rather than the name used in
    # player_stats, so coverage is reported per season and the caller can see which
    # years are actually usable rather than discovering it in a silent empty merge.
    print('implied points per team-game, by season:')
    rows = []
    for s in SEASONS:
        ds = d[d.season == s]
        if not len(ds):
            print('  %d  none' % s)
            continue
        p = f'{SDV}/player_stats/parquet/player_stats_{s}.parquet'
        named = np.nan
        if os.path.exists(p):
            ps = pd.read_parquet(p, columns=['game_id', 'team']).drop_duplicates()
            ps['game_id'] = ps.game_id.astype('int64')
            m = ds.merge(ps, on=['game_id', 'team'], how='inner')
            named = 100.0 * len(m) / max(len(ds), 1)
        print('  %d  %6d team-games, %5.1f%% join player_stats by name'
              % (s, len(ds), named))
        rows.append(dict(season=int(s), n=len(ds), matched=float(named)))

    os.makedirs('data/odds', exist_ok=True)
    out = d[['game_id', 'team', 'season', 'week', 'spread', 'total', 'implied']]
    out.to_parquet(OUT, index=False)
    print('\nwrote %s: %s team-games, %d seasons, implied mean %.2f sd %.2f'
          % (OUT, f'{len(out):,}', out.season.nunique(), out.implied.mean(),
             out.implied.std()))


if __name__ == '__main__':
    main()
