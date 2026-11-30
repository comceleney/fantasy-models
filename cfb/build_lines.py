#!/usr/bin/env python3
"""Build a per-team-game table of spread, total and implied points, 2014-2025.

Source is the cfbfastR betting archive already on disk, the same archive the
thirteen-season player data comes from, so the lines and the player-games share
`game_id` and need no fuzzy matching between them.

The one real problem is the team field. From 2020 it carries the full team name and
joins straight to the player data. Before that it carries a bookmaker abbreviation
("ACU", "AF"), and those have to be resolved. Taking the most common team among an
abbreviation's games is wrong: it put ACU on Air Force in 2016, because a thin
abbreviation shares games with whoever it played. The correct team must appear in
EVERY game that abbreviation appears in, so the resolution is a set intersection
across its games, pooled over seasons to pin down the abbreviations that are
ambiguous within a single season.

Writes data/odds/history.parquet with one row per team-game.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as PATHS
import os
import numpy as np
import pandas as pd

SDV = PATHS.SDV
LINES = f'{SDV}/betting/parquet/cfb_line_odds.parquet'
SEASONS = range(2014, 2026)
OUT = 'data/odds/history.parquet'


def _player_games(seasons):
    """game_id -> set of the two teams, and the (game_id, team) -> opponent map."""
    frames = []
    for s in seasons:
        p = f'{SDV}/player_stats/parquet/player_stats_{s}.parquet'
        if not os.path.exists(p):
            continue
        frames.append(pd.read_parquet(p, columns=['game_id', 'season', 'week', 'team'])
                        .drop_duplicates())
    g = pd.concat(frames, ignore_index=True).drop_duplicates()
    return g


def crosswalk(med, pg):
    """Resolve the lines' team field to the player data's team names.

    `med` has one row per (season, game_id, team_field). Returns {(season, field): team}.
    A field that already IS a team name resolves to itself for free; the rest go
    through the intersection.
    """
    sets = {g: set(v) for g, v in pg.groupby('game_id').team.unique().items()}
    known = set(pg.team.unique())
    out, unresolved = {}, []
    # Within a season first, then pooled across all seasons for whatever is left.
    for (season, field), s in med.groupby(['season', 'field']):
        if field in known:
            out[(season, field)] = field
            continue
        got = [sets[g] for g in s.game_id if g in sets]
        inter = set.intersection(*got) if got else set()
        if len(inter) == 1:
            out[(season, field)] = inter.pop()
        else:
            unresolved.append((season, field))
    pooled = {}
    for season, field in unresolved:
        s = med[med.field == field]
        got = [sets[g] for g in s.game_id if g in sets]
        inter = set.intersection(*got) if got else set()
        if len(inter) == 1:
            pooled[(season, field)] = inter.pop()
    out.update(pooled)
    return out, len(unresolved), len(pooled)


def build():
    d = pd.read_parquet(LINES)
    d = d[d.season.isin(SEASONS)]
    pg = _player_games(SEASONS)

    # Median across books. The spread is per team and signed; the total is per game.
    sp = (d[d.market_type == 'spread']
          .groupby(['season', 'game_id', 'abbr']).lines.median()
          .rename('spread').reset_index().rename(columns={'abbr': 'field'}))
    tot = (d[d.market_type == 'total']
           .groupby(['game_id']).lines.median().rename('total').reset_index())
    nbooks = (d[d.market_type == 'spread']
              .groupby(['season', 'game_id', 'abbr']).lines.size()
              .rename('n_books').reset_index().rename(columns={'abbr': 'field'}))
    sp = sp.merge(nbooks, on=['season', 'game_id', 'field'])

    xw, n_unres, n_pooled = crosswalk(sp, pg)
    sp['team'] = [xw.get((s, f)) for s, f in zip(sp.season, sp.field)]
    resolved = sp.team.notna()
    print(f'team fields: {sp.field.nunique()} distinct, '
          f'{n_unres} ambiguous within season, {n_pooled} of those fixed by pooling')
    print(f'spread rows resolved: {100*resolved.mean():.1f}%')
    sp = sp[resolved]

    # One line per team-game. A game with both teams present also gives each side's
    # opponent, which is what lets the live board match on the matchup rather than
    # the team.
    x = sp.merge(tot, on='game_id', how='inner').dropna(subset=['spread', 'total'])
    x = x.drop_duplicates(subset=['game_id', 'team'])
    pair = x.groupby('game_id').team.transform('size')
    x = x[pair == 2].copy()
    opp = x[['game_id', 'team']].copy()
    x = x.merge(opp.rename(columns={'team': 'opponent'}), on='game_id')
    x = x[x.team != x.opponent]

    x['implied'] = x.total/2 - x.spread/2
    # Standardised against the week's own slate, which is how the live board does it.
    g = x.groupby(['season', 'game_id']).ngroup()
    wk = pg[['game_id', 'week']].drop_duplicates('game_id')
    x = x.merge(wk, on='game_id', how='left')
    s = x.groupby(['season', 'week']).implied
    x['implied_z'] = (x.implied - s.transform('mean'))/s.transform('std')
    # And against the team's own usual environment this season, prior games only, so
    # a team that is always in shootouts does not read as a shootout every week.
    x = x.sort_values(['season', 'team', 'week'])
    k = x.groupby(['season', 'team']).implied
    prior_n = k.cumcount()
    prior_mean = (k.cumsum() - x.implied)/prior_n.replace(0, np.nan)
    x['implied_vs_self'] = np.where(prior_n > 0, x.implied - prior_mean, np.nan)
    x['team_games_prior'] = prior_n

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    x.to_parquet(OUT, index=False)
    print(f'\nwrote {OUT}: {len(x):,} team-games, '
          f'{x.season.min():.0f}-{x.season.max():.0f}')
    print(x.groupby('season').agg(team_games=('team', 'size'),
                                  games=('game_id', 'nunique'),
                                  books=('n_books', 'median'),
                                  implied_mean=('implied', 'mean')).round(1).to_string())
    return x


if __name__ == '__main__':
    build()
