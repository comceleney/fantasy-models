#!/usr/bin/env python3
"""Player-game box scores for 2014-2026 from the cfbfastR play-level archive.

One row per player per game, scored on this league's rules, with a roster position.
This is the table the audit in audit/ runs on. It is rebuilt from plays rather than
taken from any earlier aggregate, so nothing in the audit inherits a choice made by
the model it is auditing.

Three properties of the source worth knowing:
  * a sack is its own row, never a rush, so rush rows are already designed runs plus
    scrambles and need no sack correction;
  * the scorer on a passing touchdown is recorded as the passer on some plays and the
    receiver on others, so a touchdown on a completion credits both;
  * the targeted receiver is named on about a fifth of incompletions and on no
    completions, so targets are not usable and receptions stand in for them.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as PATHS
import sys
import numpy as np
import pandas as pd

SDV = PATHS.SDV
OUT = 'data/archive/player_games.parquet'
SEASONS = range(2014, 2027)
SKILL = {'QB': 'QB', 'RB': 'RB', 'FB': 'RB', 'WR': 'WR', 'TE': 'TE'}


def one(season):
    cols = ['game_id', 'season', 'week', 'team', 'opponent', 'conference', 'period',
            'clock_minutes', 'clock_seconds', 'yards_to_goal', 'down', 'distance',
            'reception_player_id', 'reception_yds', 'completion_player_id',
            'completion_yds', 'rush_player_id', 'rush_yds',
            'interception_thrown_player_id', 'touchdown_player_id',
            'incompletion_player_id', 'sack_taken_player_id']
    d = pd.read_parquet(f'{SDV}/player_stats/parquet/player_stats_{season}.parquet',
                        columns=cols)
    n0 = len(d)
    d = d.drop_duplicates(subset=[c for c in cols if c not in ('conference',)])
    td = d.touchdown_player_id.notna()

    def agg(idcol, **named):
        s = d[d[idcol].notna()].copy()
        s['pid'] = s[idcol].astype('int64')
        return s.groupby(['game_id', 'pid']).agg(**named)

    comp = d.completion_player_id.notna()
    d['pass_td'] = (comp & td & ((d.touchdown_player_id == d.completion_player_id)
                                 | (d.touchdown_player_id == d.reception_player_id))).astype(int)
    d['rec_td'] = d['pass_td']
    d['rush_td'] = (d.rush_player_id.notna() & td
                    & (d.touchdown_player_id == d.rush_player_id)).astype(int)
    one_ = pd.Series(1, index=d.index)
    d['one'] = one_

    parts = [
        agg('completion_player_id', cmp=('one', 'sum'), pass_yd=('completion_yds', 'sum'),
            pass_td=('pass_td', 'sum')),
        agg('incompletion_player_id', inc=('one', 'sum')),
        agg('interception_thrown_player_id', ints=('one', 'sum')),
        agg('sack_taken_player_id', sacks=('one', 'sum')),
        agg('rush_player_id', rush_att=('one', 'sum'), rush_yd=('rush_yds', 'sum'),
            rush_td=('rush_td', 'sum')),
        agg('reception_player_id', rec=('one', 'sum'), rec_yd=('reception_yds', 'sum'),
            rec_td=('rec_td', 'sum')),
    ]
    g = pd.concat(parts, axis=1).fillna(0.0).reset_index()

    # team, opponent, week for each player-game: the team he most often appears for
    long = []
    for c in ('completion_player_id', 'rush_player_id', 'reception_player_id'):
        s = d.loc[d[c].notna(), ['game_id', c, 'team', 'opponent', 'week', 'conference']]
        long.append(s.rename(columns={c: 'pid'}))
    long = pd.concat(long)
    long['pid'] = long.pid.astype('int64')
    meta = (long.groupby(['game_id', 'pid', 'team', 'opponent', 'week'], dropna=False)
            .size().rename('k').reset_index()
            .sort_values('k', ascending=False).drop_duplicates(['game_id', 'pid']))
    g = g.merge(meta.drop(columns='k'), on=['game_id', 'pid'], how='inner')
    conf = long.dropna(subset=['conference']).drop_duplicates('team').set_index('team').conference
    g['conference'] = g.team.map(conf)
    g['opp_conference'] = g.opponent.map(conf)
    g['season'] = season
    g['pass_att'] = g.cmp + g.inc + g.ints
    g['FP'] = (0.04 * g.pass_yd + 4 * g.pass_td - 2 * g.ints + 0.1 * g.rush_yd
               + 6 * g.rush_td + 0.1 * g.rec_yd + 6 * g.rec_td)

    r = pd.read_parquet(f'{SDV}/rosters/parquet/rosters_{season}.parquet',
                        columns=['athlete_id', 'position'])
    r = r.dropna().drop_duplicates('athlete_id')
    r['athlete_id'] = pd.to_numeric(r.athlete_id, errors='coerce')
    pos = r.dropna().set_index('athlete_id').position.map(SKILL)
    g['pos'] = g.pid.map(pos)
    # Roster gaps are filled from usage across the season, which is unambiguous for
    # anyone with enough volume to matter.
    u = g.groupby('pid')[['pass_att', 'rush_att', 'rec']].sum()
    guess = pd.Series(np.where(u.pass_att > 0.5 * (u.rush_att + u.rec + 1), 'QB',
                      np.where(u.rush_att > u.rec, 'RB', 'WR')), index=u.index)
    known = g.pos.notna().mean()
    g['pos'] = g.pos.fillna(g.pid.map(guess))
    print('  %d: %7d plays (%d dup dropped) -> %6d player-games, roster position on '
          '%.1f%%' % (season, len(d), n0 - len(d), len(g), 100 * known), flush=True)
    return g


def main():
    out = pd.concat([one(s) for s in SEASONS], ignore_index=True)
    out = out[out.pos.isin(['QB', 'RB', 'WR', 'TE'])]
    out.to_parquet(OUT, index=False)
    print('wrote %s: %s player-games' % (OUT, f'{len(out):,}'))
    print(out.groupby('pos').FP.agg(['size', 'mean', 'std']).round(2).to_string())


if __name__ == '__main__':
    sys.exit(main())
