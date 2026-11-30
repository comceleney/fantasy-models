#!/usr/bin/env python3
"""Refresh this season's lines, scores and the two team tables the models read.

Until 2026-11-16 these three files were rebuilt by hand and nothing in the project
wrote them, so a new week meant re-deriving their shape. This writes all three in
exactly the shape they already had:

  data/odds/cfbd_2026.parquet       one row per game: home, away, scores, spread,
                                    total, implied points for each side
  data/team_games_2026.parquet      one row per team-game, defence side: points and
                                    yards allowed, the opponent's implied total
  data/team_offense_2026.parquet    one row per team-game, offence side: points,
                                    implied total, offensive touchdowns, and the
                                    field-goal and extra-point estimates the kicker
                                    page uses

Games not yet played keep their lines and have no scores, so the week ahead's lines
are in the first file and absent from the other two.

  CFBD_API_KEY=... python3 build_team_tables.py 2026 12
"""
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

BASE = 'https://api.collegefootballdata.com/'
# Extra points per offensive touchdown, and what each kick is worth, as the old table
# was built. They feed only the kicker page's matchup baseline.
XP_PER_TD, FG_VAL, XP_VAL = 0.97, 3.4795, 0.9748


def get(path, key, **kw):
    req = urllib.request.Request(BASE + path + '?' + urllib.parse.urlencode(kw),
                                 headers={'Authorization': 'Bearer ' + key})
    for i in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code < 500 or i == 3:
                raise
            time.sleep(5 * (i + 1))


def lines(key, year, last_week):
    rows = []
    for wk in range(1, last_week + 1):
        for g in get('lines', key, year=year, week=wk, seasonType='regular'):
            ls = g.get('lines') or []
            sp = [l['spread'] for l in ls if l.get('spread') is not None]
            tt = [l['overUnder'] for l in ls if l.get('overUnder') is not None]
            if not sp or not tt:
                continue
            s, t = float(np.median(sp)), float(np.median(tt))
            rows.append(dict(week=wk, home=g['homeTeam'], away=g['awayTeam'],
                             home_pts=g.get('homeScore'), away_pts=g.get('awayScore'),
                             spread=s, total=t, home_implied=t / 2 - s / 2,
                             away_implied=t / 2 + s / 2))
        time.sleep(0.3)
    d = pd.DataFrame(rows)
    for c in ('home_pts', 'away_pts'):
        d[c] = pd.to_numeric(d[c], errors='coerce')
    return d


def main(year=2026, last_week=12):
    key = os.environ['CFBD_API_KEY']
    L = lines(key, year, last_week)
    L.to_parquet('data/odds/cfbd_%d.parquet' % year, index=False)
    print('lines: %d games, weeks %s; scored %d' % (len(L), sorted(L.week.unique()),
                                                   int(L.home_pts.notna().sum())))
    played = L[L.home_pts.notna()]
    side = pd.concat([
        played[['week', 'home', 'away', 'home_pts', 'away_pts', 'home_implied', 'away_implied']]
        .set_axis(['week', 'team', 'opp', 'pts', 'pa', 'impl', 'opp_impl'], axis=1),
        played[['week', 'away', 'home', 'away_pts', 'home_pts', 'away_implied', 'home_implied']]
        .set_axis(['week', 'team', 'opp', 'pts', 'pa', 'impl', 'opp_impl'], axis=1)],
        ignore_index=True)

    pg = pd.read_parquet('data/cfbd_player_games.parquet')
    off = pg.groupby(['week', 'team']).agg(otd=('pass_td', 'sum'), rtd=('rush_td', 'sum'),
                                           yd=('pass_yd', 'sum'), ryd=('rush_yd', 'sum'))
    off['otd'] = off.otd + off.rtd
    off['yds'] = off.yd + off.ryd
    side = side.merge(off[['otd', 'yds']].reset_index(), on=['week', 'team'], how='left')
    allowed = off[['yds']].reset_index().rename(columns={'team': 'opp', 'yds': 'ya'})
    side = side.merge(allowed, on=['week', 'opp'], how='left')
    # a box score can credit more touchdowns than the score allows; cap at the score
    side['otd'] = np.minimum(side.otd.fillna(0), np.floor(side.pts / 6))

    ref = pd.read_parquet('fits/defense_ratings_2026.parquet').reset_index()
    ab = dict(zip(ref.cfbd_name, ref.abbrev))
    tg = side[['week', 'team', 'opp', 'pa', 'opp_impl', 'ya']].copy()
    to = side[['week', 'team', 'pts', 'impl', 'otd']].copy()
    to['xp_est'] = to.otd * XP_PER_TD
    to['fg_est'] = ((to.pts - 6 * to.otd - to.xp_est).clip(lower=0)) / 3
    to['ab'] = to.team.map(ab)
    to['kfp'] = to.fg_est * FG_VAL + to.xp_est * XP_VAL
    to = to[['week', 'team', 'pts', 'impl', 'otd', 'fg_est', 'xp_est', 'ab', 'kfp']]
    tg.to_parquet('data/team_games_2026.parquet', index=False)
    to.to_parquet('data/team_offense_2026.parquet', index=False)
    print('team tables: %d team-games, weeks %s, %d with a Fantrax abbreviation'
          % (len(to), sorted(to.week.unique()), int(to.ab.notna().sum())))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2026,
         int(sys.argv[2]) if len(sys.argv) > 2 else 12)
