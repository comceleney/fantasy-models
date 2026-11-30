#!/usr/bin/env python3
"""Backfill this season's betting lines from CFBD, week by week.

The cfbfastR betting archive stops at 2025, and the odds feed used for live pulls
returns only games the books still have posted, so it cannot reach back. CFBD's
lines endpoint covers the current season and states home and away explicitly, with
the spread signed for the home team, which removes the inference the archive needed.

Writes data/odds/cfbd_<season>.parquet in the same shape as the historical table:
one row per team-game with spread, total, implied points and the opponent.

  python backfill_2026.py <api_key> [season] [last_week]
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

from cfbproj.odds import to_abbr

BASE = 'https://apinext.collegefootballdata.com'


def fetch_week(key, season, week):
    url = f'{BASE}/lines?year={season}&week={week}'
    req = urllib.request.Request(url, headers={'Authorization': f'Bearer {key}'})
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read())


def rows_for(games):
    """One row per team per game, with the spread signed for that team."""
    out = []
    for g in games:
        # median across providers, so one stale book cannot move a number
        sp = [l['spread'] for l in g.get('lines') or []
              if l.get('spread') is not None]
        ou = [l['overUnder'] for l in g.get('lines') or []
              if l.get('overUnder') is not None]
        if not sp or not ou:
            continue
        home_spread = float(np.median(sp))
        total = float(np.median(ou))
        for name, opp, spread, is_home in (
                (g['homeTeam'], g['awayTeam'], home_spread, True),
                (g['awayTeam'], g['homeTeam'], -home_spread, False)):
            out.append(dict(
                game_id=g['id'], season=g['season'], week=g['week'],
                cfbd_team=name, cfbd_opponent=opp,
                Team=to_abbr(name), Opp=to_abbr(opp),
                spread=spread, total=total,
                implied=total/2 - spread/2,
                is_home=is_home, n_books=len(sp),
                home_score=g.get('homeScore'), away_score=g.get('awayScore'),
                classification=(g.get('homeClassification') if is_home
                                else g.get('awayClassification'))))
    return out


def main(key, season=2026, last_week=15):
    rows, unmatched = [], {}
    for wk in range(1, last_week + 1):
        try:
            games = fetch_week(key, season, wk)
        except Exception as e:
            print(f'  week {wk:>2}: {e}')
            continue
        r = rows_for(games)
        if not r:
            print(f'  week {wk:>2}: {len(games)} games, no lines posted')
            continue
        for x in r:
            if x['Team'] is None:
                unmatched[x['cfbd_team']] = unmatched.get(x['cfbd_team'], 0) + 1
        fbs = sum(1 for x in r if x['classification'] == 'fbs')
        print(f'  week {wk:>2}: {len(games):>3} games, {len(r):>3} team-lines, '
              f'{fbs:>3} FBS, matched '
              f'{100*sum(1 for x in r if x["Team"]):.0f}%')
        rows += r
        time.sleep(0.4)

    d = pd.DataFrame(rows)
    if unmatched:
        top = sorted(unmatched.items(), key=lambda kv: -kv[1])[:12]
        print(f'\nteam names with no Fantrax abbreviation ({len(unmatched)} distinct, '
              f'mostly FCS, which have no players in the league):')
        print('  ' + ', '.join(f'{k} ({v})' for k, v in top))
    d = d.dropna(subset=['Team'])
    out = f'data/odds/cfbd_{season}.parquet'
    d.to_parquet(out, index=False)
    print(f'\nwrote {out}: {len(d):,} team-games across '
          f'{d.week.nunique()} weeks')
    print(d.groupby('week').agg(team_games=('Team', 'size'),
                                books=('n_books', 'median'),
                                implied=('implied', 'mean')).round(1).to_string())

    played = d.dropna(subset=['home_score'])
    if len(played):
        played = played.assign(
            actual=np.where(played.is_home, played.home_score, played.away_score))
        r = np.corrcoef(played.implied, played.actual)[0, 1]
        print(f'\nsanity check on {len(played):,} completed team-games: '
              f'corr(implied, actual points) {r:+.3f}, '
              f'bias {float((played.actual - played.implied).mean()):+.2f} points')
    return d


if __name__ == '__main__':
    main(sys.argv[1],
         int(sys.argv[2]) if len(sys.argv) > 2 else 2026,
         int(sys.argv[3]) if len(sys.argv) > 3 else 15)
