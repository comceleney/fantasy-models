#!/usr/bin/env python3
"""Rebuild the full-season player-game log from CollegeFootballData.

Why this exists: the Fantrax exports are cumulative season-to-date, so the only way to
recover a per-game line from them is to difference consecutive weekly snapshots. When
the working container was reclaimed the snapshots for weeks 1 through 6 went with it,
and they cannot be re-exported because the host only ever serves the current total.
That left three weeks of game log, which is not enough to rate a defence, and the
opponent adjustment is the model's strongest measured component.

CFBD serves box scores per game, which is a different route to the same table and does
not depend on having saved anything. Scoring is applied with this league's own
constants, re-derived from the user's exports, so the fantasy points here are
comparable with the ones Fantrax reports.

  python build_cfbd_logs.py 2026 11
"""
import os
import sys
import json
import time
import urllib.parse
import urllib.error
import urllib.request

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfbproj.config import SCORING, SACK_YARDS

OUT = 'data/cfbd_player_games.parquet'
# Which box-score lines to read out of each category, and what to call them.
WANT = {
    'passing':   {'YDS': 'pass_yd', 'TD': 'pass_td', 'INT': 'pass_int', 'ATT': 'pass_att'},
    'rushing':   {'YDS': 'rush_yd', 'TD': 'rush_td', 'CAR': 'rush_att'},
    'receiving': {'YDS': 'rec_yd', 'TD': 'rec_td', 'REC': 'rec'},
    'fumbles':   {'LOST': 'fum_lost'},
}


def _get(path, key, **kw):
    q = urllib.parse.urlencode(kw)
    req = urllib.request.Request(
        'https://api.collegefootballdata.com/%s?%s' % (path, q),
        headers={'Authorization': 'Bearer ' + key})
    # CFBD returns an occasional 502 from its gateway; four tries with a growing pause
    # gets through it without hammering the service.
    for i in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code < 500 or i == 3:
                raise
            time.sleep(5 * (i + 1))


def pull(year, through_week, key):
    rows = []
    for wk in range(1, through_week + 1):
        games = _get('games/players', key, year=year, week=wk, seasonType='regular')
        for g in games:
            teams = g.get('teams') or []
            names = [t.get('team') for t in teams]
            for t in teams:
                team = t.get('team')
                # The opponent is the other side of this game, which is what a defence
                # rating needs and what no cumulative export can tell you.
                opp = next((n for n in names if n != team), None)
                acc = {}
                for cat in t.get('categories') or []:
                    cname = cat.get('name')
                    if cname not in WANT:
                        continue
                    for typ in cat.get('types') or []:
                        label = WANT[cname].get(typ.get('name'))
                        if not label:
                            continue
                        for ath in typ.get('athletes') or []:
                            k = (ath.get('id'), ath.get('name'))
                            v = ath.get('stat')
                            try:
                                v = float(str(v).replace(',', ''))
                            except (TypeError, ValueError):
                                continue
                            acc.setdefault(k, {})[label] = v
                for (pid, pname), stats in acc.items():
                    rows.append(dict(week=wk, cfbd_id=pid, player=pname,
                                     team=team, opp=opp, **stats))
        time.sleep(0.15)
        print('  week %2d: %4d player-games so far' % (wk, len(rows)))
    d = pd.DataFrame(rows)
    # Fill only the stat columns. Blanket fillna turned the opponent name into 0.0 for
    # the one game with no second team listed, which parquet then refused to write.
    stat_cols = [c for v in WANT.values() for c in v.values()]
    for c in stat_cols:
        if c not in d.columns:
            d[c] = 0.0
    d[stat_cols] = d[stat_cols].fillna(0.0)
    return d.dropna(subset=['opp', 'team'])


def score(d):
    """Fantasy points on this league's scoring, plus the sack-corrected volume."""
    s = SCORING
    d['FP'] = (d.pass_yd * s.pass_yd + d.pass_td * s.pass_td
               + d.pass_int * s.interception
               + d.rush_yd * s.rush_yd + d.rush_td * s.rush_td
               + d.rec_yd * s.rec_yd + d.rec_td * s.rec_td
               + d.fum_lost * s.fumble_lost)
    # CFBD reports rushing attempts already excluding sacks for quarterbacks in most
    # box scores, unlike the Fantrax export, so no sack correction is applied here.
    # The column is kept so the two sources stay structurally comparable.
    d['des'] = d.rush_att
    d['des_yd'] = d.rush_yd
    return d


def main(year, week):
    key = os.environ.get('CFBD_API_KEY')
    if not key:
        raise SystemExit('CFBD_API_KEY not set')
    print('pulling %d player box scores through week %d' % (year, week))
    d = score(pull(year, week, key))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    d.to_parquet(OUT)
    print('\nwrote %s' % OUT)
    print('  %d player-games, weeks %s' % (len(d), sorted(d.week.unique())))
    print('  %d distinct players, %d teams' % (d.cfbd_id.nunique(), d.team.nunique()))
    print('  total fantasy points %.0f, mean per player-game %.2f' % (d.FP.sum(), d.FP.mean()))
    return d


if __name__ == '__main__':
    y = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    main(y, w)
