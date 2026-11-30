#!/usr/bin/env python3
"""Project a week with the revised model and, on request, seal it in the forecast log.

  python3 publish_v2.py 12                 print the board, write nothing
  python3 publish_v2.py 12 --publish       seal it as week12 (or --variant c, etc.)

Inputs are the newest Fantrax snapshot, the newest odds pull, and this season's CFBD
results for team scoring and the fallback opponent rating. Parameters come from
fits/model_v2.json and are never touched here.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from cfbproj import data as D, forecast_log as FL, model_v2 as V, odds as O


def newest(pattern):
    """The file in a weekly series with the highest week number in its name."""
    import glob, re
    f = [(int(re.search(r'wk(\d+)', os.path.basename(p)).group(1)), p) for p in glob.glob(pattern)]
    return max(f)[1]


def build(week, pull_path=None, verbose=True):
    P = V.load_params()
    cum = D.current()
    fx = D.fixtures(cum)
    mp = O.team_map(newest('data/fantrax/defense-wk*.csv'), cum)
    pull_path = pull_path or O.newest_pull()
    pull = json.load(open(pull_path))
    # Keep only games in this slate. By championship week the feed also carries next
    # week's conference title games, and implied_points averages every game a team has,
    # so Utah's line against West Virginia was blended with the Big 12 final and came
    # out 14 points low. Fixed 27 November 2026. The slate ends the Monday after the
    # pull (games run Tuesday to Saturday; a Monday pull is for the week ahead).
    import datetime as _dt
    t0 = _dt.datetime.fromisoformat(pull['pulled_utc'].replace('Z', '+00:00'))
    days = (7 - t0.weekday()) % 7 or 7          # to the next Monday
    end = (t0 + _dt.timedelta(days=days)).replace(hour=12, minute=0, second=0, microsecond=0)
    n0 = len(pull['games'])
    pull['games'] = [g for g in pull['games']
                     if _dt.datetime.fromisoformat(g['commence_time'].replace('Z', '+00:00')) < end]
    if verbose and len(pull['games']) < n0:
        print('  odds: dropped %d games after %s (next slate)' % (n0 - len(pull['games']), end.date()))
    market = O.implied_points(pull, mp)
    tof = pd.read_parquet('data/team_offense_2026.parquet')
    pg = pd.read_parquet('data/cfbd_player_games.parquet')
    ref = pd.read_parquet('fits/defense_ratings_2026.parquet')
    n2a = {v: k for k, v in ref.cfbd_name.items()}
    dr = V.defense_ratio(pg, week, P['kd'])
    dr.index = [n2a.get(i) for i in dr.index]
    snaps = D.snapshots()
    rec = V.recent_volume(cum, D.load(snaps[-4])) if len(snaps) >= 4 else None
    d, meta = V.project(cum, market=market, scoring=V.team_scoring(tof, week),
                        defense=dr[dr.index.notna()], fixtures=fx, P=P, verbose=verbose,
                        recent=rec)
    if verbose:
        print('  role change flagged: %d players' % int(d.role_change.sum()))
    inputs = dict(snapshot=os.path.basename(snaps[-1]),
                  recent_window_from=os.path.basename(snaps[-4]) if len(snaps) >= 4 else None,
                  odds_pull=os.path.basename(pull_path), teams_with_line=len(market),
                  params='fits/model_v2.json', params_fit_through=P['cut'])
    return d, inputs


def main():
    a = argparse.ArgumentParser()
    a.add_argument('week', type=int)
    a.add_argument('--publish', action='store_true')
    a.add_argument('--variant', default='')
    a.add_argument('--note', default='')
    a.add_argument('--top', type=int, default=25)
    a = a.parse_args()
    d, inputs = build(a.week)
    b = d[d.proj.notna()].sort_values('VOR', ascending=False)
    print(b.head(a.top)[['Player', 'Team', 'Pos', 'Opp', 'proj', 'floor', 'ceil', 'VOR', 'mult', 'role_change']]
          .round(1).to_string(index=False))
    b.to_csv('board_week%02d_v2.csv' % a.week, index=False)
    if a.publish:
        m = FL.publish(b, a.week, variant=a.variant, note=a.note, inputs=inputs,
                       model='v2: fits/model_v2.json, fitted on 2015-2025 only')
        print('\nsealed week%02d%s  sha %s  rows %d' % (a.week, a.variant, m['sha256'][:12], m['rows']))


if __name__ == '__main__':
    main()
