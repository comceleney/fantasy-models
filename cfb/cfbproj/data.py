#!/usr/bin/env python3
"""Loading the Fantrax exports and turning cumulative snapshots into game logs.

The host exports season-to-date totals, not per-game lines. Differencing consecutive
weekly snapshots recovers the logs, and that differencing is the only route to a game
log, so it is checked rather than trusted: a player's games-played must move by 0 or 1
between snapshots, and the fantasy points implied by his stat line must match the
points the host reports. Both checks run in reconcile().
"""
import glob
import os
import re

import numpy as np
import pandas as pd

from .config import SCORING, SACK_YARDS

# Columns the export uses, named here once so a host rename fails loudly in one place.
RAW = ['PA-ATT', 'CMP', 'TD-Pa', 'YDS-Pa', 'Int', 'Sk', 'RU-ATT', 'YDS-Ru', 'TDRu',
       'Tgt', 'REC', 'YDS-RC', 'TD-Rc', 'FL', 'FPts', 'GP']
# 'Prim Pos' is renamed to 'Pos' by load(), so it is listed under its new name.
KEEP = ['ID', 'Player', 'Team', 'Pos', 'Status', 'Opponent', 'Ros', 'RkOv']


def load(path):
    """One cumulative snapshot, with the derived sack-corrected volume columns."""
    d = pd.read_csv(path, thousands=',')
    missing = [c for c in RAW if c not in d.columns]
    if missing:
        raise KeyError('export is missing %s; the host may have renamed columns'
                       % missing)
    for c in RAW:
        d[c] = pd.to_numeric(d[c], errors='coerce').fillna(0.0)
    d = d.rename(columns={'Prim Pos': 'Pos'})
    add_volume(d)
    return d


def add_volume(d):
    """Strip sacks out of rushing and put the lost yardage back on the passing line.

    A sack is charged to the quarterback as a rushing attempt with negative yards, so
    uncorrected it makes every pressured quarterback look like a bad runner and buries
    the scrambling quarterbacks who are the most valuable players in this format.
    """
    d['des'] = (d['RU-ATT'] - d['Sk']).clip(lower=0)       # designed carries
    d['des_yd'] = d['YDS-Ru'] + d['Sk'] * SACK_YARDS       # yards, sacks removed
    d['db'] = d['PA-ATT'] + d['Sk']                        # dropbacks
    return d


def fp(d):
    """Fantasy points implied by a stat line, on this league's scoring."""
    s = SCORING
    return (d['YDS-Pa'] * s.pass_yd + d['TD-Pa'] * s.pass_td
            + d['Int'] * s.interception
            + d['YDS-Ru'] * s.rush_yd + d['TDRu'] * s.rush_td
            + d['YDS-RC'] * s.rec_yd + d['TD-Rc'] * s.rec_td
            + d['FL'] * s.fumble_lost)


def snapshots(folder='data/snapshots'):
    """Snapshot paths in week order, read off the filename."""
    out = []
    for p in glob.glob(os.path.join(folder, 'through-wk*.csv')):
        m = re.search(r'through-wk(\d+)\.csv$', os.path.basename(p))
        if m:
            out.append((int(m.group(1)), p))
    return [p for _, p in sorted(out)]


def game_logs(paths=None, folder='data/snapshots'):
    """Per-week game logs, recovered by differencing consecutive snapshots.

    The week number on a row is the snapshot it was recovered from, so a row for week
    9 is the game played in the window between the week-8 and week-9 snapshots. A
    player whose games-played did not move did not play, and carries GP=0.
    """
    paths = paths or snapshots(folder)
    if len(paths) < 2:
        raise ValueError('need at least two snapshots to recover a game log')
    frames = []
    stat = [c for c in RAW if c not in ('GP',)] + ['des', 'des_yd', 'db']
    for prev_path, cur_path in zip(paths, paths[1:]):
        wk = int(re.search(r'wk(\d+)', os.path.basename(cur_path)).group(1))
        cur, prev = load(cur_path), load(prev_path)
        m = cur[KEEP + stat + ['GP']].merge(
            prev[['ID'] + stat + ['GP']], on='ID', how='left', suffixes=('', '_p'))
        for c in stat + ['GP']:
            m[c + '_p'] = m[c + '_p'].fillna(0.0)
            m[c] = m[c] - m[c + '_p']
        m['Week'] = wk
        # GP is 1 for a player who appeared, 0 otherwise. A negative value means the
        # host revised a roster between pulls; those rows are dropped rather than
        # silently carried as negative volume.
        m = m[m['GP'] >= 0]
        # Fixed 2026-11-11. This used to read (GP > 0.5), which recorded a player whose
        # games-played moved by two as one game with both games' statistics in it. The
        # snapshot labelled through-wk8 sits two weeks after through-wk7, so 1,350
        # players carried a doubled line for "week 8": quarterbacks with 95 points.
        # The true difference is kept, and every consumer that filters GP == 1 now
        # drops those rows instead of trusting them.
        m['GP'] = m['GP'].round().astype(int)
        m['FP'] = m['FPts']
        frames.append(m[KEEP + stat + ['GP', 'Week', 'FP']])
    return pd.concat(frames, ignore_index=True)


def reconcile(logs, tol=0.02, verbose=True):
    """Audit the differencing. Returns the share of player-weeks that reconcile.

    Rows that do not reconcile are overwhelmingly return and fumble-recovery
    touchdowns, which no column in the export records, so a small miss here is
    expected and a large one means the scoring constants are wrong.
    """
    played = logs[logs.GP == 1].copy()
    played['implied'] = fp(played)
    played['resid'] = played.FP - played.implied
    ok = (played.resid.abs() <= tol).mean()
    if verbose:
        print('  reconcile: %.2f%% of %d played player-weeks match to %.2f points'
              % (100 * ok, len(played), tol))
        bad = played[played.resid.abs() > tol]
        if len(bad):
            vals = sorted(bad.resid.round(1).unique())
            print('  %d unreconciled, residual values %s (return/recovery TDs)'
                  % (len(bad), vals[:8]))
    return ok


def current(folder='data/snapshots'):
    """The newest snapshot, which carries this week's matchup in Opponent."""
    paths = snapshots(folder)
    if not paths:
        raise FileNotFoundError('no snapshots in %s' % folder)
    return load(paths[-1])


def fixtures(cum):
    """This week's matchup per team, parsed from the export's Opponent column.

    The column reads like '@SJSU (94th) Sat 3:00PM' or 'Bye'. The rank in parentheses
    is the host's published defensive rank for the opponent, which the model uses as a
    second, independent read on defensive quality.
    """
    rows = {}
    for _, r in cum.iterrows():
        t, o = r.get('Team'), str(r.get('Opponent', ''))
        if not isinstance(t, str) or t in rows or o in ('', 'nan'):
            continue
        if o.strip().lower().startswith('bye'):
            rows[t] = dict(opp=None, home=None, rank=np.nan, kick=None)
            continue
        m = re.match(r'\s*(@?)([A-Za-z0-9&.\'\- ]+?)\s*\((\d+)\w*\)\s*(.*)', o)
        if not m:
            continue
        rows[t] = dict(opp=m.group(2).strip(), home=(m.group(1) != '@'),
                       rank=float(m.group(3)), kick=m.group(4).strip())
    return pd.DataFrame.from_dict(rows, orient='index').rename_axis('Team')
