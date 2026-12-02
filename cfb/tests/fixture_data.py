"""A small, made-up league week for testing. No real players or source data.

Five teams: T1 v T2, T3 v T4, T5 on bye. Each has a QB, RB, WR and TE with
hand-picked season totals, plus two edge cases: a receiver whose recent games
carry far more volume than his season average (the role-change rule) and a
player with no games yet. Everything is deterministic, so the model's output on
it can be stored once and compared exactly after any change.
"""
import numpy as np
import pandas as pd

from cfbproj import data as D

TEAMS = ['T1', 'T2', 'T3', 'T4', 'T5']
OPPONENT = {'T1': 'T2 (40th) Sat 2:30PM', 'T2': '@T1 (88th) Sat 2:30PM',
            'T3': '@T4 (12th) Sat 6:00PM', 'T4': 'T3 (101st) Sat 6:00PM',
            'T5': 'Bye'}

# per-game rates: PA-ATT, CMP, YDS-Pa, TD-Pa, Int, Sk, RU-ATT, YDS-Ru, TDRu,
#                 Tgt, REC, YDS-RC, TD-Rc, FL
LINES = {
    'QB': [32, 21, 250, 1.9, 0.7, 2.2, 9, 35, 0.4, 0, 0, 0, 0, 0.2],
    'RB': [0, 0, 0, 0, 0, 0, 17, 88, 0.8, 3, 2.3, 18, 0.1, 0.1],
    'WR': [0, 0, 0, 0, 0, 0, 0.4, 3, 0, 8, 5.2, 72, 0.5, 0.05],
    'TE': [0, 0, 0, 0, 0, 0, 0, 0, 0, 4.5, 3.1, 34, 0.25, 0.05],
}
COLS = ['PA-ATT', 'CMP', 'YDS-Pa', 'TD-Pa', 'Int', 'Sk', 'RU-ATT', 'YDS-Ru',
        'TDRu', 'Tgt', 'REC', 'YDS-RC', 'TD-Rc', 'FL']


def _row(pid, team, pos, gp, scale):
    r = dict(ID='*%04d*' % pid, Player='Player %d' % pid, Team=team, Pos=pos,
             Opponent=OPPONENT[team], GP=float(gp))
    for c, v in zip(COLS, LINES[pos]):
        r[c] = round(v * scale * gp, 1)
    return r


def snapshots():
    """(cum, earlier): this week's season totals and the totals three weeks back."""
    now, before = [], []
    pid = 0
    for t, team in enumerate(TEAMS):
        for p, pos in enumerate(['QB', 'RB', 'WR', 'TE']):
            pid += 1
            scale = 0.7 + 0.15 * t + 0.05 * p
            now.append(_row(pid, team, pos, 10, scale))
            before.append(_row(pid, team, pos, 7, scale))
    # role change: quiet for seven games, then a starter's workload for three
    pid += 1
    now.append(_row(pid, 'T3', 'WR', 10, 0.35))
    quiet = _row(pid, 'T3', 'WR', 7, 0.1)
    before.append(quiet)
    for c in ('Tgt', 'REC', 'YDS-RC', 'TD-Rc'):
        now[-1][c] = quiet[c] + round(LINES['WR'][COLS.index(c)] * 1.9 * 3, 1)
    # a player with no games yet
    pid += 1
    now.append(_row(pid, 'T1', 'RB', 0, 1.0))
    before.append(_row(pid, 'T1', 'RB', 0, 1.0))

    out = []
    for rows in (now, before):
        d = pd.DataFrame(rows)
        d['FPts'] = D.fp(d).round(2)
        D.add_volume(d)
        out.append(d)
    return out[0], out[1]


def market():
    return {'T1': 31.5, 'T2': 20.0, 'T3': 27.0, 'T4': 24.5}


def team_offense():
    rows = []
    for t, team in enumerate(TEAMS):
        for wk in range(1, 11):
            rows.append(dict(week=wk, ab=team, pts=24 + 2 * t + (wk % 3)))
    return pd.DataFrame(rows)


def player_games():
    """Ten weeks of made-up player-games, each against a rotating opponent."""
    rng = np.random.default_rng(7)
    rows = []
    for pid in range(1, 21):
        for wk in range(1, 11):
            opp = TEAMS[(pid + wk) % 5]
            rows.append(dict(cfbd_id=pid, week=wk, opp=opp,
                             FP=float(np.round(rng.normal(14, 6), 2))))
    return pd.DataFrame(rows)
