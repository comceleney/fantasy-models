#!/usr/bin/env python3
"""Flag board players who may have an injury or role change, before any searching.

Coverage of mid-majors is thin enough that searching every name is both expensive and
unreliable, so the data goes first. Two detectors run against the Fantrax exports and
the game logs, and only what they flag gets looked up by hand.

  1. SAT OUT. A player whose games-played trails his team's has missed a game. This is
     the reliable one: the export states it, no reporting required.
  2. VOLUME COLLAPSE. A player whose most recent game carried far less work than his
     own prior rate is either hurt, benched, or in a changed role. This catches the
     cases the first one cannot, because a player who plays through an injury or loses
     snaps without missing a week still shows up here.

Neither detector is evidence on its own. A team's bye, a blowout, and a single quiet
game all trip them. The output is a short list to check, not a list of statuses.

  python check_injuries.py 9 --top 60
"""
import argparse
import sys

import pandas as pd

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as R


def main(week, top, drop):
    sc, lu, pm, logs, snaps, H = R._setup()
    cum = pd.read_csv(snaps[-1], thousands=',')
    board = pd.read_csv('board_week%02d.csv' % week).nlargest(top, 'VOR')

    # A team's own maximum is the number of games it has played. Taken from the export
    # rather than a schedule, so a bye needs no special case: everyone on that team
    # trails together and nobody is flagged.
    team_gp = cum.groupby('Team').GP.max()
    gp = cum.set_index('ID').GP
    played = logs[logs.GP == 1]
    last_wk = played.groupby('ID').Week.max()

    def volume(r):
        return float(r['RU-ATT']) + float(r['Tgt']) + float(r['PA-ATT'])

    rows = []
    for _, b in board.iterrows():
        own, team = gp.get(b.ID), team_gp.get(b.Team)
        if own is None or team is None:
            continue
        missed = int(team - own)
        h = played[played.ID == b.ID].sort_values('Week')
        note = ''
        if missed > 0:
            note = 'missed %d of %d team games' % (missed, int(team))
        elif len(h) >= 3:
            last, prior = h.iloc[-1], h.iloc[:-1]
            lv, pv = volume(last), prior.apply(volume, axis=1).mean()
            # Half the usual workload, on a base big enough that halving it means
            # something. A back going 8 carries to 4 is noise; 18 to 7 is not.
            if pv >= 8 and lv < 0.5 * pv:
                note = ('volume fell to %.0f in week %d from %.1f a game'
                        % (lv, int(last.Week), pv))
        if note:
            rows.append((b.Player, b.Team, b.Pos, b.proj, int(last_wk.get(b.ID, 0)), note))

    print('\n%d of the top %d need checking:\n' % (len(rows), top))
    for p, t, pos, proj, lw, note in sorted(rows, key=lambda r: -r[3]):
        print('  %-22s %-6s %-3s proj %5.1f  last played wk%d' % (p, t, pos, proj, lw))
        print('  %-40s %s' % ('', note))
    if drop:
        print('\nalready carrying a status in data/injuries.json:')
        import json
        cur = {x['player']: x['status'] for x in json.load(open(drop))['players']}
        for p, *_ in rows:
            if p in cur:
                print('  %-22s %s' % (p, cur[p]))


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('week', type=int)
    a.add_argument('--top', type=int, default=60)
    a.add_argument('--against', default='data/injuries.json')
    g = a.parse_args()
    main(g.week, g.top, g.against)
