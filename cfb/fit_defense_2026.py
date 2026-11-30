#!/usr/bin/env python3
"""Full-season leave-one-out defence ratings, keyed by Fantrax abbreviation.

Rebuilt from CFBD box scores rather than from Fantrax snapshot differences, because
the snapshots for weeks 1 through 6 were lost and cannot be re-exported. This is the
model's strongest measured component: on three weeks of data its coefficient fitted to
zero, and the whole season restores it.

Only teams that map to a Fantrax abbreviation are kept. The unmapped 191 are FCS and
Division II opponents, which accumulate ten to thirty player-games against FBS
offences and then rate as the softest defences in the country, which is an artefact of
tiny samples against mismatched competition rather than a reading of defensive
quality. Standardization happens after that filter so the scale is set by the teams
the model actually projects against.

  python fit_defense_2026.py
"""
import sys

import pandas as pd

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfbproj import data as D, odds as O
from cfbproj.config import DEF_PRIOR_GAMES

SRC = 'data/cfbd_player_games.parquet'
OUT = 'fits/defense_ratings_2026.parquet'
MIN_GAMES = 40      # a defence needs a real sample before it gets a rating


def main():
    g = pd.read_parquet(SRC)
    g = g[g.FP.notna()].copy()

    # Each player's own baseline, excluding the game being judged. Rating a defence by
    # the raw points it allowed confuses the defence with its schedule.
    tot = g.groupby('cfbd_id').FP.transform('sum')
    cnt = g.groupby('cfbd_id').FP.transform('count')
    g = g[cnt > 1].copy()
    g['expected'] = (tot - g.FP) / (cnt - 1)
    g['resid'] = g.FP - g.expected

    agg = g.groupby('opp').agg(raw=('resid', 'mean'), n=('resid', 'size'))
    mp = O.team_map('data/fantrax/defense-wk11.csv', D.current())
    agg['abbrev'] = [mp.get(O._norm(i)) for i in agg.index]
    keep = agg[agg.abbrev.notna() & (agg.n >= MIN_GAMES)].copy()

    keep['shrunk'] = keep.raw * keep.n / (keep.n + DEF_PRIOR_GAMES)
    keep['sd'] = keep.shrunk / keep.shrunk.std(ddof=0)
    out = keep.reset_index().set_index('abbrev')[['opp', 'raw', 'n', 'shrunk', 'sd']]
    out = out.rename(columns={'opp': 'cfbd_name'})
    out.to_parquet(OUT)

    print('rated %d FBS defences (dropped %d unmapped or under %d player-games)'
          % (len(out), len(agg) - len(out), MIN_GAMES))
    print('  median sample %d player-games, sd scale set on the kept set' % int(out.n.median()))
    print('\ntoughest:')
    print(out.nsmallest(6, 'sd')[['cfbd_name', 'n', 'shrunk', 'sd']].round(2).to_string())
    print('\nsoftest:')
    print(out.nlargest(6, 'sd')[['cfbd_name', 'n', 'shrunk', 'sd']].round(2).to_string())
    print('\nwrote %s' % OUT)
    return out


if __name__ == '__main__':
    main()
