#!/usr/bin/env python3
"""Power rankings and title odds for the Cibis CFB League.

Record tells you what already happened. This ranks teams by what their rosters are
projected to score from here, which is the only thing that decides the next four weeks.

Three inputs:
  1. Rest-of-season per-game projections for every skill player, straight off the
     published week-8 board, so these carry the same accuracy record as the board.
  2. Kickers, from the fitted kicker model at a neutral implied total, because future
     opponents are unknown four weeks out.
  3. Defenses, from the fitted defense metric at a neutral opponent, same reason.

Each roster is then set to its best legal lineup (2QB/2RB/3WR/1TE/1 flex/1K/1DST) and
the starters summed. That is the team's projected weekly mean.

Title odds come from simulating the four remaining weeks and the playoff bracket. The
schedule is NOT known here, so pairings are drawn at random each week. That is the one
real weakness in this: with four weeks left and three teams tied at 5-2, who plays whom
moves individual probabilities by several points. Fantrax's own playoff percentages do
know the schedule, so the gap between the two columns is a rough read on how much a
team's remaining opponents are doing for it.

  python power_rankings.py
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/claude/build')
from cfbproj import data as D, config

WEEKS_LEFT = 4          # 11-week regular season, 7 played
PLAYOFF_TEAMS = 4
N_SIM = 50000
SEED = 20261019

# Fantrax owner handle -> standings display name
OWNERS = {
    'Connor': 'Connor McEleney', 'Flip10': 'Flip10', 'Camkeats': 'Camkeats',
    'Zach': 'Zach', 'Pat': 'Dont Let Me 3Peat', 'AJ': 'AJ', 'cibis02': 'Cibis',
    'Junior12': 'Junior1266', 'willpage': 'willpage39', 'Lag': 'lagbrad',
}

# Standings after week 7, as reported by Fantrax.
STANDINGS = {
    'Connor McEleney':   dict(w=5, l=2, pf=1410.12, pa=1059.98, fantrax=98),
    'Flip10':            dict(w=5, l=2, pf=1223.80, pa=1158.22, fantrax=85),
    'Camkeats':          dict(w=5, l=2, pf=1140.52, pa=1030.42, fantrax=59),
    'Zach':              dict(w=4, l=3, pf=1240.62, pa=1252.84, fantrax=88),
    'Dont Let Me 3Peat': dict(w=4, l=3, pf=1208.90, pa=1142.48, fantrax=43),
    'AJ':                dict(w=4, l=3, pf=935.34,  pa=945.38,  fantrax=13),
    'Cibis':             dict(w=3, l=4, pf=1067.16, pa=1083.66, fantrax=10),
    'Junior1266':        dict(w=3, l=4, pf=1031.26, pa=1142.78, fantrax=4),
    'willpage39':        dict(w=2, l=5, pf=890.30,  pa=1012.08, fantrax=0),
    'lagbrad':           dict(w=0, l=7, pf=865.26,  pa=1185.44, fantrax=0),
}

# Week 7 team scores, used to estimate how much a team's weekly total swings.
WEEK7 = {
    'willpage39': 166.94, 'Dont Let Me 3Peat': 186.36, 'Connor McEleney': 228.48,
    'Flip10': 160.70, 'Camkeats': 108.60, 'AJ': 152.62, 'Junior1266': 89.28,
    'Cibis': 143.14, 'Zach': 116.74, 'lagbrad': 94.92,
}


def skill_projections():
    """Rest-of-season per-game projection and owner for every rostered skill player."""
    b = pd.read_csv('board_week08.csv')
    cum = D.load('data/snapshots/through-wk7.csv').set_index('ID')
    b['Owner'] = b.ID.map(cum['Owner'])
    b = b[b.Owner.isin(OWNERS)].copy()
    # 'neutral' is the opponent-neutral per-game number, which is the right one for a
    # four-week horizon: the specific week-8 matchup is irrelevant to weeks 9 to 11.
    b['proj'] = b['neutral']
    return b[['ID', 'Player', 'Team', 'Pos', 'Owner', 'proj']]


def kicker_projections():
    """Per-game kicker projection at a neutral implied total, from fits/kicker.json."""
    f = json.load(open('fits/kicker.json'))
    k = pd.read_csv('data/fantrax/kickers-wk08.csv')
    k['Owner'] = k.Status.str.replace(r'\s*<small>.*', '', regex=True)
    k = k[k.Owner.isin(OWNERS)].copy()
    gp = pd.to_numeric(k.GP, errors='coerce').replace(0, np.nan)
    prior = pd.to_numeric(k.FPts.astype(str).str.replace(',', ''),
                          errors='coerce') / gp
    prior = prior.fillna(f['mean'])
    # Future opponents are unknown, so the implied term sits at its own mean and the
    # projection reduces to the fitted shrink of the kicker's own average.
    k['proj'] = f['intercept'] + f['slope'] * prior
    k['Pos'] = 'K'
    return k[['Player', 'Team', 'Pos', 'Owner', 'proj']]


def defense_projections():
    """Per-game defense projection at a neutral opponent, schedule-adjusted and shrunk."""
    import streaming as S
    f = json.load(open('fits/defense.json'))
    d = pd.read_csv('data/fantrax/defense-wk08.csv')
    d['Owner'] = d.Status.str.replace(r'\s*<small>.*', '', regex=True)
    d = d[d.Owner.isin(OWNERS)].copy()
    gp = pd.to_numeric(d.GP, errors='coerce').replace(0, np.nan)
    fpg = pd.to_numeric(d.FPts.astype(str).str.replace(',', ''), errors='coerce') / gp

    faced = S.schedule_faced()                      # mean opponent implied, by team
    ab = d.Player.map(lambda n: __import__('cfbproj.odds', fromlist=['odds']).to_abbr(n))
    adj = d.Player.map(lambda n: faced.get(
        __import__('cfbproj.odds', fromlist=['odds']).to_abbr(n), f['faced_mean']))
    # Take out the schedule already played, then shrink toward the league by two games.
    unit = fpg + (adj - f['faced_mean']) * f['rate']
    n = gp.fillna(0)
    d['proj'] = (unit * n + f['league_fpg'] * 2) / (n + 2)
    d['Pos'] = 'DST'
    d['Team'] = ab
    return d[['Player', 'Team', 'Pos', 'Owner', 'proj']]


def best_lineup(df, lu):
    """Sum of the best legal starting lineup on this roster."""
    need = dict(lu.slots)
    taken, total = set(), 0.0
    for pos, k in need.items():
        pool = df[(df.Pos == pos) & (~df.index.isin(taken))].nlargest(k, 'proj')
        taken |= set(pool.index); total += pool.proj.sum()
    for pos in ('K', 'DST'):
        pool = df[(df.Pos == pos) & (~df.index.isin(taken))].nlargest(1, 'proj')
        taken |= set(pool.index); total += pool.proj.sum()
    flex = df[(df.Pos.isin(lu.flex_positions)) & (~df.index.isin(taken))] \
        .nlargest(lu.flex, 'proj')
    total += flex.proj.sum()
    return total, sorted(taken | set(flex.index))


def main():
    lu = config.CIBIS['lineup']
    roster = pd.concat([skill_projections(), kicker_projections(),
                        defense_projections()], ignore_index=True)
    print(f'{len(roster)} rostered players across {roster.Owner.nunique()} teams\n')

    rows = []
    for handle, name in OWNERS.items():
        r = roster[roster.Owner == handle].reset_index(drop=True)
        proj, starters = best_lineup(r, lu)
        s = STANDINGS[name]
        bench = r[~r.index.isin(starters)].nlargest(1, 'proj')
        rows.append(dict(team=name, handle=handle, proj=proj, n=len(r),
                         w=s['w'], l=s['l'], pf=s['pf'], pa=s['pa'],
                         ppg=s['pf'] / (s['w'] + s['l']), fantrax=s['fantrax'],
                         top_bench=(bench.Player.iloc[0] if len(bench) else ''),
                         top_bench_proj=(bench.proj.iloc[0] if len(bench) else 0)))
    t = pd.DataFrame(rows)

    # How much a weekly total swings, from week 7's scores once each team's own season
    # mean is removed. One week of ten teams is thin, so it is floored at the value a
    # lineup of eleven starters implies from the model's own per-player error.
    resid = np.array([WEEK7[r.team] - r.ppg for r in t.itertuples()])
    emp_sd = float(resid.std(ddof=1)) * (7 / 6)      # season mean contains week 7
    floor = float(np.sqrt(11) * 6.21)
    sd = max(emp_sd, floor)
    print(f'weekly swing: empirical {emp_sd:.1f}, floor from player error {floor:.1f}, '
          f'using {sd:.1f}\n')

    # The projection is a mean over future weeks; the season points-per-game is what has
    # actually happened. Blending them is a hedge against roster churn and against the
    # model being wrong about one team in particular. 70/30 toward the projection,
    # because points-per-game is the baseline the model already beats.
    t['mean'] = 0.70 * t.proj + 0.30 * t.ppg
    t = t.sort_values('proj', ascending=False).reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    names = t.team.tolist()
    mu = t['mean'].values
    nt = len(names)
    made, titles, seeds = np.zeros(nt), np.zeros(nt), np.zeros((nt, nt))
    w0, pf0 = t.w.values.astype(float), t.pf.values.astype(float)

    for _ in range(N_SIM):
        w, pf = w0.copy(), pf0.copy()
        for _wk in range(WEEKS_LEFT):
            sc = rng.normal(mu, sd)
            order = rng.permutation(nt)             # schedule unknown: random pairings
            for a, b in zip(order[0::2], order[1::2]):
                if sc[a] > sc[b]:
                    w[a] += 1
                else:
                    w[b] += 1
            pf += sc
        # Fantrax seeds on record, then total points for.
        rank = sorted(range(nt), key=lambda i: (-w[i], -pf[i]))
        for pos, i in enumerate(rank):
            seeds[i, pos] += 1
        four = rank[:PLAYOFF_TEAMS]
        for i in four:
            made[i] += 1
        # 1v4 and 2v3, then the final. One game each, same scoring distribution.
        s1, s2, s3, s4 = four
        g = rng.normal(mu, sd)
        a = s1 if g[s1] > g[s4] else s4
        b = s2 if g[s2] > g[s3] else s3
        g = rng.normal(mu, sd)
        titles[a if g[a] > g[b] else b] += 1

    t['playoffs'] = 100 * made / N_SIM
    t['title'] = 100 * titles / N_SIM
    t['bye_or_1seed'] = 100 * seeds[:, 0] / N_SIM
    t['gap'] = t.playoffs - t.fantrax

    pd.set_option('display.width', 200)
    out = t[['team', 'w', 'l', 'proj', 'ppg', 'mean', 'playoffs', 'fantrax', 'gap',
             'title', 'bye_or_1seed']].round(1)
    out.index = range(1, len(out) + 1)
    print(out.to_string())
    print('\ntop bench piece by team:')
    for r in t.itertuples():
        print('  %-18s %-22s %.1f' % (r.team, r.top_bench, r.top_bench_proj))
    t.to_csv('power_rankings.csv', index=False)
    print('\nwrote power_rankings.csv')


if __name__ == '__main__':
    main()
