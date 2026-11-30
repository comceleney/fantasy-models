#!/usr/bin/env python3
"""Standalone version of the two injury/role detectors for week 11.

check_injuries.py routes through run.py, which expects the pre-rebuild config API.
The detectors are simple enough to run directly off the exports, which is what this
does. Same two tests, same meaning: a short list to check by hand, not a status list.
"""
import pandas as pd, numpy as np, json

b = pd.read_csv('board_week11.csv')
for c in ['GP', 'proj', 'VOR', 'des', 'db', 'Tgt', 'FPts']:
    b[c] = pd.to_numeric(b[c], errors='coerce')
b['ros'] = pd.to_numeric(b['Ros'].astype(str).str.rstrip('%'), errors='coerce')

# ---- 1. SAT OUT: games played trailing the team's own maximum
tmax = b.groupby('Team').GP.max().rename('team_gp')
b = b.join(tmax, on='Team')
b['gap'] = b.team_gp - b.GP

# ---- 2. VOLUME COLLAPSE: last game's work against the player's own prior rate
s9 = pd.read_csv('data/snapshots/through-wk9.csv')
s10 = pd.read_csv('data/snapshots/through-wk10.csv')
def vol(d):
    d = d.copy()
    for c in ['RU-ATT', 'Tgt', 'PA-ATT', 'Sk', 'GP']:
        d[c] = pd.to_numeric(d[c].astype(str).str.replace(',', '', regex=False), errors='coerce').fillna(0)
    d['work'] = d['RU-ATT'] + d['Tgt'] + d['PA-ATT'] + d['Sk']
    return d.set_index('ID')[['work', 'GP']]
v9, v10 = vol(s9), vol(s10)
j = v10.join(v9, rsuffix='_9', how='inner')
j['dwork'] = j.work - j.work_9
j['dgp'] = j.GP - j.GP_9
j['prior_rate'] = np.where(j.GP_9 > 0, j.work_9 / j.GP_9, np.nan)
coll = j[(j.dgp == 1) & (j.prior_rate >= 8) & (j.dwork < 0.5 * j.prior_rate)]

top = b.nlargest(60, 'proj')
print('=== 1. SAT OUT  (top 60 of the week board, games played behind the team) ===')
s = top[top.gap >= 1][['Player', 'Team', 'Pos', 'GP', 'team_gp', 'gap', 'proj', 'VOR', 'ros']]
print(s.sort_values('proj', ascending=False).to_string(index=False) if len(s) else '   none')
print('\n=== 2. VOLUME COLLAPSE  (week 10 work under half the prior rate) ===')
c2 = top.set_index('ID').join(coll[['prior_rate', 'dwork']], how='inner')
if len(c2):
    print(c2[['Player', 'Team', 'Pos', 'prior_rate', 'dwork', 'proj', 'VOR', 'ros']]
          .sort_values('proj', ascending=False).round(1).to_string(index=False))
else:
    print('   none')
print('\n=== on the streaming starts list ===')
S = json.load(open('streaming.json'))
names = {r['p'] for r in S['starts']}
f = b[b.Player.isin(names)][['Player', 'Team', 'Pos', 'GP', 'team_gp', 'gap', 'proj', 'VOR']]
print(f.sort_values('proj', ascending=False).to_string(index=False))


# ---- 3. LAST WEEK PLAYED. A games-played gap means two opposite things: a player who
# has been sidelined, and a player who has just taken the job over. Week 11 had both,
# on the same team, with the same gap of several games. The snapshots settle it: a
# player's games-played rises in the week he plays, so the last week it rose is the
# last week he played. This is the test that was missing when Jamal Roberts was
# written down for an Ahmad Hardy return that never took the carries.
import glob, re, os
snaps = {}
for p in sorted(glob.glob('data/snapshots/through-wk*.csv')):
    wk = int(re.search(r'wk(\d+)', p).group(1))
    d = pd.read_csv(p)
    d['GP'] = pd.to_numeric(d['GP'], errors='coerce').fillna(0)
    snaps[wk] = d.set_index('ID').GP
wks = sorted(snaps)
last_played, played_weeks = {}, {}
for i in range(1, len(wks)):
    a, bw = wks[i - 1], wks[i]
    inc = (snaps[bw] - snaps[a].reindex(snaps[bw].index).fillna(0))
    for pid in inc[inc >= 1].index:
        last_played[pid] = bw
        played_weeks.setdefault(pid, []).append(bw)

LATEST = wks[-1]
flagged = top[(top.gap >= 1)].copy()
flagged['last_wk'] = flagged.ID.map(last_played)
flagged['recent'] = flagged.ID.map(lambda i: played_weeks.get(i, []))
flagged['stale'] = flagged.last_wk.fillna(0) < LATEST

print('\n=== 3. SAT OUT, split by whether he is still playing ===')
print('    (snapshots cover weeks %s; "last" is the last week games-played rose)\n' % wks[1:])
for lbl, sel in [('SIDELINED or BENCHED  -> should come off the board', flagged[flagged.stale]),
                 ('STILL PLAYING  -> gap is a new starter, keep him', flagged[~flagged.stale])]:
    print('  %s' % lbl)
    s = sel[['Player', 'Team', 'Pos', 'GP', 'gap', 'last_wk', 'recent', 'proj', 'VOR', 'ros']]
    if len(s):
        print(s.sort_values('proj', ascending=False).to_string(index=False, float_format='%.1f'))
    else:
        print('     none')
    print()


# ---- 3b. Against the TEAM's last week, not the calendar's. Washington State's bye
# fell in week 10, so every Cougar's games-played stopped rising then. Measured against
# the calendar that reads as nine sidelined players; measured against each team's own
# last week it reads as what it is, a bye. A detector that cries wolf on a bye week is
# worse than no detector, because it gets switched off.
b2 = b.copy()
b2['last_wk'] = b2.ID.map(last_played)
team_last = b2.groupby('Team').last_wk.max().rename('team_last')
flagged = flagged.drop(columns=['stale']).join(team_last, on='Team')
flagged['missed'] = flagged.team_last - flagged.last_wk
flagged['verdict'] = np.where(
    flagged.last_wk.isna(), 'no game in the snapshot window',
    np.where(flagged.missed >= 1, 'MISSED his team\'s last game', 'played his team\'s last game'))

print('\n=== 3b. SAT OUT, measured against the team\'s own last week ===')
cols = ['Player', 'Team', 'Pos', 'GP', 'gap', 'last_wk', 'team_last', 'recent', 'proj', 'VOR', 'ros']
for v in ['MISSED his team\'s last game', 'no game in the snapshot window',
          'played his team\'s last game']:
    s = flagged[flagged.verdict == v]
    print('\n  %s  (%d)' % (v, len(s)))
    if len(s):
        print(s[cols].sort_values('proj', ascending=False).to_string(index=False, float_format='%.1f'))
