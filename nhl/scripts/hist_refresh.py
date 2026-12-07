"""Refresh only the current season's rows in the history pickles.

The 2008-2025 rows come from MoneyPuck bulk downloads that are only needed
once; re-pulling 1.2GB of archive every week to update one season is wasted
work. This drops the current season from each pickle and rebuilds those rows
from the season files in data/, using the same transformations as
hist.py + hist2.py so the older rows stay comparable.

    python3 -I scripts/hist_refresh.py [season]
"""
import pandas as pd, numpy as np, sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS

D = PATHS.DATA_D
# Take the season from the data rather than from the calendar. MoneyPuck labels
# a season by its STARTING year, so 2026-27 is 2026, and a date-derived guess
# gets that wrong for half the year: in December 2026 "next year" reads 2027,
# no row matches, and the refresh APPENDS a duplicate season instead of
# replacing one. The season files say what season they are, so ask them.
SEASON = (int(sys.argv[1]) if len(sys.argv) > 1 else
          int(pd.read_csv(D + 'skaters.csv', usecols=['season']).season.max()))

# ---------- skaters (with the 5on4 / 4on5 splits hist2.py adds) ----------
src = pd.read_csv(D + 'skaters.csv', low_memory=False)
ALL = src[src.situation == 'all'].copy()
PP  = src[src.situation == '5on4'].set_index(['playerId', 'season'])
PK  = src[src.situation == '4on5'].set_index(['playerId', 'season'])
idx = pd.MultiIndex.from_arrays([ALL.playerId, ALL.season])

N = pd.DataFrame({
    'pid': ALL.playerId.values, 'name': ALL.name.values, 'season': ALL.season.values,
    'team': ALL.team.values, 'pos': ALL.position.values,
    'GP': ALL.games_played.values, 'TOI': (ALL.icetime / 60.0).values,
    'G': ALL.I_F_goals.values, 'xG': ALL.I_F_xGoals.values,
    'A1': ALL.I_F_primaryAssists.values, 'A2': ALL.I_F_secondaryAssists.values,
    'SOG': ALL.I_F_shotsOnGoal.values,
    'SH': (ALL.I_F_shotsOnGoal + ALL.I_F_missedShots).values,
    'BLK': ALL.shotsBlockedByPlayer.values, 'HIT': ALL.I_F_hits.values,
    'PIM': ALL.penalityMinutes.values, 'TK': ALL.I_F_takeaways.values,
    'FOW': ALL.I_F_faceOffsWon.values,
    'onG': ALL.OnIce_F_goals.values, 'onxG': ALL.OnIce_F_xGoals.values,
    'onGA': ALL.OnIce_A_goals.values, 'onxGA': ALL.OnIce_A_xGoals.values,
})
N['PPP']     = PP.I_F_points.reindex(idx).values
N['SHP']     = PK.I_F_points.reindex(idx).values
N['PPTOI']   = PP.icetime.reindex(idx).values / 60.0
N['PKTOI']   = PK.icetime.reindex(idx).values / 60.0
N['A']       = N.A1 + N.A2
N['xGsh']    = N.xG / N.SH.replace(0, np.nan)
N['A_share'] = N.A / (N.onG - N.G).replace(0, np.nan)
for c in ['PPP', 'SHP', 'PPTOI', 'PKTOI']:
    N[c] = N[c].fillna(0.0)
N = N[N.GP > 0]

H = pd.read_pickle(D + 'skaters_history.pkl')
old = (H.season == SEASON).sum()
H = pd.concat([H[H.season != SEASON], N[list(H.columns)]], ignore_index=True)
H.to_pickle(D + 'skaters_history.pkl')
print(f'skaters_history: {len(H)} rows, {H.season.min()}-{H.season.max()}, '
      f'{H.pid.nunique()} players ({SEASON}: {old} -> {len(N)})')

# ---------- goalies ----------
G = pd.read_csv(D + 'goalies.csv', low_memory=False)
G = G[G.situation == 'all'].copy()
NG = pd.DataFrame({'pid': G.playerId, 'name': G.name, 'season': G.season, 'team': G.team,
    'GP': G.games_played, 'TOI': G.icetime / 60.0, 'SA': G.ongoal, 'GA': G.goals,
    'xGA': G.xGoals, 'FA': G.unblocked_shot_attempts,
    'reb': G.get('rebounds',  pd.Series(np.nan, index=G.index)),
    'xReb': G.get('xRebounds', pd.Series(np.nan, index=G.index))})
NG = NG[(NG.GP > 0) & (NG.SA > 0)]
NG['SVP']  = (NG.SA - NG.GA) / NG.SA
NG['xSVP'] = 1 - NG.xGA / NG.SA
NG['GSAx'] = NG.xGA - NG.GA

GH = pd.read_pickle(D + 'goalies_history.pkl')
oldg = (GH.season == SEASON).sum()
GH = pd.concat([GH[GH.season != SEASON], NG[list(GH.columns)]], ignore_index=True)
GH.to_pickle(D + 'goalies_history.pkl')
print(f'goalies_history: {len(GH)} rows, {GH.season.min()}-{GH.season.max()}, '
      f'{GH.pid.nunique()} goalies ({SEASON}: {oldg} -> {len(NG)})')

# ---------- teams ----------
T = pd.read_csv(D + 'teams.csv', low_memory=False)
T = T[T.situation == 'all'].copy()
NT = pd.DataFrame({'team': T.team, 'season': T.season, 'GP': T.games_played,
    'GF': T.goalsFor, 'GA': T.goalsAgainst, 'xGF': T.xGoalsFor, 'xGA': T.xGoalsAgainst})
NT = NT[NT.GP > 0]

TH = pd.read_pickle(D + 'teams_history.pkl')
oldt = (TH.season == SEASON).sum()
TH = pd.concat([TH[TH.season != SEASON], NT[list(TH.columns)]], ignore_index=True)
TH.to_pickle(D + 'teams_history.pkl')
print(f'teams_history: {len(TH)} rows, {TH.season.min()}-{TH.season.max()} '
      f'({SEASON}: {oldt} -> {len(NT)})')
