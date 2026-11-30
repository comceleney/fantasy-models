import pandas as pd, numpy as np
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS
from sources import find

RAW = sys.argv[1] if len(sys.argv) > 1 else str(PATHS.ROOT / 'raw')
D = PATHS.DATA_D

# ---------- skaters history ----------
hs = pd.read_csv(find(RAW, 'skaters_2008_to_2024*.csv'), low_memory=False)
p25 = pd.read_csv(find(RAW, 'skaters_2025*.csv'), low_memory=False)
p26 = pd.read_csv(D+'skaters.csv', low_memory=False)
S = pd.concat([hs, p25, p26], ignore_index=True)
S = S[S.situation=='all'].copy()
keep = dict(pid='playerId', name='name', season='season', team='team', pos='position',
            GP='games_played', TOI='icetime', G='I_F_goals', xG='I_F_xGoals',
            A1='I_F_primaryAssists', A2='I_F_secondaryAssists', SOG='I_F_shotsOnGoal',
            MISS='I_F_missedShots', BLK='shotsBlockedByPlayer', HIT='I_F_hits',
            PIM='penalityMinutes', TK='I_F_takeaways', FOW='I_F_faceOffsWon',
            PPTOI='I_F_oZoneShiftStarts', onGF='OnIce_F_goals', onxGF='OnIce_F_xGoals',
            onGA='OnIce_A_goals', onxGA='OnIce_A_xGoals')
H = pd.DataFrame({k: S[v] for k,v in keep.items() if v in S.columns})
H['SH'] = H.SOG + H.get('MISS', 0)
H['A']  = H.A1 + H.A2
H['TOI']= H.TOI/60.0
H = H[H.GP>0]
H.to_pickle(D+'skaters_history.pkl')
print(f'skaters_history: {len(H)} rows, seasons {H.season.min()}-{H.season.max()}, {H.pid.nunique()} players')

# ---------- goalies history ----------
hg = pd.read_csv(find(RAW, 'goalies_2008_to_2024*.csv'), low_memory=False)
g25 = pd.read_csv(find(RAW, 'goalies_2025*.csv'), low_memory=False)
g26 = pd.read_csv(D+'goalies.csv', low_memory=False)
G = pd.concat([hg, g25, g26], ignore_index=True)
G = G[G.situation=='all'].copy()
GH = pd.DataFrame({'pid':G.playerId,'name':G.name,'season':G.season,'team':G.team,
    'GP':G.games_played,'TOI':G.icetime/60.0,'SA':G.ongoal,'GA':G.goals,'xGA':G.xGoals,
    'FA':G.unblocked_shot_attempts,
    'reb':G.get('rebounds', pd.Series(np.nan,index=G.index)),
    'xReb':G.get('xRebounds', pd.Series(np.nan,index=G.index))})
GH = GH[(GH.GP>0)&(GH.SA>0)]
GH['SVP']  = (GH.SA-GH.GA)/GH.SA
GH['xSVP'] = 1-GH.xGA/GH.SA
GH['GSAx'] = GH.xGA-GH.GA
GH.to_pickle(D+'goalies_history.pkl')
print(f'goalies_history: {len(GH)} rows, seasons {GH.season.min()}-{GH.season.max()}, {GH.pid.nunique()} goalies')

# ---------- teams history ----------
ht = pd.read_csv(find(RAW, 'teams_2008_to_2024*.csv'), low_memory=False)
t26 = pd.read_csv(D+'teams.csv', low_memory=False)
T = pd.concat([ht, t26], ignore_index=True)
T = T[T.situation=='all'].copy()
TH = pd.DataFrame({'team':T.team,'season':T.season,'GP':T.games_played,
    'GF':T.goalsFor,'GA':T.goalsAgainst,'xGF':T.xGoalsFor,'xGA':T.xGoalsAgainst})
TH = TH[TH.GP>0]
TH.to_pickle(D+'teams_history.pkl')
print(f'teams_history: {len(TH)} rows, seasons {TH.season.min()}-{TH.season.max()}')
