import pandas as pd, numpy as np
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS
from sources import find

RAW = sys.argv[1] if len(sys.argv) > 1 else str(PATHS.ROOT / 'raw')
D = PATHS.DATA_D

src = pd.concat([
    pd.read_csv(find(RAW, 'skaters_2008_to_2024*.csv'), low_memory=False),
    pd.read_csv(find(RAW, 'skaters_2025*.csv'), low_memory=False),
    pd.read_csv(D+'skaters.csv', low_memory=False)], ignore_index=True)

ALL = src[src.situation=='all'].copy()
PP  = src[src.situation=='5on4'].set_index(['playerId','season'])
PK  = src[src.situation=='4on5'].set_index(['playerId','season'])
idx = pd.MultiIndex.from_arrays([ALL.playerId, ALL.season])

H = pd.DataFrame({
    'pid': ALL.playerId.values, 'name': ALL.name.values, 'season': ALL.season.values,
    'team': ALL.team.values, 'pos': ALL.position.values,
    'GP': ALL.games_played.values, 'TOI': (ALL.icetime/60.0).values,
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
H['PPP']   = PP.I_F_points.reindex(idx).values
H['SHP']   = PK.I_F_points.reindex(idx).values
H['PPTOI'] = (PP.icetime.reindex(idx).values/60.0)
H['PKTOI'] = (PK.icetime.reindex(idx).values/60.0)
H['A']     = H.A1 + H.A2
H['xGsh']  = H.xG/H.SH.replace(0, np.nan)
H['A_share'] = H.A/(H.onG - H.G).replace(0, np.nan)
for c in ['PPP','SHP','PPTOI','PKTOI']: H[c] = H[c].fillna(0.0)
H = H[H.GP>0].reset_index(drop=True)
H.to_pickle(D+'skaters_history.pkl')
print(f'skaters_history: {len(H)} rows, {H.season.min()}-{H.season.max()}, {H.pid.nunique()} players')
print('  nulls:', {c:int(H[c].isna().sum()) for c in H.columns if H[c].isna().any()})
print(H[H.season==2026].nlargest(4,'PPP')[['name','GP','G','A','PPP','PPTOI','FOW','BLK']].to_string(index=False))
