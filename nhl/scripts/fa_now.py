import pandas as pd, numpy as np, json, pickle
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS
R=json.load(open(str(PATHS.ROSTERS)))['R']
pool=pickle.load(open(str(PATHS.POWERRANK),'rb'))['pool']
d=pd.read_csv(PATHS.OUT_D+'dynasty_h2h_daily.csv')
dp=pd.read_csv(PATHS.OUT_D+'dynasty_points.csv')
owned=set(pool[pool.owner.notna()].name)
print(f"rostered players matched to the model: {len(owned)} of {sum(len(v) for v in R.values())}")
FA=d[~d.name.isin(owned)].copy()
P=dp.drop_duplicates('name').set_index('name')
FA['prk']=FA.name.map(P['rank'])
pd.set_option('display.width',250)
for chk in ['Guhle','Greaves','Celebrini','Matthews','Ferraro','Hughes']:
    h=FA[FA.name.str.contains(chk,na=False)]
    if len(h): print(f"  sanity, still FA with '{chk}':", h.name.tolist())
C=['rank','prk','name','team','pos','age','GP','p_G','p_A','p_PPP','p_SOG','p_HIT','p_BLK','p_FOW','p_TOI','value','gar','gar_regress']
print('\n=== BEST AVAILABLE, league value ===')
print(FA.nsmallest(15,'rank')[C].round(1).to_string(index=False))
print('\n=== BEST AVAILABLE, points format ===')
print(FA[FA.prk.notna()].nsmallest(10,'prk')[['prk','rank','name','team','pos','age','GP','p_G','p_A','value']].round(1).to_string(index=False))
sk=FA[FA.pos!='G']
print('\n=== by his weak categories ===')
for cat,lab in [('p_BLK','BLOCKS (7th)'),('p_PPP','POWER-PLAY POINTS (8th)'),('p_A','ASSISTS (8th)')]:
    print(f'\n  {lab}')
    print(sk.nlargest(6,cat)[['rank','name','team','pos','age',cat,'p_TOI','value']].round(1).to_string(index=False))
print('\n=== goalies available, by team-free skill ===')
g=FA[FA.pos=='G']
print(g.nsmallest(8,'g_skill_rk')[['rank','name','team','age','GP','g_skill','g_skill_rk','g_defence','g_starts','g_opp_rk','p_W','p_SV','value']].round(2).to_string(index=False))
