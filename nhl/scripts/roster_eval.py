import pandas as pd, numpy as np, json, pickle, re, difflib
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS
D=PATHS.DATA_D
R=json.load(open(str(PATHS.ROSTERS)))['R']
pool=pickle.load(open(str(PATHS.POWERRANK),'rb'))['pool']
d=pd.read_csv(PATHS.OUT_D+'dynasty_h2h_daily.csv')
dp=pd.read_csv(PATHS.OUT_D+'dynasty_points.csv')
s=pd.read_csv(D+'skaters.csv',low_memory=False)
A=s[s.situation=='all'].set_index('playerId'); F5=s[s.situation=='5on5'].set_index('playerId')
PP=s[s.situation=='5on4'].set_index('playerId'); PK=s[s.situation=='4on5'].set_index('playerId')
def dv(x):
    x=re.sub(r'[^a-z]','',str(x).lower()); return re.sub(r'[aeiou]','',x)
byn={n:p for n,p in zip(pool.name,pool.pid)}; bdv={}
for n,p in zip(pool.name,pool.pid): bdv.setdefault(dv(n),p)
def pid_of(q):
    p=byn.get(q) or bdv.get(dv(q))
    if p is None:
        c=difflib.get_close_matches(q,list(byn),n=1,cutoff=0.86); p=byn[c[0]] if c else None
    return int(p) if p is not None else None
# join on playerId, never on name: the season file strips diacritics, so
# "Brandsegg-Nygard" on the roster never matches "Brandsegg-Nygrd" in the model
nm2pid={n:pid_of(n) for n in set(d.name)|set(dp.name)}
for _f in (d, dp): _f['pid'] = _f.name.map(nm2pid)
def _bypid(f):
    f = f[f.pid.notna()].copy(); f['pid'] = f.pid.astype(int)
    return f.drop_duplicates('pid').set_index('pid')
V, VP = _bypid(d), _bypid(dp)
mine=R[json.load(open(str(PATHS.LEAGUE)))['me']]
rows=[]
for q in mine:
    p=pid_of(q)
    r={'name':q,'pid':p}
    if p is not None and p in V.index:
        v=V.loc[p]
        r.update(dict(rk=int(v['rank']),pos=v.pos,age=v.age,GP=v.GP,val=v.value,
            gar=v.gar,greg=v.gar_regress,grp=v.group))
        for c in ['p_G','p_A','p_PPP','p_SOG','p_HIT','p_BLK','p_FOW','p_TOI','p_W','p_SV','p_SVP',
                  'g_skill','g_skill_rk','g_defence','g_starts','g_opp_rk','g_note','finish','relxG','age_source']:
            if c in v.index: r[c]=v[c]
    if p is not None and p in VP.index: r['prk']=int(VP.loc[p,'rank'])
    if p is not None and p in A.index:
        toi=A.icetime.get(p,np.nan)/60
        r['toi_gp']=toi/max(A.games_played.get(p,1),1)
        r['ixG60']=60*A.I_F_xGoals.get(p,np.nan)/toi if toi else np.nan
        r['shotq']=A.I_F_xGoals.get(p,np.nan)/max(A.I_F_shotAttempts.get(p,1),1)
        r['HDsh']=100*A.I_F_highDangerShots.get(p,0)/max(A.I_F_shotAttempts.get(p,1),1)
        f5f,f5a=F5.OnIce_F_xGoals.get(p,np.nan),F5.OnIce_A_xGoals.get(p,np.nan)
        r['xG5']=100*f5f/(f5f+f5a) if np.isfinite(f5f) and (f5f+f5a)>0 else np.nan
        f5hf,f5ha=F5.OnIce_F_highDangerShots.get(p,np.nan),F5.OnIce_A_highDangerShots.get(p,np.nan)
        r['HD5']=100*f5hf/(f5hf+f5ha) if np.isfinite(f5hf) and (f5hf+f5ha)>0 else np.nan
        r['pp60']=60*(PP.icetime.get(p,0)/60)/toi if toi else np.nan
        r['pk60']=60*(PK.icetime.get(p,0)/60)/toi if toi else np.nan
        r['fin']=A.I_F_goals.get(p,np.nan)-A.I_F_xGoals.get(p,np.nan)
        r['tkgv']=A.I_F_takeaways.get(p,0)/max(A.I_F_giveaways.get(p,1),1)
        r['pen']=A.penaltiesDrawn.get(p,0)-A.penalties.get(p,0)
        oz,dz=A.I_F_oZoneShiftStarts.get(p,0),A.I_F_dZoneShiftStarts.get(p,0)
        r['oz']=100*oz/max(oz+dz,1)
        r['gs60']=60*A.gameScore.get(p,np.nan)/toi if toi else np.nan
        r['nhl']=A.team.get(p,'')
    rows.append(r)
T=pd.DataFrame(rows)
pd.set_option('display.width',300); pd.set_option('display.max_rows',60)
sk=T[T.pos!='G'].sort_values('val',ascending=False)
print("=== SKATERS ===")
print(sk[['rk','prk','name','nhl','pos','age','GP','toi_gp','pp60','pk60','oz','xG5','HD5','ixG60','shotq','HDsh','fin','tkgv','pen','gs60','relxG','val','gar','greg']].round(2).to_string(index=False))
print("\n=== projections per 82 ===")
print(sk[['name','p_G','p_A','p_PPP','p_SOG','p_HIT','p_BLK','p_FOW','p_TOI']].round(1).to_string(index=False))
print("\n=== GOALIES ===")
g=T[T.pos=='G'].sort_values('val',ascending=False)
print(g[['rk','name','nhl','age','GP','g_skill','g_skill_rk','g_defence','g_starts','g_opp_rk','p_W','p_SV','p_SVP','val','gar','greg','g_note']].round(2).to_string(index=False))
print("\n=== no 2026-27 NHL games ===")
print(T[T.val.isna()][['name']].to_string(index=False))
T.to_pickle(str(PATHS.ROSTER_EVAL))
