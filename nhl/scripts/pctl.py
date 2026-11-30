import pandas as pd, numpy as np
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS
T=pd.read_pickle(str(PATHS.ROSTER_EVAL))
d=pd.read_csv(PATHS.OUT_D+'dynasty_h2h_daily.csv')
s=pd.read_csv(PATHS.DATA_D+'skaters.csv',low_memory=False)
A=s[s.situation=='all']; F5=s[s.situation=='5on5']
PP=s[s.situation=='5on4'].set_index('playerId'); PK=s[s.situation=='4on5'].set_index('playerId')
# league pool: NHL regulars with 10+ GP
reg=A[(A.games_played>=10)&(A.icetime/60>=100)].copy()
reg['toi_gp']=(reg.icetime/60)/reg.games_played
reg['pp60']=60*(PP.icetime.reindex(reg.playerId).values/60)/(reg.icetime/60)
reg['pk60']=60*(PK.icetime.reindex(reg.playerId).values/60)/(reg.icetime/60)
reg['ixG60']=60*reg.I_F_xGoals/(reg.icetime/60)
reg['fin']=reg.I_F_goals-reg.I_F_xGoals
reg['tkgv']=reg.I_F_takeaways/reg.I_F_giveaways.clip(lower=1)
reg['gs60']=60*reg.gameScore/(reg.icetime/60)
f5=F5.set_index('playerId')
reg['xG5']=100*f5.OnIce_F_xGoals.reindex(reg.playerId).values/(
    f5.OnIce_F_xGoals.reindex(reg.playerId).values+f5.OnIce_A_xGoals.reindex(reg.playerId).values)
reg['D']=reg.position=='D'
print(f"league pool: {len(reg)} skaters with 10+ GP")
METRICS=['toi_gp','pp60','pk60','ixG60','fin','tkgv','gs60','xG5']
for grp,lab in [(False,'F'),(True,'D')]:
    sub=reg[reg.D==grp]
    print(f"\n--- {lab} (n={len(sub)}) percentiles 10/25/50/75/90 ---")
    for m in METRICS:
        q=sub[m].quantile([.1,.25,.5,.75,.9]).round(2).tolist()
        print(f"  {m:7s} {q}")
print("\n=== percentile of each of his skaters, within position group ===")
out=[]
for _,r in T[T.pos.notna()&(T.pos!='G')].iterrows():
    sub=reg[reg.D==(r.pos=='D')]
    row={'name':r['name'],'pos':r.pos}
    for m in METRICS:
        if m in r and pd.notna(r[m]):
            row[m]=round(100*(sub[m]<r[m]).mean())
    out.append(row)
O=pd.DataFrame(out)
pd.set_option('display.width',200); pd.set_option('display.max_rows',40)
print(O.to_string(index=False))
print("\n=== Brandsegg-Nygard: why no model rank? ===")
b=A[A.name.str.contains('randsegg',na=False)]
print(b[['name','team','games_played','icetime','I_F_goals','I_F_shotsOnGoal']].to_string(index=False))
print("  min games threshold in the model excludes him; he has",int(b.games_played.iat[0]),"GP")
