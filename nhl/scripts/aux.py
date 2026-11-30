import pandas as pd, numpy as np, unicodedata, re
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS
D=PATHS.DATA_D
def norm(s):
    s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode()
    return re.sub(r'[^a-z]','',s.lower())
G=pd.read_csv(D+'gar_raw.csv',skiprows=1,encoding='utf-8-sig')
G['key']=G.Player.map(norm); G['pos']=G.Position.map({'Forward':'F','Defence':'D','Goalie':'G'})
sk=pd.read_csv(D+'skaters.csv',low_memory=False); go=pd.read_csv(D+'goalies.csv',low_memory=False)
act=pd.concat([sk[sk.situation=='all'][['playerId','name','team','position']],
               go[go.situation=='all'].assign(position='G')[['playerId','name','team','position']]]
              ).drop_duplicates('playerId')
act['key']=act.name.map(norm)
act['grp']=np.where(act.position=='G','G',np.where(act.position=='D','D','F'))
j=act.merge(G[['key','Player','Age','Team(s)','pos','Off','Def','Gltd','Tot']],on='key',how='left')
j['ok_team']=[str(t) in str(ts) for t,ts in zip(j.team,j['Team(s)'])]
j['ok_pos']=j.grp==j.pos
j['score']=j.ok_team.astype(int)*2+j.ok_pos.astype(int)
j=j.sort_values('score',ascending=False).drop_duplicates('playerId')
j.loc[j.score==0,['Off','Def','Gltd','Tot']]=np.nan
j[j.Tot.notna()][['playerId','name','team','grp','Off','Def','Gltd','Tot']].to_csv(D+'gar.csv',index=False)
print('gar.csv:',int(j.Tot.notna().sum()),'players')

L=pd.read_csv(D+'allPlayersLookup.csv',low_memory=False)
MA=pd.read_csv(D+'manual_ages.csv')
have=set(L[L.birthDate.notna()].playerId)|set(MA.playerId)
miss=act[~act.playerId.isin(have)]
e=miss.merge(G[['key','Age','Team(s)','pos']],on='key',how='inner')
e['ok_team']=[str(t) in str(ts) for t,ts in zip(e.team,e['Team(s)'])]
e['ok_pos']=e.grp==e.pos
e=e.sort_values(['ok_team','ok_pos'],ascending=False).drop_duplicates('playerId')
e=e[e.ok_team|e.ok_pos]
pd.DataFrame({'playerId':e.playerId.astype(int),'name':e.name,'team':e.team,
              'age_int':e.Age.astype(int),'source':'gar-2026'}).to_csv(D+'external_ages.csv',index=False)
print('external_ages.csv:',len(e),'players;',int((~act.playerId.isin(have)).sum()),'active lacked a birth date')
