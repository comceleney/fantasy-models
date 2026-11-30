import pandas as pd, numpy as np, json, pickle, re, difflib
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS
rng=np.random.default_rng(11)
R=json.load(open(str(PATHS.ROSTERS)))['R']
pool=pickle.load(open(str(PATHS.POWERRANK),'rb'))['pool']
def dv(x):
    x=re.sub(r'[^a-z]','',str(x).lower()); return re.sub(r'[aeiou]','',x)
byn={n:p for n,p in zip(pool.name,pool.pid)}; bdv={}
for n,p in zip(pool.name,pool.pid): bdv.setdefault(dv(n),p)
own={}
for t,pl in R.items():
    for q in pl:
        p=byn.get(q) or bdv.get(dv(q))
        if p is None:
            c=difflib.get_close_matches(q,list(byn),n=1,cutoff=0.86); p=byn[c[0]] if c else None
        if p is not None: own[int(p)]=t
S=pd.read_csv(PATHS.GAMELOGS_D+'skaters_games_2026.csv',low_memory=False)
PPq=S[S.situation=='5on4'].groupby(['playerId','gameId']).I_F_points.sum()
S=S[S.situation=='all'].copy(); S['pid']=S.playerId.astype(int); S['own']=S.pid.map(own)
S=S[S.own.notna()].copy()
S['PPP']=PPq.reindex(pd.MultiIndex.from_arrays([S.pid,S.gameId])).fillna(0).values
S['A']=S.I_F_primaryAssists+S.I_F_secondaryAssists
S['TOI']=S.icetime/60.0
SKMAP={'G':'I_F_goals','A':'A','PPP':'PPP','SOG':'I_F_shotsOnGoal','HIT':'I_F_hits',
       'BLK':'shotsBlockedByPlayer','FOW':'I_F_faceOffsWon','TOI':'TOI'}
G=pd.read_csv(PATHS.GAMELOGS_D+'goalies_games_2026.csv',low_memory=False)
G=G[(G.situation=='all')&(G.icetime>1500)].copy(); G['pid']=G.playerId.astype(int)
G['own']=G.pid.map(own); G=G[G.own.notna()].copy()
G['SV']=G.ongoal-G.goals; G['GA']=G.goals
SGa=pd.read_csv(PATHS.GAMELOGS_D+'skaters_games_2026.csv',low_memory=False)
SGa=SGa[SGa.situation=='all']
gf=SGa.groupby(['playerTeam','gameId']).I_F_goals.sum().rename('GF')
Gall=pd.read_csv(PATHS.GAMELOGS_D+'goalies_games_2026.csv',low_memory=False)
Gall=Gall[Gall.situation=='all']
ga=Gall.groupby(['playerTeam','gameId']).goals.sum().rename('GA')
res=pd.concat([gf,ga],axis=1).dropna(); res['wv']=(res.GF>res.GA).astype(float)+0.5*(res.GF==res.GA)
nt=Gall.set_index(['playerId','gameId']).playerTeam
G['nhl']=nt.reindex(pd.MultiIndex.from_arrays([G.pid,G.gameId])).values
G['W']=[res.wv.get((t,g),0.5) for t,g in zip(G.nhl,G.gameId)]

SIM=4000
out={}
for t in R:
    s=S[S.own==t]; g=G[G.own==t]
    n_sk_cl=len(s.gameId.unique())/6.0          # clusters = NHL games per matchup
    n_go=len(g)/6.0
    scl=[x[[SKMAP[c] for c in SKMAP]].to_numpy(float) for _,x in s.groupby('gameId')]
    gm=g[['W','SV','GA']].to_numpy(float)
    draws={c:[] for c in list(SKMAP)+['W','SV','SVP']}
    for _ in range(SIM):
        m=rng.poisson(n_sk_cl)
        tot=np.vstack([scl[i] for i in rng.integers(0,len(scl),m)]).sum(0) if m else np.zeros(len(SKMAP))
        for i,c in enumerate(SKMAP): draws[c].append(tot[i])
        k=rng.poisson(n_go)
        if k and len(gm):
            gg=gm[rng.integers(0,len(gm),k)]; w,sv,gaa=gg[:,0].sum(),gg[:,1].sum(),gg[:,2].sum()
        else: w=sv=gaa=0.0
        draws['W'].append(w); draws['SV'].append(sv)
        draws['SVP'].append(sv/(sv+gaa) if sv+gaa>0 else 0.0)
    out[t]={c:(np.std(v)/max(np.mean(v),1e-9)) for c,v in draws.items()}
CV=pd.DataFrame(out).T
print("=== measured team-matchup coefficient of variation, CLUSTER bootstrap on NHL games ===")
print((100*CV).round(1).to_string())
print("\nleague mean CV used by the fix:")
mean=CV.mean()
print((100*mean).round(1).to_string())
json.dump({k:float(v) for k,v in mean.items()}, open(PATHS.DATA_D+'week_cv.json','w'), indent=1)
print(f"\nwrote {PATHS.DATA_D}week_cv.json")
