import pandas as pd, numpy as np, json, pickle, re, difflib
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS
rng=np.random.default_rng(1119)
R=json.load(open(str(PATHS.ROSTERS)))['R']
pool=pickle.load(open(str(PATHS.POWERRANK),'rb'))['pool']
def dv(x):
    x=re.sub(r'[^a-z]','',str(x).lower()); return re.sub(r'[aeiou]','',x)
byn={n:p for n,p in zip(pool.name,pool.pid)}; bdv={}
for n,p in zip(pool.name,pool.pid): bdv.setdefault(dv(n),p)
def pid_of(q):
    p=byn.get(q) or bdv.get(dv(q))
    if p is None:
        c=difflib.get_close_matches(q,list(byn),n=1,cutoff=0.86); p=byn[c[0]] if c else None
    return int(p) if p is not None else None
# the 20 skaters he actually started on Nov 19
START=['Auston Matthews','Nick Suzuki','Adam Fantilli','Matthew Knies','Zach Benson',
 'Cole Perfetti','Jimmy Snuggerud','Ryan Leonard','Roman Kantserov','Matthew Schaefer',
 'Quinn Hughes','Jonas Brodin','Kaiden Guhle',"K'Andre Miller",'Dylan Cozens',
 'Quinton Byfield','Anton Frondell','Ben Kindel','Simon Holmstrom','Jamie Drysdale']
pids=[pid_of(n) for n in START]
S=pd.read_csv(PATHS.GAMELOGS_D+'skaters_games_2026.csv',low_memory=False)
PPq=S[S.situation=='5on4'].groupby(['playerId','gameId']).I_F_points.sum()
S=S[S.situation=='all'].copy(); S['pid']=S.playerId.astype(int)
S['PPP']=PPq.reindex(pd.MultiIndex.from_arrays([S.pid,S.gameId])).fillna(0).values
S['A']=S.I_F_primaryAssists+S.I_F_secondaryAssists
M=S[S.pid.isin([p for p in pids if p])]
CATS={'G':'I_F_goals','A':'A','PPP':'PPP','SOG':'I_F_shotsOnGoal','HIT':'I_F_hits',
      'BLK':'shotsBlockedByPlayer','FOW':'I_F_faceOffsWon'}
ACT={'G':12,'A':10,'PPP':6,'SOG':53,'HIT':23,'BLK':27,'FOW':57}
# bootstrap a 20-player-game night from THESE players' own game lines
per={p:M[M.pid==p][list(CATS.values())].to_numpy(float) for p in pids if p and (M.pid==p).any()}
have=[p for p in pids if p in per]
print(f"{len(have)} of 20 starters have game logs")
SIM=40000
draws=np.zeros((SIM,len(CATS)))
for i in range(SIM):
    tot=np.zeros(len(CATS))
    for p in have:
        a=per[p]; tot+=a[rng.integers(0,len(a))]
    draws[i]=tot
print("\n=== how unusual was Nov 19? 40,000 simulated nights from these 20 players' own game logs ===")
print(f"{'cat':5s} {'actual':>7s} {'median':>7s} {'mean':>7s} {'sd':>6s} {'pctile':>7s} {'odds of this or better':>23s}")
for j,(k,_) in enumerate(CATS.items()):
    col=draws[:,j]; a=ACT[k]
    pct=100*(col<a).mean(); p_ge=(col>=a).mean()
    odds = f"1 in {1/p_ge:,.0f}" if p_ge>0 else "1 in >40,000"
    print(f"{k:5s} {a:7d} {np.median(col):7.1f} {col.mean():7.1f} {col.std():6.1f} {pct:6.1f}% {odds:>23s}")
# joint: how often all of G>=12 and A>=10
j_g=list(CATS).index('G'); j_a=list(CATS).index('A')
both=((draws[:,j_g]>=12)&(draws[:,j_a]>=10)).mean()
print(f"\n  12+ goals AND 10+ assists on the same night: {both:.5f}  (1 in {1/both:,.0f})" if both>0 else "\n  12+ G and 10+ A: never in 40,000")
print(f"\n  shooting: 12 goals on 53 shots = {100*12/53:.1f}%   his season rate = {100*128/1047:.1f}%")
