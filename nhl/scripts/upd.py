import pandas as pd, numpy as np, pickle, json
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS
import json as _json
L = _json.load(open(str(PATHS.LEAGUE)))   # local league file, not committed
ME, OPP = L['me'], L['opponent']
CATS=['G','A','PPP','FOW','TOI','SOG','HIT','BLK','W','SV','SVP']
NOW=L['standings_snapshot']   # per-team totals after the latest matchup, from nhl/league.json
N=pd.DataFrame(NOW,index=CATS).T; RN=N.rank(ascending=False,method='min').astype(int)
M=pickle.load(open(str(PATHS.POWERRANK),'rb'))
pd.set_option('display.width',240)
c=pd.DataFrame({'projected':M['RK2'][CATS].loc[ME],'actual':RN.loc[ME],
                'total':N.loc[ME]})
c['gap']=c.projected-c.actual
print(f'=== {ME}: projected vs actual, 7 matchups ==='); print(c.to_string())
print('\n=== his roster changes since Nov 9 ===')
R=json.load(open(str(PATHS.ROSTERS)))['R']
old={'Auston Matthews','Nick Suzuki','Nico Hischier','Zach Benson','Cole Perfetti','Tye Kartye',
 'Dylan Cozens','Will Smith','Michael Brandsegg-Nygard','Matthew Schaefer','Quinn Hughes','Jonas Brodin',
 'Denton Mateychuk','Jamie Drysdale','Connor Bedard','Adam Fantilli','Michael Misa','Anton Frondell',
 'Jimmy Snuggerud','Matt Coronato','Yaroslav Askarov','Dylan Garand','Matthew Knies','Quinton Byfield',
 'Ryan Leonard','Ben Kindel','Pyotr Kochetkov','Roman Kantserov','Jacob Fowler','Noah Ostlund',
 'Daniil Tarasov','Aleksander Barkov','Bowen Byram','Simon Edvinsson','William Eklund'}
new=set(R[ME])
print('  ADDED  :', sorted(new-old))
print('  DROPPED:', sorted(old-new))
d=pd.read_csv(PATHS.OUT_D+'dynasty_h2h_daily.csv'); V=d.drop_duplicates('name').set_index('name')
print('\n  the adds, as the model sees them now:')
for p in sorted(new-old):
    if p in V.index:
        r=V.loc[p]
        print(f"    {p:22s} #{int(r['rank']):4d}  age {r.age:.1f}  value {r.value:+.2f}")
print(f'\n=== next matchup: {ME} vs {OPP} ===')
CV=json.load(open(PATHS.DATA_D+'week_cv.json')); C2=M['C2'][CATS]
rng=np.random.default_rng(88); sd=np.array([CV[c] for c in CATS])
a,b=ME,OPP
mu_a=C2.loc[a].to_numpy(float); mu_b=C2.loc[b].to_numpy(float)
wa=ties=0; ec=[]; percat=np.zeros(len(CATS))
for _ in range(40000):
    da=mu_a*(1+rng.normal(0,1,len(CATS))*sd); db=mu_b*(1+rng.normal(0,1,len(CATS))*sd)
    g=da>db; percat+=g; k=int(g.sum()); ec.append(k)
    if k>len(CATS)-k: wa+=1
    elif k==len(CATS)-k: ties+=1
print(f"  P({ME} wins) = {(wa+0.5*ties)/40000:.3f}   expected categories {np.mean(ec):.2f}")
print("  per-category win probability:")
for c_,p in zip(CATS,percat/40000): print(f"    {c_:4s} {p:.3f}")
