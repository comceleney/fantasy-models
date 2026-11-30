import pandas as pd, numpy as np, pickle, json
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS
CATS=['G','A','PPP','FOW','TOI','SOG','HIT','BLK','W','SV','SVP']
NOW={'Dirty Eddy':[139,258,150,832,10130+47/60,1024,544,383,21,1047,.8880],
 "Your Mom's Aho":[127,211,104,1380,9241+0/60,1005,593,420,21,1006,.9088],
 'Shortside Shpinky':[145,266,147,1238,10590+40/60,1163,643,407,23,1016,.8975],
 'Lumi the Dog':[118,202,102,1006,9570+59/60,1039,529,365,16,1065,.8882],
 'Going in Drai':[149,249,115,1217,10400+43/60,1121,400,387,23,949,.9012],
 'mceleney':[128,200,99,1499,9788+36/60,1047,543,343,27,1102,.8901],
 "Liam's Loud Team":[109,164,76,581,8336+23/60,963,531,393,21,927,.9070],
 "Josh's Finest Team":[96,202,109,1099,7622+24/60,840,449,330,6,579,.8720],
 'HOCKEY SCOTT':[103,192,92,919,7506+32/60,899,341,331,17,698,.9006],
 'Upper Decky':[115,224,123,476,7654+27/60,823,323,335,5,453,.8467]}
N=pd.DataFrame(NOW,index=CATS).T; RN=N.rank(ascending=False,method='min').astype(int)
M=pickle.load(open(str(PATHS.POWERRANK),'rb'))
pd.set_option('display.width',240)
c=pd.DataFrame({'projected':M['RK2'][CATS].loc['mceleney'],'actual':RN.loc['mceleney'],
                'total':N.loc['mceleney']})
c['gap']=c.projected-c.actual
print('=== mceleney: projected vs actual, 7 matchups ==='); print(c.to_string())
print('\n=== his roster changes since Nov 9 ===')
R=json.load(open(str(PATHS.ROSTERS)))['R']
old={'Auston Matthews','Nick Suzuki','Nico Hischier','Zach Benson','Cole Perfetti','Tye Kartye',
 'Dylan Cozens','Will Smith','Michael Brandsegg-Nygard','Matthew Schaefer','Quinn Hughes','Jonas Brodin',
 'Denton Mateychuk','Jamie Drysdale','Connor Bedard','Adam Fantilli','Michael Misa','Anton Frondell',
 'Jimmy Snuggerud','Matt Coronato','Yaroslav Askarov','Dylan Garand','Matthew Knies','Quinton Byfield',
 'Ryan Leonard','Ben Kindel','Pyotr Kochetkov','Roman Kantserov','Jacob Fowler','Noah Ostlund',
 'Daniil Tarasov','Aleksander Barkov','Bowen Byram','Simon Edvinsson','William Eklund'}
new=set(R['mceleney'])
print('  ADDED  :', sorted(new-old))
print('  DROPPED:', sorted(old-new))
d=pd.read_csv(PATHS.OUT_D+'dynasty_delve.csv'); V=d.drop_duplicates('name').set_index('name')
print('\n  the adds, as the model sees them now:')
for p in sorted(new-old):
    if p in V.index:
        r=V.loc[p]
        print(f"    {p:22s} #{int(r['rank']):4d}  age {r.age:.1f}  value {r.value:+.2f}")
print('\n=== matchup 8: mceleney vs Lumi the Dog ===')
CV=json.load(open(PATHS.DATA_D+'week_cv.json')); C2=M['C2'][CATS]
rng=np.random.default_rng(88); sd=np.array([CV[c] for c in CATS])
a,b='mceleney','Lumi the Dog'
mu_a=C2.loc[a].to_numpy(float); mu_b=C2.loc[b].to_numpy(float)
wa=ties=0; ec=[]; percat=np.zeros(len(CATS))
for _ in range(40000):
    da=mu_a*(1+rng.normal(0,1,len(CATS))*sd); db=mu_b*(1+rng.normal(0,1,len(CATS))*sd)
    g=da>db; percat+=g; k=int(g.sum()); ec.append(k)
    if k>len(CATS)-k: wa+=1
    elif k==len(CATS)-k: ties+=1
print(f"  P(mceleney wins) = {(wa+0.5*ties)/40000:.3f}   expected categories {np.mean(ec):.2f}")
print("  per-category win probability:")
for c_,p in zip(CATS,percat/40000): print(f"    {c_:4s} {p:.3f}")
