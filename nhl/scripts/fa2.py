"""Top free agents in the league, derived from the current pool rather than a
hardcoded list. Prints skaters and goalies separately with advanced context.

Ownership comes from pool.owner (playerId-keyed), never from a name join:
the model strips diacritics, so a name join silently drops Fehervary,
Brandsegg-Nygard and anyone else with a non-ASCII letter.
"""
import pandas as pd, numpy as np, pickle
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS
D = PATHS.DATA_D
pool = pickle.load(open(str(PATHS.POWERRANK), 'rb'))['pool']
owned_pid = set(pool.loc[pool.owner.notna(), 'pid'].astype(int))
d = pd.read_csv(PATHS.OUT_D+'dynasty_h2h_daily.csv')
# model name -> playerId, so ownership is still decided on pid. Both frames are
# the model's own output, so their spellings agree; only roster names differ.
d['pid'] = d.name.map(dict(zip(pool.name, pool.pid)))
FA = d[d.pid.notna() & ~d.pid.astype(int).isin(owned_pid)].copy()

s = pd.read_csv(D + 'skaters.csv', low_memory=False)
A  = s[s.situation == 'all' ].set_index('playerId')
F5 = s[s.situation == '5on5'].set_index('playerId')
PP = s[s.situation == '5on4'].set_index('playerId')
PK = s[s.situation == '4on5'].set_index('playerId')

reg = A[(A.games_played >= 10) & (A.icetime/60 >= 100)].copy()
reg['toi_gp'] = (reg.icetime/60)/reg.games_played
reg['ixG60']  = 60*reg.I_F_xGoals/(reg.icetime/60)
reg['fin']    = reg.I_F_goals - reg.I_F_xGoals
reg['gs60']   = 60*reg.gameScore/(reg.icetime/60)
reg['tkgv']   = reg.I_F_takeaways/reg.I_F_giveaways.clip(lower=1)
f, a = F5.OnIce_F_xGoals.reindex(reg.index), F5.OnIce_A_xGoals.reindex(reg.index)
reg['xG5']    = 100*f/(f+a)
reg['isD']    = reg.position == 'D'

SK = FA[FA.pos != 'G'].nlargest(14, 'value')
rows = []
for _, r in SK.iterrows():
    p = int(r.pid)
    if p not in A.index: continue
    toi = A.icetime.get(p)/60
    sub = reg[reg.isD == (A.position.get(p) == 'D')]
    pct = lambda v, c: int(round(100*(sub[c] < v).mean())) if np.isfinite(v) else None
    f5f, f5a = F5.OnIce_F_xGoals.get(p, np.nan), F5.OnIce_A_xGoals.get(p, np.nan)
    m = dict(rk=int(r['rank']), name=r['name'], team=A.team.get(p), pos=A.position.get(p),
             age=r.age, GP=A.games_played.get(p), toi_gp=toi/A.games_played.get(p),
             pp60=60*(PP.icetime.get(p, 0)/60)/toi, pk60=60*(PK.icetime.get(p, 0)/60)/toi,
             ixG60=60*A.I_F_xGoals.get(p)/toi, fin=A.I_F_goals.get(p)-A.I_F_xGoals.get(p),
             gs60=60*A.gameScore.get(p)/toi,
             tkgv=A.I_F_takeaways.get(p, 0)/max(A.I_F_giveaways.get(p, 1), 1),
             xG5=100*f5f/(f5f+f5a) if (f5f+f5a) > 0 else np.nan, val=r.value)
    m['toi_p'] = pct(m['toi_gp'], 'toi_gp'); m['ixG_p'] = pct(m['ixG60'], 'ixG60')
    m['fin_p'] = pct(m['fin'], 'fin');       m['gs_p']  = pct(m['gs60'], 'gs60')
    m['xG5_p'] = pct(m['xG5'], 'xG5');       m['tk_p']  = pct(m['tkgv'], 'tkgv')
    rows.append(m)
T = pd.DataFrame(rows).sort_values('rk')
pd.set_option('display.width', 280)
print('=== TOP FREE-AGENT SKATERS ===')
print(T[['rk','name','team','pos','age','GP','toi_gp','toi_p','pp60','pk60','xG5','xG5_p',
         'ixG60','ixG_p','fin','fin_p','tkgv','tk_p','gs60','gs_p','val']].round(2).to_string(index=False))

print('\n=== PROJECTED PER 82 ===')
cols = ['name','p_G','p_A','p_PPP','p_SOG','p_HIT','p_BLK','p_FOW','p_TOI']
print(SK[[c for c in cols if c in SK.columns]].round(1).to_string(index=False))

G = FA[FA.pos == 'G'].nlargest(10, 'value')
gc = [c for c in ['rank','name','age','GP','g_skill','g_skill_rk','g_defence','g_starts',
                  'g_opp_rk','p_W','p_SV','p_SVP','value','gar','g_note'] if c in G.columns]
print('\n=== TOP FREE-AGENT GOALIES ===')
print(G[gc].round(2).to_string(index=False))
