"""Delve Hockey playoff and title odds.

Monte Carlo on the real 2026-27 game logs rather than on assumed
distributions. For each simulated matchup a team draws a Poisson number of
player-games from its OWN pool of observed game lines, which carries three
things a parametric model would have to invent: the actual per-game spread of
each player, the composition of who gets into the lineup, and each manager's
exposure, since a team that has only deployed 0.55x the goalie starts draws
proportionally fewer goalie games.

Format (from the league settings): 19 regular-season matchups, 6 done, 13 to
play. Six playoff teams, three two-week rounds, so the top two seeds get a
first-round bye.
"""
import pandas as pd, numpy as np, json, pickle, re, difflib, sys
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # python3 -I drops it
import paths as PATHS

RNG = np.random.default_rng(20261109)
NSIM = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
PLAYED, TOTAL = 9, 19
REMAIN = 10   # 9 matchups complete, 10 to play

R = json.load(open(str(PATHS.ROSTERS)))['R']
REC = json.load(open(str(PATHS.ROSTERS)))['REC']
pool = pickle.load(open(str(PATHS.POWERRANK),'rb'))['pool']
TEAMS = list(R)

# ---- owner map, reusing the matcher that resolved the rosters --------------
def devowel(x):
    x = re.sub(r'[^a-z]','',str(x).lower()); return re.sub(r'[aeiou]','',x)
byname = {n:p for n,p in zip(pool.name,pool.pid)}
bydv = {}
for n,p in zip(pool.name,pool.pid): bydv.setdefault(devowel(n), p)
own = {}
for t,pl in R.items():
    for q in pl:
        p = byname.get(q) or bydv.get(devowel(q))
        if p is None:
            c = difflib.get_close_matches(q, list(byname), n=1, cutoff=0.86)
            p = byname[c[0]] if c else None
        if p is not None: own[int(p)] = t

# ---- per-game lines -------------------------------------------------------
S = pd.read_csv(PATHS.GAMELOGS_D+'skaters_games_2026.csv', low_memory=False)
S = S[S.situation=='all']
PPl = pd.read_csv(PATHS.GAMELOGS_D+'skaters_games_2026.csv', low_memory=False)
PPl = PPl[PPl.situation=='5on4'].groupby(['playerId','gameId']).I_F_points.sum()
sk = pd.DataFrame({
    'pid':S.playerId.astype(int), 'gid':S.gameId,
    'G':S.I_F_goals, 'A':S.I_F_primaryAssists+S.I_F_secondaryAssists,
    'SOG':S.I_F_shotsOnGoal, 'HIT':S.I_F_hits, 'BLK':S.shotsBlockedByPlayer,
    'FOW':S.I_F_faceOffsWon, 'TOI':S.icetime/60.0})
sk['PPP'] = PPl.reindex(pd.MultiIndex.from_arrays([sk.pid, sk.gid])).fillna(0).values
sk['team'] = sk.pid.map(own)
sk = sk[sk.team.notna()]

G = pd.read_csv(PATHS.GAMELOGS_D+'goalies_games_2026.csv', low_memory=False)
G = G[(G.situation=='all') & (G.icetime > 1500)]
go = pd.DataFrame({'pid':G.playerId.astype(int), 'gid':G.gameId,
                   'SV':G.ongoal-G.goals, 'GA':G.goals, 'SA':G.ongoal})
go['team'] = go.pid.map(own)
go = go[go.team.notna()]
# a win needs the club to have won that game; derive it from the team game logs
SG = pd.read_csv(PATHS.GAMELOGS_D+'skaters_games_2026.csv', low_memory=False)
SG = SG[SG.situation=='all']
gf = SG.groupby(['playerTeam','gameId']).I_F_goals.sum().rename('GF')
GGa = pd.read_csv(PATHS.GAMELOGS_D+'goalies_games_2026.csv', low_memory=False)
GGa = GGa[GGa.situation=='all']
ga = GGa.groupby(['playerTeam','gameId']).goals.sum().rename('GA')
res = pd.concat([gf,ga],axis=1).dropna()
res['wv'] = (res.GF>res.GA).astype(float) + 0.5*(res.GF==res.GA)
nhl_team = GGa.set_index(['playerId','gameId']).playerTeam
go['nhl'] = nhl_team.reindex(pd.MultiIndex.from_arrays([go.pid, go.gid])).values
go['W'] = [res.wv.get((t,g), 0.5) for t,g in zip(go.nhl, go.gid)]

SKC = ['G','A','PPP','SOG','HIT','BLK','FOW','TOI']
GOC = ['W','SV']
CATS = SKC + ['W','SV','SVP']

# ---- per-team draw pools and rates ---------------------------------------
# Clusters, not player-games. Two rostered players in the same NHL game share
# a score, a power play and a goalie, so resampling single player-games breaks
# a correlation that is really there. Measured against a cluster bootstrap of
# the same logs, independent sampling understated the variance of a team's
# weekly total by 30% on goals, 65% on hits, 60% on blocks and 105% on shots.
# Understated variance makes favourites too favoured, so every published
# probability here was overconfident. A cluster is one NHL game: all of that
# club's rostered skaters who played in it, drawn together.
POOLS, RATE = {}, {}
for t in TEAMS:
    a = sk[sk.team==t]
    b = go[go.team==t]
    cl = [x[SKC].to_numpy(float) for _, x in a.groupby('gid')]
    POOLS[t] = (cl, b[['W','SV','GA']].to_numpy(float))
    RATE[t] = (len(cl)/PLAYED, len(b)/PLAYED)    # NHL games and goalie starts per matchup
print('player-games and goalie-games per matchup, by team:')
for t in sorted(TEAMS, key=lambda x:-RATE[x][0]):
    print(f'  {t:20s} skaters {RATE[t][0]:6.1f}   goalies {RATE[t][1]:5.2f}')

# ---- recentre the bootstrap on the projection -----------------------------
# Resampling a team's own game lines reproduces its observed production, luck
# included, and six matchups of shooting luck is exactly what this model spends
# its time regressing away. So the bootstrap supplies the SHAPE of a weekly
# total, which is what it is good for, and the model supplies the MEAN.
#
# The multiplier is each team's share of the league's projected total over its
# share of the league's observed total, per category. League totals are
# preserved, so this redistributes production between clubs rather than
# inventing any, and a ratio is clipped to [0.6, 1.6] so one noisy category
# cannot send a team somewhere the data will not support.
OBS = {
 "Shortside Shpinky": [188,343,177,1491,804,516,1616,13666+26/60, 30,1340,.8963],
 "Dirty Eddy":        [183,331,178,1339,703,487,1029,13201+14/60, 24,1356,.8874],
 "Your Mom's Aho":    [159,262,121,1285,734,514,1650,11656+11/60, 28,1281,.9092],
 "Going in Drai":     [197,316,149,1411,521,520,1586,13390+50/60, 28,1182,.9009],
 "mceleney":          [171,255,124,1349,717,424,1906,12409+25/60, 32,1428,.8897],
 "Lumi the Dog":      [151,249,131,1289,668,475,1216,12108+14/60, 21,1294,.8924],
 "Liam's Loud Team":  [143,224,106,1220,708,500, 672,10891+33/60, 28,1156,.9045],
 "HOCKEY SCOTT":      [132,234,112,1120,436,437,1197, 9581+11/60, 25, 958,.9081],
 "Josh's Finest Team":[126,252,130,1093,566,427,1420,10020+41/60, 10, 688,.8809],
 "Upper Decky":       [143,288,152,1034,417,421, 615, 9794+32/60,  5, 541,.8493]}
OBS = pd.DataFrame(OBS, index=CATS).T
PROJ = pickle.load(open(str(PATHS.POWERRANK),'rb'))['C2'][CATS]   # exposure-adjusted
ADJ = {}
for t in TEAMS:
    r = []
    for c in CATS:
        if c == 'SVP':                      # a rate: compare levels, not shares
            r.append(float(PROJ.loc[t,c]/OBS.loc[t,c]))
        else:
            ms = PROJ.loc[t,c]/PROJ[c].sum(); os_ = OBS.loc[t,c]/OBS[c].sum()
            r.append(float(ms/os_) if os_ > 0 else 1.0)
    # The clip guards against one noisy category throwing a team somewhere the
    # data cannot support. At [0.6, 1.6] it bound on exactly one of 110 cells,
    # Upper Decky's wins at 1.96, which silently capped the team the model most
    # disagrees with. Widened so it stops binding; it is a guard, not a prior.
    ADJ[t] = np.clip(np.array(r), 0.5, 2.1)
print('\nprojection-vs-production multipliers (1.00 = the model agrees with results):')
_a = pd.DataFrame(ADJ, index=CATS).T.round(2)
print(_a.to_string())

SVP_IX = CATS.index('SVP')

def draw(t, weeks=1):
    """One team's category totals for a matchup of `weeks` weeks."""
    A, B = POOLS[t]; rs, rg = RATE[t]
    n = RNG.poisson(rs*weeks)
    tot = (np.vstack([A[i] for i in RNG.integers(0, len(A), n)]).sum(0)
           if n and len(A) else np.zeros(len(SKC)))
    m = RNG.poisson(rg*weeks)
    if m and len(B):
        gg = B[RNG.integers(0, len(B), m)]
        w, sv, ga = gg[:,0].sum(), gg[:,1].sum(), gg[:,2].sum()
    else:
        w = sv = ga = 0.0
    svp = sv/(sv+ga) if (sv+ga) > 0 else 0.0
    return np.concatenate([tot, [w, sv, svp]]) * ADJ[t]

def matchup(a, b, weeks=1):
    x, y = draw(a, weeks), draw(b, weeks)
    aw = int((x > y).sum()); bw = int((y > x).sum())
    return aw, bw

# ---- simulate -------------------------------------------------------------
W0 = {t:int(REC[t].split('-')[0]) for t in TEAMS}
L0 = {t:int(REC[t].split('-')[1]) for t in TEAMS}
T0 = {t:int(REC[t].split('-')[2]) for t in TEAMS}
made = {t:0 for t in TEAMS}; bye = {t:0 for t in TEAMS}
title = {t:0 for t in TEAMS}; finals = {t:0 for t in TEAMS}
seed_sum = {t:0.0 for t in TEAMS}; pts_sum = {t:0.0 for t in TEAMS}

for s in range(NSIM):
    w = dict(W0); l = dict(L0); ti = dict(T0)
    for _ in range(REMAIN):
        order = RNG.permutation(TEAMS)
        for i in range(0, 10, 2):
            a, b = order[i], order[i+1]
            aw, bw = matchup(a, b)
            if aw > bw: w[a]+=1; l[b]+=1
            elif bw > aw: w[b]+=1; l[a]+=1
            else: ti[a]+=1; ti[b]+=1
    pct = {t:(w[t]+0.5*ti[t])/TOTAL for t in TEAMS}
    rank = sorted(TEAMS, key=lambda t: (-pct[t], RNG.random()))
    for i,t in enumerate(rank): seed_sum[t]+=i+1
    for t in TEAMS: pts_sum[t]+=pct[t]
    six = rank[:6]
    for t in six: made[t]+=1
    for t in rank[:2]: bye[t]+=1
    # three two-week rounds: 3v6 and 4v5, then 1 vs lower survivor, 2 vs other
    def play(a,b):
        aw,bw = matchup(a,b,weeks=2)
        if aw==bw: return a if RNG.random()<0.5 else b
        return a if aw>bw else b
    q1, q2 = play(six[2],six[5]), play(six[3],six[4])
    lo, hi = (q1,q2) if six.index(q1) > six.index(q2) else (q2,q1)
    s1, s2 = play(six[0],lo), play(six[1],hi)
    for t in (s1,s2): finals[t]+=1
    title[play(s1,s2)] += 1

out = pd.DataFrame({'Team':TEAMS,
    'record':[REC[t] for t in TEAMS],
    'proj_pct':[round(pts_sum[t]/NSIM,3) for t in TEAMS],
    'avg_seed':[round(seed_sum[t]/NSIM,2) for t in TEAMS],
    'playoff%':[round(100*made[t]/NSIM,1) for t in TEAMS],
    'bye%':[round(100*bye[t]/NSIM,1) for t in TEAMS],
    'finals%':[round(100*finals[t]/NSIM,1) for t in TEAMS],
    'title%':[round(100*title[t]/NSIM,1) for t in TEAMS]})
out = out.sort_values('title%', ascending=False).reset_index(drop=True)
out.insert(0,'Rk',out.index+1)
pd.set_option('display.width',240)
print(f'\n=== {NSIM:,} simulations, {REMAIN} matchups left ===')
print(out.to_string(index=False))
PATHS.ensure_dirs()
out.to_csv(PATHS.OUT_D + 'Delve-Playoff-Odds.csv', index=False)

# ---- validation: single-matchup head-to-head probabilities ----------------
print('\n=== P(row beats column) in a single matchup, 3000 draws each ===')
H = pd.DataFrame(index=TEAMS, columns=TEAMS, dtype=float)
for a in TEAMS:
    for b in TEAMS:
        if a == b: H.loc[a,b] = np.nan; continue
        wins = ties = 0
        for _ in range(3000):
            aw, bw = matchup(a, b)
            if aw > bw: wins += 1
            elif aw == bw: ties += 1
        H.loc[a,b] = round((wins + 0.5*ties)/3000, 3)
H['avg'] = H.mean(axis=1).round(3)
print(H.sort_values('avg', ascending=False).to_string())
tal = pickle.load(open(str(PATHS.POWERRANK),'rb'))['M'].set_index('Team').pct
exp = pickle.load(open(str(PATHS.POWERRANK),'rb'))['M2'].set_index('Team').pct
import scipy.stats as st
print(f"\nspearman(sim avg win prob, talent rank)            = {st.spearmanr(H.avg, tal[H.index]).correlation:+.3f}")
print(f"spearman(sim avg win prob, exposure-adj rank)      = {st.spearmanr(H.avg, exp[H.index]).correlation:+.3f}")
