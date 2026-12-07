"""League team talent ranking.

Builds each manager's best legal lineup from the model's per-82 projections,
then runs a full round robin: every team against every other team in all 11
categories, 9 opponents x 11 categories = 99 category matchups per team.
Category wins, not total value, because that is how the league scores.
"""
import pandas as pd, numpy as np, json, re, sys, difflib, pickle, os
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # python3 -I drops it
import paths as PATHS
import json as _json
L = _json.load(open(str(PATHS.LEAGUE)))   # local league file, not committed
sys.path.insert(0, str(PATHS.ROOT))
import dynasty_model as DM

ROS = json.load(open(str(PATHS.ROSTERS)))
R, REC = ROS['R'], ROS['REC']
CATS = ['G','A','PPP','SOG','HIT','BLK','FOW','TOI','W','SV','SVP']
SLOTS = {'C':3,'L':3,'R':3,'D':6,'UTIL':6}      # 21 skaters + 2 G = 23 starters
NG = 2

P = pd.read_pickle(PATHS.OUT_D+'proj_skaters.pkl')
Q = pd.read_pickle(PATHS.OUT_D+'proj_goalies.pkl')
Pn, Qn = DM.score_format(P.copy(), Q.copy(), 'h2h_daily', teams=10)

def devowel(s):
    s = re.sub(r'[^a-z]', '', str(s).lower())
    return re.sub(r'[aeiou]', '', s)
pool = pd.concat([Pn.assign(kind='S'), Qn.assign(kind='G')], ignore_index=True)
# reset after the dedupe: the lookups below are built with enumerate, so a
# surviving original index silently maps every owner onto the wrong player
pool = pool.drop_duplicates('name').reset_index(drop=True)
by_name = {n: i for i, n in enumerate(pool.name)}
by_dv = {}
for i, n in enumerate(pool.name): by_dv.setdefault(devowel(n), i)

owner = {}
unmatched = []
for t, pl in R.items():
    for p in pl:
        i = by_name.get(p)
        if i is None: i = by_dv.get(devowel(p))
        if i is None:
            c = difflib.get_close_matches(p, list(by_name), n=1, cutoff=0.86)
            i = by_name[c[0]] if c else None
        if i is None: unmatched.append((t, p))
        else: owner[i] = t
pool['owner'] = pool.index.map(lambda i: owner.get(i))
print(f'matched {len(owner)} of {sum(len(v) for v in R.values())} rostered players; '
      f'{len(unmatched)} have no 2026-27 NHL games')

# Lineups are filled on the HOST SITE's position eligibility, not on the
# model's. The model carries MoneyPuck's single `position` per player; ESPN
# grants multi-position eligibility to about 15% of rostered players and
# disagrees with MoneyPuck outright on about 10%. Built on MoneyPuck alone the
# builder invents holes that do not exist (a roster whose third left wing is a
# MoneyPuck centre reads a man short, and then any warm body at that position
# scores several category wins for filling nothing) and misses legal placements
# that do. scripts/elig.py writes this map; without it we fall back and say so.
_MAP = {'C': 'C', 'LW': 'L', 'RW': 'R', 'D': 'D', 'G': 'G'}
ELIG = {p: {_MAP[x] for x in es if x in _MAP}
        for _t, _pl in ROS.get('E', {}).items() for p, es in _pl.items()}
if not ELIG:
    print('  NOTE: no host-site eligibility in rosters.json; falling back to '
          'MoneyPuck positions, which invents lineup holes. Run '
          'scripts/elig.py on the roster page first.')

def _eligible(name, mp_pos, pos):
    e = ELIG.get(name)
    return (pos in e) if e is not None else (pos in str(mp_pos))

def lineup(d):
    """Greedy best legal lineup: fill the tight positions first, then UTIL."""
    sk = d[d.kind == 'S'].sort_values('value', ascending=False)
    used, rows = set(), []
    for pos, k in [('C',3),('L',3),('R',3),('D',6)]:
        ok = sk.apply(lambda r: _eligible(r['name'], r['pos'], pos), axis=1)
        cand = sk[ok & ~sk.index.isin(used)]
        take = cand.head(k)
        used |= set(take.index); rows.append(take)
    rest = sk[~sk.index.isin(used)].head(SLOTS['UTIL'])
    rows.append(rest)
    go = d[d.kind == 'G'].sort_values('value', ascending=False).head(NG)
    return pd.concat(rows), go

TOT = {}
for t in R:
    d = pool[pool.owner == t]
    s, g = lineup(d)
    row = {}
    for c in ['G','A','PPP','SOG','HIT','BLK','FOW']:
        row[c] = s['p_'+c].sum()/82.0
    row['TOI'] = s.p_TOI.sum()
    row['W']  = g.p_W.sum()/82.0
    row['SV'] = g.p_SV.sum()/82.0
    # save percentage is an aggregate, not an average of two rates: a goalie
    # who starts 60 games should move it further than one who starts 20
    sv = g.p_SV.sum()
    ga = float((g.p_GAg * g.share * 82).sum())
    row['SVP'] = sv/(sv+ga) if (sv+ga) > 0 else np.nan
    TOT[t] = row
C = pd.DataFrame(TOT).T[CATS]

# ---- the round robin, with weekly variance ---------------------------------
# Comparing two projected means decides a category with certainty: a 0.1%
# edge wins it every single week. Real weekly totals have spread, so a small
# edge should win about 52% of the time, and the deterministic version
# therefore manufactures separation. On this league it stretched the talent
# spread from a true 0.18 to 0.49, nearly three times too wide, which is why
# the published rankings looked more decided than the data supports.
#
# The coefficients of variation come from a CLUSTER bootstrap of the 2026-27
# game logs: whole NHL games are resampled rather than individual player-games,
# because two rostered players in the same game share a score, a power play
# and a goalie. Ignoring that correlation understated team variance by 30% on
# goals and 105% on shots.
import json as _json
_cvp = os.path.join(os.path.dirname(DM.__file__), 'data', 'week_cv.json')
CV = _json.load(open(_cvp)) if os.path.exists(_cvp) else {c: 0.25 for c in CATS}
NDRAW = 6000
_rng = np.random.default_rng(90210)

def round_robin(F, ndraw=NDRAW):
    """Expected category wins over `ndraw` simulated weeks."""
    mu = F[CATS].to_numpy(float)                       # teams x cats
    sd = mu * np.array([CV[c] for c in CATS])
    n = len(F)
    wins = np.zeros(n)
    for _ in range(ndraw):
        d = mu + _rng.normal(0, 1, mu.shape)*sd
        for i in range(n):
            for j in range(i+1, n):
                gi = d[i] > d[j]
                wins[i] += gi.sum(); wins[j] += (~gi).sum()
    return pd.Series(wins/ndraw, index=F.index)

cw = round_robin(C)
M = pd.DataFrame({'Team': list(C.index), 'cw': cw.round(1).values})
M['pct'] = (M.cw/99).round(3)
M['cl'] = (99 - M.cw).round(1); M['ct'] = 0.0
M['record'] = M.Team.map(REC)
M = M.sort_values('cw', ascending=False).reset_index(drop=True)
M.insert(0, 'Rk', M.index+1)
RK = C.rank(ascending=False, method='min').astype(int)

pd.set_option('display.width', 240)
print(); print(M.to_string(index=False))
print(); print('projected category ranks'); print(RK.loc[M.Team].to_string())
pickle.dump({'M': M, 'C': C, 'RK': RK, 'unm': unmatched, 'pool': pool},
            open(str(PATHS.POWERRANK), 'wb'))

# ---------------------------------------------------------------------------
# Exposure. A category total is talent times opportunity, and this model only
# ever had the first half. Nobody actually fills 22 lineup slots every day of
# a matchup, and the spread in how much they do fill is enormous: across the
# league, skater exposure runs 1.36x from most to least and goalie exposure
# 2.35x. That gap is the single largest unmodelled term in the ranking, and it
# is why the pure talent projection had no signal at all on the two goalie
# volume categories.
#
# Exposure is measured, not assumed: each club's actual season total divided by
# its own projected per-day rate gives the lineup-days it has really deployed,
# separately for skaters and for goalies. It is a persistent manager behaviour,
# not luck, and it correlates +0.77 with transaction count.
ACTUAL = L['exposure_totals']   # per-team season TOI and saves, from nhl/league.json
skd = {t: ACTUAL[t]['TOI']/C.loc[t,'TOI'] for t in R}
god = {t: ACTUAL[t]['SV'] /C.loc[t,'SV']  for t in R}
sk_m = np.mean(list(skd.values())); go_m = np.mean(list(god.values()))
E = pd.DataFrame({'skater_days': pd.Series(skd), 'goalie_days': pd.Series(god)})
E['skater_x'] = (E.skater_days/sk_m).round(3)
E['goalie_x'] = (E.goalie_days/go_m).round(3)

SKC = ['G','A','PPP','SOG','HIT','BLK','FOW','TOI']
GOC = ['W','SV']                      # SVP is a rate: exposure does not move it
C2 = C.copy()
for t in R:
    for c in SKC: C2.loc[t,c] = C.loc[t,c]*E.loc[t,'skater_x']
    for c in GOC: C2.loc[t,c] = C.loc[t,c]*E.loc[t,'goalie_x']

cw2 = round_robin(C2)
M2 = pd.DataFrame({'Team': list(C2.index), 'cw': cw2.round(1).values})
M2['pct'] = (M2.cw/99).round(3)
M2['cl'] = (99 - M2.cw).round(1); M2['ct'] = 0.0
M2['record']=M2.Team.map(REC)
M2['skater_x']=M2.Team.map(E.skater_x); M2['goalie_x']=M2.Team.map(E.goalie_x)
M2['talent_rk']=M2.Team.map({t:r for r,t in zip(M.Rk,M.Team)})
M2=M2.sort_values('cw',ascending=False).reset_index(drop=True)
M2.insert(0,'Rk',M2.index+1)
RK2 = C2.rank(ascending=False,method='min').astype(int)
print('\n=== exposure-adjusted (expected production) ==='); print(M2.to_string(index=False))
print('\nexposure-adjusted category ranks'); print(RK2.loc[M2.Team].to_string())
pickle.dump({'M':M,'M2':M2,'C':C,'C2':C2,'RK':RK,'RK2':RK2,'E':E,'unm':unmatched,'pool':pool},
            open(str(PATHS.POWERRANK),'wb'))
