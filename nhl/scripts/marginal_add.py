"""What one free-agent skater is actually worth to a given team.

Value measures a player against replacement at his own position, league-wide.
It does not know that a roster already starts six defencemen it likes, or that
it is losing save percentage and not faceoffs. So "who should I add" is not
answered by the top of the free-agent list: it is answered by re-running the
round robin with the candidate in the lineup and seeing how many category wins
actually move.

For each candidate: add him to the team's pool, rebuild the best legal lineup
(he only helps if he cracks the starting 21), recompute the eleven category
totals, and re-run the round robin with the other nine teams held fixed.
Reports the change in expected category wins out of 99, at talent level and
with the team's measured exposure applied.

Two things this gets right that a value ranking does not:

  * Lineups are built on host-site eligibility (scripts/elig.py), not on
    MoneyPuck's single position. Run on MoneyPuck positions a roster can read a
    man short at a position it is not, and then every warm body there scores
    several category wins for filling a hole that does not exist.
  * --healthy drops the players on IR, which is the lineup the manager can
    actually ice today. The lineup builder only knows value, so a roster with
    four on IR otherwise looks stronger here than it can field.

Needs pr_new.py to have run (it writes the pool and the baseline totals).

    python3 -I scripts/marginal_add.py [team] [n_candidates] [--healthy]

team defaults to league.json's "me". Optional league.json keys:
"exposure": {team: skater_factor} and "injured": {team: [names]}.
"""
import pandas as pd, numpy as np, json, pickle, sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS
sys.path.insert(0, str(PATHS.ROOT))
import dynasty_model as DM  # noqa: F401  (kept for parity with pr_new's pool)

L = json.load(open(str(PATHS.LEAGUE)))
args = [a for a in sys.argv[1:] if not a.startswith('--')]
TEAM  = args[0] if args else L['me']
NCAND = int(args[1]) if len(args) > 1 else 30
HEALTHY = '--healthy' in sys.argv

D = pickle.load(open(str(PATHS.POWERRANK), 'rb'))
pool, C0 = D['pool'], D['C']
CATS = ['G', 'A', 'PPP', 'SOG', 'HIT', 'BLK', 'FOW', 'TOI', 'W', 'SV', 'SVP']
SKC  = ['G', 'A', 'PPP', 'SOG', 'HIT', 'BLK', 'FOW']
SLOTS = {'C': 3, 'L': 3, 'R': 3, 'D': 6, 'UTIL': 6}
NG = 2

CV = json.load(open(PATHS.DATA_D + 'week_cv.json'))
RNG = np.random.default_rng(90210)

_d = pd.read_csv(PATHS.OUT_D + 'dynasty_h2h_daily.csv')
pool = pool.copy()
pool['rank'] = pool.name.map(dict(zip(_d.name, _d['rank'])))

# host-site eligibility, where scripts/elig.py has recorded it
_R = json.load(open(str(PATHS.ROSTERS)))
_MAP = {'C': 'C', 'LW': 'L', 'RW': 'R', 'D': 'D', 'G': 'G'}
ELIG = {p: {_MAP[x] for x in es if x in _MAP}
        for _t, _pl in _R.get('E', {}).items() for p, es in _pl.items()}
if not ELIG:
    print('  NOTE: no host-site eligibility in rosters.json; falling back to '
          'MoneyPuck positions, which can invent lineup holes. Run '
          'scripts/elig.py first.')


def eligible(name, mp_pos, pos):
    e = ELIG.get(name)
    return (pos in e) if e is not None else (pos in str(mp_pos))


def lineup(d):
    sk = d[d.kind == 'S'].sort_values('value', ascending=False)
    used, rows = set(), []
    for pos, k in [('C', 3), ('L', 3), ('R', 3), ('D', 6)]:
        ok = sk.apply(lambda r: eligible(r['name'], r['pos'], pos), axis=1)
        take = sk[ok & ~sk.index.isin(used)].head(k)
        used |= set(take.index); rows.append(take)
    rows.append(sk[~sk.index.isin(used)].head(SLOTS['UTIL']))
    go = d[d.kind == 'G'].sort_values('value', ascending=False).head(NG)
    return pd.concat(rows), go


def totals(d):
    s, g = lineup(d)
    row = {c: s['p_' + c].sum() / 82.0 for c in SKC}
    row['TOI'] = s.p_TOI.sum()
    row['W']  = g.p_W.sum() / 82.0
    row['SV'] = g.p_SV.sum() / 82.0
    sv = g.p_SV.sum(); ga = float((g.p_GAg * g.share * 82).sum())
    row['SVP'] = sv / (sv + ga) if (sv + ga) > 0 else np.nan
    return row, s


def cat_wins(Cf, team, ndraw=6000):
    """Expected category wins for `team` against the other nine, held fixed."""
    mu = Cf[CATS].to_numpy(float)
    sd = mu * np.array([CV[c] for c in CATS])
    i = list(Cf.index).index(team)
    wins = np.zeros(len(CATS))
    for _ in range(ndraw):
        d = mu + RNG.normal(0, 1, mu.shape) * sd
        for j in range(len(Cf)):
            if j != i:
                wins += (d[i] > d[j])
    return pd.Series(wins / ndraw, index=CATS)


xf = float(L.get('exposure', {}).get(TEAM, 1.0))


def with_exposure(row):
    """Scale the volume categories; rates are unaffected by games played."""
    r = pd.Series(row)[CATS].copy()
    for c in SKC + ['TOI']:
        r[c] *= xf
    return r


mine = pool[pool.owner == TEAM]
if HEALTHY:
    out = L.get('injured', {}).get(TEAM, [])
    mine = mine[~mine.name.isin(out)]
    print(f'(excluding {len(out)} on IR: {", ".join(out) if out else "none listed"})')

base_row, base_s = totals(mine)
# The baseline MUST be this team's own row recomputed from the same pool the
# trials use. Comparing a trial against the stored pr_new row mixes two
# different rosters and every delta comes out nonsense.
C0 = C0.copy()
C0.loc[TEAM] = pd.Series(base_row)[CATS]
base_cw = cat_wins(C0, TEAM)

Cb = C0.copy(); Cb.loc[TEAM] = with_exposure(base_row)
base_cw_x = cat_wins(Cb, TEAM).sum()

starters = set(base_s.name)
print(f'=== {TEAM}: {len(mine)} rostered, {len(base_s)} skaters starting ===')
print(f'baseline expected category wins: {base_cw.sum():.1f} of 99 talent, '
      f'{base_cw_x:.1f} with exposure {xf}\n')
print('current starting skaters, weakest first (a new skater must beat one of these):')
print(base_s.nsmallest(6, 'value')[['name', 'pos', 'value']].round(2).to_string(index=False))

FA = pool[pool.owner.isna() & (pool.kind == 'S')].nlargest(NCAND, 'value')
rows = []
for _, cand in FA.iterrows():
    trial = pd.concat([mine, cand.to_frame().T])
    row, s = totals(trial)
    rk = int(cand['rank']) if pd.notna(cand['rank']) else -1
    if cand['name'] not in set(s.name):
        rows.append(dict(name=cand['name'], pos=cand.pos, age=round(cand.age, 1),
                         rk=rk, val=round(cand.value, 2), starts='no',
                         d_cw=0.0, d_cw_x=0.0, bench='', gains='does not crack the lineup'))
        continue
    Cf = C0.copy(); Cf.loc[TEAM] = pd.Series(row)[CATS]
    d = cat_wins(Cf, TEAM) - base_cw
    Cx = C0.copy(); Cx.loc[TEAM] = with_exposure(row)
    dx = cat_wins(Cx, TEAM).sum() - base_cw_x
    moved = d[d.abs() > 0.15].sort_values(ascending=False)
    dropped = list(starters - set(s.name))
    rows.append(dict(name=cand['name'], pos=cand.pos, age=round(cand.age, 1),
                     rk=rk, val=round(cand.value, 2), starts='YES',
                     d_cw=round(d.sum(), 2), d_cw_x=round(dx, 2),
                     bench=dropped[0] if dropped else '',
                     gains=' '.join(f'{c}{v:+.1f}' for c, v in moved.items())))

T = pd.DataFrame(rows).sort_values('d_cw_x', ascending=False)
pd.set_option('display.width', 260); pd.set_option('display.max_colwidth', 60)
print(f'\n=== marginal category wins added (of 99) ===')
print(T.to_string(index=False))
print('\nThese are small by construction: a settled starting 21 leaves the marginal '
      'skater worth well under one category win of 99. Compare against a goalie move '
      'on the same scale before spending a roster spot.')
