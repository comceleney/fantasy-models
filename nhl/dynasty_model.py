"""
Dynasty value model for fantasy hockey.
===========================================================================
Format-agnostic. Produces a projected per-82 stat line for every NHL player and
scores it under any league format as value over positional replacement. One
ranking: present value, meaning what the player is worth this season.

Inputs (all free from moneypuck.com/data.htm):
    skaters.csv              current season, by situation
    goalies.csv              current season, by situation
    shots_<year>.csv         current season, shot level
    shots_2007-<year-1>.csv  history, shot level  (career finishing talent)
    allPlayersLookup.csv     birth dates, handedness, height, weight
Optional:
    market_ranks.csv         name,rank  -- any public dynasty list

Usage:
    python3 -I dynasty_model.py --season 2026        # paths come from paths.py

Calibration constants in SECTION 1 were measured on 2,079,360 shots from the
2007-2025 seasons. Re-measure them with --calibrate when you add a season.
===========================================================================
"""
import argparse, os, re, unicodedata, warnings
import numpy as np, pandas as pd
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # python3 -I drops it
import paths as PATHS
warnings.filterwarnings('ignore')

# ===========================================================================
# SECTION 1 -- CALIBRATION
# Measured, not assumed. See --calibrate to reproduce.
# ===========================================================================
K_FINISH   = 550.0    # shots for a skater's finishing to be 50% signal   (r = 0.229 yoy)
# Goaltending, measured two ways. Within-season variance decomposition on
# 2.07M shots says 2,685 attempts to 50% signal. Season to season on 583 pairs
# of 700+ shot seasons, goals saved above expected repeats at only r = 0.144,
# which solves to ~11,900 shots. The second number is the one that matters for
# predicting next season, because it includes real talent drift, so the model
# uses it.
K_GOALIE   = 9000.0   # shots for save work to be 50% signal (between the two estimates)
# Rebound control was in this model as a second, more trusted goalie skill on
# the strength of its repeatability (r = 0.738). Repeatability is not value.
# Out of sample on 847 season pairs of 400+ shot seasons, rebound control
# predicts next season's save work at r = -0.110, and in a joint fit against
# the goalie's own prior save work its slope is -0.055. A thing that repeats
# but points the wrong way is a style marker, not a skill: a goalie who steers
# pucks to the corner instead of freezing them records fewer rebounds and
# saves no extra goals. The term is gone. Keeping it cost more than it paid:
# it carried sd 0.0086 of save percentage, three times the real talent signal.
#
# Faced shot quality (xSVP) and shots faced per game are team properties, not
# goalie skills, and both arrive from the season file completely unshrunk. In
# the live 17-game file their spread is WIDER than the spread of full seasons
# (xSVP 0.0121 vs 0.0087; shots/game 3.05 vs 2.73), which is proof that most
# of what the model was reading as defensive context was sampling noise.
# Both are estimated at the TEAM level, because both goalies on a club skate
# behind the same defence and the split between them is schedule noise. The
# constants are team games, measured on the 2026-27 game logs by predicting the
# rest of a club's season from its first N games: shots against per game holds
# at r = 0.25 to 0.30 and faced quality at r = 0.24 to 0.35, which solve to the
# values below. They are low on purpose. Seventeen games of defensive context
# is mostly noise, and the first version of this model read all of it as signal.
K_XSVP_TEAM = 22.0    # team games for faced shot quality to be 50% signal
K_SAG_TEAM  = 24.0    # team games for shots faced per game to be 50% signal
LEAGUE_XSVP = 0.8900  # league mean faced shot quality
LEAGUE_SAG  = 27.88   # league mean shots faced per game
K_TEAM_GF    = 63.0   # team games for goals-for-per-game to be 50% signal (r = 0.566)
K_ASSIST   = 12.0     # on-ice team goals for assist share to be 50% signal
K_RATE     = 250.0    # minutes for a per-60 rate stat (hits, blocks) to be 50% signal
# Start share. The old value, 6 team games, was calibrated against the wrong
# target. Six games is about right for predicting the REST of this season
# (fitted K = 3 to 6 on the 2026-27 game logs), but the model does not want
# that. It projects a per-82 rate, so it needs the goalie's ROLE, and role is
# the quantity that survives an injury. On 1,064 season pairs the best
# predictor of next season's start share is 0.55*this season + 0.10*career +
# 0.35*league, which at a full 82-game sample solves to K = 67. At K = 6 a
# backup who has started twelve games because the starter is hurt was being
# projected as a 54-start goalie for the rest of his career.
#
# The weights are nested rather than fixed, because a fixed split breaks at
# small samples. At 17 team games the flat prior would swallow two thirds of
# the weight and every goalie in the league would project between 32 and 43
# starts, which erases the difference between a workhorse and a timeshare. So
# this season, the career record and the league prior each carry an evidence
# count, and the weights fall out of their ratio. The career count is steeply
# discounted (CAREER_DISCOUNT) so that the three weights reproduce the fitted
# 0.55 / 0.10 / 0.35 split at a full 82-game sample.
K_START    = 40.0     # team games of league prior; grid-fitted jointly with CAREER_DISCOUNT
CAREER_DISCOUNT = 0.06  # one career game is worth 0.06 games of this season's evidence
LEAGUE_START   = 0.42 # league mean start share among goalies who clear min_sa
A2_WEIGHT  = 0.50     # a secondary assist carries half the signal of a primary one
CAREER_HL  = 4.0      # half-life in seasons for weighting career history
LEAGUE_AR  = 0.427    # league assists per teammate goal scored while on ice

# Aging curves. Multiplier on peak talent at a given exact age.
# Forwards peak 24-26, defensemen 25-28, goalies 27-30.
CURVES = {
 'F': {18:.70,19:.79,20:.87,21:.93,22:.97,23:.99,24:1.0,25:1.0,26:1.0,27:.99,28:.97,
       29:.95,30:.92,31:.88,32:.84,33:.79,34:.73,35:.66,36:.59,37:.52,38:.45,39:.38,40:.31,41:.25,42:.19,43:.13,44:.06,45:.0},
 'D': {18:.62,19:.72,20:.80,21:.87,22:.92,23:.96,24:.98,25:1.0,26:1.0,27:1.0,28:1.0,
       29:.98,30:.96,31:.93,32:.90,33:.86,34:.81,35:.76,36:.70,37:.63,38:.56,39:.49,40:.42,41:.34,42:.26,43:.17,44:.08,45:.0},
 'G': {20:.70,21:.78,22:.84,23:.89,24:.93,25:.96,26:.98,27:1.0,28:1.0,29:1.0,30:1.0,
       31:.98,32:.96,33:.93,34:.90,35:.86,36:.81,37:.75,38:.68,39:.61,40:.54,41:.45,42:.35,43:.24,44:.12,45:.0},
}
_CV = {k: (np.array(sorted(v)), np.array([v[a] for a in sorted(v)])) for k, v in CURVES.items()}

# Category-specific curves fitted by the delta method on 9,431 consecutive-season
# pairs, loaded from data/curves_fitted.json when present; the assumed curves
# above are the fallback. They are used by the production prior to scale a past
# season to what it implies about the player at his current age. Nothing is
# projected forward -- the ranking is present value only.
CURVE_END = 44          # every curve reaches zero here; nobody plays past it
_FITTED, _AVAIL = {}, {}
def load_fitted(path):
    global _FITTED, _AVAIL
    if not os.path.exists(path): return False
    import json
    d = json.load(open(path))
    for k, v in d.get('curves', {}).items():
        cat, grp = k.split('|')
        ages = np.array(sorted(int(a) for a in v))
        vals = np.array([v[str(a)] for a in ages])
        # The delta method only observes ages with enough players, so the fitted
        # curve stops around 38. np.interp CLIPS past its last point, which would
        # hold a 38-year-old's value flat forever and put a 37-year-old fifth on
        # a rebuild board. Continue the observed decline to zero at CURVE_END.
        if ages[-1] < CURVE_END:
            k2 = max(2, min(5, len(ages)-1))
            span = ages[-1] - ages[-1-k2]
            ratio = (vals[-1] / max(vals[-1-k2], 1e-6)) ** (1.0/max(span,1))  # per-year factor
            ratio = min(ratio, 0.97)                                          # never flat
            ext_a, ext_v, a, val = [], [], ages[-1], vals[-1]
            while a < CURVE_END:
                a += 1; val *= ratio
                ext_a.append(a); ext_v.append(val)
            ext_a.append(CURVE_END + 1); ext_v.append(0.0)
            ages = np.concatenate([ages, np.array(ext_a)])
            vals = np.concatenate([vals, np.array(ext_v)])
        vals = np.maximum(vals, 0.0)
        _FITTED[(cat, grp)] = (ages, vals)
    for tier, v in d.get('avail', {}).items():
        ages = np.array(sorted(int(a) for a in v))
        vals = np.array([v[str(a)] for a in ages])
        if ages[-1] < CURVE_END:
            ext_a = list(range(int(ages[-1])+1, CURVE_END+2))
            last = vals[-1]
            ext_v = [max(last * (0.78 ** i), 0.0) for i in range(1, len(ext_a)+1)]
            ext_v[-1] = 0.0
            ages = np.concatenate([ages, np.array(ext_a)])
            vals = np.concatenate([vals, np.array(ext_v)])
        _AVAIL[tier] = (ages, vals)
    return True

def _interp(xy, age):
    x, y = xy
    return float(np.interp(np.clip(age, x[0], x[-1]), x, y))

def curve(group, age, cat=None):
    """Multiplier on peak for a given age. Falls back from the fitted
    category-and-position curve, to the fitted position curve for assists, to
    the assumed curve."""
    if cat is not None:
        xy = _FITTED.get((cat, group)) or _FITTED.get((cat, 'F'))
        if xy is not None: return _interp(xy, age)
    xy = _FITTED.get(('A', group))
    if xy is not None: return _interp(xy, age)
    x, y = _CV[group]
    return float(np.interp(np.clip(age, x[0], x[-1]), x, y))

# ===========================================================================
# SECTION 2 -- LEAGUE FORMATS
# A format is a weight on each projected category. Add your own.
# Goalie weight scales the whole goalie pool against the skater pool.
# ===========================================================================
FORMATS = {
 'points': {   # most common dynasty format: goals and assists only
   'skater': {'G':1.0,'A':1.0},
   'goalie': {'W':1.0,'SVP':1.0},
   'goalie_scale':0.35, 'starters':{'F':9,'D':4,'G':2}},
 'points_peripherals': {   # "banger" leagues
   'skater': {'G':1.0,'A':1.0,'PPP':0.5,'SOG':0.3,'HIT':0.3,'BLK':0.3},
   'goalie': {'W':1.0,'SV':0.5,'SVP':1.0},
   'goalie_scale':0.40, 'starters':{'F':9,'D':4,'G':2}},
 'categories_standard': {  # Yahoo default roto: G A PPP SOG HIT BLK / W GAA SV%
   'skater': {'G':1.0,'A':1.0,'PPP':1.0,'SOG':1.0,'HIT':1.0,'BLK':1.0},
   'goalie': {'W':1.0,'GAA':1.0,'SVP':1.0},
   'goalie_scale':0.45, 'starters':{'F':9,'D':4,'G':2}},
 'delve': {                # Delve Hockey: 10 teams, H2H most cats, daily lineups.
                           # 23 starters: 3C/3LW/3RW/6D/6UTIL/2G, 9 bench, 5 IR.
                           # The six D slots matter: at five, replacement level
                           # on defence was set 14 players too shallow and every
                           # defenceman scored against too strong a baseline.
   'skater': {'G':1.0,'A':1.0,'PPP':1.0,'SOG':1.0,'HIT':1.0,'BLK':1.0,'FOW':1.0,'TOI':1.0},
   'goalie': {'W':1.0,'SV':1.0,'SVP':1.0},
   'goalie_scale':0.42, 'starters':{'F':15,'D':6,'G':2}},
 'categories_deep': {      # 11-cat most-categories with ice time and faceoffs
   'skater': {'G':1.0,'A':1.0,'PPP':1.0,'SOG':1.0,'HIT':1.0,'BLK':1.0,'FOW':1.0,'TOI':1.0},
   'goalie': {'W':1.0,'SV':1.0,'SVP':1.0},
   'goalie_scale':0.42, 'starters':{'F':12,'D':5,'G':2}},
}
# Surplus cap. In a most-categories format you are paid nothing for winning a
# category by more than a little, so cap the z-score. Set to None for points
# leagues, where every extra point counts.
# A cap belongs to head-to-head most-categories scoring, where winning a
# category by 40 assists pays exactly what winning it by one pays. In roto and
# points leagues surplus is real standings points, so there is no cap.
SURPLUS_CAP = {'points': None, 'points_peripherals': None,
               'categories_standard': None, 'categories_deep': 2.0, 'delve': 2.0}

# Horizon settings. The same model, three readers.
# The published ranking is present value only: what a player is worth this
# season under the chosen format. The aging curves are still load-bearing --
# the multi-season production prior uses them to scale a player's age-25 season
# to what it implies about him now -- but nothing is projected forward.
MARKET_WEIGHT = 0.0

# ===========================================================================
# SECTION 3 -- HELPERS
# ===========================================================================
def nkey(x):
    x = unicodedata.normalize('NFKD', str(x)).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z]', '', x.lower())
def dkey(k): return re.sub(r'[aeiou]', '', k)

def build_index(names):
    """Name lookup tolerant of dropped diacritics (MoneyPuck writes Sttzle for Stützle)."""
    idx = {}
    for i, n in enumerate(names):
        idx.setdefault(nkey(n), i); idx.setdefault(dkey(nkey(n)), i)
    return idx
def lookup(idx, name):
    k = nkey(name)
    return idx.get(k, idx.get(dkey(k)))

def shrink(observed_total, n, k, prior=0.0):
    """Regress a counting-stat rate toward a prior. Returns the rate."""
    n = np.asarray(n, dtype=float)
    return (np.asarray(observed_total, dtype=float) + prior * k) / (n + k)

def zscore(series, baseline, cap=None):
    mu, sd = baseline.mean(), baseline.std()
    if sd == 0 or np.isnan(sd): return pd.Series(0.0, index=series.index)
    z = (series - mu) / sd
    return z.clip(upper=cap) if cap is not None else z

# ===========================================================================
# SECTION 4 -- CAREER TALENT FROM SHOT HISTORY
# ===========================================================================
def career_tables(hist_csv, current_season, chunksize=400_000):
    """Recency-weighted career finishing (skaters) and save work (goalies)."""
    sk_cols = ['season','shooterPlayerId','goal','xGoal','shotOnEmptyNet']
    go_cols = ['season','goalieIdForShot','goal','xGoal','shotOnEmptyNet']
    sk, go = [], []
    for ch in pd.read_csv(hist_csv, usecols=sorted(set(sk_cols+go_cols)),
                          chunksize=chunksize, low_memory=False):
        ch = ch[ch.shotOnEmptyNet == 0]
        sk.append(ch[ch.shooterPlayerId.notna()].groupby(['shooterPlayerId','season'])
                    .agg(SH=('goal','size'), G=('goal','sum'), xG=('xGoal','sum')).reset_index())
        g = ch[ch.goalieIdForShot.notna()]
        go.append(g.groupby(['goalieIdForShot','season'])
                   .agg(FA=('goal','size'), GA=('goal','sum'), xGA=('xGoal','sum')).reset_index())
    S = pd.concat(sk).groupby(['shooterPlayerId','season'], as_index=False).sum(numeric_only=True)
    G = pd.concat(go).groupby(['goalieIdForShot','season'], as_index=False).sum(numeric_only=True)
    S['w'] = 0.5 ** ((current_season - 1 - S.season) / CAREER_HL)
    G['w'] = 0.5 ** ((current_season - 1 - G.season) / CAREER_HL)
    CS = S.assign(wSH=S.SH*S.w, wFOE=(S.G-S.xG)*S.w).groupby('shooterPlayerId', as_index=False)\
          .agg(cSH=('wSH','sum'), cFOE=('wFOE','sum'), seasons=('season','nunique'))
    CG = G.assign(wFA=G.FA*G.w, wGSAx=(G.xGA-G.GA)*G.w).groupby('goalieIdForShot', as_index=False)\
          .agg(cFA=('wFA','sum'), cGSAx=('wGSAx','sum'), seasons=('season','nunique'))
    return CS.rename(columns={'shooterPlayerId':'pid'}), CG.rename(columns={'goalieIdForShot':'pid'})

def current_from_season_files(skaters_csv, goalies_csv):
    """Current-season shot aggregates taken straight from the season files.
    MoneyPuck's shot-level export lags the skater and goalie exports, and the
    shot file is not needed for anything the model computes: unblocked attempts,
    goals, expected goals and goals saved above expected are all in the season
    files already. This keeps a weekly refresh to three downloads."""
    s = pd.read_csv(skaters_csv, low_memory=False)
    A = s[s.situation == 'all']
    sk = pd.DataFrame({
        'pid': A.playerId,
        'SH':  A.I_F_shotsOnGoal + A.I_F_missedShots,
        'G':   A.I_F_goals,
        'xG':  A.I_F_xGoals,
    })
    sk['FOE']  = sk.G - sk.xG
    sk['xGsh'] = sk.xG / sk.SH.replace(0, np.nan)
    g = pd.read_csv(goalies_csv, low_memory=False)
    G = g[g.situation == 'all']
    go = pd.DataFrame({'pid': G.playerId, 'FA': G.unblocked_shot_attempts,
                       'GA': G.goals, 'xGA': G.xGoals})
    go['GSAx'] = go.xGA - go.GA
    return sk, go

def games_in(skaters_csv):
    """Median games played across the 32 clubs. The maximum is the wrong
    yardstick: schedules are uneven, so one club being four games ahead would
    make a complete shot file look two games short."""
    s = pd.read_csv(skaters_csv, usecols=['situation','team','games_played'], low_memory=False)
    a = s[s.situation == 'all']
    return float(a.groupby('team').games_played.max().median())

def current_shots(shots_csv):
    S = pd.read_csv(shots_csv, low_memory=False)
    S = S[S.shotOnEmptyNet == 0]
    sk = S[S.shooterPlayerId.notna()].groupby('shooterPlayerId', as_index=False).agg(
        SH=('goal','size'), G=('goal','sum'), xG=('xGoal','sum'),
        xGsh=('xGoal','mean'), dist=('arenaAdjustedShotDistance','median'))
    sk['FOE'] = sk.G - sk.xG
    go = S[S.goalieIdForShot.notna()].groupby('goalieIdForShot', as_index=False).agg(
        FA=('goal','size'), GA=('goal','sum'), xGA=('xGoal','sum'))
    go['GSAx'] = go.xGA - go.GA
    return sk.rename(columns={'shooterPlayerId':'pid'}), go.rename(columns={'goalieIdForShot':'pid'})

# ===========================================================================
# SECTION 4b -- AGES
# Three sources, in order of trust. Every row records which one it used, and
# nothing is ever silently imputed from a pool median: a 19-year-old rookie
# given the pool's median age is the single most damaging error this model can
# make, because every downstream number runs through the aging curve.
# ===========================================================================
def first_nhl_season(hist_csv, cur_shots_csv, chunksize=600_000, fallback_hists=()):
    """Earliest season each playerId appears in the shot data, shooters and goalies.

    Shot-level files resolve a debut to the exact game, which is why they are
    preferred. When the multi-season shot archive is not on disk, the
    season-level history frames give the same answer at season resolution,
    which is all a debut estimate ever uses.
    """
    first = {}
    def stamp(df):
        for col in ('shooterPlayerId', 'goalieIdForShot'):
            if col not in df: continue
            g = df.groupby(col).season.min()
            for pid, s in g.items():
                if pd.notna(pid):
                    pid = int(pid); first[pid] = min(first.get(pid, 9_999), int(s))
    if hist_csv and os.path.exists(hist_csv):
        for ch in pd.read_csv(hist_csv, usecols=['season','shooterPlayerId','goalieIdForShot'],
                              chunksize=chunksize, low_memory=False):
            stamp(ch)
    if cur_shots_csv and os.path.exists(cur_shots_csv):
        cur = pd.read_csv(cur_shots_csv, usecols=['season','shooterPlayerId','goalieIdForShot'],
                          low_memory=False)
        stamp(cur)
    for h in fallback_hists:
        if h is None or not len(h): continue
        for pid, s in h.groupby('pid').season.min().items():
            pid = int(pid); first[pid] = min(first.get(pid, 9_999), int(s))
    return first

def career_tables_from_history(shist, ghist, current_season, half_life=CAREER_HL):
    """The same two career tables, built from the season-level history frames.

    The stand-in for the multi-season shot archive when it is not on disk. It
    loses within-season shot placement, so a player's shot quality comes from
    each season's expected-goal total rather than from the individual attempts,
    and empty-net goals are no longer filtered out because a season file does
    not flag them. What the model actually reads off these tables, though, is
    recency-weighted attempts and recency-weighted goals above expected, and
    both survive the aggregation: a sum of per-season sums is the same number
    either way. The empty-net leak is the one real cost, and it inflates career
    finishing by roughly the league's empty-net rate, about 1.5% of goals.
    """
    CS = CG = None
    if shist is not None and len(shist):
        h = shist[shist.season < current_season].copy()
        h['w']  = 0.5 ** ((current_season - 1 - h.season) / half_life)
        h['SH'] = h.SH.fillna(0.0)
        CS = (h.assign(wSH=h.SH*h.w, wFOE=(h.G - h.xG)*h.w)
                .groupby('pid', as_index=False)
                .agg(cSH=('wSH','sum'), cFOE=('wFOE','sum'), seasons=('season','nunique')))
    if ghist is not None and len(ghist):
        g = ghist[ghist.season < current_season].copy()
        g['w']  = 0.5 ** ((current_season - 1 - g.season) / half_life)
        g['FA'] = g.FA.fillna(g.SA)
        CG = (g.assign(wFA=g.FA*g.w, wGSAx=(g.xGA - g.GA)*g.w)
                .groupby('pid', as_index=False)
                .agg(cFA=('wFA','sum'), cGSAx=('wGSAx','sum'), seasons=('season','nunique')))
    return CS, CG

EXTERNAL_AGE_MID = 0.5   # an integer age is a truncation: add half a year

def resolve_ages(bio, manual, first_season, season, ref_month='02-01', external=None):
    """Return {playerId: (exact_age, source)}.
       lookup   -- a real birth date in allPlayersLookup.csv
       manual   -- a verified date in data/manual_ages.csv, which wins over lookup
       external -- an integer age from an outside table, used only where no
                   birth date exists at all. Integer ages are truncations, so
                   the midpoint of the year is the best point estimate: checked
                   against 734 players who have both a real birth date and an
                   outside integer age, the difference is Uniform[0,1) with
                   mean 0.530 and sd 0.301, against the 0.500 and 0.289 a clean
                   truncation predicts. That puts the age within about four
                   months, which is far inside the resolution of any aging
                   curve and vastly better than the debut estimate it replaces.
       debut    -- estimated from first NHL season + the measured median debut
                   age. The last resort, and the one that put an 18-year-old at
                   23.05 before an outside age was available.
    """
    ref = pd.Timestamp(f'{season+1}-{ref_month}')
    bd = {}
    for pid, d in zip(bio.playerId, pd.to_datetime(bio.birthDate, errors='coerce')):
        if pd.notna(d): bd[int(pid)] = (d, 'lookup')
    if manual is not None:
        for pid, d in zip(manual.playerId, pd.to_datetime(manual.birthDate, errors='coerce')):
            if pd.notna(d): bd[int(pid)] = (d, 'manual')
    # measure the median debut age on players we actually know
    debut = [((ref - d).days/365.2425) - (season - first_season[p])
             for p, (d, _) in bd.items() if p in first_season]
    median_debut = float(np.median(debut)) if debut else 22.5
    ages = {}
    for pid, (d, src) in bd.items():
        ages[pid] = ((ref - d).days/365.2425, src)
    if external is not None:
        for pid, ai in zip(external.playerId, external.age_int):
            pid = int(pid)
            if pid not in ages and pd.notna(ai):
                ages[pid] = (float(ai) + EXTERNAL_AGE_MID, 'external-age')
    for pid, fs in first_season.items():
        if pid not in ages:
            ages[pid] = (median_debut + (season - fs), 'debut-estimate')
    ages['_default'] = (median_debut, 'debut-estimate')
    return ages, median_debut

def attach_ages(df, ages):
    """A player absent from both the lookup and the shot history is, by
    definition, debuting: give him the measured median debut age rather than
    leaving the age missing and letting it propagate as NaN."""
    dflt = ages.get('_default', (23.0, 'debut-estimate'))
    a, s = [], []
    for p in df.pid:
        v = ages.get(int(p), dflt) if pd.notna(p) else dflt
        a.append(v[0]); s.append(v[1])
    return pd.Series(a, index=df.index), pd.Series(s, index=df.index)

# ===========================================================================
# SECTION 4c -- MULTI-SEASON PRODUCTION PRIOR
# Measured on 7,677 consecutive-season pairs, 2008-2026, 40+ games in both
# seasons. r is the year-over-year correlation of the per-82 rate; K is the
# games at which the current season is 50% of the signal, from 82*(1-r)/r.
# These are lower bounds on within-season reliability, because a player's real
# talent also moves between seasons. The ordering is the finding: the
# peripheral categories are the most predictable things in the sport and goals
# are among the least.
# ===========================================================================
# Year-over-year repeatability of each per-82 rate, 7,677 consecutive-season
# pairs, 2008-2026. These describe the data; they are NOT the blend weights.
STABILITY = {'FOW':0.943,'BLK':0.914,'xG':0.909,'xGsh':0.895,'TOI':0.890,'PPTOI':0.888,
             'HIT':0.884,'SH':0.884,'SOG':0.877,'P':0.839,'PKTOI':0.813,'onxG':0.811,
             'PIM':0.803,'G':0.796,'PPP':0.788,'A':0.785,'A1':0.736,'TK':0.716,
             'A2':0.639,'A_share':0.627,'SHP':0.322}

# The blend weights are fitted out of sample, not derived from the table above.
# Deriving K from r solves for the reliability of ONE observation; the actual
# question is the relative precision of this season against a prior that already
# pools five of them, and the prior is far more precise than that derivation
# assumed. Grid-searched on 12 held-out seasons (2015-2026), minimising RMSE of
# next-season per-82 rate. K is in games; HL is the prior's half-life in seasons.
BLEND = {   # category: (K games, prior half-life)
    # Two calibrations, both out of sample. The cross-season grid search on 12
    # held-out seasons answers "predict next season"; the within-season split on
    # 2026-27 game logs (8,855 player-games, first N games predicting the rest)
    # answers "predict the rest of THIS season", which is what a present-value
    # ranking is for. Where they disagree the within-season fit governs.
    #
    # They disagree hardest on the role-driven categories, and the reason is
    # structural: this season's sample reveals a player's CURRENT role in a
    # handful of games, while a multi-season prior carries a stale one. Faceoffs
    # and ice time need almost no shrinkage; the cross-season constants were
    # costing 13-15% of RMSE on those two.
    'TOI':  (  1.5, 2.0),   # cross-season said 12
    'FOW':  (  3.0, 2.0),   # cross-season said 23
    'HIT':  ( 13.5, 8.0),   # cross-season said 37
    'SOG':  ( 30.0, 2.0),
    'A':    ( 45.5, 2.0),   'A1': (45.5, 2.0),   'A2': (60.0, 2.0),
    'PPP':  ( 46.0, 2.0),
    'G':    ( 99.0, 2.0),   # cross-season said 56; scoring needs MORE shrinkage
    'BLK':  (148.0, 4.0),   # cross-season said 46; career rate beats this season
    'SH':   ( 30.0, 2.0),   'xGsh': (30.0, 2.0),
    'PIM':  ( 40.0, 4.0),   'TK':   (50.0, 2.0),
    'PPTOI':(  3.0, 2.0),   'PKTOI':( 6.0, 2.0),   'SHP': (90.0, 4.0),
}
def K_of(cat):  return BLEND.get(cat, (40.0, 4.0))[0]
def HL_of(cat): return BLEND.get(cat, (40.0, 4.0))[1]

PRIOR_SEASONS = 6       # how far back the production prior looks
PRIOR_MIN_GP  = 10      # a prior season needs this many games to count

PRIOR_RATES = ['G','A1','A2','PPP','SHP','SOG','SH','HIT','BLK','FOW','PIM','TK']   # per 82
PRIOR_PER_GAME = ['TOI','PPTOI','PKTOI']                                            # per game
PRIOR_OTHER = ['xGsh','A_share']                                                    # ratios

def load_history(*paths):
    """First existing per-season history table among `paths`, else None."""
    for path in paths:
        if path and os.path.exists(path):
            return pd.read_pickle(path) if path.endswith('.pkl') else pd.read_csv(path, low_memory=False)
    return None

def production_prior(H, ages, season, group_of):
    """Recency-weighted, age-adjusted career rate for every category.
    Each past season is scaled by curve(age_now)/curve(age_then), so a 30-year-old
    is given credit for his age-25 season at what that season implies about him now,
    not at face value."""
    H = H[(H.season >= season - PRIOR_SEASONS) & (H.season < season) & (H.GP >= PRIOR_MIN_GP)].copy()
    if H.empty: return {}
    for c in PRIOR_RATES:  H['r_'+c] = H[c] / H.GP * 82
    H['r_TOI']   = H.TOI   / H.GP
    H['r_PPTOI'] = H.PPTOI / H.GP
    H['r_PKTOI'] = H.PKTOI / H.GP
    H['r_xGsh']  = H.xG / H.SH.replace(0, np.nan)
    H['r_A_share'] = H.A / (H.onG - H.G).clip(lower=1)
    keys = ['r_'+c for c in PRIOR_RATES + PRIOR_PER_GAME + PRIOR_OTHER]
    out = {}
    for pid, d in H.groupby('pid'):
        pid = int(pid)
        a_now, _ = ages.get(pid, (np.nan, None))
        if np.isnan(a_now): continue
        g = group_of.get(pid, 'F')
        rec = {}
        for k in keys:
            cat = k[2:]
            v = d[k].values.astype(float)
            m = ~np.isnan(v)
            if not m.any(): continue
            # each category carries its own fitted curve and its own half-life
            hl = HL_of(cat)
            w = (0.5 ** ((season - 1 - d.season.values) / hl))
            if cat in ('xGsh','A_share'):
                sc = np.ones(len(v))
            else:
                c_now = max(curve(g, a_now, cat), 0.05)
                sc = np.array([c_now / max(curve(g, a_now - (season - s), cat), 0.05)
                               for s in d.season.values])
            rec[k] = float((v[m]*w[m]*sc[m]).sum() / w[m].sum())
        rec['_gp'] = float(d.GP.sum()); rec['_n'] = int(len(d))
        out[pid] = rec
    return out

def blend(now, prior_vals, gp, cat):
    """Weight the current season by gp/(gp+K), K fitted out of sample per
    category. With no prior for a player, fall back to the current season."""
    K = K_of(cat) if isinstance(cat, str) else float(cat)
    w = gp / (gp + K)
    pv = np.asarray(prior_vals, dtype=float)
    nn = np.asarray(now, dtype=float)
    return np.where(np.isnan(pv), nn, w*nn + (1-w)*pv)

# ===========================================================================
# SECTION 5 -- PROJECTED STAT LINES
# ===========================================================================
def project_skaters(skaters_csv, cur_sk, car_sk, bio, ages, prior=None, min_toi=45, min_gp=4):
    s = pd.read_csv(skaters_csv, low_memory=False)
    A  = s[s.situation == 'all'].copy()
    PP = s[s.situation == '5on4'].set_index('playerId')
    PK = s[s.situation == '4on5'].set_index('playerId')
    E5 = s[s.situation == '5on5'].set_index('playerId')
    A['TOI'] = A.icetime / 60
    A = A[(A.TOI >= min_toi) & (A.games_played >= min_gp)].copy()
    P = pd.DataFrame({
        'pid':A.playerId,'name':A.name,'team':A.team,'pos':A.position,'GP':A.games_played,'TOI':A.TOI,
        'G':A.I_F_goals,'xG':A.I_F_xGoals,'A1':A.I_F_primaryAssists,'A2':A.I_F_secondaryAssists,
        'SOG':A.I_F_shotsOnGoal,'HIT':A.I_F_hits,'BLK':A.shotsBlockedByPlayer,
        'FOW':A.I_F_faceOffsWon,'PIM':A.I_F_penalityMinutes,'TK':A.I_F_takeaways,
        'onG':A.OnIce_F_goals,'onxG':A.OnIce_F_xGoals,
    }).reset_index(drop=True)
    P['A'] = P.A1 + P.A2
    for col, src in [('PPP','I_F_points'),('PPonG','OnIce_F_goals'),('PPonxG','OnIce_F_xGoals'),('PPTOI','icetime')]:
        P[col] = P.pid.map(PP[src]).fillna(0)
    P['PPTOI'] /= 60
    P['PKTOI'] = P.pid.map(PK['icetime']).fillna(0) / 60
    P['SHP']   = P.pid.map(PK['I_F_points']).fillna(0)
    P['e_xGF'] = P.pid.map(E5['OnIce_F_xGoals']); P['e_xGA'] = P.pid.map(E5['OnIce_A_xGoals'])
    P['xGF5']  = P.e_xGF / (P.e_xGF + P.e_xGA) * 100
    tm = P.groupby('team').apply(lambda d: d.e_xGF.sum()/(d.e_xGF.sum()+d.e_xGA.sum())*100)
    P['relxG'] = P.xGF5 - P.team.map(tm)

    # --- finishing: shot quality + career-informed talent -------------------
    C = car_sk.set_index('pid'); U = cur_sk.set_index('pid')
    P['cSH']  = P.pid.map(C.cSH).fillna(0.0)
    P['cFOE'] = P.pid.map(C.cFOE).fillna(0.0)
    P['SH']   = P.pid.map(U.SH)
    P['FOE']  = P.pid.map(U.FOE)
    P['xGsh'] = P.pid.map(U.xGsh)
    # authoritative fallback: unblocked attempts straight from the skaters file
    unblocked = A.I_F_shotsOnGoal + A.I_F_missedShots
    P['SH']   = P.SH.fillna(pd.Series(unblocked.values, index=P.index))
    P['FOE']  = P.FOE.fillna(P.G - P.xG)
    pool_sh, pool_foe = P.cSH + P.SH, P.cFOE + P.FOE
    P['finish'] = np.where(pool_sh > 0, (pool_foe/pool_sh) * (pool_sh/(pool_sh+K_FINISH)), 0.0)
    pv = lambda key: np.array([prior.get(int(p), {}).get(key, np.nan) if pd.notna(p) else np.nan
                               for p in P.pid]) if prior else np.full(len(P), np.nan)
    gp = P.GP.values
    P['sh82'] = blend(P.SH/P.GP*82, pv('r_SH'), gp, 'SH')
    P['qual'] = blend((P.xG/P.SH.replace(0, np.nan)).fillna(0.05), pv('r_xGsh'), gp, 'xGsh')
    P['p_G']  = P.sh82 * (P.qual + P.finish)

    # --- assists: primary and secondary weighted apart ----------------------
    tgA = (P.onG - P.G).clip(lower=0); tgX = (P.onxG - P.xG).clip(lower=0)
    wq  = P.A1 + A2_WEIGHT * P.A2
    wq *= P.A.sum() / max(wq.sum(), 1e-9)                     # rescale to league assist totals
    obs = np.where(tgA > 0, wq/tgA.replace(0, np.nan), LEAGUE_AR)
    obs = pd.Series(obs, index=P.index).fillna(LEAGUE_AR).clip(0, 1.0)
    share = (obs*tgA + LEAGUE_AR*K_ASSIST) / (tgA + K_ASSIST)
    a_now = (share * (0.25*tgA + 0.75*tgX)) / P.GP * 82          # luck-stripped, this season
    # primary and secondary assists carry different signal, so prior them apart
    a1_now = P.A1/P.GP*82; a2_now = P.A2/P.GP*82
    split  = (a1_now / (a1_now + a2_now).replace(0, np.nan)).fillna(0.55)
    a1_b = blend(a_now*split,     pv('r_A1'), gp, 'A1')
    a2_b = blend(a_now*(1-split), pv('r_A2'), gp, 'A2')
    P['p_A'] = a1_b + a2_b

    # --- power play ---------------------------------------------------------
    ppshare = pd.Series(np.where(P.PPonG > 0, P.PPP/P.PPonG.replace(0, np.nan), 0.55),
                        index=P.index).fillna(0.55).clip(0, 1.3)
    ppshare = (ppshare*P.PPonG + 0.55*6.0) / (P.PPonG + 6.0)
    ppp_now = (ppshare * (0.25*P.PPonG + 0.75*P.PPonxG)) / P.GP * 82
    P['p_PPP'] = blend(ppp_now, pv('r_PPP'), gp, 'PPP')
    P['p_SHP'] = blend(P.SHP/P.GP*82, pv('r_SHP'), gp, 'SHP')

    # --- sticky rate stats, lightly regressed to positional mean ------------
    for cat in ['SOG','HIT','BLK','FOW','PIM','TK']:
        # SOG is blended once, from its own observed rate. Deriving it from the
        # already-blended attempt rate and then blending again shrank it twice,
        # leaving an effective weight of 0.25 where 0.49 was intended.
        P['p_'+cat] = blend(P[cat] / P.GP * 82, pv('r_'+cat), gp, cat)
    P['p_TOI']   = blend(P.TOI/P.GP,   pv('r_TOI'),   gp, 'TOI')
    P['p_PPTOI'] = blend(P.PPTOI/P.GP, pv('r_PPTOI'), gp, 'PPTOI')
    P['p_P']     = P.p_G + P.p_A
    P['group'] = np.where(P.pos.fillna('F') == 'D', 'D', 'F')
    # honest per-category coverage flag instead of one derived from shot volume
    P['prior_cats'] = [sum(1 for k in ('r_G','r_A1','r_SOG','r_HIT','r_BLK','r_FOW','r_TOI')
                           if prior and not np.isnan(prior.get(int(p), {}).get(k, np.nan)))
                       if pd.notna(p) else 0 for p in P.pid]
    P['no_prior'] = P.prior_cats == 0

    B = bio.set_index('playerId')          # exact join: names collide, ids do not
    for col, dst in [('shootsCatches','hand'),('heightIn','ht'),('weight','wt'),('primaryPosition','posPri')]:
        P[dst] = P.pid.map(B[col]) if col in B else np.nan
    P['age'], P['age_source'] = attach_ages(P, ages)
    P['group'] = np.where(P.pos.fillna('F') == 'D', 'D', 'F')
    return P

START_HL = 3.0   # half-life in team games for weighting recent starts

def recent_start_share(gamelog_csv, min_icetime=1500, hl=START_HL):
    """Start share with recent games weighted up, from a goalie game log.

    Season-total games played cannot tell a goalie who won the job in game
    eight from one who lost it in game eight. Weighting each start by how
    recently it happened can. Measured on the 2026-27 logs by predicting the
    rest of a club's season: at an eight-game sample the correlation goes from
    0.624 to 0.669, and at twelve games from 0.493 to 0.550, with a three-game
    half-life best at both. The gain is small, 0.5 to 4 percent of RMSE, and
    it is the right small gain: it is the only term in the model that knows
    who holds the job now rather than who held it in October.
    """
    try:
        GL = pd.read_csv(gamelog_csv, low_memory=False)
    except Exception:
        return None
    A = GL[(GL.situation == 'all') & (GL.icetime > min_icetime)].copy()
    if not len(A): return None
    A['gnum'] = A.groupby('playerTeam').gameDate.rank(method='dense')
    last = A.groupby('playerTeam').gnum.transform('max')
    A['w'] = 0.5 ** ((last - A.gnum) / hl)
    num = A.groupby('playerId').w.sum()
    den = (A.drop_duplicates(['playerTeam', 'gnum'])
             .groupby('playerTeam').w.sum())
    team = A.groupby('playerId').playerTeam.agg(lambda s: s.mode().iat[0])
    return (num / team.map(den)).clip(0, 1).rename('rshare')

def project_goalies(goalies_csv, teams_csv, cur_go, car_go, bio, ages, ghist=None, thist=None,
                    season=2026, min_sa=60, skaters_csv_for_team=None, gamelog_csv=None):
    g = pd.read_csv(goalies_csv, low_memory=False)
    G = g[g.situation == 'all'].copy()
    T = pd.read_csv(teams_csv, low_memory=False); TA = T[T.situation=='all'].set_index('team')
    # teams.csv lags the skater export; rebuild games played and goals for from
    # the skater file when it is further along, so start share is not computed
    # against a stale denominator.
    _sk = pd.read_csv(skaters_csv_for_team, low_memory=False)
    _A = _sk[_sk.situation=='all']
    _gp = _A.groupby('team').games_played.max()
    _gf = _A.groupby('team').I_F_goals.sum()
    if _gp.max() > TA.games_played.max():
        TA = TA.copy()
        TA['games_played'] = _gp.reindex(TA.index).fillna(TA.games_played)
        TA['goalsFor']     = _gf.reindex(TA.index).fillna(TA.goalsFor)
    Q = pd.DataFrame({'name':G.name,'pid':G.playerId,'team':G.team,'GP':G.games_played,'TOI':G.icetime/60,
                      'SA':G.ongoal,'GA':G.goals,'xGA':G.xGoals}).reset_index(drop=True)
    Q = Q[Q.SA >= min_sa].copy()
    Q['SVP'] = (Q.SA-Q.GA)/Q.SA; Q['xSVP'] = (Q.SA-Q.xGA)/Q.SA
    C = car_go.set_index('pid'); U = cur_go.set_index('pid')
    Q['cFA']   = Q.pid.map(C.cFA).fillna(0.0)
    Q['cGSAx'] = Q.pid.map(C.cGSAx).fillna(0.0)
    Q['FA']    = Q.pid.map(U.FA).fillna(Q.SA*1.33)
    Q['GSAx']  = Q.pid.map(U.GSAx).fillna(Q.xGA-Q.GA)
    poolFA, poolG = Q.cFA + Q.FA, Q.cGSAx + Q.GSAx
    Q['talent'] = (poolG/poolFA) * (poolFA/(poolFA+K_GOALIE))

    # --- defensive context, shrunk ------------------------------------------
    # Faced shot quality is a property of the team in front of the goalie, so
    # pool the team's goalies before shrinking: both men face the same defence,
    # and together they have twice the sample. Then regress what is left to the
    # league mean on the goalie's own shot count.
    tgp_all = TA.games_played
    tm = Q.groupby('team').apply(lambda d: pd.Series({
            'SA': d.SA.sum(), 'xGA': d.xGA.sum(), 'GP': d.GP.sum()}), include_groups=False)
    tm['n']    = tm.index.map(tgp_all)                  # the club's games, not its goalies'
    tm['xSVP'] = 1 - tm.xGA/tm.SA
    tm['SAg']  = tm.SA/tm.GP.replace(0, np.nan)
    wx = tm.n/(tm.n + K_XSVP_TEAM)
    ws = tm.n/(tm.n + K_SAG_TEAM)
    tm['xSVP_adj'] = wx*tm.xSVP + (1-wx)*LEAGUE_XSVP
    tm['SAg_adj']  = ws*tm.SAg.fillna(LEAGUE_SAG) + (1-ws)*LEAGUE_SAG
    Q['xSVP_adj'] = Q.team.map(tm.xSVP_adj).fillna(LEAGUE_XSVP)
    Q['SAg']      = Q.team.map(tm.SAg_adj).fillna(LEAGUE_SAG)
    Q['reb_talent'] = 0.0   # retired: see the note on K_GOALIE above

    Q['p_SVP'] = (Q.xSVP_adj + Q.talent*(Q.FA/Q.SA)).clip(0.860, 0.935)

    # --- start share: role, not availability --------------------------------
    tgp = TA.games_played
    n   = Q.team.map(tgp).astype(float)
    obs = (Q.GP/n).clip(0, 1)
    if ghist is not None:
        GH = ghist[(ghist.season < season) & (ghist.season >= season - 8)].copy()
        # Short seasons bias a /82 denominator. A number-one who started 40 of
        # 56 games in 2021 held a 0.71 share, not 0.49, so divide by the games
        # his club actually played.
        if thist is not None:
            tg82 = thist.groupby('season').GP.max()
            GH['tgp'] = GH.season.map(tg82).fillna(82.0).clip(lower=1)
        else:
            GH['tgp'] = 82.0
        GH['w'] = 0.5 ** ((season - 1 - GH.season) / CAREER_HL)
        cs = (GH.assign(wSh=(GH.GP/GH.tgp).clip(0,1)*GH.w)
                .groupby('pid').agg(num=('wSh','sum'), den=('w','sum'), cGP=('GP','sum')))
        Q['cshare'] = Q.pid.map(cs.num/cs.den)
        Q['cGP']    = Q.pid.map(cs.cGP).fillna(0.0)
    else:
        Q['cshare'], Q['cGP'] = np.nan, 0.0
    # prefer the recency-weighted observation when a game log is available
    rs = recent_start_share(gamelog_csv) if gamelog_csv else None
    if rs is not None:
        Q['rshare'] = Q.pid.map(rs)
        obs = Q.rshare.where(Q.rshare.notna(), obs)
        Q['share_obs_src'] = np.where(Q.rshare.notna(), 'recency', 'season-total')
    else:
        Q['share_obs_src'] = 'season-total'
    e_now = n
    e_car = (CAREER_DISCOUNT*Q.cGP).where(Q.cshare.notna(), 0.0)
    den   = e_now + e_car + K_START
    Q['share'] = ((e_now*obs
                   + e_car*Q.cshare.fillna(LEAGUE_START)
                   + K_START*LEAGUE_START) / den).clip(0.05, 0.95)
    Q['w_now'], Q['w_car'] = e_now/den, e_car/den

    # Every NHL game is started by somebody, so a club's shares must sum to
    # one. Shrinking each goalie separately toward a flat league prior cannot
    # know how many goalies share his team, so a two-goalie club summed to
    # 0.84 and a three-goalie club to 1.26. Across the league the shares summed
    # to 0.909, which means the model was quietly throwing away nine percent of
    # all starts, and throwing away more of them on clubs that carry two
    # healthy goalies than on clubs that have used three.
    #
    # The target is not a flat one. Some starts go to goalies below min_sa who
    # are not in the model at all, so each club is normalised to the share its
    # modelled goalies have actually taken, pulled toward one because over a
    # full season the established goalies absorb nearly everything.
    if rs is not None:
        held = Q.groupby('team').apply(
            lambda d: float(np.nansum(d.rshare.values)), include_groups=False).clip(0, 1)
        nt   = n.groupby(Q.team).first()
        wn_t = nt/(nt + 20.0)
        target = pd.Series((wn_t*held + (1-wn_t)*1.0), name='t')
    else:
        target = pd.Series(1.0, index=Q.team.unique())
    # Water-fill to the club's target without letting anyone past the ceiling.
    # SHARE_CAP is measured, not picked: the league-leading start share has
    # fallen from 0.94 in 2009 to 0.78 in each of 2022 through 2025 as clubs
    # stopped riding one goalie, and 0.78 is also the 95th percentile of every
    # season since 2008. Without it, a club whose backup has not yet faced 60
    # shots hands its starter the whole allocation: Minnesota's did exactly
    # that and projected Wallstedt for 78 starts.
    SHARE_CAP = 0.78
    sh = Q.share.copy()
    for _ in range(4):
        tot  = sh.groupby(Q.team).transform('sum')
        tgt  = Q.team.map(target).astype(float)
        sh   = (sh * tgt/tot.replace(0, np.nan)).fillna(sh)
        over = sh > SHARE_CAP
        if not over.any(): break
        sh = sh.clip(upper=SHARE_CAP)
        # the capped starts go back to the club, not to the bin
        slack = (tgt - sh.groupby(Q.team).transform('sum')).clip(lower=0)
        room  = ((SHARE_CAP - sh) * (~over)).groupby(Q.team).transform('sum')
        sh    = sh + slack * ((SHARE_CAP - sh)*(~over)) / room.replace(0, np.nan)
        sh    = sh.fillna(SHARE_CAP).clip(0.02, SHARE_CAP)
    Q['share'] = sh.clip(0.02, SHARE_CAP)
    Q['p_GAg'] = Q.SAg * (1 - Q.p_SVP)
    tgf_now = TA.goalsFor / TA.games_played
    if thist is not None:
        TH = thist[(thist.season < season) & (thist.season >= season - 4)].copy()
        TH['w'] = 0.5 ** ((season - 1 - TH.season) / CAREER_HL)
        th = TH.assign(wG=TH.GF/TH.GP*TH.w).groupby('team', as_index=False)\
               .agg(num=('wG','sum'), den=('w','sum'))
        th['prior'] = th.num / th.den
        pri = th.set_index('team')['prior']
        gpN = TA.games_played
        w = gpN / (gpN + K_TEAM_GF)
        tgf = w*tgf_now + (1-w)*pri.reindex(tgf_now.index).fillna(tgf_now)
    else:
        tgf = tgf_now
    Q['p_Wpct'] = 1/(1+np.exp(-(Q.team.map(tgf) - Q.p_GAg)*0.62))
    starts82   = Q.share * 82
    Q['p_W']   = Q.p_Wpct * starts82
    Q['p_SV']  = starts82 * Q.SAg * Q.p_SVP
    Q['p_GAA'] = -Q.p_GAg                      # negated so higher is better everywhere
    Q['p_SVP_c'] = Q.p_SVP
    # pid already came off playerId at the top of this function. Re-deriving it
    # from the name here was a silent corruption channel of exactly the kind
    # that split Stutzle's shot record in two. Nothing in this model joins on a
    # name any more.
    B = bio.set_index('playerId')
    for col, dst in [('shootsCatches','hand'),('heightIn','ht'),('weight','wt')]:
        Q[dst] = Q.pid.map(B[col]) if col in B else np.nan
    Q['age'], Q['age_source'] = attach_ages(Q, ages)
    Q['group'] = 'G'; Q['pos'] = 'G'
    return Q

# ===========================================================================
# SECTION 6 -- SCORING AND DYNASTY VALUE
# ===========================================================================
GOALIE_MAP = {'W':'p_W','SV':'p_SV','SVP':'p_SVP_c','GAA':'p_GAA'}

def score_format(P, Q, fmt_name, teams=12):
    f = FORMATS[fmt_name]; cap = SURPLUS_CAP.get(fmt_name)
    nF, nD, nG = f['starters']['F'], f['starters']['D'], f['starters']['G']
    fwd = P[P.group=='F']; dmn = P[P.group=='D']
    # Two different pools, previously the same one and wrongly so.
    #
    # A z-score needs the spread of the players you are choosing AMONG, which
    # is everyone rostered, bench included. Replacement level needs the value
    # of the last player you would START. Sizing the z-score pool to the
    # starting lineup makes it too tight, and a tight pool inflates every
    # z-score computed against it.
    #
    # It bit goalies hardest. Ten teams times two starting slots is a 20-goalie
    # baseline, but a 10-team keeper league actually rosters about 41 of them,
    # because managers stash goalies far more than skaters. Measured on this
    # model's test league: 41 goalies against 20 starting slots is 2.05x, and
    # 292 skaters against 200 skater slots is 1.46x. A 20-deep goalie pool is
    # tightly clustered, so a goalie just outside it scored -6.1 standard
    # deviations when the honest figure against the real pool was -3.9. The
    # goalie category multiplier below then tripled the gap.
    POOL_SK, POOL_G = 1.45, 2.05
    baseF = fwd.nlargest(int(teams*nF*POOL_SK), 'p_TOI')
    baseD = dmn.nlargest(int(teams*nD*POOL_SK), 'p_TOI')
    # Positional baselines. A defenceman competes with other defencemen for the
    # D slots, so scoring him against a pool that is three-quarters forwards
    # understates his scoring and overstates his blocks.
    isD = (P.group == 'D').values
    sk = pd.Series(0.0, index=P.index)
    for cat, w in f['skater'].items():
        col = 'p_'+cat
        if col not in P: continue
        zF = zscore(P[col], baseF[col], cap); zD = zscore(P[col], baseD[col], cap)
        sk = sk + w * pd.Series(np.where(isD, zD.values, zF.values), index=P.index)
    sk = pd.Series(np.asarray(sk, dtype=float), index=P.index)
    # Ranking this pool by the season's shots against made it a workload list:
    # a starter who missed three weeks fell out of his own baseline, and every
    # rate category was then scored against the busiest goalies rather than the
    # best. Projected starts is the forward-looking version of the same filter.
    baseG = Q.nlargest(int(teams*nG*POOL_G), 'share')

    # Rate categories have to be weighted by workload. A team's save percentage
    # is an aggregate, total saves over total shots faced, so a goalie who
    # starts 47 games moves it more than twice as far as one who starts 20.
    # Scoring the rate as a free-floating z-score gave both the same credit,
    # which over-paid part-time goalies on the one category where they look
    # good and under-paid workhorses. Counting categories need no such scaling:
    # wins and saves already carry volume inside the projection itself.
    RATE_CATS = {'SVP', 'GAA', 'SV%'}
    med_share = float(baseG.share.median())
    load = (Q.share/max(med_share, 1e-9)).clip(0.25, 2.0)

    go = pd.Series(0.0, index=Q.index)
    parts = {}
    for cat, w in f['goalie'].items():
        col = GOALIE_MAP.get(cat, 'p_'+cat)
        if col not in Q: continue
        z = zscore(Q[col], baseG[col], cap)
        if cat in RATE_CATS:
            z = z * load
        parts[cat] = w * z
        go = go + w * z
    tot_w_sk = sum(f['skater'].values()); tot_w_go = max(sum(f['goalie'].values()), 1e-9)
    go = go * (tot_w_sk/tot_w_go)

    # ---- ability and opportunity, kept apart on purpose --------------------
    # Goalie value in a most-categories format is two thirds volume: wins and
    # saves are counting categories and only save percentage is a rate. That is
    # the format, not a modelling error, but it means a low rank is a statement
    # about a goalie's job and his team, NOT about how well he stops the puck.
    # Reading one as the other is the single easiest mistake to make with this
    # output, so the two halves are published as separate columns and a flag
    # fires whenever they disagree.
    # A projected save percentage is THREE things added together, and only one
    # of them belongs to the goalie:
    #
    #   p_SVP  =  league average
    #           + how hard the shots his club lets through are   (g_defence)
    #           + how well he stops the ones he faces            (g_skill)
    #
    # Using p_SVP as an ability measure therefore credits a goalie for his
    # team's blue line. It is the wrong number for the question "is he any
    # good", and the right number for "what will my category total read",
    # which is why both are published side by side and neither is called
    # ability on its own.
    base_svp = float(baseG.p_SVP.mean())
    Q['g_skill']   = (Q.talent*(Q.FA/Q.SA)*1000).round(2)          # his own, team-free
    Q['g_defence'] = ((Q.xSVP_adj - LEAGUE_XSVP)*1000).round(2)    # his club's, not his
    Q['g_cat_rate']= ((Q.p_SVP - base_svp)*1000).round(2)          # what SV% will show
    Q['g_starts']  = (Q.share*82).round(1)
    Q['g_opp']     = (Q.g_starts*Q.p_Wpct).round(1) if 'p_Wpct' in Q else Q.g_starts
    Q['g_skill_rk']= Q.g_skill.rank(ascending=False, method='min').astype('Int64')
    Q['g_opp_rk']  = Q.g_opp.rank(ascending=False, method='min').astype('Int64')
    sk_p, op_p = Q.g_skill.rank(pct=True), Q.g_opp.rank(pct=True)
    Q['g_split'] = (sk_p - op_p).round(3)
    Q['g_note'] = np.where(Q.g_split >= 0.25, 'SKILL ahead of job: stops pucks, short of starts or a team',
                   np.where(Q.g_split <= -0.25, 'JOB ahead of skill: this rank is volume, not goaltending',
                            ''))
    # The guard. Goalie value here is two thirds counting categories, so a rank
    # is a claim about workload and club as much as about ability. Any goalie
    # whose skill and opportunity disagree by 25 percentile points carries a
    # note, so the ranking cannot be quoted as a verdict on his goaltending
    # without the contradiction showing up in the same row.
    # Value over replacement, by position. The previous version added a
    # hand-set `goalie_scale` to make the goalie pool commensurate with the
    # skater pool; measuring everyone against the last startable player at his
    # own position does the same job without a free parameter, and it prices
    # positional scarcity at the same time.
    P = P.assign(value=sk)
    repF = _repl(P[P.group=='F'].value, teams*nF)
    repD = _repl(P[P.group=='D'].value, teams*nD)
    repG = _repl(go, teams*nG)
    P['value'] = P.value - np.where((P.group=='D').values, repD, repF)
    Q = Q.assign(value=go - repG)
    return P, Q

def _repl(v, n):
    """Value of the last startable player at a position: the nth best."""
    s = np.sort(np.asarray(v, dtype=float))[::-1]
    if len(s) == 0: return 0.0
    return float(s[min(n, len(s)) - 1])


def apply_market(df, market, weight):
    """Optional blend with a public consensus list. weight 0 keeps the model pure."""
    if market is None or weight <= 0: return df.value
    idx = build_index(market.name)
    mv = []
    for n in df.name:
        i = lookup(idx, n)
        mv.append(100*np.exp(-(float(market.iloc[i]['rank'])-1)/150) if i is not None else np.nan)
    mv = pd.Series(mv, index=df.index)
    mv = (mv - mv.mean()) / mv.std() * df.value.std() + df.value.mean()
    return (1-weight)*df.value + weight*mv.fillna(df.value)

def tiers(v, n=8):
    """Eight tiers by present value, cut on quantiles of the ranked pool."""
    v = pd.to_numeric(v, errors='coerce')
    q = np.linspace(0, 1, n+1)[1:-1]
    cuts = v.quantile(1-q).values
    return pd.cut(v, bins=[-np.inf]+sorted(cuts)+[np.inf],
                  labels=[f'Tier {i}' for i in range(n, 0, -1)])

# ===========================================================================
# SECTION 7 -- CALIBRATION (re-measure the constants on new data)
# ===========================================================================
def calibrate(hist_csv, chunksize=400_000):
    rows_s, rows_g = [], []
    for ch in pd.read_csv(hist_csv, usecols=['season','shooterName','goalieNameForShot',
                          'goal','xGoal','shotOnEmptyNet'], chunksize=chunksize, low_memory=False):
        ch = ch[ch.shotOnEmptyNet==0]; ch['var'] = ch.xGoal*(1-ch.xGoal)
        rows_s.append(ch.groupby(['shooterName','season']).agg(
            n=('goal','size'), G=('goal','sum'), xG=('xGoal','sum'), var=('var','sum')).reset_index())
        g = ch[ch.goalieNameForShot.notna()]
        rows_g.append(g.groupby(['goalieNameForShot','season']).agg(
            n=('goal','size'), GA=('goal','sum'), xGA=('xGoal','sum'), var=('var','sum')).reset_index())
    def K(df, num, nmin):
        d = df.groupby([df.columns[0],'season'], as_index=False).sum(numeric_only=True)
        d = d[d.n >= nmin]
        rate = num(d)/d.n; noise = (d['var']/d.n**2).mean()
        true = max(rate.var()-noise, 1e-9); pq = (d['var']/d.n).mean()
        return pq/true, len(d)
    S = pd.concat(rows_s); G = pd.concat(rows_g)
    ks, ns = K(S, lambda d: d.G-d.xG, 100)
    kg, ng = K(G, lambda d: d.xGA-d.GA, 800)
    print(f'K_FINISH = {ks:,.0f} shots      (n = {ns:,} player-seasons)')
    print(f'K_GOALIE = {kg:,.0f} attempts   (n = {ng:,} goalie-seasons)')
    return ks, kg

# ===========================================================================
# SECTION 8 -- MAIN
# ===========================================================================
def run(data, out, season, teams=12):
    p = lambda f: os.path.join(data, f)
    bio = pd.read_csv(p('allPlayersLookup.csv'))
    bio['birthDate'] = pd.to_datetime(bio.birthDate, errors='coerce')
    ref = pd.Timestamp(f'{season+1}-02-01')
    bio['heightIn'] = bio.height.map(
        lambda h: int(re.match(r"(\d+)'\s*(\d+)", h).group(1))*12 + int(re.match(r"(\d+)'\s*(\d+)", h).group(2))
        if isinstance(h, str) and re.match(r"(\d+)'\s*(\d+)", h) else np.nan)
    bio = bio.sort_values('playerId').drop_duplicates('playerId').reset_index(drop=True)
    if load_fitted(p('curves_fitted.json')):
        print(f'  loaded {len(_FITTED)} fitted aging curves and {len(_AVAIL)} availability curves')
    else:
        print('  no curves_fitted.json; falling back to the assumed curves')

    print('reading shot history ...')
    SH_HIST = load_history(p('skaters_history.pkl'), p('skaters_history.csv'))
    GO_HIST = load_history(p('goalies_history.pkl'), p('goalies_history.csv'))
    hist_shots = p(f'shots_2007-{season-1}.csv')
    if os.path.exists(hist_shots):
        car_sk, car_go = career_tables(hist_shots, season)
        print(f'  career tables from the shot archive')
    else:
        car_sk, car_go = career_tables_from_history(SH_HIST, GO_HIST, season)
        print('  no shot archive; career tables built from the season-level history '
              '(empty-net goals are not filtered, worth ~1.5% of career finishing)')
    shots_now = p(f'shots_{season}.csv')
    gp_season = games_in(p('skaters.csv'))
    use_shotfile = os.path.exists(shots_now)
    if use_shotfile:
        try:
            sf = pd.read_csv(shots_now, usecols=['game_id'], low_memory=False)
            # 32 teams, so a complete file holds about 16 games per team-game.
            # Anything materially short of that is a stale download.
            shot_gp = sf.game_id.nunique() * 2.0 / 32.0
            use_shotfile = shot_gp >= 0.93 * gp_season
            if not use_shotfile:
                print(f'  shot file covers ~{shot_gp:.1f} games per team against a median of '
                      f'{gp_season:.1f} in the season files')
        except Exception:
            use_shotfile = False
    if use_shotfile:
        cur_sk, cur_go = current_shots(shots_now)
        print(f'  current shot detail from shots_{season}.csv')
    else:
        cur_sk, cur_go = current_from_season_files(p('skaters.csv'), p('goalies.csv'))
        print('  current shot detail derived from the season files (shot file stale or absent)')
    print('resolving ages ...')
    fs = first_nhl_season(hist_shots, p(f'shots_{season}.csv'),
                          fallback_hists=(SH_HIST, GO_HIST))
    man_path = p('manual_ages.csv')
    manual = pd.read_csv(man_path) if os.path.exists(man_path) else None
    ext_path = p('external_ages.csv')
    external = pd.read_csv(ext_path) if os.path.exists(ext_path) else None
    ages, median_debut = resolve_ages(bio, manual, fs, season, external=external)
    src_counts = pd.Series([s for _, s in ages.values()]).value_counts().to_dict()
    print(f'  median debut age {median_debut:.2f};  age sources {src_counts}')
    print('building production prior ...')
    sk_pos = pd.read_csv(p('skaters.csv'), usecols=['playerId','position','situation'])
    sk_pos = sk_pos[sk_pos.situation=='all']
    group_of = {int(i): ('D' if pz=='D' else 'F') for i, pz in zip(sk_pos.playerId, sk_pos.position)}
    H = load_history(p('skaters_history.pkl'), p('skaters_history.csv'))
    if H is None:
        print('  no skaters_history file; running without a production prior')
        prior = {}
    else:
        prior = production_prior(H, ages, season, group_of)
        print(f'  production prior built for {len(prior):,} players '
              f'from {H.season.min()}-{H.season.max()}')
    print('projecting ...')
    P = project_skaters(p('skaters.csv'), cur_sk, car_sk, bio, ages, prior)
    GH = load_history(p('goalies_history.pkl'), p('goalies_history.csv'))
    TH = load_history(p('teams_history.pkl'), p('teams_history.csv'))
    if GH is not None: print(f'  goalie history {GH.season.min()}-{GH.season.max()}, {GH.pid.nunique()} goalies')
    if TH is not None: print(f'  team history {TH.season.min()}-{TH.season.max()}')
    glog = p(f'goalies_games_{season}.csv')
    Q = project_goalies(p('goalies.csv'), p('teams.csv'), cur_go, car_go, bio, ages,
                        ghist=GH, thist=TH, season=season,
                        skaters_csv_for_team=p('skaters.csv'),
                        gamelog_csv=glog if os.path.exists(glog) else None)
    if 'share_obs_src' in Q:
        nrec = int((Q.share_obs_src == 'recency').sum())
        print(f'  start share: {nrec} goalies from recency-weighted game log, '
              f'{len(Q)-nrec} from season totals')

    os.makedirs(out, exist_ok=True)
    mkt_path = p('market_ranks.csv')
    market = pd.read_csv(mkt_path) if os.path.exists(mkt_path) else None

    # --- an outside production measure, carried alongside and NOT blended ----
    # Goals above replacement, split into offence, defence and goaltending.
    #
    # It does not touch `value`, and that is a deliberate call rather than an
    # oversight. Checked against the inputs, this metric is a restatement of
    # what has already happened: its offensive component correlates 0.914 with
    # current points per game, and its goaltending component correlates 0.926
    # with current save percentage while carrying almost nothing from a
    # goalie's career record (r = 0.133). Its defensive component tracks on-ice
    # goals against (r = 0.406) far better than on-ice EXPECTED goals against
    # (r = 0.157), which means it is crediting skaters for their goalie's
    # saves. Current per-game rates plus games played reconstruct 79% of its
    # variance outright.
    #
    # Blending it into the projection would therefore undo the measured
    # shrinkage this model exists to apply. Save work repeats at r = 0.144
    # year over year, so a 17-game save percentage taken at face value is
    # mostly noise, and this metric takes it at face value. That is why it has
    # a 22-year-old on a hot nine-game run as the second-best goalie alive.
    #
    # What it is good for is the opposite job. The gap between what a player
    # has produced and what the model thinks he can sustain IS the regression
    # signal, so it is published as its own column.
    gar_path = p('gar.csv')
    GAR = pd.read_csv(gar_path) if os.path.exists(gar_path) else None
    if GAR is not None:
        gmap = GAR.set_index('playerId')
        print(f'  GAR loaded for {len(GAR)} players (descriptive only, not in value)')

    def attach_gar(df):
        if GAR is None:
            df['gar'] = np.nan; df['gar_regress'] = np.nan; return df
        df['gar'] = df.pid.map(gmap.Tot)
        df['gar_off'] = df.pid.map(gmap.Off); df['gar_def'] = df.pid.map(gmap.Def)
        # compare like with like: percentile within the player's own group, so
        # a goalie is measured against goalies and a defenceman against D
        for c, src in (('_gp', 'gar'), ('_vp', 'value')):
            df['tmp'+c] = df.groupby('group')[src].rank(pct=True)
        df['gar_regress'] = (df.tmp_gp - df.tmp_vp).round(3)
        return df.drop(columns=['tmp_gp', 'tmp_vp'])

    frames = {}
    for fmt in FORMATS:
        Pn, Qn = score_format(P.copy(), Q.copy(), fmt, teams)
        Pn['value'] = apply_market(Pn, market, MARKET_WEIGHT)
        Qn['value'] = apply_market(Qn, market, MARKET_WEIGHT)
        Pn, Qn = attach_gar(Pn), attach_gar(Qn)
        skcols = ['name','team','pos','group','age','age_source','hand','ht','wt','GP','p_TOI',
                  'p_G','p_A','p_P','p_PPP','p_SOG','p_HIT','p_BLK','p_FOW','p_PIM',
                  'finish','sh82','prior_cats','no_prior','relxG','cSH','cFOE','value',
                  'gar','gar_off','gar_def','gar_regress']
        gocols = ['name','team','pos','group','age','age_source','hand','ht','wt','GP','p_TOI',
                  'p_W','p_SV','p_SVP','p_GAg','share','talent','cshare','cFA','cGSAx','value',
                  'g_skill','g_skill_rk','g_defence','g_cat_rate','g_starts','g_opp','g_opp_rk','g_split','g_note',
                  'gar','gar_off','gar_def','gar_regress']
        both = pd.concat([Pn.assign(kind='Skater')[skcols+['kind']],
                          Qn.assign(kind='Goalie', p_TOI=Qn.share*60)[gocols+['kind']]],
                         ignore_index=True)
        both = both.sort_values('value', ascending=False).reset_index(drop=True)
        both.insert(0, 'rank', both.index+1)
        both['tier'] = tiers(both.value)
        for c in both.select_dtypes('number'): both[c] = both[c].round(3)
        frames[fmt] = both
        both.to_csv(os.path.join(out, f'dynasty_{fmt}.csv'), index=False)
    P.to_pickle(os.path.join(out, 'proj_skaters.pkl'))
    Q.to_pickle(os.path.join(out, 'proj_goalies.pkl'))
    print(f'wrote {len(frames)} format files to {out}')
    return frames

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=PATHS.DATA_D); ap.add_argument('--out', default=PATHS.OUT_D)
    ap.add_argument('--season', type=int, default=2026); ap.add_argument('--teams', type=int, default=12)
    ap.add_argument('--calibrate', action='store_true')
    a = ap.parse_args()
    if a.calibrate: calibrate(os.path.join(a.data, f'shots_2007-{a.season-1}.csv'))
    else: run(a.data, a.out, a.season, a.teams)
