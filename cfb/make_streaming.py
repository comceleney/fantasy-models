"""Build streaming.json: page two of the week board.

Rebuilt 2026-11-09, twice in one day. The first rebuild recovered the two scoring
systems by least squares from seven seasons of Fantrax season totals, which was the
best available at the time and had a real hole in it: season totals carry no per-game
distribution, so the points-allowed tiers were not identifiable and there were no
floors or ceilings. This version replaces that. Six weekly snapshots of this season,
differenced against each other, give the fantasy points each defense and each kicker
actually scored in each individual game, and every week-and-opponent join is checked
against the game result from CFBD before it is used. So the projections below are fit
on observed outcomes rather than reconstructed ones, and they carry a measured spread.

See fit_streaming.py for the fit and fits/streaming_fit.json for the numbers.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

from cfbproj import odds as O
from cfbproj.odds import _norm

FIT = json.load(open('fits/streaming_fit.json'))
D_, K_ = FIT['dst'], FIT['k']
CUT, EDGE = 25, 1.0
# A streaming pick has to be claimable. Only 16 defenses and 11 kickers are rostered
# above 50% league-wide, which is about the ten K and ten DST slots a ten-team league
# fills, so 50% is where "already owned" begins rather than a round number picked by
# hand. The board leader is still recorded under board_leader when it clears the cap.
STREAM_CAP = 50


def num(d, cols):
    for c in cols:
        if c in d:
            d[c] = pd.to_numeric(d[c].astype(str).str.replace(',', '', regex=False),
                                 errors='coerce')
    return d


pct = lambda s: pd.to_numeric(s.astype(str).str.rstrip('%'), errors='coerce')
shrink = lambda s, n, k, lg: (s + k * lg) / (n + k)


def opp_abbrev(o):
    m = re.match(r"\s*(@?)([A-Za-z0-9&.\'\- ]+?)\s*\(", str(o))
    return (m.group(1) + m.group(2).strip()) if m else None


def linear(coef, centre, **vals):
    """The fitted model, centred the way it was fit."""
    out = coef['const']
    for k, v in vals.items():
        out += coef[k] * (v - centre[k])
    return out


# ---------------------------------------------------------------- inputs
import glob as _gl
def _newest(pattern):
    f = [(int(re.search(r'wk(\d+)', os.path.basename(p)).group(1)), p) for p in _gl.glob(pattern)]
    return max(f)[1]
DFILE, KFILE = _newest('data/fantrax/defense-wk*.csv'), _newest('data/fantrax/kickers-wk*.csv')
dfx = num(pd.read_csv(DFILE), ['FPts', 'GP'])
kfx = num(pd.read_csv(KFILE),
          ['FPts', 'GP', 'FG', 'ATT', 'XP', 'XPA'])
for d in (dfx, kfx):
    d['ros'] = pct(d['Ros'])
    d['oppab'] = d.Opponent.map(opp_abbrev)

tg = pd.read_parquet('data/team_games_2026.parquet')
tof = pd.read_parquet('data/team_offense_2026.parquet')
rt = pd.read_parquet('fits/defense_ratings_2026.parquet').reset_index()
c2f = dict(zip(rt.cfbd_name, rt.abbrev))
tg['ab'] = tg.team.map(c2f)
tg['opab'] = tg.opp.map(c2f)

from cfbproj import data as _D
cum = pd.read_csv(_D.snapshots()[-1])
# A streaming pick for a game that has kicked off is worse than no pick, and page two
# never had this guard: it is the same fixture-day test page one runs on.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('_mbd', 'make_board_data.py')
_mbd = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mbd)
PLAYED = _mbd.finished(cum)

mp = O.team_map(DFILE, cum)
pull = json.load(open(O.newest_pull()))
impl = O.implied_points(O.this_slate(pull), mp)
if not impl:
    sys.exit('no implied points for this week')
LG_IMPL = float(np.mean(list(impl.values())))
dfx['ab'] = dfx.Player.map(lambda s: mp.get(_norm(s)))

# How many points each team's offense has scored per game, which is the third term in
# the defense fit and the one the betting line does not already carry.
off_pa = tg.groupby('opab').pa.mean()
LG_OFF_PA = float(off_pa.mean())
# and the schedule each defense has actually faced, so ADJ can mean what page two says
faced = tg.groupby('ab').opp_impl.mean()

# ---------------------------------------------------------------- defense
LG_D = D_['league_fpg']
KD = D_['prior_games']
drows = []
for _, r in dfx[(dfx.GP > 0) & dfx.oppab.notna() & dfx.ab.notna()].iterrows():
    oi = impl.get(str(r.oppab).lstrip('@'))
    if oi is None:
        continue
    own = shrink(r.FPts, r.GP, KD, LG_D)
    o_pa = float(off_pa.get(str(r.oppab).lstrip('@'), LG_OFF_PA))
    proj = linear(D_['coef'], D_['centre'],
                  own_fpg=own, opp_impl=oi, opp_off_pa=o_pa)
    # ADJ: this unit with the schedule it has already faced taken out, then played
    # against a league-average opponent. Its own average is an outcome, so the part of
    # it that came from the schedule is removed at the fitted rate before it is reused.
    fc = float(faced.get(r.ab, LG_IMPL))
    own_n = own - D_['coef']['opp_impl'] * (fc - LG_IMPL)
    unit = linear(D_['coef'], D_['centre'],
                  own_fpg=own_n, opp_impl=LG_IMPL, opp_off_pa=LG_OFF_PA)
    drows.append(dict(p=r.Player, opp=str(r.oppab), ab=r.ab,
                      fpg=round(float(r.FPts / r.GP), 2),
                      unit=round(float(unit), 2), proj=round(float(proj), 2),
                      floor=round(float(proj + D_['p10']), 1),
                      ceil=round(float(proj + D_['p90']), 1),
                      opp_implied=round(float(oi), 1),
                      opp_ppg=round(o_pa, 1),
                      ros=int(r.ros if pd.notna(r.ros) else 0),
                      matchup=round(float(proj - unit), 2),
                      shrink_loss=round(float(r.FPts / r.GP - unit), 2)))
DEFL_ALL = sorted((d for d in drows if d['ab'] not in PLAYED), key=lambda x: -x['proj'])
DEFL = [d for d in DEFL_ALL if d['ros'] <= STREAM_CAP]

# ---------------------------------------------------------------- kickers
LG_K = K_['league_fpg']
KK = K_['prior_games']
kf = kfx[(kfx.GP > 0) & kfx.oppab.notna()].copy()
krows = []
for _, r in kf.iterrows():
    ti = impl.get(r.Team)
    if ti is None:
        continue
    own = shrink(r.FPts, r.GP, KK, LG_K)
    proj = linear(K_['coef'], K_['centre'], own_fpg=own, impl=ti)
    neutral = linear(K_['coef'], K_['centre'], own_fpg=own, impl=LG_IMPL)
    krows.append(dict(p=r.Player, t=r.Team, opp=str(r.oppab),
                      proj=round(float(proj), 2),
                      floor=round(float(max(proj + K_['p10'], 0.0)), 1),
                      ceil=round(float(proj + K_['p90']), 1),
                      ros=int(r.ros if pd.notna(r.ros) else 0),
                      fpg=round(float(r.FPts / r.GP), 2),
                      prior=round(float(own), 2),
                      base=round(float(neutral), 2),
                      matchup=round(float(proj - neutral), 2),
                      implied=round(float(ti), 1)))
KL_ALL = sorted((k for k in krows if k['t'] not in PLAYED), key=lambda x: -x['proj'])
KL = [k for k in KL_ALL if k['ros'] <= STREAM_CAP]
rank_impl = {a: i + 1 for i, (a, _) in
             enumerate(sorted(impl.items(), key=lambda kv: -kv[1]))}

# What the market is worth to a kicker, straight off the observed per-game lines
# rather than off a reconstruction. Field goal and extra point are valued at the
# per-make figures the same regression recovered.
FGV, XPV = FIT['components']['fg_per_make'], FIT['components']['xp_per_make']
oct_ = [dict(implied=s['implied'], fg=round(s['fg'] * FGV, 2),
             xp=round(s['xp'] * XPV, 2), K=s['fp']) for s in K_['shape']]

# ---------------------------------------------------------------- starts
BD = json.load(open('board_data.json'))
ros_by = {(p, t): v for p, t, v in zip(cum.Player, cum.Team, pct(cum['Ros']))}
starts = []
for r in BD['week']:
    v = ros_by.get((r['p'], r['t']))
    if v is None or v > CUT or r['vor'] < EDGE:
        continue
    starts.append(dict(p=r['p'], t=r['t'], pos=r['pos'],
                       opp=('@' + r['Opp']) if not r.get('Home') else r['Opp'],
                       v=r['v'], vor=r['vor'], ros=int(v)))
starts.sort(key=lambda x: -x['vor'])

# When nobody widely available clears the bar, say so and show who comes closest. An
# empty table under a heading that promises starts reads as a rendering fault, and the
# honest content is the near misses with their small numbers on them.
near = []
if not starts:
    import glob as _g
    _f = sorted(_g.glob('forecasts/week%02d*.csv' % BD['week_no']))[-1]
    fc = pd.read_csv(_f)
    fc['ros'] = [ros_by.get((p, t)) for p, t in zip(fc.Player, fc.Team)]
    out_ = set(BD.get('injured_out', []))
    fc = fc[fc.ros.notna() & (fc.ros <= CUT) & ~fc.Team.isin(PLAYED)
            & ~fc.Player.isin(out_) & (fc.VOR > 0)].sort_values('VOR', ascending=False)
    for r in fc.head(5).itertuples():
        near.append(dict(p=r.Player, t=r.Team, pos=r.Pos,
                         opp=str(r.Opp) if r.Home else '@' + str(r.Opp),
                         v=round(float(r.proj), 1), vor=round(float(r.VOR), 1), ros=int(r.ros)))

# ---------------------------------------------------------------- the exchange rate
# The original model could not observe a defense's fantasy points at all, so it
# reached this number along a chain: a point of opponent total moves points allowed by
# one coefficient, a point allowed moves fantasy points by another, multiply. That is
# now checkable, because the fantasy points are observed. Both are reported, and the
# agreement between them is the interesting part.
_pa = tg.dropna(subset=['opp_impl'])
pa_per_line = float(np.polyfit(_pa.opp_impl, _pa.pa, 1)[0])
fp_per_pa = D_['fp_per_pa']
chain = pa_per_line * fp_per_pa
# the marginal worth of a point of opponent total, with the opponent-offense term
# folded back in, which is the number to quote
DIRECT2 = D_['two_term_opp_impl']

# ---------------------------------------------------------------- assemble
K0 = KL[0]
top6 = KL[:6]
better = [k for k in top6[1:] if k['fpg'] > K0['fpg']]
bform = max(top6, key=lambda k: k['fpg'])
D0 = DEFL[0]
best_unit = max(DEFL[:5], key=lambda d: d['unit'])
S = dict(
    built=pd.Timestamp.utcnow().strftime('%Y-%m-%d'), avail_cut=CUT, avail_edge=EDGE,
    near=near,
    starts=starts, best_vor=round(max([s['vor'] for s in starts], default=0.0), 1),
    kicker_pick=dict(**K0, implied_rank=rank_impl.get(K0['t'], 0),
                     better_form=len(better), best_form_name=bform['p'],
                     best_form_fpg=bform['fpg'], best_form_ros=bform['ros'],
                     lead=round(K0['proj'] - KL[1]['proj'], 2),
                     spread6=round(K0['proj'] - top6[-1]['proj'], 2)),
    kicker_fit=dict(n=K_['n'], seasons=0, weeks=K_['weeks'], octiles=oct_,
                    # the twelve-season archive, recovered 2026-11-09, built a
                    # different way and agreeing: an independent check on this fit
                    arch=(json.load(open('fits/kicker.json'))
                          if os.path.exists('fits/kicker.json') else None),
                    corr_own=round(K_['validation']['own average']['corr'], 4),
                    corr_line=round(K_['validation']['team line']['corr'], 4),
                    corr_both=round(K_['validation']['both']['corr'], 4),
                    mae=round(K_['validation']['both']['mae'], 2),
                    fg_value=round(FGV, 3), xp_value=round(XPV, 3),
                    kickers=K_.get('n_kickers')),
    kicker=KL[:8], stream_cap=STREAM_CAP,
    kicker_board_leader=(dict(p=KL_ALL[0]['p'], t=KL_ALL[0]['t'],
                              proj=KL_ALL[0]['proj'], ros=KL_ALL[0]['ros'])
                         if KL_ALL[0]['ros'] > STREAM_CAP else None),
    defense_board_leader=(dict(p=DEFL_ALL[0]['p'], opp=DEFL_ALL[0]['opp'],
                               proj=DEFL_ALL[0]['proj'], ros=DEFL_ALL[0]['ros'])
                          if DEFL_ALL[0]['ros'] > STREAM_CAP else None),
    defense_pick=dict(**D0,
                      unit_rank=1 + sum(1 for d in DEFL[:5] if d['unit'] > D0['unit']),
                      best_unit_name=best_unit['p'], best_unit=best_unit['unit'],
                      runner_up=DEFL[1]['p'],
                      gap=round(D0['proj'] - DEFL[1]['proj'], 2)),
    defense_fit=dict(rate=round(DIRECT2, 4),
                     pa_per_line=round(pa_per_line, 3),
                     fp_per_pa=round(fp_per_pa, 4),
                     chain=round(chain, 4),
                     link1=dict(n=D_['n'], w_prior=round(D_['coef']['own_fpg'], 3),
                                wf_mae=round(D_['validation']['both + opp offence']['mae'], 2)),
                     corr_own=round(D_['validation']['own average']['corr'], 4),
                     corr_line=round(D_['validation']['opponent line']['corr'], 4),
                     corr_both=round(D_['validation']['both + opp offence']['corr'], 4),
                     mae=round(D_['validation']['both + opp offence']['mae'], 2),
                     shape=D_['shape'], weeks=D_['weeks']),
    defense=DEFL[:8])
json.dump(S, open('streaming.json', 'w'), indent=1)
print('streaming.json written')
print('  defense rows %d | kickers %d | starts %d (<=%d%% rostered, >=%.1f VOR)'
      % (len(DEFL), len(KL), len(starts), CUT, EDGE))
print('  DEF pick : %-22s %-8s proj %.1f  [%.0f-%.0f]  (unit %.1f, opp implied %.1f, '
      '%d%% rostered)'
      % (D0['p'], D0['opp'], D0['proj'], D0['floor'], D0['ceil'], D0['unit'],
         D0['opp_implied'], D0['ros']))
print('  K   pick : %-22s %-8s proj %.1f  [%.0f-%.0f]  (implied %.1f, rank %d, '
      '%d%% rostered)'
      % (K0['p'], K0['t'], K0['proj'], K0['floor'], K0['ceil'], K0['implied'],
         rank_impl.get(K0['t'], 0), K0['ros']))
print('  exchange rate: direct %.3f fantasy points per point of opponent total; '
      'the old chain route gives %.3f (%.2f x %.3f)'
      % (DIRECT2, chain, pa_per_line, fp_per_pa))
