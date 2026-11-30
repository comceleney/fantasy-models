#!/usr/bin/env python3
"""Projections, revised 2026-11-10 after a full audit of the first model.

Every parameter is read from fits/model_v2.json, which audit/fit_v2.py writes from
eleven seasons (2015-2025, 37,561 player-games) and nothing else. No constant in this
file was chosen by hand and none was fitted on this season, so 2026 results grade it
honestly. The audit is in AUDIT.md; the short version of what changed and why:

  volume       Season-to-date per game. The recency blend and the quarterback share
               bump are gone: across eleven seasons neither improves anything.
  efficiency   Still shrunk toward the position rate, but by weights refit on the
               players the board serves. The old weights were two to a hundred times
               too heavy for passing and rushing efficiency.
  evidence     New. The opportunity projection is a prior and the player's realised
               points per game update it. The first model's premise was that points
               add nothing once opportunity is known. That is false, most of all for
               quarterbacks.
  matchup      One multiplier fitted jointly, replacing three stacked ones fitted
               separately. The market enters as the team's implied total against its
               own scoring to date and stops paying once a team is a heavy favourite.
               With that in, the opponent rating adds nothing and is used only when
               there is no line.
  spread       Floors and ceilings come back, as the 10th and 90th percentile of what
               players projected like this one actually did.

What is deliberately the same: the sack correction, the opportunity weights behind the
published bar, and replacement level derived from the lineup rules.
"""
import json

import numpy as np
import pandas as pd

from .config import OPP_WEIGHTS, PARAMS

POS = ('QB', 'RB', 'WR', 'TE')
# (rate, numerator column, denominator column, volume, points per unit)
KEYS = [('ypc', 'des_yd', 'des', 'ru', .1), ('tdru', 'TDRu', 'des', 'ru', 6.),
        ('ypa', 'YDS-Pa', 'PA-ATT', 'pa', .04), ('tdpa', 'TD-Pa', 'PA-ATT', 'pa', 4.),
        ('intr', 'Int', 'PA-ATT', 'pa', -2.), ('ypr', 'YDS-RC', 'REC', 'rc', .1),
        ('tdrc', 'TD-Rc', 'REC', 'rc', 6.)]


def load_params(path='fits/model_v2.json'):
    with open(path) as f:
        return json.load(f)


def defense_ratio(player_games, before_week, kd):
    """Points allowed over expectation, as a shrunk ratio, entering a week.

    Each player-game against a defence is compared with that player's average in his
    other games, summed over everyone the defence has faced, and divided by what those
    players were expected to score plus kd points of prior. Unlike the first model's
    rating this is never rescaled to unit variance, so a rating built on two weeks is
    small because it is uncertain, instead of being stretched back to full size.
    """
    g = player_games[(player_games.week < before_week) & player_games.FP.notna()]
    tot = g.groupby('cfbd_id').FP.transform('sum')
    cnt = g.groupby('cfbd_id').FP.transform('count')
    g = g[cnt > 1].assign(exp=lambda x: (tot[cnt > 1] - x.FP) / (cnt[cnt > 1] - 1))
    a = g.assign(res=g.FP - g.exp).groupby('opp').agg(sres=('res', 'sum'), sexp=('exp', 'sum'))
    return a.sres / (a.sexp + kd)


def team_scoring(team_offense, before_week):
    """Points scored and games played by each team before a week, by abbreviation."""
    t = team_offense[(team_offense.week < before_week) & team_offense.ab.notna()]
    return t.groupby('ab').agg(pts_b=('pts', 'sum'), tgp=('pts', 'size'))


def recent_volume(cum, earlier):
    """Per-game volume over the games between an earlier snapshot and this one.

    Pass the snapshot from three weeks back to get the last three games. Returns
    pa, ru, rc per game and n, the games in the window, indexed by player ID.
    """
    a = earlier.set_index('ID')[['GP', 'PA-ATT', 'des', 'REC']]
    b = cum.set_index('ID')[['GP', 'PA-ATT', 'des', 'REC']]
    k = a.index.intersection(b.index)
    d = b.loc[k] - a.loc[k]
    n = d.GP.round()
    out = pd.DataFrame(dict(pa=d['PA-ATT'] / n, ru=d.des / n, rc=d.REC / n, n=n))
    return out[out.n >= 2]


def project(cum, market=None, scoring=None, defense=None, fixtures=None, P=None,
            pm=PARAMS, verbose=False, recent=None):
    """Project every player for the coming week.

    cum       the newest cumulative Fantrax snapshot
    market    {team abbreviation: implied points this week}
    scoring   frame from team_scoring(): points and games to date by abbreviation
    defense   Series of defense_ratio() keyed by Fantrax abbreviation, optional
    fixtures  frame from data.fixtures(): opponent, venue, bye
    """
    P = P or load_params()
    d = cum[cum.Pos.isin(POS)].copy()
    gp = d.GP.clip(lower=1)
    d['pa'], d['ru'], d['rc'] = d['PA-ATT'] / gp, d.des / gp, d.REC / gp

    # ---- role change: added 2026-11-16 after Kemper Hodges. A player whose last few
    # games carry at least 40% more weighted opportunity than his season average has a
    # season mean that blends two jobs. On eleven held-out seasons those players were
    # under-projected by 2.2 points on season volume and by 0.3 on recent volume, with
    # no effect on anyone else, so for them alone the recent volume is used.
    d['role_change'] = False
    R = P.get('role')
    if R is not None and recent is not None:
        w = R['weights']
        r = recent.reindex(d.ID)
        o_s = (w['pa'] * d.pa + w['ru'] * d.ru + w['rc'] * d.rc).values
        o_r = (w['pa'] * r.pa.values + w['ru'] * r.ru.values + w['rc'] * r.rc.values)
        flag = ((o_r >= R['ratio'] * np.maximum(o_s, 0.5)) & (o_r >= R['min_opp'])
                & (d.GP.values >= R['min_gp']) & ~np.isnan(o_r))
        for k in ('pa', 'ru', 'rc'):
            d.loc[flag, k] = r[k].values[flag]
        d['role_change'] = flag

    # ---- the opportunity prior: volume times efficiency shrunk toward the position
    lg, w = P['league'], P['priors']
    base = np.zeros(len(d))
    for k, num, den, vol, pts in KEYS:
        L = d.Pos.map(lg[k]).values
        base += d[vol].values * pts * (d[num].values + w[k] * L) / (d[den].values + w[k])
    d['base'] = base

    # ---- evidence: realised points update the prior, then one calibration per position
    p2 = np.zeros(len(d))
    for p in POS:
        m = (d.Pos == p).values
        s = P['stage2'][p]
        ev = (d.FPts.values[m] + s['k'] * base[m]) / (d.GP.values[m] + s['k'])
        p2[m] = s['a'] + s['b'] * ev
    # A player with no games has no evidence and no volume; the calibration intercept
    # alone would hand him points for nothing.
    d['p2'] = np.where(d.GP.values > 0, np.maximum(p2, 0.0), 0.0)

    # ---- matchup: one multiplier
    d['Opp'], d['Home'], d['OppRank'] = None, True, np.nan
    if fixtures is not None:
        d['Opp'] = d.Team.map(fixtures.opp)
        d['Home'] = d.Team.map(fixtures.home)
        d['OppRank'] = d.Team.map(fixtures['rank'])
    M = P['matchup']
    x_d = (d.Opp.map(defense) if defense is not None else pd.Series(np.nan, index=d.index)) \
        .astype(float).fillna(0.0).values
    x_m = np.full(len(d), np.nan)
    if market:
        imp = d.Team.map(market).astype(float)
        lgi = float(np.mean(list(market.values())))
        if scoring is not None:
            pts_b = d.Team.map(scoring.pts_b).fillna(0.0)
            tgp = d.Team.map(scoring.tgp).fillna(0.0)
        else:
            pts_b, tgp = 0.0, 0.0
        own = (pts_b + P['kt'] * lgi) / (tgp + P['kt'])
        x_m = (imp / own - 1).values
    have = ~np.isnan(x_m)
    xm0 = np.where(have, x_m, 0.0)
    joint = (1 + M['def_joint'] * x_d + M['mkt'] * np.minimum(xm0, M['knot'])
             + M['mkt_top'] * np.maximum(xm0 - M['knot'], 0.0))
    mult = np.clip(np.where(have, joint, 1 + M['def_only'] * x_d), 0.4, 1.6)
    d['x_m'], d['x_d'], d['mult'] = x_m, x_d, mult
    d['proj'] = d.p2 * mult
    if fixtures is not None:
        d.loc[d.Opp.isna(), 'proj'] = np.nan            # bye: no projection

    # ---- spread: what players projected like this one actually did
    d['floor'], d['ceil'], d['p25'], d['p75'] = np.nan, np.nan, np.nan, np.nan
    for p in POS:
        m = (d.Pos == p).values
        D = P['spread'][p]
        sc = np.maximum(D['c0'] + D['c1'] * d.proj.values[m], 0.5)
        for col, q in (('floor', '0.1'), ('p25', '0.25'), ('p75', '0.75'), ('ceil', '0.9')):
            d.loc[m, col] = np.maximum(d.proj.values[m] + sc * D['q'][q], 0.0)

    # ---- the published bar: weighted opportunity, unchanged from the first model
    pos = d.Pos.values
    d['des_g'], d['db_g'], d['tg_g'] = d.ru.values, d.pa.values, (d.Tgt / gp).values
    d['opp_carry'] = [d.ru.values[i] * OPP_WEIGHTS.get((pos[i], 'rush'), 0.0) for i in range(len(d))]
    d['opp_air'] = [d.tg_g.values[i] * OPP_WEIGHTS.get((pos[i], 'rec'), 0.0) if pos[i] != 'QB'
                    else d.pa.values[i] * OPP_WEIGHTS[('QB', 'pass')] for i in range(len(d))]

    # ---- replacement level and value over it
    rep = {}
    for p in POS:
        s = d[(d.Pos == p) & d.proj.notna()].proj.sort_values(ascending=False)
        k = pm.replacement_index(p)
        rep[p] = float(s.iloc[k - 1]) if len(s) >= k else (float(s.iloc[-1]) if len(s) else 0.0)
    d['VOR'] = d.proj - d.Pos.map(rep)
    if verbose:
        print('  replacement: ' + '  '.join('%s %.1f' % (p, rep[p]) for p in POS))
    return d, dict(replacement=rep, n=len(d), model='v2', params_cut=P.get('cut'))
