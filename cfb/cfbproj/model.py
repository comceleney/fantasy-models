#!/usr/bin/env python3
"""Projections. The model proper.

What it does, in one line: it counts a player's chances rather than his points, prices
each chance at what that kind of chance is worth, adjusts for the defense he is about
to face, and measures the result against the worst player you could be forced to start
at his position in this specific league format.

Rebuilt 2026-11-09. See config.py for which constants are documented, which were
re-derived from the user's exports, and which are reconstructions.
"""
import numpy as np
import pandas as pd

from .config import (CATCH_RATE, DEF_COEF, DEF_PRIOR_GAMES, DEF_RANK_COEF,
                     OPP_WEIGHTS, PARAMS, SCORING)

POS = ('QB', 'RB', 'WR', 'TE')


# ----------------------------------------------------------------- defense ratings
def defense_ratings(logs, prior=DEF_PRIOR_GAMES):
    """Rate every defense by what it allowed versus what those players did elsewhere.

    The leave-one-out construction is the point. Rating a defense by the raw points it
    allowed confuses the defense with its schedule: a unit that played three bad
    offenses looks elite. Here each player-game against a defense is compared with
    that same player's average in his OTHER games, so the schedule cancels out.

    Returned in standard deviations across defenses, so the number carries the same
    meaning in any week and any league, which is what the fitted coefficient expects.
    """
    g = logs[(logs.GP == 1) & logs.Pos.isin(POS)].copy()
    opp = _opponent_of(g)
    g['vs'] = g.index.map(opp)
    g = g.dropna(subset=['vs'])
    # Only rate defences that are themselves in the league's team list. FCS opponents
    # appear in the fixture column but field no rostered players, so they accumulate a
    # handful of player-games and produce wild ratings that then get applied to a real
    # matchup. Elon at 18 player-games rated -4.9 SD before this filter.
    g = g[g.vs.isin(set(logs.Team.dropna().unique()))]
    # Each player's own baseline, excluding the game being judged.
    tot = g.groupby('ID').FP.transform('sum')
    cnt = g.groupby('ID').FP.transform('count')
    g = g[cnt > 1].copy()
    g['expected'] = (tot - g.FP) / (cnt - 1)
    g['resid'] = g.FP - g.expected
    agg = g.groupby('vs').agg(raw=('resid', 'mean'), n=('resid', 'size'))
    # Shrunk toward neutral by games seen, then standardized.
    agg['shrunk'] = agg.raw * agg.n / (agg.n + prior)
    sd = agg.shrunk.std(ddof=0)
    agg['sd'] = 0.0 if not sd or np.isnan(sd) else agg.shrunk / sd
    return agg


def _opponent_of(g):
    """Map each played row to the defense it faced, from that week's fixture list.

    The export states a team's NEXT opponent, so a game log recovered for week w
    carries the week w+1 matchup. The opponent actually faced in week w therefore has
    to come from the previous snapshot's fixture column, which game_logs preserves per
    row as the Opponent of the row's own week.
    """
    import re
    out = {}
    for i, r in g[['Team', 'Opponent']].iterrows():
        o = str(r.Opponent)
        m = re.match(r'\s*@?([A-Za-z0-9&.\'\- ]+?)\s*\(\d+', o)
        out[i] = m.group(1).strip() if m else np.nan
    return out


# ------------------------------------------------------------------- recency blend
def recent_volume(logs, pm=PARAMS):
    """Per-game volume over the last few games, for blending against the season rate.

    Volume only. Efficiency is deliberately excluded: the archive fitting found that
    blending recent efficiency made projections worse, which is the same finding as
    the heavy shrinkage priors from a different direction.
    """
    g = logs[logs.GP == 1].sort_values(['ID', 'Week'])
    tail = g.groupby('ID').tail(pm.recency_games)
    return tail.groupby('ID').agg(r_des=('des', 'mean'), r_db=('db', 'mean'),
                                  r_tg=('Tgt', 'mean'), r_n=('GP', 'size'))


# ---------------------------------------------------------------------- projection
def _shrink(num, den, league_rate, w):
    """Bayesian shrinkage of a rate toward a league value, weighted in opportunities."""
    return (num + w * league_rate) / np.maximum(den + w, 1e-9)


def project(cum, logs, sc=SCORING, pm=PARAMS, defense=None, fixtures=None,
            recent=None, market=None, def_weight=None, rank_weight=DEF_RANK_COEF,
            verbose=False):
    """Project every player for the coming week. Returns a frame with proj and VOR."""
    d = cum[cum.Pos.isin(POS)].copy()
    gp = d['GP'].clip(lower=1)

    # ---- volume per game, season rate blended with recent form
    des_g, db_g, tg_g = d.des / gp, d.db / gp, d.Tgt / gp
    if recent is not None:
        r = d.ID.map(recent.r_des), d.ID.map(recent.r_db), d.ID.map(recent.r_tg)
        n = d.ID.map(recent.r_n).fillna(0)
        have = n > 0
        des_g = np.where(have, (1 - pm.recency_rush) * des_g + pm.recency_rush * r[0].fillna(des_g), des_g)
        db_g = np.where(have, (1 - pm.recency_pass) * db_g + pm.recency_pass * r[1].fillna(db_g), db_g)
        tg_g = np.where(have, (1 - pm.recency_targ) * tg_g + pm.recency_targ * r[2].fillna(tg_g), tg_g)
    des_g, db_g, tg_g = map(lambda x: np.asarray(x, float), (des_g, db_g, tg_g))

    # ---- the QB volume bump, normalized toward the share a starter actually holds
    team_db = d.groupby('Team').db.transform('sum')
    share = np.where(team_db > 0, d.db / np.maximum(team_db, 1e-9), 0.0)
    vb = np.where((d.Pos.values == 'QB') & (share >= pm.qb_share_floor),
                  np.clip(pm.qb_share_target / np.maximum(share, 0.01),
                          1.0, pm.qb_volume_cap), 1.0)
    db_g, des_g = db_g * vb, np.where(d.Pos.values == 'QB', des_g * vb, des_g)

    # ---- efficiency, shrunk toward the position average by the fitted priors
    P, pos = pm.priors, d.Pos.values
    lg = {}
    for p in POS:
        m = d.Pos == p
        lg[p] = dict(
            ypc=_safe(d.loc[m, 'des_yd'].sum(), d.loc[m, 'des'].sum(), 4.5),
            ypa=_safe(d.loc[m, 'YDS-Pa'].sum(), d.loc[m, 'PA-ATT'].sum(), 7.5),
            ypr=_safe(d.loc[m, 'YDS-RC'].sum(), d.loc[m, 'REC'].sum(), 12.0),
            tdru=_safe(d.loc[m, 'TDRu'].sum(), d.loc[m, 'des'].sum(), 0.03),
            tdrc=_safe(d.loc[m, 'TD-Rc'].sum(), d.loc[m, 'REC'].sum(), 0.08),
            tdpa=_safe(d.loc[m, 'TD-Pa'].sum(), d.loc[m, 'PA-ATT'].sum(), 0.055),
            intr=_safe(d.loc[m, 'Int'].sum(), d.loc[m, 'PA-ATT'].sum(), 0.022),
            fum=_safe(d.loc[m, 'FL'].sum(), d.loc[m, 'des'].sum() + d.loc[m, 'REC'].sum(), 0.01))
    # The league rates above are computed from this season's pool alone, which is a
    # noisy stand-in for the 13-season fit the documented opportunity weights came
    # from. Left raw they imply 0.94 fantasy points per QB carry against the
    # documented 0.746, which inflates every rushing quarterback by a quarter. So each
    # position's rates are scaled to reconcile with OPP_WEIGHTS, which makes an
    # average player's projection equal his weighted opportunity by construction and
    # keeps the published bar and the projection in the same currency.
    _calibrate(lg, sc)

    def rate(key, num, den):
        base = np.array([lg[p][key] for p in pos])
        return _shrink(d[num].values, d[den].values, base, P[key])

    ypc = rate('ypc', 'des_yd', 'des')
    ypa = rate('ypa', 'YDS-Pa', 'PA-ATT')
    ypr = rate('ypr', 'YDS-RC', 'REC')
    tdru = rate('tdru', 'TDRu', 'des')
    tdrc = rate('tdrc', 'TD-Rc', 'REC')
    tdpa = rate('tdpa', 'TD-Pa', 'PA-ATT')
    intr = rate('intr', 'Int', 'PA-ATT')

    # Receiving rates are per reception; targets convert at the documented catch rate.
    rec_g = tg_g * CATCH_RATE
    # Attempts, with sacks taken back out. The original published this as a QB's "air"
    # volume, and reporting dropbacks instead ran 5.3 a game high against the surviving
    # week-10 board, so the sack-netted figure is what gets carried forward.
    sack_rate = np.where(d.db.values > 0, d.Sk.values / np.maximum(d.db.values, 1e-9), 0.0)
    pa_g = db_g * (1 - sack_rate)
    db_g = pa_g

    d['base'] = (pa_g * ypa * sc.pass_yd + pa_g * tdpa * sc.pass_td
                 + pa_g * intr * sc.interception
                 + des_g * ypc * sc.rush_yd + des_g * tdru * sc.rush_td
                 + rec_g * ypr * sc.rec_yd + rec_g * tdrc * sc.rec_td)
    d['des_g'], d['db_g'], d['tg_g'] = des_g, db_g, tg_g

    # ---- weighted opportunity: the bar on the published sheet, already in points
    d['opp_carry'] = [des_g[i] * OPP_WEIGHTS.get((pos[i], 'rush'), 0.0) for i in range(len(d))]
    d['opp_air'] = [tg_g[i] * OPP_WEIGHTS.get((pos[i], 'rec'), 0.0)
                    if pos[i] != 'QB' else db_g[i] * OPP_WEIGHTS[('QB', 'pass')]
                    for i in range(len(d))]

    # ---- opponent adjustment
    d['mult'], d['OppRank'], d['Opp'], d['Home'] = 1.0, np.nan, None, True
    if fixtures is not None:
        fx = fixtures
        d['Opp'] = d.Team.map(fx.opp)
        d['Home'] = d.Team.map(fx.home)
        d['OppRank'] = d.Team.map(fx['rank'])
        # Ratings are keyed by Fantrax abbreviation, which is what Opp holds.
        dsd = d.Opp.map(defense.sd) if defense is not None else pd.Series(0.0, index=d.index)
        dsd = dsd.fillna(0.0)
        # DEF_COEF is documented at 0.106 per SD, but that was fit on ratings built from
        # a full season of player-games. Only weeks 7 onward survived the container
        # loss, and Fantrax exports season-to-date totals only, so the earlier
        # snapshots cannot be recovered and the leave-one-out rating now rests on three
        # weeks. Fitted against the surviving week-10 board it carries a coefficient of
        # -0.003, which is no signal at all, so it is held out rather than given a
        # weight the data does not support. The host's published rank is season-long and
        # does the work instead; fitted on the same board it comes out at 0.076 against
        # the documented 0.050.
        if def_weight is None:
            # The full-season ratings rebuilt from CFBD box scores carry the documented
            # coefficient. The thin snapshot-derived ones do not, and fitted to zero.
            def_weight = DEF_COEF if getattr(defense, 'attrs', {}).get('full_season') \
                else (0.0 if _thin(logs) else DEF_COEF)
        # The host's published rank is an independent read on the same quality, built
        # on full team defence stats including games this model never sees. A higher
        # rank number is a worse defence, so it pushes the projection up.
        rk = d['OppRank']
        rsd = ((rk - rk.mean()) / rk.std(ddof=0)).fillna(0.0) if rk.notna().any() else 0.0
        d['mult'] = 1.0 + def_weight * dsd + rank_weight * rsd
        d.loc[d.Opp.isna(), 'mult'] = np.nan        # bye: no projection
    # ---- market signal: a team's implied points from the betting line, used
    # team-relative, shrunk toward no adjustment and clipped. RECONSTRUCTED, and the
    # one layer that cannot be checked against the week-10 board, because the odds
    # pulls were lost with the container and the API serves only current lines.
    d['imp_mult'] = 1.0
    if market is not None and len(market):
        imp = d.Team.map(market)
        lo, hi = imp.mean(), imp.std(ddof=0)
        z = ((imp - lo) / hi).fillna(0.0) if hi and not np.isnan(hi) else 0.0
        k = 1.0 / (1.0 + pm.market_shrink)
        d['imp_mult'] = (1.0 + (k * 0.5 * z).clip(-pm.market_clip, pm.market_clip))
    # ---- per-position level, RECOVERED from the surviving week-10 board
    # The rebuilt rates reproduce volume almost exactly but sit at the wrong level by
    # position: quarterbacks came out 11% high and tight ends 9% low against the one
    # sample of the original model's output that survived. These factors are fitted on
    # that board, which makes them a reverse-engineering of the original rather than a
    # measurement of football, and they are the weakest link in the rebuild. They are
    # loaded from a file so they can be dropped the moment a refit on real data is
    # possible. Fifty players across four positions is a thin basis, and the tight end
    # factor rests on four of them.
    lvl = _pos_level()
    d['proj'] = d.base * d.mult * d.imp_mult * d.Pos.map(lvl).fillna(1.0)

    # ---- replacement level and value over it
    rep = {}
    for p in POS:
        s = d[(d.Pos == p) & d.proj.notna()].proj.sort_values(ascending=False)
        k = pm.replacement_index(p)
        rep[p] = float(s.iloc[k - 1]) if len(s) >= k else (float(s.iloc[-1]) if len(s) else 0.0)
    d['VOR'] = d.proj - d.Pos.map(rep)
    if verbose:
        print('  replacement: ' + '  '.join('%s %.1f' % (p, rep[p]) for p in POS))
    return d, dict(replacement=rep, n=len(d))


def _pos_level(path='fits/pos_level.json'):
    import json
    import os
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _thin(logs, need=5):
    """True when too few weeks of game log survive to rate defences leave-one-out."""
    return logs is None or logs.Week.nunique() < need


def _safe(num, den, fallback):
    den = float(den)
    return float(num) / den if den > 1e-9 else fallback


def _calibrate(lg, sc):
    """Scale each position's league efficiency to reconcile with OPP_WEIGHTS.

    OPP_WEIGHTS are fantasy points per opportunity, fitted on 13 seasons, and they are
    the most trustworthy numbers that survived the container loss. The per-rate league
    averages recomputed from one season of one league are not. Rather than let the
    noisier estimate set the level, each position's rates are multiplied by a single
    factor so that volume times league efficiency reproduces the documented value. The
    shrinkage then moves an individual player away from that anchor by however much
    his own sample earns, which is the behaviour the fitted priors describe.

    One factor per stream, so the split between yards and touchdowns inside a stream is
    left exactly as this season observed it.
    """
    for p in POS:
        if p == 'QB':
            streams = [('rush', ('ypc', 'tdru'), lambda L: L['ypc'] * sc.rush_yd + L['tdru'] * sc.rush_td),
                       ('pass', ('ypa', 'tdpa', 'intr'),
                        lambda L: L['ypa'] * sc.pass_yd + L['tdpa'] * sc.pass_td + L['intr'] * sc.interception)]
        else:
            streams = [('rush', ('ypc', 'tdru'), lambda L: L['ypc'] * sc.rush_yd + L['tdru'] * sc.rush_td),
                       ('rec', ('ypr', 'tdrc'),
                        lambda L: (L['ypr'] * sc.rec_yd + L['tdrc'] * sc.rec_td) * CATCH_RATE)]
        for name, keys, implied in streams:
            target = OPP_WEIGHTS.get((p, name))
            if target is None:
                continue
            cur = implied(lg[p])
            if cur > 1e-6:
                f = target / cur
                for k in keys:
                    lg[p][k] *= f


def season_defense(path='fits/defense_ratings_2026.parquet', before_week=None,
                   src='data/cfbd_player_games.parquet'):
    """Load the full-season defence ratings, optionally rebuilt to exclude a week.

    before_week refits from the raw box scores using only games earlier than that
    week, which is what validation needs: rating a defence partly on the game being
    predicted would flatter the model for a reason that has nothing to do with
    forecasting.
    """
    import pandas as pd
    from .config import DEF_PRIOR_GAMES
    if before_week is None:
        d = pd.read_parquet(path)
        d.attrs['full_season'] = True
        return d
    g = pd.read_parquet(src)
    g = g[(g.week < before_week) & g.FP.notna()].copy()
    tot = g.groupby('cfbd_id').FP.transform('sum')
    cnt = g.groupby('cfbd_id').FP.transform('count')
    g = g[cnt > 1].copy()
    g['expected'] = (tot - g.FP) / (cnt - 1)
    g['resid'] = g.FP - g.expected
    agg = g.groupby('opp').agg(raw=('resid', 'mean'), n=('resid', 'size'))
    ref = pd.read_parquet(path)
    name_to_abbrev = {v: k for k, v in ref.cfbd_name.items()}
    agg['abbrev'] = [name_to_abbrev.get(i) for i in agg.index]
    keep = agg[agg.abbrev.notna() & (agg.n >= 20)].copy()
    keep['shrunk'] = keep.raw * keep.n / (keep.n + DEF_PRIOR_GAMES)
    keep['sd'] = keep.shrunk / keep.shrunk.std(ddof=0)
    out = keep.reset_index().set_index('abbrev')[['opp', 'raw', 'n', 'shrunk', 'sd']]
    out = out.rename(columns={'opp': 'cfbd_name'})
    out.attrs['full_season'] = True
    return out
