#!/usr/bin/env python3
"""The three streaming sections: widely available starts, a kicker, a defense.

    python streaming.py 7      # writes streaming.json

Widely available starts come straight off the logged board: players under a rostered
threshold whose projection still clears replacement at their position. Nothing new is
computed, so these carry the same accuracy record as the board itself.

The kicker is a fitted model, from fit_kicker.py. The defense is not, and is labelled
as a rule of thumb rather than dressed up as one.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as PATHS
import sys, json, re, os
import numpy as np, pandas as pd
from cfbproj import config, model, data, odds

SDV = PATHS.SDV
import run as R
import build_board_data as B          # reuses finished(), so both agree on who played

AVAIL = 50          # rostered percent at or under which a player counts as available
EDGE = 0.5          # value over replacement under which a name is not worth printing

# Fantrax exports kickers and defenses on their own tabs, so they arrive as separate
# files from the player export. They live in the project rather than in an uploads
# folder, so a new week is a copy rather than an edit to this file. The newest file at
# or before the week being built is used, which means a week with no fresh export
# falls back to last week's rather than crashing.
FANTRAX = 'data/fantrax'


def _export(kind, week):
    """Newest data/fantrax/<kind>-wk<NN>.csv at or before this week."""
    import glob
    found = {}
    for p in glob.glob(os.path.join(FANTRAX, f'{kind}-wk*.csv')):
        m = re.search(r'wk0*(\d+)\.csv$', os.path.basename(p))
        if m:
            found[int(m.group(1))] = p
    ok = [w for w in found if w <= week]
    if not ok:
        raise SystemExit(
            f'No {kind} export for week {week} or earlier in {FANTRAX}/.\n'
            f'  Export the {kind} tab from Fantrax and save it as '
            f'{FANTRAX}/{kind}-wk{week:02d}.csv')
    w = max(ok)
    if w != week:
        print(f'  {kind}: no week-{week} export, using week {w} '
              f'({os.path.basename(found[w])})')
    return found[w]


def num(s):
    return pd.to_numeric(pd.Series(s).astype(str).str.replace(',', '').str.rstrip('%'),
                         errors='coerce')


def implied_table(week):
    """Team -> implied points for this week.

    Same order of preference as the board in run.py, so the kicker and defense picks
    are built from the same numbers the player projections were: a live odds-API pull
    first, then a hand-assembled table, then CFBD's opening numbers.
    """
    import glob
    # Newest pull wins. Sorting ascending and returning on the first match read the
    # oldest file for the week, which meant the board and the streaming picks could be
    # built from lines a day apart without anything saying so.
    for p in sorted(glob.glob('data/odds/wk*.json'), reverse=True):
        m = re.search(r'wk0*(\d+)_', os.path.basename(p))
        if m and int(m.group(1)) == week:
            g = odds.consensus(p)
            t, _, _ = odds.implied_points(g, strict=False)
            print(f'  implied: live pull {os.path.basename(p)}')
            return dict(zip(t.Team, t.implied))
    asm = f'data/odds/wk{week:02d}_assembled.parquet'
    if os.path.exists(asm):
        a = pd.read_parquet(asm).drop_duplicates('Team')
        print(f'  implied: assembled table, {len(a)} teams')
        return dict(zip(a.Team, a.implied))
    d = pd.read_parquet('data/odds/cfbd_2026.parquet')
    d = d[d.week == week]
    print(f'  implied: CFBD opening numbers, {len(d)} teams')
    return dict(zip(d.Team, d.implied))


def kicker(week, imp, done):
    """K = a + b*prior + c*(implied - mean), fit leave-one-season-out on 2014-2025.

    The prior is the kicker's own points per game this season, shrunk toward the league
    mean by two games, which is what the fit used. Teams whose game is over, and teams
    with no line, are dropped rather than guessed at.
    """
    f = json.load(open('fits/kicker.json'))
    k = pd.read_csv(_export('kickers', week))
    k['fpts'] = num(k['FPts'])
    k['fpg'] = num(k['FP/G']); k['gp'] = num(k['GP']); k['ros'] = num(k['Ros'])
    k = k[(k.gp > 0) & k.fpg.notna() & ~k.Team.isin(done)].copy()
    # One kicker per team, the one with the points. The export carries every walk-on
    # who has attempted a kick, and leaving them in drags the league mean down to 4.0
    # and hands a backup with one good game a projection off his team's line.
    k = k.sort_values('fpts', ascending=False).drop_duplicates('Team')
    mu = float((k.fpg * k.gp).sum() / k.gp.sum())
    k['prior'] = (k.fpg * k.gp + mu * 2.0) / (k.gp + 2.0)
    k['implied'] = k.Team.map(imp)
    k = k.dropna(subset=['implied'])
    # the fit is a straight line; past the top of what it was fit on it gets clipped
    k['imp_used'] = k.implied.clip(upper=f['implied_p99'])
    k['clipped'] = k.implied > f['implied_p99']
    k['proj'] = (f['intercept'] + f['slope'] * k.prior
                 + f['implied'] * (k.imp_used - f['implied_mean']))
    k['bye'] = k.Opponent.astype(str).str.contains('Bye')
    k = k[~k.bye]
    k['opp'] = k.Opponent.astype(str).str.replace(r'\s*\(\d+\w*\).*', '', regex=True).str.strip()
    return k.sort_values('proj', ascending=False), mu, f


def defense(week, imp, done):
    """A defense and special teams projection that weighs the unit against the matchup.

    Sorting on the opponent's implied points alone put a 13.8-a-game unit ahead of a
    30.8-a-game one over two points of opponent total, which is plainly wrong. The
    weight between the two is now measured rather than chosen, in fit_defense.py, by a
    chain of two fitted links: one point of opponent implied moves points allowed by
    0.99, and one point allowed moves fantasy points by -0.60, so a point of opponent
    total is worth about 0.59 fantasy points to a defense. A separate cross-sectional
    estimate off this season's schedules independently says 0.67, which is close enough
    to trust the order of magnitude and not the third decimal.

    Two things then happen to a unit's own average, in this order. It is adjusted for
    the schedule it has already faced at the same exchange rate, so a defense fattened
    on weak offenses is marked back down and one that has played nobody but good
    offenses is credited. Then it is shrunk toward the league by two games, because six
    games is not many. Only after that is this week's matchup added.

    Special teams is already inside this number: the Fantrax position is D/ST and return
    yards and return touchdowns score to it. Return touchdowns are also the least
    repeatable thing a unit does, so a season average leaning on one will be too high
    here, and nothing in this corrects for that.
    """
    f = json.load(open('fits/defense.json'))
    rate = f['rate']
    d = pd.read_csv(_export('defense', week))
    d['fpg'] = num(d['FP/G']); d['gp'] = num(d['GP']); d['ros'] = num(d['Ros'])
    d['bye'] = d.Opponent.astype(str).str.contains('Bye')
    d = d[(d.gp >= 4) & ~d.bye & d.fpg.notna()].copy()

    faced = schedule_faced()
    d = d.merge(faced, left_on='Player', right_index=True, how='inner')
    mu_faced, league = float(f['faced_mean']), float(f['league_fpg'])
    d['adj'] = d.fpg - rate * (d.faced - mu_faced)
    d['unit'] = (d.adj * d.gp + league * 2.0) / (d.gp + 2.0)

    d['opp'] = d.Opponent.astype(str).str.replace(r'\s*\(\d+\w*\).*', '', regex=True).str.strip()
    d['opp_team'] = d.opp.str.lstrip('@')
    d['opp_implied'] = d.opp_team.map(imp)
    d = d[~d.opp_team.isin(done)].dropna(subset=['opp_implied'])
    d['proj'] = d.unit + rate * (d.opp_implied - mu_faced)
    return d.sort_values('proj', ascending=False), f


def schedule_faced():
    """Average implied points of the offenses each defense has already played."""
    A = pd.read_parquet(f'{SDV}/player_stats/parquet/player_stats_2026.parquet',
                        columns=['game_id', 'week', 'team', 'opponent'])
    s = A.groupby(['game_id', 'team']).agg(week=('week', 'max'),
                                           opponent=('opponent', 'first')).reset_index()
    nm = {}
    for ab, v in odds.SCHOOLS.items():
        nm[v if isinstance(v, str) else v[0]] = ab
    s['opp_ab'] = s.opponent.map(nm)
    C = pd.read_parquet('data/odds/cfbd_2026.parquet')[['Team', 'week', 'implied']]
    s = s.merge(C.rename(columns={'Team': 'opp_ab'}), on=['opp_ab', 'week'], how='inner')
    return s.groupby('team').implied.mean().rename('faced')


def defense_stream(d, min_gp=4):
    """The best unit on the metric, full stop.

    No rostered filter. Whether a defense is widely owned is a fact about other
    people's leagues, not about how many points it will score, and filtering on it
    produced a pick whose whole case was a schedule adjustment while the actual best
    unit on the board sat four points clear of it. The availability column stays in
    the table so the ownership is visible; it just no longer decides anything.
    """
    p = d[d.gp >= min_gp]
    return None if not len(p) else p.iloc[0]


if __name__ == '__main__':
    week = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    D = json.load(open('board_data.json'))
    board = pd.read_csv(f'board_week{week:02d}.csv')
    sc, lu, pm, logs, snaps, H = R._setup()
    cum = data.load(snaps[-1])
    board = board.merge(cum[['ID', 'Opponent']], on='ID', how='left')
    done = B.finished(board)
    b = board[~board.Team.isin(done)].copy()
    # Same injury rule as the board: a player who will not play is not an available
    # start, and recommending one is worse than recommending nobody.
    inj, _ = B.injuries()
    b['inj'] = b.Player.map(lambda n: (inj.get(n) or {}).get('status'))
    hurt = sorted(b[b.inj.isin(B.DROP_WEEK)].Player)
    if hurt:
        print('  injured, not startable: %s' % ', '.join(hurt))
    b = b[~b.inj.isin(B.DROP_WEEK)]
    rep = D['rep_w']
    b['VOR'] = b.proj - b.Pos.map(rep)

    # A player exactly at replacement is not a recommendation, so the list stops where
    # the edge stops. Note what this leaves: the best available player this week is
    # +2.5, inside the model's own three-point tie threshold, so nothing on waivers is
    # a must-start. The sheet says so rather than dressing marginal names up as one.
    av = b[(b.Rostered <= AVAIL) & (b.VOR >= EDGE)].sort_values('VOR', ascending=False)
    print(f'{len(av)} available starts at or under {AVAIL}% rostered')
    starts = [dict(p=r.Player, t=r.Team, pos=r.Pos,
                   opp=('' if r.Home else '@') + str(r.Opp),
                   v=round(float(r.proj), 1), vor=round(float(r.VOR), 1),
                   ros=int(r.Rostered),
                   **({'inj': r.inj} if isinstance(r.inj, str) else {}))
              for _, r in av.iterrows()]
    for s in starts:
        print('  %-22s %-7s %-3s %-8s %5.1f  +%.1f  %3d%%'
              % (s['p'], s['t'], s['pos'], s['opp'], s['v'], s['vor'], s['ros']))

    imp = implied_table(week)
    print(f'\n{len(imp)} teams with a line this week')

    K, kmu, kf = kicker(week, imp, done)
    print('\nkickers, league mean %.2f/g, model corr %.3f vs %.3f for the own average'
          % (kmu, kf['corr_imp'], kf['corr_own']))
    print(K.head(8)[['Player', 'Team', 'opp', 'fpg', 'implied', 'proj', 'ros']]
          .round(2).to_string(index=False))
    # same rule as the defense: the best one, whoever happens to own him
    kav = K
    print('  pick: %s (%d%% rostered)' % (kav.iloc[0].Player, kav.iloc[0].ros))

    DF, dfit = defense(week, imp, done)
    print('\ndefense and special teams metric (one point of opponent line = %.3f '
          'fantasy points):' % dfit['rate'])
    print(DF.head(10)[['Player', 'opp', 'fpg', 'faced', 'unit', 'opp_implied', 'proj',
                       'ros']].round(1).to_string(index=False))
    pick = defense_stream(DF)
    print('  stream pick: %s' % ('none' if pick is None else
          f'{pick.Player} vs {pick.opp}, opp implied {pick.opp_implied}, {pick.ros}% rostered'))

    out = dict(
        avail_cut=AVAIL,
        avail_edge=EDGE,
        best_vor=round(float(av.VOR.max()), 1) if len(av) else 0.0,
        tie=3.0,
        starts=starts,
        kicker=[dict(p=r.Player, t=r.Team, opp=r.opp, fpg=round(float(r.fpg), 1),
                     implied=round(float(r.implied), 1), proj=round(float(r.proj), 1),
                     ros=int(r.ros)) for _, r in K.head(6).iterrows()],
        kicker_pick=(lambda r: dict(p=r.Player, t=r.Team, opp=r.opp,
                                    fpg=round(float(r.fpg), 1),
                                    implied=round(float(r.implied), 1),
                                    proj=round(float(r.proj), 1), ros=int(r.ros))
                     )(kav.iloc[0]) if len(kav) else None,
        kicker_fit=kf,
        defense=[dict(p=r.Player, opp=r.opp, opp_implied=round(float(r.opp_implied), 1),
                      fpg=round(float(r.fpg), 1), faced=round(float(r.faced), 1),
                      unit=round(float(r.unit), 1), proj=round(float(r.proj), 1),
                      ros=int(r.ros)) for _, r in DF.head(8).iterrows()],
        defense_fit=dfit,
        defense_avail=[dict(p=r.Player, opp=r.opp,
                            opp_implied=round(float(r.opp_implied), 1),
                            fpg=round(float(r.fpg), 1), unit=round(float(r.unit), 1),
                            proj=round(float(r.proj), 1), ros=int(r.ros))
                       for _, r in DF[DF.ros <= AVAIL].head(5).iterrows()],
        defense_pick=None if pick is None else dict(
            p=pick.Player, opp=pick.opp, opp_implied=round(float(pick.opp_implied), 1),
            fpg=round(float(pick.fpg), 1), unit=round(float(pick.unit), 1),
            proj=round(float(pick.proj), 1), ros=int(pick.ros)),
        defense_best=dict(p=DF.iloc[0].Player, opp=DF.iloc[0].opp,
                          opp_implied=round(float(DF.iloc[0].opp_implied), 1),
                          fpg=round(float(DF.iloc[0].fpg), 1),
                          unit=round(float(DF.iloc[0].unit), 1),
                          proj=round(float(DF.iloc[0].proj), 1), ros=int(DF.iloc[0].ros)),
    )
    json.dump(out, open('streaming.json', 'w'), indent=1)
    print('\nwrote streaming.json')
