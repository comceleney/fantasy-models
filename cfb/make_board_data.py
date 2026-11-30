#!/usr/bin/env python3
"""Assemble board_data.json, the single file the sheet and the web board both read.

Written 2026-11-09 to replace build_board_data.py, which reached for a calibration
file, a streaming model and an interval model that did not survive the container loss.
This produces exactly what make_pdf.py reads and nothing else, so the sheet can be
published while those three are rebuilt.

Everything here comes from the published forecast rather than from a fresh projection,
so what the sheet prints is what was logged before kickoff and the two cannot drift
apart.

  python make_board_data.py 11 --variant b
"""
import argparse
import datetime
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfbproj import data as D, forecast_log as FL

INJ = 'data/injuries.json'
# Statuses that take a player off the weekly board entirely, and off the
# rest-of-season board. A doubtful player who plays is a smaller error than a
# projection printed for someone who does not take the field.
# 'missed_last' is the data-only status: he missed his team's most recent game and that
# was not confirmed against reporting. It drops, because a start the model recommends
# for a player who is not playing costs more than a start it fails to recommend.
DROP_WEEK = {'season', 'benched', 'out', 'doubtful', 'missed_last'}
DROP_ROS = {'season'}
MARK = {'season': 'S', 'benched': 'B', 'out': 'O', 'doubtful': 'D',
        'questionable': 'Q', 'probable': 'P', 'downgrade': '!'}
ORDER = ['Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun', 'Mon']


def finished(cum, today=None):
    """Teams whose game has already kicked off, read from the fixture column.

    A projection for a game that has been played is worse than no projection, because
    it looks actionable. The day cut is deliberately conservative: on a Saturday only
    the midweek games come off, since Saturday kickoffs run from late morning to
    nearly midnight and this does not know the hour. Same on the fixture's own day,
    which is kept rather than cut.

    Fixed 2026-11-09. The football week runs Tuesday to Monday, so a Monday is the
    start of the next slate, not the end of the last one. The old default sent both
    Monday and Sunday to a cut of 1, which on a Monday marked that week's Tuesday
    games as already played: on this week's board that silently removed Western
    Michigan, Akron, Kent State, Bowling Green, Ohio and Miami (OH), every team in
    Tuesday's three MAC games, from a sheet published the day before they kicked off.
    Monday now cuts nothing and Sunday cuts the whole Tuesday-to-Saturday slate.
    """
    today = today or datetime.datetime.now()
    name = today.strftime('%a')
    cut = ORDER.index(name) if name in ('Wed', 'Thu', 'Fri', 'Sat', 'Sun') else 0
    out = set()
    for t, o in cum[['Team', 'Opponent']].dropna().drop_duplicates('Team').values:
        m = re.search(r'\b(Tue|Wed|Thu|Fri|Sat|Sun|Mon)\b', str(o))
        if m and ORDER.index(m.group(1)) < cut:
            out.add(t)
    return out


def injuries(path=INJ):
    if not os.path.exists(path):
        return {}, {}
    j = json.load(open(path))
    return {p['player']: p['status'] for p in j.get('players', [])}, j


REP_K = {'QB': 20, 'RB': 25, 'WR': 35, 'TE': 10}


def best_position(board, cum):
    """List a player eligible at two positions where he is worth more.

    Fantrax gives some players two positions (Connor Lair is RB,TE). The forecast values
    everyone at his primary position, which buries a running back with tight-end
    eligibility in the RB pile when he is a top tight end. Value is the projection
    minus the replacement level at the slot he would fill, so an eligible player is
    moved to whichever of his positions gives the bigger number. The projection itself
    does not change. Added 23 November 2026.
    """
    b = board.copy()
    if 'Position' not in b.columns:
        b = b.merge(cum[['ID', 'Position']], on='ID', how='left')
    b['prim_pos'] = b.Pos
    rep = {}
    for p, k in REP_K.items():
        s = b.loc[b.Pos == p, 'proj'].sort_values(ascending=False)
        rep[p] = float(s.iloc[k - 1]) if len(s) >= k else float(s.iloc[-1])
    # Only players with a real workload move. A listed QB with no snaps still gets about
    # six points from the QB calibration intercept, which is harmless at QB (far below
    # replacement) but would put him in the TE top ten. Fixed 23 November after Alex
    # Godavitarne (five catches all season, none since week 8) showed up 82nd.
    c = cum.drop_duplicates('ID').set_index('ID')
    num = lambda k: pd.to_numeric(c[k].astype(str).str.replace(',', ''), errors='coerce').fillna(0)
    g = num('GP').clip(lower=1)
    w = (0.482 * num('PA-ATT') + 0.8 * (num('RU-ATT') - num('Sk')).clip(lower=0) + 1.2 * num('REC')) / g
    opp = b.ID.map(w).fillna(0)
    for i, r in b[b.Position.astype(str).str.contains(',') & (opp >= 2)].iterrows():
        opts = [q for q in str(r.Position).split(',') if q in rep]
        best = max(opts, key=lambda q: r.proj - rep[q], default=r.Pos)
        if best != r.Pos and r.proj - rep[best] > r.VOR:
            b.at[i, 'Pos'], b.at[i, 'VOR'] = best, r.proj - rep[best]
            print('  moved %s %s -> %s (%.1f proj, value %+.1f)' % (r.Player, r.Pos, best, r.proj, r.proj - rep[best]))
    return b


def rows(board, cum, inj, played, drop, is_week, n=50):
    """Top n by value over replacement, with the already-played and out removed."""
    fpg = cum.set_index('Player')['FP/G'].to_dict()
    gp = cum.set_index('Player')['GP'].to_dict()
    out, rk = [], 0
    for _, r in board.sort_values('VOR', ascending=False).iterrows():
        st = inj.get(r.Player)
        if st in drop:
            continue
        if is_week and r.Team in played:
            continue
        rk += 1
        row = dict(rk=rk, p=r.Player, t=r.Team, pos=r.Pos,
                   v=round(float(r.proj), 1), vor=round(float(r.VOR), 1),
                   fpg=round(float(fpg.get(r.Player, 0) or 0), 1),
                   GP=int(gp.get(r.Player, 0) or 0))
        if is_week:
            row['Opp'] = r.Opp
            row['Home'] = bool(r.Home)
        if st:
            row['inj'] = st
        if 'opp_carry' in board.columns:
            row['opp'] = dict(carry=round(float(r.opp_carry), 2),
                              air=round(float(r.opp_air), 2),
                              n_carry=round(float(r.des_g), 1),
                              n_air=round(float(r.db_g if r.Pos == 'QB' else r.tg_g), 1))
        out.append(row)
        if rk >= n:
            break
    return out


def lines_provenance(week, folder='data/odds'):
    pat = os.path.join(folder, 'wk%02d_*.json' % week)
    files = sorted(glob.glob(pat), key=os.path.getmtime)
    if not files:
        return dict(kind='none', provider='none', teams=0, file='', pulled='')
    with open(files[-1]) as f:
        o = json.load(f)
    # 'kind' is what the sheet switches on when it says which source this week's lines
    # came from. Emitting only 'provider' made that test fall through to "there are no
    # betting lines on this board", which was false while the board was using them.
    return dict(kind='odds_api', provider='The Odds API',
                teams=int(o.get('n_games', 0)) * 2,
                file=os.path.basename(files[-1]), pulled=o.get('pulled_utc', ''))


def cfbd_coverage(path='data/team_games_2026.parquet'):
    """How much of this season the CFBD game results actually cover."""
    if not os.path.exists(path):
        return dict(team_games=0, weeks=0)
    d = pd.read_parquet(path, columns=['week'])
    return dict(team_games=int(len(d)), weeks=int(d.week.nunique()))


def resolve_variant(week, variant):
    """Which published forecast to draw, when the caller did not say.

    Added 2026-11-09. --variant defaulted to '' and the tag was built from it
    directly, so a week with a superseding revision silently drew the superseded one:
    week 11 had week11b, published half an hour later with the full-season defence
    ratings restored and a header saying it supersedes week11, and the board was built
    from week11 anyway. An explicit --variant still wins, including --variant '' for
    the base, so nothing here can override a deliberate choice.
    """
    if variant is not None:
        return variant
    found = sorted(m.get('variant', '') for m in FL.published() if m['week'] == week)
    if not found:
        raise SystemExit('no published forecast for week %d' % week)
    return found[-1]


def main(week, variant, final=False, live=None):
    variant = resolve_variant(week, variant)
    cum = D.current()
    logs = D.game_logs()
    tag = 'week%02d%s' % (week, variant)
    board = pd.read_csv('forecasts/%s.csv' % tag)
    # The forecast log only stores what it needs to grade, so the volume columns the
    # bar is drawn from come from the working board, joined on ID.
    full = pd.read_csv('board_week%02d.csv' % week)
    cols = [c for c in ('ID', 'opp_carry', 'opp_air', 'des_g', 'db_g', 'tg_g')
            if c in full.columns]
    board = board.merge(full[cols], on='ID', how='left')

    meta = json.load(open('forecasts/%s.json' % tag))
    v = FL.verify(dict(meta, _csv='forecasts/%s.csv' % tag))
    if not v['ok']:
        raise SystemExit('%s has been altered since publication; refusing to draw it'
                         % tag)

    inj, raw = injuries()
    played = finished(cum)
    if live:
        # A mid-week Fantrax export shows a score in the fixture column for games that
        # have kicked off ("Buff 17@Akr 9", "... F" when final), which is exact where the
        # day-of-week cut is only conservative.
        lv = pd.read_csv(live)
        played |= {t for t, o in lv[['Team', 'Opponent']].dropna().drop_duplicates('Team').values
                   if re.search(r'\d+@\S+ \d+', str(o))}
    board = best_position(board, cum)
    week_rows = rows(board, cum, inj, played, DROP_WEEK, True, n=80 if final else 50)
    week2 = []
    # Rest of season: no matchup, so the neutral projection is the base before the
    # opponent and market multipliers.
    ros = board.copy()
    if 'mult' in board.columns:
        # A forecast from the revised model carries its own matchup multiplier, so the
        # neutral projection is the published number with that multiplier taken out.
        ros['proj'] = ros.proj / ros['mult'].replace(0, np.nan)
        for p in ros.Pos.unique():
            m = ros.Pos == p
            k = {'QB': 20, 'RB': 25, 'WR': 35, 'TE': 10}.get(p, 20)
            s = ros.loc[m, 'proj'].sort_values(ascending=False)
            rep = float(s.iloc[k - 1]) if len(s) >= k else float(s.iloc[-1])
            ros.loc[m, 'VOR'] = ros.loc[m, 'proj'] - rep
    elif 'base' in full.columns:
        ros = ros.merge(full[['ID', 'base']], on='ID', how='left')
        ros['proj'] = ros.base.fillna(ros.proj)
        for p in ros.Pos.unique():
            m = ros.Pos == p
            k = {'QB': 20, 'RB': 25, 'WR': 35, 'TE': 10}.get(p, 20)
            s = ros.loc[m, 'proj'].sort_values(ascending=False)
            rep = float(s.iloc[k - 1]) if len(s) >= k else float(s.iloc[-1])
            ros.loc[m, 'VOR'] = ros.loc[m, 'proj'] - rep
    ros_rows = rows(ros, cum, inj, played, DROP_ROS, False)

    def rep_of(rws):
        out = {}
        for p in ('QB', 'RB', 'WR', 'TE'):
            s = [r for r in rws if r['pos'] == p]
            if s:
                out[p] = round(s[-1]['v'] - s[-1]['vor'], 1)
        return out

    out = dict(
        season=2026, week_no=week,
        week=week_rows, ros=ros_rows, week2=week2, final=bool(final),
        rep_w=rep_of(week_rows), rep_r=rep_of(ros_rows),
        lines=lines_provenance(week),
        dropped=sorted(played),
        injuries=len(inj), injury_checked=pd.Timestamp(json.load(open('data/injuries.json'))['checked_utc']).strftime('%-d %B'),
        injured_out=sorted(p for p, s in inj.items() if s in DROP_WEEK),
        # A dict, not a bare count: the sheet reads team_games and weeks off it.
        # Fixed 2026-11-09. This counted Fantrax player-games and reported them in a
        # sentence crediting CollegeFootballData for team-games, and the week count
        # came off a frame with no week column, so the sheet read "8,515 team-games
        # across 0 weeks". Both now come from the CFBD file the sentence names.
        backfill=cfbd_coverage(),
        stamp=dict(published=meta['published_utc'], sha=meta['sha256'],
                   rows=meta['rows'], variant=variant,
                   rebuilt=meta.get('rebuilt_model', False)))
    json.dump(out, open('board_data.json', 'w'))
    print('board_data.json written from %s (sha %s...%s, verified intact)'
          % (tag, meta['sha256'][:8], meta['sha256'][-8:]))
    print('  week rows %d, ros rows %d' % (len(week_rows), len(ros_rows)))
    print('  replacement week: %s' % out['rep_w'])
    print('  already played: %d teams | off for injury: %d'
          % (len(played), len(out['injured_out'])))
    print('  lines: %s, %s' % (out['lines']['provider'], out['lines']['file']))
    return out


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('week', type=int)
    a.add_argument('--live', help='a mid-week Fantrax players export, to mark games already kicked off')
    a.add_argument('--final', action='store_true',
                   help='last week of the season: the second table is this week 51-100, '
                        'since a rest-of-season ranking has nothing left to rank')
    a.add_argument('--variant', default=None,
                   help="which published revision to draw; default is the newest for "
                        "that week. Pass --variant '' to force the base forecast.")
    g = a.parse_args()
    main(g.week, g.variant, g.final, g.live)
