#!/usr/bin/env python3
"""Weekly workflow.

  python run.py validate              rebuild calibration + the benchmark report
  python run.py board --week 7        build this week's board and publish it to the log
  python run.py grade --week 7        score a published week once results are in
  python run.py record                print the public track-record table

Drop each new Fantrax player export into data/snapshots/. The order is worked out
from the files, so nothing needs editing week to week.
"""
import argparse, json, sys, os
import pandas as pd, numpy as np
from cfbproj import config, data, model, benchmark, history, forecast_log as FL

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
# v1 workflow, kept for the record. It expects a league dict (scoring, lineup,
# params) that v2 replaced with config.SCORING and config.PARAMS; use publish_v2.py.
LEAGUE = getattr(config, 'LEAGUE', None)
CAL_PATH = 'calibration.json'

def snapshots():
    """Every cumulative export in data/snapshots/, ordered oldest to newest.

    Order is worked out from the files themselves: a later cumulative export always
    has more total games played across the league than an earlier one. So you drop
    each week's export into the folder and never maintain a list by hand.
    """
    folder = os.path.join(DATA_DIR, 'snapshots')
    if not os.path.isdir(folder):
        sys.exit(f'No data folder found.\n  Expected: {folder}\n'
                 '  Create it and put your Fantrax player exports (.csv) inside.')
    files = [os.path.join(folder, f) for f in os.listdir(folder)
             if f.lower().endswith('.csv')]
    if not files:
        sys.exit(f'No .csv files in {folder}. Add your Fantrax player exports there.')
    ranked = []
    for f in files:
        try:
            d = data.load(f)
        except Exception as e:
            print(f'  skipping {os.path.basename(f)}: {e}'); continue
        need = {'GP', 'Prim Pos', 'PA-ATT', 'Tgt', 'RU-ATT', 'FPts', 'Opponent'}
        missing = need - set(d.columns)
        if missing:
            print(f'  skipping {os.path.basename(f)}: not a player export '
                  f'(no {", ".join(sorted(missing))} column). Kicker and defense '
                  f'exports belong outside this folder.')
            continue
        if not (d['Prim Pos'].isin(['QB', 'RB', 'WR', 'TE']).any()):
            print(f'  skipping {os.path.basename(f)}: no offensive players in it')
            continue
        ranked.append((d.GP.sum(), f))
    if not ranked:
        sys.exit(f'No usable player exports in {folder}.')
    ranked.sort()
    return [f for _, f in ranked]

def history_table(pm):
    """Prior-season exports from data/history/, most recent first.

    Season totals, one file per season. Order matters: the newest prior season gets
    full weight and each older one half the previous. Filenames are sorted in reverse
    so names like s2025.csv, s2024.csv, s2023.csv order themselves correctly.
    """
    folder = os.path.join(DATA_DIR, 'history')
    if not os.path.isdir(folder):
        return None
    files = sorted((f for f in os.listdir(folder) if f.lower().endswith('.csv')),
                   reverse=True)
    if not files:
        return None
    paths = [os.path.join(folder, f) for f in files]
    print(f'Using {len(paths)} prior season(s) from data/history/ '
          f'(newest first): {", ".join(files)}')
    return history.build(paths, sack_yards=pm.sack_yards)

def week1_single():
    """Optional. A single-week export for the opening slate, which lets week 1 games
    carry an opponent. Without it the model loses week-1 opponents only."""
    p = os.path.join(DATA_DIR, 'week1-single.csv')
    return p if os.path.exists(p) else None

def _setup():
    sc, lu, pm = LEAGUE['scoring'], LEAGUE['lineup'], LEAGUE['params']
    snaps = snapshots()
    print(f'Using {len(snaps)} weekly exports from data/snapshots/:')
    for i, f in enumerate(snaps, 1):
        print(f'  {i}. {os.path.basename(f)}')
    logs = data.game_logs(snaps, sc, week1_single=week1_single())
    H = history_table(pm)
    return sc, lu, pm, logs, snaps, H

def _season_lines(season=2026, folder='data/odds'):
    """Every week of this season's lines, for walk-forward scoring. None if absent."""
    p = os.path.join(folder, f'cfbd_{season}.parquet')
    if not os.path.exists(p):
        return None
    return pd.read_parquet(p)[['Team', 'implied', 'week']]

def cmd_validate(a):
    sc, lu, pm, logs, snaps, H = _setup()
    L = None if getattr(a, 'no_lines', False) else _season_lines()
    print(f'  lines: {"none, scoring the pre-lines model" if L is None else str(L.week.nunique()) + " weeks on disk"}')
    rec = not getattr(a, 'no_recency', False)
    print('  recency: %s' % ('blended at %s' % pm.recency if rec else 'off'))
    raw = benchmark.walk_forward(snaps, logs, sc, pm, lu, H=H, lines=L, recency=rec)
    cal = model.fit_calibration(raw[['ID','Pos','proj']], raw[['ID','FP']])
    json.dump(cal, open(CAL_PATH,'w'), indent=1)
    v = benchmark.walk_forward(snaps, logs, sc, pm, lu, calibration=cal, H=H, lines=L,
                               recency=rec)
    v.to_csv('validation.csv', index=False)
    rec = data.reconcile(logs, snaps[-1], sc)
    bp, base = benchmark.board_precision(v, lu)
    report = dict(
        reconciliation=dict(players=rec['n'], games_match=rec['games_match'],
                            exact_points=rec['exact_points']),
        calibration=cal,
        accuracy=benchmark.accuracy(v),
        by_week=benchmark.by_week(v).to_dict('records'),
        by_sample_size=benchmark.by_sample_size(v).to_dict('records'),
        incremental_value=benchmark.incremental_value(v),
        board_precision=bp.to_dict('records'),
        base_rate_pct=base,
    )
    json.dump(report, open('benchmark_report.json','w'), indent=1, default=float)
    print(json.dumps(report['accuracy'], indent=1))
    print('\nboard precision (base rate %.1f%%):' % base)
    print(bp.pivot(index='top_n', columns='method', values='hit_rate').to_string())
    print('\nwrote calibration.json, validation.csv, benchmark_report.json')

def _lines_feature(pm, week, folder='data/odds', season=2026):
    """The implied-points feature for this week.

    Several sources, because they are good at different things. The season's earlier
    weeks come from the CFBD backfill, which covers games already played and is the
    only way to get a team's own average this early in the season. For the current
    week the order of preference is, best first:

      1. A live odds-API pull (wk<NN>_<date>.json), median across books, which is
         what the implied coefficient was fitted on.
      2. An assembled table (wk<NN>_assembled.parquet), hand-built from whatever
         was reachable. Weaker: usually one book, sometimes partial coverage. Its
         sidecar json records the sources and the caveat.
      3. CFBD's own same-week rows, which are opening numbers.

    With none of them on disk the model runs without the term, which is the
    pre-lines behaviour and not an error.
    """
    from cfbproj import odds
    import glob, re
    cur, hist, src = None, None, None

    back = os.path.join(folder, f'cfbd_{season}.parquet')
    if os.path.exists(back):
        d = pd.read_parquet(back)
        hist = d[d.week < week][['Team', 'implied', 'week']]
        same = d[d.week == week][['Team', 'implied', 'week']]
        if len(same):
            cur, src = same, f'cfbd_{season}.parquet opening numbers'

    asm = os.path.join(folder, f'wk{week:02d}_assembled.parquet')
    if os.path.exists(asm):
        a = pd.read_parquet(asm)
        if len(a):
            cur = a[['Team', 'implied']].drop_duplicates('Team')
            src = os.path.basename(asm)
            side = os.path.join(folder, f'assembled_wk{week:02d}.json')
            if os.path.exists(side):
                m = json.load(open(side))
                print(f'  lines: assembled table, {m.get("teams_with_line")} of '
                      f'{m.get("teams_on_slate")} teams on the slate, '
                      f'by source {m.get("by_source")}')

    for p in sorted(glob.glob(os.path.join(folder, 'wk*.json'))):
        m = re.search(r'wk0*(\d+)', os.path.basename(p))
        if not m or int(m.group(1)) != week:
            continue
        try:
            g = odds.consensus(p)
            t, _, _ = odds.implied_points(g, strict=False)
            cur = t[['Team', 'implied']].drop_duplicates('Team')
            src = os.path.basename(p)
            print(f'  lines: current week from {src} ({len(cur)} teams)')
        except Exception as e:
            print(f'  lines: could not read {os.path.basename(p)} ({e})')

    if cur is None or not len(cur):
        print('  lines: nothing on disk for this week, running without the term')
        return None
    f = odds.team_feature(cur, hist, pm)
    usable = sum(1 for v in f.values() if np.isfinite(v))
    nh = 0 if hist is None else hist.week.nunique()
    print(f'  lines: {len(cur)} teams this week from {src}, {nh} earlier week(s) '
          f'behind the team averages, {usable} teams with a usable adjustment '
          f'(the rest keep the full opponent weight)')
    return f

def cmd_board(a):
    sc, lu, pm, logs, snaps, H = _setup()
    cal = json.load(open(CAL_PATH)) if os.path.exists(CAL_PATH) else None
    cum = data.load(snaps[-1])
    rec = model.recent_volume(logs, pm)
    d, _ = model.project(cum, sc, pm, H=H, recent=rec)
    ratings = model.defense_ratings(logs, pm)
    imp = None if getattr(a, 'no_lines', False) else _lines_feature(pm, a.week)
    if imp is None and getattr(a, 'no_lines', False):
        print('  lines: switched off for this variant')
    b = model.weekly(d, cum.loc[d.index,'Opponent'], ratings, pm, cal, imp=imp)
    prev = cum.set_index('ID')
    hist = logs[logs.GP == 1].sort_values('Week')
    l3 = hist.groupby('ID').FP.apply(lambda x: x.tail(3).mean())
    b['fpg'] = b.ID.map(prev['FPts']/prev['GP'].replace(0, np.nan))
    b['last3'] = b.ID.map(l3); b['games'] = b.ID.map(prev['GP'])
    own = prev['Owner']; ros = prev['Rostered']
    b['Owner'] = b.ID.map(own); b['Rostered'] = b.ID.map(ros)
    rep = model.replacement_levels(b, lu)
    b['VOR'] = b.proj - b.Pos.map(rep)
    b = b.sort_values('VOR', ascending=False)
    b.to_csv(f'board_week{a.week:02d}.csv', index=False)
    print('replacement levels:', {k: round(v,1) for k,v in rep.items()})
    print(b.head(a.top)[['Player','Team','Pos','Opp','proj','VOR','Owner','Rostered']]
          .round(1).to_string(index=False))
    if a.publish:
        meta = FL.publish(b, a.week, variant=a.variant, note=a.note, logs=logs)
        print('\npublished:', meta)

def cmd_grade(a):
    sc, lu, pm, logs, snaps, H = _setup()
    print(json.dumps(FL.grade(a.week, logs, lu, 'forecasts', a.variant), indent=1))

def cmd_record(a):
    sc, lu, pm, logs, snaps, H = _setup()
    tr = FL.track_record(FL.published('forecasts'), logs, lu)
    cols = ['week','variant','scored','corr','rmse','bias','model_top30_hit',
            'season_fpg_top30_hit','last3_top30_hit','base_rate']
    cols = [c for c in cols if c in tr.columns]
    print(tr[cols].to_string(index=False))
    num = tr[tr.get('scored', 0) > 0]
    print('\nmeans:', {c: round(num[c].mean(), 2) for c in cols[3:]
                        if num[c].dtype.kind in 'fi'})
    tr.to_csv('track_record.csv', index=False)

p = argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(dest='cmd', required=True)
_v = sub.add_parser('validate')
_v.add_argument('--no-lines', action='store_true',
                help='score the model as it was before betting lines were added')
_v.add_argument('--no-recency', action='store_true',
                help='score the model as it was before recent-form blending')
_v.set_defaults(fn=cmd_validate)
b = sub.add_parser('board'); b.add_argument('--week', type=int, required=True)
b.add_argument('--top', type=int, default=50); b.add_argument('--publish', action='store_true')
b.add_argument('--variant', default='', help="suffix for a second forecast for the same week, e.g. b")
b.add_argument('--note', default='', help='recorded with the published forecast')
b.add_argument('--no-lines', action='store_true',
               help='build this variant without the betting-line term, which is how '
                    'a week with weak or missing lines gets a control to grade against')
b.set_defaults(fn=cmd_board)
g = sub.add_parser('grade'); g.add_argument('--week', type=int, required=True)
g.add_argument('--variant', default='')
g.set_defaults(fn=cmd_grade)
sub.add_parser('record').set_defaults(fn=cmd_record)
if __name__ == '__main__':
    a = p.parse_args(); a.fn(a)
