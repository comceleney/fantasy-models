"""Turn a published board into the JSON the PDF and the web board both read.

    python run.py board --week 7      # writes board_week07.csv, logs the forecast
    python build_board_data.py 7      # writes board_data.json
    python make_pdf.py                # writes board_week07.pdf

This reads the board file on disk rather than recomputing the projections. That is
deliberate. The forecast log fingerprints what was published, and a recompute days
later picks up whatever the lines endpoint says now, which is a different number
from the one that was logged before kickoff. Reading the file means the PDF, the web
board and the post all carry the same figures the grader will score, and the file is
checked against the logged SHA-256 before anything is drawn.

Teams whose game has already kicked off are dropped first. A published board is a
forecast, so a player whose game is over does not belong on it even though his row is
still in the logged file. The kickoff day comes from the Fantrax opponent string;
anything earlier in the fantasy week than today is finished. Dropping them also moves
the replacement levels, which is why it happens before those are computed rather than
after the top fifty is cut.
"""
import sys, json, re, os, hashlib, datetime
import pandas as pd
from cfbproj import config, model, data
import run as R

ORDER = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
INJ_PATH = 'data/injuries.json'
# What each status does to each board. The weekly board is a lineup tool, so anyone
# who will not play comes off it. The rest-of-season board is a trade and waiver tool,
# so only a season-ending injury removes a player; a doubtful tag this week says
# nothing about November, and a benched quarterback can win the job back.
DROP_WEEK = {'season', 'benched', 'out', 'doubtful'}
DROP_ROS = {'season'}
# The day has to be read from the kickoff field, not from anywhere in the string.
# "@ULMon (138th) Sat 7:00PM" contains "Mon" inside the opponent's name, and a bare
# search finds that first and calls a Saturday game a Monday one.
DAY = re.compile(r'\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+\d{1,2}:\d{2}')

def finished(board, today=None):
    """Teams whose game this week is already over, by kickoff day."""
    today = today or datetime.date.today()
    # The fantasy week opens Tuesday. On a Sunday or a Monday the board being built is
    # next week's and none of it has kicked off, so nothing is behind us: cut has to be
    # Tuesday's index, not today's. Reading today's index straight off ORDER put Sunday
    # at 6, which marked every Tuesday-through-Saturday game as already played and
    # emptied the board.
    name = today.strftime('%a')
    cut = ORDER.index(name) if name in ('Tue', 'Wed', 'Thu', 'Fri', 'Sat') else 1
    out = set()
    for t, op in board[['Team', 'Opponent']].drop_duplicates('Team').values:
        m = DAY.search(str(op))
        if not m:
            continue
        if 1 <= ORDER.index(m.group(1)) < cut:
            out.add(t)
    return out

def injuries(path=INJ_PATH):
    """Reported injuries, by player name.

    The model has no injury data and cannot get any: the Fantrax export carries no
    status column and the archive is box scores. So this file is the one place where a
    human fact overrides a projection, and every row carries a status, a date and a
    source rather than being an edit to a number.

    An absent file means none are known, which is not the same as none existing, and
    it says so out loud.
    """
    if not os.path.exists(path):
        print('  injuries: no file at %s, running with no injury data' % path)
        return {}, None
    j = json.load(open(path))
    d = {p['player']: p for p in j.get('players', [])}
    by = {}
    for p in d.values():
        by[p['status']] = by.get(p['status'], 0) + 1
    print('  injuries: %d reported, checked %s  (%s)'
          % (len(d), j.get('checked_utc', 'unknown'),
             ', '.join(f'{v} {k}' for k, v in sorted(by.items()))))
    return d, j


def latest_variant(week, out_dir='forecasts'):
    """The variant published most recently for this week, or None if none was.

    Defaulting to a hard-coded letter is how a sheet ends up drawn unverified: the
    letter that was right in week 7 is wrong in week 8, and the only symptom is one
    quiet line of output. So the default follows the log instead.
    """
    import glob, re
    best, when = None, ''
    for p in glob.glob(os.path.join(out_dir, f'week{week:02d}*.json')):
        m = re.match(rf'week{week:02d}([a-z]*)\.json$', os.path.basename(p))
        if not m:
            continue
        try:
            t = json.load(open(p)).get('published_utc', '')
        except Exception:
            continue
        if t >= when:
            best, when = m.group(1), t
    return best


def lines_provenance(week, folder='data/odds'):
    """Where this week's betting lines came from, and how many teams they cover.

    The sheet names its sources in print, so the count and the provider cannot be
    constants in the drawing code. Week 7 ran on a median-of-books odds-API pull of
    124 teams; week 8 ran on 68 teams scraped by hand. A sentence that says the first
    while the board was built from the second is a false claim on a sheet whose whole
    argument is that its claims are checkable.
    """
    import glob, re
    for p in sorted(glob.glob(os.path.join(folder, 'wk*.json'))):
        m = re.match(r'wk0*(\d+)_', os.path.basename(p))
        if not m or int(m.group(1)) != week:
            continue
        try:
            o = json.load(open(p))
            from cfbproj import odds as O
            t, _, _ = O.implied_points(O.consensus(o), strict=False)
            return dict(kind='odds_api', teams=int(t.Team.nunique()),
                        provider='The Odds API',
                        detail='median across books, pulled before kickoff',
                        file=os.path.basename(p))
        except Exception:
            continue

    asm = os.path.join(folder, f'wk{week:02d}_assembled.parquet')
    side = os.path.join(folder, f'assembled_wk{week:02d}.json')
    if os.path.exists(asm):
        n = int(pd.read_parquet(asm).Team.nunique())
        meta = json.load(open(side)) if os.path.exists(side) else {}
        return dict(kind='assembled', teams=n, provider='a scraped odds table',
                    detail=meta.get('caveat', ''),
                    by_source=meta.get('by_source', {}),
                    on_slate=meta.get('teams_on_slate'),
                    file=os.path.basename(asm))

    back = os.path.join(folder, f'cfbd_2026.parquet')
    if os.path.exists(back):
        d = pd.read_parquet(back)
        d = d[d.week == week]
        if len(d):
            return dict(kind='cfbd_opening', teams=int(d.Team.nunique()),
                        provider='the CollegeFootballData API',
                        detail='opening numbers', file=os.path.basename(back))
    return dict(kind='none', teams=0, provider=None, detail='no lines on disk')


def verify(week, variant, path):
    """Match the board against the logged fingerprint, or say plainly that it does not.

    Two legitimate states. A board rebuilt from the same inputs must match the logged
    forecast exactly, and a mismatch there is data drift, which is a bug. A board
    rebuilt mid-week on fresher lines WILL differ, and that is a refresh rather than a
    forecast: the logged version is still the one being graded. So a mismatch is
    reported as a refresh with the size of the drift measured, and the sheet says so
    rather than carrying a fingerprint it no longer matches.
    """
    meta = f'forecasts/week{week:02d}{variant}.json'
    if not os.path.exists(meta):
        print(f'  no forecast log for week{week:02d}{variant}, drawing unverified')
        return None
    m = json.load(open(meta))
    log = pd.read_csv(f'forecasts/week{week:02d}{variant}.csv')
    got = hashlib.sha256(open(f'forecasts/week{week:02d}{variant}.csv', 'rb').read()).hexdigest()
    assert got == m['sha256'], f'logged file has changed since publication\n  {got}\n  {m["sha256"]}'
    cur = pd.read_csv(path)
    j = log[['ID', 'proj', 'neutral']].merge(
        cur[['ID', 'proj', 'neutral']], on='ID', suffixes=('_log', '_cur'))
    assert len(j) == len(log), f'{path} is missing rows from the logged forecast'
    drift = max(float((j[f'{c}_log'] - j[f'{c}_cur']).abs().max())
                for c in ('proj', 'neutral'))
    if drift >= 5e-4:
        m['refresh'] = True
        m['drift'] = drift
        m['drift_mean'] = float((j['proj_log'] - j['proj_cur']).abs().mean())
        print(f'  REFRESH of week{week:02d}{variant}: rebuilt on newer inputs, '
              f'largest projection move {drift:.2f}, mean {m["drift_mean"]:.3f}. '
              f'The logged forecast is unchanged and is still the one graded.')
        return m
    print(f'  verified against week{week:02d}{variant}: {m["rows"]:,} rows, '
          f'{m["sha256"][:8]}…{m["sha256"][-8:]}, published {m["published_utc"]}')
    return m

def top(src, col, vcol, extra):
    x = src.dropna(subset=[col]).sort_values(vcol, ascending=False).head(50)
    out = []
    for i, (_, r) in enumerate(x.iterrows()):
        row = dict(rk=i + 1, p=r.Player, t=r.Team, pos=r.Pos, v=round(float(r[col]), 1),
                   vor=round(float(r[vcol]), 1), ros=int(r.Rostered))
        if isinstance(getattr(r, 'inj', None), str):
            row['inj'] = r.inj
        for k in extra:
            row[k] = bool(r[k]) if k == 'Home' else (int(r[k]) if k == 'GP' else r[k])
        out.append(row)
    return out



if __name__ == '__main__':
    week = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    # '' is a real variant name, so an explicit second argument of "" means the
    # primary. With no argument at all the most recently published variant wins.
    variant = sys.argv[2] if len(sys.argv) > 2 else latest_variant(week)
    if variant is None:
        sys.exit(f'Nothing published for week {week}. Run:\n'
                 f'  python run.py board --week {week} --publish')
    print(f'  drawing week {week}'
          f'{", variant " + variant if variant else ", the primary variant"}')
    sc, lu, pm, logs, snaps, H = R._setup()
    cal = json.load(open('calibration.json'))

    path = f'board_week{week:02d}.csv'
    b = pd.read_csv(path)
    meta = verify(week, variant, path)

    # Opponent string carries the kickoff day; the board file does not keep it.
    cum = data.load(snaps[-1])
    b = b.merge(cum[['ID', 'Opponent']], on='ID', how='left')

    # Rest of season runs off the opponent-neutral projection: future opponents are not
    # known, and neither are future betting lines, so neither adjustment belongs here.
    # This column is a per-game rate, not a season total.
    b['ros'] = [cal[p][0] + cal[p][1] * v if (p in cal and v == v) else v
                for p, v in zip(b.Pos, b.neutral)]

    done = finished(b)
    if done:
        print(f'  dropping {len(done)} team(s) already played: {", ".join(sorted(done))}')
    w = b[~b.Team.isin(done)].copy() if done else b.copy()

    inj, inj_meta = injuries()
    status = lambda df: df.Player.map(lambda n: (inj.get(n) or {}).get('status'))
    b['inj'] = status(b); w['inj'] = status(w)
    gone_w = sorted(w[w.inj.isin(DROP_WEEK)].Player)
    gone_r = sorted(b[b.inj.isin(DROP_ROS)].Player)
    if gone_w:
        print('  week board drops %d injured: %s' % (len(gone_w), ', '.join(gone_w)))
    if gone_r:
        print('  rest-of-season drops %d: %s' % (len(gone_r), ', '.join(gone_r)))
    w = w[~w.inj.isin(DROP_WEEK)]
    b = b[~b.inj.isin(DROP_ROS)].copy()

    # The two boards get different pools, and the difference is not cosmetic. This week
    # you cannot start a player whose game is over, so he leaves the pool and the weekly
    # replacement level moves with him. Rest of season he is available every remaining
    # week, so he stays, and that board's replacement level is computed over everyone.
    rep_w = model.replacement_levels(w, lu, col='proj')
    rep_r = model.replacement_levels(b, lu, col='ros')
    w['VOR'] = w.proj - w.Pos.map(rep_w)
    b['VOR_ros'] = b.ros - b.Pos.map(rep_r)
    b['GP'] = b['games']

    out = dict(week=top(w, 'proj', 'VOR', ['Opp', 'Home']),
               ros=top(b, 'ros', 'VOR_ros', ['GP']),
               rep_w={k: round(v, 1) for k, v in rep_w.items()},
               rep_r={k: round(v, 1) for k, v in rep_r.items()})
    out['dropped'] = sorted(done)
    out['injured_out'] = gone_w
    # The sheet reads the week from here rather than carrying its own constant, which
    # is how a week-8 board ends up with "WEEK 7" printed across the top of it.
    out['week_no'] = week
    out['season'] = 2026
    out['lines'] = lines_provenance(week)
    out['injuries'] = {k: v for k, v in inj.items()} if inj else {}
    if inj_meta:
        out['injuries_checked'] = inj_meta.get('checked_utc')
    if meta:
        out['stamp'] = dict(published=meta['published_utc'], rows=meta['rows'],
                            sha=meta['sha256'], label=meta['label'],
                            refresh=bool(meta.get('refresh')),
                            drift=meta.get('drift'), drift_mean=meta.get('drift_mean'),
                            rebuilt=datetime.datetime.now(
                                datetime.timezone.utc).strftime('%Y-%m-%d %H:%M'))
    json.dump(out, open('board_data.json', 'w'), separators=(',', ':'))
    print('wrote board_data.json')
