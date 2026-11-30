#!/usr/bin/env python3
"""The forecast log: a tamper-evident record of what was predicted, before kickoff.

This is the part of the project that cannot be reconstructed after the fact, and the
reason it exists. Anyone can publish rankings and then describe their hits. The only
defence against that is a record written before the games, which nobody can quietly
revise afterwards, and which is graded in public whether the week went well or not.

Weeks 2 through 10 of 2026 were lost when the working container was reclaimed on
2026-11-08. They are gone and cannot honestly be recreated, because anything written
now would be a prediction authored with knowledge of the result. The gap is recorded
in GAP below and reported by track_record(), so the missing weeks are always visible
rather than quietly skipped.

Each publish writes an immutable CSV of the projections plus a JSON header holding the
SHA-256 of that CSV, the UTC time, and the inputs the build used. Verification rehashes
the CSV: if a single projection has been altered since, the hash no longer matches.
"""
import datetime
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd

COLS = ['ID', 'Player', 'Team', 'Pos', 'Opp', 'Home', 'OppRank', 'proj', 'VOR',
        'floor', 'ceil', 'base', 'mult']

# Weeks whose forecasts existed and were lost. Never re-create these.
GAP = dict(season=2026, weeks=list(range(2, 11)),
           lost_utc='2026-11-08',
           reason='working container reclaimed; the log was the only copy. Boards for '
                  'weeks 9 and 10 survive as published PDFs, so the numbers readers '
                  'saw still exist, but the proof they were recorded before kickoff '
                  'does not.')


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def publish(board, week, variant='', note='', folder='forecasts', inputs=None,
            model=None):
    """Write an immutable forecast for a week. Refuses to overwrite.

    A forecast that can be rewritten is not a forecast, so an existing file for the
    same week and variant is an error rather than something to silently replace. Use a
    new variant letter to record a revised build alongside the original.
    """
    os.makedirs(folder, exist_ok=True)
    tag = 'week%02d%s' % (week, variant)
    csv_path = os.path.join(folder, tag + '.csv')
    json_path = os.path.join(folder, tag + '.json')
    if os.path.exists(csv_path):
        raise FileExistsError(
            '%s already published. Publishing a second forecast for the same week '
            'under the same name would destroy the first. Pass a variant.' % tag)

    keep = [c for c in COLS if c in board.columns]
    out = board[board.proj.notna()][keep].sort_values('VOR', ascending=False)
    out.to_csv(csv_path, index=False)

    meta = dict(
        season=2026, week=week, variant=variant, note=note,
        published_utc=datetime.datetime.utcnow().isoformat() + 'Z',
        rows=int(len(out)), sha256=_sha(csv_path), csv=os.path.basename(csv_path),
        inputs=inputs or {},
        rebuilt_model=True)
    if model:
        # A forecast from the revised model says so in its own header, so the two
        # models' records can never be pooled by accident when they are graded.
        meta['model'] = model
    else:
        meta['rebuild_note'] = (
            'Model rebuilt 2026-11-09 after the container loss. Reproduces '
            'the surviving week-10 board at r=0.88, mean absolute error '
            '1.98 points. Volume matches almost exactly; the opponent '
            'adjustment is weaker and the per-position levels are fitted to '
            'that board rather than measured. Not identical to the model '
            'that produced weeks 2-10.')
    with open(json_path, 'w') as f:
        json.dump(meta, f, indent=1)
    return meta


def published(folder='forecasts'):
    """Every published forecast, newest first, with its header."""
    out = []
    for p in sorted(glob.glob(os.path.join(folder, 'week*.json'))):
        with open(p) as f:
            m = json.load(f)
        m['_json'] = p
        m['_csv'] = os.path.join(folder, m['csv'])
        out.append(m)
    return sorted(out, key=lambda m: (m['week'], m.get('variant', '')))


def verify(meta_or_path, folder='forecasts'):
    """Rehash a published forecast and report whether it still matches."""
    m = meta_or_path
    if isinstance(m, str):
        with open(m) as f:
            m = json.load(f)
        m['_csv'] = os.path.join(folder, m['csv'])
    actual = _sha(m['_csv'])
    return dict(tag='week%02d%s' % (m['week'], m.get('variant', '')),
                ok=(actual == m['sha256']), expected=m['sha256'], actual=actual)


def verify_all(folder='forecasts'):
    rows = [verify(m, folder) for m in published(folder)]
    bad = [r for r in rows if not r['ok']]
    return rows, bad


def grade(week, logs, variant='', folder='forecasts'):
    """Score a published forecast against what happened. Never modifies the forecast."""
    tag = 'week%02d%s' % (week, variant)
    jp = os.path.join(folder, tag + '.json')
    if not os.path.exists(jp):
        raise FileNotFoundError('no published forecast for %s' % tag)
    with open(jp) as f:
        meta = json.load(f)
    meta['_csv'] = os.path.join(folder, meta['csv'])
    v = verify(meta, folder)
    if not v['ok']:
        raise ValueError('%s has been altered since publication; refusing to grade'
                         % tag)

    fc = pd.read_csv(meta['_csv'])
    act = logs[(logs.Week == week) & (logs.GP == 1)][['ID', 'FP']]
    m = fc.merge(act, on='ID', how='left')
    played = m.dropna(subset=['FP'])
    if not len(played):
        raise ValueError('no week-%d results in the logs yet' % week)

    e = played.proj - played.FP
    out = dict(week=week, variant=variant, sha256=meta['sha256'],
               published_utc=meta['published_utc'],
               forecast_rows=int(len(fc)), scored=int(len(played)),
               corr=float(played.proj.corr(played.FP)),
               rmse=float(np.sqrt((e ** 2).mean())),
               mae=float(e.abs().mean()),
               bias=float((played.FP - played.proj).mean()))
    for n in (10, 30, 50):
        top = played.nlargest(n, 'VOR')
        out['model_top%d_pts' % n] = float(top.FP.mean())
    # Baselines: the same players ranked by season average and by last three games,
    # using only games before this week so the comparison is fair.
    prior = logs[(logs.Week < week) & (logs.GP == 1)]
    if len(prior):
        fpg = prior.groupby('ID').FP.mean()
        l3 = prior.sort_values('Week').groupby('ID').FP.apply(lambda s: s.tail(3).mean())
        for lab, series in (('season_fpg', fpg), ('last3', l3)):
            played = played.copy()
            played[lab] = played.ID.map(series)
            s = played.dropna(subset=[lab])
            for n in (10, 30, 50):
                top = s.nlargest(n, lab)
                out['%s_top%d_pts' % (lab, n)] = float(top.FP.mean()) if len(top) else None
            out['%s_corr' % lab] = float(s[lab].corr(s.FP)) if len(s) > 2 else None
    gp = os.path.join(folder, 'grades')
    os.makedirs(gp, exist_ok=True)
    with open(os.path.join(gp, tag + '.json'), 'w') as f:
        json.dump(out, f, indent=1)
    return out


def track_record(logs, folder='forecasts'):
    """Every gradeable published week, with the lost weeks stated rather than hidden."""
    rows = []
    for m in published(folder):
        try:
            rows.append(grade(m['week'], logs, m.get('variant', ''), folder))
        except (ValueError, FileNotFoundError):
            continue
    return dict(graded=rows, gap=GAP,
                note='Weeks %s of %d are missing from this record because the log was '
                     'lost, not because they went badly. See gap.'
                     % (GAP['weeks'], GAP['season']))
