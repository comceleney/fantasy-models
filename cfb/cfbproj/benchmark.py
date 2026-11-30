#!/usr/bin/env python3
"""Accuracy measurement: walk-forward validation and the baselines worth beating.

Every number here is produced by projecting a week using only what was known before
it, then scoring against what happened. Nothing is fit and scored on the same week.

The baselines matter more than the absolute numbers. A projection model is only worth
running if it beats the two things a manager would do without one: rank by season
average, and rank by the last three games. Reporting accuracy without those is how a
model looks good while adding nothing.
"""
import numpy as np
import pandas as pd


def accuracy(v):
    """Headline error on a validation frame with proj and FP."""
    s = v[v.proj.notna() & v.FP.notna() & (v.proj > 2)]
    e = s.proj - s.FP
    return dict(n=int(len(s)), corr=float(s.proj.corr(s.FP)),
                rmse=float(np.sqrt((e ** 2).mean())), mae=float(e.abs().mean()),
                bias=float((s.FP - s.proj).mean()))


def by_week(v):
    rows = []
    for w, s in v[v.proj > 2].groupby('Week'):
        a = accuracy(s)
        a['week'] = int(w)
        rows.append(a)
    return pd.DataFrame(rows)


def by_sample_size(v, edges=(0, 2, 4, 6, 8, 99)):
    """Error against how many games of history the player had, which is where a
    projection model is supposed to earn its keep: early, on thin samples."""
    s = v[v.proj > 2].copy()
    if 'n_games' not in s.columns:
        return pd.DataFrame()
    s['bucket'] = pd.cut(s.n_games, list(edges), right=False)
    rows = []
    for b, g in s.groupby('bucket', observed=True):
        a = accuracy(g)
        a['games_of_history'] = str(b)
        rows.append(a)
    return pd.DataFrame(rows)


def baselines(v, logs):
    """Season-average and last-three rankings on the same players, same weeks."""
    out = {}
    s = v[v.proj > 2].copy()
    for lab, fn in (('season_fpg', lambda p: p.groupby('ID').FP.mean()),
                    ('last3', lambda p: p.sort_values('Week').groupby('ID').FP
                     .apply(lambda x: x.tail(3).mean()))):
        vals = []
        for w in sorted(s.Week.unique()):
            prior = logs[(logs.Week < w) & (logs.GP == 1)]
            if not len(prior):
                continue
            m = s[s.Week == w].copy()
            m[lab] = m.ID.map(fn(prior))
            vals.append(m)
        if vals:
            j = pd.concat(vals).dropna(subset=[lab])
            e = j[lab] - j.FP
            out[lab] = dict(n=int(len(j)), corr=float(j[lab].corr(j.FP)),
                            rmse=float(np.sqrt((e ** 2).mean())))
    return out


def board_precision(v, logs, n=(10, 30, 50)):
    """Points per pick from the top of the board, against the same from the baselines.

    This is the metric that corresponds to using the model: you start its best players
    and you want them to score. Correlation across all players can improve while this
    does not, because most of that correlation comes from ordering players nobody
    starts.
    """
    rows = []
    for w in sorted(v.Week.unique()):
        s = v[(v.Week == w) & v.FP.notna() & (v.proj > 2)].copy()
        prior = logs[(logs.Week < w) & (logs.GP == 1)]
        if not len(s) or not len(prior):
            continue
        s['season_fpg'] = s.ID.map(prior.groupby('ID').FP.mean())
        s['last3'] = s.ID.map(prior.sort_values('Week').groupby('ID').FP
                              .apply(lambda x: x.tail(3).mean()))
        row = dict(week=int(w))
        for k in n:
            row['model_top%d' % k] = float(s.nlargest(k, 'VOR').FP.mean())
            for lab in ('season_fpg', 'last3'):
                t = s.dropna(subset=[lab]).nlargest(k, lab)
                row['%s_top%d' % (lab, k)] = float(t.FP.mean()) if len(t) else np.nan
        rows.append(row)
    t = pd.DataFrame(rows)
    if not len(t):
        return t, {}
    edge = {}
    for k in n:
        best = t[['season_fpg_top%d' % k, 'last3_top%d' % k]].max(axis=1)
        d = t['model_top%d' % k] - best
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
        edge['top%d' % k] = dict(mean=float(d.mean()), se=float(se), weeks=int(len(d)),
                                 t=float(d.mean() / se) if se else None)
    return t, edge


def incremental_value(v, logs):
    """Does the model add anything on top of the free alternatives, and is it
    distinguishable from noise? Reported with a standard error, because a one-week
    edge of a point or two on thirty picks is not."""
    _, edge = board_precision(v, logs)
    return edge
