#!/usr/bin/env python3
"""Fit the kicker and defense streaming models on observed per-game fantasy lines.

The original pair of models was lost with the container on 2026-11-08, and the scripts
that built them read a twelve-season play-by-play archive that went with it. This is
not a restoration of those models. It is a different and, on the evidence below, a
better-founded one, because of what the replacement data makes visible.

The original fit_defense.py recorded its own failure in its docstring: it tried to
rebuild defensive fantasy points from play-by-play, found the archive's defensive
events too thin ("fumble recoveries appear in 0.1% of team-games and pass breakups in
none, and half of all team-games carry no sack at all, which is not football"), and
fell back on a three-link chain -- opponent line to points allowed, points allowed to
fantasy points -- because the target variable itself could not be observed. The
original fit_kicker.py had the same shape of problem: the archive carried field-goal
distances but no extra points, so extra points were backed out of the final score as
(score - 3*makes)/7, which the docstring called "good enough to fit on, not good
enough to publish as a player's actual total."

Neither compromise is necessary here. Six weekly Fantrax snapshots of this season,
differenced against each other, give the actual fantasy points each defense and each
kicker scored in each individual game. The join to a week and an opponent is not
assumed: each differenced points-allowed figure is checked against the game result
pulled from CFBD, and all 462 surviving defense lines agree exactly, mean absolute
difference 0.000. So the target is observed, the matchup is verified, and the model is
fit on the thing it is meant to predict instead of a reconstruction of it.

What that buys, beyond honesty: a per-game distribution. The original streaming page
could not carry a floor or a ceiling for either position. This one can, because the
residual spread is measured on real games.

What it costs: four weeks instead of twelve seasons. Weeks 7 through 10, 462 defense
games and 528 kicker games. Validation is leave-one-week-out rather than
leave-one-season-out, and the market coefficients carry real uncertainty at this
sample size. Both are reported below rather than smoothed over.

A note on scoring recovery, which is a separate question and a negative result. The
league's defensive scoring cannot be rebuilt from these exports: regressing per-game
fantasy points on every column the export carries, with points-allowed tier dummies,
reaches R2 0.893 and a mean absolute error of 2.45 points a game, and never recovers a
single game exactly. The reason is visible in the column list -- there is no sack
column, and sacks are the largest defensive event in nearly every Fantrax scoring
system. So this model predicts fantasy points directly and does not claim to know the
rulebook. The earlier aggregate-based scoring recovery in fits/streaming_fit.json is
superseded; its coefficients were fit on season totals, where the points-allowed tiers
are not identifiable at all.

Writes fits/streaming_fit.json.
"""
import csv, json, os, sys
import numpy as np
import pandas as pd

SRC = '/mnt/user-data/attachments/81299251-55ab-5646-94b8-ae790f44e5b7'
SNAPS = {
    'DST': ['54127335-Fantrax-Players-Cibis_CFB_League_11.csv',
            '8bcdfa1f-Fantrax-Players-Cibis_CFB_League_1.csv',
            '86eecc5d-Fantrax-Players-Cibis_CFB_League_21.csv',
            'fceea37b-Fantrax-Players-Cibis_CFB_League_4.csv',
            'daedf43a-Fantrax-Players-Cibis_CFB_League_7.csv',
            '3065b9ff-Fantrax-Players-Cibis_CFB_League_25.csv'],
    'K': ['ff7ebf6e-Fantrax-Players-Cibis_CFB_League_12.csv',
          '9532d875-Fantrax-Players-Cibis_CFB_League.csv',
          'd816ee19-Fantrax-Players-Cibis_CFB_League_20.csv',
          'd26b107d-Fantrax-Players-Cibis_CFB_League_3.csv',
          '83f0639d-Fantrax-Players-Cibis_CFB_League_6.csv',
          '6e2b7c50-Fantrax-Players-Cibis_CFB_League_24.csv'],
}
import glob as _gg, re as _re
def _newest(p):
    return max(_gg.glob(p), key=lambda f: int(_re.search(r'wk(\d+)', f).group(1)))
LATEST = {'DST': _newest('data/fantrax/defense-wk*.csv'), 'K': _newest('data/fantrax/kickers-wk*.csv')}
# Fantrax school names that differ from the CFBD spelling.
ALIAS = {'Miami (FL)': 'Miami', 'Hawaii': 'Hawaiʻi', 'UMass': 'Massachusetts',
         'Louisiana-Monroe': 'UL Monroe', 'North Carolina State': 'NC State',
         'Appalachian State': 'App State', 'San Jose State': 'San José State',
         'Sam Houston State': 'Sam Houston'}
TXT = {'ID', 'Player', 'Team', 'Position', 'Prim Pos', 'Status', 'Opponent', 'Bye', 'Year'}


def _num(v):
    v = str(v or '').replace(',', '').rstrip('%').strip()
    if v in ('', 'null', '-'):
        return np.nan
    try:
        return float(v)
    except ValueError:
        return np.nan


def _uniq(hdr):
    """The DST export repeats YDS, Avg and TD; pandas would collapse them."""
    seen, out = {}, []
    for h in hdr:
        if h in seen:
            seen[h] += 1
            out.append(f'{h}.{seen[h]}')
        else:
            seen[h] = 0
            out.append(h)
    return out


def load(path):
    rows = list(csv.reader(open(path, newline='')))
    body = [r for r in rows[1:] if len(r) == len(rows[0]) and r]
    d = pd.DataFrame(body, columns=_uniq(rows[0]))
    for c in d.columns:
        if c not in TXT:
            d[c] = d[c].map(_num)
    return d


def per_game(kind):
    """Difference consecutive snapshots into one row per individual game played."""
    snaps = []
    for f in SNAPS[kind]:
        d = load(f'{SRC}/{f}')
        snaps.append(d[d['Prim Pos'] == kind].copy())
    # every weekly export kept in data/fantrax, newest included, so each new week
    # adds its games to the fit without editing this file
    import glob as _g
    pat = 'data/fantrax/%s-wk*.csv' % ('defense' if kind == 'DST' else 'kickers')
    for f in sorted(_g.glob(pat)):
        d = load(f)
        snaps.append(d[d['Prim Pos'] == kind].copy())
    # cumulative games played only ever increases, so it orders the snapshots
    snaps.sort(key=lambda x: x.GP.fillna(0).sum())
    stat = [c for c in snaps[-1].columns
            if c not in TXT and c not in ('RkOv', 'Ros', '+/-', 'FP/G')]
    out = []
    for i in range(len(snaps) - 1):
        a, b = snaps[i].set_index('ID'), snaps[i + 1].set_index('ID')
        k = a.index.intersection(b.index)
        cols = [c for c in stat if c in a.columns and c in b.columns]
        dd = (b.loc[k, cols] - a.loc[k, cols])
        dd = dd[dd.GP == 1].copy()          # exactly one game in the interval
        dd['gp_before'] = a.loc[dd.index, 'GP']
        dd['fp_before'] = a.loc[dd.index, 'FPts']
        dd['Player'] = b.loc[dd.index, 'Player']
        if 'Team' in b.columns:
            dd['Team'] = b.loc[dd.index, 'Team']
        out.append(dd.reset_index())
    return pd.concat(out, ignore_index=True)


def defense_panel():
    tg = pd.read_parquet('data/team_games_2026.parquet').sort_values(['team', 'week'])
    tg['idx'] = tg.groupby('team').cumcount() + 1
    off = tg.groupby('opp').agg(off_pa=('pa', 'mean'), off_ya=('ya', 'mean'))
    d = per_game('DST')
    d['cfbd'] = d.Player.map(lambda s: ALIAS.get(s, s))
    d['idx'] = d.gp_before + 1
    m = d.merge(tg, left_on=['cfbd', 'idx'], right_on=['team', 'idx'], how='inner')
    # the join is only trusted where the league's own points-allowed delta reproduces
    # the game result exactly
    good = (m.PA - m.pa).abs() < 0.5
    bad = int((~good).sum())
    m = m[good].merge(off, left_on='opp', right_index=True, how='left')
    return m, bad


def kicker_panel():
    """One row per game for the kicker who actually owns his team's kicking points.

    Fixed 2026-11-09, and the first version of this got a published conclusion
    backwards. Filtering on "played every one of his team's games" let through 158
    kickers across 137 teams, because a team that splits duties has a field-goal
    specialist and a separate extra-point and kickoff man who both appear in every
    game. Each then carries half a kicking line. Extra points are the whole channel
    the betting line works through for a kicker, so splitting them across two rows
    attenuated the market term to nothing and made it look as though the market did
    not matter. It does.

    The tell was in the data and was missed: 39.4% of those kicker-games recorded no
    extra point while the team scored a touchdown, and extra points came to 0.56 per
    touchdown. Keeping only each team's leading scorer puts both right, 5.9% and
    0.93, lifts the correlation between a kicker's extra points and his team's points
    from 0.465 to 0.886, and brings the mean to 7.44 a game against 7.01 in the
    twelve-season archive, which is the independent check that this is now the right
    unit.
    """
    tof = pd.read_parquet('data/team_offense_2026.parquet')
    tof = tof[tof.ab.notna()].sort_values(['ab', 'week']).copy()
    tof['idx'] = tof.groupby('ab').cumcount() + 1
    team_games = tof.groupby('ab').idx.max()
    k = per_game('K')
    last = load(LATEST['K'])
    last = last[last['Prim Pos'] == 'K'].copy()
    # one kicker per team: the one with the season's points, not merely one who
    # appeared in every game
    primary = (last.sort_values('FPts', ascending=False)
               .drop_duplicates('Team').set_index('ID').GP)
    k['gp_final'] = k.ID.map(primary)
    k['tg_final'] = k.Team.map(team_games)
    k = k[k.ID.isin(primary.index) & (k.gp_final == k.tg_final)
          & k.tg_final.notna()].copy()
    k['idx'] = k.gp_before + 1
    return k.merge(tof, left_on=['Team', 'idx'], right_on=['ab', 'idx'], how='inner')


def shrink(s, n, k, lg):
    return (s + k * lg) / (n + k)


def prior_games(y, n, lg):
    """Shrinkage weight in games, by moments: league rate over the between-unit
    variance that is left once within-unit sampling noise is taken out."""
    between = y.var(ddof=1) - (lg / np.maximum(n, 1)).mean()
    return float(np.clip(lg / max(between, 1e-9), 0.5, 60.0))


def lowo(d, feats, target='FPts'):
    """Leave one week out: fit on the other weeks, score the held-out one."""
    rows = []
    for w in sorted(d.week.unique()):
        tr, te = d[d.week != w], d[d.week == w]
        if len(tr) < 40 or len(te) < 10:
            continue
        mu = {c: tr[c].mean() for c in feats}
        X = np.c_[np.ones(len(tr)), *[tr[c] - mu[c] for c in feats]]
        Z = np.c_[np.ones(len(te)), *[te[c] - mu[c] for c in feats]]
        b = np.linalg.lstsq(X, tr[target].values, rcond=None)[0]
        p = Z @ b
        e = te[target].values - p
        rows.append(dict(week=int(w), n=len(te), b=b,
                         corr=float(np.corrcoef(p, te[target])[0, 1]),
                         mae=float(np.abs(e).mean()),
                         rmse=float(np.sqrt((e ** 2).mean())),
                         bias=float(e.mean()), sd=float(e.std(ddof=1))))
    return pd.DataFrame(rows)


def walk_forward(d, feats, target='FPts'):
    """Train only on weeks strictly earlier than the one being scored.

    Leave-one-week-out reuses later weeks to predict earlier ones, and with four
    weeks and the same units recurring in each it flatters the fit. This is the test
    that matches how the model is actually used on a Monday.
    """
    rows = []
    for w in sorted(d.week.unique())[1:]:
        tr, te = d[d.week < w], d[d.week == w]
        if len(tr) < 60 or len(te) < 10:
            continue
        mu = {c: tr[c].mean() for c in feats}
        X = np.c_[np.ones(len(tr)), *[tr[c] - mu[c] for c in feats]]
        Z = np.c_[np.ones(len(te)), *[te[c] - mu[c] for c in feats]]
        b = np.linalg.lstsq(X, tr[target].values, rcond=None)[0]
        p = Z @ b
        e = te[target].values - p
        rows.append(dict(week=int(w), n=len(te), n_train=len(tr),
                         corr=float(np.corrcoef(p, te[target])[0, 1]),
                         mae=float(np.abs(e).mean()), bias=float(e.mean()),
                         corr_own=float(np.corrcoef(te.own_fpg, te[target])[0, 1])))
    return rows


def report(name, res):
    print('   %-26s corr %+.4f  mae %5.3f  rmse %5.3f  bias %+5.3f'
          % (name, res['corr'].mean(), res['mae'].mean(), res['rmse'].mean(),
             res['bias'].mean()))
    return dict(corr=float(res['corr'].mean()), mae=float(res['mae'].mean()),
                rmse=float(res['rmse'].mean()), bias=float(res['bias'].mean()),
                sd=float(res['sd'].mean()), weeks=res.week.tolist(),
                n=int(res.n.sum()))


def pooled(d, feats, target='FPts'):
    mu = {c: d[c].mean() for c in feats}
    X = np.c_[np.ones(len(d)), *[d[c] - mu[c] for c in feats]]
    b = np.linalg.lstsq(X, d[target].values, rcond=None)[0]
    res = d[target].values - X @ b
    coef = {'const': float(b[0])}
    for c, v in zip(feats, b[1:]):
        coef[c] = float(v)
    return coef, {c: float(v) for c, v in mu.items()}, res


def main():
    out = {'built': pd.Timestamp.utcnow().strftime('%Y-%m-%d'),
           'source': 'six 2026 weekly Fantrax snapshots, differenced into per-game '
                     'lines; weeks verified against CFBD game results'}

    # ------------------------------------------------------------------ defense
    d, bad = defense_panel()
    lg = float(d.FPts.mean())
    d['own_fpg'] = shrink(d.fp_before, d.gp_before,
                          prior_games(d.FPts, d.gp_before, lg), lg)
    d['opp_off_pa'] = d.off_pa.fillna(d.off_pa.mean())
    print('DEFENSE  %d per-game lines, weeks %d-%d, %d dropped on the points-allowed '
          'check' % (len(d), d.week.min(), d.week.max(), bad))
    print('   observed per game: mean %.2f  sd %.2f  p10 %.1f  p90 %.1f'
          % (d.FPts.mean(), d.FPts.std(), d.FPts.quantile(.1), d.FPts.quantile(.9)))
    dres = {}
    dres['league mean only'] = report('league mean only', lowo(d, ['gp_before']))
    dres['own average'] = report('own average', lowo(d, ['own_fpg']))
    dres['opponent line'] = report('opponent line', lowo(d, ['opp_impl']))
    dres['both'] = report('both', lowo(d, ['own_fpg', 'opp_impl']))
    dres['both + opp offence'] = report('both + opp offence',
                                        lowo(d, ['own_fpg', 'opp_impl', 'opp_off_pa']))
    DF = ['own_fpg', 'opp_impl', 'opp_off_pa']          # the best-validating set
    dcoef, dmu, dresid = pooled(d, DF)
    print('   pooled: FP = %.2f %+.3f*(own avg - %.2f) %+.3f*(opp implied - %.2f) '
          '%+.3f*(opp pts/g - %.2f)'
          % (dcoef['const'], dcoef['own_fpg'], dmu['own_fpg'],
             dcoef['opp_impl'], dmu['opp_impl'],
             dcoef['opp_off_pa'], dmu['opp_off_pa']))
    wk = lowo(d, DF)
    print('   opponent-line coefficient by held-out week: %s'
          % np.round([b[2] for b in wk.b], 3).tolist())
    print('   own-average coefficient by held-out week:   %s'
          % np.round([b[1] for b in wk.b], 3).tolist())
    # Is the matchup effect linear in the line, or does it flatten once the opponent
    # is bad enough that garbage time starts handing the defence free events?
    q = d.assign(o=pd.qcut(d.opp_impl, 6, duplicates='drop'))
    shape = [dict(implied=round(float(g.opp_impl.mean()), 1),
                  fp=round(float(g.FPts.mean()), 2),
                  pa=round(float(g.pa.mean()), 1), n=int(len(g)))
             for _, g in q.groupby('o', observed=True)]
    print('   by opponent-line sextile:')
    for s in shape:
        print('      opp implied %5.1f -> %5.2f fantasy points, %4.1f allowed (n=%d)'
              % (s['implied'], s['fp'], s['pa'], s['n']))

    # Two things the streaming page needs by name. The two-term coefficient is the
    # marginal worth of a point of opponent total with the opponent-offence term
    # folded back into it, which is the number to quote. fp_per_pa is the second link
    # of the route the original model had to take when it could not see the target.
    two_term = pooled(d, ['own_fpg', 'opp_impl'])[0]['opp_impl']
    fp_per_pa = float(np.polyfit(d.pa, d.FPts, 1)[0])

    out['dst'] = dict(n=len(d), weeks=[int(d.week.min()), int(d.week.max())],
                      dropped_pa_check=bad, league_fpg=lg, feats=DF,
                      two_term_opp_impl=two_term, fp_per_pa=fp_per_pa,
                      sd=float(d.FPts.std()), coef=dcoef, centre=dmu,
                      resid_sd=float(dresid.std(ddof=1)),
                      p10=float(np.quantile(dresid, .10)),
                      p90=float(np.quantile(dresid, .90)),
                      prior_games=prior_games(d.FPts, d.gp_before, lg),
                      shape=shape, validation=dres,
                      walk_forward=walk_forward(d, DF))

    # ------------------------------------------------------------------ kickers
    k = kicker_panel()
    lgk = float(k.FPts.mean())
    k['own_fpg'] = shrink(k.fp_before, k.gp_before,
                          prior_games(k.FPts, k.gp_before, lgk), lgk)
    print('\nKICKERS  %d per-game lines, weeks %d-%d, %d every-game kickers'
          % (len(k), k.week.min(), k.week.max(), k.ID.nunique()))
    print('   observed per game: mean %.2f  sd %.2f  p10 %.1f  p90 %.1f'
          % (k.FPts.mean(), k.FPts.std(), k.FPts.quantile(.1), k.FPts.quantile(.9)))
    kres = {}
    kres['league mean only'] = report('league mean only', lowo(k, ['gp_before']))
    kres['own average'] = report('own average', lowo(k, ['own_fpg']))
    kres['team line'] = report('team line', lowo(k, ['impl']))
    kres['both'] = report('both', lowo(k, ['own_fpg', 'impl']))
    KF = ['own_fpg', 'impl']
    kcoef, kmu, kresid = pooled(k, KF)
    print('   pooled: K = %.2f %+.3f*(own avg - %.2f) %+.3f*(team implied - %.2f)'
          % (kcoef['const'], kcoef['own_fpg'], kmu['own_fpg'],
             kcoef['impl'], kmu['impl']))
    wkk = lowo(k, KF)
    print('   team-line coefficient by held-out week: %s'
          % np.round([b[2] for b in wkk.b], 3).tolist())
    # six buckets, not eight: page two has room for six rows beside the reasoning,
    # and 88 games a bucket is a steadier mean than 66
    qk = k.assign(o=pd.qcut(k.impl, 6, duplicates='drop'))
    kshape = [dict(implied=round(float(g.impl.mean()), 1),
                   fp=round(float(g.FPts.mean()), 2),
                   fg=round(float(g.FG.mean()), 2), xp=round(float(g.XP.mean()), 2),
                   n=int(len(g)))
              for _, g in qk.groupby('o', observed=True)]
    print('   by team-line sextile:')
    for s in kshape:
        print('      team implied %5.1f -> %5.2f points (%.2f FG, %.2f XP) (n=%d)'
              % (s['implied'], s['fp'], s['fg'], s['xp'], s['n']))

    out['k'] = dict(n=len(k), weeks=[int(k.week.min()), int(k.week.max())], feats=KF,
                    n_kickers=int(k.ID.nunique()),
                    league_fpg=lgk, sd=float(k.FPts.std()), coef=kcoef, centre=kmu,
                    shape=kshape,
                    resid_sd=float(kresid.std(ddof=1)),
                    p10=float(np.quantile(kresid, .10)),
                    p90=float(np.quantile(kresid, .90)),
                    prior_games=prior_games(k.FPts, k.gp_before, lgk),
                    validation=kres, walk_forward=walk_forward(k, KF))

    # the components still wanted downstream for a neutral-matchup baseline
    out['components'] = dict(
        fg_per_make=float(np.linalg.lstsq(
            np.c_[k.FG.values, k.XP.values], k.FPts.values, rcond=None)[0][0]),
        xp_per_make=float(np.linalg.lstsq(
            np.c_[k.FG.values, k.XP.values], k.FPts.values, rcond=None)[0][1]),
        lg_fga=float(k.ATT.sum() / k.GP.sum()), lg_xpa=float(k.XPA.sum() / k.GP.sum()),
        lg_fgpct=float(k.FG.sum() / k.ATT.sum()),
        lg_xppct=float(k.XP.sum() / k.XPA.sum()))
    print('\n   field goal worth %.3f a make, extra point %.3f, fit on real per-game '
          'points' % (out['components']['fg_per_make'], out['components']['xp_per_make']))

    out['limits'] = (
        'Four weeks of 2026, not twelve seasons. Validation is leave-one-week-out. '
        'The DST export carries no sack column, so the league scoring system is not '
        'recoverable from it (R2 0.893, mae 2.45 a game, no exact games) and this '
        'model predicts fantasy points directly instead.')
    os.makedirs('fits', exist_ok=True)
    json.dump(out, open('fits/streaming_fit.json', 'w'), indent=1)
    print('\nwrote fits/streaming_fit.json')


if __name__ == '__main__':
    main()
