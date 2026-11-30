#!/usr/bin/env python3
"""The backtest frame: one row per player-game, every feature from earlier games only.

Built once, then every experiment in this directory is a cheap operation on it. The
discipline is in this file: a column ending _b is a sum over the player's games
strictly before this one in the same season, and nothing else may be used to predict.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import paths as PATHS
import numpy as np
import pandas as pd

SDV = PATHS.SDV
STATS = ['pass_att', 'pass_yd', 'pass_td', 'ints', 'sacks', 'rush_att', 'rush_yd',
         'rush_td', 'rec', 'rec_yd', 'rec_td', 'FP']
VOL = ['pass_att', 'rush_att', 'rec']
LAMS = (0.5, 0.65, 0.8, 0.9)


def schedules():
    import os
    parts = []
    for y in range(2014, 2027):
        # Two files per season under different names; one of the 2024 pair is a
        # preseason snapshot with no results. Take whichever has more finished games.
        c = [pd.read_parquet(f) for f in (f'{SDV}/schedules/parquet/schedules_{y}.parquet',
                                          f'{SDV}/schedules/parquet/cfb_schedules_{y}.parquet')
             if os.path.exists(f)]
        parts.append(max(c, key=lambda d: int(d.home_points.notna().sum())))
    s = pd.concat(parts, ignore_index=True)
    s = s[s.home_points.notna()]
    h = s[['game_id', 'season', 'week', 'season_type', 'start_date', 'neutral_site',
           'home_team', 'home_division', 'home_points', 'away_points',
           'home_pregame_elo', 'away_pregame_elo', 'away_team', 'away_division']]
    a = h.rename(columns={'home_team': 'team', 'away_team': 'opp', 'home_division': 'div',
                          'away_division': 'opp_div', 'home_points': 'pts',
                          'away_points': 'opp_pts', 'home_pregame_elo': 'elo',
                          'away_pregame_elo': 'opp_elo'}).assign(home=1)
    b = h.rename(columns={'away_team': 'team', 'home_team': 'opp', 'away_division': 'div',
                          'home_division': 'opp_div', 'away_points': 'pts',
                          'home_points': 'opp_pts', 'away_pregame_elo': 'elo',
                          'home_pregame_elo': 'opp_elo'}).assign(home=0)
    t = pd.concat([a, b], ignore_index=True)
    t.loc[t.neutral_site.fillna(False), 'home'] = 0
    return t


def defense_tables(g):
    """Ratings of every defense entering each week, in both forms under test."""
    rows = []
    for s, gs in g.groupby('season'):
        for w in range(2, 17):
            p = gs[gs.week < w]
            if p.game_id.nunique() < 20:
                continue
            tot = p.groupby('pid').FP.transform('sum')
            cnt = p.groupby('pid').FP.transform('count')
            q = p[cnt > 1].copy()
            q['exp'] = (tot[cnt > 1] - q.FP) / (cnt[cnt > 1] - 1)
            q['res'] = q.FP - q.exp
            q['air'] = q.pos.isin(['QB', 'WR', 'TE'])
            a = q.groupby('opp').agg(raw=('res', 'mean'), n=('res', 'size'),
                                     sres=('res', 'sum'), sexp=('exp', 'sum'))
            for lab, m in (('air', q.air), ('gnd', ~q.air)):
                x = q[m].groupby('opp').agg(**{f'sres_{lab}': ('res', 'sum'),
                                               f'sexp_{lab}': ('exp', 'sum')})
                a = a.join(x)
            a['season'], a['week'] = s, w
            rows.append(a.reset_index())
    return pd.concat(rows, ignore_index=True).fillna(0.0)


def build():
    g = pd.read_parquet('data/archive/player_games.parquet')
    sc = schedules()
    g = g.drop(columns=['week', 'opponent', 'conference', 'opp_conference', 'season'])
    g = g.merge(sc, on=['game_id', 'team'], how='inner')
    g = g[g.season_type == 'regular'].copy()
    g = g.sort_values(['pid', 'season', 'start_date']).reset_index(drop=True)
    g['sacks'] = g.sacks.fillna(0)

    k = ['pid', 'season']
    grp = g.groupby(k, sort=False)
    g['gp_b'] = grp.cumcount()
    for c in STATS:
        g[c + '_b'] = grp[c].cumsum() - g[c]
    for c in VOL:
        sh = grp[c].shift(1)
        g[c + '_l3'] = sh.groupby([g.pid, g.season]).rolling(3, min_periods=1).mean() \
                         .reset_index(level=[0, 1], drop=True)
        for lam in LAMS:
            g[f'{c}_e{int(lam*100)}'] = sh.groupby([g.pid, g.season]).transform(
                lambda x: x.ewm(alpha=1 - lam, adjust=True, ignore_na=True).mean())
    g['fp_l3'] = grp.FP.shift(1).groupby([g.pid, g.season]).rolling(3, min_periods=1).mean() \
                    .reset_index(level=[0, 1], drop=True)
    g['last_vol_pass'], g['last_vol_rush'], g['last_vol_rec'] = (
        grp.pass_att.shift(1), grp.rush_att.shift(1), grp.rec.shift(1))

    # prior season, per game
    ps = g.groupby(k)[STATS].sum().join(g.groupby(k).size().rename('gp')).reset_index()
    ps['season'] += 1
    ps = ps.rename(columns={c: 'py_' + c for c in STATS + ['gp']})
    g = g.merge(ps, on=k, how='left')

    # team dropbacks to date, for the quarterback share
    g['db'] = g.pass_att + g.sacks
    tg = g.groupby(['team', 'season', 'game_id', 'start_date']).db.sum().reset_index() \
          .sort_values(['team', 'season', 'start_date'])
    tg['team_db_b'] = tg.groupby(['team', 'season']).db.cumsum() - tg.db
    g = g.merge(tg[['team', 'season', 'game_id', 'team_db_b']], on=['team', 'season', 'game_id'])
    g['db_b'] = g.pass_att_b + g.sacks_b

    # team scoring to date, and opponent scoring allowed to date
    t = sc[sc.season_type == 'regular'].sort_values(['team', 'season', 'start_date']).copy()
    tg2 = t.groupby(['team', 'season'])
    t['tgp_b'] = tg2.cumcount()
    t['pts_b'] = tg2.pts.cumsum() - t.pts
    t['pa_b'] = tg2.opp_pts.cumsum() - t.opp_pts
    g = g.merge(t[['game_id', 'team', 'tgp_b', 'pts_b']], on=['game_id', 'team'], how='left')
    o = t[['game_id', 'team', 'tgp_b', 'pa_b']].rename(
        columns={'team': 'opp', 'tgp_b': 'ogp_b', 'pa_b': 'opa_b'})
    g = g.merge(o, on=['game_id', 'opp'], how='left')

    # market
    h = pd.read_parquet('data/odds/history.parquet')[['game_id', 'team', 'implied', 'spread', 'total']]
    g = g.merge(h, on=['game_id', 'team'], how='left')
    # 2026 lines are not in the archive's betting table; they come from the CFBD pull
    # already on disk, keyed by week and team name.
    c = pd.read_parquet('data/odds/cfbd_2026.parquet')
    c = pd.concat([c[['week', 'home', 'home_implied']].set_axis(['week', 'team', 'imp26'], axis=1),
                   c[['week', 'away', 'away_implied']].set_axis(['week', 'team', 'imp26'], axis=1)])
    c = c.dropna().drop_duplicates(['week', 'team']).assign(season=2026)
    g = g.merge(c, on=['season', 'week', 'team'], how='left')
    g['implied'] = g.implied.fillna(g.imp26)
    g = g.drop(columns='imp26')

    # defense ratings entering the week
    d = defense_tables(g)
    g = g.merge(d, on=['season', 'week', 'opp'], how='left')
    g.to_parquet('data/archive/frame.parquet', index=False)
    print('frame: %s rows, %d seasons, implied on %.1f%% of 2020+ FBS rows'
          % (f'{len(g):,}', g.season.nunique(),
             100 * g[(g.season >= 2020) & (g['div'] == 'fbs')].implied.notna().mean()))
    print(g[g['div'] == 'fbs'].groupby('season').agg(n=('FP', 'size'), implied=('implied', lambda x: x.notna().mean())).round(3).T.to_string())
    return g


if __name__ == '__main__':
    build()
