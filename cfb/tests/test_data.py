"""Scoring, the sack correction, and reading the Opponent column."""
import numpy as np
import pandas as pd

from cfbproj import data as D
from cfbproj.config import PARAMS, SACK_YARDS


def line(**kw):
    base = {c: 0.0 for c in D.RAW}
    base.update(kw)
    return pd.DataFrame([base])


def test_scoring_matches_league_rules():
    # 300 pass yards, 2 TD, 1 INT, 40 rush yards, 1 rush TD, 1 fumble lost
    d = line(**{'YDS-Pa': 300, 'TD-Pa': 2, 'Int': 1, 'YDS-Ru': 40, 'TDRu': 1, 'FL': 1})
    assert D.fp(d).item() == 12 + 8 - 2 + 4 + 6 - 2


def test_no_points_per_reception():
    d = line(REC=10, **{'YDS-RC': 0})
    assert D.fp(d).item() == 0


def test_sacks_come_out_of_rushing():
    d = line(**{'RU-ATT': 10, 'YDS-Ru': 20, 'Sk': 3, 'PA-ATT': 30})
    D.add_volume(d)
    assert d.des.item() == 7
    assert d.des_yd.item() == 20 + 3 * SACK_YARDS
    assert d.db.item() == 33


def test_designed_carries_never_negative():
    d = line(**{'RU-ATT': 1, 'Sk': 4})
    D.add_volume(d)
    assert d.des.item() == 0


def test_fixtures_parse_home_away_rank_and_bye():
    cum = pd.DataFrame({'Team': ['A', 'B', 'C', 'A'],
                        'Opponent': ['@SJSU (94th) Sat 3:00PM', 'Texas A&M (7th) Sat 11:00AM',
                                     'Bye', '@Ignored (1st)']})
    fx = D.fixtures(cum)
    assert fx.loc['A', 'opp'] == 'SJSU' and fx.loc['A', 'home'] == False  # noqa: E712
    assert fx.loc['A', 'rank'] == 94
    assert fx.loc['B', 'opp'] == 'Texas A&M' and fx.loc['B', 'home'] == True  # noqa: E712
    assert pd.isna(fx.loc['C', 'opp']) and np.isnan(fx.loc['C', 'rank'])


def test_replacement_index_follows_lineup_rules():
    # 10 teams, 2 QB, 2 RB, 3 WR, 1 TE, one flex shared by RB/WR/TE
    assert PARAMS.replacement_index('QB') == 20
    assert PARAMS.replacement_index('RB') == 23
    assert PARAMS.replacement_index('WR') == 33
    assert PARAMS.replacement_index('TE') == 13
