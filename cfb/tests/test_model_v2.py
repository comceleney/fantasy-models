"""The v2 projection model, checked against stored output on a made-up week.

The golden test is the safety net for any refactor: if the model's code changes
and these numbers move, the change altered projections. That is sometimes the
point, but it should never happen by accident. To accept an intended change,
rerun tests/make_golden.py and explain the change in the pull request.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from run_fixture import run

GOLDEN = os.path.join(os.path.dirname(__file__), 'golden')
NUM = ['base', 'p2', 'x_m', 'x_d', 'mult', 'proj', 'floor', 'p25', 'p75', 'ceil', 'VOR']


@pytest.fixture(scope='module')
def result():
    return run()


def test_matches_golden_output(result):
    d, _ = result
    want = pd.read_csv(os.path.join(GOLDEN, 'project_v2.csv'))
    assert list(d.ID) == list(want.ID)
    assert list(d.role_change) == list(want.role_change)
    for c in NUM:
        np.testing.assert_allclose(d[c].astype(float), want[c].astype(float),
                                   rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=c)


def test_replacement_levels_match_golden(result):
    _, meta = result
    with open(os.path.join(GOLDEN, 'project_v2_meta.json')) as f:
        want = json.load(f)
    assert meta['model'] == want['model'] == 'v2'
    for pos, v in want['replacement'].items():
        assert meta['replacement'][pos] == pytest.approx(v, abs=1e-9)


def test_bye_week_players_get_no_projection(result):
    d, _ = result
    bye = d[d.Team == 'T5']
    assert len(bye) == 4
    assert bye.proj.isna().all()


def test_player_without_games_projects_zero(result):
    d, _ = result
    assert d.loc[d.ID == '*0022*', 'proj'].item() == 0.0


def test_role_change_flags_only_the_breakout(result):
    d, _ = result
    assert d.loc[d.role_change, 'ID'].tolist() == ['*0021*']


def test_ranges_are_ordered(result):
    d, _ = result
    p = d.dropna(subset=['proj'])
    assert (p.floor <= p.p25).all() and (p.p25 <= p.p75).all() and (p.p75 <= p.ceil).all()
    assert (p.floor >= 0).all()


def test_matchup_multiplier_stays_in_bounds(result):
    d, _ = result
    assert d.mult.between(0.4, 1.6).all()


def _market_pair(team, bump):
    import fixture_data as F
    from cfbproj import data as D
    from cfbproj import model_v2 as V
    cum, _ = F.snapshots()
    P = V.load_params()
    sc = V.team_scoring(F.team_offense(), 11)
    lo = F.market()
    hi = dict(lo, **{team: lo[team] + bump})
    a, _ = V.project(cum, market=lo, scoring=sc, fixtures=D.fixtures(cum), P=P)
    b, _ = V.project(cum, market=hi, scoring=sc, fixtures=D.fixtures(cum), P=P)
    rows = (a.Team == team) & (a.GP > 0)
    return a[rows], b[rows]


def test_better_market_raises_the_projection_up_to_the_knot():
    """Below 25% over the team's par, a higher implied total means more points."""
    a, b = _market_pair('T2', 2.0)
    assert (b.x_m < 0.25).all()
    assert (b.proj > a.proj).all()


def test_heavy_favourites_are_marked_down_past_the_knot():
    """Past 25% over par the fitted slope turns negative: heavy favourites pull starters
    (AUDIT.md, section 1). This test pins that behaviour so it can't flip silently."""
    a, b = _market_pair('T1', 7.0)
    assert (a.x_m >= 0.24).all() and (b.x_m > 0.25).all()
    assert (b.proj < a.proj).all()
