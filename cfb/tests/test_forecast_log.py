"""The sealed forecast log: published forecasts must stay exactly as published."""
import json
import os
import shutil

import pandas as pd
import pytest

from cfbproj import forecast_log as FL


def test_every_committed_forecast_still_matches_its_hash():
    rows, bad = FL.verify_all('forecasts')
    assert len(rows) >= 7
    assert bad == [], 'altered after publication: %s' % [b['tag'] for b in bad]


def test_editing_a_forecast_breaks_its_hash(tmp_path):
    shutil.copy('forecasts/week13.csv', tmp_path / 'week13.csv')
    shutil.copy('forecasts/week13.json', tmp_path / 'week13.json')
    assert FL.verify(str(tmp_path / 'week13.json'), str(tmp_path))['ok']
    d = pd.read_csv(tmp_path / 'week13.csv')
    d.loc[0, 'proj'] = d.loc[0, 'proj'] + 0.1
    d.to_csv(tmp_path / 'week13.csv', index=False)
    assert not FL.verify(str(tmp_path / 'week13.json'), str(tmp_path))['ok']


def board():
    return pd.DataFrame(dict(ID=['a', 'b', 'c'], Player=['A', 'B', 'C'], Team='T1',
                             Pos='WR', proj=[12.0, 8.0, None], VOR=[3.0, -1.0, None]))


def test_publish_refuses_to_overwrite(tmp_path):
    FL.publish(board(), 14, folder=str(tmp_path), model='test')
    with pytest.raises(FileExistsError):
        FL.publish(board(), 14, folder=str(tmp_path), model='test')
    FL.publish(board(), 14, variant='b', folder=str(tmp_path), model='test')


def test_publish_drops_players_without_a_projection(tmp_path):
    meta = FL.publish(board(), 14, folder=str(tmp_path), model='test')
    assert meta['rows'] == 2
    assert FL.verify(os.path.join(str(tmp_path), 'week14.json'), str(tmp_path))['ok']


def test_grade_scores_against_results_and_refuses_tampering(tmp_path):
    FL.publish(board(), 14, folder=str(tmp_path), model='test')
    logs = pd.DataFrame(dict(ID=['a', 'b', 'a', 'b'], Week=[13, 13, 14, 14],
                             GP=1, FP=[10.0, 6.0, 15.0, 5.0]))
    g = FL.grade(14, logs, folder=str(tmp_path))
    assert g['scored'] == 2
    assert g['mae'] == pytest.approx((3.0 + 3.0) / 2)
    assert g['bias'] == pytest.approx(((15 - 12) + (5 - 8)) / 2)

    p = tmp_path / 'week14.csv'
    p.write_text(p.read_text().replace('12.0', '13.0'))
    with pytest.raises(ValueError):
        FL.grade(14, logs, folder=str(tmp_path))


def test_lost_weeks_are_recorded_not_hidden():
    assert FL.GAP['weeks'] == list(range(2, 11))
    with open('forecasts/week13.json') as f:
        assert json.load(f)['week'] == 13
