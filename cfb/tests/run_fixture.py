"""Run the v2 model on the made-up week. Used by the tests and by make_golden.py."""
from cfbproj import data as D
from cfbproj import model_v2 as V

import fixture_data as F

OUT = ['ID', 'Pos', 'Team', 'Opp', 'role_change', 'base', 'p2', 'x_m', 'x_d',
       'mult', 'proj', 'floor', 'p25', 'p75', 'ceil', 'VOR']


def run():
    cum, earlier = F.snapshots()
    P = V.load_params()
    d, meta = V.project(
        cum, market=F.market(), scoring=V.team_scoring(F.team_offense(), 11),
        defense=V.defense_ratio(F.player_games(), 11, P['kd']),
        fixtures=D.fixtures(cum), P=P, recent=V.recent_volume(cum, earlier))
    return d[OUT].reset_index(drop=True), meta
