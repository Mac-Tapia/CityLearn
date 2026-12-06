"""SPEC-016 D-V6-103 (owner 2026-12-05): the connection point with the public grid has import and export limits.

The owner decided that the agents learn the limits ('aprender los limites'): import limit = sum of the design-year bill
maximum demand, export limit = the same value (declared assumption). The reward's dso_excess term counts the kW over
either limit, linear and over its uncontrolled mean magnitude; every agent observes its headroom to both limits. Nothing
is curtailed: the limit only shapes the reward, the simulator still exports every surplus kWh.
"""
from __future__ import annotations

import numpy as np
import pytest


def _reward():
    from citylearn.v3.reward import CityLearnV3MADRLRewardFunction
    return CityLearnV3MADRLRewardFunction({'central_agent': False, 'seconds_per_time_step': 3600},
                                          algorithm='MATD3', scenario='E1')


def _series(levels):
    nets = [np.asarray(levels, dtype=float) / 2.0 for _ in range(2)]
    return nets, [np.full(len(levels), 0.1)] * 2, [np.full(len(levels), 0.6)] * 2


LEVELS = [50.0, 120.0, -300.0, -20.0] * 12          # 48 hours: import over 100 kW once a cycle, export over 200 kW


def test_without_limits_the_term_is_not_applicable_and_the_other_three_share_the_axis():
    reward = _reward()
    refs = reward.set_baseline_series(*_series(LEVELS))
    assert 'dso_excess' not in refs['flex_terms'] and 'grid_connection' not in refs
    weights = reward._flex_weights()
    assert weights['dso_excess'] == 0.0
    assert [weights[k] for k in ('daily_peak', 'ramp', 'load_factor')] == pytest.approx([1 / 3] * 3)
    assert reward.grid_headroom() == (None, None)


def test_the_limits_set_the_excess_reference_and_the_headroom():
    from citylearn.v3.reward import grid_connection_limits
    reward = _reward()
    with grid_connection_limits({'import_kw': 100.0, 'export_kw': 200.0}):
        refs = reward.set_baseline_series(*_series(LEVELS))
    # excess per 4-hour cycle: 20 kW of import over 100 and 100 kW of export over 200, mean 30 kW
    assert refs['flex_terms']['dso_excess'] == pytest.approx(30.0)
    assert refs['grid_connection'] == {'import_kw': 100.0, 'export_kw': 200.0}
    assert reward._flex_weights() == {'daily_peak': 0.25, 'ramp': 0.25, 'load_factor': 0.25, 'dso_excess': 0.25}
    assert list(reward._excess(np.asarray([150.0, -250.0, 0.0]), refs['grid_connection'])) == [50.0, 50.0, 0.0]
    reward._last_district_power = -260.0
    assert reward.grid_headroom() == (360.0, -60.0)          # 60 kW of export over the limit


def test_a_held_out_split_keeps_the_train_limits():
    from citylearn.v3.reward import frozen_baseline_references, grid_connection_limits
    with grid_connection_limits({'import_kw': 100.0, 'export_kw': 200.0}):
        train = _reward().set_baseline_series(*_series(LEVELS))
    held_out = _reward()
    with frozen_baseline_references(train):
        refs = held_out.set_baseline_series(*_series([10.0] * 48))
    assert refs['frozen_from'] == 'train' and held_out._grid_limits == {'import_kw': 100.0, 'export_kw': 200.0}


def test_the_dec_pomdp_observes_both_headrooms():
    from citylearn.dec_pomdp import CityLearnDecPOMDPEnv
    assert CityLearnDecPOMDPEnv.GRID_FIELDS[-2:] == ('grid_import_headroom', 'grid_export_headroom')
    assert CityLearnDecPOMDPEnv._GRID_SIGNED == (0, 3, 4)
