"""SPEC-016 D-V6-103 (owner 2026-12-05) and D-V6-135 (owner 2026-12-15): the connection point has an import limit.

The owner decided that the agents learn the limit ('aprender los limites'): import limit = sum of the design-year bill
maximum demand. The export limit equal to it (a declared assumption of 2026-12-05) was withdrawn on 2026-12-15: the
site is part of the distributor and exports without a cap, so an export is never an excess, even when a caller still
passes an export_kw. The reward's dso_excess term counts the kW over the import limit, linear and over its
uncontrolled mean magnitude; every agent observes its headroom to it. Nothing is curtailed.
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
    assert reward.grid_headroom() is None


def test_the_limits_set_the_excess_reference_and_the_headroom():
    from citylearn.v3.reward import grid_connection_limits
    reward = _reward()
    with grid_connection_limits({'import_kw': 100.0, 'export_kw': 200.0}):
        refs = reward.set_baseline_series(*_series(LEVELS))
    # excess per 4-hour cycle: 20 kW of import over 100; the 100 kW of export over 200 is NOT an excess (D-V6-135)
    assert refs['flex_terms']['dso_excess'] == pytest.approx(5.0)
    assert refs['grid_connection'] == {'import_kw': 100.0, 'export_kw': None}
    assert reward._flex_weights() == {'daily_peak': 0.25, 'ramp': 0.25, 'load_factor': 0.25, 'dso_excess': 0.25}
    assert list(reward._excess(np.asarray([150.0, -250.0, 0.0]), refs['grid_connection'])) == [50.0, 0.0, 0.0]
    # even a limits mapping that still carries an export value never penalizes an export
    assert list(reward._excess(np.asarray([-5000.0]), {'import_kw': 100.0, 'export_kw': 200.0})) == [0.0]
    reward._last_district_power = -260.0
    assert reward.grid_headroom() == 360.0                   # import headroom only


def test_a_held_out_split_keeps_the_train_limits():
    from citylearn.v3.reward import frozen_baseline_references, grid_connection_limits
    with grid_connection_limits({'import_kw': 100.0, 'export_kw': 200.0}):
        train = _reward().set_baseline_series(*_series(LEVELS))
    held_out = _reward()
    with frozen_baseline_references(train):
        refs = held_out.set_baseline_series(*_series([10.0] * 48))
    assert refs['frozen_from'] == 'train' and held_out._grid_limits == {'import_kw': 100.0, 'export_kw': None}


def test_the_dec_pomdp_observes_the_import_headroom_only():
    from citylearn.dec_pomdp import CityLearnDecPOMDPEnv
    assert CityLearnDecPOMDPEnv.GRID_FIELDS[-1] == 'grid_import_headroom'
    assert 'grid_export_headroom' not in CityLearnDecPOMDPEnv.GRID_FIELDS
    assert CityLearnDecPOMDPEnv._GRID_SIGNED == (0, 3)
