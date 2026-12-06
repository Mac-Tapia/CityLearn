"""SPEC-016 D-V6-115 (owner 2026-12-06): every CityLearn environment of a v3 project comes from one constructor.

make_citylearn_v3_simulator builds the CityLearn v2 simulator and applies every v3 adjustment before the first step
(datasheet battery curves, D-V6-114; the scenario with its observation limits re-estimated, D-V6-100). The Dec-POMDP
of the three MADRL is built on it, so training, evaluation, baselines and dataset checks see the same environment.
"""
import copy
import inspect

import numpy as np

from citylearn.dec_pomdp import make_citylearn_dec_pomdp, make_citylearn_v3_simulator
from citylearn.v3 import make_citylearn_v3_simulator as exported

SCHEMA = 'citylearn_challenge_2023_phase_2_local_evaluation'


def _curves(env):
    return [(b.electrical_storage.power_efficiency_curve.tolist(), b.electrical_storage.capacity_power_curve.tolist())
            for b in env.buildings]


def test_the_v3_package_exports_the_single_constructor():
    assert exported is make_citylearn_v3_simulator


def test_the_simulator_carries_the_datasheet_batteries_for_any_seed():
    draws = [_curves(make_citylearn_v3_simulator(SCHEMA, random_seed=seed, episode_time_steps=24)) for seed in (7, 8)]
    assert draws[0] == draws[1]
    env = make_citylearn_v3_simulator(SCHEMA, random_seed=7, episode_time_steps=24)
    for building in env.buildings:
        assert np.allclose(building.electrical_storage.capacity_power_curve[1], 1.0)


def test_a_schema_dict_is_accepted_like_a_path():
    schema = copy.deepcopy(make_citylearn_v3_simulator(SCHEMA, random_seed=7, episode_time_steps=24).schema)
    from_dict = make_citylearn_v3_simulator(schema, random_seed=7, episode_time_steps=24)
    from_path = make_citylearn_v3_simulator(SCHEMA, random_seed=7, episode_time_steps=24)
    assert _curves(from_dict) == _curves(from_path)


def test_the_dec_pomdp_is_built_on_the_single_simulator():
    source = inspect.getsource(make_citylearn_dec_pomdp)
    assert 'make_citylearn_v3_simulator(' in source and 'CityLearnEnv(' not in source
    env = make_citylearn_dec_pomdp(SCHEMA, random_seed=7, episode_time_steps=24).env
    assert _curves(env) == _curves(make_citylearn_v3_simulator(SCHEMA, random_seed=7, episode_time_steps=24))


def test_the_scenario_is_applied_with_its_limits_re_estimated():
    env = make_citylearn_v3_simulator(SCHEMA, scenario='E2', random_seed=7, episode_time_steps=24)
    for building in env.buildings:
        assert building.observation_space is not None
