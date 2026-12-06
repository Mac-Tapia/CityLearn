"""SPEC-016 D-V6-114 (owner 2026-12-06): in CityLearn v3 a battery behaves as its datasheet, never as the generic
random curves CityLearn v2 draws from the seed."""
import numpy as np
import pytest

from citylearn.citylearn import CityLearnEnv
from citylearn.dec_pomdp import make_citylearn_dec_pomdp
from citylearn.v3.battery import apply_datasheet_curves, flat_curves

SCHEMA = 'citylearn_challenge_2023_phase_2_local_evaluation'


def test_flat_curves_are_the_declared_efficiency_and_full_power():
    assert flat_curves(0.96) == {'power_efficiency_curve': [[0.0, 0.96], [1.0, 0.96]],
                                 'capacity_power_curve': [[0.0, 1.0], [1.0, 1.0]]}
    with pytest.raises(ValueError):
        flat_curves(0.0)


def test_v3_env_batteries_do_not_depend_on_the_seed_and_keep_full_power():
    draws = []
    for seed in (901, 1001):
        env = make_citylearn_dec_pomdp(SCHEMA, random_seed=seed, episode_time_steps=24).env
        draws.append([(b.electrical_storage.power_efficiency_curve.tolist(),
                       b.electrical_storage.capacity_power_curve.tolist()) for b in env.buildings])
        for b in env.buildings:
            assert np.allclose(b.electrical_storage.capacity_power_curve[1], 1.0)
    assert draws[0] == draws[1]


def test_curves_a_schema_declares_are_kept():
    env = CityLearnEnv(SCHEMA, random_seed=0)
    name = env.buildings[0].name
    declared = [[0.0, 0.5], [1.0, 0.7]]
    env.schema['buildings'][name]['electrical_storage']['attributes']['capacity_power_curve'] = declared
    env.buildings[0].electrical_storage.capacity_power_curve = declared
    apply_datasheet_curves(env)
    assert env.buildings[0].electrical_storage.capacity_power_curve.T.tolist() == declared
