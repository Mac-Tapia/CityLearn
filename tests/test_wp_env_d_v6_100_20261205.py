"""SPEC-016 D-V6-100 (audit 2026-12-05): normalized observations stay in their space; out-of-range values are recorded.

The frozen normalizer of a campaign declares out_of_range_policy 'clip_and_record', but CityLearn's min-max scaling
does not clip: a held-out value outside the train bounds reached the policy outside its observation space. With
normalized observations the Dec-POMDP now clips every value to its space and records it (infos
'observation_clipped' at the step, out_of_range_record() since reset). Raw observations are left untouched.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from gymnasium import spaces

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/experiments/iquitos.yaml'
_DATASET = (yaml.safe_load(CONFIG.read_text(encoding='utf-8')) or {}).get('dataset_root') if CONFIG.exists() else None
TRAIN = (ROOT / _DATASET / 'splits/train_2023/schema.json') if _DATASET else ROOT / 'missing'


def _env(normalized):
    if not TRAIN.exists():
        pytest.skip('the configured dataset splits are not in this checkout')
    from citylearn.v3.environment import make_citylearn_v3_env
    return make_citylearn_v3_env(schema_path=TRAIN, scenario='E1', seed=0, episode_time_steps=6,
                                 normalize_observations=normalized)


def _narrow(env, agent, name):
    """Shrink one bound of the agent's space so the next observation of ``name`` falls outside it."""
    index = env.observation_names(agent).index(name)
    space = env.observation_space(agent)
    low, high = space.low.copy(), space.high.copy()
    low[index] = high[index] = -0.5
    env._observation_spaces[agent] = spaces.Box(low=low, high=high, dtype=np.float32)
    return index


def test_a_normalized_value_outside_its_space_is_clipped_and_recorded():
    env = _env(True)
    try:
        env.reset()
        agent = env.possible_agents[0]
        original = env.observation_space(agent)
        index = _narrow(env, agent, 'outdoor_dry_bulb_temperature')
        zero = {a: np.zeros(env.action_space(a).shape, dtype=np.float32) for a in env.possible_agents}
        for step in range(3):
            observations, _, _, _, infos = env.step(zero)
            assert observations[agent][index] == pytest.approx(-0.5)
            assert infos[agent]['observation_clipped'] == ['outdoor_dry_bulb_temperature']
            for other in env.possible_agents:
                space = env.observation_space(other)
                assert np.all(observations[other] >= space.low) and np.all(observations[other] <= space.high)
        assert env.out_of_range_record()[agent] == {'outdoor_dry_bulb_temperature': 3}
        env._observation_spaces[agent] = original
        env.reset()
        assert env.out_of_range_record() == {}
    finally:
        env.close()


def test_raw_observations_are_not_clipped():
    env = _env(False)
    try:
        env.reset()
        agent = env.possible_agents[0]
        index = _narrow(env, agent, 'outdoor_dry_bulb_temperature')
        observations, _, _, _, infos = env.step(
            {a: np.zeros(env.action_space(a).shape, dtype=np.float32) for a in env.possible_agents})
        assert observations[agent][index] != pytest.approx(-0.5)
        assert infos[agent]['observation_clipped'] == [] and env.out_of_range_record() == {}
    finally:
        env.close()
