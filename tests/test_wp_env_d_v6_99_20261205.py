"""SPEC-016 D-V6-99 (owner, 2026-12-05, 'la red publica es observacion'): the public grid connection point is observed.

The shared flexibility terms of the v3 reward and the peak, ramp and load factor KPIs are computed on the coincident
district net power: the ramp on its change since the last step, the daily peak and 1 - load factor on the max|P| and
mean|P| of the day so far. Before D-V6-99 only the HAPPO and MATD3 critics saw the day accumulators (state(), D-V6-64);
the actors and MAAC's critic, built on the agents' observations, did not. Every agent now observes
``GRID_FIELDS`` = (district power of the last step, day max|P|, day mean|P|), as the next step's reward reads them,
in units of the uncontrolled mean daily peak, before the bill fields.

The unit test uses a bare reward function; the integration tests load the configured dataset
(configs/experiments/iquitos.yaml dataset_root, splits/train_2023) and are skipped when it is not in this checkout.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/experiments/iquitos.yaml'
_DATASET = (yaml.safe_load(CONFIG.read_text(encoding='utf-8')) or {}).get('dataset_root') if CONFIG.exists() else None
TRAIN = (ROOT / _DATASET / 'splits/train_2023/schema.json') if _DATASET else ROOT / 'missing'
STEPS = 50


def _reward():
    from citylearn.v3.reward import CityLearnV3MADRLRewardFunction
    return CityLearnV3MADRLRewardFunction({'central_agent': False, 'seconds_per_time_step': 3600},
                                          algorithm='MATD3', scenario='E1')


def test_the_observed_grid_state_is_what_the_next_step_reads():
    reward = _reward()
    reward.reset()
    assert reward.observed_grid_state(0.0) == (0.0, 0.0, 0.0)
    for hour, net in ((22.0, 30.0), (23.0, -10.0)):
        reward.calculate([{'hour': hour, 'net_electricity_consumption': net, 'electricity_pricing': 0.2,
                           'carbon_intensity': 0.4}])
    last, day_max, day_mean = reward.observed_grid_state(24.0)          # same day: the accumulators of 22-23 h
    assert last == pytest.approx(-10.0) and day_max == pytest.approx(30.0) and day_mean == pytest.approx(20.0)
    assert reward.observed_grid_state(1.0) == (pytest.approx(-10.0), 0.0, 0.0)   # a new day: the ramp keeps P(t-1)


def _env():
    if not TRAIN.exists():
        pytest.skip('the configured dataset splits are not in this checkout')
    from citylearn.v3.environment import make_citylearn_v3_env
    return make_citylearn_v3_env(schema_path=TRAIN, scenario='E1', seed=0, episode_time_steps=STEPS + 2)


def _core(env):
    core = getattr(env, 'unwrapped', env)
    while not hasattr(core, 'reward_function') and hasattr(core, 'env'):
        core = core.env
    return core


def test_every_agent_observes_the_connection_point_before_the_bill_fields():
    from citylearn.v3.bill import FIELDS
    env = _env()
    try:
        observations, _ = env.reset()
        for agent in env.possible_agents:
            names = env.observation_names(agent)
            # D-V6-125: the pending direct CO2 credit follows the debt; D-V6-112: the remaining fraction is last
            n = len(env.GRID_FIELDS) + len(FIELDS) + 3
            assert names[-n:] == list(env.GRID_FIELDS) + list(FIELDS) + [env.DEBT_FIELD, env.CREDIT_FIELD,
                                                                           env.TIME_FIELD]
            assert env.observation_space(agent).shape[0] == len(names) == observations[agent].shape[0]
            space = env.observation_space(agent)
            grid = slice(len(names) - n, len(names) - n + len(env.GRID_FIELDS))
            bound = env.GRID_BOUND
            # D-V6-103: the import headroom is signed (D-V6-135: no export headroom); this schema has no connection
            # limit, so it sits at the bound
            assert space.low[grid].tolist() == [-bound, 0.0, 0.0, -bound]
            assert space.high[grid].tolist() == [bound] * 4
            assert observations[agent][grid].tolist() == [0.0, 0.0, 0.0, bound]   # nothing has flowed at reset
        assert env.state().shape[0] == sum(observations[a].shape[0] for a in env.possible_agents) + 3
    finally:
        env.close()


def test_the_observation_replays_the_district_power_the_reward_settled():
    """Independent replay of the reward's own district power trace: P(t-1), max|P| and mean|P| of the day."""
    env = _env()
    try:
        env.reset()
        core = _core(env)
        reward = core.reward_function
        agent = env.possible_agents[0]
        names = env.observation_names(agent)
        rng = np.random.default_rng(0)
        powers, days = [], []
        for _ in range(STEPS):
            actions = {a: rng.uniform(env.action_space(a).low, env.action_space(a).high).astype(np.float32)
                       for a in env.possible_agents}
            hour = float(core.buildings[0].energy_simulation.hour[core.time_step])
            observations, *_ = env.step(actions)
            powers.append(reward._last_component_breakdown['district']['net_power_kw'])
            days.append(hour)
            next_hour = float(core.buildings[0].energy_simulation.hour[min(core.time_step, STEPS + 1)])
            start = len(days) - 1
            while start > 0 and days[start - 1] <= days[start]:
                start -= 1
            today = np.abs(powers[start:])
            new_day = next_hour < hour
            expected = np.array([powers[-1], 0.0 if new_day else today.max(), 0.0 if new_day else today.mean()])
            scale = env._flex_scale(reward, today.max())
            seen = dict(zip(names, observations[agent]))
            got = np.array([seen[f] for f in env.GRID_FIELDS[:3]], dtype=float)
            assert [seen[f] for f in env.GRID_FIELDS[3:]] == [env.GRID_BOUND]          # D-V6-103/135: no limit here
            assert got == pytest.approx(np.clip(expected / scale, [-env.GRID_BOUND, 0, 0], env.GRID_BOUND),
                                        rel=1e-5, abs=1e-6)
        assert any(h < p for p, h in zip(days, days[1:]))       # the run crossed midnight
    finally:
        env.close()


def test_the_tuple_contract_requires_the_grid_observations():
    import sys
    sys.path.insert(0, str(ROOT))
    from uc3m.application.evaluation import tuple_contract as tc
    env = _env()
    try:
        assert tc.GRID_OBSERVATIONS == tuple(env.GRID_FIELDS)
        names = env.observation_names(env.possible_agents[0])
        assert tc.observation_violations('B', names, billed=True, thermal=True, grid=True) == []
        partial = [n for n in names if n != 'grid_day_max_abs_power']
        assert tc.observation_violations('B', partial, billed=True, thermal=True, grid=True)
    finally:
        env.close()
