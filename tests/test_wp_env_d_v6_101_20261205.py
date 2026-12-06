"""SPEC-016 D-V6-101 (audit 2026-12-05): the grid observation survives the training adapter, and held-out splits
reuse the v3 references fitted on train.

B1: the training adapter clips every normalized observation to [0, 1]; the signed district power of D-V6-99 is
therefore encoded as (x / 10 + 1) / 2 when normalized, so an exporting district (x < 0) reaches the actor and the
CTDE state below 0.5 instead of being clipped to 0.
I1: ``frozen_baseline_references`` serves the train references (grid scale, debt and its spread cap, bill bounds)
to a reward or bill tracker built on another split.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/experiments/iquitos.yaml'
_DATASET = (yaml.safe_load(CONFIG.read_text(encoding='utf-8')) or {}).get('dataset_root') if CONFIG.exists() else None
TRAIN = (ROOT / _DATASET / 'splits/train_2023/schema.json') if _DATASET else ROOT / 'missing'
SCRIPTS = ROOT / 'CityLearn/scripts'


def _reward():
    from citylearn.v3.reward import CityLearnV3MADRLRewardFunction
    return CityLearnV3MADRLRewardFunction({'central_agent': False, 'seconds_per_time_step': 3600},
                                          algorithm='MATD3', scenario='E1')


def _series(scale):
    hours = np.arange(48) % 24
    nets = [scale * (1.0 + 0.5 * np.sin(hours / 24 * 2 * np.pi)) for _ in range(2)]
    return nets, [np.full(48, 0.1)] * 2, [np.full(48, 0.6)] * 2


def test_frozen_references_replace_the_loaded_split_ones():
    from citylearn.v3.reward import frozen_baseline_references
    train = _reward().set_baseline_series(*_series(10.0))
    held_out = _reward().set_baseline_series(*_series(40.0))
    assert held_out['flex_terms']['daily_peak'] != pytest.approx(train['flex_terms']['daily_peak'])
    with frozen_baseline_references(train):
        frozen = _reward().set_baseline_series(*_series(40.0))
    assert frozen['frozen_from'] == 'train'
    assert frozen['flex_terms'] == train['flex_terms'] and frozen['cost_term'] == train['cost_term']
    assert _reward().set_baseline_series(*_series(40.0)).get('frozen_from') is None      # restored after the block
    with frozen_baseline_references(train), pytest.raises(ValueError, match='buildings'):
        nets, prices, carbons = _series(40.0)
        _reward().set_baseline_series(nets + nets[:1], prices + prices[:1], carbons + carbons[:1])


def test_an_exporting_district_reaches_the_actor_and_the_state_below_one_half():
    if not TRAIN.exists():
        pytest.skip('the configured dataset splits are not in this checkout')
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import citylearn_v3_training_common as common
    adapter = common.CityLearnV3BackendAdapter(schema_path=str(TRAIN), scenario='E1', seed=0, episode_time_steps=30,
                                               normalize_observations=True)
    try:
        adapter.reset()
        env = adapter.env
        core = env.env
        while not hasattr(core, 'reward_function'):
            core = core.env
        agent = adapter.agents[0]
        names = env.observation_names(agent)
        index = names.index('grid_district_net_power')
        offset = sum(env.observation_space(a).shape[0] for a in env.possible_agents[:env.possible_agents.index(agent)])
        seen_export = False
        for _ in range(28):
            observations, *_ = adapter.step_env_units([np.zeros(adapter.action_dims[a]) for a in adapter.agents])
            power = core.reward_function._last_component_breakdown['district']['net_power_kw']
            scale = env._flex_scale(core.reward_function, 1.0)
            expected = float(np.clip((power / scale / env.GRID_BOUND + 1.0) / 2.0, 0.0, 1.0))
            value = float(np.asarray(observations[agent]).reshape(-1)[index])
            assert value == pytest.approx(expected, abs=1e-5)
            assert float(adapter._state_array()[offset + index]) == pytest.approx(expected, abs=1e-5)
            seen_export = seen_export or power < 0.0
            if power < 0.0:
                assert value < 0.5
        assert seen_export, 'no exporting hour in the first 28 steps'
    finally:
        adapter.env.close()
