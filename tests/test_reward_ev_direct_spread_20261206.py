"""SPEC-016 D-V6-125 (owner 2026-12-06, «repartir con deuda»): the direct CO2 term is spread through a pending credit.

Measured on iquitos_v6_trial27 train_2023 E1 without control: carbon_ev_direct (D-V6-97) was non-zero in about 3 %
of the hours, at the step a served trip is recorded, and reached 331 x its mean (Building_11, t = 7593); since
term_bound is one global bound, it rose to 662 for every term. Like the demand charge of D-V6-75, each step's avoided
kg joins a pending credit, every step emits min(credit, c x d_ref_i) and the last step the rest, so the episode
total and the KPI are unchanged; the credit over c x d_ref_i is a local observation (``ev_direct_co2_credit``).

Unit tests use the stand-ins of test_reward_ev_direct_co2_20261205; the integration tests load the configured
dataset (iquitos_v6_trial27) and are skipped when it is not in the checkout.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from citylearn.v3.reward import CityLearnV3MADRLRewardFunction

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / 'data/campaigns/iquitos_v6_trial29'
TRAIN = DATASET / 'splits/train_2023/schema.json'
CLASSES = {'moto': {'kwh_per_km': 0.039, 'tailpipe_co2_kg_per_km': 0.0481}}
SCHEMA = {'electric_vehicle_classes': CLASSES,
          'buildings': {'Building_0': {'chargers': {'b0_moto': {'hardware': {'vehicle_class': 'moto'}}}}}}
STEPS = 96
KG_PER_KWH = 0.0481/0.039


def _impulses(every=24, kwh=6.0):
    """Served moto trip kWh: an impulse every ``every`` steps, as a trip is recorded only when it is served."""
    served = np.zeros(STEPS)
    served[5::every] = kwh
    return served


def _reward(served):
    building = SimpleNamespace(name='Building_0', time_step=0,
                               electric_vehicle_chargers=[SimpleNamespace(charger_id='b0_moto')],
                               _ev_served_trip_kwh_by_class={'moto': served})
    reward = CityLearnV3MADRLRewardFunction({'seconds_per_time_step': 3600, 'central_agent': False},
                                            algorithm='MATD3', scenario='E2')
    reward.attach_buildings([building])
    reward._baseline_net = lambda i, o, n: n
    factors = reward.ev_direct_factors(SCHEMA, [building])
    reward.attach_ev_direct_factors(factors)
    hours = np.arange(STEPS) % 24
    refs = reward.set_baseline_series([40 + 10*np.sin(hours/24*2*np.pi)], [np.full(STEPS, 0.2)],
                                      [np.full(STEPS, 0.6669)],
                                      ev_direct_series=[reward.ev_direct_series(factors[0], {'moto': served})])
    return reward, building, refs


def _run(reward, building):
    reward.reset()
    rows = []
    for t in range(STEPS):
        building.time_step = t
        reward.calculate([{'net_electricity_consumption': 40.0, 'electricity_pricing': 0.2,
                           'carbon_intensity': 0.6669, 'episode_final_step': float(t == STEPS - 1)}])
        rows.append(dict(reward._last_component_breakdown['components'][0]))
    return rows


def test_the_episode_total_is_the_avoided_co2_and_only_the_last_step_exceeds_c():
    served = _impulses()
    reward, building, refs = _reward(served)
    rows = _run(reward, building)
    c, d_ref = refs['ev_direct_spread_c'], refs['carbon_ev_direct_term'][0]
    assert c == 10.0 and d_ref == pytest.approx(float(np.mean(served))*KG_PER_KWH)
    gross = np.array([r['raw_carbon_ev_direct_gross'] for r in rows])
    emitted = np.array([r['raw_carbon_ev_direct'] for r in rows])
    assert gross.sum() == pytest.approx(-served.sum()*KG_PER_KWH)
    assert emitted.sum() == pytest.approx(gross.sum(), rel=1e-12)            # the KPI total is unchanged
    norm = np.array([r['norm_carbon_ev_direct'] for r in rows])
    assert np.all(-norm[:-1] <= c + 1e-9)                                     # bounded by c, not clipped
    assert -(gross/d_ref).min() > c                                           # each impulse was larger than c
    assert rows[-1]['ev_direct_credit'] == pytest.approx(0.0, abs=1e-12)     # the last step emits the rest


def test_the_credit_is_observed_over_c_times_the_reference_and_returns_to_zero_on_reset():
    reward, building, refs = _reward(_impulses())
    cap = refs['ev_direct_spread_c']*refs['carbon_ev_direct_term'][0]
    reward.reset()
    seen = 0.0
    for t in range(30):
        building.time_step = t
        reward.calculate([{'net_electricity_consumption': 40.0, 'electricity_pricing': 0.2,
                           'carbon_intensity': 0.6669, 'episode_final_step': 0.0}])
        credit = reward._last_component_breakdown['components'][0]['ev_direct_credit']
        assert reward.direct_credit_state()[0] == pytest.approx(credit/cap)
        seen = max(seen, credit)
    assert seen > 0.0
    reward.reset()
    building.time_step = 0
    assert reward.direct_credit_state() == [0.0]


def test_the_replay_gives_the_declared_bound_and_the_global_bound_no_longer_follows_the_impulse():
    served = _impulses(every=48, kwh=40.0)
    reward, _, refs = _reward(served)
    peak = refs['ev_direct_credit_peak'][0]
    assert peak > 0.0 and reward.direct_credit_bound(0) == pytest.approx(max(2.0*peak, 1.0))
    # gross impulse over its mean = STEPS / impulses = 48; spread, no step but the last exceeds c
    assert served.max()/served.mean() == pytest.approx(48.0)
    assert refs['largest_uncontrolled_term'] < 48.0


def test_a_building_without_the_direct_term_keeps_no_credit():
    reward, building, _ = _reward(_impulses())
    reward.attach_ev_direct_factors([{}])
    reward.reset()
    reward.calculate([{'net_electricity_consumption': 40.0, 'electricity_pricing': 0.2, 'carbon_intensity': 0.6669}])
    assert reward._last_component_breakdown['components'][0]['ev_direct_credit'] == 0.0


# --- integration on the configured dataset ---------------------------------------------------------------------
def _v3_env(steps=72, normalized=False):
    if not TRAIN.exists():
        pytest.skip('iquitos_v6_trial29 splits not in this checkout')
    from citylearn.v3.environment import make_citylearn_v3_env
    return make_citylearn_v3_env(schema_path=TRAIN, scenario='E1', seed=0, episode_time_steps=steps,
                                 normalize_observations=normalized)


def _core(env):
    core = getattr(env, 'unwrapped', env)
    while not hasattr(core, 'reward_function') and hasattr(core, 'env'):
        core = core.env
    return core


def test_every_agent_observes_its_pending_credit_after_the_debt():
    env = _v3_env()
    try:
        observations, _ = env.reset()
        reward = _core(env).reward_function
        for agent in env.possible_agents:
            names = env.observation_names(agent)
            assert names[-3:] == [env.DEBT_FIELD, env.CREDIT_FIELD, env.TIME_FIELD]
            assert observations[agent][-2] == 0.0
            assert env.observation_space(agent).high[-2] == pytest.approx(env._credit_high[env.possible_agents.index(agent)])
        seen = False
        for _ in range(60):
            observations, *_ = env.step({a: env.action_space(a).high for a in env.possible_agents})
            state = reward.direct_credit_state()
            for i, agent in enumerate(env.possible_agents):
                assert observations[agent][-2] == pytest.approx(min(state[i], env._credit_high[i]), rel=1e-5, abs=1e-6)
            seen = seen or max(state) > 0.0
        assert seen
    finally:
        env.close()


def test_the_frozen_train_references_carry_the_credit_peak_and_a_bounded_global_term():
    normalizer = DATASET / 'normalizer.json'
    if not normalizer.exists():
        pytest.skip('iquitos_v6_trial29 normalizer not in this checkout')
    refs = json.loads(normalizer.read_text(encoding='utf-8'))['v3_references']
    peaks = refs['ev_direct_credit_peak']
    assert len(peaks) == 14 and all(p is not None and p > 0.0 for p in peaks)
    assert refs['ev_direct_spread_c'] == 10.0
    # before D-V6-125 the impulse made it 331 and term_bound 662
    assert refs['largest_uncontrolled_term'] <= 25.0 and refs['term_bound'] <= 50.0
