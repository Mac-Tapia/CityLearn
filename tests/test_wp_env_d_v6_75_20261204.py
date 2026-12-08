"""SPEC-016 D-V6-75 (owner, 2026-12-04): the demand charge of the v3 reward is spread through a pending debt.

Measured on iquitos_v6_trial15 E1, one year: the gross ``cost_peak_billing`` term reached 500 x its mean
(Building_13 / Building_13, t = 7314), so ``largest_uncontrolled_term`` was 500 and ``term_bound`` 1000. With the debt each
step emits min(debt, c x p_ref_i), the last step of the episode emits the rest, the debt over c x p_ref_i is a local
observation, and the bill and KPIs keep settling the real month peak.

Unit tests use synthetic series; the integration tests load the current dataset, iquitos_v6_trial29
(splits/train_2023; trial15 is retired), and are skipped when it is not in this checkout.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / 'data/campaigns/iquitos_v6_trial29'
TRAIN = DATASET / 'splits/train_2023/schema.json'
STEPS, BUILDINGS, RATE = 24 * 14, 3, 40.0


def _reward(scenario='E1'):
    from citylearn.v3.reward import CityLearnV3MADRLRewardFunction
    return CityLearnV3MADRLRewardFunction({'central_agent': False, 'seconds_per_time_step': 3600},
                                          algorithm='MATD3', scenario=scenario)


def _series(seed=0):
    """Three buildings; on the last day the evening load jumps so a large charge is still owed at the last step."""
    rng = np.random.default_rng(seed)
    hours = np.arange(STEPS) % 24
    nets, prices, carbons = [], [], []
    for b in range(BUILDINGS):
        size = (10.0, 80.0, 400.0)[b]
        solar = np.clip(np.sin((hours - 6) / 12 * np.pi), 0, None) * size * 0.6
        net = size * (0.6 + 0.4 * (hours >= 18)) + rng.normal(0, size * 0.05, STEPS) - solar
        net[-1] += 3.0 * size                       # block hour 23 of the last day: a new month peak at the end
        nets.append(net)
        prices.append(np.where(hours >= 18, 0.25, 0.15))
        carbons.append(np.full(STEPS, 0.45))
    months = 1 + (np.arange(STEPS) >= STEPS // 2)
    block = ((hours >= 18) & (hours <= 23)).astype(float)
    bill = [{'peak_block': block, 'month': months, 'rate': np.full(STEPS, RATE)} for _ in range(BUILDINGS)]
    return nets, prices, carbons, bill


def _run(reward, nets, prices, carbons, bill, final_flag=True):
    """The runtime's BillTracker rule: in block hours the month peak rises to the net power; reset each month."""
    reward.reset()
    rows = []
    peaks, current = [0.0] * BUILDINGS, [None] * BUILDINGS
    for t in range(STEPS):
        observations = []
        for b in range(BUILDINGS):
            if bill[b]['month'][t] != current[b]:
                peaks[b], current[b] = 0.0, bill[b]['month'][t]
            o = {'net_electricity_consumption': nets[b][t], 'electricity_pricing': prices[b][t],
                 'carbon_intensity': carbons[b][t], 'hour': t % 24 + 1,
                 'bill_month_block_peak_kw': peaks[b], 'bill_in_peak_block': float(bill[b]['peak_block'][t]),
                 'bill_demand_usd_kw_month': RATE}
            if final_flag:
                o['episode_final_step'] = float(t == STEPS - 1)
            observations.append(o)
        reward.calculate(observations)
        for b in range(BUILDINGS):
            if bill[b]['peak_block'][t] > 0.5:
                peaks[b] = max(peaks[b], float(nets[b][t]))
        rows.append([dict(c) for c in reward._last_component_breakdown['components']])
    return rows


def _gross(net, bill):
    """Oracle of the gross demand charge per step (citylearn.v3.bill rule), in currency."""
    out, peak, current = np.zeros(STEPS), 0.0, None
    for t in range(STEPS):
        if bill['month'][t] != current:
            peak, current = 0.0, bill['month'][t]
        if bill['peak_block'][t] > 0.5:
            out[t] = bill['rate'][t] * max(0.0, net[t] - peak)
            peak = max(peak, float(net[t]))
    return out


# --- (a) the emitted total is the gross charge, including the rest at the last step ------------------------------
@pytest.mark.parametrize('final_flag', [True, False])
def test_a_the_episode_total_equals_the_gross_charge_with_the_rest_at_the_last_step(final_flag):
    nets, prices, carbons, bill = _series()
    reward = _reward()
    refs = reward.set_baseline_series(nets, prices, carbons, bill_series=bill)
    rows = _run(reward, nets, prices, carbons, bill, final_flag=final_flag)
    c = refs['peak_billing_spread_c']
    assert c == 10.0
    for b in range(BUILDINGS):
        gross = _gross(nets[b], bill[b])
        emitted = np.array([r[b]['raw_cost_peak_billing'] for r in rows])
        assert np.array([r[b]['raw_cost_peak_billing_gross'] for r in rows]) == pytest.approx(gross, rel=1e-9)
        assert emitted.sum() == pytest.approx(gross.sum(), rel=1e-12)
        # the end spike leaves more than one cap owed: the last step pays the rest (without it the sum fell short)
        cap = c * refs['cost_term'][b]
        assert emitted[-1] > cap and rows[-1][b]['peak_billing_debt'] == pytest.approx(0.0, abs=1e-9)


# --- (b) no step but the last exceeds c in normalized units -------------------------------------------------------
def test_b_no_step_but_the_last_exceeds_c_in_normalized_units():
    nets, prices, carbons, bill = _series()
    reward = _reward()
    refs = reward.set_baseline_series(nets, prices, carbons, bill_series=bill)
    rows = _run(reward, nets, prices, carbons, bill)
    c = refs['peak_billing_spread_c']
    for b in range(BUILDINGS):
        norm = np.array([r[b]['norm_cost_peak_billing'] for r in rows])
        assert norm[:-1].max() <= c + 1e-9
        assert norm.max() > c - 1e-9          # the charges are large enough that the cap binds
        gross_norm = _gross(nets[b], bill[b]) / refs['cost_term'][b]
        assert gross_norm[:-1].max() > c      # before D-V6-75 the step emitted all of it


def test_the_spread_rule_is_one_function_shared_by_the_replay_and_the_step():
    from citylearn.v3.reward import CityLearnV3MADRLRewardFunction as R
    emitted = R.spread_demand_charge([0.0, 25.0, 0.0, 0.0, 7.0, 0.0], cap=10.0)
    assert emitted.tolist() == [0.0, 10.0, 10.0, 5.0, 7.0, 0.0]
    assert R.spread_demand_charge([0.0, 0.0, 30.0], cap=10.0).tolist() == [0.0, 0.0, 30.0]   # the rest at the end


# --- (e) without control each axis still contributes its weight W ------------------------------------------------
@pytest.mark.parametrize('scenario', ['E1', 'E2', 'E3'])
def test_e_without_control_each_axis_keeps_its_weight_with_the_spread_charge(scenario):
    nets, prices, carbons, bill = _series()
    reward = _reward(scenario)
    refs = reward.set_baseline_series(nets, prices, carbons, bill_series=bill)
    assert refs['peak_billing_spread_c'] == 10.0
    rows = _run(reward, nets, prices, carbons, bill)
    for axis, weight in reward.axis_weights.items():
        measured = float(np.mean(np.abs([[r[b][f'weighted_{axis}'] for b in range(BUILDINGS)] for r in rows])))
        assert measured == pytest.approx(weight, rel=1e-6), axis


# --- (c) the debt is a local observation and returns to 0 on reset -----------------------------------------------
def _v3_env(steps=48, scenario='E1'):
    if not TRAIN.exists():
        pytest.skip('iquitos_v6_trial29 splits not in this checkout')
    from citylearn.v3.environment import make_citylearn_v3_env
    return make_citylearn_v3_env(schema_path=TRAIN, scenario=scenario, seed=0, episode_time_steps=steps)


def _core(env):
    core = getattr(env, 'unwrapped', env)
    while not hasattr(core, 'reward_function') and hasattr(core, 'env'):
        core = core.env
    return core


def test_c_the_debt_is_observed_by_every_agent_and_returns_to_zero_on_reset():
    from citylearn.v3.bill import FIELDS
    env = _v3_env()
    try:
        observations, _ = env.reset()
        reward = _core(env).reward_function
        for agent in env.possible_agents:
            names = env.observation_names(agent)
            # local observation = CityLearn's (charger-aggregated) observation + the 4 bill fields (D-V6-98: the export
            # price of the public grid) + the debt + the direct CO2 credit (D-V6-125); D-V6-112 appends the remaining
            # fraction of the episode last
            assert names[-7:] == list(FIELDS) + [env.DEBT_FIELD, env.CREDIT_FIELD, env.TIME_FIELD]
            assert env.observation_space(agent).shape[0] == len(names) == observations[agent].shape[0]
            assert observations[agent][-3] == 0.0
            assert env.observation_space(agent).low[-3] == 0.0 and env.observation_space(agent).high[-3] >= 1.0
        # the CTDE state concatenates the local observations, so the critic of every backend sees the debt
        assert env.state().shape[0] == sum(observations[a].shape[0] for a in env.possible_agents) + 3
        seen = False
        for _ in range(30):                          # the first block hour (18:00) raises the month peak from 0
            observations, *_ = env.step({a: env.action_space(a).high for a in env.possible_agents})
            state = reward.peak_debt_state()
            for i, agent in enumerate(env.possible_agents):
                assert observations[agent][-3] == pytest.approx(min(state[i], env._debt_high[i]), rel=1e-5)
            seen = seen or max(state) > 0.0
        assert seen
        observations, _ = env.reset()
        assert all(v == 0.0 for v in reward.peak_debt_state())
        assert all(observations[a][-3] == 0.0 for a in env.possible_agents)
    finally:
        env.close()


# --- KPI and bill: they settle the real month peak, unchanged -----------------------------------------------------
def test_the_bill_keeps_the_gross_charge_while_the_reward_spreads_it():
    env = _v3_env(steps=48)
    try:
        env.reset()
        core = _core(env)
        reward, bill = core.reward_function, core._bill_tracker
        gross = np.zeros((48, len(env.possible_agents)))
        emitted = np.zeros_like(gross)
        for t in range(48):
            env.step({a: env.action_space(a).high for a in env.possible_agents})
            for i, c in enumerate(reward._last_component_breakdown['components']):
                gross[t, i], emitted[t, i] = c['raw_cost_peak_billing_gross'], c['raw_cost_peak_billing']
        hours = core.seconds_per_time_step / 3600.0
        for i, building in enumerate(core.buildings):
            table = bill.tables[i]
            power = np.asarray(building.net_electricity_consumption[:48], dtype=float) / hours
            block = np.asarray(table['peak_block'][:48]) > 0.5
            # citylearn.v3.bill: the month block peak is the real peak of the simulated power (one month here)
            assert bill.peak[i] == pytest.approx(max(0.0, float(power[block].max())), rel=1e-5, abs=1e-6)
            # the gross charge the reward records is the bill's demand charge: rate x the month block peak
            assert gross[:, i].sum() == pytest.approx(float(table['demand_usd_kw_month'][0]) * bill.peak[i], rel=1e-5)
            # and the reward emits that same total by the end of the episode, spread over the steps
            assert emitted[:, i].sum() == pytest.approx(gross[:, i].sum(), rel=1e-6)
            assert (emitted[:-1, i] <= reward._spread_c() * reward._baseline_refs['cost_term'][i] + 1e-6).all()
    finally:
        env.close()


# --- (d) E1, one year: the term bound is a bound again -----------------------------------------------------------
def test_d_e1_one_year_largest_term_and_bound(capsys):
    env = _v3_env(steps=8760, scenario='E1')
    try:
        refs = _core(env).reward_function._baseline_refs
        with capsys.disabled():
            print('\nD-V6-75 trial27 E1 train_2023:', json.dumps({
                'steps': refs['steps'], 'largest_uncontrolled_term': refs['largest_uncontrolled_term'],
                'term_bound': refs['term_bound'], 'peak_billing_spread_c': refs['peak_billing_spread_c']}))
        assert refs['steps'] == 8760
        assert refs['largest_uncontrolled_term'] <= 25.0 and refs['term_bound'] <= 50.0
    finally:
        env.close()
