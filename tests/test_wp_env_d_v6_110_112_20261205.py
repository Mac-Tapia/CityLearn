"""SPEC-016 D-V6-110, D-V6-111 and D-V6-112 (independent audit of 2026-12-05, owner: 'corrige los hallazgos').

D-V6-110 (I2): on a held-out split the bound of the bill peak observation (BillTracker.peak_bound) and the bound of the
pending demand charge (CityLearnDecPOMDPEnv._debt_high) were re-estimated from the loaded split. Like the export and
demand bounds (D-V6-101) they are now fitted on train (fresh_observations.fit_v3_references stores
``bill_peak_bound`` and ``bill_debt_bound``) and served by citylearn.v3.reward.frozen_baseline_references.
Kapoor & Narayanan (2023), Patterns 4(9):100804, doi 10.1016/j.patter.2023.100804, leakage L1.2.

D-V6-111 (I3): every socket is its own action, so every socket is observed (connected, SOC, pending kWh, hours to
departure) after the per-class aggregates of D-V6-49. Nweye et al. (2025), doi 10.1080/19401493.2024.2418813;
Orfanoudakis et al. (2025) EV2Gym, doi 10.1109/TITS.2024.3510945.

D-V6-112 (M1): the reward settles the pending demand charge at the episode's last step (D-V6-75), so every agent
observes the remaining fraction of the episode. Pardo, Tavakoli, Levdik & Kormushev (2018), ICML, PMLR 80:4045-4054.

Each test fails on the behaviour before the fix (named in its docstring). The integration tests load the configured
dataset (configs/experiments/iquitos.yaml dataset_root, splits/train_2023) and skip when it is not in this checkout.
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
SOCKET_FEATURES = ('connected', 'soc', 'pending_kwh', 'departure_h')


def _env(steps, normalized=False):
    if not TRAIN.exists():
        pytest.skip('the configured dataset splits are not in this checkout')
    from citylearn.v3.environment import make_citylearn_v3_env
    return make_citylearn_v3_env(schema_path=TRAIN, scenario='E1', seed=0, episode_time_steps=steps,
                                 normalize_observations=normalized)


def _core(env):
    core = getattr(env, 'unwrapped', env)
    while not hasattr(core, 'reward_function') and hasattr(core, 'env'):
        core = core.env
    return core


# --------------------------------------------------------------------------------------------- D-V6-110 (I2)

def test_d_v6_110_held_out_peak_and_debt_bounds_are_the_train_ones():
    """Before the fix BillTracker.peak_bound and _debt_high ignored the frozen references (re-estimated per split)."""
    from citylearn.v3.bill import FIELDS
    from citylearn.v3.reward import frozen_baseline_references
    env = _env(4)
    try:
        refs = dict(_core(env).reward_function._baseline_refs)
        estimated_peak = list(env._bill.peak_bound)
        estimated_debt = list(env._debt_high)
    finally:
        env.close()
    n = len(estimated_peak)
    frozen_peak = [3.0 * v + 7.0 for v in estimated_peak]        # values no split estimate produces
    frozen_debt = [2.0 * v + 11.0 for v in estimated_debt]
    refs.update(bill_peak_bound=frozen_peak, bill_debt_bound=frozen_debt)
    with frozen_baseline_references(refs):
        env = _env(4)
        try:
            assert env._bill.peak_bound == pytest.approx(frozen_peak)
            assert env._debt_high == pytest.approx(frozen_debt)
            for i, agent in enumerate(env.possible_agents):
                names = env.observation_names(agent)
                high = env.observation_space(agent).high
                assert high[names.index('bill_month_block_peak_kw')] == pytest.approx(frozen_peak[i], rel=1e-6)
                assert high[names.index(env.DEBT_FIELD)] == pytest.approx(frozen_debt[i], rel=1e-6)
            assert set(FIELDS) <= set(env.observation_names(env.possible_agents[0]))
        finally:
            env.close()
    for key in ('bill_peak_bound', 'bill_debt_bound'):
        wrong = {**refs, key: (frozen_peak if key == 'bill_peak_bound' else frozen_debt)[:n - 1]}
        with frozen_baseline_references(wrong), pytest.raises(ValueError, match=key):
            _env(4).close()


def test_d_v6_110_fit_v3_references_stores_the_peak_and_debt_bounds(monkeypatch):
    """Before the fix fit_v3_references stored only bill_export_bound and bill_demand_bound."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    fresh = pytest.importorskip('uc3m.adapters.citylearn.fresh_observations')
    from uc3m.application.dataset.splits import NormalizerSpec
    import citylearn.v3.environment as environment

    class _Reward:
        _baseline_refs = {'cost_term': [1.0, 2.0]}

    class _Core:
        reward_function = _Reward()

    class _Bill:
        export_bound, demand_bound, peak_bound = [0.1, 0.2], [5.0, 6.0], [40.0, 50.0]

    class _Env:
        env = _Core()
        _bill = _Bill()
        _debt_high = [3.0, 4.0]

        def close(self):
            pass

    monkeypatch.setattr(environment, 'make_citylearn_v3_env', lambda **_: _Env())
    spec = NormalizerSpec(fit_scope='train', train_split_sha256='x', bounds={}, periodic_bounds={},
                          out_of_range_policy='clip_and_record', train_fit_hash='y')
    refs = fresh.fit_v3_references(Path('unused'), spec)
    assert refs['bill_peak_bound'] == [40.0, 50.0]
    assert refs['bill_debt_bound'] == [3.0, 4.0]
    assert refs['bill_export_bound'] == [0.1, 0.2] and refs['bill_demand_bound'] == [5.0, 6.0]


# --------------------------------------------------------------------------------------------- D-V6-111 (I3)

def _socket_reference(core, charger):
    """Independent read of one socket from its charger simulation (the t - 1 SOC index of D-M3-23)."""
    from citylearn.v3.charger_aggregate import DEPARTURE_BOUND_H
    t = core.time_step
    sim = charger.charger_simulation
    state = sim.electric_vehicle_charger_state[t] if t < len(sim.electric_vehicle_charger_state) else 3
    ev = getattr(charger, 'connected_electric_vehicle', None)
    if state != 1 or ev is None:
        return [0.0, 0.0, 0.0, 0.0]
    soc = float(ev.battery.soc[max(t - 1, 0)])
    pending = max(0.0, float(sim.electric_vehicle_required_soc_departure[t]) - soc) * float(ev.battery.capacity)
    return [1.0, soc, pending, min(float(max(sim.electric_vehicle_departure_time[t], 0)), DEPARTURE_BOUND_H)]


def test_d_v6_111_every_socket_is_observed_after_the_class_aggregates():
    """Before the fix the agent observed only the per-class aggregates: no ev_socket_* name existed."""
    env = _env(30)
    try:
        observations, _ = env.reset()
        core = _core(env)
        aggregator = env._charger_aggregator
        assert aggregator is not None
        connected_seen = False
        for step in range(26):
            for i, agent in enumerate(env.possible_agents):
                building = core.buildings[i]
                names = env.observation_names(agent)
                chargers = list(building.electric_vehicle_chargers or [])
                socket_names = [f'ev_socket_{c.charger_id}_{f}' for c in chargers for f in SOCKET_FEATURES]
                start = names.index(socket_names[0]) if chargers else None
                if chargers:
                    # sockets in building charger order, right after the last class aggregate
                    assert names[start:start + len(socket_names)] == socket_names
                    assert names[start - 1].startswith('ev_') and names[start - 1].endswith('_queue_pending_kwh')
                values = dict(zip(names, observations[agent]))
                for c in chargers:
                    expected = _socket_reference(core, c)
                    got = [values[f'ev_socket_{c.charger_id}_{f}'] for f in SOCKET_FEATURES]
                    assert got == pytest.approx(expected, rel=1e-5, abs=1e-6)
                    connected_seen = connected_seen or expected[0] == 1.0
                # the class aggregates are the sum and mean of their sockets
                for kind, group in aggregator.groups[i].items():
                    rows = [[values[f'ev_socket_{c.charger_id}_{f}'] for f in SOCKET_FEATURES] for c in group]
                    on = [r for r in rows if r[0] == 1.0]
                    assert values[f'ev_{kind}_occupied_fraction'] == pytest.approx(len(on) / len(group), abs=1e-6)
                    assert values[f'ev_{kind}_pending_kwh'] == pytest.approx(sum(r[2] for r in on), rel=1e-5, abs=1e-5)
                    assert values[f'ev_{kind}_soc_mean'] == pytest.approx(
                        float(np.mean([r[1] for r in on])) if on else 0.0, rel=1e-5, abs=1e-6)
                space = env.observation_space(agent)
                assert space.shape[0] == len(names) == observations[agent].shape[0]
                for c in chargers:
                    kind = next(k for k, g in aggregator.groups[i].items() if c in g)
                    j = names.index(f'ev_socket_{c.charger_id}_connected')
                    assert space.low[j:j + 4].tolist() == [0.0] * 4
                    assert space.high[j:j + 4] == pytest.approx(
                        [1.0, 1.0, aggregator.capacity[i][kind], 24.0])
            observations, *_ = env.step({a: env.action_space(a).high for a in env.possible_agents})
        assert connected_seen, 'no vehicle connected in the first steps'
        assert env.state().shape[0] == sum(observations[a].shape[0] for a in env.possible_agents) + 3
    finally:
        env.close()


def test_d_v6_111_normalized_sockets_are_over_their_bounds():
    """Normalized: connected and SOC as is, pending over the class capacity, departure over 24 h, all in [0, 1]."""
    raw, norm = _env(30), _env(30, normalized=True)
    try:
        obs_raw, _ = raw.reset()
        obs_norm, _ = norm.reset()
        aggregator = norm._charger_aggregator
        for _ in range(20):
            for i, agent in enumerate(raw.possible_agents):
                names, norm_names = raw.observation_names(agent), norm.observation_names(agent)
                # periodic features are encoded as cos/sin when normalized; the socket block is named alike
                assert [x for x in norm_names if x.startswith('ev_socket_')] == \
                    [x for x in names if x.startswith('ev_socket_')]
                r, n = dict(zip(names, obs_raw[agent])), dict(zip(norm_names, obs_norm[agent]))
                names = norm_names
                for kind, group in aggregator.groups[i].items():
                    cap = aggregator.capacity[i][kind]
                    for c in group:
                        key = f'ev_socket_{c.charger_id}_'
                        assert n[key + 'connected'] == pytest.approx(r[key + 'connected'])
                        assert n[key + 'soc'] == pytest.approx(r[key + 'soc'], abs=1e-6)
                        assert n[key + 'pending_kwh'] == pytest.approx(min(r[key + 'pending_kwh'] / cap, 1.0), abs=1e-6)
                        assert n[key + 'departure_h'] == pytest.approx(r[key + 'departure_h'] / 24.0, abs=1e-6)
                space = norm.observation_space(agent)
                socket = [j for j, name in enumerate(names) if name.startswith('ev_socket_')]
                assert space.low[socket].tolist() == [0.0] * len(socket)
                assert space.high[socket].tolist() == [1.0] * len(socket)
            act = {a: raw.action_space(a).high for a in raw.possible_agents}
            obs_raw, *_ = raw.step(act)
            obs_norm, *_ = norm.step(act)
    finally:
        raw.close()
        norm.close()


# --------------------------------------------------------------------------------------------- D-V6-112 (M1)

@pytest.mark.parametrize('normalized', [False, True])
def test_d_v6_112_every_agent_observes_the_remaining_fraction_of_the_episode(normalized):
    """Before the fix no observation told the agent how many steps remained until episode_final_step."""
    steps = 5
    env = _env(steps, normalized=normalized)
    try:
        observations, _ = env.reset()
        core = _core(env)
        assert int(core.time_steps) == steps
        for agent in env.possible_agents:
            names = env.observation_names(agent)
            assert names[-1] == env.TIME_FIELD == 'episode_remaining_fraction'
            assert names[-3:-1] == [env.DEBT_FIELD, env.CREDIT_FIELD]          # D-V6-125: the credit after the debt
            space = env.observation_space(agent)
            assert (space.low[-1], space.high[-1]) == (0.0, 1.0)
            assert observations[agent][-1] == pytest.approx(1.0)
        t, done = 0, False
        while not done:
            observations, _, terminated, truncated, _ = env.step(
                {a: np.zeros(env.action_space(a).shape, dtype=np.float32) for a in env.possible_agents})
            t += 1
            done = any(terminated.values()) or any(truncated.values())
            expected = max(steps - 1 - t, 0) / (steps - 1)
            assert int(core.time_step) == t
            for agent in env.possible_agents:
                assert observations[agent][-1] == pytest.approx(expected)
            if t == steps - 1:
                assert expected == 0.0       # the observation of the step whose reward emits the rest of the debt
        assert env.state().shape[0] == sum(observations[a].shape[0] for a in env.possible_agents) + 3
        assert env.state_space.shape == env.state().shape
    finally:
        env.close()
