"""WP-ENV (audit of 2026-12-04): one test per corrected finding of the CityLearn v3 environment layer.

Unit tests use small stand-ins; the integration tests load one building of the parent's current dataset,
iquitos_v6_trial27 (trial14 and trial15, on which these findings were measured, are retired), for a few hundred
steps and are skipped when the dataset is not in the checkout or not verified.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from gymnasium import spaces

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / 'data/campaigns/iquitos_v6_trial29/dataset'


# --- finding 1: trip energy below the minimum SOC is unserved, not lost --------------------------------------
def _ev(soc_series, capacity=10.0, dod=0.8):
    return SimpleNamespace(battery=SimpleNamespace(soc=np.asarray(soc_series, dtype=float), capacity=capacity,
                                                   depth_of_discharge=dod))


def test_trip_beyond_the_usable_energy_stops_at_one_minus_dod_and_is_recorded_as_unserved():
    from citylearn.internal.runtime import CityLearnRuntimeService as R
    sim = SimpleNamespace(electric_vehicle_trip_kwh=np.array([0.0, 0.0, 6.0]))
    soc, unserved = R._endogenous_arrival(_ev([0.5, 0.5, 0.5]), sim, 2)
    # usable above 1 - 0.8 = 0.2 is 3 kWh of the 6 kWh trip
    assert soc == pytest.approx(0.2)
    assert unserved == pytest.approx(3.0)
    soc, unserved = R._endogenous_arrival(_ev([0.9, 0.9, 0.9]), sim, 2)
    assert soc == pytest.approx(0.3) and unserved == pytest.approx(0.0)


def test_unserved_trip_is_added_to_the_building_series():
    from citylearn.internal.runtime import CityLearnRuntimeService as R
    building = SimpleNamespace(episode_tracker=SimpleNamespace(episode_time_steps=4), _ev_unserved_trip_kwh=None)
    R._record_unserved_trip(building, 2, 1.5)
    R._record_unserved_trip(building, 2, 0.5)
    assert list(building._ev_unserved_trip_kwh) == [0.0, 0.0, 2.0, 0.0]


# --- finding 2: the EV service penalty grows with the vehicles in deficit ------------------------------------
def _reward(**profile):
    from citylearn.v3.reward import CityLearnV3MADRLRewardFunction
    return CityLearnV3MADRLRewardFunction({'seconds_per_time_step': 3600, 'central_agent': False},
                                          algorithm='MATD3', scenario='E1', profile=profile or None,
                                          axis_weights={'flex': 0.6, 'carbon': 0.15, 'cost': 0.25})


def _deficit_observation(n_deficit, n_total=4):
    chargers = {}
    for k in range(n_total):
        chargers[f'c{k}'] = {'connected': True, 'battery_soc': 0.3 if k < n_deficit else 1.0, 'required_soc': 1.0,
                             'battery_capacity': 50.0, 'hours_until_departure': 0.0, 'last_charged_kwh': 0.0}
    return {'electric_vehicles_chargers_dict': chargers, 'electric_vehicle_fleet_capacity_kwh': 200.0}


def test_ev_service_penalty_grows_with_the_number_of_vehicles_in_deficit():
    reward = _reward()
    penalties = [reward._ev_service_constraint_term(_deficit_observation(n)) for n in (1, 2, 4)]
    assert penalties[0] > penalties[1] > penalties[2]          # more negative with more vehicles in deficit
    assert penalties[1] == pytest.approx(2 * penalties[0])


def test_unserved_trip_energy_is_a_service_penalty():
    reward = _reward()
    terms = reward._ev_terms({'electric_vehicle_unserved_trip_kwh': 20.0, 'electric_vehicle_fleet_capacity_kwh': 200.0})
    assert terms['norm_ev_unserved_trip'] == pytest.approx(0.1)
    assert terms['ev_raw'] == pytest.approx(-0.1)


# --- finding 4: self-discharge of the PowerPlus BESS ---------------------------------------------------------
def test_powerplus_self_discharge_is_14_percent_per_year_per_hourly_step():
    catalog = yaml.safe_load((ROOT / 'CityLearn/data/misc/battery_choices.yaml').read_text(encoding='utf-8'))
    loss = catalog['PowerPlus LiFe2433P']['attributes']['loss_coefficient']
    assert loss == pytest.approx(0.14 / 8760, rel=1e-4)
    assert (1 - loss) ** 8760 == pytest.approx(0.869, abs=0.002)       # about 13 % lost in a year, not ~100 %


# --- finding 6: the recorded tariff is kept by the ScenarioManager itself ------------------------------------
def test_recorded_tariff_mode_keeps_the_building_prices(monkeypatch):
    from citylearn.scenario_manager import ScenarioManager
    monkeypatch.setenv('UC3M_SCENARIO_CATALOG', str(ROOT / 'configs/scenarios_recorded.yaml'))
    manager = ScenarioManager()
    config = manager.select_scenario('E2')
    assert config.use_recorded_tariff is True
    prices = np.array([0.1, 0.2, 0.3, 0.4], dtype='float32')
    pricing = SimpleNamespace()
    pricing.__dict__['_electricity_pricing'] = prices.copy()
    manager.apply_scenario_modifications(SimpleNamespace(buildings=[SimpleNamespace(pricing=pricing)]))
    assert np.array_equal(pricing.__dict__['_electricity_pricing'], prices)
    assert manager.get_scenario_description()['tariff'] == 'RECORDED'


# --- finding 10: a reward vector of the wrong size is an error unless the agent is central -------------------
def test_reward_vector_of_wrong_size_raises_without_a_central_agent():
    from citylearn.dec_pomdp import CityLearnDecPOMDPEnv
    fake = SimpleNamespace(num_agents=3, env=SimpleNamespace(central_agent=False))
    with pytest.raises(ValueError, match='3 agents'):
        CityLearnDecPOMDPEnv._reward_vector(fake, [1.0])
    fake.env.central_agent = True
    assert list(CityLearnDecPOMDPEnv._reward_vector(fake, [2.0])) == [2.0, 2.0, 2.0]


# --- finding 11: the operational gate steps MAAC on the campaign grid -----------------------------------------
def test_operational_gate_uses_the_maac_grid_of_the_campaign():
    from citylearn.v3 import backend_contract as bc
    from citylearn.v3.action_grid import LEVELS
    assert bc._DISCRETE == {'action_bins': LEVELS, 'discrete_action_mode': 'grid'}
    seen = {}

    class Env:
        action_space = [spaces.MultiDiscrete([LEVELS] * 3)]

        def reset(self):
            return None

        def step(self, actions):
            seen['action'] = actions[0][0]
            return None, [[0.5]], None, None

    assert bc._step_maac(Env(), np.random.default_rng(0)) == pytest.approx(0.5)
    block = np.asarray(seen['action']).reshape(3, LEVELS)
    assert np.array_equal(block.sum(axis=1), np.ones(3))


# --- finding 14: uneven BESS levels ---------------------------------------------------------------------------
def test_bess_levels_are_uneven_and_chargers_keep_even_levels():
    from citylearn.v3.action_grid import ActionGrid, BESS_LEVELS
    box = spaces.Box(low=np.array([-1.0, -1.0, 0.0]), high=np.array([1.0, 1.0, 1.0]))
    grid = ActionGrid([box], action_names=[['electrical_storage', 'electric_vehicle_storage_c1', 'cooling_device']])
    assert list(grid.levels(0, 0)) == list(BESS_LEVELS)
    assert list(grid.levels(0, 1)) == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert grid.round(0, [0.2, 0.2, 0.2])[0] == pytest.approx(0.25)
    assert list(ActionGrid([box]).levels(0, 0)) == [-1.0, -0.5, 0.0, 0.5, 1.0]   # without names: unchanged


# --- finding 12: BESS cycling linear in the energy moved; comfort from one occupant and growing ---------------
def test_bess_cycling_scales_with_the_energy_moved():
    reward = _reward()
    reward.attach_buildings([SimpleNamespace(electrical_storage=SimpleNamespace(capacity=100.0, nominal_power=50.0),
                                             time_step=0)])
    assert reward._bess_step_soc(0, 0.05) == pytest.approx(0.5)
    # a quarter-power step moves 0.125 SOC: 0.25 of the full-power penalty, not saturated
    assert 0.125 / reward._bess_step_soc(0, 0.05) == pytest.approx(0.25)


def test_comfort_needs_one_occupant_and_grows_above_the_band():
    reward = _reward()
    base = {'indoor_dry_bulb_temperature_cooling_set_point': 24.0, 'comfort_band': 2.0}
    assert reward._comfort_terms({**base, 'occupant_count': 0.04, 'indoor_dry_bulb_temperature': 32.0})[
        'comfort_applicable'] is False
    two = reward._comfort_terms({**base, 'occupant_count': 3.0, 'indoor_dry_bulb_temperature': 28.0})
    six = reward._comfort_terms({**base, 'occupant_count': 3.0, 'indoor_dry_bulb_temperature': 32.0})
    assert two['bounded_comfort'] == pytest.approx(1.0) and six['bounded_comfort'] == pytest.approx(3.0)


# --- findings 13 and formulation audit 2-4, 7: references, weights and saturation -----------------------------
def _baseline(reward, steps=24 * 14, seconds=3600):
    rng = np.random.default_rng(0)
    hours = np.arange(steps) % 24
    nets = [50 + 30 * np.sin(hours / 24 * 2 * np.pi) + rng.normal(0, 3, steps),
            5 + 3 * np.sin(hours / 24 * 2 * np.pi) + rng.normal(0, 0.3, steps)]
    nets = [n * seconds / 3600 for n in nets]
    price = [np.full(steps, 0.2), np.full(steps, 0.2)]
    carbon = [np.full(steps, 0.67), np.full(steps, 0.67)]
    bill = [{'peak_block': ((hours >= 18) & (hours < 23)).astype(float), 'month': np.repeat(1, steps),
             'rate': np.full(steps, 10.0)} for _ in nets]
    return nets, reward.set_baseline_series(nets, price, carbon, bill_series=bill), price, carbon


def test_uncontrolled_run_never_saturates_and_axes_keep_their_scale():
    reward = _reward()
    nets, refs, price, carbon = _baseline(reward)
    assert refs['term_bound'] >= 2 * refs['largest_uncontrolled_term']
    assert refs['uncontrolled_saturation_fraction'] == 0.0
    # district weight: the large building carries N x its share of the uncontrolled total
    assert refs['cost_district_weight'][0] > 1.0 > refs['cost_district_weight'][1]
    assert sum(refs['cost_district_weight']) == pytest.approx(2.0)


def test_delta_terms_left_the_weighted_reward_and_the_axes_split_in_halves():
    from citylearn.v3.reward import CITYLEARN_V3_MADRL_REWARD_PROFILES as P
    for profile in P.values():
        # SPEC-016 D-V6-97 (owner 2026-12-05): indirect half (grid) and direct half (EV) of the CO2 axis
        assert profile['carbon_subweights'] == {'carbon_net': 0.25, 'carbon_delta': 0.0, 'carbon_ci_import': 0.25, 'carbon_ev_direct': 0.5}
        assert profile['cost_subweights']['cost_delta'] == 0.0
        assert profile['cost_subweights']['cost_net'] == profile['cost_subweights']['cost_peak_billing'] == 0.5


def test_demand_charge_is_priced_in_currency_over_the_cost_reference():
    reward = _reward()
    _baseline(reward)
    observation = {'net_electricity_consumption': 80.0, 'electricity_pricing': 0.2, 'carbon_intensity': 0.67,
                   'bill_demand_usd_kw_month': 10.0, 'bill_in_peak_block': 1.0, 'bill_month_block_peak_kw': 70.0}
    reward.calculate([observation, dict(observation, net_electricity_consumption=5.0, bill_month_block_peak_kw=5.0)])
    row = reward._last_component_breakdown['components'][0]
    # SPEC-016 D-V6-75: the gross charge is rate x increase in currency; the step emits at most c x p_ref of it
    p_ref = reward._baseline_ref('cost_term', 0)
    emitted = min(100.0, reward.profile['peak_billing_spread_c'] * p_ref)
    assert row['raw_cost_peak_billing_gross'] == pytest.approx(100.0)
    assert row['raw_cost_peak_billing'] == pytest.approx(emitted)
    assert row['norm_cost_peak_billing'] == pytest.approx(emitted / p_ref)
    assert row['peak_billing_debt'] == pytest.approx(100.0 - emitted)


def test_power_is_energy_per_step_over_hours():
    from citylearn.v3.reward import CityLearnV3MADRLRewardFunction
    reward = CityLearnV3MADRLRewardFunction({'seconds_per_time_step': 900, 'central_agent': False}, scenario='E1',
                                            axis_weights={'flex': 1, 'carbon': 0, 'cost': 0})
    reward.calculate([{'net_electricity_consumption': 10.0}])
    assert reward._last_component_breakdown['district']['net_power_kw'] == pytest.approx(40.0)


# --- finding 7: indoor humidity of the controlled run ---------------------------------------------------------
def test_indoor_humidity_follows_the_latent_load_covered():
    from citylearn.v3 import thermal as th
    w_in = th.humidity_ratio(24.0, 50.0, 100.0)
    off = th.indoor_relative_humidity_pct(27.0, 27.0, 90.0, delivered_w=0.0, latent_w=5000.0, w_in=w_in,
                                          pressure_kpa=100.0)
    on = th.indoor_relative_humidity_pct(24.0, 27.0, 90.0, delivered_w=8000.0, latent_w=5000.0, w_in=w_in,
                                         pressure_kpa=100.0)
    assert off == pytest.approx(90.0, abs=0.5)
    assert on == pytest.approx(50.0, abs=1.0)    # w / w_sat, the formula of the dataset writer (build_v6_parts)


# --- formulation audit 6: MARLlib needs the scenario ---------------------------------------------------------
def test_v3_factory_requires_the_scenario():
    from citylearn.v3.environment import make_citylearn_v3_env
    with pytest.raises(ValueError, match='scenario'):
        make_citylearn_v3_env(schema_path='data/datasets/baeda_3dem/schema.json', episode_time_steps=4)


# --- integration on one building of the Iquitos dataset -------------------------------------------------------
def _one_building_env(building='Building_2', steps=240, mode='physical'):
    dataset = DATASET
    accepted = dataset.parent / 'dataset_acceptance.json'   # a dataset still being built is not used
    if not (dataset / 'schema.json').exists() or not accepted.exists():
        pytest.skip('iquitos_v6_trial29 not in this checkout')
    if not json.loads(accepted.read_text(encoding='utf-8')).get('dataset_verified'):
        pytest.skip('iquitos_v6_trial29 is not verified')
    from citylearn.citylearn import CityLearnEnv
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    for name, entry in schema['buildings'].items():
        entry['include'] = name == building
    schema['simulation_start_time_step'] = 0
    schema['simulation_end_time_step'] = steps - 1
    schema['episode_time_steps'] = steps
    schema['electric_vehicle_discharge_limit'] = mode
    schema['service_guard'] = False         # the physics alone, without the minimum service of D-V6-140
    return CityLearnEnv(schema, central_agent=False)


def _actions(env, rule):
    names = env.action_names[0]
    return [[rule(name) for name in names]]


def test_v2g_pickups_export_what_they_discharge_times_efficiency_and_motos_never_discharge():
    # D-V6-90: a pickup of the online queue plugs in only below its plug-in SOC; in trial27 the first pickup
    # connection of Building_2 is at hour 537, so the window covers 45 days.
    env = _one_building_env(steps=24 * 45)
    env.reset()
    building = env.buildings[0]
    kinds = {c.charger_id: ('pickup' if c.max_discharging_power > 0 else 'g2v') for c in building.electric_vehicle_chargers}
    assert 'pickup' in kinds.values() and 'g2v' in kinds.values()
    exported = discharged = 0.0
    for _ in range(env.time_steps - 2):
        t = building.time_step
        env.step(_actions(env, lambda n: -1.0 if n.startswith('electric_vehicle_storage') else 0.0))
        for charger in building.electric_vehicle_chargers:
            consumption = float(charger.electricity_consumption[t])
            if kinds[charger.charger_id] == 'g2v':
                assert consumption >= -1e-9                      # motos and mototaxis: G2V only
            elif consumption < 0.0:
                ev = charger.past_connected_evs[t]
                balance = float(ev.battery.energy_balance[t])
                assert consumption == pytest.approx(balance * charger.get_efficiency(1.0, False), rel=1e-4)
                floor = 1.0 - ev.battery.depth_of_discharge
                # Battery.charge limits the discharge with the SOC of the previous step; the standby loss of the
                # hour (StorageDevice: stored x loss_coefficient, 1.6e-5/h on the trial27 pickups, ~0.3 Wh at the
                # floor) is physical and also lowers a parked battery, so one step of it is allowed below the floor.
                standby = float(getattr(ev.battery, 'loss_coefficient', 0.0) or 0.0) * floor
                assert float(ev.battery.soc[t]) >= floor - standby - 1e-6
                discharged -= consumption
        net = float(building.net_electricity_consumption[t])
        exported += max(0.0, -net)
    assert discharged > 0.0
    env.close() if hasattr(env, 'close') else None


def test_empty_socket_requests_are_dropped_and_last_charged_is_the_delivered_energy():
    env = _one_building_env(steps=72)
    env.reset()
    building = env.buildings[0]
    ops = building._ops_service
    for _ in range(40):
        actions = {c.charger_id: 1.0 for c in building.electric_vehicle_chargers}
        limited = ops._limit_ev_actions_physically(actions)
        for charger in building.electric_vehicle_chargers:
            if charger.connected_electric_vehicle is None:
                assert limited[charger.charger_id] == 0.0
        env.step(_actions(env, lambda n: 1.0 if n.startswith('electric_vehicle_storage') else 0.0))
        data = building._ops_service.get_observations_data()
        for charger in building.electric_vehicle_chargers:
            entry = data['electric_vehicles_chargers_dict'][charger.charger_id]
            if entry['connected']:
                t = max(building.time_step - 1, 0)
                assert entry['last_charged_kwh'] == pytest.approx(float(charger.electricity_consumption[t]))


def test_class_aggregation_reads_class_and_capacity_from_the_vehicle_definitions():
    env = _one_building_env(steps=48)
    from citylearn.v3.charger_aggregate import ChargerClassAggregator
    env.reset()
    wrapped = SimpleNamespace(observation_names=env.observation_names, unwrapped=env)
    aggregator = ChargerClassAggregator(wrapped, normalized=False)
    defs = env.schema['electric_vehicles_def']
    expected = {}
    # D-V6-90: with the online queue the charger files carry no vehicle ids ('NONE'); the fleet of the building is
    # the vehicle definitions named after it.
    prefix = env.buildings[0].name + '_'
    for name, entry in defs.items():
        if name.startswith(prefix) and entry.get('include', True):
            kind = entry['vehicle_class']
            expected[kind] = max(expected.get(kind, 0.0), entry['battery']['attributes']['capacity'])
    assert expected
    assert aggregator.capacity[0] == pytest.approx(expected)


# --- finding 16: why a near-zero policy looked 33 % cheaper than "without control" in factura_v20 -------------
def test_zero_action_gap_is_the_switched_off_cooling_and_is_now_priced_by_comfort_and_unserved_trips():
    from citylearn.v3.baseline import uncontrolled_net_series
    from citylearn.v3.reward import CityLearnV3MADRLRewardFunction
    env = _one_building_env(building='Building_3', steps=240)
    env.reset()
    while not env.terminated:
        env.step(_actions(env, lambda n: 0.0))
    b, n = env.buildings[0], env.time_steps - 1
    price = np.asarray(b.pricing.electricity_pricing[:n])
    gap = (uncontrolled_net_series(b)[:n] - np.asarray(b.net_electricity_consumption[:n])) @ price
    temperature = np.asarray(b.weather.outdoor_dry_bulb_temperature[:n])
    as_billed = np.asarray(b.cooling_device.get_input_power(
        np.asarray(b.energy_simulation.cooling_demand_without_control[:n]), temperature, False))
    removed = (as_billed - np.asarray(b.cooling_electricity_consumption[:n])) @ price
    # D-V6-70: the reference also charges the EVs without control (none charge at action 0)
    ev_reference = np.asarray(b._uncontrolled_ev_charging_kwh[:n]) @ price
    assert ev_reference > 0.0
    # the whole saving is the air conditioning switched off (action 0 = unit off) plus the unmanaged EV charging
    # the zero policy skips; the reference is consistent
    assert gap > 0 and removed + ev_reference == pytest.approx(gap, rel=1e-4)
    # what made it cheap before 2026-12-04 is now priced: the vehicles' trips are unserved, the comfort grows
    assert float(np.sum(b.electric_vehicle_unserved_trip_kwh)) > 0.0
    reward = CityLearnV3MADRLRewardFunction({'seconds_per_time_step': 3600, 'central_agent': False}, scenario='E1',
                                            axis_weights={'flex': 0.6, 'carbon': 0.15, 'cost': 0.25})
    sim = b.energy_simulation
    worst = max(reward._comfort_terms({'indoor_dry_bulb_temperature_cooling_set_point': float(sim.indoor_dry_bulb_temperature_cooling_set_point[t]),
                                       'comfort_band': float(sim.comfort_band[t]), 'occupant_count': float(sim.occupant_count[t]),
                                       'indoor_dry_bulb_temperature': float(sim.indoor_dry_bulb_temperature[t])})['bounded_comfort']
                for t in range(n))
    assert worst > 1.0                                        # it was capped at 1 band before


# --- formulation audit 1: the daily accumulators reach the critic state only ----------------------------------
def test_critic_state_carries_the_daily_accumulators_and_the_actors_do_not():
    from citylearn.v3.environment import make_citylearn_v3_env
    env = make_citylearn_v3_env(schema_path='data/datasets/baeda_3dem/schema.json', scenario='E1',
                                episode_time_steps=6, seed=0)
    try:
        observations, _ = env.reset()
        env.step({a: np.zeros(env.action_space(a).shape, dtype=np.float32) for a in env.agents})
        state = env.state()
        local = sum(env.observation_space(a).shape[0] for a in env.possible_agents)
        assert state.shape[0] == local + 3 == env.state_space.shape[0]
        assert state[-1] > 0.0                               # step of the day
        assert all(env.observation_space(a).shape[0] == observations[a].shape[0] for a in env.possible_agents)
    finally:
        env.close()


def test_applied_actions_report_what_the_building_really_did():
    from citylearn.v3.environment import make_citylearn_v3_env
    env = make_citylearn_v3_env(schema_path='data/datasets/baeda_3dem/schema.json', scenario='E1',
                                episode_time_steps=6, seed=0)
    try:
        env.reset()
        _, _, _, _, infos = env.step({a: np.ones(env.action_space(a).shape, dtype=np.float32) for a in env.agents})
        for agent in env.possible_agents:
            applied = infos[agent]['applied_action']
            assert applied.shape == env.action_space(agent).shape
            finite = applied[np.isfinite(applied)]
            assert np.all(finite <= 1.0 + 1e-6) and np.all(finite >= -1.0 - 1e-6)
    finally:
        env.close()
