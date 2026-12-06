"""SPEC-016 D-V6-90 to D-V6-93 and D-V6-96 (owner, 2026-12-05): the EV charging queue runs online in CityLearn.

A tiny synthetic hourly schema (one building, two moto sockets, one bidirectional pickup socket) checks that:
- the charger CSVs stay AWAY and the queue fills the socket rows while the episode runs;
- the agent's charging power decides when a moto frees its socket, so faster charging serves more sessions;
- a pickup keeps its socket while the agent discharges it and releases it when full and not discharged (D-V6-96);
- one vehicle is never on two sockets, a released socket rests one hour (the KPI sees the departure);
- the waiting EVs and their energy are observed per class (D-V6-91) and the service KPIs are exported (D-V6-92);
- the charger data follow the episode window (D-V6-93);
- the direct CO2 avoided by the EVs (trips served by their batteries) and the grid minus direct CO2 are exported
  with baseline and delta (D-V6-97).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DAYS = 3
STEPS = 24*DAYS
MOTO_KWH, PICKUP_KWH = 4.0, 40.0
MOTO_TRIP, PICKUP_TRIP = 2.0, 10.0
WEATHER = ('outdoor_dry_bulb_temperature', 'outdoor_relative_humidity', 'diffuse_solar_irradiance',
           'direct_solar_irradiance')


def _ev(capacity: float, power: float, kind: str, threshold: float = 1.0) -> dict:
    return {'include': True, 'vehicle_class': kind, 'plug_in_threshold_soc': threshold,
            'battery': {'type': 'citylearn.energy_model.Battery', 'autosize': False,
                        'attributes': {'capacity': capacity, 'nominal_power': power, 'initial_soc': 1.0,
                                       'depth_of_discharge': 0.9, 'efficiency': 1.0, 'loss_coefficient': 0.0,
                                       'capacity_loss_coefficient': 0.0,
                                       'capacity_power_curve': [[0.0, 1.0], [1.0, 1.0]],
                                       'power_efficiency_curve': [[0.0, 1.0], [1.0, 1.0]]}}}


def _charger(csv: str, kind: str, power: float, discharge: float) -> dict:
    return {'type': 'citylearn.electric_vehicle_charger.Charger', 'charger_simulation': csv, 'autosize': False,
            'hardware': {'vehicle_class': kind},
            'attributes': {'nominal_power': power, 'efficiency': 1.0, 'max_charging_power': power,
                           'min_charging_power': 0.0, 'max_discharging_power': discharge,
                           'min_discharging_power': 0.0}}


def write_schema(root: Path, *, motos: int = 6, steps: int = STEPS, episode: int = None) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    n = steps
    hours = np.arange(n) % 24
    pd.DataFrame({'month': 1, 'hour': hours + 1, 'minutes': 0, 'day_type': 1, 'daylight_savings_status': 0,
                  'indoor_dry_bulb_temperature': 24.0, 'average_unmet_cooling_setpoint_difference': 0.0,
                  'indoor_relative_humidity': 60.0, 'non_shiftable_load': 2.0, 'dhw_demand': 0.0,
                  'cooling_demand': 0.0, 'heating_demand': 0.0, 'solar_generation': 0.0},
                 index=range(n)).to_csv(root/'Building_1.csv', index=False)
    weather = {c: 25.0 for c in WEATHER}
    weather.update({f'{c}_predicted_{k}': 25.0 for c in WEATHER for k in (1, 2, 3)})
    pd.DataFrame(weather, index=range(n)).to_csv(root/'weather.csv', index=False)
    pd.DataFrame({'electricity_pricing': 0.1, **{f'electricity_pricing_predicted_{k}': 0.1 for k in (1, 2, 3)}},
                 index=range(n)).to_csv(root/'pricing.csv', index=False)
    pd.DataFrame({'carbon_intensity': 0.2}, index=range(n)).to_csv(root/'carbon_intensity.csv', index=False)
    away = pd.DataFrame({'electric_vehicle_charger_state': 3, 'electric_vehicle_id': 'NONE',
                         'electric_vehicle_departure_time': -1, 'electric_vehicle_required_soc_departure': -0.1,
                         'electric_vehicle_estimated_arrival_time': -1, 'electric_vehicle_estimated_soc_arrival': -0.1,
                         'electric_vehicle_trip_kwh': 0.0}, index=range(n))
    chargers = {}
    for name, kind, power, discharge in (('moto_1', 'moto', 2.0, 0.0), ('moto_2', 'moto', 2.0, 0.0),
                                         ('pickup_1', 'pickup', 10.0, 10.0)):
        away.to_csv(root/f'charger_{name}.csv', index=False)
        chargers[name] = _charger(f'charger_{name}.csv', kind, power, discharge)
    rows = []
    for day in range(n//24):
        for v in range(motos):
            rows.append((f'moto_{v + 1:02d}', 'moto', 24*day + 8, 24*day + 18, MOTO_TRIP))
        rows.append(('pickup_01', 'pickup', 24*day + 8, 24*day + 20, PICKUP_TRIP))
    pd.DataFrame(rows, columns=['electric_vehicle_id', 'vehicle_class', 'arrival_step', 'departure_step',
                                'trip_kwh']).sort_values(['arrival_step', 'electric_vehicle_id']).to_csv(
        root/'ev_arrivals_Building_1.csv', index=False)
    evs = {f'moto_{v + 1:02d}': _ev(MOTO_KWH, 2.0, 'moto') for v in range(motos)}
    evs['pickup_01'] = _ev(PICKUP_KWH, 10.0, 'pickup')
    schema = {
        'random_seed': 0, 'root_directory': str(root), 'central_agent': False,
        'simulation_start_time_step': 0, 'simulation_end_time_step': n - 1,
        'episode_time_steps': episode or n, 'rolling_episode_split': False, 'random_episode_split': False,
        'seconds_per_time_step': 3600,
        'observations': {k: {'active': True, 'shared_in_central_agent': False}
                         for k in ('hour', 'non_shiftable_load', 'net_electricity_consumption',
                                   'electric_vehicle_charger_connected_state')},
        'actions': {'electric_vehicle_storage': {'active': True}},
        'agent': {'type': 'citylearn.agents.base.BaselineAgent', 'attributes': {}},
        'reward_function': {'type': 'citylearn.reward_function.RewardFunction', 'attributes': {}},
        'electric_vehicles_def': evs,
        'electric_vehicle_arrival_soc': 'endogenous',
        'electric_vehicle_observation': 'class_aggregate',
        'electric_vehicle_queue': 'online',
        'electric_vehicle_plug_reserve_soc': 0.10,
        # D-V6-97: kwh_per_km and tailpipe CO2 of the replaced vehicle (synthetic round values)
        'electric_vehicle_classes': {'moto': {'battery_kwh': MOTO_KWH, 'session_kwh': MOTO_TRIP,
                                              'kwh_per_km': 0.04, 'tailpipe_co2_kg_per_km': 0.05},
                                     'pickup': {'battery_kwh': PICKUP_KWH, 'session_kwh': PICKUP_TRIP,
                                                'kwh_per_km': 0.25, 'tailpipe_co2_kg_per_km': 0.25}},
        'buildings': {'Building_1': {'include': True, 'energy_simulation': 'Building_1.csv', 'weather': 'weather.csv',
                                     'carbon_intensity': 'carbon_intensity.csv', 'pricing': 'pricing.csv',
                                     'inactive_observations': [], 'inactive_actions': [], 'chargers': chargers,
                                     'electric_vehicle_arrivals': 'ev_arrivals_Building_1.csv'}},
    }
    (root/'schema.json').write_text(json.dumps(schema), encoding='utf-8')
    return schema


def _env(tmp_path, **kwargs):
    from citylearn.citylearn import CityLearnEnv
    return CityLearnEnv(write_schema(tmp_path/'ds', **kwargs), central_agent=False)


def _run(env, moto: float, pickup=1.0):
    names = env.action_names[0]
    env.reset()
    while not env.terminated:
        t = env.time_step
        value = pickup(t) if callable(pickup) else pickup
        env.step([[moto if 'moto' in n else value for n in names]])
    return env


def _served(env, kind='moto'):
    from citylearn.v3.ev_queue import service_metrics
    return service_metrics(env._online_ev_queue.core, env.time_step, kind=kind)


def test_the_csvs_stay_away_and_the_queue_writes_the_rows(tmp_path):
    env = _env(tmp_path)
    for path in (tmp_path/'ds').glob('charger_*.csv'):
        assert set(pd.read_csv(path)['electric_vehicle_charger_state']) == {3}
    _run(env, 1.0)
    states = [np.asarray(c.charger_simulation.electric_vehicle_charger_state)
              for c in env.buildings[0].electric_vehicle_chargers]
    assert all((s == 1).any() for s in states)


def test_faster_charging_serves_more_motos(tmp_path):
    fast = _served(_run(_env(tmp_path/'a'), 1.0))
    slow = _served(_run(_env(tmp_path/'b'), 0.25))
    assert fast['ev_sessions_arrived_count'] == slow['ev_sessions_arrived_count'] == 6*DAYS
    assert fast['ev_sessions_served_count'] > slow['ev_sessions_served_count']
    assert fast['ev_sessions_unserved_count'] < slow['ev_sessions_unserved_count']
    assert fast['ev_energy_not_delivered_kwh'] < slow['ev_energy_not_delivered_kwh']


def test_a_moto_leaves_when_full_and_the_socket_rests_one_hour(tmp_path):
    env = _run(_env(tmp_path), 1.0)
    core = env._online_ev_queue.core
    sessions = [s for s in core.sessions if s.kind == 'moto' and s.status == 'served']
    assert sessions
    for s in sessions:
        # 2 kWh to full at 2 kW: the vehicle is full after one hour and leaves at the next step
        assert s.soc_out == pytest.approx(1.0, abs=1e-3) and s.disconnect - s.connect == 1
    for socket in core.sockets:
        sim = env.buildings[0].electric_vehicle_chargers[socket.index].charger_simulation
        states = np.asarray(sim.electric_vehicle_charger_state)
        ids = list(sim.electric_vehicle_id)
        for t in range(1, len(states)):
            if states[t] == 1 and states[t - 1] == 1:
                assert ids[t] == ids[t - 1]          # a new vehicle never follows without the rest hour
    # one vehicle never on two sockets at the same step
    rows = [list(c.charger_simulation.electric_vehicle_id) for c in env.buildings[0].electric_vehicle_chargers]
    states = [np.asarray(c.charger_simulation.electric_vehicle_charger_state)
              for c in env.buildings[0].electric_vehicle_chargers]
    for t in range(STEPS):
        connected = [r[t] for r, s in zip(rows, states) if s[t] == 1]
        assert len(connected) == len(set(connected))


def test_the_kpi_departure_detection_sees_every_release(tmp_path):
    env = _run(_env(tmp_path), 1.0)
    core = env._online_ev_queue.core
    released = sum(1 for s in core.sessions if s.disconnect is not None and s.disconnect < env.time_step)
    kpis = env.evaluate_v2() if hasattr(env, 'evaluate_v2') else None
    assert kpis is not None
    frame = kpis.set_index(['level', 'name', 'cost_function'])['value']
    assert frame[('district', 'District', 'district_ev_events_departure_count')] == pytest.approx(released)


def test_a_pickup_keeps_the_socket_while_discharged_and_releases_when_full(tmp_path):
    # D-V6-96: discharge (action < 0) in its first two hours, then charge; it releases once full and not discharged
    env = _run(_env(tmp_path), 1.0, pickup=lambda t: -0.2 if t % 24 in (8, 9) else 1.0)
    core = env._online_ev_queue.core
    pickups = [s for s in core.sessions if s.kind == 'pickup' and s.status == 'served']
    assert pickups
    for s in pickups:
        assert s.disconnect - s.connect >= 3            # held while discharging, then recharged to full
        assert s.released_early and s.soc_out == pytest.approx(1.0, abs=1e-3)
    held = _run(_env(tmp_path/'b'), 1.0, pickup=-0.2)
    for s in (s for s in held._online_ev_queue.core.sessions if s.kind == 'pickup' and s.status == 'served'):
        assert not s.released_early and s.disconnect is not None    # discharged all day: kept until departure


def test_queue_observation_counts_the_waiting_motos(tmp_path):
    from citylearn.v3.charger_aggregate import ChargerClassAggregator
    env = _env(tmp_path)
    names = env.action_names[0]
    env.reset()
    aggregator = ChargerClassAggregator(env, normalized=False)
    assert 'ev_moto_queue_count' in aggregator.names(0) and 'ev_moto_queue_pending_kwh' in aggregator.names(0)
    space = aggregator.space(0, env.observation_space[0])
    seen = []
    while env.time_step < 10:
        obs, *_ = env.step([[1.0 for _ in names]])
        vector = aggregator.transform(0, obs[0])
        values = dict(zip(aggregator.names(0), vector))
        seen.append((env.time_step, values['ev_moto_queue_count'], values['ev_moto_queue_pending_kwh']))
        extra = slice(len(aggregator.keep[0]), None)        # the class features (the base ones are CityLearn's)
        assert np.all(vector[extra] >= space.low[extra]) and np.all(vector[extra] <= space.high[extra] + 1e-6)
    at_8 = [s for s in seen if s[0] == 8][0]
    # six motos arrive at 8:00, one connects on each of the two sockets: four wait with 2 kWh each to full
    assert at_8[1] == 4 and at_8[2] == pytest.approx(4*MOTO_TRIP)


def test_service_kpis_are_exported(tmp_path):
    env = _run(_env(tmp_path), 1.0)
    frame = env.evaluate_v2().set_index(['level', 'name', 'cost_function'])['value']
    for name in ('district_ev_queue_sessions_arrived_count', 'district_ev_queue_served_ratio',
                 'district_ev_queue_wait_mean_h', 'district_ev_queue_energy_not_delivered_kwh',
                 'district_ev_queue_charger_utilization_ratio',
                 'district_ev_queue_charger_utilization_unidirectional_ratio',
                 'district_ev_queue_charger_utilization_bidirectional_ratio',
                 'district_ev_queue_moto_served_ratio', 'district_ev_queue_pickup_sessions_served_count'):
        assert ('district', 'District', name) in frame.index, name
    assert 0.0 < frame[('district', 'District', 'district_ev_queue_charger_utilization_ratio')] <= 1.0


def test_the_uncontrolled_reference_runs_its_own_queue(tmp_path):
    from citylearn.v3.baseline import uncontrolled_online_ev_charging
    env = _env(tmp_path)
    reference = uncontrolled_online_ev_charging(env)
    core = reference['_queue']
    # immediate nominal charging: every moto is full after one hour, so the two sockets serve 2 x 10 h / 2 h
    served = [s for s in core.sessions if s.kind == 'moto' and s.connect is not None]
    assert len(served) == 6*DAYS
    assert reference['Building_1']['grid_kwh'].sum() == pytest.approx(
        sum(s.trip_total_kwh for s in core.sessions if s.connect is not None), rel=1e-6)
    # the environment's control run at full power matches the reference service
    assert _served(_run(env, 1.0))['ev_sessions_served_count'] == len(served)


def test_charger_data_follow_the_episode_window(tmp_path):
    # D-V6-93: with two 36-step episodes the second one reads rows 36..71 of the simulation, not 0..35
    from citylearn.citylearn import CityLearnEnv
    schema = write_schema(tmp_path/'ds', episode=36)
    schema['electric_vehicle_queue'] = None                 # precomputed schedule: a marker row at step 40
    path = tmp_path/'ds'/'charger_moto_1.csv'
    frame = pd.read_csv(path)
    frame.loc[40, ['electric_vehicle_charger_state', 'electric_vehicle_id', 'electric_vehicle_departure_time',
                   'electric_vehicle_required_soc_departure']] = [1, 'moto_01', 0, 100.0]
    frame.to_csv(path, index=False)
    env = CityLearnEnv(schema, central_agent=False, episode_time_steps=36)
    env.reset()                                             # first episode: 0..35
    env.reset()                                             # second episode: 36..71
    assert env.episode_tracker.episode_start_time_step == 36
    sim = env.buildings[0].electric_vehicle_chargers[0].charger_simulation
    assert len(sim.electric_vehicle_charger_state) == 36
    assert sim.electric_vehicle_charger_state[4] == 1 and sim.electric_vehicle_id[4] == 'moto_01'


def test_direct_co2_avoided_by_the_evs_has_its_known_value(tmp_path):
    # D-V6-97 (owner 2026-12-05): every moto session (18) drives its 2 kWh trip on battery and the pickup (3 days)
    # its 10 kWh; the pickup's V2G cycle (2 x 2 kWh returned and recharged) is not a trip and does not count
    env = _run(_env(tmp_path), 1.0, pickup=lambda t: -0.2 if t % 24 in (8, 9) else 1.0)
    frame = env.evaluate_v2().set_index(['level', 'name', 'cost_function'])['value']
    expected = 6*DAYS*MOTO_TRIP/0.04*0.05 + DAYS*PICKUP_TRIP/0.25*0.25          # 45 + 30 = 75 kgCO2
    avoided = frame[('district', 'District', 'district_emissions_ev_avoided_direct_control_kgco2')]
    assert avoided == pytest.approx(expected, rel=1e-4)
    grid = frame[('district', 'District', 'district_emissions_total_control_kgco2')]
    net = frame[('district', 'District', 'district_emissions_net_direct_indirect_control_kgco2')]
    assert net == pytest.approx(grid - expected, rel=1e-6, abs=1e-6)
    assert frame[('building', 'Building_1', 'building_emissions_ev_avoided_direct_control_kgco2')] ==         pytest.approx(expected, rel=1e-4)


def test_direct_co2_baseline_and_delta_exist(tmp_path):
    # D-V6-97 (owner 2026-12-05: trips served by the EV batteries): the uncontrolled reference serves every session
    # too (nominal power), so the baseline is the same 75 kgCO2 and the delta 0. With zero actions nothing is charged:
    # the two first motos hold their sockets all day (never full), the other sessions leave unserved and carry their
    # trip; moto_01/02 serve 2 kWh on day 0 and 1.6 kWh on day 1 (down to the 0.1 floor): 7.2 kWh = 9 kg; the pickup
    # serves its three 10 kWh trips from its battery: 30 kg. Delta = 39 - 75 = -36 kgCO2.
    names = ('ev_avoided_direct', 'net_direct_indirect')
    for actions, delta in ((1.0, 0.0), (0.0, -36.0)):
        env = _run(_env(tmp_path/str(actions)), actions, pickup=actions)
        frame = env.evaluate_v2().set_index(['level', 'name', 'cost_function'])['value']
        for stem in names:
            for variant in ('control', 'baseline', 'delta'):
                assert ('district', 'District', f'district_emissions_{stem}_{variant}_kgco2') in frame.index
        key = 'district_emissions_ev_avoided_direct_{}_kgco2'
        assert frame[('district', 'District', key.format('baseline'))] == pytest.approx(75.0, rel=1e-4)
        assert frame[('district', 'District', key.format('delta'))] == pytest.approx(delta, abs=1e-3)
