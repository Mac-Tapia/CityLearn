"""Audit of 2026-12-05 of the online EV queue (SPEC-016 D-V6-90 to D-V6-93, D-V6-96) and of the direct CO2 KPI
(D-V6-97). Each test reproduces one finding of the audit on the tiny synthetic schema of
test_ev_online_queue_20261205 (one building, two moto sockets, one bidirectional pickup socket):

- I-2: the uncontrolled reference replays CityLearn's Battery.charge (capacity_power_curve, power_efficiency_curve,
  degraded capacity), not a flat nominal power with the battery's last efficiency;
- I-3: the online queue and its reference follow an episode window that does not start at step 0;
- I-4: the action sign of D-V6-96 decides the release of a full pickup;
- D-V6-97 as redefined by the owner (2026-12-05): the direct CO2 counts the trip energy the EV batteries served,
  in the runtime, the KPI and the uncontrolled reference alike;
- M-1: the utilization denominator does not count the terminal step twice;
- M-2: an unserved stay is dropped before the next arrival of the same vehicle is admitted;
- M-3: the arrivals table is checked against the sockets and the vehicles of the schema;
- M-5: the district direct CO2 is the sum of the buildings;
- D-2: a socket is bidirectional only by its declared discharging power;
- D-4: a vehicle full up to its degraded capacity counts as full.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from test_ev_online_queue_20261205 import DAYS, STEPS, _run, write_schema

CURVED_PICKUP = {'efficiency': 0.9, 'capacity_loss_coefficient': 1e-3,
                 'capacity_power_curve': [[0.0, 1.0], [0.8, 1.0], [1.0, 0.2]],
                 'power_efficiency_curve': [[0.0, 0.83], [0.3, 0.83], [0.7, 0.9], [0.8, 0.9], [1.0, 0.85]]}


def _schema(tmp_path, **kwargs) -> dict:
    return write_schema(tmp_path/'ds', **kwargs)


def _make(schema, **kwargs):
    from citylearn.citylearn import CityLearnEnv
    return CityLearnEnv(copy.deepcopy(schema), central_agent=False, **kwargs)


def _arrivals(schema) -> pd.DataFrame:
    return pd.read_csv(f"{schema['root_directory']}/ev_arrivals_Building_1.csv")


def _write_arrivals(schema, frame: pd.DataFrame) -> None:
    frame.to_csv(f"{schema['root_directory']}/ev_arrivals_Building_1.csv", index=False)


# ---- I-2: the reference replays Battery.charge ------------------------------------------------------------------
def test_the_reference_replays_battery_charge_with_curves_degradation_and_efficiency(tmp_path):
    from citylearn.v3.baseline import uncontrolled_online_ev_charging
    schema = _schema(tmp_path)
    schema['electric_vehicles_def']['pickup_01']['battery']['attributes'].update(CURVED_PICKUP)
    schema['buildings']['Building_1']['chargers']['pickup_1']['attributes']['efficiency'] = 0.9
    env = _make(schema)
    before = uncontrolled_online_ev_charging(env)
    _run(env, 1.0, pickup=1.0)                     # the uncontrolled policy: every socket at full power
    after = uncontrolled_online_ev_charging(env)   # residual battery state of the run must not leak in
    simulated = np.asarray(env.buildings[0].electric_vehicle_chargers[2].electricity_consumption, dtype=float)
    for reference in (before, after):
        grid = reference['_charger_grid_kwh']['Building_1/pickup_1']
        assert grid.sum() > 0.0
        np.testing.assert_allclose(simulated[:STEPS - 1], grid[:STEPS - 1], rtol=1e-4, atol=1e-4)
        ref = [(s.connect, s.disconnect) for s in reference['_queue'].sessions if s.kind == 'pickup']
        env_rows = [(s.connect, s.disconnect) for s in env._online_ev_queue.core.sessions if s.kind == 'pickup']
        assert ref == env_rows


# ---- I-3: an episode window that starts at 36 ---------------------------------------------------------------------
def test_the_online_queue_and_its_reference_follow_a_later_episode_window(tmp_path):
    from citylearn.v3.baseline import uncontrolled_online_ev_charging
    env = _make(_schema(tmp_path, episode=36), episode_time_steps=36)
    env.reset()                                             # first window: 0..35
    env.reset()                                             # second window: 36..71
    assert env.episode_tracker.episode_start_time_step == 36
    names = env.action_names[0]
    while env.time_step < 22:
        env.step([[1.0 for _ in names]])
    core = env._online_ev_queue.core
    assert core.start == 36
    day2 = [s for s in core.sessions if s.kind == 'moto' and s.arrival == 56]     # absolute 56 = relative 20
    assert len(day2) == 6
    first = sorted(day2, key=lambda s: s.vehicle)[:2]
    assert all(s.connect == 20 for s in first)
    connected = {}
    for socket in core.sockets:
        sim = env.buildings[0].electric_vehicle_chargers[socket.index].charger_simulation
        if socket.kind == 'moto':
            assert sim.electric_vehicle_charger_state[20] == 1
            connected[sim.electric_vehicle_id[20]] = socket.index
    assert set(connected) == {s.vehicle for s in first}
    reference = uncontrolled_online_ev_charging(env)
    assert reference['_queue'].start == 36 and reference['Building_1']['grid_kwh'].size == 36
    ref_day2 = sorted((s for s in reference['_queue'].sessions if s.kind == 'moto' and s.arrival == 56),
                      key=lambda s: s.vehicle)
    assert [s.connect for s in ref_day2[:2]] == [20, 20]


# ---- I-4 (a): the action sign decides the release of a full pickup ------------------------------------------------
@pytest.mark.parametrize('action, held', [(-0.001, True), (0.0, False)])
def test_the_action_sign_decides_the_release_of_a_full_pickup(tmp_path, action, held):
    schema = _schema(tmp_path)
    frame = _arrivals(schema)
    frame.loc[frame['vehicle_class'] == 'pickup', 'trip_kwh'] = 0.0    # the pickup arrives full
    _write_arrivals(schema, frame)
    env = _make(schema)
    # at its first connected step (8) the pickup gets ``action``: -0.001 x 10 kW moves 0.01 kWh of 40 kWh, so its SOC
    # stays within FULL_TOLERANCE of the required one either way; only the sign of the action differs
    _run(env, 1.0, pickup=lambda t: action if t == 8 else 1.0)
    pickup = [s for s in env._online_ev_queue.core.sessions if s.kind == 'pickup' and s.arrival == 8][0]
    soc = float(env.electric_vehicles[[e.name for e in env.electric_vehicles].index('pickup_01')].battery.soc[8])
    assert soc >= 1.0 - 1e-3
    assert pickup.connect == 8
    assert pickup.disconnect == (10 if held else 9)


# ---- D-V6-97 redefined (owner 2026-12-05) and M-5: direct CO2 by the trips the EV batteries serve -------------
def _kpi_env(buildings, reference=None):
    schema = {'electric_vehicle_classes': {'moto': {'kwh_per_km': 0.04, 'tailpipe_co2_kg_per_km': 0.05}}}
    return SimpleNamespace(env=SimpleNamespace(schema=schema, buildings=buildings,
                                               _uncontrolled_ev_charging={'_served_trip_kwh_by_class': reference or {}}))


def _kpi_building(name, served, charged=(0.0,)):
    charger = SimpleNamespace(charger_id=f'{name}_c', efficiency=0.9, electricity_consumption=list(charged))
    return SimpleNamespace(name=name, time_step=len(served) - 1, electric_vehicle_chargers=[charger],
                           _ev_served_trip_kwh_by_class={'moto': np.asarray(served, dtype=float)})


def test_the_direct_co2_kpi_counts_the_served_trip_energy_only():
    from citylearn.internal.kpi import CityLearnKPIService
    per_kwh = 0.05/0.04
    # 2 kWh of trips served; the socket draws 5 kWh and returns 3 kWh by V2G, which must not count
    service = _kpi_env([_kpi_building('B', [2.0, 0.0], charged=(5.0, -3.0))], reference={'B': {'moto': [1.0, 0.5]}})
    control, baseline = CityLearnKPIService._ev_co2_avoided_direct(service, None)
    assert control == pytest.approx(2.0*per_kwh) and baseline == pytest.approx(1.5*per_kwh)


def test_the_district_direct_co2_is_the_sum_of_the_buildings():
    from citylearn.internal.kpi import CityLearnKPIService
    service = _kpi_env([_kpi_building('Building_0', [1.0, 0.0]), _kpi_building('Building_1', [0.5, 0.25], charged=(0.0, -2.0))])
    b1, _ = CityLearnKPIService._ev_co2_avoided_direct(service, 'Building_0')
    b2, _ = CityLearnKPIService._ev_co2_avoided_direct(service, 'Building_1')
    district, _ = CityLearnKPIService._ev_co2_avoided_direct(service, None)
    assert b1 > 0.0 and b2 > 0.0
    assert district == pytest.approx(b1 + b2)


def test_the_runtime_records_only_the_served_part_of_a_trip():
    from citylearn.internal.runtime import CityLearnRuntimeService as R
    battery = SimpleNamespace(soc=np.array([0.3, 0.3, 0.3]), capacity=10.0, depth_of_discharge=0.9)
    ev = SimpleNamespace(name='E', battery=battery)
    sim = SimpleNamespace(electric_vehicle_trip_kwh=np.array([0.0, 0.0, 5.0]))
    soc, served, unserved = R._endogenous_trip(ev, sim, 2)
    # 0.3 - 0.1 floor = 2 kWh served of the 5 kWh trip, 3 kWh unserved (not driven electrically)
    assert served == pytest.approx(2.0) and unserved == pytest.approx(3.0) and soc == pytest.approx(0.1)
    building = SimpleNamespace(episode_tracker=SimpleNamespace(episode_time_steps=3))
    R._record_served_trip(building, 1, served, 'moto')
    R._record_served_trip(building, 1, 0.0, 'moto')
    np.testing.assert_allclose(building._ev_served_trip_kwh_by_class['moto'], [0.0, 2.0, 0.0])


def _served_by_class(env):
    return {k: np.asarray(v, dtype=float) for k, v in env.buildings[0]._ev_served_trip_kwh_by_class.items()}


def test_a_v2g_cycle_or_charging_without_a_later_trip_does_not_change_the_direct_co2(tmp_path):
    plain = _served_by_class(_run(_make(_schema(tmp_path/'a')), 1.0, pickup=1.0))
    # V2G at 8 and 9, recharged afterwards: same trips served
    cycle = _served_by_class(_run(_make(_schema(tmp_path/'b')), 1.0, pickup=lambda t: -0.2 if t % 24 in (8, 9) else 1.0))
    # the pickup never charged: its 10 kWh trips still fit above its 1 - DoD floor for the three days
    idle = _served_by_class(_run(_make(_schema(tmp_path/'c')), 1.0, pickup=0.0))
    for other in (cycle, idle):
        np.testing.assert_allclose(other['pickup'], plain['pickup'])
        np.testing.assert_allclose(other['moto'], plain['moto'])
    assert plain['pickup'].sum() == pytest.approx(DAYS*10.0)


def test_the_reference_uses_the_same_served_trip_definition(tmp_path):
    from citylearn.v3.baseline import uncontrolled_online_ev_charging
    env = _make(_schema(tmp_path))
    reference = uncontrolled_online_ev_charging(env)['_served_trip_kwh_by_class']['Building_1']
    served = _served_by_class(_run(env, 1.0, pickup=1.0))          # the uncontrolled policy in the environment
    assert set(reference) == set(served) == {'moto', 'pickup'}
    for kind in served:
        np.testing.assert_allclose(served[kind][:STEPS - 1], reference[kind][:STEPS - 1], atol=1e-6)


# ---- M-1: utilization denominator at the end of the episode -------------------------------------------------------
def test_the_utilization_does_not_count_a_step_beyond_the_episode(tmp_path):
    from citylearn.v3.ev_queue import service_metrics
    env = _run(_make(_schema(tmp_path)), 1.0)
    core = env._online_ev_queue.core
    assert env.time_step == STEPS                          # CityLearn's terminal time step
    used = sum(k.connected_steps for k in core.sockets)
    value = service_metrics(core, env.time_step)['ev_charger_utilization_ratio']
    assert value == pytest.approx(used/(len(core.sockets)*STEPS))
    frame = env.evaluate_v2().set_index(['level', 'name', 'cost_function'])['value']
    assert frame[('district', 'District', 'district_ev_queue_charger_utilization_ratio')] == pytest.approx(value)


# ---- M-2: an unserved stay is dropped before the next arrival is admitted ----------------------------------------
def test_the_unserved_trip_goes_to_the_next_arrival_of_the_same_vehicle():
    from citylearn.v3.ev_queue import QueueCore, QueueSession
    sessions = [QueueSession('B', 'm', 'moto', 0, 5, 1.0), QueueSession('B', 'm', 'moto', 5, 10, 1.0),
                QueueSession('B', 'm', 'moto', 10, 12, 1.0)]
    core = QueueCore(sessions, [], params={}, thresholds={}, capacities={'m': 4.0}, reserve=0.0, start=0, steps=12)
    core.begin(lambda v: 1.0)
    for t in range(1, 12):
        core.advance(t, lambda v: 1.0, lambda socket: False)
    first, second, third = core.sessions
    assert first.status == second.status == 'unserved'
    # the second stay carries the unserved trip of the first one (no socket: the battery was never charged)
    assert second.trip_total_kwh == pytest.approx(2.0)
    assert third.trip_total_kwh == pytest.approx(3.0)


# ---- M-3: arrivals table checked against the schema ---------------------------------------------------------------
@pytest.mark.parametrize('change, message', [
    ('class_without_socket', 'no socket'),
    ('unknown_vehicle', 'not an electric vehicle'),
    ('wrong_class', 'vehicle_class'),
])
def test_the_arrivals_table_is_checked(tmp_path, change, message):
    schema = _schema(tmp_path)
    frame = _arrivals(schema)
    if change == 'class_without_socket':
        del schema['buildings']['Building_1']['chargers']['pickup_1']
    elif change == 'unknown_vehicle':
        frame.loc[0, 'electric_vehicle_id'] = 'ghost_01'
    else:
        frame.loc[frame['electric_vehicle_id'] == 'moto_01', 'vehicle_class'] = 'pickup'
    _write_arrivals(schema, frame)
    with pytest.raises(ValueError, match=message) as error:
        _make(schema)
    assert 'D-V6-90' in str(error.value)


# ---- D-4: degraded capacity --------------------------------------------------------------------------------------
def test_a_vehicle_full_up_to_its_degraded_capacity_is_released(tmp_path):
    from citylearn.v3.baseline import uncontrolled_online_ev_charging
    schema = _schema(tmp_path)
    for name, entry in schema['electric_vehicles_def'].items():
        if name.startswith('moto'):
            entry['battery']['attributes']['capacity_loss_coefficient'] = 1e-2
    env = _make(schema)
    reference = uncontrolled_online_ev_charging(env)
    _run(env, 1.0)
    evs = {e.name: e.battery for e in env.electric_vehicles}
    assert min(evs[f'moto_{v:02d}'].degraded_capacity for v in range(1, 7)) < (1.0 - 1e-3)*4.0
    for core in (env._online_ev_queue.core, reference['_queue']):
        served = [s for s in core.sessions if s.kind == 'moto' and s.disconnect is not None]
        assert len(served) == 6*DAYS
        for s in served:
            assert s.disconnect - s.connect == 1 and s.shortfall_kwh == 0.0, (s.vehicle, s.arrival)


# ---- D-2: bidirectional only by the declared discharging power -----------------------------------------------------
def test_a_socket_without_a_declared_discharging_power_is_unidirectional(tmp_path):
    schema = _schema(tmp_path)
    for name in ('moto_1', 'moto_2'):
        del schema['buildings']['Building_1']['chargers'][name]['attributes']['max_discharging_power']
    env = _make(schema)
    chargers = env.buildings[0].electric_vehicle_chargers
    assert float(chargers[0].max_discharging_power) == 50.0         # CityLearn's setter default, unchanged
    flags = {c.charger_id: bi for _, c, _, bi in env._online_ev_queue.chargers}
    assert flags == {'moto_1': False, 'moto_2': False, 'pickup_1': True}


# ---- M-7 and M-6 ---------------------------------------------------------------------------------------------------
def test_the_utilization_by_direction_is_mapped_and_the_arrivals_note_is_endogenous():
    from citylearn.madrl_kpis import CITYLEARN_V2_KPI_GROUPS
    from citylearn.v3.objectives import KPI_NOTES
    flexibility = CITYLEARN_V2_KPI_GROUPS['flexibility']
    assert flexibility['ev_charger_utilization_unidirectional'] == (
        'district_ev_queue_charger_utilization_unidirectional_ratio',)
    assert flexibility['ev_charger_utilization_bidirectional'] == (
        'district_ev_queue_charger_utilization_bidirectional_ratio',)
    note = KPI_NOTES['ev_sessions_arrived']
    assert '(exogenous' not in note and 'not exogenous' in note and 'D-V6-84' in note
