"""SPEC-016 D-V6-70 finding of 2026-12-04: the analytic unmanaged-EV reference equals the simulation.

The uc3m no-control reference (every EV action +1, BESS 0) charged 33.24 kWh in Building_2 against 26.21 kWh of
``citylearn.v3.baseline.uncontrolled_ev_charging``. Three causes, each checked here:
1. the reference left out the standby loss, and a dataset written before D-V6-71 carries CityLearn's random
   loss_coefficient (0.0071/h on trial14), recharged at every connected hour;
2. the runtime never looked at the transition 0 -> 1 of an episode: a vehicle incoming at row 0 and connected at
   row 1 kept a full battery and its trip vanished (the simulation, not the reference, was wrong);
3. a vehicle moved to another socket without an hour away makes no trip in the runtime; the reference now agrees.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TRIAL14 = ROOT/'data/campaigns/iquitos_v6_trial14/dataset'
STEPS = 48


def _env(building: str):
    if not (TRIAL14/'schema.json').exists():
        pytest.skip('Iquitos dataset not in this checkout')
    from citylearn.citylearn import CityLearnEnv
    schema = json.loads((TRIAL14/'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(TRIAL14)
    for name, entry in schema['buildings'].items():
        entry['include'] = name == building
    schema['simulation_start_time_step'] = 0
    schema['simulation_end_time_step'] = STEPS - 1
    schema['episode_time_steps'] = STEPS
    return CityLearnEnv(schema, central_agent=False)


def _charge_everything(env):
    names = env.action_names[0]
    action = [[1.0 if n.startswith('electric_vehicle_storage') else 0.0 for n in names]]
    env.reset()
    while not env.terminated:
        env.step(action)


@pytest.mark.parametrize('building', ['Building_2', 'Building_3', 'Building_17'])
def test_the_simulated_unmanaged_charging_equals_the_analytic_reference(building):
    from citylearn.v3.baseline import uncontrolled_ev_charging
    env = _env(building)
    _charge_everything(env)
    b, n = env.buildings[0], env.time_steps - 1
    simulated = np.asarray(b.chargers_electricity_consumption[:n], dtype=float)
    reference = uncontrolled_ev_charging(env.buildings, env.electric_vehicles)[b.name]['grid_kwh'][:n]
    assert float(np.min(simulated)) >= 0.0
    assert float(reference.sum()) > 0.0
    # per step, not only in total; float32 series of the simulation
    np.testing.assert_allclose(simulated, reference, rtol=1e-4, atol=2e-3)


def test_a_vehicle_connected_at_row_1_arrives_with_its_trip_deducted():
    env = _env('Building_3')
    env.reset()
    evs = {ev.name: ev for ev in env.electric_vehicles}
    checked = 0
    for charger in env.buildings[0].electric_vehicle_chargers:
        sim = charger.charger_simulation
        states, ids = sim.electric_vehicle_charger_state, sim.electric_vehicle_id
        trip = float(sim.electric_vehicle_trip_kwh[1])
        if states[0] == 2 and states[1] == 1 and ids[0] == ids[1] and trip > 0:
            battery = evs[ids[1]].battery
            assert float(battery.soc[0]) == pytest.approx(1.0 - trip/float(battery.capacity), abs=1e-4), ids[1]
            checked += 1
    assert checked > 0, 'no vehicle connects at row 1 of Building_3: the check would be empty'


def _charger(name, states, ids, trips, power=1.0):
    sim = SimpleNamespace(electric_vehicle_charger_state=np.asarray(states, dtype=float), electric_vehicle_id=list(ids),
                          electric_vehicle_trip_kwh=np.asarray(trips, dtype=float))
    return SimpleNamespace(charger_id=name, charger_simulation=sim, max_charging_power=power,
                           get_efficiency=lambda power, charging: 1.0)


def _ev(name, loss=0.0):
    battery = SimpleNamespace(capacity=10.0, nominal_power=1.0, efficiency=1.0, loss_coefficient=loss, initial_soc=1.0,
                              depth_of_discharge=0.8)
    return SimpleNamespace(name=name, battery=battery)


def test_the_reference_recharges_the_standby_loss_of_every_connected_hour():
    from citylearn.v3.baseline import uncontrolled_ev_charging
    building = SimpleNamespace(name='B', seconds_per_time_step=3600.0, electric_vehicle_chargers=[
        _charger('c1', [1, 1, 1], ['E', 'E', 'E'], [0, 0, 0])])
    out = uncontrolled_ev_charging([building], [_ev('E', loss=0.01)])
    # full battery: each connected hour it loses 1 % of 10 kWh and takes it back from the grid
    np.testing.assert_allclose(out['B']['grid_kwh'], [0.1, 0.1, 0.1])
    lossless = uncontrolled_ev_charging([building], [_ev('E', loss=0.0)])
    np.testing.assert_allclose(lossless['B']['grid_kwh'], [0.0, 0.0, 0.0])


def test_a_socket_change_without_an_hour_away_makes_no_trip_as_in_the_runtime():
    from citylearn.v3.baseline import uncontrolled_ev_charging
    building = SimpleNamespace(name='B', seconds_per_time_step=3600.0, electric_vehicle_chargers=[
        _charger('c1', [1, 1, 3, 3], ['E', 'E', 'NONE', 'NONE'], [0, 0, 0, 0]),
        _charger('c2', [3, 2, 1, 1], ['NONE', 'E', 'E', 'E'], [0, 0, 4.0, 0])])
    out = uncontrolled_ev_charging([building], [_ev('E')])
    assert out['B']['served_trip_kwh'].sum() == 0.0 and out['B']['unserved_trip_kwh'].sum() == 0.0
    assert out['B']['grid_kwh'].sum() == 0.0
    # with an hour away the same trip row is served and charged back
    away = SimpleNamespace(name='B', seconds_per_time_step=3600.0, electric_vehicle_chargers=[
        _charger('c1', [1, 3, 3, 3], ['E', 'NONE', 'NONE', 'NONE'], [0, 0, 0, 0]),
        _charger('c2', [3, 2, 1, 1], ['NONE', 'E', 'E', 'E'], [0, 0, 4.0, 0])])
    out = uncontrolled_ev_charging([away], [_ev('E')])
    assert out['B']['served_trip_kwh'].sum() == pytest.approx(4.0)
    assert out['B']['grid_kwh'].sum() == pytest.approx(2.0)          # 1 kW x 2 connected hours
