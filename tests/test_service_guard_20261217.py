"""SPEC-016 D-V6-140 (owner, 2026-12-17): the minimum service every controller of CityLearn v3 acts above."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from citylearn.v3 import dispatch, service_guard


# ---- rule 1: comfort --------------------------------------------------------------------------------------------
def _building(*, at_set_point, at_ceiling, ahead, mode=1):
    """100 kW electric unit of COP 2; thermal kWh to hold the set point and the edge of the band; as-billed load."""
    hours = len(ahead)
    device = SimpleNamespace(nominal_power=100.0, get_cop=lambda outdoor, heating: np.full(np.size(outdoor), 2.0),
                             get_input_power=lambda demand, outdoor, heating: demand/2.0)
    return SimpleNamespace(
        time_step=0, seconds_per_time_step=3600.0, algorithm_action_based_time_step_hours_ratio=1.0,
        cooling_device=device, weather=SimpleNamespace(outdoor_dry_bulb_temperature=np.full(hours, 30.0)),
        energy_simulation=SimpleNamespace(hvac_mode=[mode]*hours, cooling_demand_without_control=np.array(ahead, float)),
        comfort_cooling_kwh=lambda above=None, running=False: at_ceiling if above is None else at_set_point)


def test_the_floor_is_the_edge_of_the_band_and_the_agent_decides_above_it():
    building = _building(at_set_point=80.0, at_ceiling=40.0, ahead=[80.0]*48)
    assert service_guard.cooling_action(building, 0.0) == pytest.approx(0.2, rel=1e-5)
    assert service_guard.cooling_action(building, 0.75) == 0.75


def test_the_set_point_is_held_when_the_next_24_hours_saturate_the_unit():
    assert service_guard.cooling_action(
        _building(at_set_point=80.0, at_ceiling=40.0, ahead=[80.0]*23 + [185.0]), 0.0) == pytest.approx(0.4, rel=1e-5)
    # the same hour 24 steps ahead is out of the look-ahead
    assert service_guard.cooling_action(
        _building(at_set_point=80.0, at_ceiling=40.0, ahead=[80.0]*24 + [185.0]), 0.0) == pytest.approx(0.2, rel=1e-5)


def test_the_floor_never_exceeds_the_unit_and_is_off_without_cooling_mode():
    assert service_guard.cooling_action(_building(at_set_point=900.0, at_ceiling=900.0, ahead=[200.0]*24), 0.0) == 1.0
    assert service_guard.cooling_action(_building(at_set_point=80.0, at_ceiling=40.0, ahead=[80.0]*24, mode=0), 0.0) == 0.0
    assert service_guard.cooling_action(SimpleNamespace(), 0.3) == 0.3


def test_a_small_request_closes_the_windows_and_is_evaluated_so():
    asked = []
    building = _building(at_set_point=80.0, at_ceiling=40.0, ahead=[80.0]*24)
    building.comfort_cooling_kwh = lambda above=None, running=False: asked.append(running) or (40.0 if running else 0.0)
    assert service_guard.cooling_action(building, 0.0) == 0.0
    assert service_guard.cooling_action(building, 0.05) == pytest.approx(0.2, rel=1e-5)
    assert asked == [False, True, True]


# ---- rule 2: EV -------------------------------------------------------------------------------------------------
def test_a_vehicle_below_its_departure_soc_charges_and_above_it_the_agent_decides():
    common = dict(required_soc=0.8, discharge_limit=-0.3)
    assert service_guard.ev_action(-1.0, soc=0.5, waiting=False, **common) == 1.0
    assert service_guard.ev_action(0.25, soc=0.9, waiting=False, **common) == 0.25
    assert service_guard.ev_action(-1.0, soc=0.9, waiting=False, **common) == -0.3
    assert service_guard.ev_action(-0.1, soc=0.9, waiting=False, **common) == -0.1
    assert service_guard.ev_action(-1.0, soc=0.9, waiting=True, **common) == 0.0


# ---- in the environment -----------------------------------------------------------------------------------------
def _run(tmp_path, value, guard=None, pickup_departure_soc=None):
    from citylearn.citylearn import CityLearnEnv
    from test_ev_online_queue_20261205 import write_schema
    schema = write_schema(tmp_path/'ds')
    schema['dispatch_rule'] = {'mode': dispatch.RULE, 'valley_hours': [], 'peak_hours': [19, 20]}
    schema['electric_vehicle_discharge_limit'] = 'physical'
    if pickup_departure_soc is not None:
        schema['electric_vehicle_classes']['pickup']['departure_soc'] = pickup_departure_soc
    if guard is not None:
        schema['service_guard'] = guard
    (tmp_path/'ds'/'schema.json').write_text(json.dumps(schema), encoding='utf-8')
    env = CityLearnEnv(str(tmp_path/'ds'/'schema.json'), central_agent=False)
    names = env.action_names[0]
    env.reset()
    while not env.terminated:
        env.step([[value]*len(names)])
    return env


def _charged(env):
    return sum(float(np.maximum(np.asarray(c.electricity_consumption, float), 0.0).sum())
               for b in env.buildings for c in b.electric_vehicle_chargers)


def test_a_policy_that_never_charges_still_charges_the_vehicles(tmp_path):
    guarded, off = _run(tmp_path/'a', 0.0), _run(tmp_path/'b', 0.0, guard=False)
    assert guarded.buildings[0]._service_guard and not off.buildings[0]._service_guard
    assert _charged(guarded) > 0.0
    assert _charged(off) == pytest.approx(0.0, abs=1e-6)


def test_discharging_whenever_possible_serves_like_charging_whenever_possible(tmp_path):
    def service(env):
        frame = env.evaluate_v2()
        rows = frame[frame['cost_function'].str.contains('ev_') & frame['cost_function'].str.contains('success|served')]
        return dict(zip(rows['cost_function'] + '/' + rows['name'], rows['value'].astype(float)))
    worst, best = service(_run(tmp_path/'a', -1.0)), service(_run(tmp_path/'b', 1.0))
    assert worst and any(np.isfinite(list(worst.values())))
    assert worst == pytest.approx(best, nan_ok=True)
    assert worst != pytest.approx(service(_run(tmp_path/'c', -1.0, guard=False)), nan_ok=True)


def test_the_pickup_keeps_its_v2b_and_v2g_above_the_soc_its_departure_requires(tmp_path):
    env = _run(tmp_path, -1.0, pickup_departure_soc=0.1 + 10.0/40.0)     # minimum 0.1 plus the trip of the fixture
    pickup = next(c for c in env.buildings[0].electric_vehicle_chargers if c.max_discharging_power > 0.0)
    assert float(np.min(pickup.electricity_consumption)) < -1.0
    soc = np.array(next(ev for ev in env.electric_vehicles if ev.name == 'pickup_01').battery.soc[8:20], dtype=float)
    assert soc.min() == pytest.approx(0.35, abs=1e-4)
