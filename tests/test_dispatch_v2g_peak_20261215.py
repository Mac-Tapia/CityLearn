"""SPEC-016 D-V6-133 and D-V6-134 (owner, 2026-12-15): the pickup in the dispatch flow and its departure SOC.

- D-V6-133: in the day the pickup only serves the building (never in place of the PV surplus, so it never pushes PV
  to the grid through the BESS, the leak of trial29) and in the 18:00-23:00 peak block it may export above its floor.
- D-V6-134: the required SOC at departure is the class ``departure_soc`` (pickup: recommended minimum plus the round
  trip), and a vehicle stays parked only if its next trip leaves it at or above its recommended minimum.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from citylearn.v3 import dispatch


# ---- D-V6-133: the pure flow ------------------------------------------------------------------------------------
def test_the_pickup_never_pushes_the_pv_surplus_to_the_grid_through_the_bess():
    # trial29 leak: surplus 100, BESS asks 10, pickup offers 10 -> the BESS takes PV, the pickup gives nothing
    assert dispatch.project(-100.0, 0.0, 10.0, 10.0, valley=False) == (pytest.approx(10.0), pytest.approx(0.0))
    # surplus 5, BESS asks 50: 5 from PV and 20 from the pickup (it feeds only what the PV does not cover)
    assert dispatch.project(-5.0, 0.0, 20.0, 50.0, valley=False) == (pytest.approx(25.0), pytest.approx(20.0))


def test_in_the_day_the_pickup_export_is_never_above_the_export_without_it():
    rng = np.random.default_rng(20261215)
    for _ in range(5000):
        base, charge, offer = rng.uniform(-150, 150), rng.uniform(0, 30), rng.uniform(0, 40)
        bess, valley = rng.uniform(-60, 60), bool(rng.integers(2))
        b1, v2b = dispatch.project(base, charge, offer, bess, valley)
        b0, _ = dispatch.project(base, charge, 0.0, bess, valley)
        export_with = max(-(base + charge + b1 - v2b), 0.0)
        export_without = max(-(base + charge + b0), 0.0)
        assert export_with <= export_without + 1e-9
        assert 0.0 <= v2b <= offer + 1e-9


def test_in_the_peak_block_the_pickup_may_export_what_the_building_does_not_take():
    # no deficit: the whole offer goes to the grid in the peak, nothing in the day
    assert dispatch.project(-5.0, 0.0, 20.0, 0.0, valley=False, peak=True) == (0.0, pytest.approx(20.0))
    assert dispatch.project(-5.0, 0.0, 20.0, 0.0, valley=False) == (0.0, 0.0)
    # deficit 25 with the BESS giving 10: the pickup covers 15 and exports the other 25 of its 40 kW
    bess, v2b = dispatch.project(25.0, 0.0, 40.0, -10.0, valley=False, peak=True)
    assert bess == pytest.approx(-10.0) and v2b == pytest.approx(40.0)
    # the BESS still never exports in the peak
    assert dispatch.project(-5.0, 0.0, 0.0, -30.0, valley=False, peak=True) == (0.0, 0.0)


def test_the_peak_flag_reads_the_declared_peak_hours_only():
    rule = {'valley_hours': [0, 1], 'peak_hours': [18, 19, 20, 21, 22]}
    assert dispatch.peak_flag(rule, 18) and dispatch.peak_flag(rule, 22)
    assert not dispatch.peak_flag(rule, 23) and not dispatch.peak_flag(rule, 12)
    assert not dispatch.peak_flag({'valley_hours': [0]}, 20) and not dispatch.peak_flag(None, 20)
    assert dispatch.RULE == 'pv_first_bess_balance_v2b_peak_v2g'


# ---- D-V6-133 in the environment --------------------------------------------------------------------------------
def _env_with_rule(tmp_path, peak_hours):
    from citylearn.citylearn import CityLearnEnv
    from test_ev_online_queue_20261205 import write_schema
    schema = write_schema(tmp_path/'ds')
    # fixture hour column is 1-24: the clock hours 18 and 19 are the values 19 and 20
    schema['dispatch_rule'] = {'mode': dispatch.RULE, 'valley_hours': [], 'peak_hours': list(peak_hours)}
    schema['electric_vehicle_discharge_limit'] = 'physical'
    # the physics of the flow alone: with the service guard (D-V6-140, tests/test_service_guard_20261217.py) these
    # pickups, whose class requires a full battery at departure, would never discharge
    schema['service_guard'] = False
    (tmp_path/'ds'/'schema.json').write_text(json.dumps(schema), encoding='utf-8')
    return CityLearnEnv(str(tmp_path/'ds'/'schema.json'), central_agent=False)


def _run(env, pickup):
    names = env.action_names[0]
    env.reset()
    building = env.buildings[0]
    while not env.terminated:
        value = pickup(int(building.energy_simulation.hour[env.time_step]))
        env.step([[0.0 if 'moto' in n else value for n in names]])
    return env


def _net_and_hours(env):
    building = env.buildings[0]
    net = np.array(building.net_electricity_consumption, dtype=float)
    return net, np.array(building.energy_simulation.hour[:len(net)], dtype=int)


def test_in_the_day_the_pickup_never_makes_the_building_export(tmp_path):
    net, hours = _net_and_hours(_run(_env_with_rule(tmp_path, peak_hours=[19, 20]), lambda hour: -1.0))
    assert (net[~np.isin(hours, [19, 20])] >= -1e-6).all()
    assert (net < 2.0 - 1e-6).any()                          # it did serve the 2 kW load (V2B)
    net, _ = _net_and_hours(_run(_env_with_rule(tmp_path/'b', peak_hours=[]), lambda hour: -1.0))
    assert (net >= -1e-6).all()


def test_in_the_peak_hours_the_pickup_exports_what_the_building_does_not_take(tmp_path):
    # the agent keeps the pickup for the peak (values 19, 20 of the 1-24 fixture hour column)
    env = _run(_env_with_rule(tmp_path, peak_hours=[19, 20]), lambda hour: -1.0 if hour in (19, 20) else 0.0)
    net, hours = _net_and_hours(env)
    assert (net[np.isin(hours, [19, 20])] < -1e-6).any()     # V2G above the 2 kW load
    assert (net[~np.isin(hours, [19, 20])] >= -1e-6).all()


def test_the_pickup_never_discharges_below_its_floor(tmp_path):
    # peak all day and the agent always discharging: the floor alone stops it
    env = _run(_env_with_rule(tmp_path, peak_hours=list(range(1, 25))), lambda hour: -1.0)
    pickup = next(ev for ev in env.electric_vehicles if ev.name == 'pickup_01')
    soc = np.array(pickup.battery.soc[:env.time_step], dtype=float)
    # day 1 (connected 8..19): stops at 1 - DoD (0.1) plus its next trip 10/40 = 0.35
    assert soc[8:20].min() == pytest.approx(0.35, abs=1e-5)
    # day 2 arrives at 0.1 (its trip taken from 0.35): already at 1 - DoD, so no discharge at all
    assert np.allclose(soc[32:44], soc[32], atol=1e-6) and soc[32] == pytest.approx(0.1, abs=1e-5)
    queue = env._online_ev_queue.core
    day1 = next(s for s in queue.sessions if s.kind == 'pickup' and s.connect == 8)
    assert day1.shortfall_kwh == pytest.approx((1.0 - 0.35)*40.0, abs=1e-3)   # full required: shortfall counted


# ---- D-V6-134: departure SOC per class and the plug reserve ----------------------------------------------------
def test_the_class_departure_soc_is_the_required_soc_and_is_checked():
    from citylearn.v3.ev_queue import QueueCore, QueueSession, class_params
    schema = {'electric_vehicle_classes': {'pickup': {'battery_kwh': 98.4, 'session_kwh': 10.68,
                                                      'departure_soc': 0.2 + 10.68/98.4},
                                           'moto': {'battery_kwh': 2.7, 'session_kwh': 1.56}}}
    params = class_params(schema)
    sessions = [QueueSession('B', 'p', 'pickup', 0, 10, 10.68), QueueSession('B', 'm', 'moto', 0, 10, 1.56)]
    core = QueueCore(sessions, [], params=params, thresholds={}, capacities={'p': 98.4, 'm': 2.7}, reserve=0.1,
                     start=0, steps=10, reachable=lambda v: 0.95)
    assert core.required_soc('p') == pytest.approx(0.30854, abs=1e-5)
    assert core.required_soc('m') == pytest.approx(0.95)     # full, capped by the degraded battery (D-4)
    schema['electric_vehicle_classes']['pickup']['departure_soc'] = 1.4
    with pytest.raises(ValueError, match='D-V6-134'):
        class_params(schema)


def test_a_vehicle_stays_parked_only_above_its_recommended_minimum_after_the_next_trip():
    from citylearn.v3.ev_queue import ClassParams, QueueCore, QueueSession, vehicle_floors
    defs = {'m': {'battery': {'attributes': {'depth_of_discharge': 0.8}}}, 'x': {}}
    assert vehicle_floors(defs) == {'m': pytest.approx(0.2), 'x': 0.0}

    def status(floors):
        core = QueueCore([QueueSession('B', 'm', 'moto', 0, 10, 0.0)], [], params={'moto': ClassParams(4.0, 1.0)},
                         thresholds={'m': 0.3}, capacities={'m': 4.0}, reserve=0.1, start=0, steps=10,
                         floors=floors)
        core.begin(lambda v: 0.4)          # SOC 0.40 above the threshold; next trip leaves 0.15
        return core.sessions[0].status
    assert status({}) == 'parked'                            # 0.15 >= reserve 0.10
    assert status({'m': 0.2}) == 'waiting'                   # 0.15 < recommended minimum 0.20: it plugs in


def test_the_socket_row_carries_the_class_required_soc(tmp_path):
    from citylearn.citylearn import CityLearnEnv
    from test_ev_online_queue_20261205 import PICKUP_KWH, PICKUP_TRIP, write_schema
    schema = write_schema(tmp_path/'ds')
    required = 0.1 + PICKUP_TRIP/PICKUP_KWH
    schema['electric_vehicle_classes']['pickup']['departure_soc'] = required
    (tmp_path/'ds'/'schema.json').write_text(json.dumps(schema), encoding='utf-8')
    env = CityLearnEnv(str(tmp_path/'ds'/'schema.json'), central_agent=False)
    env.reset()
    names = env.action_names[0]
    while not env.terminated:
        env.step([[0.0 for _ in names]])
    queue = env._online_ev_queue
    for _, charger, kind, _ in queue.chargers:
        sim = charger.charger_simulation
        connected = np.array(sim.electric_vehicle_charger_state[:env.time_step]) == 1
        values = np.array(sim.electric_vehicle_required_soc_departure[:env.time_step])[connected]
        if connected.any():
            assert np.allclose(values, required if kind == 'pickup' else 1.0)


# ---- D-V6-137: battery health KPIs ------------------------------------------------------------------------------
def test_the_battery_health_kpis_split_v2b_from_v2g_and_count_the_hours_below_the_minimum(tmp_path):
    env = _run(_env_with_rule(tmp_path, peak_hours=[19, 20]), lambda hour: -1.0)
    frame = env.evaluate_v2().set_index(['level', 'name', 'cost_function'])['value']
    district = lambda name: float(frame[('district', 'District', name)])
    building = env.buildings[0]
    pickup = next(ev for ev in env.electric_vehicles if ev.name == 'pickup_01')
    # V2B: every daytime discharge served the 2 kW load; V2G: what left the building in the peak hours
    net = np.array(building.net_electricity_consumption, dtype=float)
    discharge = sum(np.clip(-np.array(c.electricity_consumption[:len(net)], dtype=float), 0.0, None)
                    for c in building.electric_vehicle_chargers)
    v2g = np.minimum(discharge, np.clip(-net, 0.0, None)).sum()
    assert district('district_ev_health_v2g_equivalent_full_cycles_count') == pytest.approx(v2g/40.0)
    assert district('district_ev_health_v2b_equivalent_full_cycles_count') == pytest.approx(
        (discharge.sum() - v2g)/40.0)
    assert district('district_ev_health_v2b_equivalent_full_cycles_count') > 0.0
    # hours below 1 - DoD (0.1 in the fixture): the queue's trip deduction, never the agent's discharge
    soc = np.array(pickup.battery.soc[:env.time_step + 1], dtype=float)
    below = sum(int(np.count_nonzero(np.array(ev.battery.soc[:env.time_step + 1], dtype=float) < 0.1 - 1e-3))
                for ev in env.electric_vehicles)
    assert district('district_ev_health_below_recommended_minimum_h') == pytest.approx(float(below))
    assert soc.min() >= 0.0
    assert 0.0 <= district('district_ev_health_capacity_fade_ratio') < 1.0
    assert 0.0 < district('district_ev_performance_departure_soc_mean_ratio') <= 1.0
    assert district('district_battery_health_below_recommended_minimum_h') == 0.0     # no BESS in the fixture
