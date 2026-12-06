"""WP-ENV, owner's decisions of 2026-12-04: envelope bounds with sources (D-V6-65), export price (D-V6-69) and the
unmanaged EV charging of the uncontrolled reference (D-V6-70).

Integration tests load one building of the parent's iquitos_v6 dataset (trial15 when accepted, else trial14) and are
skipped when it is not in the checkout.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / 'tools' / 'dataset'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from test_wp_env_audit_20261204 import _actions, _baseline, _one_building_env, _reward  # noqa: E402

# SPEC-016 D-V6-107: the dataset converts with the BCRP monthly PEN per USD of each hour's month, {(year, month): rate}.
# 2023-06, 2025-04 and 2025-05 are BCRP PN01210PM values; the dataset ends in 2025, so the two 2026 months only probe
# the 2026 resolution boundary with distinct test rates (a lookup by the wrong month fails).
FX = {(2023, 6): 3.65104761904762, (2025, 4): 3.6997, (2025, 5): 3.66014285714286, (2026, 4): 3.51, (2026, 5): 3.52}


# --- D-V6-65: envelope bounds and their citation from a declared file -----------------------------------------
def test_the_envelope_bounds_are_read_with_their_sources_from_the_declared_file():
    import distill_building_loads as dl
    bounds, sources = dl.load_thermal_bounds()
    assert bounds['envelope_w_m2k'] == (1.0, 9.0)
    assert 'EM.110' in sources['envelope_w_m2k']['source'] and 'NBR 15220-3' in sources['envelope_w_m2k']['source']
    assert 'ASHRAE 90.1-2022' in sources['envelope_w_m2k']['source']
    assert all(sources[k]['source'] for k in bounds)
    assert sources['conditioned_fraction']['physical_side'] == 'high'


def test_a_bound_without_source_is_refused(tmp_path):
    import distill_building_loads as dl
    path = tmp_path / 'bounds.yaml'
    path.write_text('decision: x\nbounds:\n  envelope_w_m2k: {low: 1.0, high: 9.0}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='no source'):
        dl.load_thermal_bounds(path)


def test_the_zone_fit_uses_the_given_bounds_and_publishes_them():
    from citylearn.v3 import thermal as th
    from citylearn.v3 import thermal_calibration as tc
    rng = np.random.default_rng(0)
    hours = 24 * 40
    h = np.arange(hours)
    inputs = th.ThermalInputs(theta_e=27 + 4 * np.sin(2 * np.pi * (h % 24 - 9) / 24) + rng.normal(0, 0.3, hours),
                              rh_e=np.full(hours, 80.0), irradiance_w_m2=np.clip(800 * np.sin(np.pi * (h % 24 - 6) / 12), 0, None),
                              electric_gain_w=np.full(hours, 20000.0), occupants=np.where((h % 24 >= 8) & (h % 24 < 18), 100.0, 0.0),
                              pressure_kpa=100.0)
    kwargs = dict(ventilation_m3_s=0.8, mass_class='medium', set_point=24.0, w_in=th.humidity_ratio(24, 50, 100.0))
    target = tc.simulate_cooling_kwh(inputs=tc.zone_inputs(inputs, 0.5), envelope_w_m2k=6.0, solar_aperture_fraction=0.03,
                                     floor_area_m2=1500.0, **{**kwargs, 'ventilation_m3_s': 0.4})
    month = h // (24 * 15)
    source = {'envelope_w_m2k': {'source': 'test'}}
    zone = tc.calibrate_conditioned_zone(target_kwh=target, inputs=inputs, month=month, train=month < 2,
                                         floor_area_m2=3000.0, bounds={'envelope_w_m2k': (1.0, 9.0)},
                                         bounds_source=source, **kwargs)
    assert 1.0 <= zone.envelope_w_m2k <= 9.0
    assert zone.statistics['bounds']['envelope_w_m2k'] == [1.0, 9.0]
    assert zone.statistics['bounds_source'] == source
    narrow = tc.calibrate_conditioned_zone(target_kwh=target, inputs=inputs, month=month, train=month < 2,
                                           floor_area_m2=3000.0, bounds={'envelope_w_m2k': (0.33, 2.66)}, **kwargs)
    # a true value above the bound ends at it and the side is published (the gate needs a declaration)
    assert narrow.statistics['at_bound_side'].get('envelope_w_m2k') == 'high'
    with pytest.raises(ValueError):
        tc.resolve_bounds({'envelope_w_m2k': (9.0, 1.0)})


def test_the_bounds_gate_accepts_physical_limits_and_declared_buildings_only(tmp_path):
    import build_fresh_campaign_dataset as bf
    calibration = {'5': {'statistics': {'at_bound': ['conditioned_fraction'],
                                        'at_bound_side': {'conditioned_fraction': 'high'}}},
                   '7': {'statistics': {'at_bound': ['envelope_w_m2k'], 'at_bound_side': {'envelope_w_m2k': 'high'}}}}
    missing = tmp_path / 'none.yaml'
    assert bf.thermal_bounds_gate(calibration, tmp_path, missing) is False
    report = json.loads((tmp_path / 'thermal_bounds_gate.json').read_text(encoding='utf-8'))
    assert report['physical_limit'] == {'5': ['conditioned_fraction']}
    assert report['undeclared'] == {'7': ['envelope_w_m2k']}
    assert report['bounds_sources']['envelope_w_m2k']['source']
    declared = tmp_path / 'decisions.yaml'
    declared.write_text("buildings:\n  7: {parameters: [envelope_w_m2k], reason: test}\n", encoding='utf-8')
    assert bf.thermal_bounds_gate(calibration, tmp_path, declared) is True


# --- D-V6-69: export paid the generation component, never the purchase price ---------------------------------
def test_the_export_price_is_the_osinergmin_busbar_price_in_force_converted_with_the_dataset_fx():
    import build_fresh_campaign_dataset as bf
    index = pd.DatetimeIndex(['2023-06-01 12:00', '2025-04-30 23:00', '2025-05-01 00:00', '2026-04-30 23:00',
                              '2026-05-01 00:00'])
    price, audit = bf.export_price_usd_kwh(index, FX)
    assert price[0] == pytest.approx(0.3335 / FX[(2023, 6)])  # no resolution obtained for 2023: 2026 value, declared
    assert price[1] == pytest.approx(0.3335 / FX[(2025, 4)])
    assert price[2] == pytest.approx(0.3071 / FX[(2025, 5)])        # Res. 048-2025-OS/CD, May 2025 - April 2026
    assert price[3] == pytest.approx(0.3071 / FX[(2026, 4)])
    assert price[4] == pytest.approx(0.3335 / FX[(2026, 5)])        # Res. 070-2026-OS/CD, May 2026 - April 2027
    assert audit['column'] == 'electricity_export_pricing' and audit['fallback']['hours'] == 2
    frame = bf.pricing_frame(np.full(5, 0.2), price)
    assert list(frame['electricity_export_pricing']) == pytest.approx(list(price))


def test_one_exported_kwh_is_paid_the_export_price_and_imports_the_purchase_price():
    from citylearn.v3 import export_tariff
    env = _one_building_env(steps=48)
    env.reset()
    b = env.buildings[0]
    export = 0.3335 / FX[(2023, 6)]
    export_tariff.configure(b, series=np.full(len(b.pricing.__dict__['_electricity_pricing']), export),
                            source='test: PEMP Electro Oriente MT')
    purchase = float(b.pricing.electricity_pricing[0])
    assert purchase != pytest.approx(export)
    assert float(b._settle_cost(np.array([-1.0]))[0]) == pytest.approx(-export)       # 1 kWh exported
    assert float(b._settle_cost(np.array([1.0]))[0]) == pytest.approx(purchase)      # 1 kWh imported
    assert export_tariff.describe(b)['mode'] == 'series'
    # the step cost of the simulation uses the same settlement; CO2 stays net x carbon intensity (D-V6-67)
    for _ in range(24):
        env.step(_actions(env, lambda n: -1.0 if n.startswith('electric_vehicle_storage') else 0.0))
    n = b.time_step
    net = np.asarray(b.net_electricity_consumption[:n], dtype=float)
    expected = np.where(net >= 0, net * np.asarray(b.pricing.electricity_pricing[:n]), net * export)
    assert np.asarray(b.net_electricity_consumption_cost[:n]) == pytest.approx(expected, rel=1e-5, abs=1e-6)
    assert np.asarray(b.net_electricity_consumption_emission[:n]) == pytest.approx(
        net * np.asarray(b.carbon_intensity.carbon_intensity[:n]), rel=1e-5, abs=1e-6)


def test_the_reward_cost_term_and_its_reference_use_the_export_price():
    reward = _reward()
    nets, _, price, carbon = _baseline(reward)
    exported = [n - 60.0 for n in nets]                      # the first building exports at night
    export = [np.full(n.size, 0.05) for n in nets]
    refs = reward.set_baseline_series(exported, price, carbon, export_price_series=export)
    cost = np.where(exported[0] >= 0, exported[0] * 0.2, exported[0] * 0.05)
    assert reward._baseline_ref('cost_term', 0) == pytest.approx(max(np.mean(np.abs(cost)), 1e-9))
    assert refs is not None
    observation = {'net_electricity_consumption': -10.0, 'electricity_pricing': 0.2, 'carbon_intensity': 0.67,
                   'electricity_export_pricing': 0.05}
    reward.calculate([observation, dict(observation, net_electricity_consumption=5.0)])
    rows = reward._last_component_breakdown['components']
    assert rows[0]['raw_cost_net'] == pytest.approx(-10.0 * 0.05)                     # never -10 x 0.2
    assert rows[1]['raw_cost_net'] == pytest.approx(5.0 * 0.2)
    assert rows[0]['raw_carbon_net'] == pytest.approx(-10.0 * 0.67)                   # CO2 not priced


def test_a_scenario_export_ratio_needs_its_source_and_never_replaces_a_series():
    from citylearn.scenario_manager import ScenarioManager
    from citylearn.v3 import export_tariff
    from dataclasses import replace
    env = _one_building_env(steps=24)
    env.reset()
    b = env.buildings[0]
    # Independent of the accepted dataset: trial15 declares an export price series (D-V6-69) and trial14 does not.
    # A declared series is first shown to survive the scenario ratio, then removed from this in-memory building so
    # the ratio path is tested on a building without a series.
    declared = getattr(b, '_export_pricing_full', None)
    if declared is not None:
        before = np.asarray(export_tariff.export_prices(b), dtype=float).copy()
        probe = ScenarioManager()
        probe.select_scenario('E2')
        probe.current_config = replace(probe.current_config, export_price_ratio=0.4, export_price_source='test')
        probe.apply_scenario_modifications(env)
        assert np.allclose(export_tariff.export_prices(b), before)
        b._export_pricing_full = None
        b._export_price_ratio = export_tariff.NET_BILLING_RATIO
    assert getattr(b, '_export_pricing_full', None) is None
    manager = ScenarioManager()
    manager.select_scenario('E2')
    manager.current_config = replace(manager.current_config, export_price_ratio=0.4, export_price_source=None)
    with pytest.raises(ValueError, match='export_price_source'):
        manager.apply_scenario_modifications(env)
    manager.current_config = replace(manager.current_config, export_price_source='test')
    manager.apply_scenario_modifications(env)
    assert export_tariff.ratio_of(b) == pytest.approx(0.4)
    assert b.electricity_export_pricing[0] == pytest.approx(0.4 * b.pricing.electricity_pricing[0])
    export_tariff.configure(b, series=np.full(len(b.pricing.__dict__['_electricity_pricing']), 0.07), source='s')
    manager.apply_scenario_modifications(env)
    assert b.electricity_export_pricing[0] == pytest.approx(0.07)


# --- D-V6-70: unmanaged EV charging in the uncontrolled reference -----------------------------------------------
def test_unmanaged_ev_charging_delivers_the_servable_trip_energy_and_is_in_the_references():
    from citylearn.v3.baseline import uncontrolled_ev_charging, uncontrolled_net_series
    env = _one_building_env(building='Building_3', steps=24 * 14)
    env.reset()
    b = env.buildings[0]
    result = uncontrolled_ev_charging(env.buildings, env.electric_vehicles)
    row = result[b.name]
    fleet = result['_fleet']
    served = float(row['served_trip_kwh'].sum())
    delivered = float(row['delivered_kwh'].sum())
    change = sum((v['final_soc'] - v['initial_soc']) * v['capacity_kwh'] for v in fleet.values())
    # D-V6-70 finding (2026-12-04): the reference recharges the standby loss of every connected hour, as the
    # simulation does (trial14 carries CityLearn's random 0.0071/h); before, the balance left it out. In these 14 days
    # of Building_3: delivered 3153.33 = served 2058.62 + standby 1096.33 + stored change -1.62 kWh.
    standby = float(row['standby_loss_kwh'].sum())
    # energy balance of the fleet: what the chargers put in = servable trip energy + standby loss + stored change
    assert served > 0.0 and delivered == pytest.approx(served + standby + change, rel=1e-6, abs=1e-6)
    # with this immediate charging no trip is unserved when the stays are long enough to refill
    assert float(row['unserved_trip_kwh'].sum()) <= 0.05 * served
    # grid energy = delivered / sqrt(battery efficiency) / charger efficiency, never more than nominal power x 1 h
    assert float(row['grid_kwh'].sum()) > delivered
    nominal = sum(float(c.max_charging_power) for c in b.electric_vehicle_chargers)
    assert float(row['grid_kwh'].max()) <= nominal + 1e-6
    # the cached series is the EV part of the reward reference and of the KPI baseline (zero action: no EV charge)
    assert np.asarray(b._uncontrolled_ev_charging_kwh) == pytest.approx(row['grid_kwh'])
    for _ in range(48):
        env.step(_actions(env, lambda n: 0.0))
    n = b.time_step
    reference = uncontrolled_net_series(b)[:n] - uncontrolled_net_series(b, np.zeros(row['grid_kwh'].size))[:n]
    assert reference == pytest.approx(row['grid_kwh'][:n])
    kpi = np.asarray(b.net_electricity_consumption_without_storage, dtype=float)
    plain = np.asarray(b.net_electricity_consumption[:n]) - np.asarray(b.chargers_electricity_consumption[:n]) \
        - np.asarray(b.electrical_storage_electricity_consumption[:n]) \
        - np.asarray(b.cooling_storage_electricity_consumption[:n]) \
        - np.asarray(b.heating_storage_electricity_consumption[:n]) \
        - np.asarray(b.dhw_storage_electricity_consumption[:n])
    assert kpi[:n] - plain == pytest.approx(row['grid_kwh'][:n], abs=1e-5)
