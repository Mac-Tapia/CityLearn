"""SPEC-016 D-V6-97 (owner 2026-12-05, 'añadelo'; halves by the owner): the direct CO2 the EVs avoid is the
direct half of the CO2 axis.

The CO2 axis is the indirect reduction (grid: carbon_net, carbon_ci_import) and the direct reduction
(carbon_ev_direct). Owner 2026-12-05 («el CO2 directo es por cambio de VE de combustión interna»): the direct
reduction is the tailpipe CO2 of the combustion vehicle each EV replaces, over the km of the trips the EV batteries
served (served trip kWh of the class / kwh_per_km x tailpipe_co2_kg_per_km), not the net battery energy.
Small stand-ins, no dataset.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from citylearn.v3.reward import (CITYLEARN_V3_MADRL_REWARD_PROFILES, CITYLEARN_V3_REWARD_PROFILE_VERSION,
                                 CITYLEARN_V3_REWARD_TERMS, CityLearnV3MADRLRewardFunction)

CLASSES = {'moto': {'kwh_per_km': 0.039, 'tailpipe_co2_kg_per_km': 0.0481},
           'pickup': {'kwh_per_km': 0.267, 'tailpipe_co2_kg_per_km': 0.249}}
MOTO, PICKUP = 0.0481/0.039, 0.249/0.267            # kg CO2 avoided per served trip kWh
STEPS = 48


def _charger(charger_id, consumption, efficiency=0.9):
    return SimpleNamespace(charger_id=charger_id, efficiency=efficiency, electricity_consumption=list(consumption))


def _schema():
    return {'electric_vehicle_classes': CLASSES,
            'buildings': {'Building_0': {'chargers': {
                'b0_moto': {'hardware': {'vehicle_class': 'moto'}},
                'b0_pickup': {'hardware': {'vehicle_class': 'pickup'}}}},
                'Building_1': {'chargers': {}}}}


def _buildings(moto_kwh=0.0, pickup_kwh=0.0, *, charged=(0.0, 0.0)):
    """Building_0 serves ``moto_kwh`` and ``pickup_kwh`` of trips every step; ``charged`` is what its sockets draw
    (it must not matter for the direct term)."""
    b0 = SimpleNamespace(name='Building_0', time_step=0,
                         electric_vehicle_chargers=[_charger('b0_moto', [charged[0]]*STEPS),
                                                    _charger('b0_pickup', [charged[1]]*STEPS)],
                         _ev_served_trip_kwh_by_class={'moto': np.full(STEPS, moto_kwh),
                                                       'pickup': np.full(STEPS, pickup_kwh)})
    b1 = SimpleNamespace(name='Building_1', time_step=0, electric_vehicle_chargers=[])
    return [b0, b1]


def _bare(buildings, *, monkeypatch, profile=None):
    reward = CityLearnV3MADRLRewardFunction({'seconds_per_time_step': 3600, 'central_agent': False},
                                            algorithm='MATD3', scenario='E2',
                                            axis_weights={'flex': 0.25, 'carbon': 0.6, 'cost': 0.15},
                                            profile=profile)
    reward.attach_buildings(buildings)
    monkeypatch.setattr(reward, '_baseline_net', lambda i, o, n: n)
    return reward


def _reward(buildings, *, direct=True, monkeypatch=None, profile=None):
    reward = _bare(buildings, monkeypatch=monkeypatch, profile=profile)
    factors = reward.ev_direct_factors(_schema(), buildings)
    reward.attach_ev_direct_factors(factors)
    hours = np.arange(STEPS) % 24
    nets = [40 + 10*np.sin(hours/24*2*np.pi), 6 + 2*np.sin(hours/24*2*np.pi)]
    # uncontrolled run: its batteries serve 0.5 kWh of moto trips and 3 kWh of pickup trips every step
    served = {'moto': np.full(STEPS, 0.5), 'pickup': np.full(STEPS, 3.0)}
    series = [reward.ev_direct_series(factors[0], served), None] if direct else None
    refs = reward.set_baseline_series(nets, [np.full(STEPS, 0.2)]*2, [np.full(STEPS, 0.6669)]*2,
                                      ev_direct_series=series)
    return reward, refs


def _observations():
    return [{'net_electricity_consumption': 40.0, 'electricity_pricing': 0.2, 'carbon_intensity': 0.6669},
            {'net_electricity_consumption': 6.0, 'electricity_pricing': 0.2, 'carbon_intensity': 0.6669}]


def test_the_co2_axis_has_a_direct_term_sharing_it_with_the_indirect_ones():
    assert CITYLEARN_V3_REWARD_PROFILE_VERSION == 'thesis_indicators_v9'
    axis, kpi, source, status = CITYLEARN_V3_REWARD_TERMS['carbon_ev_direct']
    assert axis == 'carbon' and kpi == 'ev_co2_avoided_direct' and 'D-V6-97' in source and status == 'defined'
    for profile in CITYLEARN_V3_MADRL_REWARD_PROFILES.values():
        w = profile['carbon_subweights']
        # owner 2026-12-05: indirect half (grid, 1/4 + 1/4) and direct half (EV, 1/2); the axis weight is unchanged
        assert w['carbon_net'] == w['carbon_ci_import'] == pytest.approx(0.25) and w['carbon_ev_direct'] == 0.5
        assert w['carbon_delta'] == 0.0
        without = CityLearnV3MADRLRewardFunction._without_term(w, 'carbon_ev_direct')
        assert without['carbon_net'] == without['carbon_ci_import'] == pytest.approx(0.5)     # v8 halves


def test_factors_come_from_the_class_of_each_charger():
    buildings = _buildings()
    factors = CityLearnV3MADRLRewardFunction.ev_direct_factors(_schema(), buildings)
    # kg per kWh of trip served by class; the charger efficiency is no longer needed
    assert factors[0] == {'moto': pytest.approx(MOTO), 'pickup': pytest.approx(PICKUP)}
    assert factors[1] == {}                                       # no charger: the term does not apply
    assert CityLearnV3MADRLRewardFunction.ev_direct_factors({}, buildings) == [{}, {}]


def test_a_served_trip_of_e_kwh_avoids_e_over_kwh_per_km_times_tailpipe(monkeypatch):
    reward, _ = _reward(_buildings(moto_kwh=1.0, pickup_kwh=2.0), monkeypatch=monkeypatch)
    assert reward._ev_direct_kg(0) == pytest.approx(1.0/0.039*0.0481 + 2.0/0.267*0.249)
    assert reward._ev_direct_kg(1) is None


def test_charging_or_v2g_without_a_served_trip_does_not_change_the_term(monkeypatch):
    # what the sockets draw or return (charging with no later trip, a V2G cycle) is not a trip driven electrically
    plain, _ = _reward(_buildings(moto_kwh=1.0), monkeypatch=monkeypatch)
    for charged in ((5.0, 0.0), (0.0, -3.0), (2.0, 2.0)):
        other, _ = _reward(_buildings(moto_kwh=1.0, charged=charged), monkeypatch=monkeypatch)
        assert other._ev_direct_kg(0) == pytest.approx(plain._ev_direct_kg(0))
        plain.calculate(_observations())
        other.calculate(_observations())
        # the direct term and the CO2 axis (the EV service terms of the reward may read the sockets, not this one)
        for key in ('bounded_carbon_ev_direct', 'raw_carbon_ev_direct'):
            assert other._last_component_breakdown['components'][0][key] == pytest.approx(
                plain._last_component_breakdown['components'][0][key])


def test_an_unserved_trip_adds_nothing(monkeypatch):
    # a trip the battery could not cover is recorded as unserved (runtime), never in the served series
    reward, _ = _reward(_buildings(), monkeypatch=monkeypatch)
    assert reward._ev_direct_kg(0) == 0.0


def test_the_reference_is_the_uncontrolled_magnitude_and_building_without_evs_keeps_the_v8_halves(monkeypatch):
    reward, refs = _reward(_buildings(), monkeypatch=monkeypatch)
    expected = 0.5*MOTO + 3.0*PICKUP
    assert refs['carbon_ev_direct_term'][0] == pytest.approx(expected) and refs['carbon_ev_direct_term'][1] is None
    assert refs['uncontrolled_saturation_fraction'] == 0.0


def test_serving_more_trip_km_than_without_control_raises_the_co2_reward(monkeypatch):
    low, _ = _reward(_buildings(moto_kwh=0.0, pickup_kwh=0.0), monkeypatch=monkeypatch)
    high, _ = _reward(_buildings(moto_kwh=0.5, pickup_kwh=3.0), monkeypatch=monkeypatch)
    r_low = low.calculate(_observations())
    r_high = high.calculate(_observations())
    assert r_high[0] > r_low[0]                                   # the building with EVs is rewarded
    assert r_high[1] == pytest.approx(r_low[1])                   # the building without EVs is unchanged


V8_CARBON = {'carbon_net': 0.5, 'carbon_delta': 0.0, 'carbon_ci_import': 0.5, 'carbon_ev_direct': 0.0}


def test_without_the_class_factors_the_reward_is_the_v8_one(monkeypatch):
    # audit 2026-12-05 (I-4 b): compared numerically with a reward whose CO2 axis is carbon_net and carbon_ci_import
    # at 0.5/0.5 (the v8 halves); the EVs charge, so the direct term would change the value if it were applied
    buildings = _buildings(moto_kwh=0.5, pickup_kwh=3.0)
    without, _ = _reward(buildings, direct=False, monkeypatch=monkeypatch)
    without.attach_ev_direct_factors([{}, {}])
    assert without._baseline_ref('carbon_ev_direct_term', 0) is None
    v8, _ = _reward(buildings, direct=False, monkeypatch=monkeypatch, profile={'carbon_subweights': V8_CARBON})
    v8.attach_ev_direct_factors([{}, {}])
    values, expected = without.calculate(_observations()), v8.calculate(_observations())
    assert all(np.isfinite(values))
    np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-12)
    with_direct, _ = _reward(buildings, direct=True, monkeypatch=monkeypatch)
    assert with_direct.calculate(_observations())[0] != pytest.approx(values[0])
    # without the uncontrolled references the axis is not rescaled by its magnitude, so the 0.25/0.25 -> 0.5/0.5
    # redistribution of _without_term is visible on its own
    bare = _bare(buildings, monkeypatch=monkeypatch)
    bare.attach_ev_direct_factors(bare.ev_direct_factors(_schema(), buildings))
    bare_v8 = _bare(buildings, monkeypatch=monkeypatch, profile={'carbon_subweights': V8_CARBON})
    np.testing.assert_allclose(bare.calculate(_observations()), bare_v8.calculate(_observations()),
                               rtol=1e-12, atol=1e-12)
