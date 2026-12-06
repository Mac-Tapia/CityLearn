"""SPEC-016 D-V6-121 (owner 2026-12-06: «usa el mismo precio para cuando el EV se conecta V2G»; «debe estar
relacionado ... los pesos de costos energéticos según el eje que le corresponde»): the cost-axis term cost_delta
settles both nets as the bill does, import at the purchase price and export (PV surplus, BESS or V2G discharge) at
electricity_export_pricing, never (P - P_baseline) x p_imp. Small stand-ins, no dataset.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from citylearn.v3.export_tariff import settle_scalar
from citylearn.v3.reward import CITYLEARN_V3_REWARD_TERMS, CityLearnV3MADRLRewardFunction

P_IMP, P_EXP = 0.20, 0.08


def _cost_delta(net, baseline, monkeypatch):
    reward = CityLearnV3MADRLRewardFunction({'seconds_per_time_step': 3600, 'central_agent': False},
                                            algorithm='MATD3', scenario='E3',
                                            axis_weights={'flex': 0.25, 'carbon': 0.15, 'cost': 0.6})
    reward.attach_buildings([SimpleNamespace(name='Building_0', time_step=0, electric_vehicle_chargers=[])])
    monkeypatch.setattr(reward, '_baseline_net', lambda i, o, n: baseline)
    reward.calculate([{'net_electricity_consumption': net, 'electricity_pricing': P_IMP,
                       'electricity_export_pricing': P_EXP, 'carbon_intensity': 0.69}])
    return reward._last_component_breakdown['components'][0]['raw_cost_delta']


@pytest.mark.parametrize('net, baseline', [(-3.0, 2.0), (-4.0, -1.0), (5.0, 2.0), (1.0, -2.0)])
def test_cost_delta_is_the_difference_of_the_two_settled_bills(net, baseline, monkeypatch):
    expected = settle_scalar(net, P_IMP, P_EXP) - settle_scalar(baseline, P_IMP, P_EXP)
    assert _cost_delta(net, baseline, monkeypatch) == pytest.approx(expected)


def test_an_exported_kwh_is_worth_the_export_price_not_the_purchase_price(monkeypatch):
    # a van discharging 3 kWh more to the grid while the building already exports: 3 x p_exp, not 3 x p_imp
    assert _cost_delta(-4.0, -1.0, monkeypatch) == pytest.approx(-3.0*P_EXP)
    assert 'D-V6-121' in CITYLEARN_V3_REWARD_TERMS['cost_delta'][2]
