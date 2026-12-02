"""The uncontrolled reference of one step, the same for the v3 reward and the KPIs (SPEC-015 D-M3-23).

CityLearn's evaluate_v2 compares a DynamicsBuilding against WITHOUT_STORAGE_AND_PARTIAL_LOAD_BUT_WITH_PV: the net
consumption without the storage and charger flexibility and with the cooling and heating devices supplying their
uncontrolled (as-billed) load (building.py net_electricity_consumption_without_storage_and_partial_load). The v3
reward used the net minus storage minus the commanded EV energy, so the agent's own air conditioning stayed inside
its baseline (cooling savings or waste invisible to carbon_delta and cost_delta) and a clipped EV charge was counted
as commanded. This module gives that same reference for one step, at constant cost: CityLearn's properties rebuild
their whole series on every call.
"""
from __future__ import annotations

import numpy as np


def _input_power(device, energy: float, temperature: float, heating: bool) -> float:
    from citylearn.energy_model import HeatPump
    if abs(energy) <= 0.0:
        return 0.0
    if isinstance(device, HeatPump):
        value = device.get_input_power(np.array([energy], dtype=float), np.array([temperature], dtype=float), heating)
    else:
        value = device.get_input_power(np.array([energy], dtype=float))
    return float(np.asarray(value, dtype=float).reshape(-1)[0])


def uncontrolled_net_kwh(building, t: int) -> float:
    """evaluate_v2's baseline net consumption of ``building`` at step ``t`` (kWh)."""
    from citylearn.building import DynamicsBuilding
    temperature = float(building.weather.outdoor_dry_bulb_temperature[t])
    net = float(building.net_electricity_consumption[t])
    storage = (
        _input_power(building.cooling_device, float(building.cooling_storage.energy_balance[t]), temperature, False)
        + _input_power(building.heating_device, float(building.heating_storage.energy_balance[t]), temperature, True)
        + _input_power(building.dhw_device, float(building.dhw_storage.energy_balance[t]), temperature, True)
        + float(building.electrical_storage_electricity_consumption[t])
        + float(building.chargers_electricity_consumption[t]))
    baseline = net - storage
    if isinstance(building, DynamicsBuilding):
        sim = building.energy_simulation
        cooling = float(sim.cooling_demand_without_control[t]) - float(sim.cooling_demand[t])
        heating = float(sim.heating_demand_without_control[t]) - float(sim.heating_demand[t])
        baseline += _input_power(building.cooling_device, cooling, temperature, False)
        heater = building.heating_device
        from citylearn.energy_model import HeatPump
        baseline += _input_power(heater if isinstance(heater, HeatPump) else building.dhw_device, heating,
                                 temperature, True)
    return baseline
