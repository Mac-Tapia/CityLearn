# Decisions implemented here (governance/decision_traceability.yaml):
#   D-M3-25: uncontrolled_net_series, the whole-split baseline of the reward axis references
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


def uncontrolled_net_series(building) -> np.ndarray:
    """The loaded split's series of :func:`uncontrolled_net_kwh`, read from the input data before any step.

    SPEC-015 D-M3-25: the v3 reward normalizes each axis by its magnitude in this uncontrolled run, so the series
    must be known when the environment is built. Without storage, charger or partial-load flexibility the baseline is
    the base load plus the device input power that meets the uncontrolled cooling, heating and hot-water demands,
    minus the PV generation (net billing, CityLearn sign convention).
    """
    from citylearn.building import DynamicsBuilding
    from citylearn.energy_model import HeatPump
    sim = building.energy_simulation
    temperature = np.asarray(building.weather.outdoor_dry_bulb_temperature, dtype=float)

    def power(device, demand, heating: bool) -> np.ndarray:
        demand = np.asarray(demand, dtype=float)
        if device is None or not np.any(demand):
            return np.zeros_like(demand)
        if isinstance(device, HeatPump):
            value = device.get_input_power(demand, temperature[:demand.size], heating)
        else:
            value = device.get_input_power(demand)
        return np.asarray(value, dtype=float).reshape(-1)

    dynamic = isinstance(building, DynamicsBuilding)
    cooling = sim.cooling_demand_without_control if dynamic else sim.cooling_demand
    heating = sim.heating_demand_without_control if dynamic else sim.heating_demand
    solar = np.asarray(building.pv.get_generation(sim.solar_generation), dtype=float).reshape(-1)
    return (np.asarray(sim.non_shiftable_load, dtype=float)
            + power(building.cooling_device, cooling, False)
            + power(building.heating_device, heating, True)
            + power(building.dhw_device, sim.dhw_demand, True)
            - solar)
