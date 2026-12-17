# Decisions implemented here (governance/decision_traceability.yaml):
#   D-V6-140: the minimum service every controller of CityLearn v3 acts above (comfort ceiling and EV departure SOC)
"""Minimum service of a building in CityLearn v3 (SPEC-016 D-V6-140, owner 2026-12-17).

In factura_v30 the 48 screening attempts of HAPPO and MAAC failed the service gate (SPEC-015 D-M3-64): occupied hours
above the comfort band, vehicles leaving without their charge and arrivals never connected, about as many as a random
policy. Comfort and the charge a vehicle needs are obligations of the site, not energy to trade, so the environment
keeps them, as it keeps the dispatch flow (D-V6-131), and every MADRL learns inside them:

1. Air conditioning: in an occupied hour with a cooling set point the unit delivers at least what keeps the air at
   set point + comfort band - ``COMFORT_MARGIN_C``. Inside the band the agent decides. When the load of the next 24 h
   saturates the unit, it holds the set point instead: a building left at the edge of the band has no unit left for
   the peak. Measured on validation_2024 with every cooling request at 0: 20 occupied hours over the band without this
   look-ahead, 0 with it, 4 in the as-billed operation. The look-ahead reads the dataset's own load, a forecast
   without error; a site in operation needs a day-ahead load forecast and its error is not evaluated here.
2. EV: a connected vehicle below the SOC its departure requires charges at the socket's nominal power. Above it the
   agent decides, but a discharge never takes it below that SOC, and while another vehicle waits for a socket of the
   same kind it does not discharge, so the socket is released.

An action is only raised, never cut, by rule 1; the requested action stays in the training trace beside the applied one.
"""
from __future__ import annotations

import numpy as np

COMFORT_MARGIN_C = 0.1        # design value: keeps the float32 air series below the band edge
CAPACITY_RESERVE = 0.90        # share of the unit counted as saturated (look-ahead of rule 1)
LOOK_AHEAD_HOURS = 24.0        # day-ahead load forecast
MIN_OCCUPANTS = 1.0           # the occupied hour of the reward and of objectives.service_measures
SOC_TOLERANCE = 1e-4          # a vehicle this close to its departure SOC is served


def saturates_ahead(building, t: int) -> bool:
    """Whether the as-billed cooling of the next ``LOOK_AHEAD_HOURS`` reaches ``CAPACITY_RESERVE`` of the unit."""
    device = building.cooling_device
    steps = max(1, int(round(LOOK_AHEAD_HOURS*3600.0/float(building.seconds_per_time_step))))
    demand = np.asarray(building.energy_simulation.cooling_demand_without_control[t:t + steps], dtype=float)
    cop = np.asarray(device.get_cop(building.weather.outdoor_dry_bulb_temperature[t:t + steps], heating=False),
                     dtype=float).reshape(-1)
    full = cop*float(device.nominal_power)
    n = min(demand.size, full.size)
    return bool(np.any(demand[:n] >= CAPACITY_RESERVE*full[:n]))


def cooling_action(building, action):
    """``action`` raised to the fraction of nominal power that keeps the occupied air inside the comfort band, or at
    the set point when the unit is about to saturate (``saturates_ahead``)."""
    required = getattr(building, 'comfort_cooling_kwh', None)
    if not callable(required) or action is None or action != action:
        return action
    t = int(building.time_step)
    if building.energy_simulation.hvac_mode[t] not in (1, 3):
        return action
    device = building.cooling_device
    nominal = float(device.nominal_power)*float(building.algorithm_action_based_time_step_hours_ratio)
    if nominal <= 0.0:
        return action
    running = float(action) > 0.0
    demand = required(0.0, running)
    if demand > 0.0 and not saturates_ahead(building, t):
        demand = required(None, running)
    if demand <= 0.0:
        return action
    power = float(device.get_input_power(demand, building.weather.outdoor_dry_bulb_temperature[t], heating=False))
    return max(float(action), min(1.0, power/nominal*(1.0 + 1e-6)))


def ev_action(action: float, *, soc: float, required_soc: float, discharge_limit: float, waiting: bool) -> float:
    """Socket action of a connected vehicle; ``discharge_limit`` is the action (<= 0) that reaches its required SOC."""
    if soc < required_soc - SOC_TOLERANCE:
        return 1.0
    if action < 0.0:
        return 0.0 if waiting else max(action, min(discharge_limit, 0.0))
    return action
