# Decisions implemented here (governance/decision_traceability.yaml):
#   D-M3-25: uncontrolled_net_series, the whole-split baseline of the reward axis references
#   D-V6-70: the uncontrolled reference includes unmanaged EV charging (uncontrolled_ev_charging)
#   D-V6-90: with an online queue the reference runs its own queue (uncontrolled_online_ev_charging)
#   D-V6-96: in that reference every class, pickups included, charges at nominal power to full and releases
#   D-V6-97: grid energy of each socket in the reference ('_charger_grid_kwh'), for the direct CO2 avoided by the EVs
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


def uncontrolled_ev_charging(buildings, electric_vehicles, *, hours: float = None) -> dict:
    """SPEC-016 D-V6-70 (owner, 2026-12-04): unmanaged EV charging of the loaded episode window, per building.

    Every connected EV charges immediately at the nominal power of its charger from its arrival until it is full
    or leaves; no V2G. The arrival SOC is endogenous as in the simulation (D-V6-41): the last SOC of the reference
    run minus the trip energy of the connection row, down to 1 - DoD at most (the rest is unserved trip energy).
    The step mirrors CityLearn's charger and Battery.charge: on every connected step the stored energy first loses
    the standby share (StorageDevice.energy_init: stored x (1 - loss_coefficient)), then command = charger power x
    hours x charger efficiency; battery input = min(command, battery nominal power x hours, capacity - stored);
    stored += input x sqrt(battery efficiency) up to capacity; grid energy = stored change / sqrt(battery
    efficiency) / charger efficiency, so the loss is recharged as in the simulation (D-V6-70 finding of 2026-12-04:
    a dataset written before D-V6-71 carries CityLearn's random loss_coefficient, 0.0071/h on the trial14 EVs, and a
    full 98.4 kWh pickup then draws 0.768 kWh per connected hour). Declared simplification: no capacity
    degradation (about 1e-5 kWh per step on these batteries).

    Returns {building name: {'grid_kwh', 'delivered_kwh', 'served_trip_kwh', 'unserved_trip_kwh',
    'standby_loss_kwh'}} (arrays of the episode window) and, under the key ``'_fleet'``, {EV name: {'initial_soc',
    'final_soc', 'capacity_kwh'}}. Fleet energy balance: delivered = served trips + standby loss + stored change.
    """
    evs = {ev.name: ev for ev in (electric_vehicles or [])}
    soc = {name: float(np.clip(getattr(ev.battery, 'initial_soc', 1.0) or 0.0, 0.0, 1.0)) for name, ev in evs.items()}
    initial = dict(soc)
    rows = []
    length = None
    for building in buildings:
        h = hours if hours is not None else float(getattr(building, 'seconds_per_time_step', 3600.0))/3600.0
        for charger in getattr(building, 'electric_vehicle_chargers', None) or []:
            sim = charger.charger_simulation
            states = np.asarray(sim.electric_vehicle_charger_state, dtype=float)
            ids = list(sim.electric_vehicle_id)
            trips = getattr(sim, 'electric_vehicle_trip_kwh', None)
            trips = np.zeros(states.size) if trips is None else np.nan_to_num(np.asarray(trips, dtype=float))
            efficiency = float(charger.get_efficiency(1.0, True))
            rows.append((building.name, h, charger, states, ids, trips, efficiency))
            length = states.size if length is None else min(length, states.size)
    out = {b.name: {k: np.zeros(length or 0) for k in ('grid_kwh', 'delivered_kwh', 'served_trip_kwh',
                                                      'unserved_trip_kwh', 'standby_loss_kwh')} for b in buildings}
    events = sorted((int(t), r) for r, row in enumerate(rows) for t in np.flatnonzero(row[3][:length or 0] == 1))
    per_charger = {}
    last_connected = {}
    for t, r in events:                       # connected steps only, in time order then building/charger order
        name, h, charger, states, ids, trips, charger_eff = rows[r]
        ev_id = ids[t]
        if not isinstance(ev_id, str) or ev_id not in evs:
            continue
        moved = last_connected.get(ev_id) == t - 1          # connected on another socket one step before
        last_connected[ev_id] = t
        # As the runtime (simulate_unconnected_ev_soc keeps a vehicle that is still connected at t - 1): a
        # vehicle moved from one socket to another without an hour away makes no trip; its CSV trip row is
        # ignored, as in the simulation (queue artefact reported 2026-12-04, iquitos_v6_trial14 B17 step 24).
        new = not moved and (t == 0 or states[t - 1] != 1 or ids[t - 1] != ev_id)
        _charge_step(out[name], t, h, charger, evs[ev_id].battery, soc, ev_id,
                     max(float(trips[t]), 0.0) if new else None, charger_eff, per_charger, name)
    out['_charger_grid_kwh'] = per_charger
    out['_fleet'] = {name: {'initial_soc': initial[name], 'final_soc': soc[name],
                            'capacity_kwh': float(evs[name].battery.capacity)} for name in evs}
    return out


def _charge_step(out, t, h, charger, battery, soc, ev_id, trip, charger_eff, per_charger=None, building=None) -> None:
    """One connected step of the uncontrolled reference: the trip of a new connection (``trip`` not None), then
    nominal charging as CityLearn's charger and Battery.charge (see :func:`uncontrolled_ev_charging`)."""
    capacity = float(battery.capacity) or 1.0
    if trip is not None:                                       # a new connection: the trip first
        dod = getattr(battery, 'depth_of_discharge', 1.0)
        dod = 1.0 if dod is None or not np.isfinite(dod) else float(np.clip(dod, 0.0, 1.0))
        served = min(trip, max(0.0, soc[ev_id] - (1.0 - dod))*capacity)
        soc[ev_id] -= served/capacity
        out['served_trip_kwh'][t] += served
        out['unserved_trip_kwh'][t] += trip - served
    power = float(charger.max_charging_power or 0.0)
    battery_power = float(battery.nominal_power or power)
    loss = float(getattr(battery, 'loss_coefficient', 0.0) or 0.0)
    stored = max(0.0, soc[ev_id]*capacity*(1.0 - loss))         # Battery.charge starts from energy_init
    out['standby_loss_kwh'][t] += soc[ev_id]*capacity - stored
    command = power*h*charger_eff
    energy = max(0.0, min(command, battery_power*h, capacity - stored))
    root = float(battery.efficiency)**0.5
    new_stored = min(stored + energy*root, capacity)
    delivered = new_stored - stored
    soc[ev_id] = new_stored/capacity
    out['delivered_kwh'][t] += delivered
    grid = delivered/max(root, 1e-9)/max(charger_eff, 1e-9)
    out['grid_kwh'][t] += grid
    if per_charger is not None:                     # D-V6-97: '<building>/<charger id>' -> grid kWh per step
        key = f'{building}/{charger.charger_id}'
        if key not in per_charger:
            per_charger[key] = np.zeros(out['grid_kwh'].size)
        per_charger[key][t] += grid


def uncontrolled_online_ev_charging(env) -> dict:
    """SPEC-016 D-V6-90/D-V6-96: the uncontrolled reference of an online-queue schema runs its OWN queue.

    Same arrivals, plug rule (D-V6-84), FIFO and rest as the environment's queue (citylearn.v3.ev_queue.QueueCore),
    but every connected vehicle, pickups included, charges immediately at the nominal power of its socket (no V2G)
    and releases the socket when full or at its departure; so the reference serves the sessions that the builder's
    fifo_queue rule serves. Returns the dictionary of :func:`uncontrolled_ev_charging` plus ``'_queue'`` (the core).
    """
    from citylearn.v3.ev_queue import FULL_TOLERANCE, REQUIRED_SOC, QueueCore, QueueSession, Socket
    queue = env._online_ev_queue
    tracker = env.episode_tracker
    start, steps = int(tracker.episode_start_time_step), int(tracker.episode_time_steps)
    evs = {ev.name: ev for ev in env.electric_vehicles}
    soc = {name: float(np.clip(getattr(ev.battery, 'initial_soc', 1.0) or 0.0, 0.0, 1.0)) for name, ev in evs.items()}
    initial = dict(soc)
    core = QueueCore([QueueSession(s.building, s.vehicle, s.kind, s.arrival, s.departure, s.trip_kwh)
                      for s in queue.arrivals],
                     [Socket(b.name, kind, i, bi) for i, (b, _, kind, bi) in enumerate(queue.chargers)],
                     params=queue.params, thresholds=queue.thresholds,
                     capacities={n: float(ev.battery.capacity) for n, ev in evs.items()},
                     reserve=queue.reserve, start=start, steps=steps, gap=queue.gap)
    out = {b.name: {k: np.zeros(steps) for k in ('grid_kwh', 'delivered_kwh', 'served_trip_kwh',
                                                 'unserved_trip_kwh', 'standby_loss_kwh')} for b in env.buildings}

    def soc_last(vehicle):
        return soc.get(vehicle, 1.0)

    per_charger = {}

    def full(socket):
        return soc_last(socket.connected.vehicle) >= REQUIRED_SOC - FULL_TOLERANCE

    for t in range(steps):
        if t == 0:
            core.begin(soc_last)
        else:
            core.advance(t, soc_last, full)
        for socket in core.sockets:
            s = socket.connected
            if s is None or s.vehicle not in evs:
                continue
            building, charger = queue.chargers[socket.index][0], queue.chargers[socket.index][1]
            h = float(getattr(building, 'seconds_per_time_step', 3600.0))/3600.0
            _charge_step(out[building.name], t, h, charger, evs[s.vehicle].battery, soc, s.vehicle,
                         s.trip_total_kwh if s.connect == t else None, float(charger.get_efficiency(1.0, True)),
                         per_charger, building.name)
    out['_charger_grid_kwh'] = per_charger
    out['_fleet'] = {name: {'initial_soc': initial[name], 'final_soc': soc[name],
                            'capacity_kwh': float(evs[name].battery.capacity)} for name in evs}
    out['_queue'] = core
    return out


def attach_uncontrolled_ev_charging(env) -> dict:
    """Compute :func:`uncontrolled_ev_charging` for the loaded window of ``env`` and cache each building's grid
    series as ``building._uncontrolled_ev_charging_kwh`` (read by uncontrolled_net_kwh, uncontrolled_net_series and
    the KPI baseline ``net_electricity_consumption_without_storage``). Recomputed when the window changes."""
    core = getattr(env, 'unwrapped', env)
    buildings = list(getattr(core, 'buildings', []) or [])
    tracker = getattr(core, 'episode_tracker', None)
    key = (getattr(tracker, 'episode_start_time_step', None), getattr(tracker, 'episode_end_time_step', None),
           getattr(core, '_online_ev_queue', None) is not None)
    if buildings and getattr(buildings[0], '_uncontrolled_ev_key', None) == key:
        return getattr(core, '_uncontrolled_ev_charging', {})
    if getattr(core, '_online_ev_queue', None) is not None:      # D-V6-90: its own queue, per window
        result = uncontrolled_online_ev_charging(core)
    else:
        result = uncontrolled_ev_charging(buildings, getattr(core, 'electric_vehicles', []))
    for building in buildings:
        building._uncontrolled_ev_charging_kwh = result[building.name]['grid_kwh']
        building._uncontrolled_ev_key = key
    core._uncontrolled_ev_charging = result
    return result


def _ev_reference(building, t: int = None):
    series = getattr(building, '_uncontrolled_ev_charging_kwh', None)
    if series is None:
        return 0.0 if t is not None else None
    if t is None:
        return series
    return float(series[t]) if 0 <= t < len(series) else 0.0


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
    baseline = net - storage + _ev_reference(building, t)     # D-V6-70: unmanaged EV charging
    if isinstance(building, DynamicsBuilding):
        sim = building.energy_simulation
        cooling = float(sim.cooling_demand_without_control[t]) - float(sim.cooling_demand[t])
        heating = float(sim.heating_demand_without_control[t]) - float(sim.heating_demand[t])
        baseline += _input_power(building.cooling_device, cooling, temperature, False)
        # Audit 2026-12-04: the heating difference is met by the heating device, as in uncontrolled_net_series
        # (it used the DHW device whenever the heater was not a heat pump).
        baseline += _input_power(building.heating_device, heating, temperature, True)
    return baseline


def uncontrolled_net_series(building, ev_charging_kwh=None) -> np.ndarray:
    """The loaded split's series of :func:`uncontrolled_net_kwh`, read from the input data before any step.

    SPEC-015 D-M3-25: the v3 reward normalizes each axis by its magnitude in this uncontrolled run, so the series
    must be known when the environment is built. Without storage, charger or partial-load flexibility the baseline is
    the base load plus the device input power that meets the uncontrolled cooling, heating and hot-water demands,
    minus the PV generation (net billing, CityLearn sign convention), plus the unmanaged EV charging (D-V6-70:
    ``ev_charging_kwh`` or the series cached by :func:`attach_uncontrolled_ev_charging`).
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
            - solar
            + _ev_series(building, ev_charging_kwh, np.asarray(sim.non_shiftable_load).size))


def _ev_series(building, ev_charging_kwh, length: int) -> np.ndarray:
    series = ev_charging_kwh if ev_charging_kwh is not None else _ev_reference(building)
    if series is None:
        return np.zeros(length)
    series = np.asarray(series, dtype=float).reshape(-1)
    out = np.zeros(length)
    out[:min(length, series.size)] = series[:length]
    return out
