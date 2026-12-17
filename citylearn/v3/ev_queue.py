# Decisions implemented here (governance/decision_traceability.yaml):
#   D-V6-90: online EV charging queue; a moto/mototaxi releases its socket at the required SOC (or its departure)
#   D-V6-91: waiting EVs and their pending energy per building and class (observation of the v3 layer)
#   D-V6-92: service KPIs of the online queue (sessions, served share, wait, energy not delivered, utilization)
#   D-V6-96: a pickup releases its bidirectional socket when full and not discharged by the agent, or at departure
#   D-V6-134: required SOC at departure per class (``departure_soc`` of electric_vehicle_classes; absent: full);
#   a vehicle stays parked only if its next trip leaves it at or above its recommended minimum (1 - depth_of_discharge)
#   Audit 2026-12-05: drop before admit (M-2), arrivals table checked (M-3), utilization without the terminal step
#   (M-1), full up to the degraded capacity (D-4), bidirectional only by a declared discharging power (D-2)
"""Online EV charging queue of the CityLearn v3 layer (SPEC-016 D-V6-90 to D-V6-92, D-V6-96).

The dataset builder (uc3m/application/dataset/ev_queue.py, tools/dataset/write_ev_v6.py) draws the random daily
arrivals (D-V6-86) and writes them, per building, as an exogenous arrivals table (``electric_vehicle_arrivals``:
electric_vehicle_id, vehicle_class, arrival_step, departure_step, trip_kwh). The charger CSVs stay all AWAY: this
module fills each socket's ChargerSimulation rows IN PLACE while the episode runs, so the MADRL decides who is served:

- Plug decision at arrival (D-V6-84, online): a vehicle plugs in if its SOC on arrival is at or below its driver's
  ``plug_in_threshold_soc`` or if the next mean trip of its class would leave less than the reserve
  (``electric_vehicle_plug_reserve_soc``, raised to the vehicle's recommended minimum 1 - depth_of_discharge by
  D-V6-134, so no trip starts that ends below it); otherwise it stays parked and its trip energy adds to the next arrival.
- Queue (D-V6-27, D-V6-90): FIFO by arrival per building and vehicle class; a socket serves only its class. A socket
  rests ``gap`` steps after a release (1 h, so CityLearn's KPI sees the departure, state 1 -> not 1, and the runtime
  deducts the trip of the next connection one step before it); a vehicle is never on two sockets.
- Release (D-V6-90, D-V6-96): at the end of a step in which the connected vehicle reached the required SOC (1.0, as the
  builder, or the class ``departure_soc`` of D-V6-134: the pickup's recommended minimum plus its round trip) and the
  agent did not discharge it (commanded energy >= 0), or at its departure. The agent's charging
  power therefore fixes when a socket frees for the next queued vehicle. A pickup released before its departure stays
  parked without a socket (``released_early``). An arrival that cannot connect before its departure is unserved.

The same :class:`QueueCore` runs the uncontrolled reference (citylearn.v3.baseline, immediate nominal charging).
Steps are episode-relative (0 = episode start); the arrivals table holds absolute steps of the dataset.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

CONNECTED, INCOMING, AWAY = 1, 2, 3
FULL_TOLERANCE = 1e-3       # D-V6-90: SOC within 0.1 % of the required one counts as reached (float32 battery SOC)
REQUIRED_SOC = 1.0          # D-V6-90: required SOC at departure, full, as the builder's fifo_queue
DEFAULT_GAP_STEPS = 1       # D-V6-90: rest of a socket and of a vehicle after a release (D-V6-72)
ARRIVAL_COLUMNS = ('electric_vehicle_id', 'vehicle_class', 'arrival_step', 'departure_step', 'trip_kwh')


def online(schema) -> bool:
    """SPEC-016 D-V6-90: schema ``electric_vehicle_queue: online`` (absent: precomputed charger CSVs, unchanged)."""
    return isinstance(schema, dict) and schema.get('electric_vehicle_queue') == 'online'


@dataclass(frozen=True)
class ClassParams:
    battery_kwh: float
    session_kwh: float
    departure_soc: Optional[float] = None    # D-V6-134: required SOC at departure; None = REQUIRED_SOC (full)


@dataclass
class QueueSession:
    building: str
    vehicle: str
    kind: str
    arrival: int                 # absolute step
    departure: int               # absolute step, exclusive
    trip_kwh: float
    status: str = 'pending'      # pending, parked, waiting, incoming, connected, served, unserved
    soc_in: float = float('nan')
    trip_total_kwh: float = 0.0
    requested_kwh: float = 0.0   # energy to the required SOC at arrival
    wait_from: int = 0           # episode step from which it waits (arrival or episode start)
    connect: Optional[int] = None
    disconnect: Optional[int] = None
    soc_out: float = float('nan')
    shortfall_kwh: float = 0.0
    released_early: bool = False
    socket: Optional['Socket'] = None


@dataclass
class Socket:
    building: str
    kind: str
    index: int                   # global position in OnlineEvQueue.chargers (every building), not per building
    bidirectional: bool = False
    connected: Optional[QueueSession] = None
    incoming: Optional[QueueSession] = None
    free_at: int = 0
    connected_steps: int = 0


class QueueCore:
    """Queue state of one episode window, independent of how the SOC evolves (env or uncontrolled reference)."""

    def __init__(self, sessions: List[QueueSession], sockets: List[Socket], *, params: Mapping[str, ClassParams],
                 thresholds: Mapping[str, Optional[float]], capacities: Mapping[str, float],
                 reserve: float, start: int, steps: int, gap: int = DEFAULT_GAP_STEPS,
                 reachable: Optional[Callable[[str], float]] = None,
                 floors: Optional[Mapping[str, float]] = None):
        self.start, self.steps, self.gap = int(start), int(steps), int(gap)
        self.params, self.thresholds, self.capacities, self.reserve = params, thresholds, capacities, float(reserve)
        # D-V6-134: recommended minimum SOC per vehicle (1 - depth_of_discharge); the plug reserve never below it
        self.floors = dict(floors or {})
        # audit 2026-12-05 (D-4): highest SOC the vehicle can reach now (degraded / nominal capacity); None = 1.0
        self.reachable = reachable
        end = self.start + self.steps
        # sessions of the window only (a stay that began before the episode waits from the episode start)
        self.sessions = sorted((s for s in sessions if s.departure > self.start and s.arrival < end),
                               key=lambda s: (s.arrival, s.vehicle))
        self.sockets = sockets
        self.by_group: Dict[Tuple[str, str], List[Socket]] = {}
        for socket in sockets:
            self.by_group.setdefault((socket.building, socket.kind), []).append(socket)
        self.waiting: Dict[Tuple[str, str], List[QueueSession]] = {}
        self.kind_of: Dict[str, str] = {s.vehicle: s.kind for s in self.sessions}
        self.pending_trip: Dict[str, float] = {}
        self.vehicle_free_at: Dict[str, int] = {}
        self.busy: set = set()
        self._next = 0

    # ---- decisions ----------------------------------------------------------------------------------------
    def required_soc(self, vehicle: str) -> float:
        """D-V6-90: the required SOC of the vehicle's class (D-V6-134 ``departure_soc``; absent: 1.0), capped by the
        SOC the degraded battery can reach (audit 2026-12-05, D-4: Battery.charge stops at degraded_capacity, so a
        worn battery never met 1.0 - FULL_TOLERANCE, held its socket to the departure and counted a false
        shortfall)."""
        params = self.params.get(self.kind_of.get(vehicle, ''))
        target = REQUIRED_SOC if params is None or params.departure_soc is None else float(params.departure_soc)
        if self.reachable is None:
            return target
        return min(target, float(self.reachable(vehicle)))

    def _admit(self, c: int, soc_last: Callable[[str], float]) -> None:
        """Arrivals up to episode step ``c``: the online plug decision (D-V6-84) and the FIFO queue."""
        limit = self.start + c
        while self._next < len(self.sessions) and self.sessions[self._next].arrival <= limit:
            s = self.sessions[self._next]
            self._next += 1
            capacity = float(self.capacities.get(s.vehicle, 0.0)) or 1.0
            total = self.pending_trip.pop(s.vehicle, 0.0) + max(float(s.trip_kwh), 0.0)
            soc_in = float(np.clip(float(soc_last(s.vehicle)) - total/capacity, 0.0, 1.0))
            threshold = self.thresholds.get(s.vehicle)
            params = self.params.get(s.kind)
            if threshold is not None and params is not None:
                reserve = max(self.reserve, float(self.floors.get(s.vehicle, 0.0)))
                next_trip_fits = soc_in - params.session_kwh/capacity >= reserve
                if soc_in > float(threshold) and next_trip_fits:
                    s.status = 'parked'
                    self.pending_trip[s.vehicle] = total
                    continue
            s.status, s.soc_in, s.trip_total_kwh = 'waiting', soc_in, total
            s.requested_kwh = max(0.0, self.required_soc(s.vehicle) - soc_in)*capacity
            s.wait_from = max(s.arrival - self.start, 0)
            self.waiting.setdefault((s.building, s.kind), []).append(s)

    def _drop(self, c: int) -> None:
        """A waiting arrival that cannot connect at ``c`` before its departure is unserved; its trips carry on."""
        limit = self.start + c
        for key, queue in self.waiting.items():
            keep = []
            for s in queue:
                if s.departure <= limit:
                    s.status = 'unserved'
                    self.pending_trip[s.vehicle] = self.pending_trip.get(s.vehicle, 0.0) + s.trip_total_kwh
                else:
                    keep.append(s)
            self.waiting[key] = keep

    def _assign(self, c: int, *, direct: bool) -> None:
        for key, queue in self.waiting.items():
            free = [k for k in self.by_group.get(key, ())
                    if k.connected is None and k.incoming is None and k.free_at <= c]
            if not free or not queue:
                continue
            keep = []
            for s in queue:
                if free and s.vehicle not in self.busy and self.vehicle_free_at.get(s.vehicle, 0) <= c:
                    socket = free.pop(0)
                    s.socket, s.connect = socket, c
                    self.busy.add(s.vehicle)
                    if direct:
                        s.status, socket.connected = 'connected', s
                        socket.connected_steps += 1
                    else:
                        s.status, socket.incoming = 'incoming', s
                else:
                    keep.append(s)
            self.waiting[key] = keep

    def _release(self, socket: Socket, t: int, soc: float) -> None:
        s = socket.connected
        capacity = float(self.capacities.get(s.vehicle, 0.0)) or 1.0
        s.status, s.disconnect, s.soc_out = 'served', t, float(soc)
        s.released_early = self.start + t < s.departure
        deficit = self.required_soc(s.vehicle) - float(soc)
        s.shortfall_kwh = deficit*capacity if deficit > FULL_TOLERANCE else 0.0
        socket.connected = None
        socket.free_at = t + self.gap
        self.vehicle_free_at[s.vehicle] = t + self.gap
        self.busy.discard(s.vehicle)

    def begin(self, soc_last: Callable[[str], float]) -> None:
        """Episode step 0: connections at the first step (no incoming row before it), then the look-ahead to 1."""
        self._drop(0)
        self._admit(0, soc_last)
        self._assign(0, direct=True)
        self._lookahead(0, soc_last)

    def advance(self, t: int, soc_last: Callable[[str], float], may_release: Callable[[Socket], bool]) -> None:
        """Episode step ``t`` >= 1: release (D-V6-90/96), promote the incoming connections, look ahead to t + 1."""
        for socket in self.sockets:
            s = socket.connected
            if s is None:
                continue
            if self.start + t >= s.departure or may_release(socket):
                self._release(socket, t, soc_last(s.vehicle))
            else:
                socket.connected_steps += 1
        for socket in self.sockets:
            if socket.incoming is not None and socket.incoming.connect == t:
                socket.connected, socket.incoming = socket.incoming, None
                socket.connected.status = 'connected'
                socket.connected_steps += 1
        self._lookahead(t, soc_last)

    def _lookahead(self, t: int, soc_last) -> None:
        if t + 1 < self.steps:
            # audit 2026-12-05 (M-2): drop first, so the trip of a stay that leaves unserved at t + 1 joins the
            # pending trip before the same vehicle's arrival at t + 1 is admitted (it went to the arrival after)
            self._drop(t + 1)
            self._admit(t + 1, soc_last)
            self._assign(t + 1, direct=False)

    # ---- observation (D-V6-91) and records (D-V6-92) ------------------------------------------------------
    def queue_state(self, building: str, kind: str, t: int) -> Tuple[int, float]:
        """Waiting arrivals (arrived at or before ``t``, not connected) and their energy to the required SOC [kWh]."""
        limit = self.start + t
        waiting = [s for s in self.waiting.get((building, kind), ()) if s.arrival <= limit]
        incoming = [k.incoming for k in self.by_group.get((building, kind), ())
                    if k.incoming is not None and k.incoming.arrival <= limit]
        sessions = waiting + incoming
        return len(sessions), float(sum(s.requested_kwh for s in sessions))

    def next_trip_kwh(self, vehicle: str, t: int) -> float:
        """Energy of the vehicle's next arrival after episode step ``t`` plus its trips not yet deducted."""
        limit = self.start + t
        pending = self.pending_trip.get(vehicle, 0.0)
        for s in self.sessions:
            if s.vehicle == vehicle and s.arrival > limit:
                return pending + max(float(s.trip_kwh), 0.0)
        return pending


def read_arrivals(path: str, building: str) -> List[QueueSession]:
    import pandas as pd
    frame = pd.read_csv(path)
    missing = [c for c in ARRIVAL_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f'{path}: arrivals table lacks {missing} (SPEC-016 D-V6-90)')
    return [QueueSession(building, str(r.electric_vehicle_id), str(r.vehicle_class), int(r.arrival_step),
                         int(r.departure_step), float(r.trip_kwh)) for r in frame.itertuples(index=False)]


def vehicle_floors(defs: Mapping) -> Dict[str, float]:
    """D-V6-134: recommended minimum SOC of each vehicle, 1 - its battery depth_of_discharge (absent: 0)."""
    floors = {}
    for name, d in (defs or {}).items():
        dod = (((d or {}).get('battery') or {}).get('attributes') or {}).get('depth_of_discharge')
        floors[name] = 0.0 if dod is None else float(np.clip(1.0 - float(dod), 0.0, 1.0))
    return floors


def class_params(schema) -> Dict[str, ClassParams]:
    def departure(v):
        value = v.get('departure_soc')
        if value is None:
            return None
        value = float(value)
        if not 0.0 < value <= 1.0:
            raise ValueError(f'electric_vehicle_classes departure_soc {value} outside (0, 1] (SPEC-016 D-V6-134)')
        return value
    return {str(k): ClassParams(float(v['battery_kwh']), float(v['session_kwh']), departure(v))
            for k, v in (schema.get('electric_vehicle_classes') or {}).items()}


def _charger_kind(schema_building: Mapping, charger, vehicle_defs: Mapping) -> str:
    hardware = ((schema_building.get('chargers') or {}).get(charger.charger_id) or {}).get('hardware') or {}
    kind = hardware.get('vehicle_class')
    if not kind:
        raise ValueError(f'charger {charger.charger_id}: an online queue needs hardware.vehicle_class (D-V6-90)')
    return str(kind)


def _bidirectional(schema_building: Mapping, charger) -> bool:
    """Audit 2026-12-05 (D-2): a socket is bidirectional only when the schema declares a positive
    ``attributes.max_discharging_power`` for it. CityLearn's Charger setter turns a missing value into 50 kW (upstream
    default, kept unchanged), which made every undeclared socket count as bidirectional in the utilization KPIs."""
    declared = ((schema_building.get('chargers') or {}).get(charger.charger_id) or {}).get('attributes') or {}
    value = declared.get('max_discharging_power')
    return value is not None and float(value) > 0.0


def _check_arrivals(building: str, table, rows: List[QueueSession], kinds: set, known: set,
                    defs: Mapping) -> None:
    """Audit 2026-12-05 (M-3): the arrivals table must match the schema, or its sessions are silently lost (a class
    without sockets waits until departure; an unknown vehicle keeps SOC 1.0) or misassigned (a class that is not the
    vehicle's own)."""
    for kind in sorted({s.kind for s in rows} - kinds):
        raise ValueError(f'{building} ({table}): sessions of class {kind!r} but no socket of that class in the '
                         f'building (SPEC-016 D-V6-90)')
    for vehicle in sorted({s.vehicle for s in rows} - known):
        raise ValueError(f'{building} ({table}): {vehicle!r} is not an electric vehicle of the schema '
                         f'(electric_vehicles_def, SPEC-016 D-V6-90)')
    for s in rows:
        own = (defs.get(s.vehicle) or {}).get('vehicle_class')
        if own is not None and str(own) != s.kind:
            raise ValueError(f'{building} ({table}): {s.vehicle!r} arrives as {s.kind!r} but its vehicle_class is '
                             f'{own!r} (SPEC-016 D-V6-90)')


class OnlineEvQueue:
    """Adapter between :class:`QueueCore` and the environment: reads the arrivals tables once, rebuilds the core at
    every reset and writes the socket rows of the episode window in place (D-V6-90, D-V6-93 window)."""

    def __init__(self, env):
        schema = env.schema
        if schema.get('electric_vehicle_arrival_soc') != 'endogenous':
            raise ValueError('electric_vehicle_queue: online needs electric_vehicle_arrival_soc: endogenous (D-V6-41/90)')
        root = schema.get('root_directory') or ''
        self.params = class_params(schema)
        self.reserve = float(schema.get('electric_vehicle_plug_reserve_soc', 0.0) or 0.0)
        self.gap = int(schema.get('electric_vehicle_queue_rest_steps', DEFAULT_GAP_STEPS))
        defs = schema.get('electric_vehicles_def') or {}
        self.thresholds = {name: (None if d.get('plug_in_threshold_soc') is None else float(d['plug_in_threshold_soc']))
                           for name, d in defs.items()}
        self.floors = vehicle_floors(defs)
        self.arrivals: List[QueueSession] = []
        self.vehicles: Dict[str, set] = {}
        self.chargers: List[Tuple[object, object, str, bool]] = []      # (building, charger, class, bidirectional)
        known = {ev.name for ev in getattr(env, 'electric_vehicles', None) or []}
        for building in env.buildings:
            declared = (schema.get('buildings') or {}).get(building.name) or {}
            table = declared.get('electric_vehicle_arrivals')
            rows = read_arrivals(os.path.join(root, table), building.name) if table else []
            self.arrivals += rows
            self.vehicles[building.name] = {s.vehicle for s in rows}
            kinds = set()
            for charger in building.electric_vehicle_chargers or []:
                kind = _charger_kind(declared, charger, defs)
                kinds.add(kind)
                self.chargers.append((building, charger, kind, _bidirectional(declared, charger)))
            _check_arrivals(building.name, table, rows, kinds, known, defs)
            building._online_ev_queue = self       # read by building_ops._next_trip_kwh (D-V6-90)
        self.core: Optional[QueueCore] = None

    # ---- episode --------------------------------------------------------------------------------------------
    def _soc_last(self, env, t: int):
        evs = {ev.name: ev for ev in env.electric_vehicles}

        def soc(vehicle: str) -> float:
            ev = evs.get(vehicle)
            if ev is None:
                return 1.0
            series = ev.battery.soc
            return float(np.clip(series[max(t - 1, 0)], 0.0, 1.0))
        return soc

    def reset(self, env) -> None:
        tracker = env.episode_tracker
        start, steps = int(tracker.episode_start_time_step), int(tracker.episode_time_steps)
        capacities = {ev.name: float(ev.battery.capacity) for ev in env.electric_vehicles}
        sessions = [QueueSession(s.building, s.vehicle, s.kind, s.arrival, s.departure, s.trip_kwh)
                    for s in self.arrivals]
        sockets = [Socket(b.name, kind, i, bidirectional) for i, (b, _, kind, bidirectional) in enumerate(self.chargers)]
        for _, charger, _, _ in self.chargers:
            _clear(charger.charger_simulation, steps)
        batteries = {ev.name: ev.battery for ev in env.electric_vehicles}

        def reachable(vehicle: str) -> float:     # audit 2026-12-05 (D-4): degraded / nominal capacity, now
            battery = batteries.get(vehicle)
            capacity = float(getattr(battery, 'capacity', 0.0) or 0.0)
            degraded = getattr(battery, 'degraded_capacity', None)
            return 1.0 if degraded is None or capacity <= 0.0 else float(degraded)/capacity

        self.core = QueueCore(sessions, sockets, params=self.params, thresholds=self.thresholds,
                              capacities=capacities, reserve=self.reserve, start=start, steps=steps, gap=self.gap,
                              reachable=reachable, floors=self.floors)
        self.core.begin(self._soc_last(env, 0))
        self._write(0)

    def advance(self, env) -> None:
        t = int(env.time_step)
        if self.core is None or t <= 0 or t >= self.core.steps:
            return
        soc_last = self._soc_last(env, t)
        chargers = [c for _, c, _, _ in self.chargers]

        def may_release(socket: Socket) -> bool:
            # D-V6-90/D-V6-96: full and the agent did not discharge at the last step (action >= 0)
            s = socket.connected
            if soc_last(s.vehicle) < self.core.required_soc(s.vehicle) - FULL_TOLERANCE:
                return False
            commanded = chargers[socket.index].past_charging_action_values_kwh
            return float(commanded[t - 1]) >= 0.0 if 0 <= t - 1 < len(commanded) else True

        self.core.advance(t, soc_last, may_release)
        self._write(t)

    def _write(self, t: int) -> None:
        start = self.core.start
        for socket in self.core.sockets:
            sim = self.chargers[socket.index][1].charger_simulation
            s = socket.connected
            if s is not None:
                _row(sim, t, CONNECTED, s, departure=s.departure - 1 - (start + t),
                     required=self.core.required_soc(s.vehicle))
                if s.connect == t:
                    sim.electric_vehicle_trip_kwh[t] = s.trip_total_kwh
            n = socket.incoming
            if n is not None and n.connect == t + 1 and t + 1 < self.core.steps:
                if s is None:
                    _row(sim, t, INCOMING, n, eta=0)
                _row(sim, t + 1, CONNECTED, n, departure=n.departure - 1 - (start + t + 1),
                     required=self.core.required_soc(n.vehicle))
                sim.electric_vehicle_trip_kwh[t + 1] = n.trip_total_kwh

    # ---- consumers ----------------------------------------------------------------------------------------
    def queue_state(self, building: str, kind: str, t: int) -> Tuple[int, float]:
        return (0, 0.0) if self.core is None else self.core.queue_state(building, kind, t)

    def waiting_for(self, building: str, charger_id: str, t: int) -> bool:
        """Whether a vehicle of the class of ``charger_id`` waits for a socket of the building (D-V6-140)."""
        kind = next((k for b, c, k, _ in self.chargers if b.name == building and c.charger_id == charger_id), None)
        return kind is not None and self.queue_state(building, kind, t)[0] > 0

    def pool(self, building: str, kind: str) -> int:
        return len({s.vehicle for s in self.arrivals if s.building == building and s.kind == kind})

    def next_trip_kwh(self, vehicle: str, t: int) -> float:
        return 0.0 if self.core is None else self.core.next_trip_kwh(vehicle, t)


def _clear(sim, steps: int) -> None:
    """Every row of the episode window AWAY (the CSV default), dropping the previous episode's online writes."""
    if getattr(sim, 'electric_vehicle_trip_kwh', None) is None:
        sim.electric_vehicle_trip_kwh = np.zeros(len(object.__getattribute__(sim, '_electric_vehicle_charger_state')))
    sim.electric_vehicle_charger_state[:] = AWAY
    sim.electric_vehicle_id[:] = 'NONE'
    sim.electric_vehicle_departure_time[:] = -1
    sim.electric_vehicle_required_soc_departure[:] = -0.1
    sim.electric_vehicle_estimated_arrival_time[:] = -1
    sim.electric_vehicle_estimated_soc_arrival[:] = -0.1
    sim.electric_vehicle_trip_kwh[:] = 0.0


def _row(sim, t: int, state: int, s: QueueSession, *, departure: int = -1, eta: int = -1,
         required: float = REQUIRED_SOC) -> None:
    sim.electric_vehicle_charger_state[t] = state
    sim.electric_vehicle_id[t] = s.vehicle
    sim.electric_vehicle_estimated_soc_arrival[t] = s.soc_in
    if state == CONNECTED:
        sim.electric_vehicle_departure_time[t] = max(int(departure), 0)
        sim.electric_vehicle_required_soc_departure[t] = required     # D-V6-134: the class required SOC
        sim.electric_vehicle_estimated_arrival_time[t] = -1
    else:
        sim.electric_vehicle_estimated_arrival_time[t] = int(eta)


def queue_for(env) -> Optional[OnlineEvQueue]:
    core = getattr(env, 'unwrapped', env)
    while not hasattr(core, 'buildings') and hasattr(core, 'env'):
        core = core.env
    return getattr(core, '_online_ev_queue', None)


# ---- KPIs (D-V6-92) -----------------------------------------------------------------------------------------
SERVICE_KPIS = ('ev_sessions_arrived_count', 'ev_sessions_served_count', 'ev_sessions_unserved_count',
                'ev_served_ratio', 'ev_wait_hours_mean', 'ev_energy_not_delivered_kwh',
                'ev_charger_utilization_ratio')


def service_metrics(core: QueueCore, t_final: int, *, hours: float = 1.0,
                    building: Optional[str] = None, kind: Optional[str] = None,
                    bidirectional: Optional[bool] = None) -> Dict[str, Optional[float]]:
    """D-V6-92: service of the online queue up to episode step ``t_final`` for a building/class (None = all).

    arrived: arrivals that asked to charge (parked ones excluded, D-V6-84); served: connected at least once;
    unserved: left without a socket; served_ratio = served / (served + unserved) (arrivals still waiting at
    ``t_final`` are censored); wait: mean hours from arrival (or episode start) to connection of the served;
    energy not delivered: energy to full asked by the unserved plus the shortfall of the released below the required
    SOC; utilization: connected socket-steps / (sockets x (t_final + 1)), optionally only uni- or bidirectional ones.
    ``t_final`` is capped at the last row of the window (steps - 1): CityLearn ends an episode with time_step = steps,
    which counted one socket-step more than the window has (audit 2026-12-05, M-1).
    """
    t_final = min(int(t_final), core.steps - 1)
    limit = core.start + t_final
    sessions = [s for s in core.sessions if (building is None or s.building == building)
                and (kind is None or s.kind == kind) and s.arrival <= limit
                and s.status not in ('pending', 'parked')]
    served = [s for s in sessions if s.connect is not None and s.connect <= t_final]
    unserved = [s for s in sessions if s.status == 'unserved']
    resolved = len(served) + len(unserved)
    not_delivered = sum(s.requested_kwh for s in unserved) + sum(
        s.shortfall_kwh for s in served if s.disconnect is not None and s.disconnect <= t_final)
    sockets = [k for k in core.sockets if (building is None or k.building == building)
               and (kind is None or k.kind == kind) and (bidirectional is None or k.bidirectional == bidirectional)]
    steps = max(int(t_final) + 1, 1)
    utilization = None if not sockets else min(sum(k.connected_steps for k in sockets), len(sockets)*steps) \
        / float(len(sockets)*steps)
    return {
        'ev_sessions_arrived_count': float(len(sessions)),
        'ev_sessions_served_count': float(len(served)),
        'ev_sessions_unserved_count': float(len(unserved)),
        'ev_served_ratio': None if resolved == 0 else len(served)/resolved,
        'ev_wait_hours_mean': None if not served else float(np.mean([(s.connect - s.wait_from)*hours for s in served])),
        'ev_energy_not_delivered_kwh': float(not_delivered),
        'ev_charger_utilization_ratio': utilization,
    }
