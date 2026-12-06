# Decisions implemented here (governance/decision_traceability.yaml):
#   D-V6-91: waiting EVs and their pending energy per class (queue_count, queue_pending_kwh)
#   D-V6-111: every socket observed (connected, SOC, pending kWh, hours to departure) after the class aggregates
"""Charger observations aggregated per vehicle class (SPEC-016 D-V6-49), for every MADRL of the v3 layer.

With one block of observations per socket, an iquitos_v6 agent observed up to 355 values and, in 2026-11, the
training no longer fitted in memory on an 80 GB GPU. Each socket stays its own action; the
observation keeps every non-charger value of the building and replaces the seven values of each socket by seven per vehicle class of the building:

- ``ev_<class>_occupied_fraction``: sockets with a connected vehicle / sockets of the class;
- ``ev_<class>_soc_mean``: mean SOC of the connected vehicles (0 when none);
- ``ev_<class>_pending_kwh``: energy still to charge, sum of max(0, required SOC - SOC) x battery capacity;
- ``ev_<class>_next_departure_h``: hours to the first departure among the connected (0 when none);
- ``ev_<class>_incoming_fraction``: sockets with an incoming vehicle / sockets of the class;
- ``ev_<class>_queue_count`` (SPEC-016 D-V6-91, owner 2026-12-05): vehicles of the class waiting for a socket in the
  online queue (citylearn.v3.ev_queue, D-V6-90), bounded by the vehicles of the class that use the building;
- ``ev_<class>_queue_pending_kwh`` (D-V6-91): their energy to full on arrival, bounded by that pool x capacity.
  Without an online queue both are 0 (precomputed schedules have no waiting vehicles).

SPEC-016 D-V6-111 (audit 2026-12-05, I3): each socket is its own action, so after the class aggregates the agent also
observes every socket of its building, in the building's charger order (four values each):

- ``ev_socket_<charger_id>_connected``: 1 with a connected vehicle, else 0;
- ``ev_socket_<charger_id>_soc``: SOC of the connected vehicle (index t - 1, D-M3-23), 0 when none;
- ``ev_socket_<charger_id>_pending_kwh``: max(0, required departure SOC - SOC) x battery capacity, bound the class
  capacity;
- ``ev_socket_<charger_id>_departure_h``: hours to departure, bound DEPARTURE_BOUND_H, 0 when none.

Per-charger SOC, required departure SOC, departure time and charger state are CityLearn v2's own EV observations
(Nweye et al. 2025, doi 10.1080/19401493.2024.2418813); one action per EVSE with its SoC and time to departure, zeros
without a vehicle, is EV2Gym's (Orfanoudakis et al. 2025, IEEE T-ITS 26(2), doi 10.1109/TITS.2024.3510945).

The values come from the chargers and vehicles themselves (physical SOC and capacity), not from the possibly
normalized observation vector; with normalized observations they are scaled to [0, 1] by their bounds.
Enabled by schema ``electric_vehicle_observation: class_aggregate`` or when every charger declares
``hardware.vehicle_class`` (written by tools/dataset/write_ev_v6.py).
"""
from __future__ import annotations

from typing import Dict, List, Mapping

import numpy as np
from gymnasium import spaces

FEATURES = ('occupied_fraction', 'soc_mean', 'pending_kwh', 'next_departure_h', 'incoming_fraction',
            'queue_count', 'queue_pending_kwh')     # D-V6-91: the last two, the online queue
SOCKET_FEATURES = ('connected', 'soc', 'pending_kwh', 'departure_h')     # D-V6-111: one block per socket
DEPARTURE_BOUND_H = 24.0


def _unwrapped(env):
    inner = env
    while hasattr(inner, 'env') and not hasattr(inner, 'buildings'):
        inner = inner.env
    return getattr(env, 'unwrapped', inner) if not hasattr(inner, 'buildings') else inner


def enabled(env) -> bool:
    base = _unwrapped(env)
    schema = getattr(base, 'schema', None)
    if not isinstance(schema, dict):
        return False
    if schema.get('electric_vehicle_observation') == 'class_aggregate':
        return True
    chargers = [c for b in (schema.get('buildings') or {}).values() for c in (b.get('chargers') or {}).values()]
    return bool(chargers) and all((c.get('hardware') or {}).get('vehicle_class') for c in chargers)


class ChargerClassAggregator:
    """Per agent: indices of the non-charger observations and the class groups of its sockets."""

    def __init__(self, env, *, normalized: bool):
        self.env = env
        self.base = _unwrapped(env)
        self.normalized = bool(normalized)
        schema_buildings = self.base.schema.get('buildings') or {}
        names = env.observation_names
        self.keep: List[np.ndarray] = []
        self.groups: List[Dict[str, list]] = []
        self.capacity: List[Dict[str, float]] = []
        self.pool: List[Dict[str, int]] = []
        self.sockets: List[List[tuple]] = []     # D-V6-111: (charger, class) in the building's charger order
        queue = getattr(self.base, '_online_ev_queue', None)
        for i, building in enumerate(self.base.buildings):
            row = names[i]
            self.keep.append(np.array([j for j, n in enumerate(row) if 'charger' not in n], dtype=int))
            declared = (schema_buildings.get(building.name) or {}).get('chargers') or {}
            # SPEC-017 (audit 2026-12-04): the class and the capacity come from the charger hardware and the
            # vehicle definitions of the schema, never from the Building_<k>_<class>_ naming of iquitos_v6.
            vehicle_defs = self.base.schema.get('electric_vehicles_def') or {}
            evs = {ev.name: ev for ev in getattr(self.base, 'electric_vehicles', [])}
            groups: Dict[str, list] = {}
            served: Dict[str, set] = {}
            sockets: List[tuple] = []
            for charger in building.electric_vehicle_chargers or []:
                hardware = (declared.get(charger.charger_id) or {}).get('hardware') or {}
                users = {str(v) for v in charger.charger_simulation.electric_vehicle_id
                         if isinstance(v, str) and v.strip() not in ('', 'nan')}
                classes = {(vehicle_defs.get(name) or {}).get('vehicle_class') for name in users} - {None}
                kind = hardware.get('vehicle_class') or (classes.pop() if len(classes) == 1 else 'all')
                groups.setdefault(kind, []).append(charger)
                served.setdefault(kind, set()).update(users)
                sockets.append((charger, kind))
            self.groups.append(groups)
            self.sockets.append(sockets)
            caps = {}
            for kind in groups:
                own = [float(evs[name].battery.capacity) for name in served.get(kind, ()) if name in evs]
                if not own:
                    own = [float(evs[name].battery.capacity) for name, d in vehicle_defs.items()
                           if name in evs and (d or {}).get('vehicle_class') == kind]
                caps[kind] = max(own) if own else max((float(ev.battery.capacity) for ev in evs.values()), default=1.0)
            self.capacity.append(caps)
            # D-V6-91: bound of the waiting vehicles, the class's vehicles of the building (arrivals table), else
            # the class's vehicles of the schema
            pools = {}
            for kind in groups:
                pool = queue.pool(building.name, kind) if queue is not None else 0
                if pool <= 0:
                    pool = sum(1 for d in vehicle_defs.values() if (d or {}).get('vehicle_class') == kind)
                pools[kind] = max(int(pool), 1)
            self.pool.append(pools)

    def names(self, index: int) -> List[str]:
        row = self.env.observation_names[index]
        base = [row[j] for j in self.keep[index]]
        sockets = [f'ev_socket_{charger.charger_id}_{f}' for charger, _ in self.sockets[index] for f in SOCKET_FEATURES]
        return base + [f'ev_{kind}_{f}' for kind in self.groups[index] for f in FEATURES] + sockets

    def space(self, index: int, space: spaces.Box) -> spaces.Box:
        low = list(np.asarray(space.low, dtype=np.float32)[self.keep[index]])
        high = list(np.asarray(space.high, dtype=np.float32)[self.keep[index]])
        for kind, chargers in self.groups[index].items():
            pool = self.pool[index][kind]
            bounds = (1.0, 1.0, len(chargers)*self.capacity[index][kind], DEPARTURE_BOUND_H, 1.0,
                      float(pool), pool*self.capacity[index][kind])
            low += [0.0]*len(FEATURES)
            high += [1.0]*len(FEATURES) if self.normalized else list(bounds)
        # D-V6-111: per socket, connected and SOC in [0, 1], pending up to the class capacity, departure up to 24 h
        for _, kind in self.sockets[index]:
            low += [0.0]*len(SOCKET_FEATURES)
            high += [1.0]*len(SOCKET_FEATURES) if self.normalized \
                else [1.0, 1.0, self.capacity[index][kind], DEPARTURE_BOUND_H]
        return spaces.Box(low=np.array(low, dtype=np.float32), high=np.array(high, dtype=np.float32), dtype=np.float32)

    def _socket(self, charger, t: int):
        """State of one socket at observation step t: None when no vehicle is connected (2 marks an incoming one),
        else (SOC, pending kWh, hours to departure) of its vehicle. Shared by the class aggregates and the per-socket
        observations (D-V6-111), so both read the same values."""
        # SPEC-015 D-M3-23: the observation follows the step, so soc[t] of a connected vehicle is not written yet
        # (it was 0 for every vehicle, in the 4 MADRL); its SOC is the last one simulated, the index CityLearn
        # itself observes (internal/building_ops.py update_ev_charger_observations, max(t - 1, 0)).
        soc_t = max(t - 1, 0)
        sim = charger.charger_simulation
        state = sim.electric_vehicle_charger_state[t] if t < len(sim.electric_vehicle_charger_state) else 3
        ev = getattr(charger, 'connected_electric_vehicle', None)
        if state == 1 and ev is not None:
            soc = float(ev.battery.soc[soc_t]) if soc_t < len(ev.battery.soc) else float(ev.battery.soc[-1])
            required = float(sim.electric_vehicle_required_soc_departure[t])
            return (soc, max(0.0, required - soc)*float(ev.battery.capacity),
                    float(max(sim.electric_vehicle_departure_time[t], 0)))
        return 2 if state == 2 else None

    def _socket_features(self, index: int) -> List[float]:
        """D-V6-111: (connected, SOC, pending kWh, hours to departure) of every socket, zeros without a vehicle."""
        t = self.base.time_step
        values: List[float] = []
        for charger, kind in self.sockets[index]:
            state = self._socket(charger, t)
            if not isinstance(state, tuple):
                values += [0.0]*len(SOCKET_FEATURES)
                continue
            soc, pending, departure = state
            row = [1.0, soc, pending, min(departure, DEPARTURE_BOUND_H)]
            if self.normalized:
                row[2] = pending/max(self.capacity[index][kind], 1e-9)
                row[3] = row[3]/DEPARTURE_BOUND_H
            values += row
        return values

    def _features(self, index: int, kind: str, chargers: list) -> List[float]:
        t = self.base.time_step
        connected, incoming, socs, pending, departures = 0, 0, [], 0.0, []
        for charger in chargers:
            state = self._socket(charger, t)
            if isinstance(state, tuple):
                connected += 1
                socs.append(state[0])
                pending += state[1]
                departures.append(state[2])
            elif state == 2:
                incoming += 1
        n = max(len(chargers), 1)
        queue = getattr(self.base, '_online_ev_queue', None)
        waiting, waiting_kwh = queue.queue_state(self.base.buildings[index].name, kind, t) if queue is not None             else (0, 0.0)
        pool = self.pool[index][kind]
        values = [connected/n, float(np.mean(socs)) if socs else 0.0, pending,
                  min(min(departures), DEPARTURE_BOUND_H) if departures else 0.0, incoming/n,
                  float(min(waiting, pool)), float(min(waiting_kwh, pool*self.capacity[index][kind]))]
        if self.normalized:
            values[2] = values[2]/max(n*self.capacity[index][kind], 1e-9)
            values[3] = values[3]/DEPARTURE_BOUND_H
            values[5] = values[5]/pool
            values[6] = values[6]/max(pool*self.capacity[index][kind], 1e-9)
        return values

    def transform(self, index: int, vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        extra: List[float] = []
        for kind, chargers in self.groups[index].items():
            extra += self._features(index, kind, chargers)
        extra += self._socket_features(index)
        return np.concatenate([vector[self.keep[index]], np.asarray(extra, dtype=np.float32)]).astype(np.float32)


def aggregator_for(env) -> 'ChargerClassAggregator | None':
    if not enabled(env):
        return None
    from citylearn.wrappers import NormalizedObservationWrapper
    normalized, inner = False, env
    while inner is not None:
        if isinstance(inner, NormalizedObservationWrapper):
            normalized = True
            break
        inner = getattr(inner, 'env', None)
    return ChargerClassAggregator(env, normalized=normalized)


def mapping_names(env, aggregator) -> Mapping[int, List[str]]:
    return {i: aggregator.names(i) for i in range(len(aggregator.keep))}
