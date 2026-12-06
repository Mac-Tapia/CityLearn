"""CityLearn v3: every battery behaves as its datasheet (SPEC-016 D-V6-114, owner 2026-12-06).

CityLearn v2 draws, for a Battery whose schema declares no curves, a capacity-power curve and a power-efficiency
curve at random around generic values (citylearn/energy_model.py, Battery.capacity_power_curve and
power_efficiency_curve): the available power falls to 0.20-0.30 of the nominal near full charge and the round trip to
0.85-0.90 of the declared efficiency at low power. Those are illustrative curves of no product; a datasheet gives one
round-trip efficiency and one continuous power over the usable state-of-charge window (e.g. PowerPlus LiFe2433P of the
CityLearn catalog: 0.96 and 1.61 kW per unit, depth of discharge 1.0). In v3 a battery without declared curves uses
flat curves at its declared efficiency and nominal power, the convention the EV batteries of the project already
follow (tools/dataset/write_ev_v6.py, P-V6-22). Curves a schema declares are kept as they are, so a dataset with a
measured product curve still uses it. Universal: any CityLearn schema, any building, the three MADRL alike.
"""
from __future__ import annotations

from typing import Iterable, List

CURVE_KEYS = ('power_efficiency_curve', 'capacity_power_curve')


def flat_curves(efficiency: float) -> dict:
    """Datasheet curves of a battery: constant round trip and the full nominal power at every state of charge."""
    efficiency = float(efficiency)
    if not 0.0 < efficiency <= 1.0:
        raise ValueError(f'battery efficiency must be in (0, 1], got {efficiency}')
    return {'power_efficiency_curve': [[0.0, efficiency], [1.0, efficiency]],
            'capacity_power_curve': [[0.0, 1.0], [1.0, 1.0]]}


def _declared(attributes: dict) -> set:
    return {key for key in CURVE_KEYS if (attributes or {}).get(key) is not None}


def apply_datasheet_curves(env) -> List[str]:
    """Give every building battery whose schema declares no curves its datasheet curves; returns the names changed.

    The efficiency is the declared one (schema attribute ``efficiency``); the drawn curves are replaced before the
    first step, so no training seed changes the battery (CityLearn draws them from the env seed).
    """
    schema = getattr(env, 'schema', None) or {}
    declared_buildings = schema.get('buildings', {}) if isinstance(schema, dict) else {}
    changed = []
    for building in getattr(env, 'buildings', []) or []:
        battery = getattr(building, 'electrical_storage', None)
        if battery is None or not float(getattr(battery, 'capacity', 0.0) or 0.0):
            continue
        attributes = ((declared_buildings.get(building.name) or {}).get('electrical_storage') or {}).get('attributes')
        declared = _declared(attributes or {})
        efficiency = (attributes or {}).get('efficiency')
        if efficiency is None:
            continue                                   # no declared efficiency: nothing to anchor a flat curve to
        curves = flat_curves(efficiency)
        for key in CURVE_KEYS:
            if key not in declared:
                setattr(battery, key, curves[key])
        if len(declared) < len(CURVE_KEYS):
            changed.append(building.name)
    return changed


def describe(env) -> Iterable[dict]:
    """The curves every building battery simulates (for audits and the tutorial)."""
    for building in getattr(env, 'buildings', []) or []:
        battery = getattr(building, 'electrical_storage', None)
        if battery is None:
            continue
        yield {'building': building.name,
               'power_efficiency_curve': battery.power_efficiency_curve.T.tolist(),
               'capacity_power_curve': battery.capacity_power_curve.T.tolist()}
