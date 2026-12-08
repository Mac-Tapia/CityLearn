# Decisions implemented here (governance/decision_traceability.yaml):
#   D-V6-131: the dispatch flow every MADRL learns inside (PV first, BESS at the balance point, V2B, valley grid charge)
"""Dispatch flow of a building in CityLearn v3 (SPEC-016 D-V6-131, owner 2026-12-08).

The owner fixed the only energy flows a building may follow; every MADRL learns how much and when inside them:

1. PV serves the EVs that charge and every controllable load (cooling, heating, DHW, washing machines: every device
   with an action, no exception), then the base load. The surplus charges the BESS from the first hour of PV and the
   rest is exported to the grid without a cap (the site is part of the distributor).
2. The BESS starts discharging at the balance point, when the building's demand exceeds the PV and the public grid
   would have to supply it: first the EVs, then the loads. It shaves the demand peaks. It never exports.
3. The pickup discharges by V2B only: to the building's loads or to the BESS, never to the grid.
4. If the PV is not enough, the BESS charges from the public grid only in the building's valley hours (from its own
   hourly energy profile, schema ``buildings.<b>.dispatch_rule.valley_hours``, in the convention of its ``hour``
   column).

``project`` is a pure function of the powers of one step [kW, grid side, + = consumption]:

    base_kw          every load of the step (base + controllable, with their actions) minus the PV
    ev_charge_kw     total power the EV sockets draw (>= 0)
    ev_discharge_kw  total power the V2B sockets request to give (>= 0)
    bess_kw          the BESS power the action can really move this step (signed, SOC limits applied)
    valley           whether the step is a valley hour of the building

and returns the BESS power and the V2B discharge the flow allows. The building's EV, BESS and load actions are then
rescaled to those powers (citylearn/internal/building_ops.py ``_apply_dispatch_rule``).
"""
from __future__ import annotations

from typing import Iterable, Mapping, Optional, Tuple

RULE = 'pv_first_bess_balance_v2b'
SOURCE = ('owner, 2026-12-08: PV first to the EVs and every controllable load, then the base load, then the BESS, '
          'then the grid without a cap; the BESS discharges from the balance point (EVs first) and shaves peaks, never '
          'exports; the pickup does V2B to the building or the BESS; the BESS charges from the grid only in the '
          "building's valley hours (SPEC-016 D-V6-131)")


def project(base_kw: float, ev_charge_kw: float, ev_discharge_kw: float, bess_kw: float,
            valley: bool) -> Tuple[float, float]:
    """(BESS power, V2B discharge power) the dispatch flow allows in one step."""
    base_kw = float(base_kw)
    ev_charge_kw = max(float(ev_charge_kw), 0.0)
    ev_discharge_kw = max(float(ev_discharge_kw), 0.0)
    bess_kw = float(bess_kw)
    deficit = base_kw + ev_charge_kw          # > 0: the PV does not cover the building and its EVs
    need = max(deficit, 0.0)
    surplus = max(-deficit, 0.0)
    if bess_kw < 0.0:
        # rule 2: discharge only past the balance point and never more than the deficit (no BESS export)
        bess_kw = -min(-bess_kw, need)
        v2b = min(ev_discharge_kw, max(need + bess_kw, 0.0))          # rule 3: V2B covers what the BESS left
        return bess_kw, v2b
    # the V2B serves the deficit first and may then feed the BESS charge (rule 3)
    v2b = min(ev_discharge_kw, need + bess_kw)
    if bess_kw > 0.0 and not valley:
        # rule 1 and 4: outside the valley the BESS charges only with the PV surplus and the V2B energy
        bess_kw = min(bess_kw, surplus + max(v2b - need, 0.0))
        v2b = min(v2b, need + bess_kw)
    return bess_kw, v2b


def valley_flag(rule: Optional[Mapping], hour: Optional[int]) -> bool:
    """Whether ``hour`` (the value of the building's ``hour`` column at the step) is one of its valley hours."""
    if not rule or hour is None:
        return False
    return int(hour) in set(int(h) for h in (rule.get('valley_hours') or ()))


def valley_hours(mean_load_by_hour: Mapping[int, float], *, count: int = 8, excluded: Iterable[int] = ()) -> list:
    """The ``count`` hours of the lowest mean demand of a building's hourly profile, outside ``excluded``.

    ``mean_load_by_hour`` maps each value of the dataset's ``hour`` column (whatever its convention: 0-23 in
    iquitos_v6, 1-24 in other CityLearn datasets) to the building's mean demand in that hour; the result is in the
    same convention, so the environment compares it with the same column. ``count`` = 8 (a third of the day, the
    valley period of three-period tariffs) is a declared design value; ``excluded`` is the peak block."""
    loads = {int(h): float(v) for h, v in dict(mean_load_by_hour).items()}
    if len(loads) != 24:
        raise ValueError('the profile needs the mean demand of the 24 hours of the day')
    excluded = set(int(h) for h in excluded)
    order = sorted((load, hour) for hour, load in loads.items() if hour not in excluded)
    return sorted(hour for _, hour in order[:count])
