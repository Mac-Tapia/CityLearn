"""SPEC-016 D-V6-126 (factura_v26 pilot, 2026-12-08): a departure counts as met with the queue's tolerance.

The online queue releases a vehicle as full when its SOC is within FULL_TOLERANCE of the required one (D-V6-90), so
a vehicle charged to its target leaves 1e-4 to 1e-3 below it (float32 battery SOC). The KPI demanded a deficit of
at most 1e-6, and the factura_v26 pilot reported 0 % success over thousands of departures. The KPI now uses the
same tolerance as the queue.
"""
from types import SimpleNamespace

import numpy as np

from citylearn.internal.kpi import CityLearnKPIService
from citylearn.v3.ev_queue import FULL_TOLERANCE


def _building(final_socs, required=1.0):
    """One charger whose vehicles connect at t and leave before t + 1, with SOC ``final_socs[t]`` at departure."""
    states, socs, evs = [], [], []
    for soc in final_socs:
        states += [1, 0]
        battery = SimpleNamespace(soc=[0.0]*(2*len(final_socs)))
        evs += [None, None]
        evs[-2] = SimpleNamespace(battery=battery)
        battery.soc[len(states) - 2] = soc
    states.append(0)
    sim = SimpleNamespace(electric_vehicle_charger_state=states,
                          electric_vehicle_required_soc_departure=[required]*len(states))
    charger = SimpleNamespace(electricity_consumption=[0.0]*len(states), charger_simulation=sim,
                              past_connected_evs=evs + [None])
    return SimpleNamespace(time_step=len(states) - 2, electric_vehicle_chargers=[charger])


def test_a_vehicle_released_as_full_counts_as_met():
    assert CityLearnKPIService.EV_DEPARTURE_MET_TOLERANCE == FULL_TOLERANCE
    service = CityLearnKPIService.__new__(CityLearnKPIService)
    service.env = SimpleNamespace(ev_departure_within_tolerance=0.05)
    metrics = service._compute_ev_metrics(_building([1.0 - 3e-4, 1.0 - 9e-4, 1.0, 1.0 - 0.054]))
    assert metrics['departures_total'] == 4
    assert metrics['departures_met'] == 3                   # 0.054 below the target is not met
    assert np.isclose(metrics['ev_departure_success_rate'], 0.75)
