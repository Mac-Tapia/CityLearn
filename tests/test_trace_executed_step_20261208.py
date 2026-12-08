"""SPEC-015 D-M3-57 (pilot of factura_v26, 2026-12-08): the trace and the timeseries record the hour just simulated.

CityLearn advances ``env.time_step`` at the end of ``step()`` (runtime.next_time_step), so reading the building
series at ``env.time_step`` after the step read the next hour, not yet simulated: in the factura_v26 pilot the
trace held grid import, EV charge and SOC at 0 in every step but the last. The recorder now reads the executed
hour, ``env.time_step - 1``, and labels the row with it.
"""
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from citylearn_v3_training_common import CityLearnV3BackendAdapter  # noqa: E402

SCHEMA = Path(__file__).resolve().parents[1]/"data"/"datasets"/"baeda_3dem"/"schema.json"


def test_trace_and_timeseries_hold_the_hour_just_simulated(tmp_path):
    adapter = CityLearnV3BackendAdapter(schema_path=str(SCHEMA), scenario="E1", seed=0, episode_time_steps=6,
                                        live_progress_path=str(tmp_path/"live_progress.json"),
                                        trace_record_interval=1)
    try:
        adapter.reset()
        steps = 5
        for _ in range(steps):
            actions = [np.zeros(int(np.prod(adapter.env.action_space(agent).shape)), dtype=np.float32)
                       for agent in adapter.agents]
            adapter.step_env_units(actions)
        env = adapter._core_env()
        trace = [row for row in adapter.flushed_trace_rows()]
        timeseries = list(adapter.timeseries_records)
        assert len(timeseries) == steps and len(trace) == steps*len(adapter.agents)
        nonzero = 0
        for t in range(steps):
            row = timeseries[t]
            assert row["episode_step"] == t and row["time_step"] == t
            district = sum(float(b.net_electricity_consumption[t]) for b in env.buildings)
            assert np.isclose(row["district_net_electricity_consumption"], district)
            for agent_index, building in enumerate(env.buildings):
                cell = next(r for r in trace if int(r["episode_step"]) == t and int(r["agent_index"]) == agent_index)
                net = float(building.net_electricity_consumption[t])
                assert int(cell["time_step"]) == t
                assert np.isclose(float(cell["net_electricity_consumption_kwh"]), net)
                assert np.isclose(float(cell["grid_import_kwh"]), max(net, 0.0))
                nonzero += abs(net) > 1e-9
        assert nonzero > 0          # the check is not vacuous: the simulated hours carry energy
    finally:
        adapter.close()
