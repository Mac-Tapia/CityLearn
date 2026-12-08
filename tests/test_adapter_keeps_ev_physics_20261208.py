"""SPEC-016 D-V6-41, D-V6-97 and SPEC-015 D-M3-61 (total audit 2026-12-08, critical): the training adapter keeps the
EV physics of the environment.

CityLearnV3BackendAdapter installed a "fast" replacement of the runtime's simulate_unconnected_ev_soc in every
training and frozen evaluation: it set the arrival SOC from the CSV column and drifted the SOC of absent vehicles at
random, never calling the endogenous trip (D-V6-41) nor recording the served trip (D-V6-97). The direct CO2 term of
the reward and the carbon_ev_direct KPI of every controller stayed near zero while the no-control reference, built
without the adapter, counted them. The adapter no longer patches the runtime.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parents[1]/"scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import citylearn_v3_training_common as common  # noqa: E402
from citylearn.internal.runtime import CityLearnRuntimeService  # noqa: E402

SCHEMA = ROOT/"data"/"campaigns"/"iquitos_v6_trial27"/"splits"/"train_2023"/"schema.json"


def test_the_adapter_does_not_replace_the_runtime_ev_simulation():
    assert not hasattr(common, "_install_ev_sim_fast_patch")
    if not SCHEMA.is_file():
        import pytest
        pytest.skip("trial27 dataset not built in this checkout")
    adapter = common.CityLearnV3BackendAdapter(schema_path=str(SCHEMA), scenario="E2", seed=901, episode_time_steps=72)
    try:
        core = adapter._core_env()
        runtime = getattr(core, 'unwrapped', core)._runtime_service
        assert "simulate_unconnected_ev_soc" not in vars(runtime)
        assert type(runtime).simulate_unconnected_ev_soc is CityLearnRuntimeService.simulate_unconnected_ev_soc
        adapter.reset()
        for _ in range(71):
            actions = [np.zeros(int(np.prod(adapter.env.action_space(a).shape)), dtype=np.float32)
                       for a in adapter.agents]
            adapter.step_env_units(actions)
        served = [sum(float(np.nansum(series)) for series in
                      (getattr(b, "_ev_served_trip_kwh_by_class", None) or {}).values())
                  for b in adapter._core_env().buildings]
        assert sum(served) > 0.0        # trips after the first step are recorded (D-V6-97)
    finally:
        adapter.close()
