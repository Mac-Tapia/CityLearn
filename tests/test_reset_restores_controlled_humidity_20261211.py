"""SPEC-015 D-M3-14 (pilot of factura_v27, 2026-12-11): a reset restores the indoor relative humidity the control wrote.

The v3 5R1C model (citylearn/v3/thermal.py ``update_indoor_dry_bulb_temperature``) overwrites the indoor relative
humidity series with the controlled value, as it does the temperature; the core's ``reset_dynamic_variables`` restored
the cooling and heating demand and the temperature, never the humidity. With 8760-step campaign episodes every episode
starts at the same hour, so the reset observation read the humidity the previous episode left (0.129 instead of 0.917
in Building_0 of trial29), and a resumed attempt, built in a new process, saw the CSV value: HAPPO and MATD3 refused the
exact resume ('reset observation of agent 0 differs from the checkpoint') and MAAC, which does not compare it, continued
from another state. A reset must give the same observation whatever the environment simulated before.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parents[1]/"scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import citylearn_v3_training_common as common  # noqa: E402

SCHEMA = ROOT/"data"/"campaigns"/"iquitos_v6_trial29"/"splits"/"train_2023"/"schema.json"
STEPS = 48


def _adapter():
    return common.CityLearnV3BackendAdapter(schema_path=str(SCHEMA), scenario="E1", seed=901,
                                            episode_time_steps=STEPS, algorithm="HAPPO", action_grid=True)


def _rewind_to_first_window(adapter):
    # The next reset opens episode 0 again: the window a full-year episode revisits on every reset.
    adapter._cached_core_env.episode_tracker._EpisodeTracker__episode = -1


@pytest.mark.skipif(not SCHEMA.is_file(), reason="trial29 dataset not built in this checkout")
def test_a_reset_after_a_controlled_episode_gives_the_fresh_observation():
    played, fresh = _adapter(), _adapter()
    try:
        played.reset()
        rng = np.random.default_rng(0)
        for _ in range(STEPS):
            played.step_continuous([rng.uniform(-1.0, 1.0, size=played._act_spaces[a].shape).astype(np.float32)
                                    for a in played.agents])
        changed = [b.name for b in played._cached_core_env.buildings
                   if not np.array_equal(b.energy_simulation.indoor_relative_humidity[:STEPS],
                                         b.energy_simulation.indoor_relative_humidity_without_control[:STEPS])]
        assert changed, "the control did not move the indoor humidity: the test would not see the defect"
        _rewind_to_first_window(played)
        again = played.reset()
        _rewind_to_first_window(fresh)
        first = fresh.reset()
        for agent, x, y in zip(played.agents, again, first):
            names = list(played.env.observation_names(agent))
            differing = [names[k] if k < len(names) else f"pad{k}" for k in np.flatnonzero(np.asarray(x) != np.asarray(y))]
            assert not differing, f"{agent}: the reset observation keeps the last episode in {differing}"
        for played_b, fresh_b in zip(played._cached_core_env.buildings, fresh._cached_core_env.buildings):
            np.testing.assert_array_equal(played_b.energy_simulation.indoor_relative_humidity,
                                          fresh_b.energy_simulation.indoor_relative_humidity, err_msg=played_b.name)
    finally:
        played.close()
        fresh.close()
