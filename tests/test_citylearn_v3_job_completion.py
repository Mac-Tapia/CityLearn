"""Regression tests for KPI-grounded --skip-completed and HAPPO evaluation unwrap."""

from __future__ import annotations

import json
import sys
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
REPO_ROOT = Path(__file__).resolve().parents[2]
HARL_ROOT = REPO_ROOT / "external" / "HARL"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(HARL_ROOT) not in sys.path:
    sys.path.insert(0, str(HARL_ROOT))

from citylearn_v3_training_common import (  # noqa: E402
    DATA_DIR_NAME,
    JOB_LAUNCHER_COMPLETE_MARKER,
    _happo_last_episode_flush_gap_complete,
    attempt_repair_happo_launcher_job,
    job_counts_as_launcher_complete,
    job_meets_launcher_complete_requirements,
    reconcile_stale_job_launcher_marker,
    write_job_launcher_complete_marker,
)
from citylearn.v3.objectives import _unwrap_env  # noqa: E402


def _write_results(run_dir: Path, payload: dict) -> None:
    data = run_dir / DATA_DIR_NAME
    data.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2)
    (data / "results.json").write_text(text, encoding="utf-8")
    (run_dir / "results.json").write_text(text, encoding="utf-8")


def _write_timeseries_steps(run_dir: Path, n_steps: int, episode_time_steps: int = 8760) -> None:
    data = run_dir / DATA_DIR_NAME
    data.mkdir(parents=True, exist_ok=True)
    path = data / "timeseries.csv"
    lines = ["episode,episode_step,global_step,time_step,reward_mean,all_done\n"]
    for gs in range(n_steps):
        ep = gs // episode_time_steps
        ep_step = gs % episode_time_steps
        all_done = "True" if ep_step >= episode_time_steps - 1 else "False"
        lines.append(f"{ep},{ep_step},{gs},1,-0.5,{all_done}\n")
    path.write_text("".join(lines), encoding="utf-8")


def _touch_checkpoint(
    run_dir: Path,
    name: str = "actor.pt",
    *,
    algorithm: str = "matd3",
) -> None:
    algo = algorithm.lower()
    if algo in {"matd3", "maddpg"}:
        ckpt = run_dir / "checkpoints" / "offpolicy_run" / "models" / "policy_0"
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "actor.pt").write_bytes(b"pt")
        return
    if algo == "masac":
        ckpt = run_dir / "checkpoints" / "models"
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "100_rnn_net_params.pkl").write_bytes(b"pkl")
        return
    if algo == "happo":
        ckpt = run_dir / "checkpoints" / "gym" / "run" / "happo" / "models"
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "actor_agent0.pt").write_bytes(b"pt")
        return
    ckpt = run_dir / "checkpoints" / "models"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / name).write_bytes(b"pt")


def _kpi_report() -> dict:
    return {
        "all_values": {"peak_average": 1.0, "electricity_cost_delta": 100.0},
        "project_axis_metrics": {"OE1": 0.5},
        "report_source": {"completed_episode_count": 50},
    }


def test_resume_slice_episodes_field_does_not_block_skip(tmp_path: Path) -> None:
    """Drive: episodes=40 (last resume slice) but timeseries/KPIs show 50 → SKIP."""
    run = tmp_path / "MATD3" / "E1"
    run.mkdir(parents=True)
    _write_results(
        run,
        {
            "algorithm": "MATD3",
            "scenario": "E1",
            "episodes": 40,
            "episodes_recorded": 50,
            "episode_time_steps": 8760,
            "citylearn_v3_report": _kpi_report(),
            "hyperparameters": {"episodes": 50, "target_episodes": 50},
        },
    )
    _write_timeseries_steps(run, 50 * 8760)
    _touch_checkpoint(run, algorithm="matd3")

    assert job_meets_launcher_complete_requirements(run, target_episodes=50)
    assert job_counts_as_launcher_complete(run, target_episodes=50)


def test_happo_salvage_recorded_target_requires_kpi(tmp_path: Path) -> None:
    """A recorded target with missing KPI must remain incomplete (SPEC-004)."""
    run = tmp_path / "HAPPO" / "E1"
    run.mkdir(parents=True)
    _write_results(
        run,
        {
            "algorithm": "HAPPO",
            "scenario": "E1",
            "status": "completed_with_salvage",
            "salvage_reason": "NameError: name 'VecEnvWrapper' is not defined",
            "episodes_recorded": 50,
            "episode_time_steps": 8760,
            "citylearn_v3_report": {"all_values": {}},
            "hyperparameters": {
                "target_episodes": 50,
                "n_rollout_threads": 12,
                "job_resume": {"completed_episodes": 49},
            },
        },
    )
    _write_timeseries_steps(run, 49 * 8760)
    _touch_checkpoint(run, algorithm="happo")

    assert not _happo_last_episode_flush_gap_complete(None, run, target_episodes=50)
    assert not job_meets_launcher_complete_requirements(run, target_episodes=50)
    assert not job_counts_as_launcher_complete(run, target_episodes=50)


def test_happo_salvage_49_partial_final_episode_requires_kpi(tmp_path: Path) -> None:
    """Drive Colab loop: 49 full episodes + partial ep-50 steps, salvage, no KPI audit."""
    run = tmp_path / "HAPPO" / "E1_seed_0"
    run.mkdir(parents=True)
    _write_results(
        run,
        {
            "algorithm": "HAPPO",
            "scenario": "E1",
            "status": "completed_with_salvage",
            "episodes_recorded": 49,
            "episode_time_steps": 8760,
            "citylearn_v3_report": {"all_values": {}},
            "hyperparameters": {
                "target_episodes": 50,
                "n_rollout_threads": 4,
                "run_completed_with_salvage": True,
            },
        },
    )
    _write_timeseries_steps(run, 49 * 8760 + 60)
    _touch_checkpoint(run, algorithm="happo")
    (run / "live_progress.json").write_text(
        json.dumps(
            {
                "episode": 49,
                "episode_step": 60,
                "global_step": 49 * 8760 + 60,
                "completed_episode_count": 49,
                "algorithm": "happo",
            }
        ),
        encoding="utf-8",
    )

    assert not _happo_last_episode_flush_gap_complete(None, run, target_episodes=50)
    assert not attempt_repair_happo_launcher_job(run, target_episodes=50)
    assert not job_counts_as_launcher_complete(run, target_episodes=50)


def test_happo_salvage_mid_training_does_not_skip(tmp_path: Path) -> None:
    run = tmp_path / "HAPPO" / "E1"
    run.mkdir(parents=True)
    _write_results(
        run,
        {
            "algorithm": "HAPPO",
            "scenario": "E1",
            "status": "completed_with_salvage",
            "episodes_recorded": 30,
            "episode_time_steps": 8760,
            "citylearn_v3_report": {"all_values": {}},
            "hyperparameters": {"target_episodes": 50, "n_rollout_threads": 4},
        },
    )
    _write_timeseries_steps(run, 30 * 8760)
    _touch_checkpoint(run, algorithm="happo")

    assert not _happo_last_episode_flush_gap_complete(None, run, target_episodes=50)
    assert not job_meets_launcher_complete_requirements(run, target_episodes=50)
    assert not job_counts_as_launcher_complete(run, target_episodes=50)


def test_full_kpi_job_skips(tmp_path: Path) -> None:
    run = tmp_path / "MATD3" / "E2"
    run.mkdir(parents=True)
    report = _kpi_report()
    report["report_source"] = {"completed_episode_count": 50}
    _write_results(
        run,
        {
            "algorithm": "MATD3",
            "scenario": "E2",
            "episodes": 50,
            "episodes_recorded": 50,
            "episode_time_steps": 8760,
            "citylearn_v3_report": report,
            "hyperparameters": {"episodes": 50, "target_episodes": 50},
        },
    )
    _write_timeseries_steps(run, 50 * 8760)
    _touch_checkpoint(run, algorithm="matd3")

    assert job_meets_launcher_complete_requirements(run, target_episodes=50)
    assert job_counts_as_launcher_complete(run, target_episodes=50)


def test_maac_resume_slice_with_full_timeseries_skips(tmp_path: Path) -> None:
    """Drive MAAC E1/E2: episodes=11 slice, episodes_recorded=50, KPIs present."""
    run = tmp_path / "MAAC" / "E2"
    run.mkdir(parents=True)
    _write_results(
        run,
        {
            "algorithm": "MAAC",
            "scenario": "E2",
            "episodes": 11,
            "episodes_recorded": 50,
            "episode_time_steps": 8760,
            "citylearn_v3_report": _kpi_report(),
            "hyperparameters": {"episodes": 50, "target_episodes": 50},
        },
    )
    _write_timeseries_steps(run, 50 * 8760)
    _touch_checkpoint(run, algorithm="maac", name="checkpoint_episode_11.pt")

    assert job_meets_launcher_complete_requirements(run, target_episodes=50)
    assert job_counts_as_launcher_complete(run, target_episodes=50)


def test_stale_marker_removed_when_kpis_missing(tmp_path: Path) -> None:
    run = tmp_path / "MAAC" / "E3"
    run.mkdir(parents=True)
    _write_results(
        run,
        {
            "algorithm": "MAAC",
            "scenario": "E3",
            "episodes": 11,
            "episodes_recorded": 50,
            "episode_time_steps": 8760,
            "citylearn_v3_report": {"all_values": {}},
            "hyperparameters": {"episodes": 50, "target_episodes": 50},
        },
    )
    _write_timeseries_steps(run, 50 * 8760)
    _touch_checkpoint(run, algorithm="maac", name="checkpoint_episode_50.pt")

    write_job_launcher_complete_marker(
        run,
        algorithm="MAAC",
        scenario="E3",
        target_episodes=50,
        episodes_completed=50,
        source="test_stale",
    )
    marker = run / DATA_DIR_NAME / JOB_LAUNCHER_COMPLETE_MARKER
    assert marker.is_file()

    assert reconcile_stale_job_launcher_marker(run, target_episodes=50)
    assert not marker.is_file()
    assert not job_counts_as_launcher_complete(run, target_episodes=50)


def test_harl_share_vec_env_unwrapped_no_vecenvwrapper_nameerror() -> None:
    from harl.envs.env_wrappers import ShareDummyVecEnv

    class _MiniEnv:
        observation_space = share_observation_space = action_space = None
        n_agents = 1

        def seed(self, _seed):
            return None

        def reset(self):
            return None, None, None

        def step(self, _actions):
            return None, None, None, None, None, None

        def close(self):
            return None

    vec = ShareDummyVecEnv([lambda: _MiniEnv()])
    try:
        assert vec.unwrapped is vec
    finally:
        vec.close()


def test_unwrap_env_avoids_broken_harl_unwrapped() -> None:
    class _Inner:
        def evaluate_v2(self):
            return "ok"

    class _HarLLike:
        env = _Inner()

        @property
        def unwrapped(self):
            raise NameError("name 'VecEnvWrapper' is not defined")

    wrapper = _HarLLike()
    assert _unwrap_env(wrapper) is wrapper.env
    assert _unwrap_env(wrapper).evaluate_v2() == "ok"
