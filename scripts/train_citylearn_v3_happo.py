"""Train HAPPO on CityLearn v3 using the official HARL backend."""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import torch

from checkpoint_state import restore_owner_training_state, wrap_save_with_training_state
from episode_resume import EpisodeResumeError
from happo_exact_resume import (
    install_episode_checkpoints,
    install_exact_resume,
    interval_notes,
    load_checkpoint as load_happo_checkpoint,
    preserved_progress_log,
    restore_progress_log,
    run_fingerprint,
)
from citylearn_v3_training_common import (
    CityLearnHARLEnv,
    FiniteTensorBoardWriter,
    add_common_citylearn_args,
    add_external_path,
    citylearn_v3_training_report,
    clamp_happo_n_rollout_threads,
    configure_torch_runtime,
    ensure_project_paths,
    ensure_artifact_layout,
    harl_optimizer_specs,
    install_harl_finite_optimizer_step_guard,
    resolve_output_dir,
    discover_job_resume_plan,
    write_job_resume_manifest,
    start_live_progress_heartbeat,
    stop_live_progress_heartbeat,
    write_minimal_results_json,
    write_training_artifacts,
    write_training_summary,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_citylearn_args(parser)
    parser.add_argument("--episodes", default=None, type=int, help="Number of rollout episodes to train.")
    parser.add_argument("--num-env-steps", default=8, type=int)
    parser.add_argument("--hidden-size", default=256, type=int)
    parser.add_argument("--torch-threads", default=1, type=int)
    parser.add_argument("--live-heartbeat-seconds", default=30, type=int)
    parser.add_argument("--n-rollout-threads", default=1, type=int)
    parser.add_argument(
        "--num-mini-batch",
        default=0,
        type=int,
        help="PPO minibatches para actor y critic. 0=auto: mantiene el minibatch de GPU "
        "~constante al subir n_rollout_threads (mas RAM de sistema, misma VRAM).",
    )
    parser.add_argument(
        "--gpu-rollout-ref",
        default=8,
        type=int,
        help="Rollouts de referencia por minibatch GPU para el modo auto de --num-mini-batch.",
    )
    parser.add_argument("--ppo-epoch", default=5, type=int,
                        help="PPO actor epochs per update. Higher = more GPU work + sample efficiency.")
    parser.add_argument("--critic-epoch", default=5, type=int,
                        help="Critic epochs per update. Higher = more GPU work + sample efficiency.")
    parser.add_argument("--log-interval", default=1, type=int)
    parser.add_argument("--eval-interval", default=1, type=int)
    parser.add_argument("--actor-lr", default=5.0e-4, type=float,
                        help="Author default, external/HARL/harl/configs/algos_cfgs/happo.yaml model.lr.")
    parser.add_argument("--critic-lr", default=5.0e-4, type=float)
    parser.add_argument("--max-grad-norm", default=10.0, type=float,
                        help="Author default, happo.yaml algo.max_grad_norm.")
    parser.add_argument("--gamma", default=0.9999, type=float,
                        help="Discount factor. Use 0.9999 for year-long (8760-step) episodes.")
    parser.add_argument("--use-recurrent-policy", action="store_true",
                        help="Enable GRU recurrent policy in HARL for temporal sequence learning.")
    parser.add_argument("--action-aggregation", default="prod", choices=("mean", "prod"),
                        help="Author default prod (happo.yaml algo.action_aggregation): joint PPO ratio.")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--exp-name", default="citylearn_v3_happo")
    parser.add_argument(
        "--lightweight-resume-preload",
        action="store_true",
        help="Salvage KPI tail: skip streaming 49x8760 CSV rows from Drive; advance counters only.",
    )
    parser.add_argument(
        "--resume-exact",
        dest="resume_exact",
        action="store_true",
        help="SPEC-015 D-M3-14: continue an interrupted attempt from its verified episode checkpoint "
        "(<output-dir>/resume/manifest.json) with the exact state it had; fails closed without one.",
    )
    return parser.parse_args()


def apply_real_action_masks(runner, action_map, agents):
    """Give every HAPPO actor the mask of its real equipment; returns the real count per agent."""
    actors = list(getattr(runner, "actor", []) or [])
    if len(actors) != len(agents):
        raise ValueError(f"HAPPO has {len(actors)} actors for {len(agents)} agents")
    counts = {}
    for actor, agent in zip(actors, agents):
        mask = [0.0 if output["inert"] else 1.0 for output in action_map[agent]]
        if not any(mask):
            raise ValueError(f"{agent}: no real action dimension")
        actor.set_real_action_mask(mask)
        counts[agent] = int(sum(mask))
    return counts


def main() -> int:
    args = parse_args()
    ensure_project_paths()
    add_external_path("HARL")

    from harl.envs.env_wrappers import ShareDummyVecEnv, ShareSubprocVecEnv
    import harl.runners.on_policy_base_runner as base_runner
    from harl.runners import RUNNER_REGISTRY
    from harl.utils.configs_tools import get_defaults_yaml_args

    output_dir = resolve_output_dir(args.output_dir, "happo", args.scenario, args.seed)
    artifact_dirs = ensure_artifact_layout(output_dir)
    training_output_root = (
        output_dir.parent.parent
        if output_dir.parent.name.lower() in {"happo", "masac", "matd3", "maac", "maddpg"}
        else output_dir.parent
    )
    rollout_threads = max(1, int(args.n_rollout_threads))
    rollout_threads = clamp_happo_n_rollout_threads(rollout_threads)
    # Mantener acotado el minibatch de GPU al escalar rollouts: mas workers agrandan el
    # buffer numpy (RAM de sistema) pero num_mini_batch divide el batch -> VRAM por update
    # ~constante. mini_batch_size = n_rollout_threads * episode_length / num_mini_batch.
    import math as _math

    gpu_rollout_ref = max(1, int(getattr(args, "gpu_rollout_ref", 8) or 8))
    if int(getattr(args, "num_mini_batch", 0) or 0) > 0:
        num_mini_batch = int(args.num_mini_batch)
    else:
        num_mini_batch = max(1, _math.ceil(rollout_threads / gpu_rollout_ref))
    if bool(getattr(args, "use_recurrent_policy", False)):
        # A recurrent minibatch is a set of whole rollout chunks; an MLP minibatch is a set of samples.
        num_mini_batch = min(num_mini_batch, rollout_threads)
    # SPEC-015 D-M3-24 (owner 2026-12-03): with one 8760-step rollout and 1 minibatch HAPPO took 5 gradient steps
    # per simulated year; an explicit --num-mini-batch splits the rollout's samples (PPO, Schulman et al. 2017).
    configured_num_env_steps = max(
        args.num_env_steps,
        args.episode_time_steps,
        (args.episodes or 0) * args.episode_time_steps * rollout_threads,
    )
    configured_episodes = max(1, configured_num_env_steps // max(args.episode_time_steps, 1) // rollout_threads)

    # SPEC-015 D-M3-14: the exact checkpoint is verified before anything is built (fails closed), and the
    # legacy heuristic resume never runs together with --no-resume or --resume-exact.
    resume_exact = bool(getattr(args, "resume_exact", False))
    exact_checkpoint = load_happo_checkpoint(output_dir, args) if resume_exact else None
    exact_offset = int(exact_checkpoint["episode"]) if exact_checkpoint is not None else 0
    exact_fingerprint = run_fingerprint(args)
    resume_plan = discover_job_resume_plan(
        output_dir,
        algorithm="happo",
        target_episodes=configured_episodes,
        episode_time_steps=args.episode_time_steps,
        rollout_threads=rollout_threads,
        allow_resume=bool(getattr(args, "resume", True)) and not resume_exact,
        output_root=training_output_root,
    )
    if resume_plan.get("active"):
        configured_episodes = int(resume_plan["remaining_episodes"])
        configured_num_env_steps = int(resume_plan["remaining_num_env_steps"])
        print(
            f"[happo] RESUME ep {resume_plan['completed_episodes']}/{resume_plan['target_episodes']} "
            f"-> {configured_episodes} remaining",
            flush=True,
        )
    write_job_resume_manifest(output_dir, resume_plan)
    # The runner trains only the episodes the exact checkpoint still lacks; every artifact keeps
    # describing the whole attempt (configured_episodes stays the target).
    runner_num_env_steps = configured_num_env_steps
    if exact_checkpoint is not None:
        if rollout_threads != 1:
            raise EpisodeResumeError("exact HAPPO resume needs --n-rollout-threads 1")
        if int(exact_checkpoint["counters"]["target_episodes"]) != configured_episodes:
            raise EpisodeResumeError(
                f"checkpoint target {exact_checkpoint['counters']['target_episodes']} != {configured_episodes}"
            )
        runner_num_env_steps = (configured_episodes - exact_offset) * args.episode_time_steps
        print(
            f"[happo] EXACT RESUME ep {exact_offset}/{configured_episodes} "
            f"-> {configured_episodes - exact_offset} remaining",
            flush=True,
        )

    # Resume offset for the live-progress/CSV adapter. HAPPO runs envs in SubprocVecEnv
    # worker processes, so the offset MUST be injected via the constructor (it runs in
    # the worker) — not after runner creation (that object lives in the main process).
    happo_resume_completed = (
        int(resume_plan["completed_episodes"]) if resume_plan.get("active") else exact_offset
    )
    from citylearn_v3_training_common import happo_salvage_kpi_tail_job

    happo_lightweight_preload = bool(getattr(args, "lightweight_resume_preload", False))
    if not happo_lightweight_preload and resume_plan.get("active"):
        happo_lightweight_preload = happo_salvage_kpi_tail_job(
            output_dir,
            target_episodes=int(resume_plan.get("target_episodes") or args.episodes or 50),
            episode_time_steps=int(args.episode_time_steps),
            rollout_threads=rollout_threads,
            output_root=training_output_root,
        )
    if happo_lightweight_preload:
        print(
            "[happo] lightweight resume preload (salvage KPI tail) — skip Drive CSV rewrite",
            flush=True,
        )

    def make_citylearn_train_env(env_name, seed, n_threads, env_args):
        def make_env(rank):
            def init_env():
                _rank_offset = happo_resume_completed if rank == 0 else 0
                if rank == 0:
                    # Runs INSIDE the SubprocVecEnv worker -> visible in the HAPPO log.
                    # Deployment marker: if this line is absent, the worker is running
                    # OLD code without the constructor-injected resume offset.
                    print(
                        f"[happo][worker rank0] constructor resume offset "
                        f"resume_completed_episodes={_rank_offset} "
                        f"(global_step will start at {_rank_offset * args.episode_time_steps})",
                        flush=True,
                    )
                lp_override = os.environ.get("CITYLEARN_LIVE_PROGRESS_PATH", "").strip()
                if rank == 0:
                    live_lp = lp_override or str(output_dir / "live_progress.json")
                else:
                    live_lp = None
                env = CityLearnHARLEnv(
                    schema_path=args.schema_path,
                    scenario=args.scenario,
                    seed=args.seed + rank * 1000,
                    episode_time_steps=args.episode_time_steps,
                    algorithm="HAPPO",
                    live_progress_path=live_lp,
                    live_progress_interval=args.live_progress_interval,
                    trace_record_interval=args.trace_record_interval,
                    trace_detail=args.trace_detail,
                    normalize_observations=args.normalize_observations,
                    action_grid=int(getattr(args, "action_grid_levels", 0) or 0),
                    resume_completed_episodes=_rank_offset,
                    resume_preload_lightweight=happo_lightweight_preload and rank == 0,
                )
                if rank == 0:
                    print(
                        f"[happo][worker rank0] adapter.global_step="
                        f"{env.adapter.global_step} completed={env.adapter.completed_episode_count}",
                        flush=True,
                    )
                env.seed(seed + rank * 1000)
                return env

            return init_env

        # SubprocVecEnv: cada env corre en proceso separado (bypass GIL, ~n_threads× FPS).
        # DummyVecEnv solo como fallback si hay error de spawn (ej. entorno Windows/local).
        env_fns = [make_env(rank) for rank in range(n_threads)]
        if n_threads > 1:
            try:
                return ShareSubprocVecEnv(env_fns)
            except Exception as _e:
                print(f"[happo] ShareSubprocVecEnv falló ({_e}), usando DummyVecEnv.", flush=True)
        return ShareDummyVecEnv(env_fns)

    base_runner.make_train_env = make_citylearn_train_env

    algo_args, env_args = get_defaults_yaml_args("happo", "gym")
    gpu_runtime = configure_torch_runtime(
        torch,
        use_cuda=args.cuda,
        torch_threads=args.torch_threads,
        gpu_profile=args.gpu_profile,
        cuda_memory_fraction=args.cuda_memory_fraction,
    )
    algo_args["seed"]["seed"] = args.seed
    algo_args["device"]["cuda"] = bool(gpu_runtime["cuda_enabled"])
    algo_args["device"]["torch_threads"] = args.torch_threads
    algo_args["train"]["n_rollout_threads"] = rollout_threads
    algo_args["train"]["episode_length"] = args.episode_time_steps
    algo_args["train"]["num_env_steps"] = runner_num_env_steps
    algo_args["train"]["log_interval"] = max(1, int(args.log_interval))
    algo_args["train"]["eval_interval"] = max(1, int(args.eval_interval))
    algo_args["eval"]["use_eval"] = False
    algo_args["logger"]["log_dir"] = str(artifact_dirs["checkpoints"])
    algo_args["model"]["hidden_sizes"] = [args.hidden_size, args.hidden_size]
    algo_args["model"]["lr"] = float(args.actor_lr)
    algo_args["model"]["critic_lr"] = float(args.critic_lr)
    algo_args["algo"]["use_max_grad_norm"] = True
    algo_args["algo"]["max_grad_norm"] = float(args.max_grad_norm)
    algo_args["algo"]["actor_num_mini_batch"] = num_mini_batch
    algo_args["algo"]["critic_num_mini_batch"] = num_mini_batch
    algo_args["algo"]["ppo_epoch"] = max(1, int(args.ppo_epoch))
    algo_args["algo"]["critic_epoch"] = max(1, int(args.critic_epoch))
    algo_args["algo"]["action_aggregation"] = args.action_aggregation
    algo_args["algo"]["share_param"] = False
    algo_args["algo"]["gamma"] = float(args.gamma)
    algo_args["model"]["use_recurrent_policy"] = bool(args.use_recurrent_policy)
    env_args["scenario"] = f"citylearn_v3_{args.scenario}"
    env_args["state_type"] = "EP"

    if resume_plan.get("active") and resume_plan.get("model_dir"):
        algo_args["train"]["model_dir"] = str(resume_plan["model_dir"])

    runner_args = {"algo": "happo", "env": "gym", "exp_name": args.exp_name}
    earlier_progress_log = (
        preserved_progress_log(artifact_dirs["checkpoints"]) if exact_checkpoint is not None else None
    )
    runner = RUNNER_REGISTRY["happo"](runner_args, algo_args, env_args)
    restore_progress_log(runner, earlier_progress_log)
    tensorboard_audit_path = output_dir / "data" / "tensorboard_finite_filter.jsonl"
    finite_writer = FiniteTensorBoardWriter(runner.writter, tensorboard_audit_path)
    runner.writter = finite_writer
    if getattr(runner, "logger", None) is not None:
        runner.logger.writter = finite_writer
    gradient_guard = install_harl_finite_optimizer_step_guard(
        runner,
        output_dir / "data" / "happo_finite_gradient_guard.jsonl",
    )
    training_state_resume = None
    if resume_plan.get("active") and resume_plan.get("model_dir"):
        training_state_resume = restore_owner_training_state(
            Path(str(resume_plan["model_dir"])), harl_optimizer_specs(runner)
        )
    wrap_save_with_training_state(
        runner,
        "save",
        lambda: Path(str(runner.save_dir)),
        lambda: harl_optimizer_specs(runner),
        backend="external/HARL",
    )
    reward_metadata = {}
    runner_envs = getattr(runner.envs, "envs", None)
    report_candidate = runner.envs
    if runner_envs:
        report_candidate = runner_envs[0]
        reward_metadata = getattr(report_candidate.adapter, "reward_metadata", {})
        # NOTE: resume preload is injected via the env constructor
        # (resume_completed_episodes) so it also runs inside SubprocVecEnv workers.
        # Do NOT call preload here too — that would double-apply on DummyVecEnv.
    # D03: the map is a property of the schema. With SubprocVecEnv the parent has no adapter,
    # so a probe adapter of the same schema provides it.
    map_adapter = getattr(report_candidate, "adapter", None) or CityLearnHARLEnv(
        schema_path=args.schema_path,
        scenario=args.scenario,
        seed=args.seed,
        episode_time_steps=args.episode_time_steps,
        algorithm="HAPPO",
        normalize_observations=args.normalize_observations,
        action_grid=int(getattr(args, "action_grid_levels", 0) or 0),
    ).adapter
    # Joint PPO ratio of the real action (author action_aggregation 'prod'): the padded
    # outputs of every agent drive no equipment (D03) and are left out of its ratio.
    action_map = map_adapter.continuous_action_map()
    real_action_dimensions = apply_real_action_masks(runner, action_map, list(map_adapter.agents))
    # SPEC-015 D-M3-14: checkpoint every episode of a fresh or exactly resumed attempt (never of the legacy
    # heuristic resume, whose state is not exact); with one in-process environment only.
    exact_resume_info = {"resumed_from_episode": exact_offset if exact_checkpoint is not None else None,
                         "checkpoints": "per_episode", "notes": []}
    if exact_checkpoint is not None:
        exact_resume_info["restored"] = install_exact_resume(runner, exact_checkpoint)
        exact_resume_info["notes"] = interval_notes(algo_args, exact_offset)
    if not resume_plan.get("active") and rollout_threads == 1:
        install_episode_checkpoints(runner, output_dir, start_episode=exact_offset,
                                    target_episodes=configured_episodes, fingerprint=exact_fingerprint)
    elif not resume_plan.get("active"):
        exact_resume_info["checkpoints"] = "unavailable_with_parallel_rollout_threads"
    report = citylearn_v3_training_report(None)
    artifacts = {}
    hyperparameters = {
        "continuous_action_map": action_map,
        "importance_ratio_dimensions": "real_equipment_only",
        "real_action_dimensions": real_action_dimensions,
        "episodes": configured_episodes,
        "num_env_steps": configured_num_env_steps,
        "episode_length": args.episode_time_steps,
        "hidden_sizes": algo_args["model"]["hidden_sizes"],
        "actor_lr": algo_args["model"]["lr"],
        "critic_lr": algo_args["model"]["critic_lr"],
        "max_grad_norm": algo_args["algo"]["max_grad_norm"],
        "action_aggregation": algo_args["algo"]["action_aggregation"],
        "gamma": algo_args["algo"]["gamma"],
        "use_recurrent_policy": algo_args["model"]["use_recurrent_policy"],
        "torch_threads": args.torch_threads,
        "share_param": algo_args["algo"]["share_param"],
        "ctde_state_type": env_args["state_type"],
        "n_rollout_threads": algo_args["train"]["n_rollout_threads"],
        "actor_num_mini_batch": num_mini_batch,
        "critic_num_mini_batch": num_mini_batch,
        "log_interval": algo_args["train"]["log_interval"],
        "checkpoint_interval_episodes": algo_args["train"]["eval_interval"],
        "live_progress_interval": args.live_progress_interval,
        "live_heartbeat_seconds": args.live_heartbeat_seconds,
        "cuda": algo_args["device"]["cuda"],
        "gpu_runtime": gpu_runtime,
        "finite_optimizer_step_guard": gradient_guard,
        "algorithm_family": "MADRL",
        "reward_function": "citylearn.v3.reward.CityLearnV3MADRLRewardFunction",
        "reward_profile": "HAPPO",
        "reward_metadata": reward_metadata,
        "job_resume": resume_plan,
        "training_state_resume": training_state_resume,
        "exact_resume": exact_resume_info,
    }

    heartbeat_stop = None
    heartbeat_thread = None
    heartbeat_adapter = getattr(report_candidate, "adapter", None)
    try:
        heartbeat_stop, heartbeat_thread = start_live_progress_heartbeat(
            heartbeat_adapter,
            args.live_heartbeat_seconds,
            active_stage="happo_backend_training",
            initial_stage="happo_backend_starting",
            note="HAPPO backend is collecting rollouts or updating policy networks.",
        )
        # HAPPO overwrites actor/critic .pt every eval_interval episode, so weights are
        # always on disk. Still salvage and write artifacts on any failure so a late
        # crash (backend tail work, Drive I/O) never discards real progress.
        run_error: BaseException | None = None
        try:
            runner.run()
        except Exception as exc:  # noqa: BLE001 - salvage on any backend failure
            run_error = exc
            traceback.print_exc()
            print(
                f"[happo] runner.run() raised {type(exc).__name__}: {exc}. "
                "Salvaging trained model and writing artifacts so progress is not lost.",
                flush=True,
            )
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        if heartbeat_adapter is not None:
            try:
                heartbeat_adapter.finalize_training_session(
                    target_episodes=int(resume_plan.get("target_episodes") or configured_episodes),
                )
            except Exception as exc:  # noqa: BLE001 - never block artifact write
                print(f"[happo] finalize_training_session failed: {exc}", flush=True)
            try:
                heartbeat_adapter.write_live_heartbeat(
                    stage="happo_backend_finished",
                    note="HAPPO backend runner finished; writing final artifacts.",
                )
            except Exception:
                pass
        try:
            runner.save()
        except Exception as exc:  # noqa: BLE001 - never let checkpointing abort finalization
            print(f"[happo] final save() failed: {exc}", flush=True)
        if run_error is not None:
            hyperparameters["run_completed_with_salvage"] = True
            hyperparameters["run_error"] = f"{type(run_error).__name__}: {run_error}"
        try:
            report = citylearn_v3_training_report(report_candidate)
        except Exception as exc:  # noqa: BLE001 - keep fallback report / salvage path
            print(f"[happo] training report failed, using fallback report: {exc}", flush=True)
        try:
            artifacts = write_training_artifacts(
                output_dir=output_dir,
                algorithm="HAPPO",
                backend="external/HARL",
                args=args,
                report=report,
                candidate=report_candidate,
                hyperparameters=hyperparameters,
                extra={
                    "episodes": configured_episodes,
                    "num_env_steps": configured_num_env_steps,
                },
            )
        except Exception as exc:  # noqa: BLE001 - guarantee a results.json regardless
            print(
                f"[happo] write_training_artifacts failed ({type(exc).__name__}: {exc}); "
                "writing minimal salvage results.json.",
                flush=True,
            )
            write_minimal_results_json(
                output_dir=output_dir,
                algorithm="HAPPO",
                backend="external/HARL",
                args=args,
                hyperparameters=hyperparameters,
                report=report,
                error=exc,
            )
    finally:
        stop_live_progress_heartbeat(heartbeat_stop, heartbeat_thread)
        runner.close()

    write_training_summary(
        output_dir,
        {
            "algorithm": "HAPPO",
            "algorithm_family": "MADRL",
            "backend": "external/HARL",
            "scenario": args.scenario,
            "seed": args.seed,
            "episode_time_steps": args.episode_time_steps,
            "episodes": configured_episodes,
            "num_env_steps": configured_num_env_steps,
            "output_dir": str(output_dir),
            "artifact_layout": artifacts.get("artifact_layout", {}),
            "hyperparameters": hyperparameters,
            "gpu_runtime": gpu_runtime,
            "reward_metadata": reward_metadata,
            "artifacts": artifacts,
            "project_axis_metrics": report["project_axis_metrics"],
            "citylearn_v3_report": report,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
