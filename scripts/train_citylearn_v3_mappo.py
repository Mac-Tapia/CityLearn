"""Train MAPPO on CityLearn v3 using the official HARL backend.

MAPPO (Multi-Agent PPO) is the homogeneous baseline for HAPPO: all 17 agents
share a single policy network (share_param=True) and update in fixed order
(fixed_order=True).  This allows direct comparison of heterogeneous-agent
(HAPPO) vs. homogeneous-agent (MAPPO) policy optimisation on the same task.
"""

from __future__ import annotations

import argparse
import sys

import torch

from citylearn_v3_training_common import (
    CityLearnHARLEnv,
    FiniteTensorBoardWriter,
    add_common_citylearn_args,
    add_external_path,
    citylearn_v3_training_report,
    configure_torch_runtime,
    ensure_project_paths,
    ensure_artifact_layout,
    install_harl_finite_optimizer_step_guard,
    resolve_output_dir,
    start_live_progress_heartbeat,
    stop_live_progress_heartbeat,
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
    parser.add_argument("--log-interval", default=1, type=int)
    parser.add_argument("--eval-interval", default=1, type=int)
    parser.add_argument("--actor-lr", default=1.0e-4, type=float)
    parser.add_argument("--critic-lr", default=5.0e-4, type=float)
    parser.add_argument("--max-grad-norm", default=1.0, type=float)
    parser.add_argument("--gamma", default=0.99, type=float,
                        help="Discount factor; default 0.99, the authors' value and the lowest of the campaign grid "
                             "(configs/algorithms/native.yaml hyperparameter_grid gamma [0.99, 0.999]; WP-ALG 2026-12-04).")
    parser.add_argument("--use-recurrent-policy", action="store_true",
                        help="Enable GRU recurrent policy in HARL for temporal sequence learning.")
    parser.add_argument("--action-aggregation", default="mean", choices=("mean", "prod"))
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--exp-name", default="citylearn_v3_mappo")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_project_paths()
    add_external_path("HARL")

    from harl.envs.env_wrappers import ShareDummyVecEnv
    import harl.runners.on_policy_base_runner as base_runner
    from harl.runners import RUNNER_REGISTRY
    from harl.utils.configs_tools import get_defaults_yaml_args

    output_dir = resolve_output_dir(args.output_dir, "mappo", args.scenario, args.seed)
    artifact_dirs = ensure_artifact_layout(output_dir)
    rollout_threads = max(1, int(args.n_rollout_threads))
    configured_num_env_steps = max(
        args.num_env_steps,
        args.episode_time_steps,
        (args.episodes or 0) * args.episode_time_steps * rollout_threads,
    )
    configured_episodes = max(1, configured_num_env_steps // max(args.episode_time_steps, 1) // rollout_threads)

    def make_citylearn_train_env(env_name, seed, n_threads, env_args):
        def make_env(rank):
            def init_env():
                env = CityLearnHARLEnv(
                    schema_path=args.schema_path,
                    scenario=args.scenario,
                    seed=args.seed + rank * 1000,
                    episode_time_steps=args.episode_time_steps,
                    algorithm="MAPPO",
                    live_progress_path=str(output_dir / "live_progress.json"),
                    live_progress_interval=args.live_progress_interval,
                    trace_record_interval=args.trace_record_interval,
                    trace_detail=args.trace_detail,
                    normalize_observations=args.normalize_observations,
                )
                env.seed(seed + rank * 1000)
                return env

            return init_env

        return ShareDummyVecEnv([make_env(rank) for rank in range(n_threads)])

    base_runner.make_train_env = make_citylearn_train_env

    # MAPPO uses the same YAML defaults as HAPPO but overrides share_param and fixed_order
    algo_args, env_args = get_defaults_yaml_args("mappo", "gym")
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
    algo_args["train"]["num_env_steps"] = configured_num_env_steps
    algo_args["train"]["log_interval"] = max(1, int(args.log_interval))
    algo_args["train"]["eval_interval"] = max(1, int(args.eval_interval))
    algo_args["eval"]["use_eval"] = False
    algo_args["logger"]["log_dir"] = str(artifact_dirs["checkpoints"])
    algo_args["model"]["hidden_sizes"] = [args.hidden_size, args.hidden_size]
    algo_args["model"]["lr"] = float(args.actor_lr)
    algo_args["model"]["critic_lr"] = float(args.critic_lr)
    algo_args["algo"]["use_max_grad_norm"] = True
    algo_args["algo"]["max_grad_norm"] = float(args.max_grad_norm)
    algo_args["algo"]["action_aggregation"] = args.action_aggregation
    # MAPPO: homogeneous — all agents share one policy; updates follow a fixed order
    algo_args["algo"]["share_param"] = True
    algo_args["algo"]["fixed_order"] = True
    algo_args["algo"]["gamma"] = float(args.gamma)
    algo_args["model"]["use_recurrent_policy"] = bool(args.use_recurrent_policy)
    env_args["scenario"] = f"citylearn_v3_{args.scenario}"
    env_args["state_type"] = "EP"

    runner_args = {"algo": "mappo", "env": "gym", "exp_name": args.exp_name}
    runner = RUNNER_REGISTRY["mappo"](runner_args, algo_args, env_args)
    tensorboard_audit_path = output_dir / "data" / "tensorboard_finite_filter.jsonl"
    finite_writer = FiniteTensorBoardWriter(runner.writter, tensorboard_audit_path)
    runner.writter = finite_writer
    if getattr(runner, "logger", None) is not None:
        runner.logger.writter = finite_writer
    gradient_guard = install_harl_finite_optimizer_step_guard(
        runner,
        output_dir / "data" / "mappo_finite_gradient_guard.jsonl",
    )
    reward_metadata = {}
    runner_envs = getattr(runner.envs, "envs", None)
    report_candidate = runner.envs
    if runner_envs:
        report_candidate = runner_envs[0]
        reward_metadata = getattr(report_candidate.adapter, "reward_metadata", {})
    report = citylearn_v3_training_report(None)
    artifacts = {}
    hyperparameters = {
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
        # MAPPO-specific flags
        "share_param": True,
        "fixed_order": True,
        "ctde_state_type": env_args["state_type"],
        "n_rollout_threads": algo_args["train"]["n_rollout_threads"],
        "log_interval": algo_args["train"]["log_interval"],
        "checkpoint_interval_episodes": algo_args["train"]["eval_interval"],
        "live_progress_interval": args.live_progress_interval,
        "live_heartbeat_seconds": args.live_heartbeat_seconds,
        "cuda": algo_args["device"]["cuda"],
        "gpu_runtime": gpu_runtime,
        "finite_optimizer_step_guard": gradient_guard,
        "algorithm_family": "MADRL_BASELINE",
        "reward_function": "CityLearnV3MADRLRewardFunction",
        "reward_profile": "MAPPO",
        "reward_metadata": reward_metadata,
    }

    heartbeat_stop = None
    heartbeat_thread = None
    heartbeat_adapter = getattr(report_candidate, "adapter", None)
    try:
        heartbeat_stop, heartbeat_thread = start_live_progress_heartbeat(
            heartbeat_adapter,
            args.live_heartbeat_seconds,
            active_stage="mappo_backend_training",
            initial_stage="mappo_backend_starting",
            note="MAPPO backend is collecting rollouts or updating the shared policy network.",
        )
        runner.run()
        if heartbeat_adapter is not None:
            try:
                heartbeat_adapter.write_live_heartbeat(
                    stage="mappo_backend_finished",
                    note="MAPPO backend runner finished; writing final artifacts.",
                )
            except Exception:
                pass
        runner.save()
        report = citylearn_v3_training_report(report_candidate)
        artifacts = write_training_artifacts(
            output_dir=output_dir,
            algorithm="MAPPO",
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
    finally:
        stop_live_progress_heartbeat(heartbeat_stop, heartbeat_thread)
        runner.close()

    write_training_summary(
        output_dir,
        {
            "algorithm": "MAPPO",
            "algorithm_family": "MADRL_BASELINE",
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
