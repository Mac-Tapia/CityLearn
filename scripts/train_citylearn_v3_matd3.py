"""Train MATD3 on CityLearn v3 using the PyTorch marlbenchmark/off-policy backend."""
# The off-policy backend is added to sys.path at runtime, and cleanup/reporting
# catches backend-specific failures so training artifacts can still be finalized.
# pylint: disable=import-error,broad-exception-caught

from __future__ import annotations

import argparse
import os
import traceback
from pathlib import Path

import numpy as np
import torch

import episode_resume
import matd3_exact_resume as exact
from checkpoint_state import restore_owner_training_state, wrap_save_with_training_state
from episode_resume import RESUME_FLAG
from citylearn_v3_training_common import (
    action_semantics,
    critic_input_description,
    CityLearnOffPolicyVecEnv,
    FiniteTensorBoardWriter,
    add_common_citylearn_args,
    add_external_path,
    append_algorithm_diagnostics,
    citylearn_v3_training_report,
    configure_torch_runtime,
    effective_matd3_per_policy_buffer_size,
    ensure_project_paths,
    ensure_artifact_layout,
    estimate_matd3_replay_ram_gib,
    install_finite_optimizer_step_guard,
    install_noop_wandb,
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
    parser.add_argument("--episodes", default=None, type=int, help="Number of MATD3 rollout episodes.")
    parser.add_argument("--num-env-steps", default=8, type=int)
    parser.add_argument("--batch-size", default=256, type=int)
    parser.add_argument("--buffer-size", default=500, type=int)
    parser.add_argument("--hidden-size", default=256, type=int)
    parser.add_argument("--lr", default=5.0e-4, type=float,
                        help="Author default, external/off-policy/offpolicy/config.py --lr.")
    parser.add_argument("--max-grad-norm", default=10.0, type=float,
                        help="Author default, external/off-policy/offpolicy/config.py --max_grad_norm.")
    parser.add_argument("--gamma", default=0.99, type=float,
                        help="Discount factor; default 0.99, the authors' value and the lowest of the campaign grid "
                             "(configs/algorithms/native.yaml hyperparameter_grid gamma [0.99, 0.999]; WP-ALG 2026-12-04).")
    parser.add_argument("--train-interval", default=100, type=int,
                        help="Env steps between actor/critic updates; author default 100 "
                             "(external/off-policy/offpolicy/config.py --train_interval).")
    parser.add_argument(
        "--checkpoint-interval-steps",
        default=0,
        type=int,
        help=(
            "Env-step interval between intra-episode checkpoints. 0 = auto "
            "(save twice per episode) so a mid-episode crash loses at most ~half an "
            "episode instead of the whole one. Clamped to the episode length."
        ),
    )
    parser.add_argument("--num-random-episodes", default=5, type=int,
                        help="Random warm-up episodes; author default 5 (offpolicy/config.py).")
    # SPEC-015 D-M3-24 (owner 2026-12-03): the environment rounds the continuous output to 5 levels (D-M3-7); with
    # the author's 0.1 the executed level of a [-1, 1] equipment (spacing 0.5, boundary at +-0.25) almost never moves.
    parser.add_argument("--act-noise-std", default=0.1, type=float,
                        help="Gaussian exploration noise on the actor output; author default 0.1 (offpolicy/config.py).")
    parser.add_argument("--torch-threads", default=1, type=int)
    parser.add_argument("--live-heartbeat-seconds", default=30, type=int)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--experiment-name", default="citylearn_v3_matd3")
    # SPEC-015 D-M3-14: continue an interrupted attempt from its last episode checkpoint, exactly.
    parser.add_argument(RESUME_FLAG, dest="resume_exact", action="store_true",
                        help="Resume exactly from <output_dir>/resume/manifest.json (never the heuristic resume).")
    # SPEC-015 D-M3-69: confirm and sensitivity start from the networks of the frozen HPO configuration.
    parser.add_argument("--init-weights-from", dest="init_weights_from", default=None,
                        help="Episode checkpoint (resume folder or its parent) whose network weights start this run.")
    return parser.parse_args()


def matd3_episode_diagnostics(runner, *, training_episode: int, warmup_episodes: int) -> dict:
    """Mean over the policies of the rollout diagnostics of one training episode (MADDPGPolicy)."""
    per_policy = {p_id: policy.pop_rollout_diagnostics() for p_id, policy in sorted(runner.policies.items())}

    def mean(key):
        values = [row[key] for row in per_policy.values() if row.get(key) is not None]
        return float(np.mean(values)) if values else None

    return {
        "algorithm": "MATD3", "phase": "train", "training_episode": int(training_episode),
        "env_episode": int(warmup_episodes) + int(training_episode) - 1,
        "actor_preactivation_norm_mean": mean("actor_preactivation_norm_mean"),
        "actor_saturation_fraction": mean("actor_saturation_fraction"),
        "exploration_out_of_bounds_fraction": mean("exploration_out_of_bounds_fraction"),
        "trainer_num_updates": {k: int(v) for k, v in sorted(dict(runner.trainer.num_updates).items())},
        "total_train_steps": int(runner.total_train_steps),
        "per_policy": per_policy,
    }


def matd3_policy_info(env, get_dim_from_space, get_cent_act_dim) -> dict:
    """Policy config of every building (off-policy MATD3Policy), with the real-output mask of its action map.

    WP-ALG item 6 (owner 2026-12-04): the outputs with no equipment (D03) are 0 in every action the policy emits, so the
    replay and the centralized critic never see noise on them (MADDPGPolicy real_action_mask).
    """
    action_map = env.adapter.continuous_action_map()
    controlled = matd3_agent_policy_map(env.adapter.agents)
    by_policy = {policy_id: agent for agent, policy_id in controlled.items()}
    agent_index = {agent: index for index, agent in enumerate(env.adapter.agents)}
    return {
        policy_id: {
            "cent_obs_dim": get_dim_from_space(env.share_observation_space[agent_index[agent]]),
            "cent_act_dim": get_cent_act_dim(env.action_space),
            "obs_space": env.observation_space[agent_index[agent]],
            "share_obs_space": env.share_observation_space[agent_index[agent]],
            "act_space": env.action_space[agent_index[agent]],
            # The mask of the building this policy really controls (see matd3_agent_policy_map).
            "real_action_mask": [0.0 if output["inert"] else 1.0 for output in action_map[agent]],
        }
        for policy_id, agent in by_policy.items()
    }


# D-M3-29(4): runner pairs agents with string-sorted policy_<i>; mask follows it.
def matd3_agent_policy_map(agents) -> dict:
    """The policy that acts for each building in the author's runner.

    The policies are named policy_<agent index> (policy_mapping_fn), but MlpRunner sorts their names as strings
    (base_runner.py ``self.policy_ids = sorted(...)``) and MPERunner pairs agent i with the i-th of them
    (mpe_runner.py ``zip(self.agent_ids, self.policy_ids)``): with 14 buildings agent 2 acts with policy_10. Every
    policy trains on the transitions of the agent it acts for, so the pairing is consistent; the per-building
    real-action mask (WP-ALG item 6) must follow it (WP-ALG audit 2026-12-04, found by the evaluation parity test).
    """
    order = sorted(f"policy_{index}" for index in range(len(agents)))
    return {agent: order[index] for index, agent in enumerate(agents)}


def main() -> int:
    args = parse_args()
    ensure_project_paths()
    install_noop_wandb()
    add_external_path("off-policy")

    from offpolicy.config import get_config
    from offpolicy.runner.mlp.mpe_runner import MPERunner
    from offpolicy.utils.util import get_cent_act_dim, get_dim_from_space

    output_dir = resolve_output_dir(args.output_dir, "matd3", args.scenario, args.seed)
    artifact_dirs = ensure_artifact_layout(output_dir)
    training_output_root = (
        output_dir.parent.parent
        if output_dir.parent.name.lower() in {"happo", "matd3", "maac", "maddpg"}
        else output_dir.parent
    )
    configured_num_env_steps = max(
        args.num_env_steps,
        args.episode_time_steps,
        (args.episodes or 0) * args.episode_time_steps,
    )
    configured_episodes = max(1, configured_num_env_steps // max(args.episode_time_steps, 1))

    # D-M3-14: --resume-exact continues from the verified episode checkpoint; the heuristic resume below is
    # disabled under it (and under --no-resume), so the configuration stays the whole attempt's.
    # WP-ALG audit A1: the same arguments, learner code, environment code and dataset, or no exact resume.
    exact_run = episode_resume.run_fingerprint(args)
    exact_code = episode_resume.code_fingerprint(exact.ALGORITHM, args.schema_path)
    exact_checkpoint = None
    if args.resume_exact:
        exact_checkpoint = exact.load_checkpoint(output_dir, run=exact_run, code=exact_code)
        print(f"[matd3] exact resume from episode {exact_checkpoint['episode']}/{configured_episodes}", flush=True)
    resume_plan = discover_job_resume_plan(
        output_dir,
        algorithm="matd3",
        target_episodes=configured_episodes,
        episode_time_steps=args.episode_time_steps,
        allow_resume=bool(getattr(args, "resume", True)) and not args.resume_exact,
        output_root=training_output_root,
    )
    episode_resume.refuse_heuristic_resume_with_providers(resume_plan)   # WP-ALG audit M4
    if resume_plan.get("active"):
        configured_episodes = int(resume_plan["remaining_episodes"])
        configured_num_env_steps = int(resume_plan["remaining_num_env_steps"])
        print(
            f"[matd3] RESUME ep {resume_plan['completed_episodes']}/{resume_plan['target_episodes']} "
            f"-> {configured_episodes} remaining",
            flush=True,
        )
    write_job_resume_manifest(output_dir, resume_plan)

    # Resume offset injected via the adapter constructor (same pattern as HAPPO) so the
    # live-progress/CSV adapter continues from the resumed episode instead of ep1.
    matd3_resume_completed = (
        int(resume_plan["completed_episodes"]) if resume_plan.get("active") else 0
    )
    env = CityLearnOffPolicyVecEnv(
        schema_path=args.schema_path,
        scenario=args.scenario,
        seed=args.seed,
        episode_time_steps=args.episode_time_steps,
        algorithm="MATD3",
        live_progress_path=str(output_dir / "live_progress.json"),
        live_progress_interval=args.live_progress_interval,
        trace_record_interval=args.trace_record_interval,
        trace_detail=args.trace_detail,
        normalize_observations=args.normalize_observations,
        action_grid=int(getattr(args, "action_grid_levels", 0) or 0),
        resume_completed_episodes=matd3_resume_completed,
    )
    # D-M3-14: the env's episode window and EV-drift generator follow its reset count; a resume replays it.
    env_resets = {"count": 0}
    _env_reset = env.reset

    def _counted_reset():
        observation = _env_reset()
        env_resets["count"] += 1
        return observation

    env.reset = _counted_reset

    gpu_runtime = configure_torch_runtime(
        torch,
        use_cuda=args.cuda,
        torch_threads=args.torch_threads,
        gpu_profile=args.gpu_profile,
        cuda_memory_fraction=args.cuda_memory_fraction,
    )

    parser = get_config()
    all_args = parser.parse_args([])
    all_args.algorithm_name = "matd3"
    all_args.env_name = "CityLearnV3"
    all_args.scenario_name = args.scenario
    all_args.experiment_name = args.experiment_name
    all_args.seed = args.seed
    all_args.cuda = bool(gpu_runtime["cuda_enabled"])
    all_args.use_wandb = False
    all_args.use_eval = False
    all_args.num_env_steps = configured_num_env_steps
    all_args.episode_length = args.episode_time_steps
    all_args.batch_size = args.batch_size
    all_args.hidden_size = args.hidden_size
    all_args.lr = float(args.lr)
    all_args.max_grad_norm = float(args.max_grad_norm)
    all_args.use_max_grad_norm = True
    all_args.train_interval = args.train_interval
    all_args.num_random_episodes = args.num_random_episodes
    all_args.act_noise_std = float(args.act_noise_std)   # SPEC-015 D-M3-24
    all_args.gamma = float(args.gamma)
    all_args.log_interval = max(args.episode_time_steps, 1)
    # Intra-episode checkpointing: a mid-episode crash should lose at most a fraction
    # of an episode, not the whole 8760-step year. 0 = auto (twice per episode).
    _ckpt_steps = int(getattr(args, "checkpoint_interval_steps", 0) or 0)
    if _ckpt_steps <= 0:
        _ckpt_steps = max(1, args.episode_time_steps // 2)
    all_args.save_interval = max(1, min(_ckpt_steps, args.episode_time_steps))
    all_args.n_rollout_threads = 1
    all_args.n_eval_rollout_threads = 1
    all_args.share_policy = False
    all_args.use_same_share_obs = True
    all_args.use_available_actions = False
    if resume_plan.get("active") and resume_plan.get("model_dir"):
        model_root = Path(str(resume_plan["model_dir"]))
        all_args.model_dir = model_root.as_posix().rstrip("/") + "/"

    # Replay budget: large CLI values are total across N per-agent policies (env.num_agents); v4 profile (<=16k)
    # is already per-policy capacity (see citylearn_v3_training_common docstring).
    cli_buffer = int(args.buffer_size)
    if cli_buffer > 16384:
        per_policy_buffer = effective_matd3_per_policy_buffer_size(
            cli_buffer,
            num_agents=env.num_agents,
            share_policy=bool(all_args.share_policy),
        )
    else:
        # The exact-resume equivalence test lowers this smoke floor so its ring buffer wraps in a few steps.
        per_policy_buffer = max(int(os.environ.get(exact.TEST_BUFFER_FLOOR_ENV, "500")), cli_buffer)
    all_args.buffer_size = per_policy_buffer

    # WP-ALG item 6 (owner 2026-12-04): the outputs with no equipment (D03) are 0 in every action the policy emits,
    # so the replay and the centralized critic never see noise on them (MADDPGPolicy real_action_mask).
    action_map = env.adapter.continuous_action_map()
    policy_info = matd3_policy_info(env, get_dim_from_space, get_cent_act_dim)
    obs_shape = env.observation_space[0].shape
    share_obs_shape = env.share_observation_space[0].shape
    if not obs_shape or not share_obs_shape:
        raise ValueError(
            f"MATD3 requires non-scalar observation spaces, got "
            f"obs={obs_shape!r}, shared={share_obs_shape!r}"
        )
    replay_ram_gib = estimate_matd3_replay_ram_gib(
        per_policy_buffer=per_policy_buffer,
        num_agents=env.num_agents,
        obs_dim=int(obs_shape[0]),
        share_obs_dim=int(share_obs_shape[0]),
        act_dim=int(np.sum(get_dim_from_space(env.action_space[0]))),
        share_policy=bool(all_args.share_policy),
        use_same_share_obs=bool(all_args.use_same_share_obs),
    )
    max_replay_gib = float(os.environ.get("MATD3_MAX_REPLAY_RAM_GIB", "18.0"))
    if replay_ram_gib > max_replay_gib:
        raise MemoryError(
            f"MATD3 replay buffer estimate is too large: {replay_ram_gib:.1f} GiB "
            f"(cap {max_replay_gib:.1f} GiB). Reduce --buffer-size or run fewer "
            f"parallel MATD3 jobs."
        )
    print(
        f"[matd3] replay per_policy={per_policy_buffer} (cli={cli_buffer}) "
        f"policies={env.num_agents} est_ram={replay_ram_gib:.2f} GiB",
        flush=True,
    )

    device = torch.device("cuda:0" if all_args.cuda else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Skip a second CityLearn instance when eval is disabled (saves RAM in 6-parallel).
    eval_env = env

    def policy_mapping_fn(agent_id):
        return f"policy_{agent_id}"

    run_dir = artifact_dirs["checkpoints"] / "offpolicy_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "args": all_args,
        "policy_info": policy_info,
        "policy_mapping_fn": policy_mapping_fn,
        "env": env,
        "eval_env": eval_env,
        "num_agents": env.num_agents,
        "device": device,
        "use_same_share_obs": True,
        "run_dir": run_dir,
    }

    matd3_resuming = bool(resume_plan.get("active"))
    # WP-ALG item 8: the random warm-up episodes the runner simulates in its constructor are tagged "warmup" on the
    # supervised environment, so the supervision gate can leave them out; training episodes are "train".
    env.adapter.set_training_phase("warmup")
    if exact_checkpoint is not None:
        # The warm-up's transitions come back with the replay chunks: the restored run does not simulate it.
        class _ExactResumeRunner(MPERunner):
            def warmup(self, num_warmup_episodes):
                print(f"[matd3] exact resume: warm-up of {num_warmup_episodes} episodes restored from the "
                      "checkpoint, not simulated again", flush=True)

        runner = _ExactResumeRunner(config=config)
    else:
        runner = MPERunner(config=config)
    env.adapter.set_training_phase("train")
    if exact_checkpoint is not None:
        stored_counters = exact_checkpoint["counters"]
        warmup_episodes = int(stored_counters["env_resets"]) - int(exact_checkpoint["episode"]) - 1
    else:
        # The first reset opens the first warm-up episode and every warm-up episode ends with one more reset.
        warmup_episodes = max(0, env_resets["count"] - 1)
        for index in range(warmup_episodes):
            append_algorithm_diagnostics(output_dir, {
                "algorithm": "MATD3", "phase": "warmup", "env_episode": index, "warmup_episode": index + 1,
                "training_episode": None, "action_source": "uniform_random"})
    replay_tracker = exact.ReplayTracker(runner)
    if hasattr(runner, "writter"):
        finite_writer = FiniteTensorBoardWriter(
            runner.writter,
            output_dir / "data" / "tensorboard_finite_filter.jsonl",
        )
        runner.writter = finite_writer
    matd3_optimizer_specs = [
        {
            "owner": f"{policy_id}/actor",
            "module": getattr(policy, "actor", None),
            "optimizer": getattr(policy, "actor_optimizer", None),
        }
        for policy_id, policy in getattr(runner, "policies", {}).items()
    ] + [
        {
            "owner": f"{policy_id}/critic",
            "module": getattr(policy, "critic", None),
            "optimizer": getattr(policy, "critic_optimizer", None),
        }
        for policy_id, policy in getattr(runner, "policies", {}).items()
    ]
    training_state_resume = None
    if matd3_resuming and resume_plan.get("model_dir"):
        training_state_resume = restore_owner_training_state(
            Path(str(resume_plan["model_dir"])), matd3_optimizer_specs
        )
    wrap_save_with_training_state(
        runner,
        "saver",
        lambda: Path(str(runner.save_dir)),
        lambda: matd3_optimizer_specs,
        backend="external/off-policy",
    )
    finite_optimizer_guard = install_finite_optimizer_step_guard(
        matd3_optimizer_specs,
        output_dir / "data" / "matd3_finite_gradient_guard.jsonl",
    )
    # MPERunner.__init__ runs the replay warmup (random-action episodes) which appends
    # rows to the adapter AFTER the constructor's resume preload. On a FRESH start we
    # wipe everything so real training begins clean at global_step=0. On a RESUME we must
    # NOT zero the state (that is the bug that dropped MATD3 from ep10 back to ep1): we
    # re-apply the resume preload instead, which discards the warmup pollution and
    # restores live_progress/timeseries.csv/global_step to the completed-episode boundary
    # while keeping the warmup-filled replay buffer intact.
    if matd3_resuming:
        env.adapter.preload_resume_artifacts(matd3_resume_completed)
        print(
            f"[matd3] resume: restored episode boundary at {matd3_resume_completed} "
            "after warmup (no reset to ep1)",
            flush=True,
        )
    else:
        env.adapter.clear_records()
    episode_resume.register_state_provider(exact.ADAPTER_PROVIDER, *exact.adapter_state_provider(env.adapter))
    exact_resume_info = None
    initial_weights_info = None
    if exact_checkpoint is not None:
        # Order: the env resets (they move the env and may draw from global generators), then weights,
        # replay and counters, then optimizers, providers and, last, the RNG states (restore_common).
        stored = exact_checkpoint["counters"]
        exact.replay_env_resets(env, int(stored["env_resets"]), stored["carried_obs"])
        modules = exact.policy_modules(runner)
        if set(modules) != set(exact_checkpoint["modules"]):
            raise episode_resume.EpisodeResumeError("checkpoint networks do not match the live policies")
        for name, module in modules.items():
            module.load_state_dict(exact_checkpoint["modules"][name])
        exact.rebuild_buffers(runner, exact_checkpoint["replay_chunks"], stored["buffers"])
        exact.restore_runner(runner, stored)
        exact_resume_info = episode_resume.restore_common(exact_checkpoint, matd3_optimizer_specs)
        # SPEC-015 D-M3-23: the buffer holds the transitions now; the decompressed chunks were a second copy
        # of the replay kept for the whole run, beyond the attempt's RAM reservation.
        exact_checkpoint.pop("replay_chunks", None)
        exact_episode = int(exact_checkpoint["episode"])
        chunk_sizes = list(stored["replay_chunk_sizes"])
        print(f"[matd3] exact resume: state of episode {exact_episode} restored "
              f"(total_env_steps={runner.total_env_steps}, replay chunks={exact_resume_info['replay_chunks']})",
              flush=True)
    else:
        exact_episode = 0
        chunk_sizes = []
        if getattr(args, "init_weights_from", None):
            # SPEC-015 D-M3-69: start from the networks of the frozen HPO configuration (fresh optimizers and replay)
            initial_weights_info = episode_resume.install_initial_weights(
                exact.policy_modules(runner),
                episode_resume.load_initial_weights(args.init_weights_from, algorithm=exact.ALGORITHM))
            print(f"[matd3] initial weights from {initial_weights_info['source']} "
                  f"(episode {initial_weights_info['source_episode']})", flush=True)
    # Episode checkpoints are written unless the legacy heuristic resume drives this run (its episode
    # numbering and warm-up are not an uninterrupted run's).
    write_exact_checkpoints = not matd3_resuming
    if exact_checkpoint is None and write_exact_checkpoints:
        # Episode 0 is the warm-up: its transitions fill the buffer the first training episode samples.
        chunk_sizes = [int(next(iter(runner.buffer.policy_buffers.values())).filled_i)]
        episode_resume.save_episode_checkpoint(
            output_dir, algorithm=exact.ALGORITHM, episode=0, modules=exact.policy_modules(runner),
            optimizer_specs=matd3_optimizer_specs,
            counters={**exact.runner_counters(runner, replay_tracker, episode=0, env_resets=env_resets["count"],
                                              chunk_sizes=chunk_sizes),
                      **episode_resume.fingerprint_counters(exact_run, exact_code)},
            replay_chunk=replay_tracker.chunk(warmup=True),
            replay_keep_last=exact.keep_last(chunk_sizes, all_args.buffer_size))
    total_num_steps = int(runner.total_env_steps)
    report = citylearn_v3_training_report(None)
    artifacts = {}
    hyperparameters = {
        "episodes": configured_episodes,
        "num_env_steps": configured_num_env_steps,
        "episode_length": args.episode_time_steps,
        "batch_size": args.batch_size,
        "buffer_size": per_policy_buffer,
        "buffer_size_cli": cli_buffer,
        "hidden_size": args.hidden_size,
        "gamma": all_args.gamma,
        "lr": all_args.lr,
        "max_grad_norm": all_args.max_grad_norm,
        "train_interval": args.train_interval,
        "num_random_episodes": args.num_random_episodes,
        "act_noise_std": all_args.act_noise_std,
        "torch_threads": args.torch_threads,
        "live_progress_interval": args.live_progress_interval,
        "share_policy": all_args.share_policy,
        "use_same_share_obs": all_args.use_same_share_obs,
        "checkpoint_interval_steps": all_args.save_interval,
        "live_heartbeat_seconds": args.live_heartbeat_seconds,
        "cuda": all_args.cuda,
        "gpu_runtime": gpu_runtime,
        "algorithm_family": "MADRL",
        # WP-ALG audit M2/M5: the critic reads CityLearnDecPOMDPEnv.state() (share_observation), not the padded
        # joint observation; and how an output becomes the simulator's action.
        **critic_input_description(env.adapter),
        **action_semantics("MATD3", env.adapter),
        "reward_function": "citylearn.v3.reward.CityLearnV3MADRLRewardFunction",
        "reward_profile": "MATD3",
        "reward_metadata": env.adapter.reward_metadata,
        # D03: padded continuous outputs, the equipment each drives and the inert ones.
        "continuous_action_map": action_map,
        "real_action_mask": "padded_outputs_zero_in_every_action",
        "agent_policy_map": matd3_agent_policy_map(env.adapter.agents),
        "warmup_episodes": warmup_episodes,
        "algorithm_diagnostics": "data/algorithm_diagnostics.jsonl",
        "finite_optimizer_step_guard": finite_optimizer_guard,
        "job_resume": resume_plan,
        "training_state_resume": training_state_resume,
    }
    if exact_resume_info is not None:
        hyperparameters["exact_resume"] = {**exact_resume_info, "decision": "D-M3-14"}
    if initial_weights_info is not None:
        hyperparameters["initial_weights"] = {**initial_weights_info, "decision": "D-M3-69"}

    heartbeat_stop = None
    heartbeat_thread = None
    try:
        heartbeat_stop, heartbeat_thread = start_live_progress_heartbeat(
            env.adapter,
            args.live_heartbeat_seconds,
            active_stage="matd3_backend_training",
            initial_stage="matd3_backend_starting",
            note="MATD3 backend is stepping the vector environment or updating actor/critic networks.",
        )
        # Salvage trained weights and write artifacts no matter what, so a late failure
        # (backend tail work, Drive I/O) never discards real training progress.
        run_error: BaseException | None = None
        try:
            while total_num_steps < all_args.num_env_steps:
                replay_tracker.start_episode()
                total_num_steps = runner.run()
                exact_episode += 1
                # WP-ALG item 9: actor output evidence of this training episode (before its checkpoint).
                append_algorithm_diagnostics(output_dir, matd3_episode_diagnostics(
                    runner, training_episode=exact_episode, warmup_episodes=warmup_episodes))
                if write_exact_checkpoints:
                    # D-M3-14: after run() wrote this episode's series, logs and models.
                    chunk_sizes.append(min(int(next(iter(replay_tracker.inserted.values()))),
                                           int(all_args.buffer_size)))
                    try:
                        episode_resume.save_episode_checkpoint(
                            output_dir, algorithm=exact.ALGORITHM, episode=exact_episode,
                            modules=exact.policy_modules(runner), optimizer_specs=matd3_optimizer_specs,
                            counters={**exact.runner_counters(runner, replay_tracker, episode=exact_episode,
                                                              env_resets=env_resets["count"], chunk_sizes=chunk_sizes),
                                      **episode_resume.fingerprint_counters(exact_run, exact_code)},
                            replay_chunk=replay_tracker.chunk(),
                            replay_keep_last=exact.keep_last(chunk_sizes, all_args.buffer_size))
                    except Exception as resume_exc:  # noqa: BLE001 - keep training (SPEC-015 D-M3-23, as MAAC)
                        # Later chunks would leave this episode out, so checkpoints stop; the last good manifest
                        # stays valid and a cut resumes from it instead of losing the whole attempt as salvage.
                        write_exact_checkpoints = False
                        error = f"ep {exact_episode}: {type(resume_exc).__name__}: {resume_exc}"
                        print(f"[matd3] exact-resume checkpoint failed ({error})", flush=True)
            dump_path = os.environ.get(exact.DUMP_REPLAY_ENV)
            if dump_path:
                exact.dump_replay(runner, dump_path)
        except Exception as exc:  # noqa: BLE001 - salvage on any backend failure
            run_error = exc
            traceback.print_exc()
            print(
                f"[matd3] runner.run() raised {type(exc).__name__}: {exc}. "
                "Salvaging trained model and writing artifacts so progress is not lost.",
                flush=True,
            )
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        try:
            env.adapter.write_live_heartbeat(
                stage="matd3_backend_finished",
                note="MATD3 backend runner finished; writing final artifacts.",
            )
        except Exception:
            pass
        try:
            runner.saver()
        except Exception as exc:  # noqa: BLE001 - never let checkpointing abort finalization
            print(f"[matd3] final saver() failed: {exc}", flush=True)
        if run_error is not None:
            hyperparameters["run_completed_with_salvage"] = True
            hyperparameters["run_error"] = f"{type(run_error).__name__}: {run_error}"
        try:
            report = citylearn_v3_training_report(env)
        except Exception as exc:  # noqa: BLE001 - keep fallback report
            print(f"[matd3] training report failed, using fallback report: {exc}", flush=True)
        try:
            artifacts = write_training_artifacts(
                output_dir=output_dir,
                algorithm="MATD3",
                backend="external/off-policy",
                args=args,
                report=report,
                candidate=env,
                hyperparameters=hyperparameters,
                extra={
                    "episodes": configured_episodes,
                    "num_env_steps": configured_num_env_steps,
                    "total_num_steps": total_num_steps,
                },
            )
        except Exception as exc:  # noqa: BLE001 - guarantee a results.json regardless
            print(
                f"[matd3] write_training_artifacts failed ({type(exc).__name__}: {exc}); "
                "writing minimal salvage results.json.",
                flush=True,
            )
            write_minimal_results_json(
                output_dir=output_dir,
                algorithm="MATD3",
                backend="external/off-policy",
                args=args,
                hyperparameters=hyperparameters,
                report=report,
                error=exc,
            )
    finally:
        stop_live_progress_heartbeat(heartbeat_stop, heartbeat_thread)
        env.close()
        if eval_env is not env:
            eval_env.close()
        if hasattr(runner, "writter"):
            runner.writter.export_scalars_to_json(str(Path(runner.log_dir) / "summary.json"))
            runner.writter.close()

    write_training_summary(
        output_dir,
        {
            "algorithm": "MATD3",
            "algorithm_family": "MADRL",
            "backend": "external/off-policy",
            "scenario": args.scenario,
            "seed": args.seed,
            "episode_time_steps": args.episode_time_steps,
            "episodes": configured_episodes,
            "num_env_steps": configured_num_env_steps,
            "output_dir": str(output_dir),
            "artifact_layout": artifacts.get("artifact_layout", {}),
            "hyperparameters": hyperparameters,
            "gpu_runtime": gpu_runtime,
            "reward_metadata": env.adapter.reward_metadata,
            "artifacts": artifacts,
            "project_axis_metrics": report["project_axis_metrics"],
            "citylearn_v3_report": report,
        },
    )
    return 0


if __name__ == "__main__":
    os.environ.setdefault("WANDB_MODE", "disabled")
    raise SystemExit(main())
