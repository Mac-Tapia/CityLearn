"""Train MAAC on CityLearn v3 using the original MAAC backend."""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch.autograd import Variable

import episode_resume
import maac_exact_resume
from checkpoint_state import restore_owner_training_state, save_owner_training_state
from citylearn_v3_training_common import (
    action_semantics,
    append_algorithm_diagnostics,
    terminal_flags,
    CityLearnMAACVecEnv,
    NoOpLogger,
    add_common_citylearn_args,
    add_external_path,
    citylearn_v3_training_report,
    configure_torch_runtime,
    ensure_project_paths,
    ensure_artifact_layout,
    install_finite_optimizer_step_guard,
    job_counts_as_launcher_complete,
    resolve_output_dir,
    discover_job_resume_plan,
    write_job_resume_manifest,
    start_live_progress_heartbeat,
    stop_live_progress_heartbeat,
    write_minimal_results_json,
    write_training_artifacts,
    write_training_summary,
)


def _parse_bool(value: str) -> bool:
    """'true'/'false' (any case) from a fixed campaign flag; anything else is refused."""
    lowered = str(value).strip().lower()
    if lowered not in {"true", "false"}:
        raise argparse.ArgumentTypeError(f"expected true or false, got {value!r}")
    return lowered == "true"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_citylearn_args(parser)
    parser.add_argument("--episodes", default=1, type=int)
    parser.add_argument("--action-bins", default=3, type=int)
    parser.add_argument(
        "--discrete-action-mode",
        default="axis",
        choices=("axis", "shared", "cartesian", "grid"),
        help="Discrete CityLearn action table. axis is linear in action dimensions; cartesian is exponential.",
    )
    parser.add_argument(
        "--max-discrete-actions",
        default=512,
        type=int,
        help="Abort before MAAC startup if a discrete agent action space is larger than this.",
    )
    parser.add_argument("--batch-size", default=256, type=int)
    parser.add_argument("--buffer-length", default=50000, type=int)
    parser.add_argument("--steps-per-update", default=1, type=int)
    parser.add_argument("--num-updates", default=1, type=int)
    parser.add_argument("--hidden-size", default=256, type=int)
    parser.add_argument("--attend-heads", default=4, type=int)
    parser.add_argument("--pi-lr", default=1e-3, type=float,
                        help="Author default, external/MAAC/main.py --pi_lr.")
    parser.add_argument("--q-lr", default=1e-3, type=float)
    parser.add_argument("--tau", default=1e-3, type=float)
    parser.add_argument("--gamma", default=0.99, type=float,
                        help="Discount factor; default 0.99, the authors' value and the lowest of the campaign grid "
                             "(configs/algorithms/native.yaml hyperparameter_grid gamma [0.99, 0.999]; WP-ALG 2026-12-04).")
    parser.add_argument("--reward-scale", default=100.0, type=float,
                        help="Author default, external/MAAC/main.py --reward_scale (entropy weight 1/scale).")
    parser.add_argument("--norm-rews", default=True, type=_parse_bool,
                        help="Standardize sampled rewards (author: ReplayBuffer.sample default norm_rews=True).")
    parser.add_argument("--torch-threads", default=1, type=int)
    parser.add_argument("--live-heartbeat-seconds", default=30, type=int)
    parser.add_argument(
        "--checkpoint-interval-seconds",
        default=600,
        type=int,
        help=(
            "Wall-clock interval for intra-episode rolling checkpoints "
            "(checkpoint_latest.pt). 0 disables. Episodes are 8760 single-threaded "
            "steps, so this caps how much of a long episode a crash can discard."
        ),
    )
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument(
        episode_resume.RESUME_FLAG,
        dest="resume_exact",
        action="store_true",
        help=(
            "SPEC-015 D-M3-14: continue from <output-dir>/resume/manifest.json with the exact state of the "
            "last completed episode (fails closed without a verified checkpoint). The heuristic resume "
            "from live_progress/checkpoints never runs with this flag."
        ),
    )
    # SPEC-015 D-M3-69: confirm and sensitivity start from the networks of the frozen HPO configuration.
    parser.add_argument(
        "--init-weights-from",
        dest="init_weights_from",
        default=None,
        help="Episode checkpoint (resume folder or its parent) whose network weights start this run.",
    )
    return parser.parse_args()


def _effective_maac_buffer_length(
    buffer_length: int,
    *,
    target_episodes: int,
    episode_time_steps: int,
) -> int:
    """Cap replay RAM to what a full run needs (50 ep x 8760 = 438k steps)."""
    buffer_length = max(256, int(buffer_length))
    target_episodes = max(1, int(target_episodes))
    episode_time_steps = max(1, int(episode_time_steps))
    run_steps = target_episodes * episode_time_steps
    return min(buffer_length, run_steps + episode_time_steps)


def _save_maac_checkpoint(model, path, *, use_gpu: bool) -> None:
    """Atomic checkpoint write; survives flaky Drive FUSE on Colab."""
    from pathlib import Path as _Path

    dest = _Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.with_suffix(dest.suffix + ".tmp")
    if staging.exists():
        staging.unlink()
    try:
        model.save(staging)
        staging.replace(dest)
    except Exception:
        if staging.exists():
            staging.unlink(missing_ok=True)
        raise
    finally:
        model.prep_rollouts(device="gpu" if use_gpu else "cpu")
    save_owner_training_state(dest.parent, _maac_optimizer_specs(model), backend="external/MAAC")


def _maac_optimizer_specs(model):
    return [
        {
            "owner": "maac_critic",
            "module": getattr(model, "critic", None),
            "optimizer": getattr(model, "critic_optimizer", None),
        }
    ] + [
        {
            "owner": f"maac_agent{agent_index}_policy",
            "module": getattr(agent, "policy", None),
            "optimizer": getattr(agent, "policy_optimizer", None),
        }
        for agent_index, agent in enumerate(getattr(model, "agents", []) or [])
    ]


def _action_size(space) -> int:
    """Flat size of a MAAC action: n of a Discrete, sum of the branches of a MultiDiscrete (D-M3-9)."""
    nvec = getattr(space, "nvec", None)
    return int(sum(int(v) for v in nvec)) if nvec is not None else int(space.n)


# D-M3-32: per-branch temperature 1/reward_scale; joint 1/(reward_scale*K).
def maac_reward_normalization(replay_buffer, *, reward_scale: float, norm_rews: bool,
                              entropy_branches: Optional[Sequence[int]] = None) -> dict:
    """WP-ALG (Dec-POMDP audit item 6): the author standardizes every sampled reward with the mean and std of the
    whole filled replay (external/MAAC/utils/buffer.py sample); both move while the replay fills.

    With log pi / K (WP-ALG item 5) the temperature is per branch: alpha = 1 / reward_scale on standardized rewards,
    i.e. std / reward_scale in reward units (``entropy_weight_per_branch_by_agent``). Over an agent's joint policy of
    K branches it is alpha / K (``joint_entropy_temperature_by_agent``, standardized units), so it differs between
    agents with different equipment counts.
    """
    filled = int(getattr(replay_buffer, "filled_i", 0) or 0)
    branches = [max(1, int(k)) for k in (entropy_branches or [1]*len(replay_buffer.rew_buffs))]
    joint = [1.0 / (float(reward_scale) * k) for k in branches]
    if not filled:
        return {"replay_filled": 0, "reward_mean_by_agent": None, "reward_std_by_agent": None,
                "entropy_weight_per_branch_by_agent": None, "joint_entropy_temperature_by_agent": joint}
    means = [float(np.mean(buf[:filled])) for buf in replay_buffer.rew_buffs]
    stds = [float(np.std(buf[:filled])) for buf in replay_buffer.rew_buffs]
    weight = [(sd if norm_rews else 1.0) / float(reward_scale) for sd in stds]
    return {"replay_filled": filled, "reward_mean_by_agent": means, "reward_std_by_agent": stds,
            "entropy_weight_per_branch_by_agent": weight, "joint_entropy_temperature_by_agent": joint}


# D-M3-30: time-limit truncation stored as done 0.
def maac_push_transition(replay_buffer, obs, agent_actions, rewards, next_obs, dones, infos) -> None:
    """WP-ALG item 3 (Pardo et al. 2018): the end of the split is a time limit; the transition keeps its real final
    observation (the env does not auto-reset) and done 0 (``terminal_flags``), so the soft target bootstraps."""
    replay_buffer.push(obs, agent_actions, rewards, next_obs, terminal_flags(dones, infos))


# Hyperparameters AttentionSAC.init_from_save takes from the saved init_dict instead of the command line.
MAAC_SAVED_HYPERPARAMETERS = {"gamma": "gamma", "tau": "tau", "reward_scale": "reward_scale", "pi_lr": "pi_lr",
                              "q_lr": "q_lr", "pol_hidden_dim": "hidden_size", "critic_hidden_dim": "hidden_size",
                              "attend_heads": "attend_heads"}


# D-M3-35: init_from_save refuses differing hyperparameters.
def maac_require_loaded_hyperparameters(model, args) -> None:
    """WP-ALG audit M4: a heuristic resume (init_from_save) continues with the SAVED gamma, tau, reward scale and rates;
    a command line that asks for other values is refused instead of being silently ignored."""
    init = dict(getattr(model, "init_dict", {}) or {})
    differing = {key: (init.get(key), getattr(args, arg)) for key, arg in MAAC_SAVED_HYPERPARAMETERS.items()
                 if key in init and init.get(key) != getattr(args, arg)}
    if differing:
        raise episode_resume.EpisodeResumeError(
            f"the MAAC checkpoint was trained with other hyperparameters (saved, requested): {differing}")


def maac_episode_diagnostics(model, *, training_episode: int, replay_buffer=None, reward_scale: float = 100.0,
                             norm_rews: bool = True) -> dict:
    """Mean entropy per branch of every agent over the episode's policy updates (AttentionSAC.pop_branch_entropy)."""
    rows = model.pop_branch_entropy() if hasattr(model, "pop_branch_entropy") else []
    by_agent = [float(np.mean(column)) for column in zip(*rows)] if rows else None
    normalization = ({} if replay_buffer is None else
                     maac_reward_normalization(replay_buffer, reward_scale=reward_scale, norm_rews=norm_rews,
                                               entropy_branches=getattr(model, "entropy_branches", None)))
    return {
        **normalization,
        "algorithm": "MAAC", "phase": "train", "training_episode": int(training_episode),
        "env_episode": int(training_episode) - 1, "policy_updates": len(rows),
        "branch_entropy_mean_by_agent": by_agent,
        "branch_entropy_mean": float(np.mean(by_agent)) if by_agent else None,
        "entropy_branches": list(getattr(model, "entropy_branches", []) or []),
    }


def main() -> int:
    args = parse_args()
    # WP-ALG audit A1: fingerprints of the arguments as given (the launcher later rewrites --episodes and
    # --buffer-length) and of the code and dataset; an exact resume must match both.
    exact_run = episode_resume.run_fingerprint(args)
    exact_code = episode_resume.code_fingerprint("MAAC", args.schema_path)
    ensure_project_paths()
    add_external_path("MAAC")
    # The MAAC repo has top-level ``utils`` and ``algorithms`` names. Remove
    # earlier modules with those names so imports resolve to external/MAAC.
    import sys

    sys.modules.pop("utils", None)
    sys.modules.pop("algorithms", None)
    sys.path[:] = [
        entry for entry in sys.path
        if not entry.replace("\\", "/").rstrip("/").endswith("/uc3m")
    ]
    from algorithms.attention_sac import AttentionSAC
    from utils.buffer import ReplayBuffer

    output_dir = resolve_output_dir(args.output_dir, "maac", args.scenario, args.seed)
    artifact_dirs = ensure_artifact_layout(output_dir)

    target_episodes = int(args.episodes)
    exact_checkpoint = None
    if args.resume_exact:
        # SPEC-015 D-M3-14: only a verified episode checkpoint resumes; the heuristic plan is never consulted.
        exact_checkpoint = maac_exact_resume.load_checkpoint(output_dir, run=exact_run, code=exact_code)
        exact_completed = int(exact_checkpoint["episode"])
        resume_plan = {
            "active": exact_completed > 0,
            "mode": "exact",
            "algorithm": "MAAC",
            "target_episodes": target_episodes,
            "completed_episodes": exact_completed,
            "remaining_episodes": max(0, target_episodes - exact_completed),
            "maac_checkpoint": None,
            "maac_start_episode": exact_completed,
            "note": "exact_resume_from_episode_checkpoint",
            "checkpoint_saved_at": exact_checkpoint["manifest"].get("saved_at"),
        }
        args.episodes = int(resume_plan["remaining_episodes"])
        print(
            f"[maac] EXACT RESUME ep {exact_completed}/{target_episodes} -> {args.episodes} remaining",
            flush=True,
        )
    else:
        # A new or heuristically resumed attempt starts its own episode checkpoints: chunks of an earlier
        # attempt would describe a buffer this one does not have.
        episode_resume.clear_episode_checkpoints(output_dir)
        resume_plan = discover_job_resume_plan(
            output_dir,
            algorithm="maac",
            target_episodes=int(args.episodes),
            episode_time_steps=args.episode_time_steps,
            allow_resume=bool(getattr(args, "resume", True)),
        )
        episode_resume.refuse_heuristic_resume_with_providers(resume_plan)   # WP-ALG audit M4
    if resume_plan.get("active") and not args.resume_exact:
        args.episodes = int(resume_plan["remaining_episodes"])
        print(
            f"[maac] RESUME ep {resume_plan['completed_episodes']}/{resume_plan['target_episodes']} "
            f"-> {args.episodes} remaining",
            flush=True,
        )
    write_job_resume_manifest(output_dir, resume_plan)

    # Resume offset injected via the adapter constructor (same pattern as HAPPO) so the
    # live-progress/CSV adapter continues from the resumed episode instead of ep1.
    maac_resume_completed = (
        int(resume_plan["completed_episodes"]) if resume_plan.get("active") else 0
    )
    env = CityLearnMAACVecEnv(
        schema_path=args.schema_path,
        scenario=args.scenario,
        seed=args.seed,
        episode_time_steps=args.episode_time_steps,
        action_bins=args.action_bins,
        discrete_action_mode=args.discrete_action_mode,
        algorithm="MAAC",
        live_progress_path=str(output_dir / "live_progress.json"),
        live_progress_interval=args.live_progress_interval,
        trace_record_interval=args.trace_record_interval,
        trace_detail=args.trace_detail,
        normalize_observations=args.normalize_observations,
        resume_completed_episodes=maac_resume_completed,
    )

    logger = NoOpLogger()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gpu_runtime = configure_torch_runtime(
        torch,
        use_cuda=args.cuda,
        torch_threads=args.torch_threads,
        gpu_profile=args.gpu_profile,
        cuda_memory_fraction=args.cuda_memory_fraction,
    )
    use_gpu = bool(gpu_runtime["cuda_enabled"])

    if env.adapter.n_discrete_actions > int(args.max_discrete_actions):
        raise MemoryError(
            "MAAC discrete action space is too large: "
            f"{env.adapter.n_discrete_actions} > {args.max_discrete_actions}. "
            "Use --discrete-action-mode axis for CityLearn multi-actuator actions, "
            "or reduce action bins."
        )

    model = AttentionSAC.init_from_env(
        env,
        tau=args.tau,
        pi_lr=args.pi_lr,
        q_lr=args.q_lr,
        gamma=args.gamma,
        pol_hidden_dim=args.hidden_size,
        critic_hidden_dim=args.hidden_size,
        attend_heads=args.attend_heads,
        reward_scale=args.reward_scale,
    )
    effective_buffer_length = _effective_maac_buffer_length(
        args.buffer_length,
        target_episodes=target_episodes,
        episode_time_steps=args.episode_time_steps,
    )
    if effective_buffer_length != int(args.buffer_length):
        print(
            f"[maac] buffer-length capped {args.buffer_length} -> {effective_buffer_length} "
            f"(target {target_episodes} ep x {args.episode_time_steps} steps)",
            flush=True,
        )
        args.buffer_length = effective_buffer_length

    if resume_plan.get("active") and resume_plan.get("maac_checkpoint"):
        model = AttentionSAC.init_from_save(str(resume_plan["maac_checkpoint"]), load_critic=True)
        maac_require_loaded_hyperparameters(model, args)
        print(f"[maac] Loaded {resume_plan['maac_checkpoint']}", flush=True)
        model.prep_training(device="gpu" if use_gpu else "cpu")
    training_state_resume = None
    if resume_plan.get("active") and resume_plan.get("maac_checkpoint"):
        training_state_resume = restore_owner_training_state(
            Path(str(resume_plan["maac_checkpoint"])).parent, _maac_optimizer_specs(model)
        )
    finite_optimizer_guard = install_finite_optimizer_step_guard(
        _maac_optimizer_specs(model),
        output_dir / "data" / "maac_finite_gradient_guard.jsonl",
    )
    maac_start_episode = int(resume_plan.get("maac_start_episode") or 0) if resume_plan.get("active") else 0
    replay_buffer = ReplayBuffer(
        args.buffer_length,
        model.nagents,
        [space.shape[0] for space in env.observation_space],
        [_action_size(space) for space in env.action_space],
    )

    t = 0
    # Transitions pushed into the buffer over the whole attempt (slot = number % max_steps, see
    # maac_exact_resume); with one environment it equals t.
    replay_total = 0
    maac_exact_resume.register_env_providers(episode_resume.register_state_provider, env)
    exact_config = {
        "buffer_max_steps": int(replay_buffer.max_steps),
        "nagents": int(model.nagents),
        "obs_dims": [int(space.shape[0]) for space in env.observation_space],
        "action_sizes": [_action_size(space) for space in env.action_space],
        "episode_time_steps": int(args.episode_time_steps),
        "target_episodes": int(target_episodes),
        "batch_size": int(args.batch_size),
        "steps_per_update": int(args.steps_per_update),
        "num_updates": int(args.num_updates),
        "norm_rews": bool(args.norm_rews),
        "seed": int(args.seed),
        "scenario": str(args.scenario),
        "num_envs": int(env.num_envs),
    }
    exact_resume_info = None
    if exact_checkpoint is not None:
        counters = dict(exact_checkpoint["counters"])
        if counters.get("config") != exact_config:
            raise episode_resume.EpisodeResumeError(
                f"MAAC checkpoint config {counters.get('config')} differs from this attempt {exact_config}"
            )
        # Networks first, then optimizers, providers and (last) RNG; nothing below draws random numbers
        # before the first env.reset of the remaining episodes.
        restored_networks = maac_exact_resume.load_model_modules(model, exact_checkpoint["modules"])
        common = episode_resume.restore_common(exact_checkpoint, _maac_optimizer_specs(model))
        indices = maac_exact_resume.rebuild_replay_buffer(
            replay_buffer, exact_checkpoint["replay_chunks"], total_transitions=int(counters["replay_total"])
        )
        if indices != {"filled_i": int(counters["filled_i"]), "curr_i": int(counters["curr_i"])}:
            raise episode_resume.EpisodeResumeError(f"rebuilt buffer indices {indices} differ from {counters}")
        # SPEC-015 D-M3-23: the buffer holds the transitions now; the decompressed chunks were a second copy
        # of the replay kept for the whole run, beyond the attempt's RAM reservation.
        exact_checkpoint.pop("replay_chunks", None)
        t = int(counters["t"])
        replay_total = int(counters["replay_total"])
        model.niter = int(counters["niter"])
        exact_resume_info = {**common, "networks": restored_networks, "buffer": indices, "t": t,
                             "niter": model.niter}
    elif getattr(args, "init_weights_from", None):
        # SPEC-015 D-M3-69: start from the networks of the frozen HPO configuration (fresh optimizers and replay)
        initial_weights_info = episode_resume.install_initial_weights(
            maac_exact_resume.model_modules(model),
            episode_resume.load_initial_weights(args.init_weights_from, algorithm="MAAC"))
        exact_resume_info = {"initial_weights": {**initial_weights_info, "decision": "D-M3-69"}}
        print(f"[maac] initial weights from {initial_weights_info['source']} "
              f"(episode {initial_weights_info['source_episode']})", flush=True)
    # Width of each one-hot action block, so a chunk stores level indices (D-M3-9 grid: LEVELS per equipment;
    # discrete modes: one block of the whole width).
    replay_action_levels = None
    if args.discrete_action_mode == "grid":
        from citylearn.v3.action_grid import LEVELS as replay_action_levels
    exact_checkpoints_enabled = True
    exact_checkpoint_error = None
    report = citylearn_v3_training_report(None)
    artifacts = {}
    hyperparameters = {
        "episodes": args.episodes,
        "episode_length": args.episode_time_steps,
        "action_bins": args.action_bins,
        "discrete_action_mode": args.discrete_action_mode,
        "discrete_action_metadata": env.adapter.discrete_action_metadata,
        "max_discrete_actions": args.max_discrete_actions,
        "n_discrete_actions": env.adapter.n_discrete_actions,
        # D03: each agent's own action space and the equipment every action moves.
        "agent_action_sizes": [_action_size(space) for space in env.action_space],
        "discrete_action_map": env.adapter.discrete_action_map(),
        "batch_size": args.batch_size,
        "buffer_length": args.buffer_length,
        "steps_per_update": args.steps_per_update,
        "num_updates": args.num_updates,
        "hidden_size": args.hidden_size,
        "attend_heads": args.attend_heads,
        "pi_lr": args.pi_lr,
        "q_lr": args.q_lr,
        "tau": args.tau,
        "gamma": args.gamma,
        "reward_scale": args.reward_scale,
        "norm_rews": args.norm_rews,
        "torch_threads": args.torch_threads,
        "live_progress_interval": args.live_progress_interval,
        "live_heartbeat_seconds": args.live_heartbeat_seconds,
        "cuda": use_gpu,
        "gpu_runtime": gpu_runtime,
        "algorithm_family": "MADRL",
        "critic": "multi-agent attention critic",
        "entropy_per_branch": "log_pi / K in the soft target and the policy loss (WP-ALG item 5)",
        "time_limit_bootstrap": "end of the split stored with done 0 (WP-ALG item 3)",
        "critic_input": "attention critic over every agent's own observation and action (Iqbal and Sha 2019); "
                        "it does not read CityLearnDecPOMDPEnv.state()",
        "entropy_temperature": "per branch alpha = 1/reward_scale on standardized rewards; joint alpha/K per agent; "
                               "the soft target subtracts it outside gamma (author's r + gamma Q' - alpha log pi')",
        **action_semantics("MAAC", env.adapter),
        "algorithm_diagnostics": "data/algorithm_diagnostics.jsonl",
        "reward_function": "citylearn.v3.reward.CityLearnV3MADRLRewardFunction",
        "reward_profile": "MAAC",
        "reward_metadata": env.adapter.reward_metadata,
        "finite_optimizer_step_guard": finite_optimizer_guard,
        "job_resume": resume_plan,
        "training_state_resume": training_state_resume,
        "maac_start_episode": maac_start_episode,
        "target_episodes": target_episodes,
        "exact_resume": exact_resume_info,
    }
    heartbeat_stop = None
    heartbeat_thread = None
    run_error: BaseException | None = None
    try:
        heartbeat_stop, heartbeat_thread = start_live_progress_heartbeat(
            env.adapter,
            args.live_heartbeat_seconds,
            active_stage="maac_backend_training",
            initial_stage="maac_backend_starting",
            note="MAAC backend is collecting transitions or updating attention critics and policies.",
        )
        # Per-episode checkpoints already persist progress; additionally salvage and
        # write artifacts on any failure so a late crash never discards real progress.
        ckpt_interval_s = int(getattr(args, "checkpoint_interval_seconds", 0) or 0)
        last_ckpt_time = time.monotonic()
        latest_ckpt_path = artifact_dirs["checkpoints"] / "checkpoint_latest.pt"
        try:
            for episode in range(maac_start_episode, maac_start_episode + args.episodes):
                obs = env.reset()
                model.prep_rollouts(device="gpu" if use_gpu else "cpu")
                episode_first_transition = replay_total

                for _step in range(args.episode_time_steps):
                    torch_obs = [
                        Variable(torch.Tensor(np.vstack(obs[:, agent_i])), requires_grad=False)
                        for agent_i in range(model.nagents)
                    ]
                    if use_gpu:
                        torch_obs = [item.cuda() for item in torch_obs]

                    torch_agent_actions = model.step(torch_obs, explore=True)
                    agent_actions = [action.data.cpu().numpy() for action in torch_agent_actions]
                    env_actions = [[action[i] for action in agent_actions] for i in range(env.num_envs)]
                    next_obs, rewards, dones, infos = env.step(env_actions)
                    # WP-ALG item 3 (Pardo et al. 2018): the end of the split is a time limit; the transition keeps
                    # its real final observation (the env does not auto-reset) and done 0, so the target bootstraps.
                    maac_push_transition(replay_buffer, obs, agent_actions, rewards, next_obs, dones, infos)
                    replay_total += int(obs.shape[0])
                    obs = next_obs
                    t += env.num_envs

                    if len(replay_buffer) >= args.batch_size and (t % args.steps_per_update) < env.num_envs:
                        model.prep_training(device="gpu" if use_gpu else "cpu")
                        for _ in range(args.num_updates):
                            sample = replay_buffer.sample(args.batch_size, to_gpu=use_gpu, norm_rews=args.norm_rews)
                            model.update_critic(sample, logger=logger)
                            model.update_policies(sample, logger=logger)
                            model.update_all_targets()
                        model.prep_rollouts(device="gpu" if use_gpu else "cpu")

                    if ckpt_interval_s > 0 and (time.monotonic() - last_ckpt_time) >= ckpt_interval_s:
                        try:
                            _save_maac_checkpoint(model, latest_ckpt_path, use_gpu=use_gpu)
                            last_ckpt_time = time.monotonic()
                        except Exception as ckpt_exc:  # noqa: BLE001 - never abort training on a salvage save
                            print(f"[maac] rolling checkpoint save failed: {ckpt_exc}", flush=True)

                    if np.all(dones):
                        break

                # WP-ALG item 9: entropy per branch of this episode's policy updates (before its checkpoint).
                append_algorithm_diagnostics(output_dir, maac_episode_diagnostics(
                    model, training_episode=episode + 1, replay_buffer=replay_buffer,
                    reward_scale=float(args.reward_scale), norm_rews=bool(args.norm_rews)))
                try:
                    _save_maac_checkpoint(
                        model,
                        artifact_dirs["checkpoints"] / f"checkpoint_episode_{episode + 1}.pt",
                        use_gpu=use_gpu,
                    )
                except Exception as ckpt_exc:  # noqa: BLE001 - Drive FUSE must not abort the run
                    print(
                        f"[maac] episode checkpoint save failed (ep {episode + 1}): {ckpt_exc}",
                        flush=True,
                    )
                # SPEC-015 D-M3-14: the exact state at this boundary, saved after the episode's series
                # (flushed by the adapter at its last step) and model files, as the rewind expects.
                if exact_checkpoints_enabled:
                    try:
                        episode_resume.save_episode_checkpoint(
                            output_dir,
                            algorithm="MAAC",
                            episode=episode + 1,
                            modules=maac_exact_resume.model_modules(model),
                            optimizer_specs=_maac_optimizer_specs(model),
                            counters={
                                "episode": episode + 1,
                                "t": t,
                                "niter": int(model.niter),
                                "replay_total": replay_total,
                                "filled_i": int(replay_buffer.filled_i),
                                "curr_i": int(replay_buffer.curr_i),
                                "config": exact_config,
                                # MAAC explores by sampling its categorical policies with the torch RNG
                                # (explore=True); it has no epsilon or noise schedule to store.
                                "exploration": "policy_sampling_torch_rng",
                                **episode_resume.fingerprint_counters(exact_run, exact_code),
                            },
                            replay_chunk=maac_exact_resume.replay_chunk(
                                replay_buffer, episode_first_transition, replay_total,
                                action_levels=replay_action_levels,
                            ),
                            replay_keep_last=maac_exact_resume.replay_keep_last(
                                replay_buffer.max_steps, args.episode_time_steps
                            ),
                        )
                    except Exception as resume_exc:  # noqa: BLE001 - keep training; resume falls back to the last good manifest
                        # The previous manifest stays valid (rewind cuts artifacts back to it); later
                        # episodes are not checkpointed, since their chunks would leave this one out.
                        exact_checkpoints_enabled = False
                        exact_checkpoint_error = f"ep {episode + 1}: {type(resume_exc).__name__}: {resume_exc}"
                        hyperparameters["exact_resume_checkpoint_error"] = exact_checkpoint_error
                        print(f"[maac] exact-resume checkpoint failed ({exact_checkpoint_error})", flush=True)
                last_ckpt_time = time.monotonic()
        except Exception as exc:  # noqa: BLE001 - salvage on any training failure
            run_error = exc
            traceback.print_exc()
            print(
                f"[maac] training loop raised {type(exc).__name__}: {exc}. "
                "Salvaging trained model and writing artifacts so progress is not lost.",
                flush=True,
            )
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

        try:
            model.prep_rollouts(device="cpu")
        except Exception:
            pass
        try:
            env.adapter.write_live_heartbeat(
                stage="maac_backend_finished",
                note="MAAC backend runner finished; writing final artifacts.",
            )
        except Exception:
            pass
        try:
            _save_maac_checkpoint(model, artifact_dirs["checkpoints"] / "model.pt", use_gpu=False)
        except Exception as exc:  # noqa: BLE001 - never let checkpointing abort finalization
            print(f"[maac] final model.save failed: {exc}", flush=True)
        if run_error is not None:
            hyperparameters["run_completed_with_salvage"] = True
            hyperparameters["run_error"] = f"{type(run_error).__name__}: {run_error}"
        try:
            report = citylearn_v3_training_report(env)
        except Exception as exc:  # noqa: BLE001 - keep fallback report
            print(f"[maac] training report failed, using fallback report: {exc}", flush=True)
        try:
            artifacts = write_training_artifacts(
                output_dir=output_dir,
                algorithm="MAAC",
                backend="external/MAAC",
                args=args,
                report=report,
                candidate=env,
                hyperparameters=hyperparameters,
                extra={
                    "episodes": args.episodes,
                    "environment_steps": t,
                },
            )
        except Exception as exc:  # noqa: BLE001 - guarantee a results.json regardless
            print(
                f"[maac] write_training_artifacts failed ({type(exc).__name__}: {exc}); "
                "writing minimal salvage results.json.",
                flush=True,
            )
            write_minimal_results_json(
                output_dir=output_dir,
                algorithm="MAAC",
                backend="external/MAAC",
                args=args,
                hyperparameters=hyperparameters,
                report=report,
                error=exc,
            )
    finally:
        stop_live_progress_heartbeat(heartbeat_stop, heartbeat_thread)
        env.close()

    if run_error is not None:
        hyperparameters["run_completed_with_salvage"] = True
        hyperparameters["run_error"] = f"{type(run_error).__name__}: {run_error}"
    elif not job_counts_as_launcher_complete(output_dir, target_episodes=target_episodes):
        hyperparameters["run_incomplete"] = True

    write_training_summary(
        output_dir,
        {
            "algorithm": "MAAC",
            "algorithm_family": "MADRL",
            "backend": "external/MAAC",
            "scenario": args.scenario,
            "seed": args.seed,
            "episode_time_steps": args.episode_time_steps,
            "episodes": args.episodes,
            "action_bins": args.action_bins,
            "discrete_action_mode": args.discrete_action_mode,
            "discrete_action_metadata": env.adapter.discrete_action_metadata,
            "n_discrete_actions": env.adapter.n_discrete_actions,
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
    if run_error is not None:
        return 1
    if not job_counts_as_launcher_complete(output_dir, target_episodes=target_episodes):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
