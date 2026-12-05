# Decisions implemented here (governance/decision_traceability.yaml):
#   D-M3-14: exact resume of an interrupted attempt at its last completed episode
"""MAAC state at an episode boundary for the exact resume of SPEC-015 D-M3-14 (factura_v17).

``episode_resume`` stores the generic parts (optimizers by owner, RNG, providers, manifest). This module adds
what only the MAAC launcher knows:

- the modules of ``AttentionSAC``: the attention critic, its target and every agent's policy and target
  policy (their BatchNorm running statistics are buffers of these state dicts);
- the replay transitions an episode pushed into ``external/MAAC/utils/buffer.py`` ``ReplayBuffer``, and the
  rebuild of that buffer slot by slot;
- the environment-side state that numpy/torch/python global RNG do not cover: the CityLearn
  ``EpisodeTracker`` index, which selects the episode's time window (``episode % len(splits)``) and seeds the
  unconnected-EV drift generator (``RandomState(random_seed + episode)``, citylearn/citylearn.py reset), and
  the adapter's reporting accumulators, so the attempt's results describe one run.

Ring semantics: the launcher pushes one transition at a time (``CityLearnMAACVecEnv.num_envs == 1``), so
``ReplayBuffer.push`` never takes its ``np.roll`` branch (``curr_i`` returns to 0 as soon as it reaches
``max_steps``). Transition ``n`` of the attempt (0-based) therefore lives in slot ``n % max_steps``,
``filled_i = min(n_total, max_steps)`` and ``curr_i = n_total % max_steps``. A chunk records its first
transition number, so the rebuild writes every kept transition to the same slot it had.

Size: a chunk drops ``next_obs`` when it equals ``obs`` shifted by one row plus the episode's last next
observation, and stores one-hot actions as level indices (both exact, checked bit for bit before saving;
full arrays are kept otherwise).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

import episode_resume

FIELDS = ("obs", "acs", "rews", "next_obs", "dones")
_BUFFER_ATTRS = {"obs": "obs_buffs", "acs": "ac_buffs", "rews": "rew_buffs",
                 "next_obs": "next_obs_buffs", "dones": "done_buffs"}


class MAACExactResumeError(RuntimeError):
    """The stored MAAC state cannot reproduce the uninterrupted run."""


def load_checkpoint(output_dir, *, run, code):
    """The verified checkpoint of an interrupted MAAC attempt (WP-ALG audit A1).

    ``run`` is ``episode_resume.run_fingerprint(args)`` taken before the launcher rewrites any argument and ``code``
    ``episode_resume.code_fingerprint('MAAC', schema_path)``: a resume with other arguments, other learner or
    environment code or another dataset is refused before anything is built.
    """
    checkpoint = episode_resume.load_episode_checkpoint(output_dir, algorithm='MAAC')
    if checkpoint is None:
        raise episode_resume.EpisodeResumeError(
            f'{episode_resume.RESUME_FLAG} requires {episode_resume.resume_root(output_dir)}/{episode_resume.MANIFEST}')
    episode_resume.verify_fingerprints(checkpoint, run=run, code=code)
    return checkpoint


def model_modules(model) -> Dict[str, Any]:
    """Every network of an AttentionSAC whose parameters or buffers evolve during training."""
    modules: Dict[str, Any] = {"critic": model.critic, "target_critic": model.target_critic}
    for index, agent in enumerate(model.agents):
        modules[f"agent{index}_policy"] = agent.policy
        modules[f"agent{index}_target_policy"] = agent.target_policy
    return modules


def load_model_modules(model, stored: Mapping[str, Mapping[str, Any]]) -> List[str]:
    """Load the stored state dicts strictly; a missing or extra network refuses the resume."""
    live = model_modules(model)
    if set(live) != set(stored):
        raise MAACExactResumeError(f"checkpoint networks {sorted(stored)} do not match the model {sorted(live)}")
    for name, module in live.items():
        module.load_state_dict(stored[name], strict=True)
    return sorted(live)


def replay_keep_last(max_steps: int, episode_steps: int) -> int:
    """Chunks needed so the kept transitions cover every slot of the buffer (one more for a partial chunk)."""
    return int(math.ceil(int(max_steps)/max(1, int(episode_steps)))) + 1


def replay_chunk(buffer, start: int, end: int, *, action_levels: Optional[int] = None) -> Dict[str, np.ndarray]:
    """The transitions ``start..end-1`` of the attempt still in ``buffer``, in their stored dtypes.

    The returned chunk is compact (``compact_chunk``) only where its expansion equals the buffer rows bit for
    bit; otherwise the full arrays are returned.
    """
    start, end = int(start), int(end)
    first = max(start, end - int(buffer.max_steps))
    slots = np.arange(first, end, dtype=np.int64) % int(buffer.max_steps)
    chunk: Dict[str, np.ndarray] = {"first_transition": np.asarray(first, dtype=np.int64),
                                    "end_transition": np.asarray(end, dtype=np.int64)}
    for agent in range(int(buffer.num_agents)):
        for field, attr in _BUFFER_ATTRS.items():
            chunk[f"{field}_{agent}"] = np.array(getattr(buffer, attr)[agent][slots], copy=True)
    compact = compact_chunk(chunk, int(buffer.num_agents), action_levels=action_levels)
    expanded = expand_chunk(compact, int(buffer.num_agents))
    if set(expanded) != set(chunk) or not all(
            expanded[k].dtype == chunk[k].dtype and np.array_equal(expanded[k], chunk[k]) for k in chunk):
        return chunk
    return compact


def _onehot(indices: np.ndarray, levels: int, dtype) -> np.ndarray:
    rows = np.eye(int(levels), dtype=dtype)[indices]
    return rows.reshape(indices.shape[0], -1)


def compact_chunk(chunk: Mapping[str, np.ndarray], num_agents: int, *,
                  action_levels: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Drop the fields of a chunk that are exact functions of others.

    - ``next_obs``: the launcher pushes ``(obs, ..., next_obs)`` and then sets ``obs = next_obs``, so inside one
      episode ``next_obs[t]`` is the very array that becomes ``obs[t + 1]``; only the last row is kept.
    - ``acs``: MAAC stores one-hot blocks of ``action_levels`` per equipment (grid mode) or one one-hot row
      (discrete mode, ``action_levels`` None = the whole width); only the chosen level index (uint8) is kept.

    Every replacement is rebuilt and compared bit for bit with the stored rows; where it differs the full
    array stays.
    """
    out = dict(chunk)
    for agent in range(int(num_agents)):
        obs, nxt = chunk[f"obs_{agent}"], chunk[f"next_obs_{agent}"]
        if len(obs) == 0:
            continue
        last = np.array(nxt[-1:], copy=True)
        rebuilt = np.concatenate([obs[1:], last], axis=0)
        if rebuilt.dtype == nxt.dtype and np.array_equal(rebuilt, nxt):
            del out[f"next_obs_{agent}"]
            out[f"next_obs_last_{agent}"] = last
        acs = chunk[f"acs_{agent}"]
        levels = int(action_levels or acs.shape[1])
        if acs.ndim == 2 and 1 < levels <= 256 and acs.shape[1] % levels == 0:
            blocks = acs.reshape(acs.shape[0], acs.shape[1]//levels, levels)
            indices = blocks.argmax(axis=2).astype(np.uint8)
            if np.array_equal(_onehot(indices, levels, acs.dtype), acs):
                del out[f"acs_{agent}"]
                out[f"acs_level_{agent}"] = indices
                out[f"acs_onehot_{agent}"] = np.asarray([levels], dtype=np.int64)
                out[f"acs_dtype_{agent}"] = np.zeros(0, dtype=acs.dtype)
    return out


def expand_chunk(arrays: Mapping[str, np.ndarray], num_agents: int) -> Dict[str, np.ndarray]:
    """The full rows of a chunk stored by ``compact_chunk``."""
    out = dict(arrays)
    for agent in range(int(num_agents)):
        key = f"next_obs_last_{agent}"
        if key in arrays:
            out[f"next_obs_{agent}"] = np.concatenate([arrays[f"obs_{agent}"][1:], arrays[key]], axis=0)
            del out[key]
        if f"acs_level_{agent}" in arrays:
            out[f"acs_{agent}"] = _onehot(arrays[f"acs_level_{agent}"], int(arrays[f"acs_onehot_{agent}"][0]),
                                          arrays[f"acs_dtype_{agent}"].dtype)
            for extra in ("acs_level_", "acs_onehot_", "acs_dtype_"):
                del out[f"{extra}{agent}"]
    return out


def rebuild_replay_buffer(buffer, chunks: Sequence[Mapping[str, Any]], *, total_transitions: int) -> Dict[str, int]:
    """Write the kept chunks back into an empty ``buffer`` and set its indices; fail closed on any gap."""
    total = int(total_transitions)
    max_steps = int(buffer.max_steps)
    if int(buffer.filled_i) != 0 or int(buffer.curr_i) != 0:
        raise MAACExactResumeError("the replay buffer must be empty before its rebuild")
    covered_from = None
    covered_to = None
    for entry in chunks:
        arrays = expand_chunk(entry["arrays"] if "arrays" in entry else entry, int(buffer.num_agents))
        first, end = int(arrays["first_transition"]), int(arrays["end_transition"])
        if covered_to is not None and first > covered_to:
            raise MAACExactResumeError(f"replay chunks leave transitions {covered_to}..{first - 1} out")
        covered_from = first if covered_from is None else min(covered_from, first)
        covered_to = end if covered_to is None else max(covered_to, end)
        slots = np.arange(first, end, dtype=np.int64) % max_steps
        for agent in range(int(buffer.num_agents)):
            for field, attr in _BUFFER_ATTRS.items():
                values = arrays[f"{field}_{agent}"]
                target = getattr(buffer, attr)[agent]
                if values.dtype != target.dtype or values.shape[1:] != target.shape[1:] or len(values) != len(slots):
                    raise MAACExactResumeError(f"replay chunk {field}_{agent} does not fit the buffer")
                target[slots] = values
    needed_from = max(0, total - max_steps)
    if total > 0 and (covered_to != total or covered_from is None or covered_from > needed_from):
        raise MAACExactResumeError(
            f"replay chunks cover {covered_from}..{covered_to} but the buffer holds {needed_from}..{total}")
    buffer.filled_i = min(total, max_steps)
    buffer.curr_i = total % max_steps
    return {"filled_i": int(buffer.filled_i), "curr_i": int(buffer.curr_i)}


def _tracker(env):
    core = getattr(env.adapter, "_cached_core_env", None)
    tracker = getattr(core, "episode_tracker", None)
    if tracker is None:
        raise MAACExactResumeError("the CityLearn core environment has no episode_tracker")
    return tracker


def get_episode_tracker_state(env) -> Dict[str, int]:
    return {"episode": int(_tracker(env).episode)}


def set_episode_tracker_state(env, state: Mapping[str, Any]) -> None:
    """Restore the episode index; ``reset`` then selects the same time window and EV drift seed."""
    tracker = _tracker(env)
    # EpisodeTracker keeps the index in a name-mangled attribute without a setter (citylearn/base.py).
    setattr(tracker, "_EpisodeTracker__episode", int(state["episode"]))
    if int(tracker.episode) != int(state["episode"]):
        raise MAACExactResumeError("the CityLearn episode index could not be restored")


# Adapter fields that accumulate across episodes and feed results.json/live_progress (reporting only).
ADAPTER_REPORT_FIELDS = (
    "_episode_reward_sums", "_episode_reward_mean_sums", "_episode_reward_counts",
    "_episode_reward_mean_counts", "_total_reward_sum", "_total_reward_mean_sum", "_total_reward_count",
    "_total_reward_mean_count", "completed_episode_count", "last_completed_episode",
    "last_completed_global_step", "last_completed_time_step", "last_completed_objectives",
    "last_completed_kpi_frame_rows", "last_completed_snapshot_error", "global_step", "reset_count",
)


def get_adapter_report_state(env) -> Dict[str, Any]:
    return {name: getattr(env.adapter, name) for name in ADAPTER_REPORT_FIELDS if hasattr(env.adapter, name)}


def set_adapter_report_state(env, state: Mapping[str, Any]) -> None:
    for name, value in state.items():
        if name in ADAPTER_REPORT_FIELDS:
            setattr(env.adapter, name, value)


def register_env_providers(register, env) -> List[str]:
    """Register the environment-side providers with ``episode_resume.register_state_provider``."""
    register("maac_citylearn_episode_tracker", lambda: get_episode_tracker_state(env),
             lambda state: set_episode_tracker_state(env, state))
    register("maac_adapter_report", lambda: get_adapter_report_state(env),
             lambda state: set_adapter_report_state(env, state))
    return ["maac_citylearn_episode_tracker", "maac_adapter_report"]
