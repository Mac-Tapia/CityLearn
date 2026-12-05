# Decisions implemented here (governance/decision_traceability.yaml):
#   D-M3-14: exact resume of an interrupted attempt at its last completed episode
"""Exact episode-boundary resume of the MATD3 launcher (SPEC-015 D-M3-14, factura_v17).

The external off-policy runner (``external/off-policy``, ``MPERunner``) is not edited: this module only reads
and writes the state of live runner, buffer and adapter objects from the launcher.

State an uninterrupted run carries across an episode boundary, and where each piece is captured:

- actor, critic and their target networks of every policy -> ``modules``;
- Adam moments of every actor and critic -> the launcher's owner specs (``matd3_optimizer_specs``);
- runner counters (``total_env_steps``, ``last_train_T`` = train-interval phase, ``last_save_T``,
  ``last_log_T``, ``last_eval_T``, ``last_hard_update_T``, ``total_train_steps``), the trainer's
  ``num_updates`` (TD3 delayed-actor phase), the carried observation (``runner.obs``/``share_obs``, the reset
  observation of the next episode) and the env-reset count -> ``counters``;
- every policy ring buffer -> one replay chunk per episode (absolute ring positions + stored float32 rows),
  plus ``current_i``/``filled_i`` per policy in ``counters``;
- adapter bookkeeping (episode counters, reward accumulators, incremental-CSV offsets) -> state provider
  ``matd3_adapter_state``;
- python/numpy/torch(+CUDA) generators -> ``episode_resume`` (restored last).

Not captured, with the reason: the exploration noise is Gaussian with a fixed std drawn from the torch
generator (``MADDPGPolicy.get_actions``, continuous branch; ``exploration`` schedules exist only for discrete
spaces and are stateless ``DecayThenFlatSchedule`` objects); ``beta_anneal`` is stateless and unused without
PER; ``train_infos``/``env_infos`` are logging buffers overwritten before the next log; CityLearn's episode
window and EV-drift generator are pure functions of the reset count and seed (``EpisodeTracker.next_episode``,
``CityLearnEnv.reset``), so they are reproduced by replaying the same number of resets and verified against
the stored carried observation.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

import episode_resume

ALGORITHM = 'MATD3'
ADAPTER_PROVIDER = 'matd3_adapter_state'
RUNNER_COUNTERS = ('total_env_steps', 'num_episodes_collected', 'total_train_steps', 'last_train_T',
                   'last_eval_T', 'last_save_T', 'last_log_T', 'last_hard_update_T')
BUFFER_FIELDS = ('obs', 'share_obs', 'acts', 'rewards', 'next_obs', 'next_share_obs', 'dones', 'dones_env',
                 'valid_transition')
AVAIL_FIELDS = ('avail_acts', 'next_avail_acts')
# Rows identical in every policy buffer (use_same_share_obs): stored once when they are equal.
SHARED_FIELDS = ('share_obs', 'next_share_obs', 'dones_env')
ADAPTER_SCALARS = ('global_step', 'reset_count', 'completed_episode_count', 'last_completed_episode',
                   'last_completed_global_step', 'last_completed_time_step', 'last_completed_objectives',
                   'last_completed_kpi_frame_rows', 'last_completed_snapshot_error',
                   '_episode_reward_sums', '_episode_reward_mean_sums', '_episode_reward_counts',
                   '_episode_reward_mean_counts', '_total_reward_sum', '_total_reward_mean_sum',
                   '_total_reward_count', '_total_reward_mean_count',
                   '_ts_flushed_count', '_trace_flushed_count', '_ts_fieldnames', '_trace_fieldnames')
# Test hooks of tests/contract/test_exact_resume_matd3.py (unset in every campaign run).
DUMP_REPLAY_ENV = 'MADRL_MATD3_DUMP_REPLAY'
TEST_BUFFER_FLOOR_ENV = 'MADRL_MATD3_TEST_BUFFER_FLOOR'


def load_checkpoint(output_dir, *, run, code):
    """The verified checkpoint of an interrupted MATD3 attempt (WP-ALG audit A1).

    ``run`` is ``episode_resume.run_fingerprint(args)`` taken before the launcher rewrites any argument and ``code``
    ``episode_resume.code_fingerprint('MATD3', schema_path)``: a resume with other arguments, other learner or
    environment code or another dataset is refused before anything is built.
    """
    checkpoint = episode_resume.load_episode_checkpoint(output_dir, algorithm='MATD3')
    if checkpoint is None:
        raise episode_resume.EpisodeResumeError(
            f'{episode_resume.RESUME_FLAG} requires {episode_resume.resume_root(output_dir)}/{episode_resume.MANIFEST}')
    episode_resume.verify_fingerprints(checkpoint, run=run, code=code)
    return checkpoint


def _fields(buffer) -> Sequence[str]:
    return BUFFER_FIELDS + (AVAIL_FIELDS if getattr(buffer, 'use_avail_acts', False) else ())


class ReplayTracker:
    """Counts the transitions every policy buffer receives, to cut one replay chunk per episode."""

    def __init__(self, runner):
        self.runner = runner
        self.buffers = runner.buffer.policy_buffers
        self.inserted = {p_id: 0 for p_id in self.buffers}
        for p_id, buffer in self.buffers.items():
            original = buffer.insert

            def counted(num_insert_steps, *args, _p_id=p_id, _original=original, **kwargs):
                result = _original(num_insert_steps, *args, **kwargs)
                self.inserted[_p_id] += int(num_insert_steps)
                return result

            buffer.insert = counted

    def start_episode(self) -> None:
        for p_id in self.inserted:
            self.inserted[p_id] = 0

    def positions(self, p_id: str, count: Optional[int] = None) -> np.ndarray:
        """Ring positions of the last ``count`` writes, oldest first (current_i is in 1..buffer_size)."""
        buffer = self.buffers[p_id]
        n = min(int(self.inserted[p_id] if count is None else count), int(buffer.buffer_size))
        return (np.arange(int(buffer.current_i) - n, int(buffer.current_i)) % int(buffer.buffer_size)).astype(np.int64)

    def chunk(self, *, warmup: bool = False) -> Dict[str, np.ndarray]:
        """Rows this episode left in every buffer, at their stored dtype.

        The warm-up chunk is the whole buffer content (it started empty): the last ``filled_i`` writes.
        """
        arrays: Dict[str, np.ndarray] = {}
        positions = {p_id: self.positions(p_id, int(b.filled_i) if warmup else None) for p_id, b in self.buffers.items()}
        first = next(iter(self.buffers))
        same_positions = all(np.array_equal(positions[p], positions[first]) for p in self.buffers)
        for name in SHARED_FIELDS:
            rows = {p: getattr(self.buffers[p], name)[positions[p]] for p in self.buffers}
            if same_positions and all(np.array_equal(rows[p], rows[first]) for p in self.buffers):
                arrays[f'shared__{name}'] = rows[first]
        for p_id, buffer in self.buffers.items():
            arrays[f'{p_id}__idx'] = positions[p_id]
            for name in _fields(buffer):
                if f'shared__{name}' not in arrays:
                    arrays[f'{p_id}__{name}'] = getattr(buffer, name)[positions[p_id]]
        return arrays

    def bookkeeping(self) -> Dict[str, Dict[str, int]]:
        return {p_id: {'current_i': int(b.current_i), 'filled_i': int(b.filled_i), 'buffer_size': int(b.buffer_size)}
                for p_id, b in self.buffers.items()}


def keep_last(chunk_sizes: Sequence[int], buffer_size: int) -> int:
    """Fewest most recent chunks whose rows cover every live buffer position (all while they fit)."""
    covered = 0
    for count, size in enumerate(reversed(list(chunk_sizes)), start=1):
        covered += int(size)
        if covered >= int(buffer_size):
            return count
    return max(1, len(chunk_sizes))


def rebuild_buffers(runner, chunks: Sequence[Mapping[str, Any]], bookkeeping: Mapping[str, Mapping[str, int]]) -> None:
    """Write every kept chunk back at its ring positions, in order (later writes overwrite, as the ring did)."""
    buffers = runner.buffer.policy_buffers
    if set(bookkeeping) != set(buffers):
        raise episode_resume.EpisodeResumeError(
            f'checkpoint buffers {sorted(bookkeeping)} do not match live policies {sorted(buffers)}')
    covered = {p_id: np.zeros(int(b.buffer_size), dtype=bool) for p_id, b in buffers.items()}
    for chunk in chunks:
        arrays = chunk['arrays']
        for p_id, buffer in buffers.items():
            idx = arrays[f'{p_id}__idx']
            for name in _fields(buffer):
                rows = arrays[f'shared__{name}'] if f'shared__{name}' in arrays else arrays[f'{p_id}__{name}']
                target = getattr(buffer, name)
                if rows.dtype != target.dtype or rows.shape[1:] != target.shape[1:]:
                    raise episode_resume.EpisodeResumeError(
                        f'{p_id}.{name}: stored {rows.dtype}{rows.shape} does not fit {target.dtype}{target.shape}')
                target[idx] = rows
            covered[p_id][idx] = True
    for p_id, buffer in buffers.items():
        state = bookkeeping[p_id]
        if int(state['buffer_size']) != int(buffer.buffer_size):
            raise episode_resume.EpisodeResumeError(
                f'{p_id}: buffer size {buffer.buffer_size} differs from the checkpoint {state["buffer_size"]}')
        buffer.current_i = int(state['current_i'])
        buffer.filled_i = int(state['filled_i'])
        if not covered[p_id][:buffer.filled_i].all():
            raise episode_resume.EpisodeResumeError(f'{p_id}: the kept replay chunks do not cover the live buffer')


def policy_modules(runner) -> Dict[str, Any]:
    modules: Dict[str, Any] = {}
    for p_id, policy in runner.policies.items():
        for part in ('actor', 'critic', 'target_actor', 'target_critic'):
            modules[f'{p_id}/{part}'] = getattr(policy, part)
    normalizers = getattr(runner.trainer, 'value_normalizer', None) or {}
    for p_id, normalizer in normalizers.items():
        modules[f'{p_id}/value_normalizer'] = normalizer
    return modules


def runner_counters(runner, tracker: ReplayTracker, *, episode: int, env_resets: int,
                    chunk_sizes: Sequence[int]) -> Dict[str, Any]:
    return {
        'episode': int(episode),
        'runner': {name: int(getattr(runner, name)) for name in RUNNER_COUNTERS},
        'finish_first_train_reset': bool(runner.finish_first_train_reset),
        'trainer_num_updates': {k: int(v) for k, v in dict(runner.trainer.num_updates).items()},
        'carried_obs': np.array(runner.obs, copy=True),
        'carried_share_obs': np.array(runner.share_obs, copy=True),
        'env_infos': {k: list(v) for k, v in dict(runner.env_infos).items()},
        'env_resets': int(env_resets),
        'buffers': tracker.bookkeeping(),
        'replay_chunk_sizes': [int(s) for s in chunk_sizes],
    }


def restore_runner(runner, counters: Mapping[str, Any]) -> None:
    for name in RUNNER_COUNTERS:
        setattr(runner, name, int(counters['runner'][name]))
    runner.finish_first_train_reset = bool(counters['finish_first_train_reset'])
    stored = counters['trainer_num_updates']
    if set(stored) != set(runner.trainer.num_updates):
        raise episode_resume.EpisodeResumeError('trainer policies differ from the checkpoint')
    runner.trainer.num_updates = {k: int(v) for k, v in stored.items()}
    runner.obs = np.array(counters['carried_obs'], copy=True)
    runner.share_obs = np.array(counters['carried_share_obs'], copy=True)
    runner.env_infos = {k: list(v) for k, v in counters['env_infos'].items()}


_INT = re.compile(r'^[+-]?\d+$')


def decode_cell(text: Any) -> Any:
    """Invert uc3m persistence._csv_safe for the scalar cells the adapter writes.

    None was written as '', bools as 'True'/'False', ints and floats with str() (a float's str round-trips
    exactly); anything else stays a string. Without this a restored 'False' is truthy and the run's audit
    counts every restored row as a finished episode.
    """
    if not isinstance(text, str):
        return text
    if text == '':
        return None
    if text in ('True', 'False'):
        return text == 'True'
    if _INT.match(text):
        return int(text)
    try:
        return float(text)
    except ValueError:
        return text


def adapter_state_provider(adapter):
    """Getter/setter of the adapter's own bookkeeping; the in-memory rows are re-read from its CSVs."""
    import copy

    from citylearn_v3_training_common import count_csv_rows, read_csv_rows

    def getter() -> Dict[str, Any]:
        return {name: copy.deepcopy(getattr(adapter, name, None)) for name in ADAPTER_SCALARS}

    def setter(state: Mapping[str, Any]) -> None:
        for name in ADAPTER_SCALARS:
            setattr(adapter, name, copy.deepcopy(state[name]))
        # The in-memory rows of the uninterrupted run are the last flushed ones of each incremental CSV
        # (rows written before clear_records, i.e. the warm-up, precede them in the file).
        count = int(state['_ts_flushed_count'] or 0)
        path = adapter._incremental_ts_path
        rows: List[Dict[str, Any]] = read_csv_rows(path) if (count and path is not None) else []
        if len(rows) < count:
            raise episode_resume.EpisodeResumeError(
                f'{path} holds {len(rows)} rows, the checkpoint needs its last {count}')
        kept = rows[len(rows) - count:] if count else []
        adapter.timeseries_records = [{key: decode_cell(value) for key, value in row.items()} for row in kept]
        # SPEC-015 D-M3-20: the trace is never held in memory beyond its unwritten rows. At an episode
        # checkpoint every row is on disk, so none is reloaded; the file only has to hold them.
        count = int(state['_trace_flushed_count'] or 0)
        path = adapter._incremental_trace_path
        held = count_csv_rows(path) if (count and path is not None) else 0
        if held < count:
            raise episode_resume.EpisodeResumeError(
                f'{path} holds {held} rows, the checkpoint needs its last {count}')
        adapter.trace_records = []

    return getter, setter


def replay_env_resets(env, count: int, expected_obs) -> None:
    """Reproduce the env's episode index by the same resets, then check the carried observation."""
    observation = None
    for _ in range(int(count)):
        observation = env.reset()
    if observation is None or not np.array_equal(np.asarray(observation), np.asarray(expected_obs)):
        raise episode_resume.EpisodeResumeError(
            'the environment after the replayed resets does not give the checkpoint observation')


def dump_replay(runner, path: str) -> None:
    """Test hook: the full content and indices of every policy buffer."""
    arrays = {}
    for p_id, buffer in runner.buffer.policy_buffers.items():
        arrays[f'{p_id}__current_i'] = np.asarray(buffer.current_i)
        arrays[f'{p_id}__filled_i'] = np.asarray(buffer.filled_i)
        for name in _fields(buffer):
            arrays[f'{p_id}__{name}'] = getattr(buffer, name)
    np.savez(path, **arrays)
