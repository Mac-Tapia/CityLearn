# Decisions implemented here (governance/decision_traceability.yaml):
#   D-M3-14: exact resume of an interrupted attempt at its last completed episode
"""Exact episode-boundary resume of the HAPPO launcher (SPEC-015 D-M3-14, factura_v17).

The HARL on-policy runner (external/HARL/harl/runners/on_policy_base_runner.py ``run``) is not changed: this
module patches one runner INSTANCE from the launcher, as masac_runtime_optimizations.py does for MASAC.

State that affects later training and is checkpointed after every episode (after ``after_update``):

- weights: every actor's ``StochasticPolicy``, the ``VNet`` critic and the ``ValueNorm`` running statistics
  (on_policy_base_runner.py ``save``/``restore`` and common/valuenorm.py: running_mean, running_mean_sq,
  debiasing_term are ``nn.Parameter``, so they are in its state_dict);
- every Adam optimizer by owner (``harl_optimizer_specs``) and the python/numpy/torch RNG states (episode_resume);
- the rollout slot the runner carries into the next episode: ``after_update`` copies the last step of the
  actor buffers (obs, rnn_states, masks, active_masks, available_actions) and of the critic buffer
  (share_obs, rnn_states_critic, masks, bad_masks) to index 0, and ``collect(0)`` of the next episode reads it;
- the environment's episode index (citylearn/base.py ``EpisodeTracker``): it selects the data window of the
  next episode (``episode % len(splits)``) and seeds the per-episode EV drift generator
  (citylearn/citylearn.py ``reset``: ``RandomState(random_seed + episode_index)``, recreated on every reset,
  so it needs no state of its own); every reset is called with the same seed (``CityLearnV3BackendAdapter.reset``);
- the adapter's counters and reward accumulators that live_progress.json and results.json report.

Judged unnecessary, with the reason:

- the rollout buffer contents (``replay_chunk=None``): HAPPO is on-policy; every step of an episode
  overwrites index ``step + 1`` of every buffer array (common/buffers/on_policy_actor_buffer.py ``insert``,
  on_policy_critic_buffer_ep.py ``insert``) before ``compute``/``train`` read them, so only index 0 (above)
  survives an episode;
- learning-rate schedule position: ``use_linear_lr_decay`` is False in configs/algos_cfgs/happo.yaml and the
  launcher does not enable it; when enabled the schedule is a pure function of (episode, episodes), which
  the resume offsets (``lr_decay`` wrapper), so there is nothing to store;
- the HARL logger's reward accumulators (base_logger.py): logging only, never read by training;
- the agent update order: ``torch.randperm`` (on_policy_ha_runner.py ``train``) draws from the torch RNG,
  which is restored.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

import episode_resume
from citylearn_v3_training_common import harl_optimizer_specs

ALGORITHM = 'HAPPO'
ACTOR_CARRY = ('obs', 'rnn_states', 'masks', 'active_masks', 'available_actions')
CRITIC_CARRY = ('share_obs', 'rnn_states_critic', 'masks', 'bad_masks')
ADAPTER_STATE = (
    'global_step', 'reset_count', 'completed_episode_count', 'last_completed_episode',
    'last_completed_global_step', 'last_completed_time_step', 'last_completed_objectives',
    'last_completed_kpi_frame_rows', 'last_completed_snapshot_error',
    '_episode_reward_sums', '_episode_reward_mean_sums', '_episode_reward_counts',
    '_episode_reward_mean_counts', '_total_reward_sum', '_total_reward_mean_sum',
    '_total_reward_count', '_total_reward_mean_count',
)
# Arguments that may differ between the cut session and its resume without changing the trajectory.
FINGERPRINT_EXCLUDED = ('resume', 'resume_exact', 'output_dir', 'lightweight_resume_preload',
                        'live_heartbeat_seconds', 'torch_threads')


def run_fingerprint(args) -> Dict[str, str]:
    """The launcher arguments that define the trajectory; a resume must use the same ones."""
    return {key: json.dumps(value, sort_keys=True, default=str)
            for key, value in sorted(vars(args).items()) if key not in FINGERPRINT_EXCLUDED}


def load_checkpoint(output_dir: Path, args) -> Dict[str, Any]:
    """The verified checkpoint of an interrupted attempt; missing or foreign state fails closed."""
    checkpoint = episode_resume.load_episode_checkpoint(output_dir, algorithm=ALGORITHM)
    if checkpoint is None:
        raise episode_resume.EpisodeResumeError(
            f'{episode_resume.RESUME_FLAG} given but {episode_resume.resume_root(output_dir)} has no checkpoint')
    stored = checkpoint['counters'].get('fingerprint') or {}
    current = run_fingerprint(args)
    changed = sorted(k for k in set(stored) | set(current) if stored.get(k) != current.get(k))
    if changed:
        raise episode_resume.EpisodeResumeError(f'the resume changes the run arguments {changed}')
    episode, target = int(checkpoint['episode']), int(checkpoint['counters']['target_episodes'])
    if episode > target:
        raise episode_resume.EpisodeResumeError(f'checkpoint of episode {episode} beyond the target {target}')
    return checkpoint


def single_adapter(runner):
    """The only training adapter; it must live in this process (ShareDummyVecEnv, one rollout thread)."""
    envs = list(getattr(runner.envs, 'envs', None) or [])
    if len(envs) != 1 or getattr(envs[0], 'adapter', None) is None:
        raise episode_resume.EpisodeResumeError(
            'exact HAPPO resume needs one in-process training environment (n_rollout_threads 1)')
    return envs[0].adapter


def _tracker(adapter):
    return adapter._cached_core_env.episode_tracker


def _tracker_state(adapter) -> Dict[str, int]:
    tracker = _tracker(adapter)
    return {'episode': int(tracker.episode), 'start': int(tracker.episode_start_time_step),
            'end': int(tracker.episode_end_time_step)}


def _carry_state(runner) -> Dict[str, Any]:
    actors = []
    for buffer in runner.actor_buffer:
        actors.append({name: (None if getattr(buffer, name) is None else np.array(getattr(buffer, name)[0]))
                       for name in ACTOR_CARRY})
    critic = {name: np.array(getattr(runner.critic_buffer, name)[0]) for name in CRITIC_CARRY}
    return {'actors': actors, 'critic': critic}


def _restore_carry(runner, carry: Mapping[str, Any]) -> None:
    if len(carry['actors']) != len(runner.actor_buffer):
        raise episode_resume.EpisodeResumeError('checkpoint has a different number of actor buffers')
    for buffer, stored in zip(runner.actor_buffer, carry['actors']):
        for name in ACTOR_CARRY:
            if stored[name] is None:
                if getattr(buffer, name) is not None:
                    raise episode_resume.EpisodeResumeError(f'actor buffer {name} has no stored slot')
                continue
            getattr(buffer, name)[0] = stored[name]
    for name in CRITIC_CARRY:
        getattr(runner.critic_buffer, name)[0] = carry['critic'][name]


def _adapter_state(adapter) -> Dict[str, Any]:
    return {name: copy.deepcopy(getattr(adapter, name)) for name in ADAPTER_STATE}


def modules_of(runner) -> Dict[str, Any]:
    modules = {f'actor_agent{i}': actor.actor for i, actor in enumerate(runner.actor)}
    modules['critic'] = runner.critic.critic
    if runner.value_normalizer is not None:
        modules['value_normalizer'] = runner.value_normalizer
    return modules


def install_episode_checkpoints(runner, output_dir: Path, *, start_episode: int, target_episodes: int,
                                fingerprint: Mapping[str, str]) -> None:
    """Checkpoint after every episode's update (the last call of the HARL episode loop).

    ``after_update`` follows that episode's ``train``, its log line and its weight save, and the adapter has
    already flushed the episode's series (done step), so the checkpoint names every artifact of the episode.
    """
    adapter = single_adapter(runner)
    original = runner.after_update
    completed = {'episodes': int(start_episode)}

    def after_update_with_checkpoint():
        original()
        completed['episodes'] += 1
        log_file = getattr(getattr(runner, 'logger', None), 'log_file', None)
        if log_file is not None:
            log_file.flush()
        try:
            episode_resume.save_episode_checkpoint(
                output_dir, algorithm=ALGORITHM, episode=completed['episodes'], modules=modules_of(runner),
                optimizer_specs=harl_optimizer_specs(runner),
                counters={'episode': completed['episodes'], 'target_episodes': int(target_episodes),
                          'fingerprint': dict(fingerprint), 'tracker': _tracker_state(adapter),
                          'rollout_carry': _carry_state(runner), 'adapter': _adapter_state(adapter)},
                replay_chunk=None)
        except Exception as exc:  # noqa: BLE001 - keep training (SPEC-015 D-M3-23)
            # On-policy HAPPO has no replay chunks: the next episode's checkpoint is complete on its own, and
            # until then a cut resumes from the last good manifest instead of losing the attempt as salvage.
            print(f"[happo] exact-resume checkpoint failed (ep {completed['episodes']}: "
                  f"{type(exc).__name__}: {exc})", flush=True)

    runner.after_update = after_update_with_checkpoint


def install_exact_resume(runner, checkpoint: Mapping[str, Any]) -> Dict[str, Any]:
    """Load the weights now; restore environment, rollout slot, optimizers, providers and RNG at warmup.

    The runner then runs only the remaining episodes; its learning-rate schedule and logger see the
    attempt's episode numbers (episode + k of target), as an uninterrupted run would.
    """
    adapter = single_adapter(runner)
    counters = checkpoint['counters']
    offset = int(checkpoint['episode'])
    modules = modules_of(runner)
    stored_modules = checkpoint['modules']
    if set(stored_modules) != set(modules):
        raise episode_resume.EpisodeResumeError(
            f'checkpoint modules {sorted(stored_modules)} do not match the runner {sorted(modules)}')
    for name, module in modules.items():
        module.load_state_dict(stored_modules[name])

    for owner in {id(actor): actor for actor in runner.actor}.values():
        _offset_lr_decay(owner, offset)
    _offset_lr_decay(runner.critic, offset)
    logger = getattr(runner, 'logger', None)
    if logger is not None:
        logger_init, logger_episode_init = logger.init, logger.episode_init
        logger.init = lambda episodes: logger_init(int(episodes) + offset)
        logger.episode_init = lambda episode: logger_episode_init(int(episode) + offset)

    original_warmup = runner.warmup
    restored: Dict[str, Any] = {}

    def warmup_from_checkpoint():
        tracker = _tracker(adapter)
        # The warmup reset advances the index by one (EpisodeTracker.next_episode), landing where the
        # uninterrupted run's automatic reset at the end of episode k left it.
        tracker._EpisodeTracker__episode = int(counters['tracker']['episode']) - 1
        original_warmup()
        if _tracker_state(adapter) != counters['tracker']:
            raise episode_resume.EpisodeResumeError(
                f'environment episode {_tracker_state(adapter)} differs from the checkpoint {counters["tracker"]}')
        live = _carry_state(runner)
        for index, (now, then) in enumerate(zip(live['actors'], counters['rollout_carry']['actors'])):
            if not np.array_equal(now['obs'], then['obs']):
                raise episode_resume.EpisodeResumeError(f'reset observation of agent {index} differs from the checkpoint')
        if not np.array_equal(live['critic']['share_obs'], counters['rollout_carry']['critic']['share_obs']):
            raise episode_resume.EpisodeResumeError('reset state differs from the checkpoint')
        _restore_carry(runner, counters['rollout_carry'])
        for name, value in counters['adapter'].items():
            setattr(adapter, name, copy.deepcopy(value))
        # Optimizers by owner, registered providers, then the RNG states last (after every reset draw).
        restored.update(episode_resume.restore_common(checkpoint, harl_optimizer_specs(runner)))

    runner.warmup = warmup_from_checkpoint
    return restored


def _offset_lr_decay(owner, offset: int) -> None:
    original = owner.lr_decay
    owner.lr_decay = lambda episode, episodes: original(int(episode) + offset, int(episodes) + offset)


def preserved_progress_log(checkpoints_dir: Path) -> Optional[str]:
    """HARL reopens logs/progress.txt with mode 'w'; keep the rewound text of the earlier sessions."""
    path = Path(checkpoints_dir)/'logs'/'progress.txt'
    return path.read_text(encoding='utf-8') if path.is_file() else None


def restore_progress_log(runner, text: Optional[str]) -> None:
    log_file = getattr(getattr(runner, 'logger', None), 'log_file', None)
    if text and log_file is not None:
        log_file.write(text)
        log_file.flush()


def interval_notes(algo_args, offset: int) -> List[str]:
    """The HARL log/weight-save schedule follows the session's own episode index (no effect on training)."""
    notes = []
    for key in ('log_interval', 'eval_interval'):
        interval = int(algo_args['train'][key])
        if interval > 1 and offset % interval:
            notes.append(f'{key} {interval}: after the resume at episode {offset} the HARL schedule is shifted')
    return notes
