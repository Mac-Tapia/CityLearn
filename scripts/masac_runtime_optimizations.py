"""Runtime optimizations for the external MARL MASAC backend.

The upstream MASAC implementation is kept in ``external/MARL``.  This module
patches its learner class at runtime so the project remains reproducible
without committing local-only changes inside the external submodule.
"""

from __future__ import annotations

import os
from typing import Any

# The external MASAC runner (external/MARL) imports ``matplotlib.pyplot`` at module
# import time and calls ``plt.savefig`` at the end of ``run()``.  Colab launches each
# job as a headless ``Popen`` subprocess with no display, where an interactive backend
# raises and silently discards the whole finalization (no checkpoint, no results.json).
# Forcing the Agg file backend here (imported before ``runner_msac``) prevents that.
os.environ.setdefault("MPLBACKEND", "Agg")
try:
    import matplotlib

    matplotlib.use("Agg", force=True)
except Exception:
    pass

import torch
import torch.nn.functional as F


PATCH_VERSION = "citylearn_masac_runtime_v1"


def _device_for(args: Any) -> torch.device:
    if bool(getattr(args, "cuda", False)) and torch.cuda.is_available():
        return torch.device("cuda:0")

    return torch.device("cpu")


def _move_tensor(value: Any, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.to(device=device, dtype=dtype, non_blocking=True)

    return torch.as_tensor(value, dtype=dtype, device=device)


def _prepare_batch(self: Any, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Convert a sampled replay batch once, with CUDA fallback for 8GB GPUs."""

    target_device = _device_for(self.args)
    mode = str(getattr(self.args, "citylearn_preload_batch_device", "auto")).lower()
    prefer_cuda = target_device.type == "cuda" and mode != "cpu"
    device = target_device if prefer_cuda else torch.device("cpu")

    def convert(convert_device: torch.device) -> dict[str, torch.Tensor]:
        converted: dict[str, torch.Tensor] = {}
        for key, value in batch.items():
            dtype = torch.long if key == "u" else torch.float32
            converted[key] = _move_tensor(value, dtype=dtype, device=convert_device)
        return converted

    if device.type == "cuda":
        try:
            prepared = convert(device)
            self._citylearn_batch_device = "cuda"
            return prepared
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or mode == "cuda":
                raise
            torch.cuda.empty_cache()

    prepared = convert(torch.device("cpu"))
    self._citylearn_batch_device = "cpu"
    return prepared


def _ensure_device(self: Any, value: torch.Tensor) -> torch.Tensor:
    device = _device_for(self.args)
    if value.device == device:
        return value

    return value.to(device=device, non_blocking=True)


def _agent_identity(self: Any, episode_num: int, like: torch.Tensor) -> torch.Tensor:
    key = (str(like.device), str(like.dtype), int(self.args.n_agents), int(episode_num))
    cache = getattr(self, "_citylearn_agent_identity_cache", None)
    if cache is None:
        cache = {}
        self._citylearn_agent_identity_cache = cache

    if key not in cache:
        cache[key] = torch.eye(
            self.args.n_agents,
            device=like.device,
            dtype=like.dtype,
        ).unsqueeze(0).expand(episode_num, -1, -1)

    return cache[key]


def _get_inputs(self: Any, batch: dict[str, torch.Tensor], transition_idx: int):
    obs = batch["o"][:, transition_idx]
    obs_next = batch["o_next"][:, transition_idx]
    u_onehot = batch["u_onehot"]
    episode_num = obs.shape[0]

    inputs = [obs]
    inputs_next = [obs_next]

    if self.args.last_action:
        if transition_idx == 0:
            inputs.append(torch.zeros_like(u_onehot[:, transition_idx]))
        else:
            inputs.append(u_onehot[:, transition_idx - 1])
        inputs_next.append(u_onehot[:, transition_idx])

    if self.args.reuse_network:
        agent_id = _agent_identity(self, episode_num, obs)
        inputs.append(agent_id)
        inputs_next.append(agent_id)

    inputs = torch.cat([x.reshape(episode_num * self.args.n_agents, -1) for x in inputs], dim=1)
    inputs_next = torch.cat([x.reshape(episode_num * self.args.n_agents, -1) for x in inputs_next], dim=1)

    if bool(getattr(self.args, "cuda", False)):
        inputs = _ensure_device(self, inputs)
        inputs_next = _ensure_device(self, inputs_next)

    return inputs, inputs_next


def _init_hidden(self: Any, episode_num: int) -> None:
    device = _device_for(self.args)
    shape = (episode_num, self.n_agents, self.args.rnn_hidden_dim)
    self.eval_hidden = torch.zeros(shape, device=device)
    self.target_hidden = torch.zeros(shape, device=device)
    self.eval_hidden_2 = torch.zeros(shape, device=device)
    self.target_hidden_2 = torch.zeros(shape, device=device)
    self.policy_hidden = torch.zeros(shape, device=device)


def _get_q_values(self: Any, batch: dict[str, torch.Tensor], max_episode_len: int):
    episode_num = batch["o"].shape[0]
    q_evals, q_targets = [], []
    for transition_idx in range(max_episode_len):
        inputs, inputs_next = self._get_inputs(batch, transition_idx)
        q_eval, self.eval_hidden = self.eval_rnn(inputs, self.eval_hidden)
        q_target, self.target_hidden = self.target_rnn(inputs_next, self.target_hidden)
        q_evals.append(q_eval.view(episode_num, self.n_agents, -1))
        q_targets.append(q_target.view(episode_num, self.n_agents, -1))

    return torch.stack(q_evals, dim=1), torch.stack(q_targets, dim=1)


def _get_q_values_2(self: Any, batch: dict[str, torch.Tensor], max_episode_len: int):
    episode_num = batch["o"].shape[0]
    q_evals, q_targets = [], []
    for transition_idx in range(max_episode_len):
        inputs, inputs_next = self._get_inputs(batch, transition_idx)
        q_eval, self.eval_hidden_2 = self.eval_rnn_2(inputs, self.eval_hidden_2)
        q_target, self.target_hidden_2 = self.target_rnn_2(inputs_next, self.target_hidden_2)
        q_evals.append(q_eval.view(episode_num, self.n_agents, -1))
        q_targets.append(q_target.view(episode_num, self.n_agents, -1))

    return torch.stack(q_evals, dim=1), torch.stack(q_targets, dim=1)


def _branches(self: Any) -> tuple[int, int]:
    """(K, L) of the multi-discrete head (SPEC-015 D-M3-9): one categorical of L levels per equipment. Without
    ``args.action_branches`` it is (1, n_actions), the original single categorical, and every formula below
    reduces to the author's."""
    branches = getattr(self.args, "action_branches", None)
    if branches:
        return int(branches[0]), int(branches[1])
    return 1, int(self.n_actions)


def _branch_policy(self: Any, agent_outs: torch.Tensor, avail: torch.Tensor, episode_num: int):
    """Masked per-branch softmax of the policy logits -> (probs, log probs), shape (episodes, agents, K*L)."""
    k, l = _branches(self)
    agent_outs = agent_outs.masked_fill(avail == 0, -1e11)
    probs = F.softmax(agent_outs.view(-1, k, l), dim=-1).view(episode_num, self.n_agents, -1)
    return probs, torch.log(probs + (probs == 0.0).float() * 1e-8)


def _taken_q(self: Any, q: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Q of the taken joint action of each agent: mean over branches of Q_k(a_k) (action branching)."""
    k, l = _branches(self)
    shape = q.shape[:-1]
    return torch.gather(q.view(*shape, k, l), dim=-1, index=u.view(*shape, k, 1)).squeeze(-1).mean(dim=-1)


def _train_actor(self: Any, batch: dict[str, Any], max_episode_len: int, actor_sample_times=None):
    batch = _prepare_batch(self, batch)
    episode_num = batch["o"].shape[0]
    self.init_hidden(episode_num)

    s = _ensure_device(self, batch["s"]) if self.args.cuda else batch["s"]
    terminated = batch["terminated"]
    mask = 1 - batch["padded"].float()
    mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
    mask = mask.repeat(1, 1, self.n_agents)
    actions = _ensure_device(self, batch["u"]) if self.args.cuda else batch["u"]
    avail_u = _ensure_device(self, batch["avail_u"]) if self.args.cuda else batch["avail_u"]
    mask = _ensure_device(self, mask) if self.args.cuda else mask

    q_evals = []
    actions_prob = []
    actions_logprobs = []
    for transition_idx in range(max_episode_len):
        inputs, _ = self._get_inputs(batch, transition_idx)
        q_eval, self.eval_hidden = self.eval_rnn(inputs, self.eval_hidden)
        q_eval = q_eval.view(episode_num, self.n_agents, -1)
        q_evals.append(q_eval)

        agent_outs, self.policy_hidden = self.agent.policy(inputs, self.policy_hidden)
        avail_actions = avail_u[:, transition_idx]
        probs, log_probs = _branch_policy(self, agent_outs,
                                          avail_actions.reshape(episode_num * self.n_agents, -1), episode_num)
        actions_prob.append(probs)
        actions_logprobs.append(log_probs)

    del actions
    q_vals = torch.stack(q_evals, dim=1)
    actions_prob = torch.stack(actions_prob, dim=1)
    log_prob_pi = torch.stack(actions_logprobs, dim=1)

    # E_pi[alpha log pi(a) - Q(a)], log pi = sum of branches, Q = mean of branches (K = 1: the author's formula)
    q_i_mean_negi_mean = torch.sum(actions_prob * (self.alpha * log_prob_pi - q_vals / _branches(self)[0]), dim=-1)
    q_i_mean_negi_mean = self.eval_qmix_net(q_i_mean_negi_mean, s)
    q_i_mean_negi_mean = q_i_mean_negi_mean.repeat(repeats=(1, 1, self.n_agents))
    policy_loss = (q_i_mean_negi_mean * mask).sum() / mask.sum()

    self.policy_optimiser.zero_grad()
    policy_loss.backward()
    torch.nn.utils.clip_grad_norm_(self.policy_params, self.args.grad_norm_clip)
    self.policy_optimiser.step()
    self.soft_update()


def _train_critic(self: Any, batch: dict[str, Any], max_episode_len: int, train_step: int, epsilon=None):
    batch = _prepare_batch(self, batch)
    episode_num = batch["o"].shape[0]
    self.init_hidden(episode_num)

    s = batch["s"]
    s_next = batch["s_next"]
    u = batch["u"]
    r = batch["r"]
    terminated = batch["terminated"]
    mask = 1 - batch["padded"].float()
    mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
    mask = mask.repeat(1, 1, self.n_agents)
    r = 10.0 * (r - r.mean()) / (r.std() + 1.0e-6)

    q_evals, q_targets = self.get_q_values(batch, max_episode_len)
    q_evals_2, q_targets_2 = self.get_q_values_2(batch, max_episode_len)

    if self.args.cuda:
        s = _ensure_device(self, s)
        s_next = _ensure_device(self, s_next)
        u = _ensure_device(self, u)
        r = _ensure_device(self, r)
        terminated = _ensure_device(self, terminated)
        mask = _ensure_device(self, mask)
        avail_u = _ensure_device(self, batch["avail_u"])
    else:
        avail_u = batch["avail_u"]

    q_evals = _taken_q(self, q_evals, u)
    q_evals_2 = _taken_q(self, q_evals_2, u)

    actions_prob = []
    actions_logprobs = []
    for transition_idx in range(max_episode_len):
        _, inputs_next = self._get_inputs(batch, transition_idx)
        agent_outs, self.policy_hidden = self.agent.policy(inputs_next, self.policy_hidden)
        avail_actions = avail_u[:, transition_idx]
        probs, log_probs = _branch_policy(self, agent_outs,
                                          avail_actions.reshape(episode_num * self.n_agents, -1), episode_num)
        actions_prob.append(probs)
        actions_logprobs.append(log_probs)

    actions_prob = torch.stack(actions_prob, dim=1)
    log_prob_pi = torch.stack(actions_logprobs, dim=1)

    target_entropy = -1.0 * self.n_actions
    if self.args.auto_entropy is True:
        alpha_loss = (
            torch.sum(
                actions_prob.detach() * (-self.log_alpha * (log_prob_pi + target_entropy).detach()),
                dim=-1,
            )
            * mask
        ).sum() / mask.sum()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        self.alpha = self.log_alpha.exp()
    else:
        self.alpha = 1.0

    k_branches = _branches(self)[0]
    q_targets_sample = torch.sum(actions_prob * (q_targets / k_branches - self.alpha * log_prob_pi), dim=-1).view(
        episode_num,
        max_episode_len,
        -1,
    ).detach()
    q_targets_sample_2 = torch.sum(actions_prob * (q_targets_2 / k_branches - self.alpha * log_prob_pi), dim=-1).view(
        episode_num,
        max_episode_len,
        -1,
    ).detach()

    q_total_eval = self.eval_qmix_net(q_evals, s)
    q_total_target = self.target_qmix_net(q_targets_sample, s_next)
    q_total_eval_2 = self.eval_qmix_net_2(q_evals_2, s)
    q_total_target_2 = self.target_qmix_net_2(q_targets_sample_2, s_next)
    q_total_target = torch.min(q_total_target, q_total_target_2)
    targets = r + self.args.gamma * q_total_target * (1 - terminated)

    loss = ((mask * (q_total_eval - targets.detach())) ** 2).sum() / mask.sum()
    self.optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(self.eval_parameters, self.args.grad_norm_clip)
    self.optimizer.step()

    loss_2 = ((mask * (q_total_eval_2 - targets.detach())) ** 2).sum() / mask.sum()
    self.optimizer_2.zero_grad()
    loss_2.backward()
    torch.nn.utils.clip_grad_norm_(self.eval_parameters_2, self.args.grad_norm_clip)
    self.optimizer_2.step()

    # Persist a resumable checkpoint frequently (default: every QMIX update) so an
    # interruption near the end of training never discards trained weights. With
    # critic_train_steps=1 on CityLearn, train_step increments once per epoch.
    save_every = int(getattr(self.args, "citylearn_masac_save_every_steps", 0) or 0)
    if save_every <= 0:
        save_every = 10000
    if train_step % save_every == 0:
        try:
            self.save_model(train_step)
            # Flush the freshly written checkpoint to durable storage so an abrupt
            # Colab disconnect cannot discard it before Google Drive syncs.
            _sync = getattr(os, "sync", None)
            if callable(_sync):
                _sync()
        except Exception as exc:  # pragma: no cover - checkpointing must not crash training
            print(f"[masac] periodic checkpoint skipped at step {train_step}: {exc}", flush=True)


def install_masac_runtime_optimizations() -> dict[str, Any]:
    """Patch external MASAC learner methods in-place and return metadata."""

    from ac_discrete import qmix_msac

    cls = qmix_msac.QMIX_PG
    if getattr(cls, "_citylearn_patch_version", None) == PATCH_VERSION:
        return {
            "enabled": True,
            "patch_version": PATCH_VERSION,
            "already_installed": True,
        }

    cls._prepare_citylearn_batch = _prepare_batch
    cls._ensure_citylearn_device = _ensure_device
    cls._citylearn_agent_identity = _agent_identity
    cls._get_inputs = _get_inputs
    cls.init_hidden = _init_hidden
    cls.get_q_values = _get_q_values
    cls.get_q_values_2 = _get_q_values_2
    cls.train_actor = _train_actor
    cls.train_critic = _train_critic
    cls._citylearn_patch_version = PATCH_VERSION

    return {
        "enabled": True,
        "patch_version": PATCH_VERSION,
        "already_installed": False,
        "changes": [
            "sampled replay batches are tensorized once per update",
            "CUDA batch preload uses auto fallback to CPU after OOM",
            "agent identity matrix is cached per device/dtype/batch",
            "hidden-state allocation is created directly on target device",
            "per-timestep .cuda() calls are removed when batch preload succeeds",
        ],
    }



# --- Sequence replay (SPEC-015 D-M3-11, factura_v16, owner 2026-11-29) ---------------------------------------------
#
# The author runner (external/MARL/src/runner_msac.py:68) trains the QMIX critic and the actor on
# min(stored, critic_batch_size=32) WHOLE episodes. It was written for SMAC, whose episodes last
# ~60-150 steps; a CityLearn episode lasts 8760. Measured on iquitos_v6_trial13 (RTX 4060, torch
# 2.8, rnn 128), the update reserves 1.04e-3 GiB of CUDA memory per episode-step: 10 episodes
# need ~80 GiB and 32 need ~258 GiB, beyond any single GPU. The update therefore runs on fixed
# windows of the stored episodes, the recurrent-replay rule of R2D2 (Kapturowski et al., ICLR 2019)
# and of DRQN's random updates (Hausknecht and Stone, 2015): each of the ``batch_size`` windows
# trains ``length`` consecutive steps after a ``burn_in`` of earlier steps that only warms the GRU
# hidden state (zero state at the window start; at the start of an episode the zero state is the
# true one, so no burn-in is needed there). Burn-in and padding are marked ``padded`` and are out
# of every loss (the learner's mask is 1 - padded). Truncated backpropagation through time
# (Williams and Peng, 1990) over ``burn_in + length`` steps.

def sequence_windows(buffers: dict, current_size: int, batch_size: int, *, length: int, burn_in: int,
                     episode_limit: int, rng=None) -> dict:
    """``batch_size`` windows of ``burn_in + length`` steps from the stored episodes.

    The first trained step ``u`` is uniform over [0, episode_limit - length]; the window starts at
    max(0, u - burn_in). A window shorter than ``burn_in + length`` (near the start of an episode)
    is completed by repeating its last step, marked padded. Episodes are drawn with replacement.
    """
    import numpy as np

    rng = np.random if rng is None else rng
    length, burn_in, episode_limit = int(length), int(burn_in), int(episode_limit)
    if not (0 < length <= episode_limit) or burn_in < 0 or int(current_size) < 1:
        raise ValueError(f"invalid sequence replay: length={length} burn_in={burn_in} "
                         f"episode_limit={episode_limit} stored={current_size}")
    width = burn_in + length
    episodes = rng.randint(0, int(current_size), int(batch_size))
    first = rng.randint(0, episode_limit - length + 1, int(batch_size))
    per_step = [key for key, value in buffers.items() if value.ndim >= 2 and value.shape[1] == episode_limit]
    out = {key: np.empty((int(batch_size), width) + buffers[key].shape[2:], dtype=buffers[key].dtype)
           for key in per_step}
    for key, value in buffers.items():
        if key not in out:
            out[key] = value[episodes]
    for row, (episode, u) in enumerate(zip(episodes, first)):
        start = max(0, int(u) - burn_in)
        stop = int(u) + length
        n = stop - start
        for key in per_step:
            out[key][row, :n] = buffers[key][episode, start:stop]
            if n < width:
                out[key][row, n:] = buffers[key][episode, stop - 1]
        out["padded"][row, :int(u) - start] = 1.0
        if n < width:
            out["padded"][row, n:] = 1.0
            out["terminated"][row, n:] = 0.0
    return out


def install_sequence_replay(runner: Any, *, length: int, burn_in: int, batch_size: int) -> dict[str, Any]:
    """Make ``runner`` train on sequence windows instead of whole episodes (instance patch only)."""
    buffer = runner.actor_critic_buffer
    learner = runner.qmix_pg_learner
    episode_limit = int(runner.args.episode_limit)
    width = int(burn_in) + int(length)

    def sample(_requested):
        # The author asks for min(stored, critic_batch_size) episodes; a window batch is always
        # ``batch_size`` windows, drawn with replacement from the stored episodes.
        return sequence_windows(buffer.buffers, buffer.current_size, batch_size, length=length,
                                burn_in=burn_in, episode_limit=episode_limit)

    train_critic, train_actor = learner.train_critic, learner.train_actor

    def critic(batch, _max_episode_len, train_step, epsilon=None):
        return train_critic(batch, width, train_step, epsilon)

    def actor(batch, _max_episode_len, actor_sample_times=None):
        return train_actor(batch, width, actor_sample_times)

    buffer.sample = sample
    learner.train_critic = critic
    learner.train_actor = actor
    return {"enabled": True, "rule": "R2D2 zero-state burn-in windows (Kapturowski et al. 2019)",
            "sequence_length": int(length), "burn_in": int(burn_in), "window": width,
            "windows_per_update": int(batch_size), "episode_limit": episode_limit,
            "trained_transitions_per_update": int(batch_size)*int(length)}
