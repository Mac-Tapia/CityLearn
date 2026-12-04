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


def discrete_target_entropy(levels: Any, *, eps_start: float, eps_min: float, eps_now: float) -> Any:
    """SPEC-015 D-M3-24: target entropy per agent of the discrete SAC temperature (Christodoulou 2019).

    ``levels`` holds the available levels of every branch (..., K). Per branch the target is annealed with
    epsilon from 0.98 log(levels) (near uniform, Christodoulou 2019) to the entropy of the min_epsilon-greedy
    policy (Xu et al. 2021 anneal the discrete target): one level with 1 - eps + eps/L, the others eps/L. A
    branch with one level has entropy 0. Returns the sum over the branches (...).
    """
    levels = levels.clamp(min=1.0)
    start = 0.98 * torch.log(levels)
    p_max = 1.0 - eps_min + eps_min / levels
    p_other = eps_min / levels
    floor_eps = -(p_max * torch.log(p_max) + (levels - 1.0) * p_other * torch.log(p_other.clamp(min=1e-12)))
    floor_eps = torch.where(levels > 1.0, floor_eps, torch.zeros_like(floor_eps))
    frac = min(1.0, max(0.0, (eps_start - eps_now) / max(eps_start - eps_min, 1e-12)))
    return ((1.0 - frac) * start + frac * floor_eps).sum(dim=-1)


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

    if getattr(self.args, "target_entropy_mode", "author") == "discrete_annealed" and self.args.auto_entropy is True:
        # SPEC-015 D-M3-24: SAC for discrete actions (Christodoulou 2019). The temperature follows
        # d/dlog_alpha = H(pi) - H_target, with H_target = sum over the branches of the agent of a fraction of
        # log(available levels): 0.98 at the start, annealed with epsilon down to the entropy of the author's
        # min_epsilon-greedy policy (one level with 1 - eps + eps/L, the others eps/L).
        k, l = _branches(self)
        avail_next = avail_u.reshape(episode_num, -1, self.n_agents, k, l)[:, :max_episode_len].float()
        levels = avail_next.sum(dim=-1).clamp(min=1.0)                              # (ep, T, agents, K)
        eps_start = float(self.args.epsilon)
        target = discrete_target_entropy(levels, eps_start=eps_start, eps_min=float(self.args.min_epsilon),
                                         eps_now=float(getattr(self, "exploration_epsilon", eps_start)))
        entropy = -(actions_prob * log_prob_pi).sum(dim=-1)                          # (ep, T, agents)
        alpha_loss = ((self.log_alpha * (entropy - target).detach()) * mask).sum() / mask.sum()
        self.last_policy_entropy = float(((entropy.detach() * mask).sum() / mask.sum()).cpu())
        self.last_target_entropy = float(((target * mask).sum() / mask.sum()).cpu())
    elif self.args.auto_entropy is True:
        target_entropy = -1.0 * self.n_actions
        alpha_loss = (
            torch.sum(
                actions_prob.detach() * (-self.log_alpha * (log_prob_pi + target_entropy).detach()),
                dim=-1,
            )
            * mask
        ).sum() / mask.sum()
    if self.args.auto_entropy is True:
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


# --- Compact replay storage (SPEC-015 D-M3-15, factura_v18, owner 2026-11-30) --------------------------------------
#
# The author's ReplayBuffer (external/MARL/src/common/replay_buffer.py) allocates every field with np.empty, i.e.
# float64, and the learner converts each sampled batch to float32 (``u`` to int64) before it reaches a network
# (``_prepare_batch`` above). Storing the real-valued fields as float32 performs the same IEEE round-to-nearest
# cast at storage instead of at sampling, and the 0/1 masks, one-hots, flags and action levels are exact in
# uint8, so every tensor the learner sees is bit-identical while the replay takes about a fifth of the RAM.
# The buffer's size, ring semantics and sampling are the author's.

COMPACT_FLOAT_FIELDS = ("o", "o_next", "s", "s_next", "r")
COMPACT_UINT8_FIELDS = ("u", "avail_u", "avail_u_next", "u_onehot", "padded", "terminated")


def install_compact_replay(buffer: Any) -> dict[str, Any]:
    """Re-allocate an EMPTY author ReplayBuffer with float32 and uint8 fields (instance patch only).

    ``store_episode`` is wrapped so a value a uint8 field cannot hold exactly (a non-integer, negative or above
    255) fails loudly instead of being truncated by numpy's assignment cast.
    """
    import numpy as np

    if int(buffer.current_size) != 0 or int(buffer.current_idx) != 0:
        raise ValueError("the compact replay must be installed on an empty buffer")
    known = set(COMPACT_FLOAT_FIELDS) | set(COMPACT_UINT8_FIELDS)
    unknown = sorted(set(buffer.buffers) - known)
    if unknown:
        raise ValueError(f"compact replay has no storage rule for {unknown}")
    before = sum(int(value.nbytes) for value in buffer.buffers.values())
    for key, value in list(buffer.buffers.items()):
        dtype = np.float32 if key in COMPACT_FLOAT_FIELDS else np.uint8
        buffer.buffers[key] = np.empty(value.shape, dtype=dtype)
    after = sum(int(value.nbytes) for value in buffer.buffers.values())
    store = buffer.store_episode

    def store_episode(episode_batch):
        for key in COMPACT_UINT8_FIELDS:
            if key in episode_batch:
                value = np.asarray(episode_batch[key])
                narrow = value.astype(np.uint8)
                if not np.array_equal(narrow, value):
                    raise ValueError(f"replay field {key!r} holds values uint8 cannot store exactly")
        return store(episode_batch)

    buffer.store_episode = store_episode
    return {"enabled": True, "float32": list(COMPACT_FLOAT_FIELDS), "uint8": list(COMPACT_UINT8_FIELDS),
            "allocated_gib_author_float64": before/float(1024**3), "allocated_gib": after/float(1024**3),
            "rule": "float32 storage = the learner's own float32 cast; masks, one-hots, flags and levels exact in uint8"}


# --- Exact resume at episode boundaries (SPEC-015 D-M3-14, factura_v17, owner 2026-11-29) ---------------------------
#
# The author loop (external/MARL/src/runner_msac.py Runner.run) keeps train_steps and epsilon as locals, so an
# interrupted attempt could not continue it. ``run_masac_epochs`` is the same loop, statement for statement,
# started at any epoch with the counters it had there and calling ``on_epoch_end`` after each epoch's updates,
# where the launcher writes its episode checkpoint (CityLearn/scripts/episode_resume.py).

def run_masac_epochs(runner: Any, num: int, *, start_epoch: int = 0, train_steps: int = 0, epsilon=None,
                     on_epoch_end=None):
    """``Runner.run(num)`` from ``start_epoch`` with the given counters; returns (train_steps, epsilon)."""
    import numpy as np

    args = runner.args
    if args.alg.find('coma') > -1 or args.alg.find('central_v') > -1 or args.alg.find('reinforce') > -1:
        raise ValueError(f"run_masac_epochs replicates the off-policy branch only, not {args.alg}")
    epsilon = args.epsilon if epsilon is None else epsilon
    for epoch in range(int(start_epoch), int(args.n_epoch)):
        print('Run {}, train epoch {}'.format(num, epoch))
        if epoch % args.evaluate_cycle == 0 and epoch != 0:
            win_rate, episode_reward = runner.evaluate()
            runner.win_rates.append(win_rate)
            runner.episode_rewards.append(episode_reward)
            runner.plt(num)
        episodes = []
        if args.epsilon_anneal_scale == 'epoch':
            epsilon = epsilon - args.anneal_epsilon if epsilon > args.min_epsilon else epsilon
        for episode_idx in range(args.n_episodes):
            episode, _, _ = runner.rolloutWorker.generate_episode(episode_idx, evaluate=False, epsilon=epsilon)
            episodes.append(episode)
            if args.epsilon_anneal_scale == 'step':
                # SPEC-015 D-M3-24: the worker annealed epsilon at every step of the episode; the next episode
                # continues from there (the author's loop passed its per-epoch local again and restarted at 0.5).
                epsilon = runner.rolloutWorker.epsilon
        runner.qmix_pg_learner.exploration_epsilon = epsilon   # anneals the discrete target entropy (D-M3-24)
        episode_batch = episodes[0]
        episodes.pop(0)
        for episode in episodes:
            for key in episode_batch.keys():
                episode_batch[key] = np.concatenate((episode_batch[key], episode[key]), axis=0)
        runner.actor_critic_buffer.store_episode(episode_batch)
        for _train_step in range(args.critic_train_steps):
            mini_batch = runner.actor_critic_buffer.sample(
                min(runner.actor_critic_buffer.current_size, args.critic_batch_size))
            runner.qmix_pg_learner.train_critic(mini_batch, args.episode_limit, train_steps)
            train_steps += 1
            runner.qmix_pg_learner.train_actor(mini_batch, args.episode_limit, args.actor_sample_times)
        learner = runner.qmix_pg_learner
        alpha = learner.alpha
        record = {'epoch': epoch + 1, 'epsilon': float(epsilon),
                  'alpha': float(alpha.detach().cpu()) if torch.is_tensor(alpha) else float(alpha),
                  'policy_entropy': getattr(learner, 'last_policy_entropy', None),
                  'target_entropy': getattr(learner, 'last_target_entropy', None)}
        runner.exploration_log = getattr(runner, 'exploration_log', []) + [record]
        print(f"[masac] exploration {record}", flush=True)   # SPEC-015 D-M3-24: visible in child.log
        if on_epoch_end is not None:
            on_epoch_end(epoch + 1, train_steps, epsilon, episode_batch)
    runner.plt(num)
    return train_steps, epsilon


def _onehot_from_u(u, n_actions: int, branches: tuple) -> Any:
    """u_onehot exactly as external/MARL/src/common/rollout.py builds it: one 1 per branch at k*L + level."""
    import numpy as np

    k, l = int(branches[0]), int(branches[1])
    onehot = np.zeros(u.shape[:-1] + (int(n_actions),))
    levels = np.asarray(u, dtype=np.int64)[..., :k]
    for branch in range(levels.shape[-1]):
        np.put_along_axis(onehot, branch*l + levels[..., branch:branch + 1], 1.0, axis=-1)
    return onehot


def _smallest_exact(value) -> Any:
    """The narrowest dtype that holds every value exactly (uint8 for small integers, float32 when the round trip
    is exact); the caller still checks the reconstruction against the buffer row."""
    import numpy as np

    value = np.asarray(value)
    if value.dtype.kind in "biuf" and value.size:
        as_float = value.astype(np.float64)
        if np.all(np.isfinite(as_float)) and np.all(as_float == np.round(as_float)) \
                and as_float.min() >= 0 and as_float.max() <= 255:
            return value.astype(np.uint8)
        if value.dtype.kind == "f" and value.dtype.itemsize > 4:
            narrow = value.astype(np.float32)
            if np.array_equal(narrow.astype(value.dtype), value, equal_nan=True):
                return narrow
    return value


def _encode_row(key: str, row, rows: dict, n_actions: int, branches: tuple):
    """(arrays, rule) of one field of one episode; rule names how decode rebuilds it from the others."""
    import numpy as np

    shifted = {"o_next": "o", "s_next": "s", "avail_u_next": "avail_u"}
    if key in shifted and rows.get(shifted[key]) is not None and row.shape[0] > 1:
        return {f"{key}__last": _smallest_exact(row[-1:])}, f"shift:{shifted[key]}"
    if key == "u_onehot" and rows.get("u") is not None:
        return {}, "onehot:u"
    if row.shape[0] > 1 and np.all(row == row[:1]):
        return {f"{key}__row": _smallest_exact(row[:1])}, "repeat"
    return {key: _smallest_exact(row)}, "full"


def _decode_row(key: str, rule: str, arrays: dict, decoded: dict, length: int, n_actions: int, branches: tuple):
    import numpy as np

    if rule == "full":
        return arrays[key]
    if rule == "repeat":
        return np.repeat(arrays[f"{key}__row"], length, axis=0)
    if rule.startswith("shift:"):
        base = decoded[rule.split(":", 1)[1]]
        return np.concatenate([base[1:], arrays[f"{key}__last"].astype(base.dtype)], axis=0)
    if rule == "onehot:u":
        return _onehot_from_u(decoded["u"], n_actions, branches)
    raise ValueError(f"unknown replay encoding {rule!r} for {key}")


# Fields decoded first because others derive from them.
_DECODE_ORDER = ("o", "s", "u", "avail_u")


def _decode_chunk(arrays: dict, buffer: Any) -> dict:
    """The full episode rows (T, ...) of a compact chunk."""
    import json

    import numpy as np

    from common.action_branches import action_branches

    layout = json.loads(str(arrays["__layout__"]))
    length = int(layout["length"])
    branches = action_branches(buffer.args)
    order = [k for k in _DECODE_ORDER if k in layout["rules"]] + \
        [k for k in layout["rules"] if k not in _DECODE_ORDER]
    decoded = {}
    for key in order:
        decoded[key] = np.asarray(_decode_row(key, layout["rules"][key], arrays, decoded, length,
                                              int(buffer.n_actions), branches))
    return decoded


def replay_chunk(buffer: Any, episode_batch: dict) -> dict:
    """The replay entry ``store_episode`` just wrote, in a compact form that rebuilds it exactly.

    Per-step duplicates are dropped (o_next/s_next/avail_u_next are o/s/avail_u shifted by one step plus their
    last row; u_onehot is a function of u; a field equal at every step keeps one row) and each array takes the
    narrowest dtype that holds its values exactly. Before returning, the chunk is decoded and compared with
    the buffer row (np.array_equal at the buffer's float64); any field that does not rebuild exactly is stored
    as the full buffer row instead.
    """
    import json

    import numpy as np

    from common.action_branches import action_branches

    if set(episode_batch) != set(buffer.buffers):
        raise ValueError(f"episode keys {sorted(episode_batch)} differ from the buffer {sorted(buffer.buffers)}")
    if int(np.asarray(episode_batch["o"]).shape[0]) != 1:
        raise ValueError("exact resume stores one episode per epoch (n_episodes = 1)")
    idx = (int(buffer.current_idx) - 1) % int(buffer.size)
    stored = {key: buffer.buffers[key][idx] for key in buffer.buffers}
    rows = {key: np.asarray(value)[0] for key, value in episode_batch.items()}
    branches = action_branches(buffer.args)
    length = int(next(iter(stored.values())).shape[0])
    arrays, rules = {}, {}
    for key in sorted(rows):
        part, rule = _encode_row(key, rows[key], rows, int(buffer.n_actions), branches)
        if rows[key].dtype == object:
            part, rule = {key: np.array(stored[key])}, "full"
        arrays.update(part)
        rules[key] = rule
    for _attempt in range(len(rules) + 1):
        arrays["__layout__"] = np.array(json.dumps({"length": length, "rules": rules}, sort_keys=True))
        decoded = _decode_chunk(arrays, buffer)
        wrong = [key for key in rules
                 if not np.array_equal(decoded[key].astype(stored[key].dtype), stored[key], equal_nan=True)]
        if not wrong:
            return arrays
        for key in wrong:   # fall back to the exact buffer row; fields derived from it are checked again
            for name in [name for name in arrays if name == key or name.startswith(key + "__")]:
                arrays.pop(name)
            arrays[key] = np.array(stored[key])
            rules[key] = "full"
    raise ValueError(f"replay entry cannot be stored exactly: {wrong}")


def rebuild_replay_buffer(buffer: Any, chunks: list, completed_episodes: int) -> dict:
    """Re-insert the kept chunks so ``buffers``, ``current_idx`` and ``current_size`` equal the run's.

    The storage index of every one of the ``completed_episodes`` insertions is replayed through the buffer's
    own ``_get_storage_idx`` (ring semantics of external/MARL/src/common/replay_buffer.py); each kept chunk
    is written into the slot its episode had. The kept chunks must be the last min(size, completed)
    episodes, the only ones the buffer still holds. Chunks are released as they are written (peak RAM).
    """
    completed = int(completed_episodes)
    expected = list(range(max(1, completed - int(buffer.size) + 1), completed + 1))
    episodes = [int(c['episode']) for c in chunks]
    if episodes != expected:
        raise ValueError(f"replay chunks {episodes} are not the last {len(expected)} episodes {expected}")
    if int(buffer.current_idx) != 0 or int(buffer.current_size) != 0:
        raise ValueError("the replay buffer must be empty before it is rebuilt")
    by_episode = {int(c['episode']): c for c in chunks}
    chunks.clear()
    for episode in range(1, completed + 1):
        idx = buffer._get_storage_idx(inc=1)
        entry = by_episode.pop(episode, None)
        if entry is None:
            continue
        rows = _decode_chunk(entry.pop('arrays'), buffer)
        if set(rows) != set(buffer.buffers):
            raise ValueError(f"chunk of episode {episode} has keys {sorted(rows)}, buffer {sorted(buffer.buffers)}")
        for key in list(rows):
            buffer.buffers[key][idx] = rows.pop(key)
    return {'current_idx': int(buffer.current_idx), 'current_size': int(buffer.current_size),
            'episodes': expected}


def replay_digest(buffer: Any) -> dict:
    """sha256 of every array over the stored slots (the slots past current_size are unwritten memory)."""
    import hashlib

    import numpy as np

    size = int(buffer.current_size)
    return {key: hashlib.sha256(np.ascontiguousarray(value[:size]).tobytes()).hexdigest()
            for key, value in sorted(buffer.buffers.items())}
