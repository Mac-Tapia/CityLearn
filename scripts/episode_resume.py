# Decisions implemented here (governance/decision_traceability.yaml):
#   D-M3-14: exact resume of an interrupted attempt at its last completed episode
"""Exact resume at episode boundaries (SPEC-015 D-M3-14, factura_v17, owner 2026-11-29).

Colab does not guarantee a session's duration, and a confirm attempt (50 episodes of 8760 steps) lasts longer
than many sessions. At the end of every training episode a launcher saves, under ``<output_dir>/resume/``:

- ``state_ep_<k>.pt``: module weights, optimizer states by owner, RNG states (python, numpy, torch CPU and
  CUDA), the algorithm's own counters and the state of every registered provider (the project's learning
  observer and reward supervisor, environment generators);
- ``replay/ep_<k>.npz``: only the replay transitions that episode added (off-policy backends), so the whole
  buffer is rebuilt by re-inserting the kept chunks in order (ring-buffer semantics are reproduced; chunks
  older than the buffer holds are pruned);
- ``manifest.json``, written last and atomically, with the sha256 of every file it names.

A resumed attempt loads the manifest, verifies every hash, restores the same state and continues with
episode k + 1. Its state then equals the state an uninterrupted run had at that boundary (equality of later
results is as deterministic as the uninterrupted run itself is on the device). A missing, partial or tampered
checkpoint raises ``EpisodeResumeError``: the attempt never continues from an unverified state.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from checkpoint_state import _owned_optimizers, capture_rng_states, restore_rng_states

SCHEMA = 'madrl.episode_resume.v1'
RESUME_DIR = 'resume'
MANIFEST = 'manifest.json'
RESUME_FLAG = '--resume-exact'
# Test-only: an attempt stops right after the checkpoint of this episode, as a Colab cut would.
STOP_AFTER_ENV = 'MADRL_EXACT_RESUME_STOP_AFTER_EPISODE'
INTERRUPTED_EXIT_CODE = 75

_PROVIDERS: Dict[str, Tuple[Callable[[], Any], Callable[[Any], None]]] = {}


class EpisodeResumeError(RuntimeError):
    """An attempt cannot continue exactly from its stored episode checkpoint."""


def register_state_provider(name: str, getter: Callable[[], Any], setter: Callable[[Any], None]) -> None:
    """State saved with every episode checkpoint and restored on resume (picklable by torch.save)."""
    _PROVIDERS[str(name)] = (getter, setter)


def clear_state_providers() -> None:
    _PROVIDERS.clear()


def resume_root(output_dir: Path) -> Path:
    return Path(output_dir)/RESUME_DIR


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _read_manifest(root: Path) -> Optional[dict]:
    path = root/MANIFEST
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as broken:
        raise EpisodeResumeError(f'{path} is not readable: {broken}') from broken
    if manifest.get('schema') != SCHEMA:
        raise EpisodeResumeError(f'{path} has schema {manifest.get("schema")!r}, expected {SCHEMA}')
    return manifest


def save_episode_checkpoint(output_dir: Path, *, algorithm: str, episode: int,
                            modules: Mapping[str, Any], optimizer_specs: Sequence[Mapping[str, Any]] = (),
                            counters: Optional[Mapping[str, Any]] = None,
                            replay_chunk: Optional[Mapping[str, np.ndarray]] = None,
                            replay_keep_last: Optional[int] = None) -> Path:
    """Checkpoint the state after training episode ``episode`` (1-based count of completed episodes).

    ``modules`` maps a name to an object with ``state_dict()`` (or to a ready state dict);
    ``optimizer_specs`` are the owner specs the launchers already declare (``{'owner', 'optimizer', ...}``);
    ``replay_chunk`` holds the arrays this episode added to the replay buffer; ``replay_keep_last`` keeps
    only the chunks the buffer can still hold (None keeps all).
    """
    root = resume_root(output_dir)
    (root/'replay').mkdir(parents=True, exist_ok=True)
    episode = int(episode)
    previous = _read_manifest(root) or {}
    chunks = [dict(c) for c in previous.get('replay_chunks', []) if int(c['episode']) < episode]
    if replay_chunk is not None:
        chunk_path = root/'replay'/f'ep_{episode:05d}.npz'
        buffer = io.BytesIO()
        # Compressed: a confirm attempt keeps up to 50 chunks in Drive while it runs (73 GB free on 2026-11-29).
        np.savez_compressed(buffer, **{key: np.asarray(value) for key, value in replay_chunk.items()})
        _atomic_bytes(chunk_path, buffer.getvalue())
        chunks.append({'episode': episode, 'path': chunk_path.relative_to(root).as_posix(),
                       'sha256': _sha256(chunk_path)})
    if replay_keep_last is not None:
        chunks = chunks[-max(1, int(replay_keep_last)):]
    state = {
        'schema': SCHEMA, 'algorithm': str(algorithm).upper(), 'episode': episode,
        'modules': {name: (value.state_dict() if hasattr(value, 'state_dict') else value)
                    for name, value in modules.items()},
        'optimizer_states': {owner: opt.state_dict() for owner, opt in _owned_optimizers(optimizer_specs).items()},
        'rng_states': capture_rng_states(),
        'counters': dict(counters or {}),
        'providers': {name: getter() for name, (getter, _) in _PROVIDERS.items()},
    }
    state_path = root/f'state_ep_{episode:05d}.pt'
    buffer = io.BytesIO()
    torch.save(state, buffer)
    _atomic_bytes(state_path, buffer.getvalue())
    manifest = {'schema': SCHEMA, 'algorithm': str(algorithm).upper(), 'episode': episode,
                'saved_at': datetime.now(timezone.utc).isoformat(),
                'state': {'path': state_path.name, 'sha256': _sha256(state_path)},
                'replay_chunks': chunks, 'providers': sorted(_PROVIDERS),
                # The launcher's own artifacts at this boundary (logs and series it appends to), so a resume
                # can cut them back to exactly this episode (rewind_artifacts_to_checkpoint).
                'artifacts': _artifact_index(output_dir)}
    _atomic_bytes(root/MANIFEST, (json.dumps(manifest, indent=2) + '\n').encode('utf-8'))
    # Only after the new manifest is in place are the files it no longer names removed.
    named = {state_path.name} | {c['path'] for c in chunks}
    for stale in list(root.glob('state_ep_*.pt')) + list((root/'replay').glob('ep_*.npz')):
        if stale.relative_to(root).as_posix() not in named:
            stale.unlink()
    # Test hook of the exact-resume equivalence tests: simulate a Colab cut right after this checkpoint.
    if os.environ.get(STOP_AFTER_ENV) == str(episode):
        raise SystemExit(INTERRUPTED_EXIT_CODE)
    return root/MANIFEST


def load_episode_checkpoint(output_dir: Path, *, algorithm: str) -> Optional[Dict[str, Any]]:
    """The verified checkpoint of ``output_dir`` or None when there is none; any mismatch raises."""
    root = resume_root(output_dir)
    manifest = _read_manifest(root)
    if manifest is None:
        return None
    if manifest.get('algorithm') != str(algorithm).upper():
        raise EpisodeResumeError(f'checkpoint of {manifest.get("algorithm")} cannot resume {algorithm}')
    files = [manifest['state']] + list(manifest.get('replay_chunks') or [])
    for entry in files:
        path = root/entry['path']
        if not path.is_file() or _sha256(path) != entry['sha256']:
            raise EpisodeResumeError(f'{path} is missing or changed after its checkpoint was recorded')
    state = torch.load(root/manifest['state']['path'], map_location='cpu', weights_only=False)
    if state.get('schema') != SCHEMA or int(state.get('episode', -1)) != int(manifest['episode']):
        raise EpisodeResumeError('the checkpoint state does not match its manifest')
    chunks = []
    for entry in manifest.get('replay_chunks') or []:
        with np.load(root/entry['path'], allow_pickle=False) as arrays:
            chunks.append({'episode': int(entry['episode']), 'arrays': {k: arrays[k] for k in arrays.files}})
    return {**state, 'replay_chunks': chunks, 'manifest': manifest}


def restore_common(checkpoint: Mapping[str, Any], optimizer_specs: Sequence[Mapping[str, Any]] = ()) -> Dict[str, Any]:
    """Restore optimizers by owner, providers and, last, the RNG states (fail closed on any mismatch)."""
    optimizers = _owned_optimizers(optimizer_specs)
    stored = checkpoint['optimizer_states']
    if set(stored) != set(optimizers):
        raise EpisodeResumeError(f'checkpoint owners {sorted(stored)} do not match live optimizers {sorted(optimizers)}')
    for owner, optimizer in optimizers.items():
        optimizer.load_state_dict(stored[owner])
    providers = checkpoint.get('providers') or {}
    missing = sorted(set(_PROVIDERS) - set(providers))
    if missing:
        raise EpisodeResumeError(f'checkpoint lacks the state of providers {missing}')
    for name, (_, setter) in _PROVIDERS.items():
        setter(providers[name])
    restore_rng_states(checkpoint['rng_states'])
    return {'episode': int(checkpoint['episode']), 'restored_owners': sorted(optimizers),
            'providers': sorted(_PROVIDERS), 'replay_chunks': len(checkpoint.get('replay_chunks') or [])}


TAIL_BYTES = 1 << 20


def _tail_sha256(path: Path, size: int) -> str:
    """sha256 of the last TAIL_BYTES before ``size`` (the whole file when shorter).

    The series a launcher appends to grow for 50 episodes; hashing them whole after every episode would
    cost minutes. Their size and the bytes just before the boundary identify the boundary instead.
    """
    size = int(size)
    start = max(0, size - TAIL_BYTES)
    with open(path, 'rb') as stream:
        stream.seek(start)
        block = stream.read(size - start)
    if len(block) != size - start:
        return ''
    return hashlib.sha256(block).hexdigest()


def _artifact_index(output_dir: Path) -> Dict[str, Dict[str, Any]]:
    output_dir = Path(output_dir)
    index = {}
    for path in sorted(output_dir.rglob('*')):
        if not path.is_file() or RESUME_DIR in path.relative_to(output_dir).parts or path.name.endswith('.tmp'):
            continue
        size = path.stat().st_size
        index[path.relative_to(output_dir).as_posix()] = {'size': size, 'tail_sha256': _tail_sha256(path, size)}
    return index


def rewind_artifacts_to_checkpoint(output_dir: Path) -> Dict[str, List[str]]:
    """Bring the launcher's artifacts back to the checkpoint boundary before a resume.

    A file that grew after the checkpoint and still starts with the recorded bytes (a log or series the
    launcher appends to) is cut back to its recorded size; a file created after the checkpoint is removed;
    a file rewritten since then (a JSON state, a model the launcher saves again) is left for the launcher to
    rewrite. A recorded file that disappeared refuses the resume.
    """
    output_dir = Path(output_dir)
    manifest = _read_manifest(resume_root(output_dir))
    if manifest is None:
        raise EpisodeResumeError(f'no checkpoint to rewind to in {output_dir}')
    recorded = manifest.get('artifacts') or {}
    report = {'truncated': [], 'removed': [], 'rewritten': []}
    for relative, entry in recorded.items():
        path = output_dir/relative
        if not path.is_file():
            raise EpisodeResumeError(f'{path} existed at the checkpoint and is missing')
        size = path.stat().st_size
        if size == entry['size'] and _tail_sha256(path, size) == entry['tail_sha256']:
            continue
        if size > entry['size'] and _tail_sha256(path, entry['size']) == entry['tail_sha256']:
            with open(path, 'r+b') as stream:
                stream.truncate(entry['size'])
            report['truncated'].append(relative)
        else:
            report['rewritten'].append(relative)
    for path in sorted(output_dir.rglob('*')):
        if (path.is_file() and RESUME_DIR not in path.relative_to(output_dir).parts
                and path.relative_to(output_dir).as_posix() not in recorded):
            path.unlink()
            report['removed'].append(path.relative_to(output_dir).as_posix())
    return report


def clear_episode_checkpoints(output_dir: Path) -> None:
    """Remove the resume files of a finished attempt (its evidence is kept elsewhere)."""
    root = resume_root(output_dir)
    if not root.is_dir():
        return
    for path in sorted(root.rglob('*'), reverse=True):
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            path.rmdir()
    root.rmdir()


def checkpoint_episode(output_dir: Path) -> Optional[int]:
    """Episodes a verified manifest records, without loading the state (None when there is none)."""
    manifest = _read_manifest(resume_root(output_dir))
    return None if manifest is None else int(manifest['episode'])
