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

import gzip
import hashlib
import io
import json
import os
import shutil
import sys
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
    report = {'truncated': [], 'removed': [], 'rewritten': [], 'decompressed': []}
    for relative, entry in recorded.items():
        path = output_dir/relative
        # SPEC-015 D-M3-70: a session cut after the finished attempt compressed its trace and before completion.json
        # resumes from the last checkpoint, which recorded the plain file: it is decompressed back, then cut as usual.
        if not path.is_file() and _restore_gzip_sibling(path):
            report['decompressed'].append(relative)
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


def _restore_gzip_sibling(path: Path) -> bool:
    """Write ``path`` back from ``path.gz`` (SPEC-015 D-M3-70), through a temporary sibling; drop the archive after."""
    packed = path.with_name(path.name + '.gz')
    if not packed.is_file():
        return False
    staging = path.with_name(f'{path.name}.{os.getpid()}.restore.tmp')
    try:
        with gzip.open(packed, 'rb') as source, open(staging, 'wb') as plain:
            shutil.copyfileobj(source, plain, 1 << 20)
        os.replace(staging, path)
    finally:
        if staging.exists():
            staging.unlink()
    packed.unlink()
    return True


def clear_episode_checkpoints(output_dir: Path) -> None:
    """Remove the resume files of a finished attempt (its evidence is kept elsewhere)."""
    root = resume_root(output_dir)
    if not root.is_dir():
        return
    # WP-ALG item 7 (2026-12-04): the manifest goes first. Removed last (as before), a cut in the middle left a
    # manifest naming state files already deleted; without it the leftovers are never read as a checkpoint.
    manifest = root/MANIFEST
    if manifest.is_file():
        manifest.unlink()
    for path in sorted(root.rglob('*'), reverse=True):
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            path.rmdir()
    root.rmdir()


# ---- identity of the run a checkpoint belongs to (WP-ALG audit A1, 2026-12-04) -------------------------------------
# A resume must continue the SAME run: the same launcher arguments, the same code of the learner and of the environment
# and the same dataset. The three launchers store both fingerprints in their counters and verify them before loading
# anything; a checkpoint without them (written before this check) cannot be verified and is refused.

REPO_ROOT = Path(__file__).resolve().parents[2]
# Arguments that may differ between the cut session and its resume without changing the trajectory.
FINGERPRINT_EXCLUDED = ('resume', 'resume_exact', 'output_dir', 'lightweight_resume_preload',
                        'live_heartbeat_seconds', 'torch_threads')
_SCRIPTS = 'CityLearn/scripts'
# Code that defines the trajectory, by group (repository-relative globs; __pycache__ is never read).
# WP-ALG audit M-1 (2026-12-04): the environment group also reads CityLearn's YAML settings; uc3m_env holds the modules
# native_entrypoint.main installs around the launcher (frozen observation bounds of fresh_observations with the
# NormalizerSpec of dataset/splits, the recorded tariff of citylearn/tariff with the scenario catalog loader of
# application/configuration and the domain types it builds); HAPPO also reads HARL's vector-env wrappers and __init__.
CODE_GROUPS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    'common': {'glue': (f'{_SCRIPTS}/citylearn_v3_training_common.py', f'{_SCRIPTS}/episode_resume.py',
                        f'{_SCRIPTS}/checkpoint_state.py'),
               'environment': ('CityLearn/citylearn/**/*.py', 'CityLearn/citylearn/**/*.yaml'),
               'uc3m_env': ('uc3m/adapters/citylearn/fresh_observations.py', 'uc3m/adapters/citylearn/tariff.py',
                            'uc3m/application/configuration*.py', 'uc3m/application/dataset/splits.py',
                            'uc3m/domain/scenarios.py', 'uc3m/domain/objectives.py')},
    'HAPPO': {'backend': ('external/HARL/harl/algorithms/**/*.py', 'external/HARL/harl/common/**/*.py',
                          'external/HARL/harl/models/**/*.py', 'external/HARL/harl/runners/**/*.py',
                          'external/HARL/harl/utils/**/*.py', 'external/HARL/harl/configs/**/*.yaml',
                          'external/HARL/harl/envs/__init__.py', 'external/HARL/harl/envs/env_wrappers.py',
                          'external/HARL/harl/__init__.py'),
              'launcher': (f'{_SCRIPTS}/train_citylearn_v3_happo.py', f'{_SCRIPTS}/happo_exact_resume.py')},
    'MATD3': {'backend': ('external/off-policy/offpolicy/**/*.py',),
              'launcher': (f'{_SCRIPTS}/train_citylearn_v3_matd3.py', f'{_SCRIPTS}/matd3_exact_resume.py')},
    'MAAC': {'backend': ('external/MAAC/**/*.py',),
             'launcher': (f'{_SCRIPTS}/train_citylearn_v3_maac.py', f'{_SCRIPTS}/maac_exact_resume.py')},
}


# D-M3-35: run fingerprint shared by HAPPO, MATD3 and MAAC.
def run_fingerprint(args, excluded: Sequence[str] = FINGERPRINT_EXCLUDED) -> Dict[str, str]:
    """The launcher arguments that define the trajectory (call it before the launcher rewrites any of them)."""
    return {key: json.dumps(value, sort_keys=True, default=str)
            for key, value in sorted(vars(args).items()) if key not in excluded}


def _digest_files(paths: Sequence[Path], root: Path) -> str:
    """sha256 over (relative path, bytes) in path order; CRLF is read as LF so a checkout's line endings do not count."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode('utf-8') + b'\0')
        digest.update(path.read_bytes().replace(b'\r\n', b'\n'))
        digest.update(b'\0')
    return digest.hexdigest()


def _expand(patterns: Sequence[str], root: Path) -> List[Path]:
    found = set()
    for pattern in patterns:
        found.update(p for p in root.glob(pattern) if p.is_file() and '__pycache__' not in p.parts)
    if not found:
        raise EpisodeResumeError(f'no file matches {list(patterns)} under {root}: the code fingerprint would be empty')
    return sorted(found, key=lambda p: p.relative_to(root).as_posix())


SCENARIO_CATALOG_ENV = 'UC3M_SCENARIO_CATALOG'


def _input_file_sha256(label: str, path) -> str:
    path = Path(path)
    if not path.is_file():
        raise EpisodeResumeError(f'{label} {path} does not exist: the run inputs cannot be fingerprinted')
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def _active_frozen_normalizer() -> Optional[Dict[str, Any]]:
    """The NormalizerSpec that uc3m's frozen_observation_limits installed on citylearn.building.Building, if any.

    native_entrypoint receives --normalizer and wraps the in-process launcher in frozen_observation_limits; the launcher
    itself has no --normalizer, so the bounds actually served to the environment are read from the installed hook.
    """
    module = sys.modules.get('citylearn.building')
    hook = getattr(getattr(module, 'Building', None), 'estimate_observation_space_limits', None)
    if hook is None or not str(getattr(hook, '__qualname__', '')).startswith('frozen_observation_limits.'):
        return None
    import inspect
    spec = inspect.getclosurevars(hook).nonlocals.get('spec')
    if not hasattr(spec, 'as_dict'):
        raise EpisodeResumeError('frozen observation bounds are active but their normalizer cannot be read: the run '
                                 'inputs cannot be fingerprinted')
    return spec.as_dict()


def input_fingerprint(normalizer=None) -> str:
    """sha256 of the run inputs outside the split folder, by content (their paths may differ between sessions).

    - ``scenario_catalog``: the file named by UC3M_SCENARIO_CATALOG (axis weights of the reward, tariff policy), or None;
    - ``normalizer``: the given --normalizer file, else the frozen bounds active in this process, else None.
    A named file that does not exist fails: an input that cannot be read cannot be verified.
    """
    catalog = os.environ.get(SCENARIO_CATALOG_ENV)
    parts: Dict[str, Any] = {'scenario_catalog': _input_file_sha256('scenario_catalog', catalog) if catalog else None}
    if normalizer is not None:
        parts['normalizer'] = {'file_sha256': _input_file_sha256('normalizer', normalizer)}
    else:
        active = _active_frozen_normalizer()
        parts['normalizer'] = None if active is None else {'frozen_bounds_sha256': hashlib.sha256(
            json.dumps(active, sort_keys=True).encode('utf-8')).hexdigest()}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode('utf-8')).hexdigest()


# D-M3-35: code and dataset fingerprint stored in the checkpoint counters.
def code_fingerprint(algorithm: str, schema_path, *, root: Optional[Path] = None, normalizer=None) -> Dict[str, str]:
    """sha256 of every code group the algorithm's trajectory depends on, of the run inputs (scenario catalog and
    normalizer, ``input_fingerprint``) and of its dataset (the schema folder; ``schema_path`` is required, SPEC-016
    D-V6-117: there is no default schema)."""
    root = Path(root or REPO_ROOT)
    algorithm = str(algorithm).upper()
    if algorithm not in CODE_GROUPS:
        raise EpisodeResumeError(f'no code fingerprint is defined for {algorithm}')
    groups = {**CODE_GROUPS['common'], **CODE_GROUPS[algorithm]}
    out = {name: _digest_files(_expand(patterns, root), root) for name, patterns in sorted(groups.items())}
    out['inputs'] = input_fingerprint(normalizer)
    if schema_path in (None, ''):
        raise EpisodeResumeError('code_fingerprint needs schema_path: there is no default schema (SPEC-016 D-V6-117)')
    schema = Path(schema_path).resolve()
    if not schema.is_file():
        raise EpisodeResumeError(f'schema {schema} does not exist: the dataset cannot be fingerprinted')
    data = sorted((p for p in schema.parent.rglob('*') if p.is_file()), key=lambda p: p.relative_to(schema.parent).as_posix())
    out['dataset'] = _digest_files(data, schema.parent)
    return out


# D-M3-35: refuse a resume with other arguments, code or dataset.
def verify_fingerprints(checkpoint: Mapping[str, Any], *, run: Mapping[str, str], code: Mapping[str, str]) -> None:
    """Refuse a resume whose arguments, code or dataset differ from the checkpoint's (names every difference)."""
    counters = checkpoint.get('counters') or {}
    stored_run, stored_code = counters.get('fingerprint'), counters.get('code_fingerprint')
    if not stored_run or not stored_code:
        raise EpisodeResumeError('the checkpoint has no run or code fingerprint (written before WP-ALG A1): it cannot '
                                 'be verified as the same run; start a new attempt')
    changed = sorted(k for k in set(stored_run) | set(run) if stored_run.get(k) != run.get(k))
    if changed:
        detail = ', '.join(f'{k}: {stored_run.get(k)} -> {run.get(k)}' for k in changed)
        raise EpisodeResumeError(f'the resume changes the run arguments {changed} ({detail})')
    changed = sorted(k for k in set(stored_code) | set(code) if stored_code.get(k) != code.get(k))
    if changed:
        raise EpisodeResumeError(f'the code or the dataset changed since the checkpoint: {changed}; an exact resume '
                                 'would continue a different run')


def fingerprint_counters(run: Mapping[str, str], code: Mapping[str, str]) -> Dict[str, Dict[str, str]]:
    """The counters entries every launcher stores with each episode checkpoint."""
    return {'fingerprint': dict(run), 'code_fingerprint': dict(code)}


# D-M3-35: the heuristic resume cannot replace the exact one.
def refuse_heuristic_resume_with_providers(resume_plan: Mapping[str, Any]) -> None:
    """WP-ALG audit M4: the legacy heuristic resume restores weights only (no providers, RNG or replay).

    The campaign entrypoint (uc3m native_entrypoint) registers its observer and supervisor as state providers and
    passes --no-resume or --resume-exact; if a heuristic resume ever became active under it, the supervision would
    continue from a state the weights do not match. Fail explicitly instead.
    """
    if resume_plan.get('active') and _PROVIDERS:
        raise EpisodeResumeError(
            f'the heuristic resume cannot restore the registered state providers {sorted(_PROVIDERS)}; '
            f'a supervised attempt resumes only with {RESUME_FLAG}')


def checkpoint_episode(output_dir: Path) -> Optional[int]:
    """Episodes a verified manifest records, without loading the state (None when there is none)."""
    manifest = _read_manifest(resume_root(output_dir))
    return None if manifest is None else int(manifest['episode'])


# SPEC-015 D-M3-69 (owner 2026-12-08, «continuar los pesos»): confirm and sensitivity start from the network weights
# of the retained final checkpoint of the frozen HPO configuration, not from zero. Only the networks are taken; the
# optimizers, the replay memory, the counters and the random generators start fresh with the attempt's own seed, so
# the attempt is a new run that continues the selected policy. An exact resume of the attempt itself (its own
# checkpoint) always takes precedence over these initial weights.
INIT_FLAG = '--init-weights-from'


def load_initial_weights(path, *, algorithm: str) -> Dict[str, Any]:
    """The verified network weights of an episode checkpoint: ``path`` is its ``resume`` folder or its parent."""
    root = Path(path)
    if not (root/MANIFEST).is_file() and (root/RESUME_DIR/MANIFEST).is_file():
        root = root/RESUME_DIR
    manifest = _read_manifest(root)
    if manifest is None:
        raise EpisodeResumeError(f'{root}: no episode checkpoint to take the initial weights from')
    if manifest.get('algorithm') != str(algorithm).upper():
        raise EpisodeResumeError(f'checkpoint of {manifest.get("algorithm")} cannot initialize {algorithm}')
    state_path = root/manifest['state']['path']
    if not state_path.is_file() or _sha256(state_path) != manifest['state']['sha256']:
        raise EpisodeResumeError(f'{state_path} is missing or changed after its checkpoint was recorded')
    state = torch.load(state_path, map_location='cpu', weights_only=False)
    if state.get('schema') != SCHEMA or int(state.get('episode', -1)) != int(manifest['episode']):
        raise EpisodeResumeError('the checkpoint state does not match its manifest')
    return {'modules': state['modules'], 'algorithm': manifest['algorithm'], 'episode': int(manifest['episode']),
            'source': str(root), 'state_sha256': manifest['state']['sha256']}


def install_initial_weights(modules: Mapping[str, Any], initial: Mapping[str, Any]) -> Dict[str, Any]:
    """Load ``initial['modules']`` into the live networks (strict: same names and shapes) and return the record."""
    stored = initial['modules']
    if set(modules) != set(stored):
        raise EpisodeResumeError(f'initial weights name networks {sorted(stored)} but the live policy has '
                                 f'{sorted(modules)}')
    for name, module in modules.items():
        if hasattr(module, 'load_state_dict'):
            module.load_state_dict(stored[name])
    return {'source': initial['source'], 'state_sha256': initial['state_sha256'],
            'source_episode': int(initial['episode']), 'networks': sorted(stored)}
