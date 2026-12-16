# Decisions implemented here (governance/decision_traceability.yaml):
#   FR-015.7: D03 action maps and masks
"""Shared CityLearn v3 training launch utilities for external MADRL backends."""
# Optional backends and Colab integrations are imported only on their execution
# paths; broad catches deliberately isolate those non-critical integrations.
# pylint: disable=broad-exception-caught,import-error,no-name-in-module
# pylint: disable=protected-access,redefined-outer-name,reimported,unused-argument
# pylint: disable=keyword-arg-before-vararg,dangerous-default-value

from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import hashlib
import importlib
import itertools
import json
import re
import os
import pickle
import shutil
import sys
import threading
import time
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, cast

# Force a headless matplotlib backend for every MADRL training script. Some external
# backends import matplotlib.pyplot at module load and call plt.savefig() at the end of
# their run loop. Inside Colab's headless Popen
# subprocesses an interactive backend raises and silently discards the whole
# finalization (no checkpoint, no results.json). Setting Agg here — imported by all
# train scripts before any backend — makes plotting safe for the entire pipeline.
os.environ.setdefault("MPLBACKEND", "Agg")
try:  # pragma: no cover - defensive: matplotlib may be absent in minimal envs
    import matplotlib

    matplotlib.use("Agg", force=True)
except Exception:
    pass

import numpy as np
from gym import spaces


SCRIPT_PATH = Path(__file__).resolve()
CITYLEARN_ROOT = SCRIPT_PATH.parents[1]
PROJECT_ROOT = SCRIPT_PATH.parents[2]
EXTERNAL_ROOT = PROJECT_ROOT / "external"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "citylearn_v3_madrl"
_CSV_CACHE_DIR = PROJECT_ROOT / "outputs" / "dataset_cache"
DATA_DIR_NAME = "data"
CHECKPOINT_DIR_NAME = "checkpoints"
FIGURES_DIR_NAME = "figures"
TABLES_DIR_NAME = "tables"
JOB_LAUNCHER_COMPLETE_MARKER = "job_launcher_complete.json"
SPACE_BOUND = 1.0e6
_DRIVE_FUSE_IO_ERRORS = (OSError, PermissionError)


def drive_path_exists(path: Path) -> bool:
    try:
        return Path(path).exists()
    except _DRIVE_FUSE_IO_ERRORS:
        return False


def drive_path_is_file(path: Path) -> bool:
    try:
        return Path(path).is_file()
    except _DRIVE_FUSE_IO_ERRORS:
        return False


def drive_path_is_dir(path: Path) -> bool:
    try:
        return Path(path).is_dir()
    except _DRIVE_FUSE_IO_ERRORS:
        return False


def is_colab_fuse_restricted_path(path: Path) -> bool:
    """Colab FUSE paths that often raise EPERM on stat/read (not for OUTPUT_ROOT)."""
    normalized = str(path).replace("\\", "/")
    return ".shortcut-targets-by-id" in normalized


def colab_workspace_run_path(workspace_root: Path, run_name: str) -> Path:
    return Path(workspace_root) / "outputs" / run_name


def fuse_canonical_run_candidates(
    mount_point: Path,
    run_name: str,
    *,
    project_name: str = "MADRLCitytleranflexresdr",
    shared_folder_id: str = "1ihH6RqL2KpevfCQEUXj7PP1aS2QYssAX",
) -> List[Path]:
    """Known FUSE layouts for the shared MADRLCitytleranflexresdr folder on Colab."""
    base = Path(mount_point) / ".shortcut-targets-by-id" / shared_folder_id
    return [
        base / project_name / "outputs" / run_name,
        base / "outputs" / run_name,
    ]


def resolve_fuse_canonical_run_path(
    mount_point: Path,
    run_name: str,
    *,
    project_name: str = "MADRLCitytleranflexresdr",
) -> Optional[Path]:
    for candidate in fuse_canonical_run_candidates(
        mount_point,
        run_name,
        project_name=project_name,
    ):
        if drive_path_is_dir(candidate):
            return candidate
    return None


def restricted_canonical_run_visible(
    mount_point: Path,
    run_name: str,
    *,
    project_name: str = "MADRLCitytleranflexresdr",
) -> bool:
    return resolve_fuse_canonical_run_path(
        mount_point,
        run_name,
        project_name=project_name,
    ) is not None


_MIRROR_ROOT_FILES = (
    "official_full_status.json",
    "run_context_manifest.json",
    "results.json",
)
_MIRROR_RESUMEN_FILES = (
    "episode_audit.json",
    "best_madrl_report.json",
)
_MIRROR_DATA_FILES = (
    "results.json",
    "timeseries.csv",
    "training_summary.json",
    JOB_LAUNCHER_COMPLETE_MARKER,
)


def _iter_selective_mirror_sources(fuse_src: Path) -> List[Path]:
    """Resume/skip artifacts only (no figures, tables, logs)."""
    fuse_src = Path(fuse_src)
    sources: List[Path] = []
    seen: set = set()

    def _add(path: Path) -> None:
        key = str(path)
        if key in seen:
            return
        seen.add(key)
        sources.append(path)

    for name in _MIRROR_ROOT_FILES:
        candidate = fuse_src / name
        if drive_path_is_file(candidate):
            _add(candidate)

    resumen = fuse_src / "resumen_comparativo"
    if drive_path_is_dir(resumen):
        for name in _MIRROR_RESUMEN_FILES:
            candidate = resumen / name
            if drive_path_is_file(candidate):
                _add(candidate)

    for algo in DEFAULT_REPORT_ALGORITHMS:
        for scen in DEFAULT_REPORT_SCENARIOS:
            run_dir = resolve_existing_job_run_dir(fuse_src, algo, scen, 0)
            if run_dir is None or not drive_path_is_dir(run_dir):
                continue
            marker = run_dir / "live_progress.json"
            if drive_path_is_file(marker):
                _add(marker)
            marker = run_dir / JOB_LAUNCHER_COMPLETE_MARKER
            if drive_path_is_file(marker):
                _add(marker)
            data_dir = run_dir / DATA_DIR_NAME
            if drive_path_is_dir(data_dir):
                for name in _MIRROR_DATA_FILES:
                    candidate = data_dir / name
                    if drive_path_is_file(candidate):
                        _add(candidate)
            ckpt_dir = run_dir / CHECKPOINT_DIR_NAME
            if not drive_path_is_dir(ckpt_dir):
                continue
            try:
                for pattern in ("**/*.pt", "**/*.pth", "**/value_normalizer.pt"):
                    for candidate in ckpt_dir.glob(pattern):
                        if drive_path_is_file(candidate):
                            _add(candidate)
            except _DRIVE_FUSE_IO_ERRORS:
                pass

    def _priority(path: Path) -> tuple:
        rel = str(path.relative_to(fuse_src)).replace("\\", "/").lower()
        if rel.endswith("/results.json"):
            return (0, 0, rel)
        if rel.endswith(f"/{JOB_LAUNCHER_COMPLETE_MARKER.lower()}") or rel.endswith("/live_progress.json"):
            return (0, 1, rel)
        if path.parent == fuse_src:
            return (0, 2, rel)
        if path.suffix.lower() in {".pt", ".pth"}:
            return (1, len(path.parts), rel)
        return (2, len(path.parts), rel)

    return sorted(sources, key=_priority)


def _mirror_plan_score(report: Mapping[str, Any]) -> tuple:
    return (
        int(report.get("completed") or 0),
        int(report.get("resumable") or 0),
        int(report.get("episodes_done") or 0),
    )


def fuse_mirror_plan_incomplete(
    fuse_src: Path,
    workspace_dst: Path,
    *,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
) -> bool:
    """True when MyDrive lacks skip/resume artefacts that exist on the FUSE canonical run."""
    fuse_src = Path(fuse_src)
    workspace_dst = Path(workspace_dst)
    if not drive_path_is_dir(fuse_src):
        return False
    try:
        fuse_report = build_jobs_resume_report(
            fuse_src,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            happo_rollout_threads=happo_rollout_threads,
        )
        ws_report = build_jobs_resume_report(
            workspace_dst,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            happo_rollout_threads=happo_rollout_threads,
        )
    except _DRIVE_FUSE_IO_ERRORS:
        return True
    return _mirror_plan_score(fuse_report) > _mirror_plan_score(ws_report)


def _mirror_should_copy_file(src: Path, dst: Path) -> bool:
    if not drive_path_is_file(src):
        return False
    if not drive_path_exists(dst):
        return True
    rel = str(src).replace("\\", "/").lower()
    if rel.endswith("/results.json") or rel.endswith(".pt") or rel.endswith(".pth"):
        return True
    if rel.endswith("/timeseries.csv") or rel.endswith(f"/{JOB_LAUNCHER_COMPLETE_MARKER.lower()}"):
        return True
    if JOB_LAUNCHER_COMPLETE_MARKER.lower() in rel:
        return True
    try:
        return dst.stat().st_size < src.stat().st_size
    except OSError:
        return True


def _mirror_workspace_ready(workspace_dst: Path) -> bool:
    if not madrl_output_run_has_artifacts(workspace_dst):
        return False
    for scen in DEFAULT_REPORT_SCENARIOS:
        run_dir = resolve_existing_job_run_dir(workspace_dst, "happo", scen, 0)
        if run_dir is None:
            continue
        ckpt_dir = run_dir / CHECKPOINT_DIR_NAME
        if not drive_path_is_dir(ckpt_dir):
            continue
        try:
            if any(ckpt_dir.rglob("*.pt")):
                return True
        except _DRIVE_FUSE_IO_ERRORS:
            continue
    return madrl_output_run_has_artifacts(workspace_dst)


def mirror_fuse_run_to_workspace(
    fuse_src: Path,
    workspace_dst: Path,
    *,
    verbose: bool = True,
    progress_every: int = 25,
    progress_seconds: float = 15.0,
) -> Dict[str, Any]:
    """Copy resume/skip artifacts from FUSE into writable MyDrive (selective, fast)."""
    fuse_src = Path(fuse_src)
    workspace_dst = Path(workspace_dst)
    report: Dict[str, Any] = {
        "fuse_src": str(fuse_src),
        "workspace_dst": str(workspace_dst),
        "copied": 0,
        "skipped": 0,
        "planned": 0,
        "ok": False,
    }
    if not drive_path_is_dir(fuse_src):
        report["error"] = "fuse_src_missing"
        return report

    workspace_dst.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    if verbose:
        print("[..] Planificando mirror selectivo en FUSE (escaneo .pt; 2-8 min)...", flush=True)
    sources = _iter_selective_mirror_sources(fuse_src)
    report["planned"] = len(sources)
    _log(
        f"[..] Mirror selectivo FUSE -> MyDrive "
        f"({len(sources)} artefactos resume/skip, no figures/logs)..."
    )

    last_progress = time.monotonic()
    for idx, src_file in enumerate(sources, start=1):
        rel = src_file.relative_to(fuse_src)
        dst_file = workspace_dst / rel
        try:
            dst_file.parent.mkdir(parents=True, exist_ok=True)
        except _DRIVE_FUSE_IO_ERRORS:
            report["skipped"] = int(report["skipped"]) + 1
            continue
        if not _mirror_should_copy_file(src_file, dst_file):
            report["skipped"] = int(report["skipped"]) + 1
            continue
        try:
            shutil.copy2(src_file, dst_file, follow_symlinks=False)
            report["copied"] = int(report["copied"]) + 1
        except _DRIVE_FUSE_IO_ERRORS:
            report["skipped"] = int(report["skipped"]) + 1

        now = time.monotonic()
        if verbose and (
            idx % progress_every == 0
            or (now - last_progress) >= progress_seconds
        ):
            _log(
                f"[..] Mirror progreso: {idx}/{len(sources)} "
                f"copiados={report['copied']} omitidos={report['skipped']}"
            )
            last_progress = now

    report["ok"] = _mirror_workspace_ready(workspace_dst)
    if verbose:
        _log(
            f"[..] Mirror terminado: copied={report['copied']} "
            f"skipped={report['skipped']} restorable={report['ok']}"
        )
    return report


def ensure_colab_drive_api_auth(*, verbose: bool = True) -> Optional[str]:
    """Initialize Colab user OAuth with Drive scopes (call after ``drive.mount``)."""
    if not _in_google_colab():
        return None
    try:
        from google.colab import auth as colab_auth

        colab_auth.authenticate_user()
        if verbose:
            print("[OK] OAuth Colab activo (Drive API opcional; mirror FUSE no lo requiere)", flush=True)
        return "colab-oauth"
    except Exception as exc:
        if verbose:
            print(
                f"[WARN] Drive API no disponible ({exc}); mirror FUSE sigue siendo la via principal.",
                flush=True,
            )
        return None


def prepare_colab_drive_mount_context(
    mount_point: Path,
    *,
    project_name: str = "MADRLCitytleranflexresdr",
    default_workspace: Optional[Path] = None,
    repo: Optional[Path] = None,
) -> Dict[str, str]:
    """Cell 1.5 only: mount workspace paths on MyDrive (no run audit, no copy)."""
    mount_point = Path(mount_point)
    fallback = Path(default_workspace or (mount_point / "MyDrive" / project_name))
    workspace = fallback
    discovered = discover_colab_gdrive_workspace(
        mount_point,
        project_name=project_name,
        repo=repo,
        audit_runs=False,
    )
    if discovered is not None:
        workspace = Path(discovered)
    outputs = workspace / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    pointer_value = None
    pointer_path = workspace / "latest_colab_output_root.txt"
    if drive_path_is_file(pointer_path):
        try:
            pointer_value = pointer_path.read_text(encoding="utf-8").strip()
        except _DRIVE_FUSE_IO_ERRORS:
            pointer_value = None
    return {
        "gdrive_root": str(workspace),
        "outputs_parent": str(outputs),
        "pointer_value": pointer_value or "",
        "shared_folder_url": CANONICAL_SHARED_DRIVE_URL,
    }


def print_colab_drive_mount_report(ctx: Mapping[str, Any]) -> None:
    """Human-readable output for notebook cell 1.5 (mount only)."""
    print(f"[OK] Workspace Drive: {ctx.get('gdrive_root')}")
    print(f"[OK] Outputs entrenamiento: {ctx.get('outputs_parent')}")
    pointer_value = str(ctx.get("pointer_value") or "").strip()
    if pointer_value:
        print(f"[INFO] Puntero en Drive: {pointer_value}")
    print(
        "[INFO] Verificacion de runs/checkpoints: celda 2.1 "
        "(esta celda solo monta MyDrive)."
    )


def ensure_project_paths() -> None:
    for path in (CITYLEARN_ROOT, PROJECT_ROOT):
        path_text = str(path)

        if path_text not in sys.path:
            sys.path.insert(0, path_text)


def add_external_path(*parts: str) -> Path:
    path = EXTERNAL_ROOT.joinpath(*parts)
    path_text = str(path)

    if path.exists() and path_text not in sys.path:
        sys.path.insert(0, path_text)

    return path


def install_noop_wandb() -> None:
    """Provide a tiny wandb stub for backends that import it unconditionally."""

    if "wandb" in sys.modules:
        return

    module = types.ModuleType("wandb")
    setattr(module, "run", types.SimpleNamespace(dir=str(DEFAULT_OUTPUT_ROOT / "wandb_stub")))
    setattr(
        module,
        "init",
        lambda *args, **kwargs: types.SimpleNamespace(
            dir=str(DEFAULT_OUTPUT_ROOT / "wandb_stub"),
            finish=lambda: None,
        ),
    )
    setattr(module, "log", lambda *args, **kwargs: None)
    sys.modules["wandb"] = module


def add_common_citylearn_args(parser: argparse.ArgumentParser) -> None:
    # SPEC-016 D-V6-117: required, there is no default schema (no retired building can be trained on).
    parser.add_argument("--schema-path", required=True, help="Schema of the site's split (required, no default).")
    parser.add_argument("--scenario", default="E1", help="CityLearn v3 scenario label.")
    parser.add_argument("--seed", default=0, type=int, help="Random seed.")
    parser.add_argument("--episode-time-steps", default=8760, type=int, help="Episode length for the launcher.")
    parser.add_argument(
        "--action-grid-levels",
        dest="action_grid_levels",
        default=0,
        type=int,
        help="SPEC-015 D-M3-7/D-M3-10: round continuous actions to the common grid of this many levels per "
             "equipment (0: off; it must equal citylearn.v3.action_grid.LEVELS).",
    )
    parser.add_argument("--output-dir", default=None, help="Directory for logs, models and summaries.")
    parser.add_argument(
        "--normalize-observations",
        dest="normalize_observations",
        action="store_true",
        default=True,
        help="Use CityLearn min-max observation normalization and cyclic time encoding before backend training.",
    )
    parser.add_argument(
        "--raw-observations",
        dest="normalize_observations",
        action="store_false",
        help="Disable observation normalization and feed raw CityLearn units to the backend.",
    )
    parser.add_argument(
        "--live-progress-interval",
        default=250,
        type=int,
        help="Environment steps between live_progress.json writes.",
    )
    parser.add_argument(
        "--artifact-profile",
        default="full",
        choices=("full", "efficient", "minimal"),
        help=(
            "Artifact write profile. full preserves legacy root/data CSV mirrors; "
            "efficient keeps canonical data CSVs and avoids duplicate heavy traces; "
            "minimal writes the smallest compatible artifact set."
        ),
    )
    parser.add_argument(
        "--trace-record-interval",
        default=1,
        type=int,
        help=(
            "Record one detailed per-agent trace row every N environment steps. "
            "Use 1 for full traces; larger values reduce memory and CSV I/O."
        ),
    )
    parser.add_argument(
        "--trace-detail",
        default="full",
        choices=("full", "compact"),
        help="full includes named observation/action columns; compact keeps summary and energy columns only.",
    )
    parser.add_argument(
        "--gpu-profile",
        default="auto",
        choices=("auto", "local4060_fast", "local4060", "balanced", "conservative", "aws"),
        help="Torch/CUDA runtime profile. local4060_fast keeps RTX 4060 runs lighter; local4060 enables larger local GPU settings.",
    )
    parser.add_argument(
        "--cuda-memory-fraction",
        default=None,
        type=float,
        help=(
            "Optional per-process CUDA memory cap in the range (0, 1]. "
            "Launchers set this from dedicated VRAM reported by nvidia-smi, "
            "not from Windows shared GPU memory."
        ),
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        default=True,
        help="Disable intra-job checkpoint resume when live_progress/checkpoints exist.",
    )


def configure_torch_runtime(
    torch_module=None,
    *,
    use_cuda: bool = False,
    torch_threads: Optional[int] = None,
    gpu_profile: str = "auto",
    cuda_memory_fraction: Optional[float] = None,
) -> Dict[str, Any]:
    """Configure Torch for MADRL training and return runtime metadata."""

    if torch_module is None:
        import torch as torch_module

    profile = str(gpu_profile or "auto").strip().lower()
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    if use_cuda:
        default_cuda_alloc_conf = (
            "max_split_size_mb:128"
            if sys.platform.startswith("win")
            else "expandable_segments:True,max_split_size_mb:128"
        )
        current_cuda_alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").strip()

        if not current_cuda_alloc_conf:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = default_cuda_alloc_conf
        elif sys.platform.startswith("win") and "expandable_segments" in current_cuda_alloc_conf.lower():
            parts = [
                part.strip()
                for part in current_cuda_alloc_conf.split(",")
                if part.strip() and not part.strip().lower().startswith("expandable_segments")
            ]
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(parts) if parts else "max_split_size_mb:128"

    requested_threads = _as_int(torch_threads)
    if requested_threads is not None and requested_threads > 0:
        try:
            torch_module.set_num_threads(requested_threads)
        except Exception:
            pass

    cuda_available = bool(torch_module.cuda.is_available())
    cuda_enabled = bool(use_cuda and cuda_available)
    matmul_precision = None
    tf32_allowed = False
    requested_cuda_memory_fraction = None
    cuda_memory_fraction_applied = None
    cuda_memory_fraction_error = None

    if cuda_memory_fraction is not None:
        try:
            requested_cuda_memory_fraction = float(cuda_memory_fraction)
        except Exception:
            requested_cuda_memory_fraction = None

    if hasattr(torch_module, "set_float32_matmul_precision"):
        matmul_precision = "high" if profile in {"auto", "local4060_fast", "local4060", "balanced", "aws"} else "highest"
        try:
            torch_module.set_float32_matmul_precision(matmul_precision)
        except Exception:
            matmul_precision = None

    if cuda_enabled:
        try:
            torch_module.cuda.set_device(0)
        except Exception:
            pass

        if requested_cuda_memory_fraction is not None:
            if 0.0 < requested_cuda_memory_fraction <= 1.0:
                try:
                    torch_module.cuda.set_per_process_memory_fraction(requested_cuda_memory_fraction, 0)
                    cuda_memory_fraction_applied = requested_cuda_memory_fraction
                except Exception as exc:
                    cuda_memory_fraction_error = str(exc)
            else:
                cuda_memory_fraction_error = (
                    f"cuda_memory_fraction outside (0, 1]: {requested_cuda_memory_fraction}"
                )

        try:
            torch_module.backends.cuda.matmul.allow_tf32 = profile != "conservative"
            tf32_allowed = bool(torch_module.backends.cuda.matmul.allow_tf32)
        except Exception:
            pass

        try:
            torch_module.backends.cudnn.allow_tf32 = profile != "conservative"
            torch_module.backends.cudnn.benchmark = profile in {"auto", "local4060_fast", "local4060", "balanced", "aws"}
        except Exception:
            pass

    device_name = None
    device_total_memory_gib = None

    if cuda_available:
        try:
            device_name = torch_module.cuda.get_device_name(0)
            device_total_memory_gib = float(torch_module.cuda.get_device_properties(0).total_memory / (1024**3))
        except Exception:
            pass

    return {
        "profile": profile,
        "cuda_requested": bool(use_cuda),
        "cuda_available": cuda_available,
        "cuda_enabled": cuda_enabled,
        "cuda_device": "cuda:0" if cuda_enabled else "cpu",
        "cuda_device_name": device_name,
        "cuda_device_total_memory_gib": device_total_memory_gib,
        "cuda_memory_fraction_requested": requested_cuda_memory_fraction,
        "cuda_memory_fraction_applied": cuda_memory_fraction_applied,
        "cuda_memory_fraction_error": cuda_memory_fraction_error,
        "torch_threads": requested_threads,
        "matmul_precision": matmul_precision,
        "tf32_allowed": tf32_allowed,
        "cudnn_benchmark": bool(cuda_enabled and profile in {"auto", "local4060_fast", "local4060", "balanced", "aws"}),
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    }


def effective_matd3_per_policy_buffer_size(
    total_buffer: int,
    *,
    num_agents: int,
    share_policy: bool = False,
) -> int:
    """Split a total replay budget across per-agent policies for MATD3.

    The marlbenchmark/off-policy ``MlpReplayBuffer`` allocates one
    ``MlpPolicyBuffer`` per policy when ``share_policy=False``. CityLearn v3
    uses one decentralized actor policy per agent (``num_agents``: one per building of the site
    schema, 14 in Iquitos), so a CLI ``--buffer-size 2000000`` would
    otherwise allocate ``num_agents``× that many transitions and OOM-kill the process.
    """
    total_buffer = max(1, int(total_buffer))
    num_agents = max(1, int(num_agents))
    if share_policy or num_agents <= 1:
        return total_buffer
    return max(500, total_buffer // num_agents)


def estimate_matd3_replay_ram_gib(
    *,
    per_policy_buffer: int,
    num_agents: int,
    obs_dim: int,
    share_obs_dim: int,
    act_dim: int,
    share_policy: bool = False,
    use_same_share_obs: bool = True,
) -> float:
    """Conservative RAM estimate for MATD3 numpy replay buffers (GiB)."""
    per_policy = max(1, int(per_policy_buffer))
    n_agents = max(1, int(num_agents))
    policies = 1 if share_policy else n_agents
    obs_dim = max(1, int(obs_dim))
    share_obs_dim = max(1, int(share_obs_dim))
    act_dim = max(1, int(act_dim))

    agents_per_policy = n_agents if share_policy else 1
    share_bytes = share_obs_dim * 4 * 2 if use_same_share_obs else agents_per_policy * share_obs_dim * 4 * 2
    bytes_per_policy_buffer = per_policy * (
        agents_per_policy * obs_dim * 4 * 2
        + share_bytes
        + agents_per_policy * act_dim * 4
        + agents_per_policy * 16
    )
    return (bytes_per_policy_buffer * policies) / float(1024 ** 3)


# Backward-compatible facade: one implementation lives in the application layer.
# Script launchers need the parent project on sys.path before importing UC3M.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from uc3m.application.training.layout import (  # noqa: E402
    ensure_artifact_layout,
    job_run_relative_parts,  # noqa: F401 - re-exported facade (tests/unit/application/training/test_layout.py)
    normalize_algorithm_dir,
    normalize_scenario_dir,
    resolve_job_run_dir,  # noqa: F401 - re-exported facade (colab scripts, tools/training)
)


def iter_job_run_dir_candidates(
    base: Path,
    algorithm: str,
    scenario: str,
    seed: int,
):
    """Possible run directories: new simple layout first, then legacy ``E1_seed_0``."""
    base = Path(base)
    algo_upper = normalize_algorithm_dir(algorithm)
    algo_lower = algorithm.strip().lower()
    scen = scenario.strip().upper()
    seed = int(seed)
    simple = normalize_scenario_dir(scen, seed)
    legacy = f"{scen}_seed_{seed}"
    patterns = (
        base / algo_upper / simple,
        base / algo_lower / simple,
        base / algo_upper / legacy,
        base / algo_lower / legacy,
    )
    seen = set()
    for path in patterns:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        yield path


def job_run_dir_has_artifacts(run_dir: Path) -> bool:
    """True when a run folder contains resume/skip signals (not an empty mkdir stub)."""
    run_dir = Path(run_dir)
    data = run_dir / DATA_DIR_NAME
    if drive_path_is_file(data / "results.json"):
        return True
    if drive_path_is_file(run_dir / "live_progress.json"):
        return True
    if drive_path_is_file(data / JOB_LAUNCHER_COMPLETE_MARKER):
        return True
    if drive_path_is_file(run_dir / JOB_LAUNCHER_COMPLETE_MARKER):
        return True
    ckpt = run_dir / CHECKPOINT_DIR_NAME
    if drive_path_is_dir(ckpt):
        try:
            if any(ckpt.rglob("*")):
                return True
        except _DRIVE_FUSE_IO_ERRORS:
            pass
    return False


def resolve_existing_job_run_dir(
    base: Path,
    algorithm: str,
    scenario: str,
    seed: int,
) -> Optional[Path]:
    """Return an existing run directory (new or legacy layout), or None.

    Prefer directories that already hold training artifacts so an empty canonical
    ``HAPPO/E1`` stub (created by a prior launcher pass) does not hide a populated
    legacy ``happo/E1_seed_0`` tree on Drive.
    """
    fallback: Optional[Path] = None
    for candidate in iter_job_run_dir_candidates(base, algorithm, scenario, seed):
        if not drive_path_is_dir(candidate):
            continue
        if job_run_dir_has_artifacts(candidate):
            return candidate
        if fallback is None:
            fallback = candidate
    return fallback


def job_run_dir_for_launcher(
    base: Path,
    algorithm: str,
    scenario: str,
    seed: int,
    *,
    create_if_missing: bool = False,
) -> Path:
    """Resolve the run directory the launcher should read/write for one job."""
    existing = resolve_existing_job_run_dir(base, algorithm, scenario, seed)
    if existing is not None:
        return existing
    canonical = next(iter_job_run_dir_candidates(base, algorithm, scenario, seed))
    if create_if_missing:
        canonical.mkdir(parents=True, exist_ok=True)
    return canonical


def resolve_output_dir(output_dir: Optional[str], algorithm: str, scenario: str, seed: int) -> Path:
    base = Path(output_dir) if output_dir else DEFAULT_OUTPUT_ROOT / normalize_algorithm_dir(algorithm)
    scen = scenario.strip().upper()
    seed = int(seed)
    simple = normalize_scenario_dir(scen, seed)
    legacy = f"{scen}_seed_{seed}"
    # Callers such as regenerate_happo_kpis may pass the full run folder (HAPPO/E1 or
    # happo/E1_seed_0). Do not append the scenario segment twice.
    if base.name in {simple, legacy}:
        base.mkdir(parents=True, exist_ok=True)
        return base
    path = base / simple
    path.mkdir(parents=True, exist_ok=True)
    return path


def start_live_progress_heartbeat(
    adapter,
    interval_seconds: int,
    *,
    active_stage: str,
    note: Optional[str] = None,
    initial_stage: Optional[str] = None,
    initial_note: Optional[str] = None,
):
    """Start a daemon heartbeat thread for external MADRL backend update phases."""

    if adapter is None or not hasattr(adapter, "write_live_heartbeat"):
        return None, None

    interval_seconds = int(interval_seconds)
    if interval_seconds <= 0:
        return None, None

    stop_event = threading.Event()

    if initial_stage:
        try:
            adapter.write_live_heartbeat(stage=initial_stage, note=initial_note or note)
        except Exception:
            pass

    def heartbeat_loop() -> None:
        while not stop_event.wait(interval_seconds):
            try:
                adapter.write_live_heartbeat(stage=active_stage, note=note)
            except Exception:
                pass
            # Flush buffered checkpoint/live_progress writes to Drive so an abrupt
            # Colab disconnect cannot discard recent resumable progress.
            flush_filesystem_buffers()

    thread = threading.Thread(
        target=heartbeat_loop,
        name=f"{active_stage}-live-progress-heartbeat",
        daemon=True,
    )
    thread.start()
    return stop_event, thread


def stop_live_progress_heartbeat(stop_event, thread, *, timeout_seconds: float = 5.0) -> None:
    """Stop a heartbeat returned by ``start_live_progress_heartbeat``."""

    if stop_event is not None:
        stop_event.set()

    if thread is not None:
        thread.join(timeout=timeout_seconds)


def _colab_mydrive_mount_active() -> bool:
    """True when running on Colab with the writable MyDrive FUSE mount."""
    return os.path.isdir("/content/drive/MyDrive")


def flush_filesystem_buffers() -> None:
    """Force OS-level flush of buffered writes to durable storage.

    On Colab the Google Drive FUSE mount buffers writes asynchronously, so an
    abrupt runtime crash/disconnect can silently discard recently written
    checkpoints and ``live_progress.json`` before they reach Drive's backend.
    ``os.sync()`` flushes every dirty buffer (including the FUSE backend) so the
    resumable artifacts survive an interruption. No-op on platforms without
    ``os.sync`` (e.g. Windows during local validation).

    Skips global ``os.sync()`` on Colab MyDrive: with 3 parallel HAPPO jobs each
    heartbeat called ``sync()`` and the mount stalled for many minutes (step frozen
    at ~60/8760). Per-file ``fsync_file`` after critical writes remains in place.
    """
    mode = str(os.environ.get("CITYLEARN_DRIVE_OS_SYNC", "auto")).strip().lower()
    if mode in {"0", "false", "no", "skip", "off"}:
        return
    if mode == "auto" and _colab_mydrive_mount_active():
        return

    sync_fn = getattr(os, "sync", None)
    if sync_fn is None:
        return
    try:
        sync_fn()  # pylint: disable=not-callable
    except Exception:
        pass


def fsync_file(path: Path, *, allow_mydrive: bool = False) -> None:
    """Best-effort durable flush of a single file to disk/Drive.

    On Colab MyDrive (``CITYLEARN_DRIVE_FSYNC=auto``) skips fsync by default.
    Pass ``allow_mydrive=True`` for throttled live_progress flushes so the monitor
    process sees worker updates across FUSE without global ``os.sync()``.
    """
    mode = str(os.environ.get("CITYLEARN_DRIVE_FSYNC", "auto")).strip().lower()
    if mode in {"0", "false", "no", "skip", "off"}:
        return
    if mode == "auto" and _colab_mydrive_mount_active() and not allow_mydrive:
        return

    try:
        fd = os.open(str(path), os.O_RDONLY)
    except (OSError, ValueError):
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _live_progress_should_fsync(payload: Mapping[str, Any]) -> bool:
    """Throttled fsync for cross-process monitor on Drive; skip heartbeats."""
    if payload.get("backend_training_active"):
        return False
    status = str(payload.get("live_status") or "")
    if status.startswith(("happo_backend", "matd3_backend", "maac_backend")):
        return False

    ep_step = int(payload.get("episode_step") or 0)
    ep_len = max(int(payload.get("episode_time_steps") or 8760), 1)
    if ep_step >= ep_len - 1 or status in {"training_finalized", "resume_preload_lightweight"}:
        return True
    # Visible to panel every 300 env steps without the global-step %300 stall bug.
    return ep_step > 0 and ep_step % 300 == 0


def _artifact_layout_payload(dirs: Mapping[str, Path]) -> Dict[str, str]:
    return {name: str(path) for name, path in dirs.items()}


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    from uc3m.application.training.persistence import write_json_atomic
    write_json_atomic(path, data)


def _write_json_mirrors(paths: Sequence[Path], data: Mapping[str, Any]) -> None:
    for path in paths:
        write_json(path, data)


def _as_float(value) -> Optional[float]:
    try:
        output = float(value)
    except (TypeError, ValueError):
        return None

    return output if np.isfinite(output) else None


def _as_int(value) -> Optional[int]:
    try:
        output = int(value)
    except (TypeError, ValueError):
        return None

    return output


def _series_value(owner, name: str, index: Optional[int]) -> Optional[float]:
    values = getattr(owner, name, None)

    if values is None:
        return None

    try:
        array = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None

    if array.size == 0:
        return None

    if index is None:
        index = array.size - 1

    index = max(0, min(int(index), array.size - 1))
    return _as_float(array[index])


def _district_current_scalar(citylearn_env, attr: str, time_step) -> Optional[float]:
    """Sum attr[time_step] across buildings without triggering the env-level DataFrame property.

    The env-level properties (e.g. net_electricity_consumption_without_storage) build a full
    pd.DataFrame of shape (n_buildings, n_steps_so_far) on every call — O(n) memory per step,
    O(n^2) total. This helper reads the per-building list directly and sums, which is O(1).
    """
    buildings = getattr(citylearn_env, "buildings", None) or []
    if not buildings:
        return None
    total = 0.0
    for b in buildings:
        series = getattr(b, attr, None)
        if series is None:
            return None
        try:
            idx = int(time_step) if time_step is not None else len(series) - 1
            idx = max(0, min(idx, len(series) - 1))
            total += float(series[idx])
        except (IndexError, TypeError, ValueError):
            return None
    return total


def _mean_current_building_signal(citylearn_env, source_name: str, series_name: str, index: Optional[int]) -> Optional[float]:
    values = []

    for building in getattr(citylearn_env, "buildings", []):
        source = getattr(building, source_name, None)
        value = _series_value(source, series_name, index) if source is not None else None

        if value is not None:
            values.append(value)

    if not values:
        return None

    return float(np.mean(values))


def _compact_array_stats(values: Sequence[float] | np.ndarray) -> Dict[str, Optional[float]]:
    try:
        array = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        array = np.asarray([], dtype=float)

    array = array[np.isfinite(array)]

    if array.size == 0:
        return {
            "mean": None,
            "min": None,
            "max": None,
            "l2": None,
        }

    return {
        "mean": float(array.mean()),
        "min": float(array.min()),
        "max": float(array.max()),
        "l2": float(np.linalg.norm(array)),
    }


def _csv_safe(value):
    if value is None:
        return ""

    if isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, np.generic):
        return value.item()

    return json.dumps(value, sort_keys=True, default=str)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Atomically write rows to a CSV (tmp file + replace) so a crash mid-write never
    leaves a half-written/torn file on Drive."""
    from uc3m.application.training.persistence import write_csv_atomic
    write_csv_atomic(path, rows)


def _write_csv_mirrors(paths: Sequence[Path], rows: Sequence[Mapping[str, Any]]) -> None:
    for path in paths:
        write_csv(path, rows)


def _adapter_trace_rows(adapter) -> Sequence[Mapping[str, Any]]:
    """The attempt's whole step trace; streamed from disk when the adapter persists it (D-M3-20)."""
    if adapter is None:
        return []
    if hasattr(adapter, "flushed_trace_rows"):
        return adapter.flushed_trace_rows()
    return list(getattr(adapter, "trace_records", []) or [])


def _adapter_trace_row_count(adapter) -> int:
    if adapter is None:
        return 0
    if hasattr(adapter, "trace_row_count"):
        return int(adapter.trace_row_count())
    return len(getattr(adapter, "trace_records", []) or [])


def _write_trace_outputs(paths: Sequence[Path], rows: Sequence[Mapping[str, Any]]) -> None:
    """Write the trace CSVs. A trace streamed from its own file is already written there; any other
    output path gets a byte copy of it (atomic), never a rebuild through memory (D-M3-20)."""
    if not isinstance(rows, PersistedTraceRows):
        _write_csv_mirrors(paths, rows)
        return
    source = rows.path.resolve()
    if rows.skip and source.is_file():
        # The written trace holds the attempt's records only, as the rewrite from memory did: drop the
        # leading warm-up rows, streaming, under the file's own header.
        tmp_path = source.with_name(f"{source.name}.{os.getpid()}.{time.time_ns()}.records.tmp")
        try:
            with source.open("r", newline="", encoding="utf-8") as src, \
                    tmp_path.open("w", newline="", encoding="utf-8") as dst:
                reader = csv.reader(src)
                writer = csv.writer(dst)
                header = next(reader, None)
                if header is not None:
                    writer.writerow(header)
                    for line in itertools.islice(reader, rows.skip, None):
                        writer.writerow(line)
            tmp_path.replace(source)
            fsync_file(source)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        rows.skip = 0
    for path in paths:
        target = Path(path)
        if target.resolve() == source:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.{os.getpid()}.{time.time_ns()}.copy.tmp")
        try:
            if source.is_file():
                shutil.copyfile(source, tmp_path)
            else:
                tmp_path.write_text("", encoding="utf-8")
            tmp_path.replace(target)
            fsync_file(target)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)


_CSV_INT = re.compile(r'^-?\d+$')


def decode_csv_cell(text: Any) -> Any:
    """Invert uc3m persistence._csv_safe for a scalar cell written by the adapter (SPEC-015 D-M3-14).

    None was written as '', bools as 'True'/'False', ints and floats with str() (a float's str round-trips
    exactly); anything else stays a string. Rows a resume reloads into memory must have their types back:
    a reloaded 'False' is truthy and would count every reloaded row as a finished episode.
    """
    if not isinstance(text, str):
        return text
    if text == '':
        return None
    if text in ('True', 'False'):
        return text == 'True'
    if _CSV_INT.match(text):
        return int(text)
    try:
        return float(text)
    except ValueError:
        return text


def _decoded_csv_rows(path: Path) -> List[Dict[str, Any]]:
    return [{key: decode_csv_cell(value) for key, value in row.items()} for row in read_csv_rows(path)]


def open_csv_text(path: Path):
    """Open a CSV for reading as text; a ``.gz`` file is read through gzip (SPEC-015 D-M3-70)."""
    path = Path(path)
    if path.suffix == GZIP_SUFFIX:
        return gzip.open(path, "rt", newline="", encoding="utf-8")
    return path.open("r", newline="", encoding="utf-8")


def read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    """Read a CSV written by write_csv back into a list of dict rows (values as str)."""
    path = Path(path)
    if not path.is_file():
        return []
    try:
        with open_csv_text(path) as file:
            return [dict(row) for row in csv.DictReader(file)]
    except Exception:
        return []


def iter_decoded_csv_rows(path: Path):
    """Stream the rows of a CSV written by write_csv, one decoded dict at a time (never the whole file)."""
    path = Path(path)
    if not path.is_file():
        return
    with open_csv_text(path) as file:
        for row in csv.DictReader(file):
            yield {key: decode_csv_cell(value) for key, value in row.items()}


def count_csv_rows(path: Path) -> int:
    """Data rows of a CSV written by write_csv (quoted newlines counted correctly), streaming."""
    path = Path(path)
    if not path.is_file():
        return 0
    with open_csv_text(path) as file:
        return max(0, sum(1 for _ in csv.reader(file)) - 1)


# SPEC-015 D-M3-70 (owner 2026-12-12, «comprime trace.csv y conserva todo»): the step trace of a finished attempt is
# kept whole, compressed with gzip. It held one row per building and step with 263 columns, about 103 MB per 8760-step
# episode; the factura_v27 screening on the Colab H100 lost 0.44 GiB of local disk a minute and the campaign's traces
# came to about 550 GiB, against 224 GiB of disk. gzip level 6 measured 7.1:1 on a factura_v26 trace. The trace is
# written plain while the attempt trains, because an exact resume cuts it back to its checkpoint size.
GZIP_SUFFIX = ".gz"
TRACE_GZIP_LEVEL = 6
TRACE_COMPRESSION_RECORD = "trace_compression.json"
_COPY_CHUNK = 1 << 20


def trace_file(directory: Path, name: str = "trace.csv") -> Optional[Path]:
    """The trace of a run directory: the plain CSV while it trains, its ``.gz`` once compressed, else None."""
    plain = Path(directory) / name
    if plain.is_file():
        return plain
    packed = plain.with_name(plain.name + GZIP_SUFFIX)
    return packed if packed.is_file() else None


def compress_trace_file(path: Path) -> Dict[str, Any]:
    """Replace ``path`` by ``path.gz`` holding the same bytes, verified before the plain file is removed.

    The sha256 of the plain bytes is taken while compressing and again from the decompressed copy; only when both
    match is the copy published (atomic rename) and the plain file deleted. The record goes to
    ``trace_compression.json`` beside it, so the archive states the plain size, rows and digest it stands for.
    """
    path = Path(path)
    target = path.with_name(path.name + GZIP_SUFFIX)
    staging = path.with_name(f"{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
    plain_digest, plain_size, rows = hashlib.sha256(), 0, 0
    try:
        with path.open("rb") as source, gzip.open(staging, "wb", compresslevel=TRACE_GZIP_LEVEL) as packed:
            for block in iter(lambda: source.read(_COPY_CHUNK), b""):
                plain_digest.update(block)
                plain_size += len(block)
                rows += block.count(b"\n")
                packed.write(block)
        check = hashlib.sha256()
        with gzip.open(staging, "rb") as packed:
            for block in iter(lambda: packed.read(_COPY_CHUNK), b""):
                check.update(block)
        if check.hexdigest() != plain_digest.hexdigest():
            raise OSError(f"{staging}: decompressed bytes differ from {path}")
        fsync_file(staging)
        staging.replace(target)
    finally:
        if staging.exists():
            staging.unlink(missing_ok=True)
    record = {"file": target.name, "source": path.name, "format": "gzip", "level": TRACE_GZIP_LEVEL,
              "plain_bytes": plain_size, "plain_sha256": plain_digest.hexdigest(), "lines": rows,
              "compressed_bytes": target.stat().st_size, "decision": "SPEC-015 D-M3-70"}
    record_path = path.parent / TRACE_COMPRESSION_RECORD
    try:
        records = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else []
    except (OSError, ValueError):
        records = []
    records = [r for r in records if isinstance(r, dict) and r.get("file") != target.name] + [record]
    from uc3m.application.training.persistence import write_json_atomic
    write_json_atomic(record_path, records)
    path.unlink()
    return record


def restore_compressed_trace(path: Path) -> bool:
    """Bring back the plain ``path`` from ``path.gz`` (an exact resume cut after the compression). Idempotent."""
    path = Path(path)
    packed = path.with_name(path.name + GZIP_SUFFIX)
    if path.is_file() or not packed.is_file():
        return False
    staging = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with gzip.open(packed, "rb") as source, staging.open("wb") as plain:
            shutil.copyfileobj(source, plain, _COPY_CHUNK)
        fsync_file(staging)
        staging.replace(path)
    finally:
        if staging.exists():
            staging.unlink(missing_ok=True)
    packed.unlink()
    return True


# Unwritten trace rows an adapter may hold before it appends them to data/trace.csv (D-M3-20): ~0.5 GiB of
# 579-column rows, against ~6 GiB for the whole 8760-step episode (sized in 2026 on the inherited package dataset,
# since retired, D-V6-117; the trace grows with the agents of the site schema).
TRACE_FLUSH_ROWS = 10000


class PersistedTraceRows(Sequence):
    """The step trace of an attempt read back from ``data/trace.csv`` on demand (SPEC-015 D-M3-20).

    factura_v18 kept every trace row in memory for the whole attempt: one row per agent and step with
    up to 579 columns, about 6 GiB more per 8760-step episode, and a resume reloaded the whole file.
    The attempts of the 2026-12-01 screening were killed by the kernel's OOM killer at 23-33 GiB. The
    adapter now writes each finished episode to the CSV and drops it from memory; readers at the end of
    the attempt stream the file instead. Iteration yields the same decoded rows the file holds, then the
    rows not yet written (``tail``); ``len`` and slices stream the file without keeping it.
    """

    def __init__(self, path: Path, tail: Sequence[Mapping[str, Any]] = (), count: Optional[int] = None,
                 skip: int = 0):
        # ``skip``: leading file rows that are not part of the attempt's records (the warm-up rows an
        # adapter wrote before clear_records), left out exactly as the in-memory list left them out.
        self.path = Path(path)
        self._tail = list(tail)
        self._count = count
        self.skip = max(0, int(skip))

    def __iter__(self):
        yield from itertools.islice(iter_decoded_csv_rows(self.path), self.skip, None)
        yield from self._tail

    def __len__(self) -> int:
        if self._count is None:
            self._count = max(0, count_csv_rows(self.path) - self.skip)
        return self._count + len(self._tail)

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step != 1:
                raise ValueError("PersistedTraceRows supports contiguous slices only")
            return list(itertools.islice(iter(self), start, max(start, stop)))
        size = len(self)
        position = index + size if index < 0 else index
        if not 0 <= position < size:
            raise IndexError(index)
        return next(itertools.islice(iter(self), position, None))


def _stream_rewrite_csv_rows_lt_episode(
    path: Path,
    *,
    completed_episodes: int,
    dedup_keys: Sequence[str],
) -> Tuple[int, Optional[List[str]]]:
    """Stream-filter a large incremental CSV without loading it all into RAM.

    Keeps rows with ``episode < completed_episodes``, deduplicating by ``dedup_keys``.
    Rewrites the file atomically when rows would be dropped; returns kept row count.
  """
    path = Path(path)
    if not path.is_file() or int(completed_episodes) <= 0:
        return 0, None
    completed = int(completed_episodes)
    seen: set = set()
    kept = 0
    fieldnames: Optional[List[str]] = None
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.rewrite.tmp")
    rewrite_needed = False
    try:
        with path.open("r", newline="", encoding="utf-8") as src:
            reader = csv.DictReader(src)
            fieldnames = list(reader.fieldnames or [])
            if not fieldnames:
                return 0, None
            with tmp_path.open("w", newline="", encoding="utf-8") as dst:
                writer = csv.DictWriter(dst, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                for row in reader:
                    ep = _as_int(row.get("episode"))
                    if ep is None or ep >= completed:
                        rewrite_needed = True
                        continue
                    signature = tuple(str(row.get(k)) for k in dedup_keys)
                    if signature in seen:
                        rewrite_needed = True
                        continue
                    seen.add(signature)
                    writer.writerow({key: _csv_safe(row.get(key)) for key in fieldnames})
                    kept += 1
        if rewrite_needed:
            tmp_path.replace(path)
            fsync_file(path)
        else:
            tmp_path.unlink(missing_ok=True)
        return kept, fieldnames
    except Exception:
        # SPEC-015 D-M3-14, total audit 2026-12-08 (high): a read error (Drive FUSE OSError, a corrupt line) was
        # returned as 0 kept rows; the resumed segment then rewrote timeseries.csv and trace.csv with its own episodes
        # only. The error now propagates so the resume stops instead of losing the earlier segments.
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _dedup_rows_keep_first(
    rows: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
) -> List[Dict[str, Any]]:
    """Drop duplicate rows sharing the same `keys`, keeping the FIRST occurrence.

    Used on resume to clean an incremental CSV that a buggy/old run polluted with
    duplicate (episode, step[, agent]) rows, guaranteeing one row per key in file order.
    """
    seen: set = set()
    out: List[Dict[str, Any]] = []
    for row in rows:
        signature = tuple(str(row.get(k)) for k in keys)
        if signature in seen:
            continue
        seen.add(signature)
        out.append(dict(row))
    return out


def _append_csv_rows_stable_schema(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    """Append rows to a CSV using a KNOWN-STABLE header (no new keys).

    Callers must guarantee every row's keys are a subset of `fieldnames`; schema
    growth is handled by a full atomic rewrite in the recorder, not here.
    """
    from uc3m.application.training.persistence import append_csv_stable_schema
    append_csv_stable_schema(path, rows, fieldnames)


def _rewrite_csv_with_header(path: Path, fieldnames: Sequence[str]) -> None:
    """Rewrite a CSV under a wider header, streaming row by row, then swap it in atomically.

    Cells of the new columns stay empty (decoded as None), as a full rewrite from memory left them.
    """
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.widen.tmp")
    try:
        with path.open("r", newline="", encoding="utf-8") as src, \
                tmp_path.open("w", newline="", encoding="utf-8") as dst:
            writer = csv.DictWriter(dst, fieldnames=list(fieldnames), extrasaction="raise")
            writer.writeheader()
            for row in csv.DictReader(src):
                writer.writerow({key: ("" if row.get(key) is None else row.get(key)) for key in fieldnames})
        tmp_path.replace(path)
        fsync_file(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _write_markdown_table(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("_No rows generated._\n", encoding="utf-8")
        return

    columns = sorted({key for row in rows for key in row.keys()})
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]

    for row in rows:
        values = [str(_csv_safe(row.get(column))).replace("|", "\\|") for column in columns]
        lines.append("| " + " | ".join(values) + " |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _resolve_objective_env(candidate):
    if candidate is None:
        return None

    if hasattr(candidate, "adapter"):
        adapter = getattr(candidate, "adapter", None)

        if adapter is not None and hasattr(adapter, "env"):
            return adapter.env

    if hasattr(candidate, "envs"):
        envs = getattr(candidate, "envs")
        if envs:
            return _resolve_objective_env(envs[0])

    if hasattr(candidate, "env") and candidate.__class__.__name__ not in {"CityLearnDecPOMDPEnv"}:
        nested = getattr(candidate, "env")
        if nested is not candidate:
            return _resolve_objective_env(nested)

    return candidate


def _resolve_adapter(candidate):
    if candidate is None:
        return None

    if hasattr(candidate, "adapter"):
        return candidate.adapter

    if hasattr(candidate, "envs"):
        envs = getattr(candidate, "envs")

        if envs:
            return _resolve_adapter(envs[0])

    if hasattr(candidate, "env") and candidate.__class__.__name__ not in {"CityLearnDecPOMDPEnv"}:
        nested = getattr(candidate, "env")

        if nested is not candidate:
            return _resolve_adapter(nested)

    return None


def _empty_objectives() -> Dict[str, Any]:
    from citylearn.v3.objectives import objective_manifest

    return {
        "manifest": objective_manifest(),
        "axes": {},
        "project_axis_metrics": {},
        "axis_kpis": {},
        "supporting_values": {},
        "all_values": {},
        "kpi_frame_rows": 0,
        "building_axis_kpis": {},
        "building_objective_kpis": [],
        "building_count": 0,
    }


def _adapter_completed_objectives(adapter) -> Optional[Mapping[str, Any]]:
    if adapter is None:
        return None

    objectives = getattr(adapter, "last_completed_objectives", None)

    if isinstance(objectives, Mapping) and "all_values" in objectives:
        return objectives

    return None


def _last_timeseries_row(adapter) -> Dict[str, Any]:
    rows = getattr(adapter, "timeseries_records", None) if adapter is not None else None

    if not rows:
        return {}

    return dict(rows[-1])


def _report_source_metadata(candidate, adapter, objective_env, source_type: str) -> Dict[str, Any]:
    last_row = _last_timeseries_row(adapter)
    return {
        "type": source_type,
        "candidate_class": candidate.__class__.__name__ if candidate is not None else None,
        "objective_env_class": objective_env.__class__.__name__ if objective_env is not None else None,
        "adapter_class": adapter.__class__.__name__ if adapter is not None else None,
        "adapter_algorithm": getattr(adapter, "algorithm", None) if adapter is not None else None,
        "completed_episode_count": getattr(adapter, "completed_episode_count", 0) if adapter is not None else 0,
        "last_completed_episode": getattr(adapter, "last_completed_episode", None) if adapter is not None else None,
        "last_completed_global_step": getattr(adapter, "last_completed_global_step", None) if adapter is not None else None,
        "last_completed_time_step": getattr(adapter, "last_completed_time_step", None) if adapter is not None else None,
        "last_recorded_global_step": last_row.get("global_step"),
        "last_recorded_episode": last_row.get("episode"),
        "last_recorded_episode_step": last_row.get("episode_step"),
        "last_recorded_time_step": last_row.get("time_step"),
        "last_recorded_all_done": last_row.get("all_done"),
        "timeseries_rows": len(getattr(adapter, "timeseries_records", []) or []) if adapter is not None else 0,
        "trace_rows": _adapter_trace_row_count(adapter),
        "episode_time_steps": getattr(adapter, "episode_time_steps", None) if adapter is not None else None,
        "snapshot_error": getattr(adapter, "last_completed_snapshot_error", None) if adapter is not None else None,
    }


def _report_warnings(report_source: Mapping[str, Any], objectives: Mapping[str, Any]) -> List[Dict[str, Any]]:
    warnings: List[Dict[str, Any]] = []
    source_type = report_source.get("type")
    last_all_done = report_source.get("last_recorded_all_done")

    if source_type == "current_environment" and last_all_done is False:
        warnings.append({
            "severity": "warning",
            "code": "current_env_incomplete",
            "message": "The current environment was not at an all_done episode boundary when KPIs were evaluated.",
        })

    if source_type == "last_completed_episode_snapshot" and last_all_done is False:
        warnings.append({
            "severity": "info",
            "code": "using_completed_snapshot_after_backend_reset",
            "message": "The backend current environment is incomplete; KPIs come from the last completed episode snapshot.",
        })

    if report_source.get("snapshot_error"):
        warnings.append({
            "severity": "warning",
            "code": "completed_snapshot_error",
            "message": str(report_source["snapshot_error"]),
        })

    if not objectives.get("all_values") and source_type != "none":
        warnings.append({
            "severity": "warning",
            "code": "empty_objective_values",
            "message": "Objective evaluation returned no all_values.",
        })

    return warnings


def citylearn_v3_training_report(candidate) -> Dict[str, Any]:
    """Return standardized CityLearn v2 KPI reporting for a launcher.

    The report is intentionally shared by HAPPO, MATD3 and MAAC so each
    algorithm writes the same objective-axis KPIs. Project metrics are the
    three thesis axes: flexibility, CO2 emissions and costs.
    """

    from citylearn.v3.objectives import evaluate_objectives

    adapter = _resolve_adapter(candidate)
    objective_env = _resolve_objective_env(candidate)
    completed_objectives = _adapter_completed_objectives(adapter)

    objectives: Mapping[str, Any]
    if completed_objectives is not None:
        objectives = completed_objectives
        source_type = "last_completed_episode_snapshot"
    elif objective_env is None:
        objectives = _empty_objectives()
        source_type = "none"
    else:
        objectives = cast(Mapping[str, Any], evaluate_objectives(objective_env))
        source_type = "current_environment"

    report_source = _report_source_metadata(candidate, adapter, objective_env, source_type)

    return {
        "project_axis_metrics": objectives["project_axis_metrics"],
        "objective_axis_kpis": objectives["axes"],
        "axis_kpis": objectives["axis_kpis"],
        "supporting_values": objectives["supporting_values"],
        "all_values": objectives["all_values"],
        "kpi_frame_rows": objectives["kpi_frame_rows"],
        "building_axis_kpis": objectives.get("building_axis_kpis", {}),
        "building_objective_kpis": list(
            cast(Sequence[Mapping[str, Any]], objectives.get("building_objective_kpis") or [])
        ),
        "building_count": int(cast(Any, objectives.get("building_count") or 0)),
        "objective_manifest": objectives["manifest"],
        "report_source": report_source,
        "report_warnings": _report_warnings(report_source, objectives),
    }


def _checkpoint_files(output_dir: Path, checkpoint_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    checkpoint_extensions = {".pt", ".pkl", ".pth", ".ckpt", ".zip"}
    output = []
    checkpoint_dir = checkpoint_dir if checkpoint_dir is not None else output_dir
    search_root = checkpoint_dir if checkpoint_dir.exists() else output_dir

    if not any(path.is_file() and path.suffix.lower() in checkpoint_extensions for path in search_root.rglob("*")):
        search_root = output_dir

    for path in sorted(search_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in checkpoint_extensions:
            continue

        output.append({
            "path": str(path),
            "relative_path": str(path.relative_to(output_dir)),
            "bytes": path.stat().st_size,
        })

    return output


def job_has_final_results(output_dir: Path) -> bool:
    output_dir = Path(output_dir)
    return (output_dir / "data" / "results.json").is_file() or (output_dir / "results.json").is_file()


def read_job_results_json(output_dir: Path) -> Optional[Dict[str, Any]]:
    output_dir = Path(output_dir)
    for rel in ("data/results.json", "results.json"):
        path = output_dir / rel
        if not path.is_file():
            continue
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _resolve_job_target_episodes(
    payload: Mapping[str, Any],
    *,
    target_episodes: Optional[int] = None,
) -> Optional[int]:
    hyperparameters = dict(payload.get("hyperparameters") or {})
    target = target_episodes
    if target is None:
        job_resume = dict(hyperparameters.get("job_resume") or {})
        target = job_resume.get("target_episodes")
    if target is None:
        target = hyperparameters.get("target_episodes")
    if target is None:
        target = hyperparameters.get("episodes")
    return _as_int(target)


def _recorded_episodes_from_results(payload: Mapping[str, Any]) -> Optional[int]:
    recorded = _as_int(payload.get("episodes_recorded"))
    if recorded is not None:
        return recorded
    summaries = payload.get("episode_summaries")
    if isinstance(summaries, list):
        return len(summaries)
    return None


def _kpi_evaluated_episodes_from_results(payload: Mapping[str, Any]) -> Optional[int]:
    """Last resume-slice episode count in results.json (not total training progress).

    On ``--resume``, train scripts often pass the *remaining* slice as ``extra.episodes``
    (e.g. 11/12/40). Prefer ``training_episodes_from_artifacts`` for skip/resume gates.
    """
    kpi_ep = _as_int(payload.get("episodes"))
    if kpi_ep is not None:
        return kpi_ep
    report = payload.get("citylearn_v3_report")
    if isinstance(report, Mapping):
        source = dict(report.get("report_source") or {})
        counted = _as_int(source.get("completed_episode_count"))
        if counted is not None:
            return counted
    return None


def _results_have_audited_kpis(payload: Optional[Mapping[str, Any]]) -> bool:
    if not payload:
        return False
    report = payload.get("citylearn_v3_report")
    if not isinstance(report, Mapping):
        return False
    all_values = report.get("all_values")
    return isinstance(all_values, Mapping) and bool(all_values)


def training_episodes_from_artifacts(
    payload: Mapping[str, Any],
    output_dir: Path,
    *,
    algorithm: str,
    episode_time_steps: int,
    rollout_threads: int,
) -> int:
    """Grounded training episode count: max(timeseries, episodes_recorded, MAAC checkpoints)."""
    return _grounded_completed_episodes_for_skip(
        payload,
        output_dir,
        algorithm=algorithm,
        episode_time_steps=episode_time_steps,
        rollout_threads=rollout_threads,
    )


def _grounded_completed_episodes_for_skip(
    payload: Mapping[str, Any],
    output_dir: Path,
    *,
    algorithm: str,
    episode_time_steps: int,
    rollout_threads: int,
) -> int:
    """Training progress for --skip-completed (ignores resume-slice ``episodes`` field)."""
    algo = str(algorithm or "").lower()
    output_dir = Path(output_dir)
    episode_time_steps = max(1, int(episode_time_steps))
    rollout_threads = max(1, int(rollout_threads))

    inferred = _max_inferred_completed_episodes(
        output_dir,
        algorithm=algo,
        episode_time_steps=episode_time_steps,
        rollout_threads=rollout_threads,
    )
    recorded = _recorded_episodes_from_results(payload) or 0
    grounded = max(int(inferred), int(recorded))
    if algo == "maac":
        grounded = max(grounded, max_maac_checkpoint_episode(output_dir))
    return int(grounded)


def _kpi_audited_results_prove_job_complete(
    payload: Mapping[str, Any],
    *,
    target_episodes: int,
    grounded_episodes: int,
) -> bool:
    """True when a non-salvage ``results.json`` with audited KPIs proves ``target_episodes``.

    Off-policy jobs (MATD3/MAAC) often finish with a full KPI report while
    checkpoint files are still flushing to Drive; skipping on audited results avoids
    restarting a completed job. Salvage/incomplete payloads still require artifacts.
    """
    target_episodes = max(1, int(target_episodes))
    if int(grounded_episodes) < target_episodes:
        return False
    if not _results_have_audited_kpis(payload):
        return False

    status = str(payload.get("status") or "").lower()
    hyperparameters = dict(payload.get("hyperparameters") or {})
    if status == "completed_with_salvage" or hyperparameters.get("run_completed_with_salvage"):
        return False
    if hyperparameters.get("run_incomplete") or hyperparameters.get("run_error"):
        return False

    recorded = _recorded_episodes_from_results(payload)
    if recorded is not None and int(recorded) < target_episodes:
        return False

    audit = payload.get("artifact_audit")
    if isinstance(audit, Mapping):
        summaries = audit.get("episode_summaries")
        if isinstance(summaries, list) and len(summaries) >= target_episodes:
            return True

    return recorded is not None and int(recorded) >= target_episodes


def job_meets_launcher_complete_requirements(
    output_dir: Path,
    *,
    target_episodes: int,
    output_root: Optional[Path] = None,
    rollout_threads: Optional[int] = None,
) -> bool:
    """Single gate: skip/re-analysis only when KPIs exist for the full episode budget."""
    output_dir = Path(output_dir)
    target_episodes = max(1, int(target_episodes))
    payload = read_job_results_json(output_dir)
    if not payload:
        return False

    # A complete step budget is training evidence, not a KPI audit.
    if not _results_have_audited_kpis(payload):
        return False
    payload_scenario = str(payload.get('scenario') or '').upper()
    folder_scenario = _infer_scenario_from_run_dir(output_dir)
    if payload_scenario and folder_scenario and payload_scenario != folder_scenario:
        return False

    hyperparameters = dict(payload.get("hyperparameters") or {})
    algo = _payload_algorithm(payload) or _infer_algorithm_from_artifacts(output_dir)
    if not algo:
        return False

    episode_time_steps = (
        _as_int(payload.get("episode_time_steps"))
        or _as_int(hyperparameters.get("episode_time_steps"))
        or 8760
    )
    roll = (
        int(rollout_threads)
        if rollout_threads is not None and int(rollout_threads) > 0
        else _infer_rollout_threads(payload)
    )
    grounded = _grounded_completed_episodes_for_skip(
        payload,
        output_dir,
        algorithm=algo,
        episode_time_steps=episode_time_steps,
        rollout_threads=roll,
    )
    happo_gap_complete = (
        algo == "happo"
        and _happo_last_episode_flush_gap_complete(
            output_root,
            output_dir,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            rollout_threads=roll,
        )
    )
    if grounded < target_episodes and not happo_gap_complete:
        return False
    if _artifact_proves_job_complete(
        output_dir,
        algorithm=algo,
        target_episodes=target_episodes,
        episode_time_steps=episode_time_steps,
        rollout_threads=roll,
    ):
        return True
    if happo_gap_complete and _results_have_audited_kpis(payload):
        return True
    if not _results_have_audited_kpis(payload):
        return False
    return _kpi_audited_results_prove_job_complete(
        payload,
        target_episodes=target_episodes,
        grounded_episodes=grounded,
    )


def reconcile_stale_job_launcher_marker(
    output_dir: Path,
    *,
    target_episodes: int,
    output_root: Optional[Path] = None,
    rollout_threads: Optional[int] = None,
) -> bool:
    """Drop a write-once marker that no longer passes KPI-grounded completion."""
    output_dir = Path(output_dir)
    if not read_job_launcher_complete_marker(output_dir):
        return False
    if job_meets_launcher_complete_requirements(
        output_dir,
        target_episodes=int(target_episodes),
        output_root=output_root,
        rollout_threads=rollout_threads,
    ):
        return False
    removed = False
    for rel in (f"{DATA_DIR_NAME}/{JOB_LAUNCHER_COMPLETE_MARKER}", JOB_LAUNCHER_COMPLETE_MARKER):
        path = output_dir / rel
        if path.is_file():
            path.unlink()
            removed = True
    if removed:
        print(
            f"[launcher] removed stale {JOB_LAUNCHER_COMPLETE_MARKER} under {output_dir} "
            f"(KPI-grounded completion not met for target={int(target_episodes)})",
            flush=True,
        )
    return removed


def _payload_algorithm(payload: Mapping[str, Any]) -> str:
    hyperparameters = dict(payload.get("hyperparameters") or {})
    return str(payload.get("algorithm") or hyperparameters.get("algorithm_family") or "").lower()


def _infer_rollout_threads(payload: Optional[Mapping[str, Any]]) -> int:
    if not payload:
        return 1
    hyperparameters = dict(payload.get("hyperparameters") or {})
    for key in ("n_rollout_threads", "rollout_threads", "happo_n_rollout_threads"):
        value = _as_int(hyperparameters.get(key))
        if value is not None and value > 0:
            return value
    return 1


# HISTORICAL sizing (2026-12-03): the cap was derived for the retired Colab launcher; the formula keeps the
# vCPU budget 3+3 measured in 2026-11 for a two-phase layout (3 HAPPO jobs next to 3 other jobs).
# The current campaign CLI runs one phase [[HAPPO, MATD3, MAAC]] (SPEC-015 D-M3-27); the HAPPO backend still applies the cap through clamp_happo_n_rollout_threads to its
# --n-rollout-threads (default 1, which configs/algorithms/native.yaml does not override).
# CityLearn env.step is single-threaded and heavy; >4 SubprocVecEnv workers per job
# rarely raise FPS and oversubscribe Colab when 3 HAPPO jobs run in parallel.
HAPPO_COLAB_ROLLOUT_THREADS_MAX = 4


def recommend_happo_rollout_threads(*, usable_vcpus: int = 12) -> int:
    """Rollout-thread cap per HAPPO job (historical sizing of the retired Colab launcher, see the comment above)."""
    vcpus = max(1, int(usable_vcpus))
    best = 1
    for torch_t in (2, 1):
        for rollout in range(1, HAPPO_COLAB_ROLLOUT_THREADS_MAX + 1):
            if 3 * (torch_t + rollout) + 3 * torch_t <= vcpus:
                best = rollout
    return best


def clamp_happo_n_rollout_threads(
    value: Optional[int],
    *,
    fallback: Optional[int] = None,
    usable_vcpus: Optional[int] = None,
) -> int:
    """Reject poisoned salvage values (e.g. n_rollout_threads=12 on 12-vCPU A100)."""
    vcpus = max(1, int(usable_vcpus)) if usable_vcpus is not None else 12
    recommended = recommend_happo_rollout_threads(usable_vcpus=vcpus)
    fb = int(fallback) if fallback is not None and int(fallback) > 0 else recommended
    fb = min(max(1, fb), recommended)
    if value is None or int(value) <= 0:
        return fb
    stored = int(value)
    if stored > recommended:
        return recommended
    return max(1, stored)


def read_job_launcher_complete_marker(output_dir: Path) -> Optional[Dict[str, Any]]:
    output_dir = Path(output_dir)
    for rel in (f"{DATA_DIR_NAME}/{JOB_LAUNCHER_COMPLETE_MARKER}", JOB_LAUNCHER_COMPLETE_MARKER):
        path = output_dir / rel
        if not drive_path_is_file(path):
            continue
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except _DRIVE_FUSE_IO_ERRORS:
            return None
        except Exception:
            return None
    return None


def write_job_launcher_complete_marker(
    output_dir: Path,
    *,
    algorithm: str,
    scenario: Optional[str],
    target_episodes: int,
    episodes_completed: int,
    source: str,
) -> Path:
    """Write-once marker: a mistaken retrain cannot downgrade a finished job."""
    output_dir = Path(output_dir)
    data_dir = output_dir / DATA_DIR_NAME
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / JOB_LAUNCHER_COMPLETE_MARKER
    if path.is_file():
        return path
    payload = {
        "algorithm": algorithm.upper(),
        "scenario": scenario,
        "target_episodes": int(target_episodes),
        "episodes_completed": int(episodes_completed),
        "source": source,
        "marked_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_mirrors([path, output_dir / JOB_LAUNCHER_COMPLETE_MARKER], payload)
    fsync_file(path)
    return path


def _timeseries_global_step_episode_denominator(
    *,
    episode_time_steps: int,
    rollout_threads: int = 1,
    algorithm: str = "",
) -> int:
    """Steps per adapter episode index stored in timeseries.csv / live_progress.json.

    HAPPO persists rank-0 CityLearn steps only (``global_step += 1`` per env step in the
  recording worker). Parallel ``n_rollout_threads`` does **not** multiply the stored
    ``global_step`` or episode index. Dividing by ``episode_time_steps * rollout_threads``
    under-counts finished HAPPO episodes and leaves completed jobs stuck at ``target-1``.
    """
    episode_time_steps = max(1, int(episode_time_steps))
    if str(algorithm or "").lower() == "happo":
        return episode_time_steps
    rollout_threads = max(1, int(rollout_threads))
    if rollout_threads > 1:
        return episode_time_steps * rollout_threads
    return episode_time_steps


def infer_completed_episodes_from_timeseries_global_step(
    output_dir: Path,
    *,
    episode_time_steps: int,
    rollout_threads: int = 1,
    algorithm: str = "",
) -> int:
    """Episode count from max ``global_step`` in timeseries.csv.

    ``global_step`` is a 0-indexed step counter written *before* its post-step
    increment, so the final step of episode index ``E`` is stored as
    ``(E+1)*denom - 1``. Counting ``(max_gs + 1) // denom`` therefore yields ``E+1``
    exactly when that final step was logged, and ``E`` while the episode is still in
    progress. The old ``max_gs // denom`` under-counted finished runs by one and left
    HAPPO/MATD3 stuck at ``target-1`` (the 49/50 resume loop). HAPPO never writes
    an ``all_done=True`` boundary row, so this step-budget rule (not the flag) is the
    reliable completion signal.
    """
    path = Path(output_dir) / DATA_DIR_NAME / "timeseries.csv"
    if not path.is_file():
        return 0
    try:
        rows = read_csv_rows(path)
    except Exception:
        return 0
    if not rows:
        return 0
    max_gs = max(_as_int(row.get("global_step")) or 0 for row in rows)
    if max_gs <= 0:
        return 0
    denom = _timeseries_global_step_episode_denominator(
        episode_time_steps=episode_time_steps,
        rollout_threads=rollout_threads,
        algorithm=algorithm,
    )
    return max(0, int((max_gs + 1) // denom))


def _adapter_completed_episode_count_from_artifacts(
    output_dir: Path,
    *,
    live_progress: Optional[Mapping[str, Any]] = None,
) -> int:
    """``completed_episode_count`` from live_progress or persisted results audit."""
    if live_progress is None:
        live_progress = read_live_progress_json(output_dir)
    if live_progress:
        counted = _as_int(live_progress.get("completed_episode_count"))
        if counted is not None and counted > 0:
            return int(counted)
    payload = read_job_results_json(output_dir)
    if not payload:
        return 0
    audit = dict(payload.get("artifact_audit") or {})
    report_source = dict(audit.get("report_source") or {})
    counted = _as_int(report_source.get("completed_episode_count"))
    if counted is not None and counted > 0:
        return int(counted)
    counted = _as_int(payload.get("completed_episode_count"))
    return int(counted) if counted is not None and counted > 0 else 0


def infer_happo_verified_completed_episodes_from_timeseries(
    data_dir: Path,
    *,
    episode_time_steps: int,
) -> int:
    """HAPPO episodes with a full per-episode row count (ignores lone ``all_done`` tails)."""
    episode_time_steps = max(1, int(episode_time_steps))
    path = Path(data_dir) / "timeseries.csv"
    if not path.is_file():
        return 0
    try:
        rows = read_csv_rows(path)
    except Exception:
        return 0
    counts: Dict[int, int] = {}
    for row in rows:
        ep = _as_int(row.get("episode"))
        if ep is None:
            continue
        counts[ep] = counts.get(ep, 0) + 1
    complete = {ep for ep, c in counts.items() if c >= episode_time_steps}
    return (max(complete) + 1) if complete else 0


def infer_trustable_completed_episodes(
    output_dir: Path,
    *,
    algorithm: str,
    episode_time_steps: int,
    rollout_threads: int = 1,
    live_progress: Optional[Mapping[str, Any]] = None,
) -> int:
    """Episode count safe for skip/resume decisions (never inflated by CSV row heuristics)."""
    output_dir = Path(output_dir)
    algo = algorithm.lower()
    rollout_threads = max(1, int(rollout_threads))
    episode_time_steps = max(1, int(episode_time_steps))

    completed_gs = infer_completed_episodes_from_timeseries_global_step(
        output_dir,
        episode_time_steps=episode_time_steps,
        rollout_threads=rollout_threads,
        algorithm=algo,
    )
    if live_progress is None:
        live_progress = read_live_progress_json(output_dir)
    completed_live = 0
    if live_progress:
        completed_live = infer_completed_episodes_from_live_progress(
            live_progress,
            episode_time_steps=episode_time_steps,
            algorithm=algo,
            rollout_threads=rollout_threads,
        )
    completed_adapter = _adapter_completed_episode_count_from_artifacts(
        output_dir, live_progress=live_progress
    )

    if algo == "maac":
        _, maac_ep = find_maac_resume_checkpoint(output_dir / CHECKPOINT_DIR_NAME)
        return max(completed_gs, completed_live, int(maac_ep), completed_adapter)

    if algo == "happo":
        verified_csv = infer_happo_verified_completed_episodes_from_timeseries(
            output_dir / DATA_DIR_NAME,
            episode_time_steps=episode_time_steps,
        )
        reconciled = max(completed_gs, verified_csv, completed_adapter)
        if completed_gs > 0 and completed_live > reconciled + 1:
            # Stale live_progress.episode after preload_resume_artifacts without a Drive sync.
            return reconciled
        return max(reconciled, completed_live)

    if rollout_threads > 1:
        return max(completed_gs, completed_live, completed_adapter)

    completed_csv = infer_completed_episodes_from_timeseries_csv(
        output_dir / DATA_DIR_NAME,
        episode_time_steps=episode_time_steps,
    )
    return max(completed_gs, completed_live, completed_csv, completed_adapter)


def _checkpoint_exists_for_algorithm(output_dir: Path, algorithm: str) -> bool:
    algo = algorithm.lower()
    checkpoints_dir = Path(output_dir) / CHECKPOINT_DIR_NAME
    if algo == "happo":
        return find_harl_actor_checkpoint_dir(checkpoints_dir) is not None
    if algo in {"matd3", "maddpg"}:
        return find_offpolicy_model_dir(checkpoints_dir / "offpolicy_run") is not None
    if algo == "maac":
        ckpt, _ = find_maac_resume_checkpoint(checkpoints_dir)
        return ckpt is not None
    return False


def _artifact_proves_job_complete(
    output_dir: Path,
    *,
    algorithm: str,
    target_episodes: int,
    episode_time_steps: int,
    rollout_threads: int = 1,
) -> bool:
    """Ground-truth completion from persisted training artifacts (not results.json claims)."""
    output_dir = Path(output_dir)
    target_episodes = max(1, int(target_episodes))
    episode_time_steps = max(1, int(episode_time_steps))
    rollout_threads = max(1, int(rollout_threads))
    algo = algorithm.lower()

    if algo == "maac":
        ckpt_ep = max_maac_checkpoint_episode(output_dir)
        inferred_maac = infer_completed_episodes_from_timeseries_global_step(
            output_dir,
            episode_time_steps=episode_time_steps,
            rollout_threads=rollout_threads,
            algorithm=algo,
        )
        return max(ckpt_ep, inferred_maac) >= target_episodes

    inferred = infer_completed_episodes_from_timeseries_global_step(
        output_dir,
        episode_time_steps=episode_time_steps,
        rollout_threads=rollout_threads,
        algorithm=algo,
    )
    if algo == "happo":
        inferred = max(
            inferred,
            infer_happo_verified_completed_episodes_from_timeseries(
                output_dir / DATA_DIR_NAME,
                episode_time_steps=episode_time_steps,
            ),
            _adapter_completed_episode_count_from_artifacts(output_dir),
        )
    if inferred < target_episodes:
        return False
    return _checkpoint_exists_for_algorithm(output_dir, algo)


def job_launcher_completion_blockers(
    output_dir: Path,
    *,
    target_episodes: Optional[int] = None,
    rollout_threads: Optional[int] = None,
    output_root: Optional[Path] = None,
) -> List[str]:
    """Human-readable reasons why --skip-completed would NOT omit this job.

    ``rollout_threads`` overrides the value inferred from results.json so the preview
    (cell 2.1b / 7.1) and the resume plan interpret ``global_step`` with the same
    denominator; otherwise the diagnostic episode count could disagree with the plan.
    """
    output_dir = Path(output_dir)
    blockers: List[str] = []
    marker = read_job_launcher_complete_marker(output_dir)
    req_target = _as_int(target_episodes)

    if job_counts_as_launcher_complete(
        output_dir, target_episodes=req_target, output_root=output_root
    ):
        return []

    if marker:
        m_target = _as_int(marker.get("target_episodes"))
        m_done = _as_int(marker.get("episodes_completed"))
        if req_target and m_done is not None and m_done >= req_target:
            return []
        blockers.append(
            f"marker present but episodes_completed={m_done} < target={req_target or m_target}"
        )

    payload = read_job_results_json(output_dir)
    if not payload:
        blockers.append("no results.json")
        return blockers

    algo = _payload_algorithm(payload) or "unknown"
    target = _resolve_job_target_episodes(payload, target_episodes=req_target)
    recorded = _recorded_episodes_from_results(payload)
    hyperparameters = dict(payload.get("hyperparameters") or {})
    salvage_met_target = (
        target is not None
        and _payload_recorded_episodes_met_target(payload, output_dir, algo, int(target))
    )

    if str(payload.get("status") or "").lower() == "completed_with_salvage" and not salvage_met_target:
        blockers.append("results.json status=completed_with_salvage")
    if hyperparameters.get("run_completed_with_salvage") and not salvage_met_target:
        blockers.append("hyperparameters.run_completed_with_salvage=true")
    if hyperparameters.get("run_error"):
        blockers.append(f"hyperparameters.run_error={hyperparameters.get('run_error')!r}")
    if hyperparameters.get("run_incomplete"):
        blockers.append("hyperparameters.run_incomplete=true")

    if target is not None and recorded is not None and int(recorded) < int(target):
        blockers.append(f"episodes_recorded={recorded} < target={target}")
    episode_time_steps = (
        _as_int(payload.get("episode_time_steps"))
        or _as_int(hyperparameters.get("episode_time_steps"))
        or 8760
    )
    rollout_threads = (
        int(rollout_threads)
        if rollout_threads is not None and int(rollout_threads) > 0
        else _infer_rollout_threads(payload)
    )

    if not _results_have_audited_kpis(payload):
        blockers.append("citylearn_v3_report.all_values missing (KPI audit incomplete)")

    if algo == "maac" and target is not None:
        max_ckpt = max_maac_checkpoint_episode(output_dir)
        ts_ep = infer_completed_episodes_from_timeseries_global_step(
            output_dir,
            episode_time_steps=int(episode_time_steps),
            rollout_threads=rollout_threads,
            algorithm=algo,
        )
        grounded_maac = max(max_ckpt, ts_ep)
        if grounded_maac < int(target):
            blockers.append(
                f"maac training episodes={grounded_maac} "
                f"(checkpoint={max_ckpt}, timeseries={ts_ep}) < target={target}"
            )

    if target is not None and not _artifact_proves_job_complete(
        output_dir,
        algorithm=algo,
        target_episodes=int(target),
        episode_time_steps=int(episode_time_steps),
        rollout_threads=rollout_threads,
    ):
        inferred = infer_completed_episodes_from_timeseries_global_step(
            output_dir,
            episode_time_steps=int(episode_time_steps),
            rollout_threads=rollout_threads,
            algorithm=algo,
        )
        if algo == "happo":
            inferred = max(
                inferred,
                infer_happo_verified_completed_episodes_from_timeseries(
                    output_dir / DATA_DIR_NAME,
                    episode_time_steps=int(episode_time_steps),
                ),
                _adapter_completed_episode_count_from_artifacts(output_dir),
            )
        has_ckpt = _checkpoint_exists_for_algorithm(output_dir, algo)
        blockers.append(
            f"artifacts: inferred_episodes={inferred} (rollout_threads={rollout_threads}), "
            f"checkpoint={'yes' if has_ckpt else 'no'}, target={target}"
        )

    return blockers


def max_maac_checkpoint_episode(output_dir: Path) -> int:
    """Highest episode index backed by a real MAAC per-episode checkpoint.

    MAAC saves ``checkpoint_episode_{N}.pt`` after finishing episode N, so the maximum
    N on disk is ground truth for how many episodes were genuinely trained. Returns 0
    when no per-episode checkpoint exists (only ``model.pt``/``checkpoint_latest.pt``).
    """
    _, episode = find_maac_resume_checkpoint(Path(output_dir) / CHECKPOINT_DIR_NAME)
    return max(0, int(episode))


def _infer_algorithm_from_artifacts(output_dir: Path) -> str:
    live = read_live_progress_json(output_dir)
    if live and live.get("algorithm"):
        return str(live.get("algorithm") or "").lower()
    payload = read_job_results_json(output_dir)
    return _payload_algorithm(payload) if payload else ""


def _infer_scenario_from_run_dir(output_dir: Path) -> str:
    """Parse ``E1`` from a run folder name like ``E1_seed_0``."""
    name = Path(output_dir).name
    if "_seed_" in name:
        return name.split("_seed_", 1)[0].upper()
    return ""


def _max_inferred_completed_episodes(
    output_dir: Path,
    *,
    algorithm: str,
    episode_time_steps: int,
    rollout_threads: int = 1,
) -> int:
    """Best grounded episode count from timeseries / live_progress (not results.json claims)."""
    algo = str(algorithm or "").lower()
    episode_time_steps = max(1, int(episode_time_steps))
    inferred = infer_completed_episodes_from_timeseries_global_step(
        output_dir,
        episode_time_steps=episode_time_steps,
        rollout_threads=rollout_threads,
        algorithm=algo,
    )
    if algo == "happo":
        inferred = max(
            inferred,
            infer_happo_verified_completed_episodes_from_timeseries(
                Path(output_dir) / DATA_DIR_NAME,
                episode_time_steps=episode_time_steps,
            ),
            _adapter_completed_episode_count_from_artifacts(output_dir),
        )
    elif algo == "maac":
        inferred = max(inferred, max_maac_checkpoint_episode(output_dir))
    return int(inferred)


def _payload_recorded_episodes_met_target(
    payload: Mapping[str, Any],
    output_dir: Path,
    algorithm: str,
    target_episodes: int,
) -> bool:
    """Salvage path: grounded episodes + checkpoints meet target (not inflated timeseries)."""
    target = _resolve_job_target_episodes(payload, target_episodes=target_episodes)
    if target is None:
        return False
    hyperparameters = dict(payload.get("hyperparameters") or {})
    episode_time_steps = (
        _as_int(payload.get("episode_time_steps"))
        or _as_int(hyperparameters.get("episode_time_steps"))
        or 8760
    )
    rollout_threads = _infer_rollout_threads(payload)
    grounded = _grounded_completed_episodes_for_skip(
        payload,
        Path(output_dir),
        algorithm=algorithm,
        episode_time_steps=int(episode_time_steps),
        rollout_threads=int(rollout_threads),
    )
    if int(grounded) < int(target):
        if not (
            str(algorithm or "").lower() == "happo"
            and _happo_last_episode_flush_gap_complete(
                None,
                Path(output_dir),
                target_episodes=int(target),
                episode_time_steps=int(episode_time_steps),
                rollout_threads=int(rollout_threads),
            )
        ):
            return False
    algo_key = str(algorithm or "").lower()
    if algo_key == "happo" and _happo_last_episode_flush_gap_complete(
        None,
        Path(output_dir),
        target_episodes=int(target),
        episode_time_steps=int(episode_time_steps),
        rollout_threads=int(rollout_threads),
    ):
        return _checkpoint_exists_for_algorithm(Path(output_dir), algorithm)
    if algo_key == "maac":
        ckpt_ep = max_maac_checkpoint_episode(Path(output_dir))
        ts_ep = infer_completed_episodes_from_timeseries_global_step(
            Path(output_dir),
            episode_time_steps=int(episode_time_steps),
            rollout_threads=int(rollout_threads),
            algorithm=algo_key,
        )
        return max(ckpt_ep, ts_ep) >= int(target)
    return _checkpoint_exists_for_algorithm(Path(output_dir), algorithm)


def _happo_timeseries_in_final_episode_tail(
    output_dir: Path,
    *,
    target_episodes: int,
    episode_time_steps: int,
    tail_steps: int = 3,
) -> bool:
    """True when timeseries reached the last env steps of the final training episode."""
    path = Path(output_dir) / DATA_DIR_NAME / "timeseries.csv"
    if not path.is_file():
        return False
    try:
        rows = read_csv_rows(path)
    except Exception:
        return False
    if not rows:
        return False
    max_gs = max(_as_int(row.get("global_step")) or 0 for row in rows)
    if max_gs <= 0:
        return False
    target_episodes = max(1, int(target_episodes))
    episode_time_steps = max(1, int(episode_time_steps))
    tail_steps = max(1, int(tail_steps))
    final_ep_start = (target_episodes - 1) * episode_time_steps
    final_ep_tail_start = final_ep_start + episode_time_steps - tail_steps
    final_ep_last_gs = target_episodes * episode_time_steps - 1
    return final_ep_tail_start <= max_gs <= final_ep_last_gs


def _happo_timeseries_max_global_step(output_dir: Path) -> int:
    path = Path(output_dir) / DATA_DIR_NAME / "timeseries.csv"
    if not path.is_file():
        return 0
    try:
        rows = read_csv_rows(path)
    except Exception:
        return 0
    if not rows:
        return 0
    return max(_as_int(row.get("global_step")) or 0 for row in rows)


def _happo_timeseries_entered_final_episode(
    output_dir: Path,
    *,
    target_episodes: int,
    episode_time_steps: int,
) -> bool:
    """True when timeseries reached any step of the last training episode."""
    target_episodes = max(1, int(target_episodes))
    episode_time_steps = max(1, int(episode_time_steps))
    max_gs = _happo_timeseries_max_global_step(output_dir)
    if max_gs <= 0:
        return False
    return max_gs >= (target_episodes - 1) * episode_time_steps


def _happo_live_progress_entered_final_episode(
    output_dir: Path,
    *,
    target_episodes: int,
    episode_time_steps: int,
) -> bool:
    live = read_live_progress_json(output_dir)
    if not live:
        return False
    target_episodes = max(1, int(target_episodes))
    episode_time_steps = max(1, int(episode_time_steps))
    ep_lp = _as_int(live.get("episode")) or 0
    gs_lp = _as_int(live.get("global_step")) or 0
    completed_lp = _as_int(live.get("completed_episode_count")) or 0
    if completed_lp >= target_episodes:
        return True
    if ep_lp >= target_episodes - 1:
        return True
    if gs_lp >= (target_episodes - 1) * episode_time_steps:
        return True
    return False


def happo_salvage_kpi_tail_job(
    output_dir: Path,
    *,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    rollout_threads: Optional[int] = None,
    output_root: Optional[Path] = None,
    allow_resume: bool = True,
) -> bool:
    """True for HAPPO ``completed_with_salvage`` at ep 49/50 missing audited KPIs (tail only)."""
    output_dir = Path(output_dir)
    if not _happo_salvage_missing_kpis(output_dir):
        return False
    roll = resolve_job_rollout_threads(output_dir, "happo", fallback=rollout_threads)
    plan = discover_job_resume_plan(
        output_dir,
        algorithm="happo",
        target_episodes=int(target_episodes),
        episode_time_steps=int(episode_time_steps),
        rollout_threads=int(roll),
        allow_resume=allow_resume,
        output_root=output_root,
    )
    if not plan.get("active"):
        return False
    return int(plan.get("remaining_episodes") or 0) <= 1


def try_repair_happo_salvage_for_skip(
    output_dir: Path,
    *,
    target_episodes: int,
    output_root: Optional[Path] = None,
    rollout_threads: Optional[int] = None,
) -> bool:
    """Backfill KPI JSON when possible so ``--skip-completed`` can omit re-training."""
    output_dir = Path(output_dir)
    repair_happo_results_json_kpi_audit(output_dir)
    attempt_repair_happo_launcher_job(
        output_dir,
        target_episodes=int(target_episodes),
        output_root=output_root,
        rollout_threads=rollout_threads,
    )
    return job_counts_as_launcher_complete(
        output_dir,
        target_episodes=int(target_episodes),
        output_root=output_root,
    )


def _happo_salvage_missing_kpis(output_dir: Path) -> bool:
    """True when HAPPO salvage results exist but KPI audit never completed (e.g. VecEnvWrapper)."""
    payload = read_job_results_json(output_dir)
    if not payload or _payload_algorithm(payload) != "happo":
        return False
    status = str(payload.get("status") or "").lower()
    hyper = dict(payload.get("hyperparameters") or {})
    salvage = (
        status == "completed_with_salvage"
        or bool(hyper.get("run_completed_with_salvage"))
        or bool(payload.get("salvage_reason"))
        or bool(hyper.get("run_error"))
    )
    if not salvage:
        return False
    if _results_have_audited_kpis(payload):
        return False
    axis = payload.get("project_axis_metrics")
    if isinstance(axis, Mapping) and axis:
        return False
    return True


def _happo_last_episode_flush_gap_complete(
    output_root: Optional[Path],
    output_dir: Path,
    *,
    target_episodes: int,
    episode_time_steps: int = 8760,
    rollout_threads: int = 1,
) -> bool:
    """HAPPO exited cleanly but artifacts stuck at target-1 (anti 49/50 resume loop).

    Occurs when training finished and ``results.json`` is ``completed_with_salvage``, yet the
    last env step never flushed to ``timeseries.csv`` (HAPPO rarely sets ``all_done`` on
    step 8759). Without this guard, cell 2.1b / 7.2 re-run the same single episode forever.

    Salvage without audited KPIs (VecEnvWrapper tail crash) is never treated as complete:
    those jobs must resume via cell 2.3 / ``regenerate_happo_kpis.py``.
    """
    target_episodes = max(1, int(target_episodes))
    if _happo_salvage_missing_kpis(output_dir):
        return False
    if not _checkpoint_exists_for_algorithm(Path(output_dir), "happo"):
        return False

    inferred = _max_inferred_completed_episodes(
        output_dir,
        algorithm="happo",
        episode_time_steps=episode_time_steps,
        rollout_threads=rollout_threads,
    )
    if inferred >= target_episodes:
        return True
    if inferred < target_episodes - 1:
        return False

    payload = read_job_results_json(output_dir) or {}
    hyper = dict(payload.get("hyperparameters") or {})
    recorded = int(_recorded_episodes_from_results(payload) or 0)
    adapter = int(_adapter_completed_episode_count_from_artifacts(output_dir) or 0)
    near_target = max(recorded, adapter) >= target_episodes - 1
    if not near_target:
        return False

    salvage = (
        str(payload.get("status") or "").lower() == "completed_with_salvage"
        or bool(hyper.get("run_completed_with_salvage"))
    )

    scenario = _infer_scenario_from_run_dir(output_dir)
    if (
        output_root is not None
        and scenario
        and launcher_manifest_proves_job_complete(
            Path(output_root),
            Path(output_dir),
            algorithm="happo",
            scenario=scenario,
            target_episodes=target_episodes,
        )
    ):
        return True

    if not salvage:
        return False

    if recorded >= target_episodes:
        return True
    if _happo_timeseries_in_final_episode_tail(
        output_dir,
        target_episodes=target_episodes,
        episode_time_steps=episode_time_steps,
    ):
        return True
    if _happo_timeseries_entered_final_episode(
        output_dir,
        target_episodes=target_episodes,
        episode_time_steps=episode_time_steps,
    ):
        return True
    if _happo_live_progress_entered_final_episode(
        output_dir,
        target_episodes=target_episodes,
        episode_time_steps=episode_time_steps,
    ):
        return True

    return False


def repair_happo_results_json_kpi_audit(output_dir: Path) -> bool:
    """Backfill ``citylearn_v3_report.all_values`` from sibling report fields when salvage omitted KPIs."""
    output_dir = Path(output_dir)
    payload = read_job_results_json(output_dir)
    if not payload or _payload_algorithm(payload) != "happo":
        return False
    if _results_have_audited_kpis(payload):
        return False

    report = dict(payload.get("citylearn_v3_report") or {})
    all_values = report.get("all_values")
    if isinstance(all_values, Mapping) and all_values:
        return False

    repaired: Optional[Dict[str, Any]] = None
    for key in ("axis_kpis", "supporting_values", "objective_axis_kpis", "project_axis_metrics"):
        candidate = report.get(key)
        if isinstance(candidate, Mapping) and candidate:
            repaired = dict(candidate)
            break

    if repaired is None:
        return False

    report["all_values"] = repaired
    report.setdefault("report_source", {})
    if isinstance(report["report_source"], Mapping):
        source = dict(report["report_source"])
        if _as_int(source.get("completed_episode_count")) is None:
            recorded = _recorded_episodes_from_results(payload)
            if recorded is not None:
                source["completed_episode_count"] = int(recorded)
        source["kpi_audit_repaired_at"] = datetime.now(timezone.utc).isoformat()
        report["report_source"] = source

    payload = dict(payload)
    payload["citylearn_v3_report"] = report
    data_dir = output_dir / DATA_DIR_NAME
    data_dir.mkdir(parents=True, exist_ok=True)
    _write_json_mirrors([data_dir / "results.json", output_dir / "results.json"], payload)
    fsync_file(data_dir / "results.json")
    print(
        f"[happo] repaired citylearn_v3_report.all_values in {output_dir} "
        f"({len(repaired)} keys)",
        flush=True,
    )
    return True


def attempt_repair_happo_launcher_job(
    output_dir: Path,
    *,
    target_episodes: int,
    output_root: Optional[Path] = None,
    rollout_threads: Optional[int] = None,
) -> bool:
    """Repair salvage-gap HAPPO artifacts so ``--skip-completed`` can omit the job."""
    output_dir = Path(output_dir)
    payload = read_job_results_json(output_dir)
    if not payload or _payload_algorithm(payload) != "happo":
        return False

    repair_happo_results_json_kpi_audit(output_dir)

    if job_counts_as_launcher_complete(
        output_dir,
        target_episodes=int(target_episodes),
        output_root=output_root,
    ):
        return True

    hyperparameters = dict(payload.get("hyperparameters") or {})
    episode_time_steps = (
        _as_int(payload.get("episode_time_steps"))
        or _as_int(hyperparameters.get("episode_time_steps"))
        or 8760
    )
    roll = (
        int(rollout_threads)
        if rollout_threads is not None and int(rollout_threads) > 0
        else _infer_rollout_threads(payload)
    )
    if not _happo_last_episode_flush_gap_complete(
        output_root,
        output_dir,
        target_episodes=int(target_episodes),
        episode_time_steps=int(episode_time_steps),
        rollout_threads=int(roll),
    ):
        return False

    algo = "happo"
    scenario = str(payload.get("scenario") or _infer_scenario_from_run_dir(output_dir))
    grounded = _grounded_completed_episodes_for_skip(
        read_job_results_json(output_dir) or payload,
        output_dir,
        algorithm=algo,
        episode_time_steps=int(episode_time_steps),
        rollout_threads=int(roll),
    )
    write_job_launcher_complete_marker(
        output_dir,
        algorithm=algo.upper(),
        scenario=scenario,
        target_episodes=int(target_episodes),
        episodes_completed=max(int(grounded), int(target_episodes)),
        source="happo_salvage_gap_repair",
    )
    print(
        f"[happo] marked launcher-complete after salvage gap repair under {output_dir}",
        flush=True,
    )
    return job_counts_as_launcher_complete(
        output_dir,
        target_episodes=int(target_episodes),
        output_root=output_root,
    )


def _latest_launcher_job_record(
    output_root: Path,
    *,
    algorithm: str,
    scenario: str,
) -> Optional[Dict[str, Any]]:
    """Most recent launcher job row for algo/scenario from ``official_full_status.json``."""
    path = Path(output_root) / "official_full_status.json"
    if not path.is_file():
        return None
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    algo_key = str(algorithm or "").lower()
    scen_key = str(scenario or "").upper()
    matches = [
        job
        for job in (status.get("jobs") or [])
        if str(job.get("name", "")).lower() == algo_key
        and str(job.get("scenario", "")).upper() == scen_key
    ]
    return matches[-1] if matches else None


def launcher_manifest_proves_job_complete(
    output_root: Path,
    job_output_dir: Path,
    *,
    algorithm: str,
    scenario: str,
    target_episodes: int,
) -> bool:
    """True when the launcher already recorded a successful exit for this job.

    Used by cell 2.1b / ``--skip-completed`` when Drive still has a stale
    ``live_progress.json`` (e.g. 8460/8760) but ``official_full_status.json`` shows
    ``exit_code=0`` and restorable checkpoints exist.
    """
    job = _latest_launcher_job_record(output_root, algorithm=algorithm, scenario=scenario)
    if job is None:
        return False
    if job.get("skipped"):
        return False
    exit_code = job.get("exit_code")
    if exit_code is None or int(exit_code) != 0:
        return False
    if not str(job.get("completed_at") or "").strip():
        return False

    try:
        status = json.loads((Path(output_root) / "official_full_status.json").read_text(encoding="utf-8"))
    except Exception:
        status = {}
    manifest_target = _as_int(status.get("episodes"))
    target_episodes = max(1, int(target_episodes))
    if manifest_target is not None and int(manifest_target) != target_episodes:
        return False

    return _checkpoint_exists_for_algorithm(Path(job_output_dir), algorithm)


def job_counts_as_launcher_complete(
    output_dir: Path,
    *,
    target_episodes: Optional[int] = None,
    output_root: Optional[Path] = None,
) -> bool:
    """True only when KPIs + artifacts prove ``target_episodes`` (see ``job_meets_launcher_complete_requirements``)."""
    output_dir = Path(output_dir)
    req_target = _as_int(target_episodes)

    payload = read_job_results_json(output_dir)
    hyperparameters = dict(payload.get("hyperparameters") or {}) if payload else {}
    algo = _payload_algorithm(payload) if payload else _infer_algorithm_from_artifacts(output_dir)
    episode_time_steps = (
        _as_int((payload or {}).get("episode_time_steps"))
        or _as_int(hyperparameters.get("episode_time_steps"))
        or 8760
    )
    rollout_threads = _infer_rollout_threads(payload)
    target = req_target or _resolve_job_target_episodes(payload or {}, target_episodes=req_target)

    if target is not None:
        reconcile_stale_job_launcher_marker(
            output_dir,
            target_episodes=int(target),
            output_root=output_root,
            rollout_threads=rollout_threads,
        )

    marker = read_job_launcher_complete_marker(output_dir)

    if marker and target is not None:
        m_done = _as_int(marker.get("episodes_completed"))
        m_target = _as_int(marker.get("target_episodes"))
        need = int(req_target or m_target or target)
        if m_done is not None and int(m_done) >= need:
            if job_meets_launcher_complete_requirements(
                output_dir,
                target_episodes=need,
                output_root=output_root,
                rollout_threads=rollout_threads,
            ):
                return True

    if payload and target is not None and algo:
        if job_meets_launcher_complete_requirements(
            output_dir,
            target_episodes=int(target),
            output_root=output_root,
            rollout_threads=rollout_threads,
        ):
            grounded = _grounded_completed_episodes_for_skip(
                payload,
                output_dir,
                algorithm=algo,
                episode_time_steps=int(episode_time_steps),
                rollout_threads=int(rollout_threads),
            )
            write_job_launcher_complete_marker(
                output_dir,
                algorithm=algo,
                scenario=str(payload.get("scenario") or _infer_scenario_from_run_dir(output_dir)),
                target_episodes=int(target),
                episodes_completed=int(grounded),
                source="kpi_audited_complete",
            )
            return True

    return False


def read_live_progress_json(output_dir: Path) -> Optional[Dict[str, Any]]:
    path = Path(output_dir) / "live_progress.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def infer_completed_episodes_from_live_progress(
    live_progress: Mapping[str, Any],
    *,
    episode_time_steps: int,
    algorithm: str = "",
    rollout_threads: int = 1,
) -> int:
    """Episodes fully finished before an interrupt.

    For HAPPO the persisted ``episode`` field can be ahead of ``global_step`` after a
    resume preload; prefer ``global_step // episode_time_steps`` and
    ``completed_episode_count`` when present.
    """
    adapter_count = _as_int(live_progress.get("completed_episode_count"))
    global_step = _as_int(live_progress.get("global_step")) or 0
    if global_step <= 0 and (adapter_count is None or adapter_count <= 0):
        return 0

    algo = str(algorithm or "").lower()
    denom = _timeseries_global_step_episode_denominator(
        episode_time_steps=episode_time_steps,
        rollout_threads=rollout_threads,
        algorithm=algo,
    )
    # global_step is the 0-indexed pre-increment step counter (see
    # infer_completed_episodes_from_timeseries_global_step), so +1 makes the final
    # step of an episode count it as complete instead of under-counting by one.
    from_gs = max(0, int((global_step + 1) // denom)) if global_step > 0 else 0
    episode = _as_int(live_progress.get("episode")) or 0
    episode = max(0, min(int(episode), 10_000))

    if algo == "happo":
        if adapter_count is not None and adapter_count > 0:
            return max(from_gs, int(adapter_count))
        if episode > from_gs + 1:
            return from_gs
        return max(from_gs, episode)

    if adapter_count is not None and adapter_count > 0:
        return max(from_gs, int(adapter_count), episode)
    return max(from_gs, episode) if from_gs > 0 else episode


def infer_completed_episodes_from_timeseries_csv(
    data_dir: Path,
    *,
    episode_time_steps: int,
) -> int:
    """Completed-episode count from the persisted incremental timeseries.csv.

    live_progress.json is a single mutable snapshot that a buggy/old run can reset to
    ep1, but timeseries.csv is the append-only record of finished episodes. An episode
    is COMPLETE when it carries an all_done row or a full episode_time_steps row count.
    Returns max(completed_episode_index)+1 so numbering stays continuous.
    """
    episode_time_steps = max(1, int(episode_time_steps))
    path = Path(data_dir) / "timeseries.csv"
    if not path.is_file():
        return 0
    try:
        rows = read_csv_rows(path)
    except Exception:
        return 0

    counts: Dict[int, int] = {}
    done_eps: set = set()
    for row in rows:
        ep = _as_int(row.get("episode"))
        if ep is None:
            continue
        counts[ep] = counts.get(ep, 0) + 1
        flag = str(row.get("all_done", "")).strip().lower()
        if flag in {"true", "1", "1.0", "yes"}:
            done_eps.add(ep)

    complete = {ep for ep, c in counts.items() if c >= episode_time_steps} | done_eps
    return (max(complete) + 1) if complete else 0


def find_harl_actor_checkpoint_dir(checkpoints_dir: Path) -> Optional[Path]:
    checkpoints_dir = Path(checkpoints_dir)
    if not checkpoints_dir.is_dir():
        return None
    candidates = sorted(checkpoints_dir.rglob("actor_agent0.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0].parent if candidates else None


def find_offpolicy_model_dir(checkpoints_dir: Path) -> Optional[Path]:
    checkpoints_dir = Path(checkpoints_dir)
    actor_files = sorted(checkpoints_dir.rglob("policy_0/actor.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not actor_files:
        actor_files = sorted(checkpoints_dir.rglob("actor.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not actor_files:
        return None
    policy_dir = actor_files[0].parent
    models_dir = policy_dir.parent
    return models_dir if models_dir.is_dir() else None


def find_maac_resume_checkpoint(checkpoints_dir: Path) -> Tuple[Optional[Path], int]:
    checkpoints_dir = Path(checkpoints_dir)
    numbered = []
    for path in checkpoints_dir.glob("checkpoint_episode_*.pt"):
        suffix = path.stem.replace("checkpoint_episode_", "")
        try:
            numbered.append((int(suffix), path))
        except ValueError:
            continue
    latest = checkpoints_dir / "checkpoint_latest.pt"
    if numbered:
        episode_no, path = max(numbered, key=lambda item: item[0])
        # A rolling intra-episode checkpoint carries warmer weights than the last
        # episode boundary. Load it when newer, but keep episode accounting at the
        # completed boundary so the resume target stays correct.
        if latest.is_file():
            try:
                if latest.stat().st_mtime > path.stat().st_mtime:
                    return latest, max(0, episode_no)
            except OSError:
                pass
        return path, max(0, episode_no)
    if latest.is_file():
        return latest, 0
    model_pt = checkpoints_dir / "model.pt"
    if model_pt.is_file():
        return model_pt, 0
    return None, 0


def discover_job_resume_plan(
    output_dir: Path,
    *,
    algorithm: str,
    target_episodes: int,
    episode_time_steps: int,
    rollout_threads: int = 1,
    allow_resume: bool = True,
    output_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Plan intra-job resume from Drive/local artifacts when results.json is missing."""

    output_dir = Path(output_dir)
    target_episodes = max(1, int(target_episodes))
    episode_time_steps = max(1, int(episode_time_steps))
    rollout_threads = max(1, int(rollout_threads))
    if algorithm.lower() == "happo":
        rollout_threads = clamp_happo_n_rollout_threads(rollout_threads)
    checkpoints_dir = output_dir / CHECKPOINT_DIR_NAME

    plan: Dict[str, Any] = {
        "active": False,
        "algorithm": algorithm.upper(),
        "target_episodes": target_episodes,
        "completed_episodes": 0,
        "remaining_episodes": target_episodes,
        "remaining_num_env_steps": target_episodes * episode_time_steps * rollout_threads,
        "model_dir": None,
        "maac_checkpoint": None,
        "maac_start_episode": 0,
        "note": "fresh_start",
    }

    if not allow_resume or job_counts_as_launcher_complete(
        output_dir, target_episodes=target_episodes, output_root=output_root
    ):
        plan["note"] = "job_complete_or_resume_disabled"
        return plan

    algo = algorithm.lower()
    if algo == "happo" and _happo_last_episode_flush_gap_complete(
        output_root,
        output_dir,
        target_episodes=target_episodes,
        episode_time_steps=episode_time_steps,
        rollout_threads=rollout_threads,
    ):
        plan["note"] = "happo_salvage_gap_complete"
        plan["completed_episodes"] = target_episodes
        plan["remaining_episodes"] = 0
        return plan

    live = read_live_progress_json(output_dir)
    completed = infer_trustable_completed_episodes(
        output_dir,
        algorithm=algorithm,
        episode_time_steps=episode_time_steps,
        rollout_threads=rollout_threads,
        live_progress=live,
    )
    completed_gs = infer_completed_episodes_from_timeseries_global_step(
        output_dir,
        episode_time_steps=episode_time_steps,
        rollout_threads=rollout_threads,
        algorithm=algo,
    )
    completed_csv = infer_completed_episodes_from_timeseries_csv(
        output_dir / DATA_DIR_NAME,
        episode_time_steps=episode_time_steps,
    )
    salvage_payload = read_job_results_json(output_dir) or {}
    salvage_hyper = dict(salvage_payload.get("hyperparameters") or {})
    job_resume = salvage_hyper.get("job_resume")
    if isinstance(job_resume, Mapping) and bool(job_resume.get("active")):
        jr_done = _as_int(job_resume.get("completed_episodes"))
        if jr_done is not None and jr_done > 0:
            completed = max(completed, int(jr_done))

    model_dir: Optional[Path] = None
    maac_ckpt: Optional[Path] = None
    maac_start = 0

    if algo == "happo":
        model_dir = find_harl_actor_checkpoint_dir(checkpoints_dir)
    elif algo in {"matd3", "maddpg"}:
        model_dir = find_offpolicy_model_dir(checkpoints_dir / "offpolicy_run")
    elif algo == "maac":
        maac_ckpt, maac_start = find_maac_resume_checkpoint(checkpoints_dir)
        completed = max(completed, maac_start)

    has_checkpoint = model_dir is not None or maac_ckpt is not None
    if not has_checkpoint:
        # Without restorable weights a "resume" would silently train fewer episodes
        # from a random init and corrupt the experiment. Restart fresh instead. This
        # also covers the Colab case where a crash lost checkpoints before Drive synced.
        plan["note"] = (
            "live_progress_without_weights_restart_fresh" if completed > 0 else "fresh_start"
        )
        return plan

    remaining = max(0, target_episodes - completed)
    if remaining <= 0:
        if _artifact_proves_job_complete(
            output_dir,
            algorithm=algo,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            rollout_threads=rollout_threads,
        ):
            plan["note"] = "episodes_complete_missing_results_json"
            plan["completed_episodes"] = max(completed, target_episodes)
            if job_counts_as_launcher_complete(
                output_dir, target_episodes=target_episodes, output_root=output_root
            ):
                plan["note"] = "job_complete_or_resume_disabled"
            return plan
        # CSV episode-index heuristics can falsely claim completion for HAPPO; if
        # trustable counters still fall short, continue as an active resume instead.
        completed = max(completed_gs, completed)
        remaining = max(0, target_episodes - completed)

    if remaining <= 0:
        plan["note"] = "job_complete_or_resume_disabled"
        plan["completed_episodes"] = completed
        return plan

    plan.update(
        {
            "active": True,
            "completed_episodes": completed,
            "remaining_episodes": remaining,
            "remaining_num_env_steps": remaining * episode_time_steps * rollout_threads,
            "model_dir": str(model_dir) if model_dir else None,
            "maac_checkpoint": str(maac_ckpt) if maac_ckpt else None,
            "maac_start_episode": maac_start,
            "note": "resume_from_checkpoint",
            "completed_episodes_global_step": completed_gs,
            "completed_episodes_csv": completed_csv,
            "completed_episodes_live": _as_int((live or {}).get("episode")) or 0,
            "live_progress_episode": (live or {}).get("episode"),
            "live_progress_global_step": (live or {}).get("global_step"),
        }
    )
    return plan


def resolve_job_rollout_threads(
    output_dir: Path,
    algorithm: str,
    *,
    fallback: Optional[int] = None,
    usable_vcpus: Optional[int] = None,
) -> int:
    """Rollout threads for skip/resume; clamp poisoned salvage hyperparameters."""
    output_dir = Path(output_dir)
    payload = read_job_results_json(output_dir)
    from_payload = _infer_rollout_threads(payload)
    if algorithm.lower() == "happo":
        return clamp_happo_n_rollout_threads(
            from_payload,
            fallback=fallback,
            usable_vcpus=usable_vcpus,
        )
    return max(1, from_payload)


def preview_job_launcher_decision(
    output_dir: Path,
    *,
    algorithm: str,
    target_episodes: int,
    episode_time_steps: int = 8760,
    rollout_threads: Optional[int] = None,
    allow_resume: bool = True,
    output_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Mirror ``--skip-completed`` + intra-job resume for notebook cell 2.1b / launcher 7.2."""
    output_dir = Path(output_dir)
    algo = algorithm.lower()
    target_episodes = max(1, int(target_episodes))
    episode_time_steps = max(1, int(episode_time_steps))
    roll = resolve_job_rollout_threads(
        output_dir,
        algo,
        fallback=rollout_threads,
    )

    if algo == "happo" and _happo_salvage_missing_kpis(output_dir):
        if try_repair_happo_salvage_for_skip(
            output_dir,
            target_episodes=target_episodes,
            output_root=output_root,
            rollout_threads=roll,
        ):
            skip = True
        else:
            skip = False
    else:
        skip = job_counts_as_launcher_complete(
            output_dir,
            target_episodes=target_episodes,
            output_root=output_root,
        )
    blockers: List[str] = (
        []
        if skip
        else job_launcher_completion_blockers(
            output_dir,
            target_episodes=target_episodes,
            rollout_threads=roll,
            output_root=output_root,
        )
    )
    plan = discover_job_resume_plan(
        output_dir,
        algorithm=algo,
        target_episodes=target_episodes,
        episode_time_steps=episode_time_steps,
        rollout_threads=roll,
        allow_resume=allow_resume,
        output_root=output_root,
    )

    result: Dict[str, Any] = {
        "algorithm": algorithm.upper(),
        "output_dir": str(output_dir),
        "target_episodes": target_episodes,
        "rollout_threads": roll,
        "skip": skip,
        "blockers": blockers,
        "plan": plan,
        "action": "run_fresh",
        "completed_episodes": 0,
        "remaining_episodes": target_episodes,
        "status_line": "PENDIENTE (fresh)",
        "launcher_line": "",
    }

    if skip:
        result.update(
            {
                "action": "skip",
                "completed_episodes": target_episodes,
                "remaining_episodes": 0,
                "status_line": f"OK COMPLETO {target_episodes}/{target_episodes} ep (se omite)",
                "launcher_line": "SKIP: existing results.json + job completo",
            }
        )
        return result

    name = algo.upper()
    if blockers:
        result["launcher_line"] = f"RUN: not skipping — {'; '.join(blockers)}"
    else:
        result["launcher_line"] = f"RUN {name}: fresh start"

    note = str(plan.get("note") or "")
    if plan.get("active"):
        completed = int(plan.get("completed_episodes") or 0)
        remaining = int(plan.get("remaining_episodes") or max(0, target_episodes - completed))
        if algo == "happo" and _happo_salvage_missing_kpis(output_dir) and remaining <= 1:
            result.update(
                {
                    "action": "happo_salvage_kpi",
                    "completed_episodes": completed,
                    "remaining_episodes": remaining,
                    "status_line": (
                        f"SALVAGE KPI ep {completed}/{target_episodes} "
                        f"(falta ep {target_episodes}; preferir celda 2.3 o 7.2 con VRAM suficiente)"
                    ),
                    "launcher_line": (
                        "RUN: salvage KPI tail — 7.2 paraleliza tails si VRAM alcanza "
                        "(n_rollout=1); o celda 2.3 (regenerate_happo_kpis)"
                    ),
                }
            )
            return result
        parts: List[str] = []
        if algo == "maac" and plan.get("maac_checkpoint"):
            parts.append(Path(str(plan["maac_checkpoint"])).name)
        elif plan.get("model_dir"):
            parts.append(f"pesos:{Path(str(plan['model_dir'])).name}")
        gs = plan.get("completed_episodes_global_step")
        if gs is not None:
            parts.append(f"global_step={gs}")
        elif plan.get("completed_episodes_csv") is not None:
            parts.append(f"timeseries={plan['completed_episodes_csv']}")
        if plan.get("maac_start_episode") not in (None, 0):
            parts.append(f"ckpt_ep={plan['maac_start_episode']}")
        src = f" [{' ; '.join(parts)}]" if parts else ""
        result.update(
            {
                "action": "resume",
                "completed_episodes": completed,
                "remaining_episodes": remaining,
                "status_line": f"REANUDA ep {completed}/{target_episodes} (faltan {remaining}){src}",
            }
        )
        return result

    if note.startswith("live_progress_without_weights"):
        result.update(
            {
                "action": "restart_fresh",
                "status_line": "REINICIA fresh (hubo progreso pero NO hay pesos restaurables)",
            }
        )
        return result

    if blockers:
        result["status_line"] = (
            f"EJECUTA (launcher NO omitira): {'; '.join(blockers[:2])}"
        )
    return result


DEFAULT_REPORT_ALGORITHMS = ("happo", "matd3", "maac")
DEFAULT_REPORT_SCENARIOS = ("E1", "E2", "E3")

CANONICAL_COLAB_SKIP_COMPLETED = 6
CANONICAL_COLAB_SKIP_RESUMABLE = 3

RESUMABLE_LAUNCHER_ACTIONS = frozenset({"resume", "happo_salvage_kpi"})


def job_action_is_resumable(action: object) -> bool:
    """True for launcher actions that re-run or salvage-tail a partial job (not fresh)."""
    return str(action or "").strip().lower() in RESUMABLE_LAUNCHER_ACTIONS


CANONICAL_COLAB_JOB_ACTIONS: Dict[tuple, str] = {
    ("happo", "E1"): "resume",
    ("happo", "E2"): "resume",
    ("happo", "E3"): "resume",
    ("matd3", "E1"): "skip",
    ("matd3", "E2"): "skip",
    ("matd3", "E3"): "skip",
    ("maac", "E1"): "skip",
    ("maac", "E2"): "skip",
    ("maac", "E3"): "skip",
}


def validate_canonical_colab_skip_plan(
    report: Mapping[str, Any],
    *,
    expected_actions: Optional[Mapping[tuple, str]] = None,
    expected_completed: int = CANONICAL_COLAB_SKIP_COMPLETED,
    expected_resumable: int = CANONICAL_COLAB_SKIP_RESUMABLE,
) -> Dict[str, Any]:
    """Validate 6x SKIP (MATD3/MAAC) + 3x HAPPO resume for canonical Colab relaunch."""
    expected_actions = dict(expected_actions or CANONICAL_COLAB_JOB_ACTIONS)
    completed = int(report.get("completed") or 0)
    resumable = int(report.get("resumable") or 0)
    mismatches: List[Dict[str, str]] = []
    for row in report.get("jobs") or []:
        if not isinstance(row, Mapping):
            continue
        algo = str(row.get("algorithm") or "").lower()
        scen = str(row.get("scenario") or "").upper()
        action = str(row.get("action") or "")
        exp = expected_actions.get((algo, scen))
        if exp is None:
            continue
        if action != exp:
            if exp == "resume" and action == "happo_salvage_kpi":
                continue
            mismatches.append(
                {
                    "job": f"{algo.upper()}/{scen}",
                    "expected": exp,
                    "actual": action,
                    "status_line": str(row.get("status_line") or ""),
                }
            )
    ok = (
        completed == expected_completed
        and resumable == expected_resumable
        and not mismatches
    )
    return {
        "ok": ok,
        "completed": completed,
        "resumable": resumable,
        "expected_completed": expected_completed,
        "expected_resumable": expected_resumable,
        "mismatches": mismatches,
    }


def assert_canonical_colab_skip_plan(
    report: Mapping[str, Any],
    *,
    output_root: Optional[Path] = None,
) -> None:
    """Raise when MyDrive plan is not ready for canonical 6 SKIP + 3 HAPPO resume."""
    validation = validate_canonical_colab_skip_plan(report)
    if validation.get("ok"):
        print(
            "[OK] Plan canonico listo: "
            f"{validation['completed']} SKIP + {validation['resumable']} REANUDA "
            "(MATD3/MAAC omitidos; HAPPO 49/50)."
        )
        return
    lines = [
        "Plan skip/resume NO listo para entrenamiento canonico.",
        f"  Esperado: {validation['expected_completed']} SKIP + "
        f"{validation['expected_resumable']} REANUDA (HAPPO E1-E3 ep 49/50).",
        f"  Actual:   {validation['completed']} SKIP + {validation['resumable']} REANUDA.",
    ]
    if output_root is not None:
        lines.append(f"  OUTPUT_ROOT: {output_root}")
    for item in validation.get("mismatches") or []:
        lines.append(
            f"  - {item.get('job')}: esperado {item.get('expected')}, "
            f"obtenido {item.get('actual')} — {item.get('status_line')}"
        )
    lines.extend(
        [
            "  Accion:",
            "  1) git pull en Colab (celda 1.2) y re-ejecuta SOLO celda 7.2 (bootstrap standalone).",
            "  2) Si HAPPO salvage persiste: celda 2.3 (regenerate_happo_kpis --execute).",
            "  3) NO relances 3×HAPPO en paralelo hasta tener el fix os.sync + serial salvage.",
        ]
    )
    raise RuntimeError("\n".join(lines))


def colab_mydrive_run_plan_ready(
    output_root: Path,
    *,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
    require_canonical_plan: bool = False,
) -> bool:
    """True when a writable MyDrive run already has enough state to skip FUSE mirror."""
    output_root = Path(output_root)
    if not drive_path_is_dir(output_root):
        return False
    try:
        if require_canonical_plan:
            report = build_jobs_resume_report(
                output_root,
                target_episodes=target_episodes,
                episode_time_steps=episode_time_steps,
                happo_rollout_threads=happo_rollout_threads,
            )
            return bool(validate_canonical_colab_skip_plan(report).get("ok"))
        summary = summarize_madrl_output_run(
            output_root,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            happo_rollout_threads=happo_rollout_threads,
        )
        return bool(summary.get("has_artifacts"))
    except _DRIVE_FUSE_IO_ERRORS:
        return False


def resolve_colab_mydrive_resume_root(
    gdrive_root: Path,
    *,
    repo: Optional[Path] = None,
    resume_output_root: Optional[str] = None,
    preferred_run_name: Optional[str] = None,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
    require_canonical_plan: bool = False,
) -> Optional[Path]:
    """Pick a writable MyDrive run for Colab reconnect (no FUSE mirror)."""
    gdrive_root = Path(gdrive_root)
    preferred_run_name = preferred_run_name or (
        preferred_canonical_run_name(repo) if repo is not None else DEFAULT_CANONICAL_RUN_NAME
    )
    candidates: List[Path] = []
    manual = str(resume_output_root or "").strip()
    if manual:
        candidates.append(Path(manual))
    candidates.append(colab_workspace_run_path(gdrive_root, preferred_run_name))
    if repo is not None:
        hinted = read_preferred_output_root_hint(repo, gdrive_root=gdrive_root)
        if hinted is not None:
            candidates.append(Path(hinted))
    pointer = gdrive_root / "latest_colab_output_root.txt"
    if drive_path_is_file(pointer):
        try:
            text = pointer.read_text(encoding="utf-8").strip()
            if text:
                hinted_path = Path(text)
                if not hinted_path.is_absolute():
                    hinted_path = gdrive_root / "outputs" / hinted_path.name
                candidates.append(hinted_path)
        except _DRIVE_FUSE_IO_ERRORS:
            pass

    seen: set = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        if colab_mydrive_run_plan_ready(
            path,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            happo_rollout_threads=happo_rollout_threads,
            require_canonical_plan=require_canonical_plan,
        ):
            return path

    if require_canonical_plan:
        for path in candidates:
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            if colab_mydrive_run_plan_ready(
                path,
                target_episodes=target_episodes,
                episode_time_steps=episode_time_steps,
                happo_rollout_threads=happo_rollout_threads,
                require_canonical_plan=False,
            ):
                return path
    return None


def build_jobs_resume_report(
    output_root: Path,
    *,
    target_episodes: int,
    algorithms: Sequence[str] = DEFAULT_REPORT_ALGORITHMS,
    scenarios: Sequence[str] = DEFAULT_REPORT_SCENARIOS,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """Per-job skip/resume preview for every algo x scenario under ``output_root``.

    Single source of truth for the notebook preview tables (cells 2.1b and 7.1 §4)
    so the launch flow never duplicates the loop. Each row mirrors exactly what
    ``--skip-completed`` + intra-job resume (cell 7.2) would do.
    """
    output_root = Path(output_root)
    algorithms = [str(a).lower() for a in algorithms]
    scenarios = [str(s) for s in scenarios]
    target_episodes = max(1, int(target_episodes))

    rows: List[Dict[str, Any]] = []
    done = resume = pending = restart = 0
    episodes_done = 0

    for algo in algorithms:
        for scen in scenarios:
            run_dir = resolve_existing_job_run_dir(output_root, algo, scen, seed)
            if run_dir is None or not drive_path_exists(run_dir):
                rows.append(
                    {
                        "algorithm": algo,
                        "scenario": scen,
                        "action": "run_fresh",
                        "skip": False,
                        "completed_episodes": 0,
                        "status_line": "PENDIENTE (fresh)",
                        "launcher_line": "",
                    }
                )
                pending += 1
                continue

            dec = preview_job_launcher_decision(
                Path(run_dir),
                algorithm=algo,
                target_episodes=target_episodes,
                episode_time_steps=episode_time_steps,
                rollout_threads=happo_rollout_threads if algo == "happo" else None,
                allow_resume=True,
                output_root=output_root,
            )
            action = str(dec.get("action") or "")
            completed = int(dec.get("completed_episodes") or 0)
            if action == "skip":
                done += 1
                episodes_done += target_episodes
            elif action in ("resume", "happo_salvage_kpi"):
                resume += 1
                episodes_done += completed
            elif action == "restart_fresh":
                restart += 1
                pending += 1
            else:
                pending += 1
            rows.append(
                {
                    "algorithm": algo,
                    "scenario": scen,
                    "action": action,
                    "skip": bool(dec.get("skip")),
                    "completed_episodes": completed,
                    "status_line": str(dec.get("status_line") or ""),
                    "launcher_line": str(dec.get("launcher_line") or ""),
                }
            )

    episodes_target = len(algorithms) * len(scenarios) * target_episodes
    return {
        "output_root": str(output_root),
        "target_episodes": target_episodes,
        "jobs": rows,
        "completed": done,
        "resumable": resume,
        "pending": pending,
        "restart_fresh": restart,
        "episodes_done": episodes_done,
        "episodes_target": episodes_target,
        "progress_pct": (100.0 * episodes_done / episodes_target) if episodes_target else 0.0,
    }


def print_jobs_resume_report(
    report: Mapping[str, Any],
    *,
    show_launcher_line: bool = True,
    show_footer_hint: bool = True,
) -> None:
    """Pretty-print :func:`build_jobs_resume_report` (cells 2.1b / 7.1 §4)."""
    output_root = str(report.get("output_root") or "")
    target = int(report.get("target_episodes") or 0)
    jobs = list(report.get("jobs") or [])
    print("=" * 70)
    print(f"  RUN: {Path(output_root).name}   (objetivo: {target} episodios/corrida)")
    print(f"  OUTPUT_ROOT: {output_root}")
    print("=" * 70)
    for row in jobs:
        print(f"  {str(row['algorithm']).upper():<6} {row['scenario']}  ->  {row['status_line']}")
        if show_launcher_line and not row.get("skip") and row.get("launcher_line"):
            print(f"           (7.2: {row['launcher_line']})")
    restart = int(report.get("restart_fresh") or 0)
    extra = f" (incl. {restart} reinicio-fresh)" if restart else ""
    print("-" * 70)
    print(
        f"  COMPLETOS={report.get('completed', 0)}  REANUDABLES={report.get('resumable', 0)}  "
        f"PENDIENTES={report.get('pending', 0)}{extra}  (total {len(jobs)})"
    )
    print(
        f"  Progreso global: ~{report.get('episodes_done', 0)}/{report.get('episodes_target', 0)} "
        f"episodios ({float(report.get('progress_pct') or 0.0):.1f}%) hacia el 100%"
    )
    print("=" * 70)
    if show_footer_hint:
        print("\n  Siguiente: ejecuta 6.1 -> 7.0 -> 7.1 -> 7.2 (no modifiques nada mas).")
        print("  Tras 7.1, vuelve a ejecutar esta celda 2.1b para confirmar HAPPO rollout_threads.")
        print("  7.2 usa --skip-completed (omite COMPLETOS) y resume intra-job (continua los")
        print(f"  REANUDABLES desde su ultimo checkpoint) hasta completar los {target} episodios.")


def list_madrl_v3_output_runs(parent: Path) -> List[Path]:
    """All ``madrl_v3_*`` directories under a Drive/local outputs parent."""
    parent = Path(parent)
    if not drive_path_is_dir(parent):
        return []
    try:
        runs = [p for p in parent.glob("madrl_v3_*") if drive_path_is_dir(p)]
    except _DRIVE_FUSE_IO_ERRORS:
        return []
    return sorted(runs, key=lambda p: p.name)


def madrl_output_run_has_artifacts(output_root: Path) -> bool:
    """True when the run tree holds at least one restorable MADRL job folder."""
    output_root = Path(output_root)
    status_path = output_root / "official_full_status.json"
    if drive_path_is_file(status_path):
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("jobs"):
                return True
        except _DRIVE_FUSE_IO_ERRORS:
            pass
        except Exception:
            pass
    for algo in DEFAULT_REPORT_ALGORITHMS:
        for scen in DEFAULT_REPORT_SCENARIOS:
            run_dir = resolve_existing_job_run_dir(output_root, algo, scen, 0)
            if run_dir is not None and job_run_dir_has_artifacts(run_dir):
                return True
    return False


def summarize_madrl_output_run(
    output_root: Path,
    *,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
) -> Dict[str, Any]:
    """Summarize one output root from existing artifacts only (no invented progress)."""
    output_root = Path(output_root)
    fuse_readonly = is_colab_fuse_restricted_path(output_root)
    try:
        raw_artifacts = madrl_output_run_has_artifacts(output_root)
        report = build_jobs_resume_report(
            output_root,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            happo_rollout_threads=happo_rollout_threads,
        )
    except _DRIVE_FUSE_IO_ERRORS:
        return {
            "output_root": str(output_root),
            "run_name": output_root.name,
            "has_artifacts": False,
            "stub_only": False,
            "restorable": False,
            "completed_jobs": 0,
            "resumable_jobs": 0,
            "pending_jobs": 0,
            "episodes_done": 0,
            "episodes_target": 0,
            "progress_pct": 0.0,
            "score": 0.0,
            "report": {},
            "fuse_error": True,
        }
    completed = int(report.get("completed") or 0)
    resumable = int(report.get("resumable") or 0)
    pending = int(report.get("pending") or 0)
    progress_pct = float(report.get("progress_pct") or 0.0)
    episodes_done = int(report.get("episodes_done") or 0)
    restorable = completed > 0 or resumable > 0 or episodes_done > 0
    stub_only = raw_artifacts and not restorable
    has_artifacts = raw_artifacts and restorable
    score = 0.0
    if has_artifacts:
        score = (
            completed * 1_000_000
            + episodes_done * 1_000
            + resumable * 10_000
            + progress_pct
        )
    return {
        "output_root": str(output_root),
        "run_name": output_root.name,
        "has_artifacts": has_artifacts,
        "stub_only": stub_only,
        "restorable": restorable,
        "completed_jobs": completed,
        "resumable_jobs": resumable,
        "pending_jobs": pending,
        "episodes_done": episodes_done,
        "episodes_target": int(report.get("episodes_target") or 0),
        "progress_pct": progress_pct,
        "score": score,
        "report": report,
        "fuse_readonly": fuse_readonly,
    }


def audit_madrl_drive_output_runs(
    parent: Path,
    *,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
    preferred_output_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Audit every ``madrl_v3_*`` folder; rank by artifact-grounded completeness."""
    parent = Path(parent)
    runs = list_madrl_v3_output_runs(parent)
    summaries: List[Dict[str, Any]] = [
        summarize_madrl_output_run(
            run_path,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            happo_rollout_threads=happo_rollout_threads,
        )
        for run_path in runs
    ]

    artifact_runs = [s for s in summaries if s.get("has_artifacts")]
    best: Optional[Dict[str, Any]] = None
    if artifact_runs:
        pref = str(preferred_output_root) if preferred_output_root else None

        def _rank(s: Mapping[str, Any]) -> tuple:
            is_pref = 1 if pref and str(s.get("output_root")) == pref else 0
            return (float(s.get("score") or 0.0), is_pref, str(s.get("run_name") or ""))

        best = max(artifact_runs, key=_rank)

    return {
        "parent": str(parent),
        "runs_found": len(runs),
        "runs_with_artifacts": len(artifact_runs),
        "summaries": summaries,
        "best": best,
        "preferred_output_root": str(preferred_output_root) if preferred_output_root else None,
    }


def map_writable_colab_output_root(
    run_path: Path,
    *,
    gdrive_root: Optional[Path],
) -> Path:
    """Map a FUSE read-only run path to the writable ``gdrive_root/outputs/<run>``."""
    run_path = Path(run_path)
    if not is_colab_fuse_restricted_path(run_path):
        return run_path
    if gdrive_root is None:
        return run_path
    return Path(gdrive_root) / "outputs" / run_path.name


def audit_colab_drive_output_sources(
    base_output_parent: Path,
    *,
    mount_point: Optional[Path] = None,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
    preferred_output_root: Optional[Path] = None,
    project_name: str = "MADRLCitytleranflexresdr",
) -> Dict[str, Any]:
    """Audit MyDrive + canonical shared folder ``outputs/`` (read-only OK, no mirror)."""
    parents: List[Path] = [Path(base_output_parent)]
    if mount_point is not None:
        for candidate in _candidate_output_dirs_on_colab_mount(
            Path(mount_point),
            project_name=project_name,
        ):
            if candidate not in parents:
                parents.append(candidate)

    by_name: Dict[str, Dict[str, Any]] = {}
    for parent in parents:
        for run_path in list_madrl_v3_output_runs(parent):
            summary = summarize_madrl_output_run(
                run_path,
                target_episodes=target_episodes,
                episode_time_steps=episode_time_steps,
                happo_rollout_threads=happo_rollout_threads,
            )
            name = str(summary.get("run_name") or run_path.name)
            prev = by_name.get(name)
            if prev is None or float(summary.get("score") or 0.0) > float(
                prev.get("score") or 0.0
            ):
                by_name[name] = summary

    summaries = list(by_name.values())
    artifact_runs = [s for s in summaries if s.get("has_artifacts")]
    best: Optional[Dict[str, Any]] = None
    if artifact_runs:
        pref = str(preferred_output_root) if preferred_output_root else None

        def _rank(s: Mapping[str, Any]) -> tuple:
            writable_bonus = 0 if s.get("fuse_readonly") else 1
            is_pref = 1 if pref and str(s.get("output_root")) == pref else 0
            return (
                writable_bonus,
                float(s.get("score") or 0.0),
                is_pref,
                str(s.get("run_name") or ""),
            )

        best = max(artifact_runs, key=_rank)

    return {
        "parent": str(base_output_parent),
        "parents_scanned": [str(p) for p in parents],
        "runs_found": len(summaries),
        "runs_with_artifacts": len(artifact_runs),
        "summaries": summaries,
        "best": best,
        "preferred_output_root": str(preferred_output_root) if preferred_output_root else None,
    }


def select_best_resume_output_root(
    parent: Path,
    *,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
    preferred_output_root: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Pick the most complete existing run; never prefer empty timestamp stubs."""
    audit = audit_madrl_drive_output_runs(
        parent,
        target_episodes=target_episodes,
        episode_time_steps=episode_time_steps,
        happo_rollout_threads=happo_rollout_threads,
        preferred_output_root=preferred_output_root,
    )
    best = audit.get("best")
    return dict(best) if isinstance(best, Mapping) else None


def print_madrl_drive_runs_audit(
    audit: Mapping[str, Any],
    *,
    selected: Optional[Mapping[str, Any]] = None,
) -> None:
    """Human-readable audit of all ``madrl_v3_*`` runs (notebook cell 2.1)."""
    parent = str(audit.get("parent") or "")
    summaries = list(audit.get("summaries") or [])
    selected_root = str((selected or audit.get("best") or {}).get("output_root") or "")
    print("=" * 72)
    print(f"  AUDITORIA runs MADRL en: {parent}")
    print(
        f"  Carpetas madrl_v3_*: {audit.get('runs_found', 0)}  "
        f"(restaurables: {audit.get('runs_with_artifacts', 0)})"
    )
    print("=" * 72)
    if not summaries:
        print("  (ninguna carpeta madrl_v3_* — se creara run nuevo si procede)")
        print("=" * 72)
        return
    for summary in summaries:
        mark = " << SELECTED" if selected_root and str(summary.get("output_root")) == selected_root else ""
        if summary.get("stub_only"):
            empty = " [STUB — solo results.json, sin checkpoints restaurables]"
        elif not summary.get("has_artifacts"):
            empty = " [VACIO — sin checkpoints/results]"
        else:
            empty = ""
        print(
            f"  {summary.get('run_name')}: "
            f"completos={summary.get('completed_jobs')}/12  "
            f"reanudables={summary.get('resumable_jobs')}  "
            f"pendientes={summary.get('pending_jobs')}  "
            f"~{float(summary.get('progress_pct') or 0.0):.1f}% ep{empty}{mark}"
        )
    print("-" * 72)
    if selected_root:
        sel = dict(selected or audit.get("best") or {})
        print(f"  Run seleccionado: {Path(selected_root).name}")
        print(
            f"    {sel.get('completed_jobs', 0)}/12 jobs completos, "
            f"{sel.get('resumable_jobs', 0)} reanudables desde checkpoint"
        )
    elif int(audit.get("runs_with_artifacts") or 0) > 0:
        print("  AVISO: hay runs con artefactos pero ninguno seleccionado.")
    print("=" * 72)


def load_training_common_module(repo: Path):
    """Import ``citylearn_v3_training_common`` from ``CityLearn/scripts`` (notebook cells)."""
    import importlib
    import sys

    scripts_dir = Path(repo) / "CityLearn" / "scripts"
    scripts_key = str(scripts_dir)
    if scripts_key not in sys.path:
        sys.path.insert(0, scripts_key)
    sys.modules.pop("citylearn_v3_training_common", None)
    mod = importlib.import_module("citylearn_v3_training_common")
    required = (
        "build_jobs_resume_report",
        "pick_colab_output_root",
        "audit_madrl_drive_output_runs",
        "print_madrl_drive_runs_audit",
    )
    missing = [name for name in required if not hasattr(mod, name)]
    if missing:
        common_py = scripts_dir / "citylearn_v3_training_common.py"
        raise RuntimeError(
            "citylearn_v3_training_common desactualizado "
            f"(faltan {', '.join(missing)}). Archivo: {common_py}. "
            "Ejecuta celda 1.2 (hard sync CityLearn)."
        )
    return mod


CANONICAL_SHARED_DRIVE_FOLDER_ID = "1ihH6RqL2KpevfCQEUXj7PP1aS2QYssAX"
DEFAULT_CANONICAL_RUN_NAME = "madrl_v3_20260627_164047"
CANONICAL_SHARED_DRIVE_URL = (
    "https://drive.google.com/drive/folders/1ihH6RqL2KpevfCQEUXj7PP1aS2QYssAX"
)


def read_preferred_output_root_hint(
    repo: Path,
    *,
    gdrive_root: Optional[Path] = None,
) -> Optional[Path]:
    """Read Drive pointer files; prefer ``GDRIVE_ROOT/latest_colab_output_root.txt`` (shared folder)."""
    repo = Path(repo)
    gdrive_root = Path(gdrive_root) if gdrive_root else None

    def _resolve_raw(raw: str, base: Path) -> Optional[Path]:
        raw = str(raw or "").strip()
        if not raw:
            return None
        candidate = Path(raw)
        if candidate.is_absolute():
            return candidate if candidate.is_dir() else None
        for root in (base, base / "outputs", repo, repo / "outputs"):
            trial = (root / candidate).resolve()
            if trial.is_dir():
                return trial
        return None

    hint_sources: List[Path] = []
    if gdrive_root is not None:
        hint_sources.extend(
            [
                gdrive_root / "latest_colab_output_root.txt",
                gdrive_root / "latest_visible_training_output_root.txt",
                gdrive_root / "outputs" / "latest_colab_output_root.txt",
                gdrive_root / "outputs" / "latest_visible_training_output_root.txt",
            ]
        )
    hint_sources.extend(
        [
            repo / "outputs" / "latest_colab_output_root.txt",
            repo / "outputs" / "latest_visible_training_output_root.txt",
        ]
    )

    seen: set = set()
    for hint_path in hint_sources:
        key = str(hint_path)
        if key in seen or not hint_path.is_file():
            continue
        seen.add(key)
        base = gdrive_root if gdrive_root is not None else repo
        resolved = _resolve_raw(hint_path.read_text(encoding="utf-8"), base)
        if resolved is not None:
            return resolved
    return None


def resolve_notebook_output_root(
    repo: Path,
    *,
    output_root: Optional[str] = None,
    gdrive_root: Optional[Path] = None,
) -> str:
    """Resolve active OUTPUT_ROOT for notebook helpers (absolute paths)."""
    explicit = str(output_root or "").strip()
    if explicit:
        return str(Path(explicit))
    hinted = read_preferred_output_root_hint(repo, gdrive_root=gdrive_root)
    if hinted is not None:
        return str(hinted)
    return ""


def discover_colab_gdrive_workspace(
    mount_point: Path,
    *,
    project_name: str = "MADRLCitytleranflexresdr",
    repo: Optional[Path] = None,
    audit_runs: bool = True,
) -> Optional[Path]:
    """Find writable Drive workspace (``outputs/`` + pointer txt).

    Prefers MyDrive/MADRLCitytleranflexresdr; falls back to creating that path when
    the canonical shared folder (``1ihH6RqL2KpevfCQEUXj7PP1aS2QYssAX``) only
    appears on FUSE for reads.

    When ``audit_runs=False`` (cell 1.5 mount-only), ranks candidates by pointer
    file and ``outputs/`` presence only — no ``summarize_madrl_output_run`` /
    ``build_jobs_resume_report``. Full run audit stays in ``pick_colab_output_root``.
    """
    mount_point = Path(mount_point)
    mydrive = mount_point / "MyDrive"
    seeds: List[Path] = []
    if mydrive.is_dir():
        seeds.append(mydrive / project_name)
        try:
            for child in mydrive.iterdir():
                name = child.name
                if child.is_dir() and project_name.lower() in name.lower():
                    seeds.append(child)
        except OSError:
            pass

    fuse_shared = mount_point / ".shortcut-targets-by-id" / CANONICAL_SHARED_DRIVE_FOLDER_ID
    fuse_has_outputs = False
    for probe in (fuse_shared, fuse_shared / project_name):
        if (probe / "outputs").is_dir() or (probe / "latest_colab_output_root.txt").is_file():
            fuse_has_outputs = True
            break

    seen: set = set()
    ranked: List[tuple] = []
    for seed in seeds:
        key = str(seed)
        if key in seen or not seed.is_dir():
            continue
        seen.add(key)
        has_outputs = (seed / "outputs").is_dir()
        has_pointer = (seed / "latest_colab_output_root.txt").is_file()
        if not has_outputs and not has_pointer:
            continue
        score = 0.0
        if audit_runs:
            hint_run = read_preferred_output_root_hint(repo or Path("."), gdrive_root=seed)
            if hint_run is not None:
                summary = summarize_madrl_output_run(hint_run)
                score = float(summary.get("score") or 0.0)
                if summary.get("has_artifacts"):
                    score += 1_000_000_000
        elif has_outputs:
            score += 0.5
        if has_pointer:
            score += 1.0
        if "/MyDrive/" in str(seed).replace("\\", "/"):
            score += 10_000_000
        ranked.append((score, seed))

    if ranked:
        ranked.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
        return ranked[0][1]

    if fuse_has_outputs and mydrive.is_dir():
        bootstrap = mydrive / project_name
        bootstrap.mkdir(parents=True, exist_ok=True)
        (bootstrap / "outputs").mkdir(parents=True, exist_ok=True)
        return bootstrap
    return None


def resolve_canonical_output_root_from_drive(
    gdrive_root: Path,
    *,
    repo: Optional[Path] = None,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
) -> Optional[Path]:
    """Return restorable ``OUTPUT_ROOT`` from Drive pointer + artifact audit."""
    gdrive_root = Path(gdrive_root)
    hinted = read_preferred_output_root_hint(repo or Path("."), gdrive_root=gdrive_root)
    if hinted is not None:
        summary = summarize_madrl_output_run(
            hinted,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            happo_rollout_threads=happo_rollout_threads,
        )
        if summary.get("has_artifacts"):
            return Path(str(summary["output_root"]))
    outputs_parent = gdrive_root / "outputs"
    if outputs_parent.is_dir():
        best = select_best_resume_output_root(
            outputs_parent,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            happo_rollout_threads=happo_rollout_threads,
            preferred_output_root=hinted,
        )
        if best is not None:
            return Path(str(best["output_root"]))
    return None


def preferred_canonical_run_name(repo: Optional[Path] = None) -> str:
    """Return canonical run folder name from repo pointer files or the project default."""
    repo_path = Path(repo) if repo else None
    hinted = read_preferred_output_root_hint(repo_path or Path("."))
    if hinted is not None:
        return hinted.name
    for pointer in (
        (repo_path / "outputs" / "latest_colab_output_root.txt") if repo_path else None,
        Path("outputs") / "latest_colab_output_root.txt",
    ):
        if pointer is not None and pointer.is_file():
            raw = pointer.read_text(encoding="utf-8").strip()
            if raw:
                return Path(raw).name
    return DEFAULT_CANONICAL_RUN_NAME


def _in_google_colab() -> bool:
    try:
        importlib.import_module("google.colab")
    except ImportError:
        return False
    return True


_DRIVE_API_SCOPES = (
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/drive.file",
)


def _candidate_output_dirs_on_colab_mount(
    mount_point: Path,
    *,
    project_name: str = "MADRLCitytleranflexresdr",
) -> List[Path]:
    """Fast, bounded list of ``outputs/`` dirs (never full MyDrive ``rglob``)."""
    mount_point = Path(mount_point)
    candidates: List[Path] = []
    seen: set = set()

    def _add(path: Path) -> None:
        key = str(path)
        if key in seen:
            return
        seen.add(key)
        candidates.append(path)

    _add(mount_point / "MyDrive" / project_name / "outputs")
    _add(mount_point / "MyDrive" / "MADRL_CityLearn_v3" / project_name / "outputs")

    fuse_shared = mount_point / ".shortcut-targets-by-id" / CANONICAL_SHARED_DRIVE_FOLDER_ID
    _add(fuse_shared / "outputs")
    _add(fuse_shared / project_name / "outputs")

    mydrive = mount_point / "MyDrive"
    if mydrive.is_dir():
        try:
            for child in mydrive.iterdir():
                if not child.is_dir():
                    continue
                name_lower = child.name.lower()
                if project_name.lower() in name_lower or "madrl" in name_lower:
                    _add(child / "outputs")
                    try:
                        for sub in child.iterdir():
                            if sub.is_dir() and (
                                project_name.lower() in sub.name.lower()
                                or "madrl" in sub.name.lower()
                            ):
                                _add(sub / "outputs")
                    except OSError:
                        pass
        except OSError:
            pass

    shareddrives = mount_point / "Shareddrives"
    if shareddrives.is_dir():
        try:
            for shared in shareddrives.iterdir():
                if not shared.is_dir():
                    continue
                name_lower = shared.name.lower()
                if project_name.lower() in name_lower or "madrl" in name_lower:
                    _add(shared / "outputs")
        except OSError:
            pass

    return candidates


def list_madrl_runs_on_colab_mount(
    mount_point: Path,
    *,
    project_name: str = "MADRLCitytleranflexresdr",
    max_outputs_depth: int = 8,
) -> List[Path]:
    """Find ``outputs/madrl_v3_*`` runs under known Colab Drive paths only."""
    del max_outputs_depth  # kept for API compatibility; scan is already bounded
    mount_point = Path(mount_point)
    found: List[Path] = []
    seen: set = set()
    for outputs in _candidate_output_dirs_on_colab_mount(
        mount_point,
        project_name=project_name,
    ):
        if not outputs.is_dir():
            continue
        for run_path in list_madrl_v3_output_runs(outputs):
            if is_colab_fuse_restricted_path(run_path):
                continue
            key = str(run_path)
            if key in seen:
                continue
            seen.add(key)
            found.append(run_path)
    return sorted(found, key=lambda p: p.name)


def _colab_drive_api_credentials():
    """User OAuth credentials for Drive API (post ``drive.mount``, Colab-safe)."""
    if not _in_google_colab():
        try:
            from google.auth import default

            creds, _ = default(scopes=list(_DRIVE_API_SCOPES))
            return creds
        except Exception:
            return None
    try:
        google_auth = importlib.import_module("google.colab._google_auth")
        creds = google_auth.get_user_credentials(scopes=list(_DRIVE_API_SCOPES))
        if creds is not None:
            return creds
    except Exception:
        pass
    ensure_colab_drive_api_auth(verbose=False)
    try:
        google_auth = importlib.import_module("google.colab._google_auth")
        return google_auth.get_user_credentials(scopes=list(_DRIVE_API_SCOPES))
    except Exception:
        return None


def _colab_drive_api_service():
    """Return an authenticated Drive v3 client in Colab after ``drive.mount``."""
    try:
        from googleapiclient.discovery import build
    except ImportError:
        return None
    creds = _colab_drive_api_credentials()
    if creds is None:
        if _in_google_colab():
            try:
                from google.colab import auth as colab_auth

                colab_auth.authenticate_user()
                return build("drive", "v3", cache_discovery=False)
            except Exception:
                return None
        return None
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _drive_api_list_folders(
    service,
    parent_id: str,
    name: str,
) -> List[Dict[str, str]]:
    safe_name = str(name).replace("'", "\\'")
    query = (
        f"'{parent_id}' in parents and name = '{safe_name}' "
        "and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
    )
    resp = (
        service.files()
        .list(
            q=query,
            fields="files(id,name)",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        .execute()
    )
    return list(resp.get("files") or [])


def _drive_api_list_files(
    service,
    parent_id: str,
    name: str,
    *,
    mime_type: Optional[str] = None,
) -> List[Dict[str, str]]:
    safe_name = str(name).replace("'", "\\'")
    query = f"'{parent_id}' in parents and name = '{safe_name}' and trashed = false"
    if mime_type:
        query += f" and mimeType = '{mime_type}'"
    resp = (
        service.files()
        .list(
            q=query,
            fields="files(id,name,mimeType,shortcutDetails)",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        .execute()
    )
    return list(resp.get("files") or [])


def _drive_api_mydrive_folder_id(service, *parts: str) -> Optional[str]:
    parent_id = "root"
    for part in parts:
        folders = _drive_api_list_folders(service, parent_id, part)
        if not folders:
            return None
        parent_id = folders[0]["id"]
    return parent_id


def _drive_api_read_text_file(service, parent_id: str, name: str) -> Optional[str]:
    files = _drive_api_list_files(service, parent_id, name)
    if not files:
        return None
    file_id = files[0]["id"]
    payload = service.files().get_media(fileId=file_id, supportsAllDrives=True).execute()
    if isinstance(payload, bytes):
        return payload.decode("utf-8")
    return str(payload)


def _drive_api_ensure_shortcut(
    service,
    *,
    parent_id: str,
    name: str,
    target_id: str,
) -> bool:
    existing = _drive_api_list_files(
        service,
        parent_id,
        name,
        mime_type="application/vnd.google-apps.shortcut",
    )
    for item in existing:
        shortcut_details = item.get("shortcutDetails") if isinstance(item, Mapping) else None
        shortcut = shortcut_details if isinstance(shortcut_details, Mapping) else {}
        if str(shortcut.get("targetId") or "") == str(target_id):
            return False
    body = {
        "name": name,
        "mimeType": "application/vnd.google-apps.shortcut",
        "parents": [parent_id],
        "shortcutDetails": {"targetId": target_id},
    }
    service.files().create(body=body, supportsAllDrives=True).execute()
    return True


def ensure_shared_canonical_run_on_mount(
    mount_point: Path,
    *,
    workspace_outputs: Path,
    run_name: str,
    shared_folder_id: str = CANONICAL_SHARED_DRIVE_FOLDER_ID,
    wait_seconds: float = 3.0,
) -> Dict[str, Any]:
    """Create a Drive shortcut to the shared canonical run when it is missing locally."""
    workspace_outputs = Path(workspace_outputs)
    workspace_outputs.mkdir(parents=True, exist_ok=True)
    local_run = workspace_outputs / run_name
    report: Dict[str, Any] = {
        "run_name": run_name,
        "shared_folder_id": shared_folder_id,
        "local_run": str(local_run),
        "shared_folder_accessible": False,
        "shared_run_found": False,
        "shortcut_created": False,
        "pointer_synced": False,
        "local_run_restorable": False,
        "error": None,
    }

    summary = summarize_madrl_output_run(local_run)
    if summary.get("has_artifacts"):
        report["local_run_restorable"] = True
        return report

    service = _colab_drive_api_service()
    if service is None:
        report["error"] = "googleapiclient no disponible"
        return report

    try:
        shared_probe = (
            service.files()
            .get(fileId=shared_folder_id, fields="id,name", supportsAllDrives=True)
            .execute()
        )
        report["shared_folder_accessible"] = bool(shared_probe.get("id"))
    except Exception as exc:
        report["error"] = f"sin acceso a carpeta compartida: {exc}"
        return report

    outputs_remote = _drive_api_list_folders(service, shared_folder_id, "outputs")
    if not outputs_remote:
        report["error"] = "carpeta compartida sin outputs/"
        return report
    outputs_id = outputs_remote[0]["id"]

    run_remote = _drive_api_list_folders(service, outputs_id, run_name)
    if not run_remote:
        report["error"] = f"run compartido no encontrado: {run_name}"
        return report
    report["shared_run_found"] = True
    run_target_id = run_remote[0]["id"]

    workspace_root = workspace_outputs.parent
    rel_parts = workspace_root.relative_to(mount_point / "MyDrive").parts
    outputs_parent_id = _drive_api_mydrive_folder_id(service, *rel_parts, "outputs")
    if outputs_parent_id is None:
        workspace_parent_id = _drive_api_mydrive_folder_id(service, *rel_parts)
        if workspace_parent_id is None:
            report["error"] = (
                f"workspace Drive no encontrado via API: {'/'.join(rel_parts)}"
            )
            return report
        created = service.files().create(
            body={
                "name": "outputs",
                "mimeType": "application/vnd.google-apps.folder",
                "parents": [workspace_parent_id],
            },
            fields="id",
            supportsAllDrives=True,
        ).execute()
        outputs_parent_id = created["id"]

    report["shortcut_created"] = _drive_api_ensure_shortcut(
        service,
        parent_id=outputs_parent_id,
        name=run_name,
        target_id=run_target_id,
    )

    pointer_text = _drive_api_read_text_file(service, shared_folder_id, "latest_colab_output_root.txt")
    if pointer_text:
        pointer_path = workspace_root / "latest_colab_output_root.txt"
        pointer_path.write_text(pointer_text.strip() + "\n", encoding="utf-8")
        report["pointer_synced"] = True

    if wait_seconds > 0:
        time.sleep(wait_seconds)

    summary = summarize_madrl_output_run(local_run)
    report["local_run_restorable"] = bool(summary.get("has_artifacts"))
    if not report["local_run_restorable"] and drive_path_is_dir(local_run):
        report["local_run_restorable"] = madrl_output_run_has_artifacts(local_run)
    if not report["local_run_restorable"]:
        report["error"] = (
            "shortcut creado pero el mount aun no muestra checkpoints; "
            "re-ejecuta celda 2.1 tras unos segundos"
        )
    return report


def ensure_colab_output_run_ready(
    mount_point: Path,
    *,
    repo: Path,
    gdrive_root: Path,
    project_name: str = "MADRLCitytleranflexresdr",
    preferred_run_name: Optional[str] = None,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
    allow_drive_api_shortcut: bool = True,
    skip_fuse_mirror: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Cell 2.1 prep: mirror FUSE / Drive API so canonical run is writable on MyDrive."""
    mount_point = Path(mount_point)
    repo = Path(repo)
    gdrive_root = Path(gdrive_root)

    def _log(message: str) -> None:
        if verbose:
            print(message, flush=True)

    preferred_run_name = preferred_run_name or preferred_canonical_run_name(repo)
    default_outputs = gdrive_root / "outputs"
    default_outputs.mkdir(parents=True, exist_ok=True)

    def _rank_runs(run_paths: Sequence[Path]) -> List[Dict[str, Any]]:
        ranked: List[Dict[str, Any]] = []
        for run_path in run_paths:
            if is_colab_fuse_restricted_path(run_path):
                continue
            summary = summarize_madrl_output_run(
                run_path,
                target_episodes=target_episodes,
                episode_time_steps=episode_time_steps,
                happo_rollout_threads=happo_rollout_threads,
            )
            if not summary.get("has_artifacts"):
                continue
            score = float(summary.get("score") or 0.0)
            if run_path.name == preferred_run_name:
                score += 10_000_000_000
            if "/MyDrive/" in str(run_path).replace("\\", "/"):
                score += 1_000_000
            ranked.append({"summary": summary, "score": score, "run_path": run_path})
        ranked.sort(key=lambda item: (item["score"], item["run_path"].name), reverse=True)
        return ranked

    def _workspace_run_restorable(workspace_run: Path) -> Optional[Dict[str, Any]]:
        if not drive_path_is_dir(workspace_run):
            return None
        summary = summarize_madrl_output_run(
            workspace_run,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            happo_rollout_threads=happo_rollout_threads,
        )
        if summary.get("has_artifacts"):
            return summary
        return None

    workspace_run = colab_workspace_run_path(gdrive_root, preferred_run_name)
    is_canonical_run = preferred_run_name == preferred_canonical_run_name(repo)
    mirror_report: Optional[Dict[str, Any]] = None
    skip_plan_validation: Optional[Dict[str, Any]] = None
    api_report: Optional[Dict[str, Any]] = None

    fast_root = resolve_colab_mydrive_resume_root(
        gdrive_root,
        repo=repo,
        preferred_run_name=preferred_run_name,
        target_episodes=target_episodes,
        episode_time_steps=episode_time_steps,
        happo_rollout_threads=happo_rollout_threads,
        require_canonical_plan=is_canonical_run,
    )
    if fast_root is not None:
        workspace_run = fast_root
        workspace_summary = summarize_madrl_output_run(
            workspace_run,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            happo_rollout_threads=happo_rollout_threads,
        )
        if not workspace_summary.get("has_artifacts"):
            workspace_summary = None
        mount_runs = [workspace_run]
        ranked: List[Dict[str, Any]] = (
            [{"summary": workspace_summary, "score": float(workspace_summary.get("score") or 0.0), "run_path": workspace_run}]
            if workspace_summary is not None
            else []
        )
        fuse_src = None
        restricted_visible = False
        _log(
            f"[OK] Reconexion MyDrive: {workspace_run.name} — "
            "sin escaneo FUSE, sin mirror, sin copia (mismo Drive)."
        )
    else:
        fuse_src = resolve_fuse_canonical_run_path(
            mount_point,
            preferred_run_name,
            project_name=project_name,
        )
        restricted_visible = fuse_src is not None

        _log("[..] Escaneando runs MADRL en MyDrive...")
        mount_runs = list_madrl_runs_on_colab_mount(
            mount_point,
            project_name=project_name,
        )
        _log(f"[..] Carpetas run en MyDrive: {len(mount_runs)}")
        if restricted_visible and fuse_src is not None:
            _log(f"[..] Run canonico visible en FUSE: {fuse_src}")

        _log("[..] Auditando artefactos en MyDrive (12 jobs/run; 1-3 min)...")
        ranked = _rank_runs(mount_runs)
        workspace_summary = _workspace_run_restorable(workspace_run)

        if skip_fuse_mirror:
            _log(
                "[WARN] SKIP_FUSE_MIRROR=True: no se copia desde FUSE. "
                "Si 2.1b falla, pon SKIP_FUSE_MIRROR=False y re-ejecuta 2.1."
            )
        elif fuse_src is not None and workspace_summary is not None:
            mirror_incomplete = fuse_mirror_plan_incomplete(
                fuse_src,
                workspace_run,
                target_episodes=target_episodes,
                episode_time_steps=episode_time_steps,
                happo_rollout_threads=happo_rollout_threads,
            )
            if not mirror_incomplete:
                _log("[OK] MyDrive al dia vs FUSE; mirror omitido.")
            elif workspace_summary is None or mirror_incomplete:
                for mirror_pass in range(2):
                    still_incomplete = workspace_summary is None or fuse_mirror_plan_incomplete(
                        fuse_src,
                        workspace_run,
                        target_episodes=target_episodes,
                        episode_time_steps=episode_time_steps,
                        happo_rollout_threads=happo_rollout_threads,
                    )
                    if not still_incomplete:
                        break
                    if mirror_pass == 0:
                        if mirror_incomplete and workspace_summary is not None:
                            _log(
                                "[..] MyDrive incompleto vs FUSE (faltan results.json/checkpoints); "
                                "re-sincronizando..."
                            )
                        else:
                            _log("[..] Copiando artefactos resume desde FUSE a MyDrive...")
                    else:
                        _log("[..] Segundo pase mirror FUSE (completar plan 9 SKIP + 3 REANUDA)...")
                    mirror_report = mirror_fuse_run_to_workspace(
                        fuse_src,
                        workspace_run,
                        verbose=verbose,
                    )
                    workspace_summary = _workspace_run_restorable(workspace_run)
        elif fuse_src is not None and workspace_summary is None:
            for mirror_pass in range(2):
                still_incomplete = workspace_summary is None or fuse_mirror_plan_incomplete(
                    fuse_src,
                    workspace_run,
                    target_episodes=target_episodes,
                    episode_time_steps=episode_time_steps,
                    happo_rollout_threads=happo_rollout_threads,
                )
                if not still_incomplete:
                    break
                if mirror_pass == 0:
                    _log("[..] Copiando artefactos resume desde FUSE a MyDrive...")
                else:
                    _log("[..] Segundo pase mirror FUSE (completar plan 9 SKIP + 3 REANUDA)...")
                mirror_report = mirror_fuse_run_to_workspace(
                    fuse_src,
                    workspace_run,
                    verbose=verbose,
                )
                workspace_summary = _workspace_run_restorable(workspace_run)

    if is_canonical_run:
        try:
            ws_report = build_jobs_resume_report(
                workspace_run,
                target_episodes=target_episodes,
                episode_time_steps=episode_time_steps,
                happo_rollout_threads=happo_rollout_threads,
            )
            plan_check = validate_canonical_colab_skip_plan(ws_report)
            skip_plan_validation = plan_check
            if not plan_check.get("ok"):
                _log(
                    "[WARN] Tras mirror, plan MyDrive="
                    f"{plan_check.get('completed')} SKIP + {plan_check.get('resumable')} REANUDA "
                    f"(objetivo {CANONICAL_COLAB_SKIP_COMPLETED}+{CANONICAL_COLAB_SKIP_RESUMABLE}). "
                    "Re-ejecuta 2.1 o usa 2.3 para HAPPO."
                )
        except _DRIVE_FUSE_IO_ERRORS:
            skip_plan_validation = None

    need_workspace_link = (
        allow_drive_api_shortcut
        and workspace_summary is None
        and (
            restricted_visible
            or not ranked
            or all(str(item["run_path"].name) != preferred_run_name for item in ranked)
        )
    )
    if need_workspace_link:
        _log("[..] Mirror FUSE insuficiente; intentando shortcut Drive API...")
        api_report = ensure_shared_canonical_run_on_mount(
            mount_point,
            workspace_outputs=default_outputs,
            run_name=preferred_run_name,
        )
        for _retry in range(2):
            workspace_summary = _workspace_run_restorable(workspace_run)
            if workspace_summary is not None:
                break
            if _retry < 1:
                _log("[..] Esperando shortcut writable en MyDrive...")
                time.sleep(3)

    if workspace_summary is None and not ranked and allow_drive_api_shortcut and api_report is None:
        _log("[..] Run canonico no visible; ultimo intento Drive API...")
        api_report = ensure_shared_canonical_run_on_mount(
            mount_point,
            workspace_outputs=default_outputs,
            run_name=preferred_run_name,
        )
        workspace_summary = _workspace_run_restorable(workspace_run)
        mount_runs = list_madrl_runs_on_colab_mount(
            mount_point,
            project_name=project_name,
        )
        ranked = _rank_runs(mount_runs)

    summaries = [
        summarize_madrl_output_run(
            run_path,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            happo_rollout_threads=happo_rollout_threads,
        )
        for run_path in mount_runs
    ]
    stub_runs = [s for s in summaries if s.get("stub_only")]
    best = ranked[0] if ranked else None

    output_root: Optional[Path] = None
    selected_summary: Optional[Dict[str, Any]] = None

    if workspace_summary is not None:
        output_root = workspace_run
        selected_summary = workspace_summary
    elif best is not None:
        run_path = Path(str(best["run_path"]))
        if is_colab_fuse_restricted_path(run_path):
            selected_summary = None
            output_root = None
        else:
            output_root = run_path
            selected_summary = best["summary"]

    pointer_path = gdrive_root / "latest_colab_output_root.txt"
    pointer_value = None
    if pointer_path.is_file():
        pointer_value = pointer_path.read_text(encoding="utf-8").strip()
    elif (repo / "outputs" / "latest_colab_output_root.txt").is_file():
        pointer_value = (
            repo / "outputs" / "latest_colab_output_root.txt"
        ).read_text(encoding="utf-8").strip()
        pointer_path.write_text(pointer_value + "\n", encoding="utf-8")

    is_ready = (
        output_root is not None
        and selected_summary is not None
        and bool(selected_summary.get("has_artifacts"))
    )
    binding: Dict[str, Any] = {
        "mount_point": str(mount_point),
        "project_name": project_name,
        "gdrive_root": str(gdrive_root),
        "outputs_parent": str(default_outputs),
        "output_root": str(output_root) if output_root is not None else None,
        "preferred_run_name": preferred_run_name,
        "pointer_path": str(pointer_path),
        "pointer_value": pointer_value,
        "is_ready": is_ready,
        "is_correct_drive": is_ready,
        "mount_runs": [str(p) for p in mount_runs],
        "stub_runs": [str(s.get("run_name") or "") for s in stub_runs],
        "selected_summary": selected_summary,
        "api_report": api_report,
        "mirror_report": mirror_report,
        "skip_plan_validation": skip_plan_validation,
        "shared_folder_url": CANONICAL_SHARED_DRIVE_URL,
        "fast_reconnect": fast_root is not None,
    }

    if output_root is not None and is_ready:
        sync_output_root_pointer_files(repo, output_root, gdrive_root=gdrive_root)

    return binding


def bind_colab_drive_workspace(
    mount_point: Path,
    *,
    repo: Path,
    project_name: str = "MADRLCitytleranflexresdr",
    default_workspace: Optional[Path] = None,
    preferred_run_name: Optional[str] = None,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
    allow_drive_api_shortcut: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Legacy wrapper: ensure run ready on Drive and raise if not restorable."""
    mount_point = Path(mount_point)
    repo = Path(repo)
    default_workspace = Path(
        default_workspace or (mount_point / "MyDrive" / project_name)
    )
    binding = ensure_colab_output_run_ready(
        mount_point,
        repo=repo,
        gdrive_root=default_workspace,
        project_name=project_name,
        preferred_run_name=preferred_run_name,
        target_episodes=target_episodes,
        episode_time_steps=episode_time_steps,
        happo_rollout_threads=happo_rollout_threads,
        allow_drive_api_shortcut=allow_drive_api_shortcut,
        verbose=verbose,
    )

    if not binding.get("is_ready"):
        preferred_run_name = str(binding.get("preferred_run_name") or preferred_canonical_run_name(repo))
        gdrive_root = str(binding.get("gdrive_root") or default_workspace)
        stub_names = ", ".join(binding.get("stub_runs") or []) or "(ninguno)"
        api_err = ""
        api_report = binding.get("api_report")
        if isinstance(api_report, Mapping):
            api_err = str(api_report.get("error") or "")
        auth_hint = ""
        if "metadata.google.internal" in api_err or "googleapiclient" in api_err.lower():
            auth_hint = (
                "  Drive API: abre el notebook en colab.research.google.com, acepta OAuth "
                "Drive en celda 2.1 y usa la cuenta con acceso al folder compartido.\n"
            )
        raise RuntimeError(
            "Drive montado pero sin run MADRL restaurable.\n"
            f"  Workspace: {gdrive_root}\n"
            f"  Runs STUB detectados: {stub_names}\n"
            f"  Run canonico esperado: {preferred_run_name}\n"
            f"  Carpeta compartida: {CANONICAL_SHARED_DRIVE_URL}\n"
            + (f"  Drive API: {api_err}\n" if api_err else "")
            + auth_hint
            + "  Re-ejecuta 1.2 -> 1.5 -> 2.1 con la misma cuenta Google que tiene acceso al folder."
        )

    return binding


def print_colab_drive_binding_report(binding: Mapping[str, Any]) -> None:
    """Human-readable verification for notebook cell 2.1 (run restore / mirror)."""
    print(f"[OK] Workspace Drive: {binding.get('gdrive_root')}")
    print(f"[OK] Outputs MADRL: {binding.get('outputs_parent')}")
    pointer_value = binding.get("pointer_value")
    if pointer_value:
        print(f"[OK] Puntero Drive: {pointer_value}")
    output_root = binding.get("output_root")
    if output_root:
        print(f"[OK] Run canonico restaurable: {output_root}")
    selected = binding.get("selected_summary")
    if isinstance(selected, Mapping):
        print(
            "[OK] Progreso artefactos: "
            f"{selected.get('completed_jobs', 0)}/12 jobs, "
            f"~{float(selected.get('progress_pct') or 0.0):.1f}%"
        )
    mirror_report = binding.get("mirror_report")
    if isinstance(mirror_report, Mapping) and mirror_report.get("ok"):
        print(
            f"[OK] Run canonico copiado desde FUSE "
            f"({mirror_report.get('copied', 0)} archivos)"
        )
    api_report = binding.get("api_report")
    if isinstance(api_report, Mapping):
        if api_report.get("shortcut_created"):
            print("[OK] Shortcut automatico creado hacia run compartido")
        if api_report.get("pointer_synced"):
            print("[OK] Puntero sincronizado desde carpeta compartida")
        if api_report.get("error") and binding.get("is_correct_drive"):
            print(f"[WARN] Drive API: {api_report.get('error')}")
    stub_runs = binding.get("stub_runs") or []
    if stub_runs:
        print(f"[INFO] Runs STUB ignorados: {', '.join(stub_runs)}")
    if not binding.get("is_ready") and not binding.get("is_correct_drive"):
        print("[FAIL] Drive sin run restaurable; revisa cuenta Colab vs carpeta compartida.")


def sync_output_root_pointer_files(
    repo: Path,
    output_root: Path,
    *,
    gdrive_root: Optional[Path] = None,
) -> None:
    """Keep launcher/monitor fallback pointers aligned with the active ``OUTPUT_ROOT``."""
    repo = Path(repo)
    output_root = Path(output_root)
    text = str(output_root)
    (repo / "outputs").mkdir(parents=True, exist_ok=True)
    for latest_name in ("latest_colab_output_root.txt", "latest_visible_training_output_root.txt"):
        try:
            (repo / "outputs" / latest_name).write_text(text, encoding="utf-8")
        except OSError:
            pass
        if gdrive_root:
            try:
                (Path(gdrive_root) / latest_name).write_text(text, encoding="utf-8")
            except OSError:
                pass


def refresh_colab_live_monitor_once(
    repo: Path,
    output_root: Path,
    *,
    python_executable: str,
    log_tail: int = 8,
) -> int:
    """Single-shot monitor refresh after ``OUTPUT_ROOT`` changes (cell 2.1 / 7.3)."""
    import subprocess

    monitor = Path(repo) / "CityLearn" / "scripts" / "colab_a100_live_monitor.py"
    if not monitor.is_file():
        return 0
    proc = subprocess.run(
        [
            python_executable,
            "-B",
            str(monitor),
            "--output-root",
            str(output_root),
            "--once",
            "--log-tail",
            str(max(1, int(log_tail))),
        ],
        cwd=str(repo),
        check=False,
    )
    return int(proc.returncode)


def pick_colab_output_root(
    base_output_parent: Path,
    *,
    run_label: str,
    resume_output_root: Optional[str] = None,
    auto_resume_latest: bool = True,
    force_new_run: bool = False,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
    repo: Optional[Path] = None,
    in_colab: bool = False,
    gdrive_root: Optional[Path] = None,
    mount_point: Optional[Path] = None,
    ensure_shared_run: bool = False,
    skip_fuse_mirror: bool = False,
    print_audit: bool = True,
) -> Dict[str, Any]:
    """Select ``OUTPUT_ROOT`` from MyDrive checkpoints/results (resume or fresh).

    Reconnect: only reads ``base_output_parent`` on Drive — no mirror/copy.
    FUSE bootstrap runs only when ``enable_shared_run=True`` and MyDrive has
    zero restorable runs (first-time setup).
    """
    base_output_parent = Path(base_output_parent)
    repo_path = Path(repo) if repo else None
    gdrive_path = Path(gdrive_root) if gdrive_root else None
    run_ready: Optional[Dict[str, Any]] = None

    preferred = (
        read_preferred_output_root_hint(repo_path or Path("."), gdrive_root=gdrive_path)
        if repo_path or gdrive_path
        else None
    )

    if in_colab and str(base_output_parent).startswith("/content/drive/"):
        if not base_output_parent.parent.exists():
            raise RuntimeError(
                f"Drive outputs no accesible: {base_output_parent}. "
                "Ejecuta celda 1.5 (montar Drive) antes de 2.1."
            )

    audit = audit_colab_drive_output_sources(
        base_output_parent,
        mount_point=Path(mount_point) if mount_point is not None else None,
        target_episodes=target_episodes,
        episode_time_steps=episode_time_steps,
        happo_rollout_threads=happo_rollout_threads,
        preferred_output_root=preferred,
    )
    runs_with_artifacts = int(audit.get("runs_with_artifacts") or 0)

    if (
        in_colab
        and ensure_shared_run
        and not force_new_run
        and runs_with_artifacts == 0
        and mount_point is not None
        and gdrive_path is not None
        and repo_path is not None
    ):
        ensure_colab_drive_api_auth()
        print(
            "[..] MyDrive sin checkpoints; bootstrap FUSE/API (solo 1a vez, opcional)...",
            flush=True,
        )
        run_ready = ensure_colab_output_run_ready(
            Path(mount_point),
            repo=repo_path,
            gdrive_root=gdrive_path,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            happo_rollout_threads=happo_rollout_threads,
            skip_fuse_mirror=skip_fuse_mirror,
        )
        print_colab_drive_binding_report(run_ready)
        audit = audit_colab_drive_output_sources(
            base_output_parent,
            mount_point=Path(mount_point) if mount_point is not None else None,
            target_episodes=target_episodes,
            episode_time_steps=episode_time_steps,
            happo_rollout_threads=happo_rollout_threads,
            preferred_output_root=preferred,
        )
        runs_with_artifacts = int(audit.get("runs_with_artifacts") or 0)
        if run_ready.get("is_ready") and not str(resume_output_root or "").strip():
            ready_root = str(run_ready.get("output_root") or "").strip()
            if ready_root:
                resume_output_root = ready_root

    created_new_run = False
    output_root: Path
    resume_reason: str
    mydrive_resumed = False

    manual = str(resume_output_root or "").strip()
    if manual:
        output_root = map_writable_colab_output_root(
            Path(manual),
            gdrive_root=gdrive_path,
        )
        resume_reason = "RESUME_OUTPUT_ROOT manual"
        mydrive_resumed = True
    elif force_new_run:
        output_root = base_output_parent / run_label
        resume_reason = "NUEVO run (FORCE_NEW_RUN)"
        created_new_run = True
    elif auto_resume_latest:
        best = audit.get("best")
        if isinstance(best, Mapping):
            output_root = map_writable_colab_output_root(
                Path(str(best["output_root"])),
                gdrive_root=gdrive_path,
            )
            completed = int(best.get("completed_jobs") or 0)
            resumable = int(best.get("resumable_jobs") or 0)
            progress = float(best.get("progress_pct") or 0.0)
            resume_reason = (
                f"AUTO-RESUME por checkpoints en Drive "
                f"({completed} completos, {resumable} reanudables, ~{progress:.1f}%)"
            )
            mydrive_resumed = True
        elif list_madrl_v3_output_runs(base_output_parent):
            stub_names = [
                str(s.get("run_name") or "")
                for s in (audit.get("summaries") or [])
                if s.get("stub_only")
            ]
            if stub_names:
                raise RuntimeError(
                    "Drive tiene runs STUB (sin checkpoints .pt): "
                    f"{', '.join(stub_names)}. "
                    "Usa 2.1c o RESUME_OUTPUT_ROOT con el run correcto."
                )
            output_root = base_output_parent / run_label
            resume_reason = "NUEVO run (carpetas previas sin checkpoints)"
            created_new_run = True
        else:
            output_root = base_output_parent / run_label
            resume_reason = "NUEVO run (no habia runs previos en Drive)"
            created_new_run = True
    else:
        output_root = base_output_parent / run_label
        resume_reason = "NUEVO run (AUTO_RESUME_LATEST=False)"
        created_new_run = True

    selected = None
    if not created_new_run:
        for summary in audit.get("summaries") or []:
            if str(summary.get("output_root")) == str(output_root):
                selected = summary
                break
        if selected is None and isinstance(audit.get("best"), Mapping):
            if str(audit["best"].get("output_root")) == str(output_root):
                selected = audit["best"]
        if selected is None:
            selected = summarize_madrl_output_run(
                output_root,
                target_episodes=target_episodes,
                episode_time_steps=episode_time_steps,
                happo_rollout_threads=happo_rollout_threads,
            )

    if print_audit:
        print_madrl_drive_runs_audit(audit, selected=selected)

    output_root.mkdir(parents=True, exist_ok=True)
    if repo_path is not None:
        sync_output_root_pointer_files(repo_path, output_root, gdrive_root=gdrive_root)

    return {
        "output_root": str(output_root),
        "resume_output_root": None if created_new_run else str(output_root),
        "resume_reason": resume_reason,
        "created_new_run": created_new_run,
        "audit": audit,
        "selected_summary": selected,
        "run_ready": run_ready,
        "mydrive_resumed": mydrive_resumed,
    }


def notebook_jobs_resume_preview(
    output_root: Path,
    *,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
    label: str = "",
    show_footer_hint: bool = True,
    require_canonical_plan: bool = False,
) -> Dict[str, Any]:
    """Single notebook entry point for cells 2.1b and 7.1 (no duplicated loop)."""
    if label:
        print(f"\n[{label}] Preview skip/resume (artefactos en Drive, fuente unica):")
    report = build_jobs_resume_report(
        Path(output_root),
        target_episodes=target_episodes,
        episode_time_steps=episode_time_steps,
        happo_rollout_threads=happo_rollout_threads,
    )
    print_jobs_resume_report(report, show_footer_hint=show_footer_hint)
    if require_canonical_plan:
        assert_canonical_colab_skip_plan(report, output_root=Path(output_root))
    return report


def _detect_usable_vcpus() -> int:
    try:
        sched_getaffinity = getattr(os, "sched_getaffinity", None)
        if sched_getaffinity is not None:
            return max(1, len(sched_getaffinity(0)))
    except Exception:
        pass
    return max(1, int(os.cpu_count() or 12))


def _alloc_phase1_torch_rollout(
    usable_vcpus: int,
    *,
    max_rollout: int = 16,
) -> Tuple[int, int]:
    """Mirror notebook 6.1: maximize HAPPO rollout threads within vCPU budget.

    Same historical 3+3 vCPU budget as :func:`recommend_happo_rollout_threads` (kept unchanged).
    """
    vcpus = max(1, int(usable_vcpus))
    best = (1, 1)
    for torch_t in (1, 2):
        for rollout in range(1, max(1, int(max_rollout)) + 1):
            if 3 * (torch_t + rollout) + 3 * torch_t <= vcpus:
                best = (torch_t, rollout)
    return best


def _detect_vram_gib() -> float:
    try:
        import subprocess

        mib = int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            .strip()
            .splitlines()[0]
        )
        return mib / 1024.0
    except Exception:
        return 80.0


def colab_training_globals_defaults(
    repo: Path,
    output_root: Path,
    *,
    python_executable: str,
    schema_path: Path,
    n_episodes: int = 50,
    episode_steps: int = 8760,
    seed: int = 0,
) -> Dict[str, Any]:
    """Official two_phase_happo notebook globals (cell 6.1) for cell 7.2 bootstrap.

    ``schema_path`` is required (SPEC-016 D-V6-117: no default schema)."""
    repo = Path(repo)
    output_root = Path(output_root)
    usable_vcpus = _detect_usable_vcpus()
    p1_torch, happo_rollout = _alloc_phase1_torch_rollout(usable_vcpus)
    vram_gib = _detect_vram_gib()
    p2_torch = max(1, usable_vcpus // 6)
    six_job_cuda_frac = 0.14 if vram_gib <= 85 else 0.15
    try:
        import psutil

        ram_gib = psutil.virtual_memory().total / 1024**3
    except Exception:
        ram_gib = 177.0
    ram_budget_jobs = max(6, int((ram_gib * 0.90) // 18))
    phase1_vram = 3 * six_job_cuda_frac * vram_gib
    extra_p2 = max(
        0,
        int((0.92 * vram_gib - phase1_vram) // max(six_job_cuda_frac * vram_gib, 1e-6)),
    )
    vram_budget_jobs = 6 + extra_p2
    cap_auto = min(12, ram_budget_jobs, vram_budget_jobs)
    max_concurrent = cap_auto if (usable_vcpus > 12 and cap_auto > 6) else 0
    launcher = repo / "CityLearn" / "scripts" / "colab_a100_official_launcher.py"
    return {
        "REPO": str(repo),
        "OUTPUT_ROOT": str(output_root),
        "RESUME_OUTPUT_ROOT": str(output_root),
        "PYTHON": python_executable,
        "PROJECT_PYTHON": python_executable,
        "SCHEMA_PATH": str(schema_path),
        "LAUNCHER": str(launcher),
        "MONITOR": str(repo / "CityLearn/scripts/colab_a100_live_monitor.py"),
        "PROTOCOL_GUARD": str(repo / "CityLearn/scripts/colab_protocol_guard.py"),
        "QUICK_TEST": False,
        "N_EPISODES": int(n_episodes),
        "EPISODES": int(n_episodes),
        "EPISODE_STEPS": int(episode_steps),
        "NUM_ENV_STEPS": int(n_episodes) * int(episode_steps),
        "SEED": int(seed),
        "USABLE_VCPUS": usable_vcpus,
        "TWO_PHASE_P1_TORCH": p1_torch,
        "HAPPO_ROLLOUT_THREADS": happo_rollout,
        "HAPPO_GPU_ROLLOUT_REF": 8,
        "TWO_PHASE_P2_TORCH": p2_torch,
        "TORCH_THREADS": p2_torch,
        "MAX_CONCURRENT_JOBS": max_concurrent,
        "LIVE_PROGRESS_INT": 300,
        "LIVE_HEARTBEAT_SEC": 120,
        "EST_MIN_PER_EPISODE": 12,
        "EST_MIN_BY_ALGO": {"happo": 11, "matd3": 12, "maac": 8},
        "SIX_JOB_CUDA_FRAC": six_job_cuda_frac,
        "SIX_JOB_MATD3_BUF": 4096,
        "SIX_JOB_MATD3_BATCH": 256,
        "SIX_JOB_MATD3_HIDDEN": 256,
        "SIX_JOB_MAAC_BUF": 450_000,
        "SIX_JOB_MAAC_BATCH": 768,
        "SIX_JOB_MAAC_HIDDEN": 768,
        "SIX_JOB_MAAC_UPDATES": 12,
        "MONITOR_INTERVAL": 120,
        "AUTO_DISCONNECT_COLAB": False,
        "AUTO_RUN_POST_TRAINING": True,
        "POST_TRAINING_INCLUDE_SECTION_8": True,
        "POST_TRAINING_INCLUDE_SECTION_9": True,
        "LOG_TAIL": 4,
        "ARTIFACT_PROFILE": "efficient",
        "TRACE_INTERVAL": 8760,
        "TRACE_DETAIL": "compact",
        "GPU_PROFILE": "aws",
        "CUDA_MEMORY_FRACTION": 0.92,
        "SCENARIOS": ["E1", "E2", "E3"],
        "ALGORITHMS": ["happo", "matd3", "maac"],
        "EXECUTION_MODE": "two_phase_happo",
        "DYNAMIC_BACKFILL": True,
        "LIVE_PROGRESS_STALE_SEC": 600,
        "_created_new_run": False,
        "_MYDRIVE_RESUMED": True,
    }


def colab_official_launcher_argv(cfg: Mapping[str, Any]) -> List[str]:
    """Build launcher argv from :func:`colab_training_globals_defaults` (notebook 7.0)."""
    python = str(cfg["PYTHON"])
    launcher = str(cfg["LAUNCHER"])
    base: List[str] = [
        python,
        "-B",
        launcher,
        "--scenario",
        "ALL",
        "--seed",
        str(cfg.get("SEED", 0)),
        "--episode-time-steps",
        str(cfg.get("EPISODE_STEPS", 8760)),
        "--episodes",
        str(cfg.get("EPISODES", 50)),
        "--schema-path",
        str(cfg["SCHEMA_PATH"]),
        "--output-root",
        str(cfg["OUTPUT_ROOT"]),
        "--torch-threads",
        str(cfg.get("TORCH_THREADS", 2)),
        "--live-progress-interval",
        str(cfg.get("LIVE_PROGRESS_INT", 300)),
        "--live-heartbeat-seconds",
        str(cfg.get("LIVE_HEARTBEAT_SEC", 120)),
        "--artifact-profile",
        str(cfg.get("ARTIFACT_PROFILE", "efficient")),
        "--trace-record-interval",
        str(cfg.get("TRACE_INTERVAL", 8760)),
        "--trace-detail",
        str(cfg.get("TRACE_DETAIL", "compact")),
        "--gpu-profile",
        str(cfg.get("GPU_PROFILE", "aws")),
        "--cuda-memory-fraction",
        str(cfg.get("CUDA_MEMORY_FRACTION", 0.92)),
        "--require-a100",
        "--smoke-imports",
        "--oom-retry",
        "--no-live-monitor",
        "--happo-hidden-size",
        "512",
        "--happo-n-rollout-threads",
        str(cfg.get("HAPPO_ROLLOUT_THREADS", 2)),
        "--happo-num-mini-batch",
        "0",
        "--happo-gpu-rollout-ref",
        str(cfg.get("HAPPO_GPU_ROLLOUT_REF", 8)),
        "--happo-ppo-epoch",
        "10",
        "--happo-critic-epoch",
        "10",
        "--matd3-batch-size",
        str(cfg.get("SIX_JOB_MATD3_BATCH", 256)),
        "--matd3-buffer-size",
        str(cfg.get("SIX_JOB_MATD3_BUF", 4096)),
        "--matd3-hidden-size",
        str(cfg.get("SIX_JOB_MATD3_HIDDEN", 256)),
        "--matd3-train-interval",
        "100",
        "--maac-batch-size",
        str(cfg.get("SIX_JOB_MAAC_BATCH", 768)),
        "--maac-buffer-length",
        str(cfg.get("SIX_JOB_MAAC_BUF", 450_000)),
        "--maac-hidden-size",
        str(cfg.get("SIX_JOB_MAAC_HIDDEN", 768)),
        "--maac-steps-per-update",
        "50",
        "--maac-num-updates",
        str(cfg.get("SIX_JOB_MAAC_UPDATES", 12)),
        "--execution-mode",
        "two_phase_happo",
        "--two-phase-torch-threads",
        str(cfg.get("TORCH_THREADS", 2)),
        "--two-phase-p1-torch-threads",
        str(cfg.get("TWO_PHASE_P1_TORCH", 1)),
        "--two-phase-p2-torch-threads",
        str(cfg.get("TWO_PHASE_P2_TORCH", 2)),
        "--six-job-cuda-fraction",
        str(cfg.get("SIX_JOB_CUDA_FRAC", 0.15)),
    ]
    max_concurrent = int(cfg.get("MAX_CONCURRENT_JOBS") or 0)
    if max_concurrent > 0:
        base.extend(["--max-concurrent-jobs", str(max_concurrent)])
    return base


def bootstrap_colab_notebook_cell_72(
    repo: Optional[Path] = None,
    *,
    python_executable: Optional[str] = None,
    require_canonical_plan: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Self-contained bootstrap for notebook cell 7.2 (git pull → run ONLY 7.2).

    Discovers Drive workspace + OUTPUT_ROOT, prints skip/resume plan, and returns
    notebook globals plus launcher argv. Requires Colab with Drive already mounted
    (celda 1.5 si el runtime se reinicio). The schema is the train split of the configured dataset
    (configs/experiments/iquitos.yaml dataset_root, SPEC-016 D-V6-117: no default schema).
    """
    import sys

    if not _in_google_colab():
        raise RuntimeError("bootstrap_colab_notebook_cell_72 solo aplica en Google Colab.")

    repo = Path(repo or "/content/MADRLCitytleranflexresdr")
    if not (repo / "CityLearn").is_dir():
        raise RuntimeError(
            f"REPO invalido: {repo}. Ejecuta git pull en /content/MADRLCitytleranflexresdr."
        )

    mount_point = Path("/content/drive")
    if not (mount_point / "MyDrive").is_dir():
        raise RuntimeError(
            "Google Drive no montado. Ejecuta SOLO celda 1.5 (mount Drive), luego 7.2."
        )

    python_executable = python_executable or sys.executable
    gdrive_root = discover_colab_gdrive_workspace(
        mount_point,
        repo=repo,
        audit_runs=False,
    )
    if gdrive_root is None:
        gdrive_root = mount_point / "MyDrive" / "MADRLCitytleranflexresdr"
        gdrive_root.mkdir(parents=True, exist_ok=True)

    usable_vcpus = _detect_usable_vcpus()
    _, happo_rollout = _alloc_phase1_torch_rollout(usable_vcpus)
    preferred_run = preferred_canonical_run_name(repo)
    output_root = resolve_colab_mydrive_resume_root(
        gdrive_root,
        repo=repo,
        preferred_run_name=preferred_run,
        happo_rollout_threads=happo_rollout,
        require_canonical_plan=require_canonical_plan,
    )
    if output_root is None:
        output_root = resolve_canonical_output_root_from_drive(
            gdrive_root,
            repo=repo,
            happo_rollout_threads=happo_rollout,
        )
    if output_root is None:
        raise RuntimeError(
            "No se encontro run MADRL restaurable en Drive. "
            f"Esperado: {preferred_run} bajo {gdrive_root}/outputs. "
            "Si el runtime es nuevo, ejecuta 1.5 -> 2.1 una vez."
        )

    sync_output_root_pointer_files(repo, output_root, gdrive_root=gdrive_root)
    import yaml
    dataset_root = (yaml.safe_load((Path(repo) / "configs/experiments/iquitos.yaml").read_text(encoding="utf-8"))
                    or {}).get("dataset_root")
    if not dataset_root:
        raise RuntimeError("configs/experiments/iquitos.yaml names no dataset_root: there is no default schema")
    globals_map = colab_training_globals_defaults(
        repo,
        output_root,
        python_executable=python_executable,
        schema_path=Path(repo) / dataset_root / "splits/train_2023/schema.json",
    )
    globals_map["GDRIVE_ROOT"] = str(gdrive_root)

    report = build_jobs_resume_report(
        output_root,
        target_episodes=int(globals_map["N_EPISODES"]),
        episode_time_steps=int(globals_map["EPISODE_STEPS"]),
        happo_rollout_threads=int(globals_map["HAPPO_ROLLOUT_THREADS"]),
        seed=int(globals_map["SEED"]),
    )
    if verbose:
        print("\n[7.2 bootstrap] Auto-discovered OUTPUT_ROOT (sin celdas 2.1/7.1):")
        print(f"  REPO         : {repo}")
        print(f"  GDRIVE_ROOT  : {gdrive_root}")
        print(f"  OUTPUT_ROOT  : {output_root}")
        print(
            f"  Plan         : {report.get('completed', 0)} SKIP + "
            f"{report.get('resumable', 0)} activos "
            f"(HAPPO salvage en paralelo si VRAM alcanza; CITYLEARN_HAPPO_SALVAGE_SERIAL=1 fuerza serial)"
        )
        print_jobs_resume_report(report, show_footer_hint=False)
        if require_canonical_plan:
            assert_canonical_colab_skip_plan(report, output_root=output_root)

    launcher_argv = colab_official_launcher_argv(globals_map)
    return {
        "repo": str(repo),
        "gdrive_root": str(gdrive_root),
        "output_root": str(output_root),
        "globals": globals_map,
        "resume_report": report,
        "launcher_argv": launcher_argv,
        "happo_rollout_threads": int(globals_map["HAPPO_ROLLOUT_THREADS"]),
    }


def plan_madrl_duplicate_run_cleanup(
    parent: Path,
    *,
    active_output_root: Optional[Path] = None,
    target_episodes: int = 50,
    episode_time_steps: int = 8760,
    happo_rollout_threads: Optional[int] = None,
) -> Dict[str, Any]:
    """Runs to keep/delete using the same artifact score as cell 2.1 (cell 2.1c)."""
    parent = Path(parent)
    active = Path(active_output_root).resolve() if active_output_root else None
    audit = audit_madrl_drive_output_runs(
        parent,
        target_episodes=target_episodes,
        episode_time_steps=episode_time_steps,
        happo_rollout_threads=happo_rollout_threads,
    )
    summaries = list(audit.get("summaries") or [])
    if not summaries:
        return {"keep": [], "delete": [], "audit": audit}

    ranked = sorted(
        summaries,
        key=lambda s: (float(s.get("score") or 0.0), str(s.get("run_name") or "")),
        reverse=True,
    )
    keep: set = set()
    if ranked:
        keep.add(str(ranked[0]["output_root"]))
    if active is not None:
        keep.add(str(active))

    delete = [
        str(s["output_root"])
        for s in summaries
        if str(s["output_root"]) not in keep
    ]
    return {
        "keep": sorted(keep),
        "delete": delete,
        "audit": audit,
        "summaries": summaries,
    }


def write_job_resume_manifest(output_dir: Path, plan: Mapping[str, Any]) -> Path:
    output_dir = Path(output_dir)
    data_dir = output_dir / DATA_DIR_NAME
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "job_resume_state.json"
    payload = dict(plan)
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _episode_summaries(timeseries_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[int, List[Mapping[str, Any]]] = {}

    for row in timeseries_rows:
        episode = row.get("episode")

        if episode is None:
            continue

        grouped.setdefault(int(episode), []).append(row)

    summaries = []

    for episode, rows in sorted(grouped.items()):
        reward_sums = [_as_float(row.get("reward_sum")) for row in rows]
        reward_means = [_as_float(row.get("reward_mean")) for row in rows]
        reward_sums = [value for value in reward_sums if value is not None]
        reward_means = [value for value in reward_means if value is not None]
        summaries.append({
            "episode": episode,
            "steps": len(rows),
            "reward_sum_total": None if not reward_sums else float(np.sum(reward_sums)),
            "reward_mean_average": None if not reward_means else float(np.mean(reward_means)),
            "first_global_step": rows[0].get("global_step"),
            "last_global_step": rows[-1].get("global_step"),
            "last_episode_step": rows[-1].get("episode_step"),
            "last_time_step": rows[-1].get("time_step"),
            "last_all_done": rows[-1].get("all_done"),
        })

    return summaries


def _sum_trace_columns(trace_rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> Dict[str, float]:
    totals = {column: 0.0 for column in columns}

    for row in trace_rows:
        for column in columns:
            value = _as_float(row.get(column))

            if value is not None:
                totals[column] += value

    return {column: float(value) for column, value in totals.items()}


def _trace_sampling_payload(adapter) -> Dict[str, Any]:
    interval = getattr(adapter, "trace_record_interval", None) if adapter is not None else None
    detail = getattr(adapter, "trace_detail", None) if adapter is not None else None
    interval_int = _as_int(interval)
    sampled = bool(interval_int is not None and interval_int > 1)

    return {
        "trace_record_interval": interval_int,
        "trace_detail": detail,
        "trace_is_sampled": sampled,
        "trace_weighting_note": (
            "Trace-derived totals are sampled diagnostics, not full-run energy totals."
            if sampled
            else "Trace-derived totals use every recorded environment step."
        ),
    }


def _artifact_consistency_audit(
    *,
    report: Mapping[str, Any],
    timeseries_rows: Sequence[Mapping[str, Any]],
    trace_rows: Sequence[Mapping[str, Any]],
    episode_summaries: Sequence[Mapping[str, Any]],
    expected_episode_time_steps: Optional[int],
    expected_episodes: Optional[int],
) -> Dict[str, Any]:
    report_source = dict(report.get("report_source", {}) or {})
    all_values = dict(report.get("all_values", {}) or {})
    completed_episode_rows = [
        row for row in timeseries_rows
        if bool(row.get("all_done"))
    ]
    last_row = dict(timeseries_rows[-1]) if timeseries_rows else {}
    expected_row_options: List[int] = []

    if expected_episode_time_steps and expected_episodes:
        expected_row_options = sorted({
            int(expected_episode_time_steps) * int(expected_episodes),
            max(int(expected_episode_time_steps) - 1, 1) * int(expected_episodes),
        })

    expected_rows = max(expected_row_options) if expected_row_options else None
    trace_totals = _sum_trace_columns(
        trace_rows,
        [
            "pv_generation_kwh",
            "pv_export_kwh",
            "ev_charge_kwh",
            "ev_v2g_export_kwh",
            "grid_import_kwh",
            "grid_export_kwh",
        ],
    )
    warnings: List[Dict[str, Any]] = list(report.get("report_warnings", []) or [])

    if expected_row_options and len(timeseries_rows) not in expected_row_options:
        warnings.append({
            "severity": "warning",
            "code": "unexpected_timeseries_rows",
            "message": (
                f"Recorded {len(timeseries_rows)} timeseries rows; "
                f"expected one of {expected_row_options}."
            ),
        })

    if expected_episodes is not None and len(completed_episode_rows) < int(expected_episodes):
        warnings.append({
            "severity": "warning",
            "code": "incomplete_completed_episode_count",
            "message": f"Recorded {len(completed_episode_rows)} completed episodes; expected {expected_episodes}.",
        })

    if timeseries_rows and last_row.get("all_done") is not True and report_source.get("type") != "last_completed_episode_snapshot":
        warnings.append({
            "severity": "warning",
            "code": "last_row_not_done_without_snapshot",
            "message": "The last recorded row is not all_done and no completed snapshot was used for KPI reporting.",
        })

    if _as_float(all_values.get("pv_generation_total")) == 0.0 and trace_totals["pv_generation_kwh"] > 0.0:
        warnings.append({
            "severity": "warning",
            "code": "pv_report_zero_but_trace_positive",
            "message": "PV generation is positive in the training trace but zero in the objective report.",
        })

    if _as_float(all_values.get("ev_departure_count")) == 0.0 and (
        trace_totals["ev_charge_kwh"] > 0.0 or trace_totals["ev_v2g_export_kwh"] > 0.0
    ):
        warnings.append({
            "severity": "warning",
            "code": "ev_report_zero_but_trace_active",
            "message": "EV activity is present in the training trace but the objective report has zero departures.",
        })

    status = "ok"
    if any(item.get("severity") == "warning" for item in warnings):
        status = "warning"

    return {
        "status": status,
        "warnings": warnings,
        "report_source": report_source,
        "expected_episode_time_steps": expected_episode_time_steps,
        "expected_episodes": expected_episodes,
        "expected_timeseries_rows": expected_rows,
        "expected_timeseries_row_options": expected_row_options,
        "timeseries_rows": len(timeseries_rows),
        "trace_rows": len(trace_rows),
        "completed_episode_count_from_timeseries": len(completed_episode_rows),
        "episode_summaries": list(episode_summaries),
        "last_timeseries_row": last_row,
        "training_trace_totals": trace_totals,
        "objective_report_values": {
            "pv_generation_total": all_values.get("pv_generation_total"),
            "pv_export_total": all_values.get("pv_export_total"),
            "ev_charge_total": all_values.get("ev_charge_total"),
            "ev_departure_count": all_values.get("ev_departure_count"),
            "ev_departure_success_rate": all_values.get("ev_departure_success_rate"),
            "grid_import_control": all_values.get("grid_import_control"),
            "grid_import_baseline": all_values.get("grid_import_baseline"),
            "electricity_cost": all_values.get("electricity_cost"),
            "carbon_emissions": all_values.get("carbon_emissions"),
            "ramping_average": all_values.get("ramping_average"),
        },
    }


def _objective_kpi_rows(report: Mapping[str, Any]) -> List[Dict[str, Any]]:
    axes = report.get("objective_axis_kpis", {})
    rows: List[Dict[str, Any]] = []

    if not isinstance(axes, Mapping):
        return rows

    for axis_code, axis in sorted(axes.items()):
        if not isinstance(axis, Mapping):
            continue

        kpis = axis.get("kpis", {})

        if not isinstance(kpis, Mapping):
            continue

        for kpi_name, payload in sorted(kpis.items()):
            payload = payload if isinstance(payload, Mapping) else {}
            trace = payload.get("trace", {})
            trace = trace if isinstance(trace, Mapping) else {}
            comparison = payload.get("comparison", {})
            comparison = comparison if isinstance(comparison, Mapping) else {}
            rows.append({
                "axis": axis_code,
                "axis_name": axis.get("name", axis_code),
                "kpi": kpi_name,
                "value": payload.get("value"),
                "source": trace.get("source"),
                "lower_is_better": trace.get("lower_is_better"),
                "baseline": comparison.get("baseline"),
                "delta_vs_baseline": comparison.get("delta_vs_baseline"),
                "improved_vs_baseline": comparison.get("improved_vs_baseline"),
                "available": comparison.get("available"),
            })

    return rows


def _axis_comparison_rows(report: Mapping[str, Any]) -> List[Dict[str, Any]]:
    axes = report.get("objective_axis_kpis", {})
    rows: List[Dict[str, Any]] = []

    if not isinstance(axes, Mapping):
        return rows

    for axis_code, axis in sorted(axes.items()):
        if not isinstance(axis, Mapping):
            continue

        comparison = axis.get("baseline_comparison", {})
        comparison = comparison if isinstance(comparison, Mapping) else {}
        rows.append({
            "axis": axis_code,
            "axis_name": axis.get("name", axis_code),
            "comparable_kpis": comparison.get("comparable_kpis"),
            "improved_kpis": comparison.get("improved_kpis"),
            "not_improved_kpis": comparison.get("not_improved_kpis"),
        })

    return rows


def _core_kpi_rows(report: Mapping[str, Any]) -> List[Dict[str, Any]]:
    axis_kpis = report.get("axis_kpis", {})

    if not isinstance(axis_kpis, Mapping):
        return []

    core_names = [
        "peak_average",
        "ramping_average",
        "one_minus_load_factor_average",
        "pv_self_consumption_ratio",
        "battery_throughput_total",
        "ev_charge_total",
        "ev_v2g_export_total",
        "carbon_emissions",
        "carbon_emissions_control",
        "carbon_emissions_delta",
        "electricity_cost",
        "electricity_cost_control",
        "electricity_cost_delta",
        "price_signal_deviation",
    ]
    rows = []

    for name in core_names:
        if name in axis_kpis:
            rows.append({"kpi": name, "value": axis_kpis.get(name)})

    return rows


def _numeric_column(rows: Sequence[Mapping[str, Any]], key: str) -> List[float]:
    values: List[float] = []

    for row in rows:
        value = _as_float(row.get(key))
        values.append(np.nan if value is None else value)

    return values


def _valid_pairs(rows: Sequence[Mapping[str, Any]], x_key: str, y_key: str) -> List[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []

    for row in rows:
        x_value = _as_float(row.get(x_key))
        y_value = _as_float(row.get(y_key))

        if x_value is not None and y_value is not None:
            points.append((x_value, y_value))

    return points


def _rolling_mean(values: Sequence[float], window: int) -> List[float]:
    output: List[float] = []

    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        chunk = [value for value in values[start: idx + 1] if np.isfinite(value)]
        output.append(float(np.mean(chunk)) if chunk else np.nan)

    return output


def _training_efficiency_rows(timeseries_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[int, List[Mapping[str, Any]]] = {}

    for row in timeseries_rows:
        episode = row.get("episode")

        if episode is None:
            continue

        grouped.setdefault(int(episode), []).append(row)

    output: List[Dict[str, Any]] = []

    for episode, rows in sorted(grouped.items()):
        reward = [_as_float(row.get("reward_sum")) for row in rows]
        net_energy = [_as_float(row.get("district_net_electricity_consumption")) for row in rows]
        cost = [_as_float(row.get("district_net_electricity_consumption_cost")) for row in rows]
        emissions = [_as_float(row.get("district_net_electricity_consumption_emission")) for row in rows]
        reward = [value for value in reward if value is not None]
        net_energy = [value for value in net_energy if value is not None]
        cost = [value for value in cost if value is not None]
        emissions = [value for value in emissions if value is not None]
        reward_total = float(np.sum(reward)) if reward else None
        energy_import_total = float(np.sum([max(value, 0.0) for value in net_energy])) if net_energy else None
        abs_energy_total = float(np.sum(np.abs(net_energy))) if net_energy else None
        cost_total = float(np.sum(cost)) if cost else None
        emission_total = float(np.sum(emissions)) if emissions else None
        output.append({
            "episode": episode,
            "steps": len(rows),
            "return_total": reward_total,
            "grid_import_total": energy_import_total,
            "absolute_net_energy_total": abs_energy_total,
            "electricity_cost_total": cost_total,
            "carbon_emissions_total": emission_total,
            "return_per_grid_import": _safe_ratio(reward_total, energy_import_total),
            "return_per_cost": _safe_ratio(reward_total, cost_total),
            "return_per_kgco2": _safe_ratio(reward_total, emission_total),
        })

    return output


def _grouped_trace_columns(
    trace_rows: Sequence[Mapping[str, Any]],
    group_key: str,
    columns: Sequence[str],
    *,
    first_keys: Sequence[str] = (),
) -> Dict[Any, Dict[str, Any]]:
    """One streaming pass over the trace, grouped by ``group_key`` (SPEC-015 D-M3-20).

    Each group keeps its row count, the values of ``first_keys`` in its first row and, per column,
    the non-missing values as float64 (array('d'), 8 bytes a value) instead of the rows themselves:
    numpy reduces them exactly as it reduced the lists of the in-memory rows.
    """
    from array import array

    grouped: Dict[Any, Dict[str, Any]] = {}
    for row in trace_rows:
        key = row.get(group_key)

        if key is None:
            continue

        key = int(key) if group_key == "episode" else str(key)
        group = grouped.get(key)
        if group is None:
            group = {"count": 0, "first": {name: row.get(name) for name in first_keys},
                     "values": {column: array("d") for column in columns}}
            grouped[key] = group
        group["count"] += 1
        for column in columns:
            value = _as_float(row.get(column))

            if value is not None:
                group["values"][column].append(value)

    return grouped


def _exploration_rows(trace_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped = _grouped_trace_columns(trace_rows, "episode", ("action_l2", "action_mean", "reward"))

    output: List[Dict[str, Any]] = []

    for episode, group in sorted(grouped.items()):
        action_l2 = group["values"]["action_l2"]
        action_mean = group["values"]["action_mean"]
        reward = group["values"]["reward"]
        output.append({
            "episode": episode,
            "agent_steps": group["count"],
            "action_l2_mean": None if not action_l2 else float(np.mean(action_l2)),
            "action_l2_std": None if not action_l2 else float(np.std(action_l2)),
            "action_mean_average": None if not action_mean else float(np.mean(action_mean)),
            "action_abs_mean_average": None if not action_mean else float(np.mean(np.abs(action_mean))),
            "agent_reward_mean": None if not reward else float(np.mean(reward)),
            "agent_reward_total": None if not reward else float(np.sum(reward)),
        })

    return output


def _agent_reward_rows(trace_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped = _grouped_trace_columns(trace_rows, "agent", ("reward", "action_l2"))

    output: List[Dict[str, Any]] = []

    for agent, group in sorted(grouped.items()):
        rewards = group["values"]["reward"]
        action_l2 = group["values"]["action_l2"]
        output.append({
            "agent": agent,
            "agent_steps": group["count"],
            "reward_total": None if not rewards else float(np.sum(rewards)),
            "reward_mean": None if not rewards else float(np.mean(rewards)),
            "reward_min": None if not rewards else float(np.min(rewards)),
            "reward_max": None if not rewards else float(np.max(rewards)),
            "action_l2_mean": None if not action_l2 else float(np.mean(action_l2)),
        })

    return output


BUILDING_DETAIL_KPI_COLUMNS: Mapping[str, str] = {
    "building_energy_grid_total_import_control_kwh": "grid_import_control_kwh",
    "building_energy_grid_total_import_baseline_kwh": "grid_import_baseline_kwh",
    "building_energy_grid_total_import_delta_kwh": "grid_import_delta_kwh",
    "building_energy_grid_daily_average_import_control_kwh": "grid_import_daily_average_control_kwh",
    "building_energy_grid_daily_average_import_baseline_kwh": "grid_import_daily_average_baseline_kwh",
    "building_energy_grid_daily_average_import_delta_kwh": "grid_import_daily_average_delta_kwh",
    "building_energy_grid_total_export_control_kwh": "grid_export_control_kwh",
    "building_energy_grid_total_export_baseline_kwh": "grid_export_baseline_kwh",
    "building_energy_grid_total_export_delta_kwh": "grid_export_delta_kwh",
    "building_energy_grid_daily_average_export_control_kwh": "grid_export_daily_average_control_kwh",
    "building_energy_grid_daily_average_export_baseline_kwh": "grid_export_daily_average_baseline_kwh",
    "building_energy_grid_daily_average_export_delta_kwh": "grid_export_daily_average_delta_kwh",
    "building_energy_grid_total_net_exchange_control_kwh": "net_exchange_control_kwh",
    "building_energy_grid_total_net_exchange_baseline_kwh": "net_exchange_baseline_kwh",
    "building_energy_grid_total_net_exchange_delta_kwh": "net_exchange_delta_kwh",
    "building_energy_grid_ratio_to_baseline_import_total_ratio": "grid_import_ratio_to_baseline",
    "building_energy_grid_ratio_to_baseline_export_total_ratio": "grid_export_ratio_to_baseline",
    "building_energy_grid_ratio_to_baseline_net_exchange_total_ratio": "net_exchange_ratio_to_baseline",
    "building_cost_total_control_eur": "electricity_cost_control_eur",
    "building_cost_total_baseline_eur": "electricity_cost_baseline_eur",
    "building_cost_total_delta_eur": "electricity_cost_delta_eur",
    "building_cost_ratio_to_baseline_total_ratio": "electricity_cost_ratio_to_baseline",
    "building_emissions_total_control_kgco2": "carbon_emissions_control_kgco2",
    "building_emissions_total_baseline_kgco2": "carbon_emissions_baseline_kgco2",
    "building_emissions_total_delta_kgco2": "carbon_emissions_delta_kgco2",
    "building_emissions_ratio_to_baseline_total_ratio": "carbon_emissions_ratio_to_baseline",
    "building_solar_self_consumption_total_generation_kwh": "pv_generation_total_kwh",
    "building_solar_self_consumption_total_export_kwh": "pv_export_total_kwh",
    "building_solar_self_consumption_daily_average_generation_kwh": "pv_generation_daily_average_kwh",
    "building_solar_self_consumption_daily_average_export_kwh": "pv_export_daily_average_kwh",
    "building_solar_self_consumption_ratio_self_consumption_ratio": "pv_self_consumption_ratio",
    "building_battery_total_charge_kwh": "battery_charge_total_kwh",
    "building_battery_total_discharge_kwh": "battery_discharge_total_kwh",
    "building_battery_total_throughput_kwh": "battery_throughput_total_kwh",
    "building_battery_health_equivalent_full_cycles_count": "battery_equivalent_full_cycles",
    "building_battery_health_capacity_fade_ratio": "battery_capacity_fade_ratio",
    "building_ev_events_departure_count": "ev_departure_count",
    "building_ev_events_departure_met_count": "ev_departure_met_count",
    "building_ev_events_departure_within_tolerance_count": "ev_departure_within_tolerance_count",
    "building_ev_performance_departure_success_ratio": "ev_departure_success_rate",
    "building_ev_performance_departure_within_tolerance_ratio": "ev_departure_within_tolerance_rate",
    "building_ev_performance_departure_soc_deficit_mean_ratio": "ev_departure_soc_deficit_mean",
    "building_ev_total_charge_kwh": "ev_charge_total_kwh",
    "building_ev_total_v2g_export_kwh": "ev_v2g_export_total_kwh",
    "building_electrical_service_phase_violations_energy_total_kwh": "electrical_service_violation_total_kwh",
    "building_electrical_service_phase_violations_event_count": "electrical_service_violation_time_step_count",
    "building_electrical_service_phase_imbalance_phase_average_ratio": "phase_imbalance_ratio_average",
    "building_equity_benefit_relative_percent": "equity_relative_benefit_percent",
    # Legacy evaluate() names are accepted so tests and older runs can still be summarized.
    "electricity_consumption_control_total_kwh": "grid_import_control_kwh",
    "electricity_consumption_baseline_total_kwh": "grid_import_baseline_kwh",
    "electricity_consumption_delta_total_kwh": "grid_import_delta_kwh",
    "electricity_export_control_total_kwh": "grid_export_control_kwh",
    "electricity_export_baseline_total_kwh": "grid_export_baseline_kwh",
    "electricity_export_delta_total_kwh": "grid_export_delta_kwh",
    "zero_net_energy_control_total_kwh": "net_exchange_control_kwh",
    "zero_net_energy_baseline_total_kwh": "net_exchange_baseline_kwh",
    "zero_net_energy_delta_total_kwh": "net_exchange_delta_kwh",
    "cost_control_total_eur": "electricity_cost_control_eur",
    "cost_baseline_total_eur": "electricity_cost_baseline_eur",
    "cost_delta_total_eur": "electricity_cost_delta_eur",
    "carbon_emissions_control_total_kgco2": "carbon_emissions_control_kgco2",
    "carbon_emissions_baseline_total_kgco2": "carbon_emissions_baseline_kgco2",
    "carbon_emissions_delta_total_kgco2": "carbon_emissions_delta_kgco2",
    "pv_generation_total_kwh": "pv_generation_total_kwh",
    "pv_export_total_kwh": "pv_export_total_kwh",
    "pv_self_consumption_ratio": "pv_self_consumption_ratio",
    "bess_charge_total_kwh": "battery_charge_total_kwh",
    "bess_discharge_total_kwh": "battery_discharge_total_kwh",
    "bess_throughput_total_kwh": "battery_throughput_total_kwh",
    "bess_equivalent_full_cycles": "battery_equivalent_full_cycles",
    "bess_capacity_fade_ratio": "battery_capacity_fade_ratio",
    "ev_charge_total_kwh": "ev_charge_total_kwh",
    "ev_v2g_export_total_kwh": "ev_v2g_export_total_kwh",
}

KEY_OBSERVATION_NAMES = {
    "net_electricity_consumption",
    "solar_generation",
    "electricity_pricing",
    "carbon_intensity",
    "electrical_storage_soc",
    "cooling_storage_soc",
    "heating_storage_soc",
    "dhw_storage_soc",
    "cooling_demand",
    "heating_demand",
    "dhw_demand",
    "non_shiftable_load",
    "outdoor_dry_bulb_temperature",
    "occupant_count",
}


def _sort_agent_key(agent: object) -> Tuple[str, int, str]:
    text = str(agent)
    suffix = text.rsplit("_", 1)[-1]

    try:
        number = int(suffix)
    except ValueError:
        number = 0

    prefix = text[: -len(suffix)] if suffix else text
    return prefix, number, text


def _slug_name(name: object) -> str:
    text = str(name).strip().lower()
    output = "".join(character if character.isalnum() else "_" for character in text)
    output = "_".join(part for part in output.split("_") if part)
    return output or "value"


def _space_bound(space, attribute: str, index: int) -> Optional[float]:
    try:
        values = np.asarray(getattr(space, attribute), dtype=float).reshape(-1)
    except (AttributeError, TypeError, ValueError):
        return None

    if index >= values.size:
        return None

    return _as_float(values[index])


def _dataframe_like_rows(frame) -> List[Dict[str, Any]]:
    if frame is None:
        return []

    if hasattr(frame, "to_dict"):
        try:
            return [dict(row) for row in frame.to_dict(orient="records")]
        except TypeError:
            pass

    if isinstance(frame, Sequence) and not isinstance(frame, (str, bytes)):
        rows = []
        for row in frame:
            if isinstance(row, Mapping):
                rows.append(dict(row))
        return rows

    return []


def _citylearn_kpi_frame_rows(candidate) -> List[Dict[str, Any]]:
    adapter = _resolve_adapter(candidate)
    snapshot_rows = getattr(adapter, "last_completed_kpi_frame_rows", None) if adapter is not None else None

    if snapshot_rows is not None:
        try:
            materialized_rows = list(snapshot_rows)
        except TypeError:
            materialized_rows = None
        if materialized_rows is not None:
            return [dict(row) for row in materialized_rows if isinstance(row, Mapping)]

    objective_env = _resolve_objective_env(candidate)

    if objective_env is None:
        return []

    frame = None

    if hasattr(objective_env, "get_kpi_frame"):
        frame = objective_env.get_kpi_frame()
    elif hasattr(objective_env, "evaluate_v2"):
        frame = objective_env.evaluate_v2()
    elif hasattr(objective_env, "env") and hasattr(objective_env.env, "evaluate_v2"):
        frame = objective_env.env.evaluate_v2()

    return _dataframe_like_rows(frame)


def _core_citylearn_env(candidate):
    objective_env = _resolve_objective_env(candidate)

    if objective_env is None:
        return None

    from citylearn.madrl_kpis import unwrap_citylearn_core_env

    core = getattr(objective_env, "env", objective_env)
    return unwrap_citylearn_core_env(core)


def _building_schema_rows(candidate, adapter=None) -> List[Dict[str, Any]]:
    objective_env = _resolve_objective_env(candidate)
    core_env = _core_citylearn_env(candidate)

    if objective_env is None or core_env is None:
        return []

    agents = list(getattr(adapter, "agents", [])) or list(getattr(objective_env, "possible_agents", []))
    action_names = getattr(core_env, "action_names", []) or []
    observation_names = getattr(core_env, "observation_names", []) or []
    rows: List[Dict[str, Any]] = []

    for agent_index, agent in enumerate(agents):
        for variable_type, all_names, space_getter in [
            ("action", action_names, getattr(objective_env, "action_space", None)),
            ("observation", observation_names, getattr(objective_env, "observation_space", None)),
        ]:
            names = list(all_names[agent_index]) if agent_index < len(all_names) else []

            if not names:
                dim = int(getattr(adapter, f"{variable_type}_dims", {}).get(agent, 0)) if adapter is not None else 0
                names = [f"{variable_type}_{idx}" for idx in range(dim)]

            if callable(space_getter):
                space = space_getter(agent)  # pylint: disable=not-callable
            else:
                space = None

            for variable_index, variable_name in enumerate(names):
                rows.append({
                    "agent": agent,
                    "agent_index": agent_index,
                    "variable_type": variable_type,
                    "variable_index": variable_index,
                    "variable_name": variable_name,
                    "csv_column": f"{variable_type}__{_slug_name(variable_name)}",
                    "space_low": _space_bound(space, "low", variable_index) if space is not None else None,
                    "space_high": _space_bound(space, "high", variable_index) if space is not None else None,
                })

    return rows


_TRACE_AGENT_SUMMARY_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("reward", "team_reward"),
    ("individual_reward", "individual_reward"),
    ("action_l2", "action_l2"),
    ("action_mean", "action_mean"),
    ("observation_l2", "observation_l2"),
    ("observation_mean", "observation_mean"),
    ("grid_import_kwh", "grid_import"),
    ("grid_export_kwh", "grid_export"),
    ("net_electricity_consumption_kwh", "net_electricity_consumption"),
    ("net_electricity_consumption_cost", "electricity_cost"),
    ("net_electricity_consumption_emission", "carbon_emissions"),
)


def _trace_agent_summary_rows(trace_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped = _grouped_trace_columns(trace_rows, "agent", [key for key, _ in _TRACE_AGENT_SUMMARY_COLUMNS],
                                     first_keys=("agent_index",))

    output: List[Dict[str, Any]] = []

    for agent, group in sorted(grouped.items(), key=lambda item: _sort_agent_key(item[0])):
        summary: Dict[str, Any] = {
            "agent": agent,
            "agent_steps": group["count"],
            "agent_index": group["first"].get("agent_index"),
        }

        for source_key, prefix in _TRACE_AGENT_SUMMARY_COLUMNS:
            values = group["values"][source_key]

            if not values:
                continue

            summary[f"{prefix}_mean"] = float(np.mean(values))
            summary[f"{prefix}_min"] = float(np.min(values))
            summary[f"{prefix}_max"] = float(np.max(values))
            summary[f"{prefix}_total"] = float(np.sum(values))

        output.append(summary)

    return output


def _building_kpi_summary_rows(kpi_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    output_by_building: Dict[str, Dict[str, Any]] = {}

    for row in kpi_rows:
        level = str(row.get("level", "")).lower()

        if level != "building":
            continue

        building = str(row.get("name", ""))

        if not building:
            continue

        cost_function = str(row.get("cost_function", ""))
        column = BUILDING_DETAIL_KPI_COLUMNS.get(cost_function)

        if column is None:
            continue

        output_by_building.setdefault(building, {"agent": building})[column] = _as_float(row.get("value"))

    for building, row in output_by_building.items():
        grid_import = _as_float(row.get("grid_import_control_kwh"))
        grid_export = _as_float(row.get("grid_export_control_kwh"))

        if grid_import is not None and grid_export is not None:
            row["grid_import_minus_export_control_kwh"] = grid_import - grid_export

            if grid_import > grid_export + 1.0e-9:
                row["grid_role_control"] = "net_importer"
            elif grid_export > grid_import + 1.0e-9:
                row["grid_role_control"] = "net_exporter"
            else:
                row["grid_role_control"] = "balanced"

    return [
        output_by_building[name]
        for name in sorted(output_by_building, key=_sort_agent_key)
    ]


def _building_behavior_summary_rows(
    *,
    trace_rows: Sequence[Mapping[str, Any]],
    kpi_rows: Sequence[Mapping[str, Any]],
    schema_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    output: Dict[str, Dict[str, Any]] = {}

    for row in _building_kpi_summary_rows(kpi_rows):
        output[str(row["agent"])] = dict(row)

    for row in _trace_agent_summary_rows(trace_rows):
        agent = str(row["agent"])
        target = output.setdefault(agent, {"agent": agent})
        target.update(row)

    for row in schema_rows:
        agent = str(row.get("agent", ""))

        if not agent:
            continue

        target = output.setdefault(agent, {"agent": agent})
        variable_type = str(row.get("variable_type"))
        count_key = f"{variable_type}_dim"
        target[count_key] = int(target.get(count_key, 0)) + 1
        target.setdefault("agent_index", row.get("agent_index"))

    return [
        output[name]
        for name in sorted(output, key=_sort_agent_key)
    ]


def _schema_action_names(schema_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[int, str]]:
    output: Dict[str, Dict[int, str]] = {}

    for row in schema_rows:
        if row.get("variable_type") != "action":
            continue

        agent = str(row.get("agent"))
        index = row.get("variable_index")

        if index is None:
            continue

        output.setdefault(agent, {})[int(index)] = str(row.get("variable_name"))

    return output


def _building_trace_sample_rows(
    trace_rows: Sequence[Mapping[str, Any]],
    schema_rows: Sequence[Mapping[str, Any]],
    *,
    max_rows: int = 120,
) -> List[Dict[str, Any]]:
    if not trace_rows:
        return []

    if len(trace_rows) <= max_rows:
        selected = list(trace_rows)
    else:
        head_count = max_rows // 2
        tail_count = max_rows - head_count
        selected = list(trace_rows[:head_count]) + list(trace_rows[-tail_count:])

    action_names = _schema_action_names(schema_rows)
    rows: List[Dict[str, Any]] = []

    for row in selected:
        agent = str(row.get("agent"))
        output = dict(row)

        for index, action_name in action_names.get(agent, {}).items():
            value = row.get(f"action_{index}")

            if value is None:
                continue

            column = f"action__{_slug_name(action_name)}"
            if column in output:
                column = f"{column}_{index}"
            output[column] = value

        rows.append(output)

    return rows


def _safe_ratio(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    if numerator is None or denominator is None or abs(denominator) < 1e-12:
        return None

    return float(numerator / denominator)


def _save_line_plot(path: Path, rows: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    points = []

    for row in rows:
        step = _as_float(row.get("global_step"))
        reward_sum = _as_float(row.get("reward_sum"))
        reward_mean = _as_float(row.get("reward_mean"))

        if step is not None and (reward_sum is not None or reward_mean is not None):
            points.append((step, reward_sum, reward_mean))

    if not points:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    steps = [item[0] for item in points]
    reward_sums = [np.nan if item[1] is None else item[1] for item in points]
    reward_means = [np.nan if item[2] is None else item[2] for item in points]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(steps, reward_sums, label="reward_sum", linewidth=1.8)
    ax.plot(steps, reward_means, label="reward_mean", linewidth=1.6)
    ax.set_xlabel("global_step")
    ax.set_ylabel("reward")
    ax.set_title("Training reward trace")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"path": str(path), "kind": "line_plot", "name": path.name}


def _save_convergence_plot(path: Path, rows: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    points = _valid_pairs(rows, "global_step", "reward_sum")

    if not points:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    steps = [item[0] for item in points]
    rewards = [item[1] for item in points]
    cumulative_returns = np.cumsum(rewards)
    window = max(2, min(100, int(len(rewards) / 10) or 2))
    rolling_rewards = _rolling_mean(rewards, window)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(steps, rewards, color="#406d96", linewidth=1.1, label="step_reward_sum")
    axes[0].plot(steps, rolling_rewards, color="#c46b40", linewidth=1.8, label=f"rolling_mean_{window}")
    axes[0].set_ylabel("reward")
    axes[0].set_title("MADRL convergence and learning reward")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()
    axes[1].plot(steps, cumulative_returns, color="#3b8c6e", linewidth=1.6, label="cumulative_return")
    axes[1].set_xlabel("global_step")
    axes[1].set_ylabel("return")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"path": str(path), "kind": "convergence_plot", "name": path.name}


def _save_episode_plot(path: Path, episode_summaries: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    rows = [
        row for row in episode_summaries
        if _as_float(row.get("reward_sum_total")) is not None
    ]

    if not rows:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    episodes = [int(row["episode"]) for row in rows]
    reward_totals = [0.0 if (value := _as_float(row.get("reward_sum_total"))) is None else value for row in rows]
    reward_means = [_as_float(row.get("reward_mean_average")) for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(episodes, reward_totals, color="#4d7c8a", label="reward_sum_total")
    if any(value is not None for value in reward_means):
        ax.plot(
            episodes,
            [np.nan if value is None else value for value in reward_means],
            color="#c76d3a",
            marker="o",
            linewidth=1.8,
            label="reward_mean_average",
        )
    ax.set_xlabel("episode")
    ax.set_ylabel("reward")
    ax.set_title("Episode reward summary")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"path": str(path), "kind": "bar_line_plot", "name": path.name}


def _save_learning_efficiency_plot(
    path: Path,
    efficiency_rows: Sequence[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    rows = [row for row in efficiency_rows if _as_float(row.get("return_total")) is not None]

    if not rows:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    episodes = [int(row["episode"]) for row in rows]
    return_total = [_as_float(row.get("return_total")) or 0.0 for row in rows]
    cost_total = [_as_float(row.get("electricity_cost_total")) for row in rows]
    emission_total = [_as_float(row.get("carbon_emissions_total")) for row in rows]
    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    ax1.plot(episodes, return_total, marker="o", linewidth=1.8, color="#406d96", label="return_total")
    ax1.set_xlabel("episode")
    ax1.set_ylabel("return")
    ax1.grid(True, alpha=0.25)
    ax2 = ax1.twinx()
    if any(value is not None for value in cost_total):
        ax2.plot(
            episodes,
            [np.nan if value is None else value for value in cost_total],
            marker="s",
            linewidth=1.4,
            color="#c46b40",
            label="electricity_cost_total",
        )
    if any(value is not None for value in emission_total):
        ax2.plot(
            episodes,
            [np.nan if value is None else value for value in emission_total],
            marker="^",
            linewidth=1.4,
            color="#3b8c6e",
            label="carbon_emissions_total",
        )
    ax2.set_ylabel("cost / kgCO2")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="best")
    ax1.set_title("Learning efficiency by episode")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"path": str(path), "kind": "efficiency_plot", "name": path.name}


def _save_axis_comparison_plot(path: Path, rows: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    filtered = [
        row for row in rows
        if _as_float(row.get("improved_kpis")) is not None
        and _as_float(row.get("not_improved_kpis")) is not None
    ]

    if not filtered:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(row.get("axis")) for row in filtered]
    improved = [_as_float(row.get("improved_kpis")) or 0.0 for row in filtered]
    not_improved = [_as_float(row.get("not_improved_kpis")) or 0.0 for row in filtered]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.18, improved, width=0.36, label="improved_kpis", color="#3b8c6e")
    ax.bar(x + 0.18, not_improved, width=0.36, label="not_improved_kpis", color="#b85c5a")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("KPI count")
    ax.set_title("Baseline comparison by objective axis")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"path": str(path), "kind": "bar_plot", "name": path.name}


def _save_baseline_gain_plot(path: Path, rows: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    filtered = [
        row for row in rows
        if bool(row.get("available")) and _as_float(row.get("delta_vs_baseline")) is not None
    ]

    if not filtered:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    filtered = sorted(filtered, key=lambda row: (str(row.get("axis")), str(row.get("kpi"))))
    labels = [f"{row.get('axis')}:{row.get('kpi')}" for row in filtered]
    values = [_as_float(row.get("delta_vs_baseline")) or 0.0 for row in filtered]
    colors = ["#3b8c6e" if bool(row.get("improved_vs_baseline")) else "#b85c5a" for row in filtered]
    height = max(5.0, min(14.0, 0.3 * len(labels)))
    fig, ax = plt.subplots(figsize=(11, height))
    y = np.arange(len(labels))
    ax.barh(y, values, color=colors)
    ax.axvline(0.0, color="#333333", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("control - baseline")
    ax.set_title("KPI gain/loss versus CityLearn v2 baseline")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"path": str(path), "kind": "baseline_gain_plot", "name": path.name}


def _save_axis_kpi_plot(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    axis_code: str,
) -> Optional[Dict[str, Any]]:
    filtered = [
        row for row in rows
        if str(row.get("axis")) == axis_code and _as_float(row.get("value")) is not None
    ]

    if not filtered:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(row.get("kpi")) for row in filtered]
    values = [_as_float(row.get("value")) or 0.0 for row in filtered]
    colors = [
        "#3b8c6e" if bool(row.get("improved_vs_baseline")) else "#5d6f99"
        for row in filtered
    ]
    height = max(4.5, min(12.0, 0.32 * len(labels)))
    fig, ax = plt.subplots(figsize=(10, height))
    y = np.arange(len(labels))
    ax.barh(y, values, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("value")
    ax.set_title(f"{axis_code} objective KPI profile")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"path": str(path), "kind": "axis_kpi_plot", "name": path.name}


def _save_core_kpi_plot(path: Path, rows: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    filtered = [
        row for row in rows
        if _as_float(row.get("value")) is not None
    ]

    if not filtered:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(row.get("kpi")) for row in filtered]
    values = [_as_float(row.get("value")) or 0.0 for row in filtered]
    height = max(4.0, min(9.0, 0.42 * len(labels)))
    fig, ax = plt.subplots(figsize=(10, height))
    y = np.arange(len(labels))
    ax.barh(y, values, color="#5d6f99")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("value")
    ax.set_title("Core CityLearn v3 objective KPIs")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"path": str(path), "kind": "horizontal_bar_plot", "name": path.name}


def _save_citylearn_v2_timeseries_plot(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not rows:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    steps = _numeric_column(rows, "global_step")
    if not any(np.isfinite(value) for value in steps):
        return None

    series = [
        ("district_net_electricity_consumption", "#406d96", "kWh"),
        ("district_net_electricity_consumption_without_storage", "#8a7a4d", "kWh"),
        ("district_net_electricity_consumption_cost", "#c46b40", "cost"),
        ("district_net_electricity_consumption_emission", "#3b8c6e", "kgCO2"),
        ("electricity_price_mean", "#7d5da6", "price"),
        ("carbon_intensity_mean", "#555555", "kgCO2/kWh"),
    ]
    available = [
        (key, color, ylabel, _numeric_column(rows, key))
        for key, color, ylabel in series
    ]
    available = [
        item for item in available
        if any(np.isfinite(value) for value in item[3])
    ]

    if not available:
        return None

    fig, axes = plt.subplots(len(available), 1, figsize=(11, max(3.0, 2.0 * len(available))), sharex=True)
    if len(available) == 1:
        axes = [axes]

    for ax, (key, color, ylabel, values) in zip(axes, available):
        ax.plot(steps, values, color=color, linewidth=1.1)
        ax.set_ylabel(ylabel)
        ax.set_title(key)
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("global_step")
    fig.suptitle("CityLearn v2 district time-series signals", y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"path": str(path), "kind": "citylearn_v2_timeseries_plot", "name": path.name}


def _save_exploration_plot(
    path: Path,
    trace_rows: Sequence[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    grouped: Dict[int, List[float]] = {}

    for row in trace_rows:
        step = row.get("global_step")
        action_l2 = _as_float(row.get("action_l2"))

        if step is None or action_l2 is None:
            continue

        grouped.setdefault(int(step), []).append(action_l2)

    if not grouped:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    steps = sorted(grouped)
    means = [float(np.mean(grouped[step])) for step in steps]
    stds = [float(np.std(grouped[step])) for step in steps]
    upper = [mean + std for mean, std in zip(means, stds)]
    lower = [mean - std for mean, std in zip(means, stds)]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(steps, means, color="#406d96", linewidth=1.8, label="mean_action_l2")
    ax.fill_between(steps, lower, upper, color="#406d96", alpha=0.18, label="+/- std")
    ax.set_xlabel("global_step")
    ax.set_ylabel("action_l2")
    ax.set_title("Exploration and policy action magnitude")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"path": str(path), "kind": "exploration_plot", "name": path.name}


def _save_agent_reward_plot(
    path: Path,
    agent_rows: Sequence[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    filtered = [row for row in agent_rows if _as_float(row.get("reward_total")) is not None]

    if not filtered:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(row.get("agent")) for row in filtered]
    values = [_as_float(row.get("reward_total")) or 0.0 for row in filtered]
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(labels))
    ax.bar(x, values, color="#5d6f99")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("reward_total")
    ax.set_title("Agent-level reward contribution")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"path": str(path), "kind": "agent_reward_plot", "name": path.name}


def _write_training_figures_and_tables(
    *,
    dirs: Mapping[str, Path],
    report: Mapping[str, Any],
    timeseries_rows: Sequence[Mapping[str, Any]],
    trace_rows: Sequence[Mapping[str, Any]],
    episode_summaries: Sequence[Mapping[str, Any]],
    checkpoints: Sequence[Mapping[str, Any]],
    extra_tables: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
) -> Dict[str, Any]:
    figures_dir = dirs["figures"]
    tables_dir = dirs["tables"]
    figures: List[Dict[str, Any]] = []
    tables: List[Dict[str, Any]] = []

    objective_rows = _objective_kpi_rows(report)
    axis_rows = _axis_comparison_rows(report)
    core_rows = _core_kpi_rows(report)
    efficiency_rows = _training_efficiency_rows(timeseries_rows)
    exploration_rows = _exploration_rows(trace_rows)
    agent_rows = _agent_reward_rows(trace_rows)
    table_specs = [
        ("episode_summary", list(episode_summaries)),
        ("objective_kpis", objective_rows),
        ("axis_baseline_comparison", axis_rows),
        ("core_kpis", core_rows),
        ("training_efficiency", efficiency_rows),
        ("exploration_summary", exploration_rows),
        ("agent_reward_summary", agent_rows),
        ("checkpoint_inventory", list(checkpoints)),
    ]
    table_specs.extend((name, list(rows)) for name, rows in (extra_tables or {}).items())

    for table_name, rows in table_specs:
        csv_path = tables_dir / f"{table_name}.csv"
        md_path = tables_dir / f"{table_name}.md"
        write_csv(csv_path, rows)
        _write_markdown_table(md_path, rows)
        tables.extend([
            {"path": str(csv_path), "kind": "csv_table", "name": csv_path.name, "rows": len(rows)},
            {"path": str(md_path), "kind": "markdown_table", "name": md_path.name, "rows": len(rows)},
        ])

    figure_specs = [
        lambda: _save_line_plot(figures_dir / "reward_timeseries.png", timeseries_rows),
        lambda: _save_convergence_plot(figures_dir / "convergence_returns.png", timeseries_rows),
        lambda: _save_episode_plot(figures_dir / "episode_reward_summary.png", episode_summaries),
        lambda: _save_learning_efficiency_plot(figures_dir / "learning_efficiency.png", efficiency_rows),
        lambda: _save_citylearn_v2_timeseries_plot(figures_dir / "citylearn_v2_district_timeseries.png", timeseries_rows),
        lambda: _save_exploration_plot(figures_dir / "exploration_action_l2.png", trace_rows),
        lambda: _save_agent_reward_plot(figures_dir / "agent_reward_contribution.png", agent_rows),
        lambda: _save_axis_comparison_plot(figures_dir / "axis_baseline_comparison.png", axis_rows),
        lambda: _save_baseline_gain_plot(figures_dir / "baseline_gain_by_kpi.png", objective_rows),
        lambda: _save_core_kpi_plot(figures_dir / "core_kpis.png", core_rows),
        lambda: _save_axis_kpi_plot(figures_dir / "OE1_flexibility_kpis.png", objective_rows, "OE1"),
        lambda: _save_axis_kpi_plot(figures_dir / "OE2_co2_kpis.png", objective_rows, "OE2"),
        lambda: _save_axis_kpi_plot(figures_dir / "OE3_cost_kpis.png", objective_rows, "OE3"),
    ]
    figure_errors = []

    for create_figure in figure_specs:
        try:
            figure = create_figure()
        except Exception as exc:  # pragma: no cover - defensive plotting fallback
            figure_errors.append(str(exc))
            continue

        if figure is not None:
            figures.append(figure)

    manifest = {
        "figures_dir": str(figures_dir),
        "tables_dir": str(tables_dir),
        "figure_count": len(figures),
        "table_count": len(tables),
        "figures": figures,
        "tables": tables,
        "figure_errors": figure_errors,
    }
    write_json(figures_dir / "figures_manifest.json", manifest)
    return manifest


def _write_statistical_comparison_artifacts(
    output_dir: Path,
    algorithm: str,
    scenario: str,
    results_path: Path,
    timeseries_path: Path,
    trace_path: Path,
    include_trace: bool = True,
) -> Path:
    """Copy key run artifacts to OutputRoot/statistical_comparison/ with standardized names.

    Produces result_{algo}_{scenario}.json, timeseries_{algo}_{scenario}.csv and
    trace_{algo}_{scenario}.csv for direct use in cross-algorithm statistical tests.
    """
    algo_tag = f"{algorithm.lower()}_{scenario}"
    comparison_dir = output_dir.parent.parent / "statistical_comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    artifact_pairs = [
        (results_path, f"result_{algo_tag}.json"),
        (timeseries_path, f"timeseries_{algo_tag}.csv"),
    ]
    if include_trace:
        artifact_pairs.append((trace_path, f"trace_{algo_tag}.csv"))

    for src, dest_name in artifact_pairs:
        if src is None or not src.exists():
            continue

        shutil.copyfile(src, comparison_dir / dest_name)

    return comparison_dir


def results_schema_path(args) -> Optional[str]:
    """Audit L-5 (WP-ALG, 2026-12-04): the schema a run was built on, for a later replay of its trace.

    The resolved --schema-path (required since SPEC-016 D-V6-117; None only for a run of an older launcher);
    generate_citylearn_v3_building_detail_report reads it.
    """
    value = getattr(args, "schema_path", None)
    return str(Path(value).resolve()) if value else None


def write_minimal_results_json(
    *,
    output_dir: Path,
    algorithm: str,
    backend: str,
    args,
    hyperparameters: Optional[Mapping[str, Any]] = None,
    report: Optional[Mapping[str, Any]] = None,
    error: Optional[BaseException] = None,
) -> Path:
    """Guarantee a valid results.json so a salvaged job counts as complete/skippable.

    Used only when the standard artifact writer itself fails. Without a results.json the
    launcher treats the job as failed and a relaunch would discard all trained progress.
    """

    output_dir = Path(output_dir)
    data_dir = output_dir / DATA_DIR_NAME
    data_dir.mkdir(parents=True, exist_ok=True)
    axis_metrics = None
    if isinstance(report, Mapping):
        axis_metrics = report.get("project_axis_metrics")
    payload = {
        "algorithm": algorithm,
        "backend": backend,
        "scenario": getattr(args, "scenario", None),
        "seed": getattr(args, "seed", None),
        "episode_time_steps": getattr(args, "episode_time_steps", None),
        "schema_path": results_schema_path(args),
        "output_dir": str(output_dir),
        "status": "completed_with_salvage",
        "salvage_reason": (f"{type(error).__name__}: {error}" if error is not None else "artifact_writer_failed"),
        "hyperparameters": dict(hyperparameters or {}),
        "project_axis_metrics": axis_metrics,
    }
    results_path = data_dir / "results.json"
    _write_json_mirrors([results_path, output_dir / "results.json"], payload)
    fsync_file(results_path)
    fsync_file(output_dir / "results.json")
    flush_filesystem_buffers()
    print(f"[{algorithm.lower()}] wrote minimal salvage results.json -> {results_path}", flush=True)
    return results_path


def write_training_artifacts(
    *,
    output_dir: Path,
    algorithm: str,
    backend: str,
    args,
    report: Mapping[str, Any],
    candidate=None,
    hyperparameters: Optional[Mapping[str, Any]] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Write standardized technical outputs for a MADRL launcher."""

    dirs = ensure_artifact_layout(output_dir)
    data_dir = dirs["data"]
    adapter = _resolve_adapter(candidate)
    trace_sampling = _trace_sampling_payload(adapter)
    artifact_profile = str(getattr(args, "artifact_profile", "full") or "full").strip().lower()
    if artifact_profile not in {"full", "efficient", "minimal"}:
        artifact_profile = "full"

    write_root_timeseries = artifact_profile in {"full", "efficient"}
    write_root_trace = artifact_profile == "full"
    write_root_detail_tables = artifact_profile == "full"
    include_statistical_trace = artifact_profile == "full"

    timeseries_rows = list(getattr(adapter, "timeseries_records", [])) if adapter is not None else []
    # SPEC-015 D-M3-20: the trace is streamed from data/trace.csv, never rebuilt in memory.
    trace_rows = _adapter_trace_rows(adapter)
    episode_summaries = _episode_summaries(timeseries_rows)
    adapter_completed = int(getattr(adapter, "completed_episode_count", 0) or 0) if adapter else 0
    episodes_recorded = max(len(episode_summaries), adapter_completed)
    citylearn_kpi_frame_rows = _citylearn_kpi_frame_rows(candidate)
    expected_episode_time_steps = _as_int(getattr(args, "episode_time_steps", None))
    expected_episodes = _as_int((hyperparameters or {}).get("episodes"))
    artifact_audit = _artifact_consistency_audit(
        report=report,
        timeseries_rows=timeseries_rows,
        trace_rows=trace_rows,
        episode_summaries=episode_summaries,
        expected_episode_time_steps=expected_episode_time_steps,
        expected_episodes=expected_episodes,
    )
    building_schema_rows = _building_schema_rows(candidate, adapter=adapter)
    building_summary_rows = _building_behavior_summary_rows(
        trace_rows=trace_rows,
        kpi_rows=citylearn_kpi_frame_rows,
        schema_rows=building_schema_rows,
    )
    building_trace_sample_rows = _building_trace_sample_rows(trace_rows, building_schema_rows)
    district_kpi_rows = [
        row for row in citylearn_kpi_frame_rows
        if str(row.get("level", "")).lower() == "district"
        or str(row.get("name", "")) == "District"
    ]
    building_raw_kpi_rows = [
        row for row in citylearn_kpi_frame_rows
        if str(row.get("level", "")).lower() == "building"
    ]
    building_objective_rows = list(report.get("building_objective_kpis") or [])
    if not building_objective_rows and citylearn_kpi_frame_rows:
        try:
            from citylearn.v3.objectives import building_objective_kpi_rows
            import pandas as pd

            building_objective_rows = building_objective_kpi_rows(
                pd.DataFrame(citylearn_kpi_frame_rows)
            )
        except Exception:
            building_objective_rows = []
    building_detail_tables = {
        "citylearn_kpi_frame": citylearn_kpi_frame_rows,
        "district_kpis": district_kpi_rows,
        "building_behavior_summary": building_summary_rows,
        "building_kpis": building_raw_kpi_rows,
        "building_objective_kpis": building_objective_rows,
        "building_observation_action_schema": building_schema_rows,
        "building_trace_sample": building_trace_sample_rows,
    }

    timeseries_path = data_dir / "timeseries.csv"
    trace_path = data_dir / "trace.csv"
    root_timeseries_path = output_dir / "timeseries.csv"
    root_trace_path = output_dir / "trace.csv"
    timeseries_outputs = [timeseries_path]
    trace_outputs = [trace_path]
    if write_root_timeseries:
        timeseries_outputs.append(root_timeseries_path)
    if write_root_trace:
        trace_outputs.append(root_trace_path)

    _write_csv_mirrors(timeseries_outputs, timeseries_rows)
    _write_trace_outputs(trace_outputs, trace_rows)

    building_detail_paths: Dict[str, Dict[str, Any]] = {}
    for table_name, rows in building_detail_tables.items():
        data_path = data_dir / f"{table_name}.csv"
        root_path = output_dir / f"{table_name}.csv"
        detail_outputs = [data_path]
        if write_root_detail_tables:
            detail_outputs.append(root_path)
        _write_csv_mirrors(detail_outputs, rows)
        path_payload = {
            "rows": len(rows),
            "csv": str(data_path),
        }
        if write_root_detail_tables:
            path_payload["csv_root"] = str(root_path)
        building_detail_paths[table_name] = path_payload

    checkpoints = _checkpoint_files(output_dir, dirs["checkpoints"])
    normalization = dict(getattr(adapter, "normalization_metadata", {}) or {})
    checkpoint_manifest = {
        "algorithm": algorithm,
        "backend": backend,
        "checkpoint_dir": str(dirs["checkpoints"]),
        "checkpoint_count": len(checkpoints),
        "checkpoints": checkpoints,
        "hyperparameters": dict(hyperparameters or {}),
        "normalization": normalization,
    }
    checkpoint_manifest_path = data_dir / "checkpoint_manifest.json"
    root_checkpoint_manifest_path = output_dir / "checkpoint_manifest.json"
    _write_json_mirrors([checkpoint_manifest_path, root_checkpoint_manifest_path], checkpoint_manifest)
    artifact_audit_path = data_dir / "artifact_audit.json"
    root_artifact_audit_path = output_dir / "artifact_audit.json"
    _write_json_mirrors([artifact_audit_path, root_artifact_audit_path], artifact_audit)
    figures_manifest = _write_training_figures_and_tables(
        dirs=dirs,
        report=report,
        timeseries_rows=timeseries_rows,
        trace_rows=trace_rows,
        episode_summaries=episode_summaries,
        checkpoints=checkpoints,
        extra_tables=building_detail_tables,
    )

    results = {
        "algorithm": algorithm,
        "backend": backend,
        "scenario": args.scenario,
        "seed": args.seed,
        "episode_time_steps": args.episode_time_steps,
        "schema_path": results_schema_path(args),
        "output_dir": str(output_dir),
        "artifact_layout": _artifact_layout_payload(dirs),
        "artifact_profile": artifact_profile,
        "artifact_write_policy": {
            "root_timeseries_csv": write_root_timeseries,
            "root_trace_csv": write_root_trace,
            "root_building_detail_csv": write_root_detail_tables,
            "statistical_comparison_trace_csv": include_statistical_trace,
            **trace_sampling,
        },
        "episodes_recorded": episodes_recorded,
        "timeseries_rows": len(timeseries_rows),
        "trace_rows": len(trace_rows),
        "timeseries_csv": str(timeseries_path),
        "timeseries_csv_root": str(root_timeseries_path) if write_root_timeseries else None,
        "trace_csv": str(trace_path),
        "trace_csv_root": str(root_trace_path) if write_root_trace else None,
        "checkpoint_manifest": str(checkpoint_manifest_path),
        "checkpoint_manifest_root": str(root_checkpoint_manifest_path),
        "checkpoint_count": len(checkpoints),
        "building_detail": building_detail_paths,
        "building_count": len(building_summary_rows),
        "kpi_levels": {
            "district_objective_kpis": True,
            "district_evaluate_v2_rows": len(district_kpi_rows),
            "building_evaluate_v2_rows": len(building_raw_kpi_rows),
            "building_objective_kpi_rows": len(building_objective_rows),
            "citylearn_kpi_frame_rows": len(citylearn_kpi_frame_rows),
            "oe_axes": ["OE1", "OE2", "OE3"],
        },
        "episode_summaries": episode_summaries,
        "hyperparameters": dict(hyperparameters or {}),
        "normalization": normalization,
        "artifact_audit": artifact_audit,
        "artifact_audit_json": str(artifact_audit_path),
        "artifact_audit_json_root": str(root_artifact_audit_path),
        "figures_manifest": str(dirs["figures"] / "figures_manifest.json"),
        "figures": figures_manifest,
        "project_axis_metrics": report["project_axis_metrics"],
        "citylearn_v3_report": report,
    }

    if extra:
        results.update(dict(extra))

    slice_episodes = _as_int(results.get("episodes"))
    total_episodes = max(int(episodes_recorded), int(slice_episodes or 0), int(adapter_completed))
    report_completed = _as_int((report.get("report_source") or {}).get("completed_episode_count"))  # type: ignore[union-attr]
    if report_completed is not None:
        total_episodes = max(total_episodes, int(report_completed))
    results["episodes"] = int(total_episodes)

    results_path = data_dir / "results.json"
    root_results_path = output_dir / "results.json"
    hyperparameters = dict(hyperparameters or {})
    is_salvage = bool(
        hyperparameters.get("run_completed_with_salvage")
        or hyperparameters.get("run_error")
    )
    target_episodes = (
        _as_int(hyperparameters.get("target_episodes"))
        or _as_int(hyperparameters.get("episodes"))
        or _as_int(getattr(args, "episodes", None))
    )
    recorded_episodes = episodes_recorded
    adapter_completed = _as_int(
        (report.get("report_source") or {}).get("completed_episode_count")  # type: ignore[union-attr]
    )
    if adapter_completed is not None and adapter_completed > recorded_episodes:
        recorded_episodes = int(adapter_completed)

    salvage_kept = is_salvage and job_counts_as_launcher_complete(
        output_dir,
        target_episodes=target_episodes,
    )
    # SPEC-015 D-M3-70: an attempt that completes here has its trace compressed once every reader below is done;
    # results.json names the archive it will hold. A salvage or an unfinished attempt keeps the plain trace, which an
    # exact resume cuts back to its checkpoint.
    compress_trace = (
        not salvage_kept
        and target_episodes is not None
        and recorded_episodes >= int(target_episodes)
        and _checkpoint_exists_for_algorithm(output_dir, algorithm)
    )
    if compress_trace:
        results["trace_csv"] = str(trace_path.with_name(trace_path.name + GZIP_SUFFIX))
        if write_root_trace:
            results["trace_csv_root"] = str(root_trace_path.with_name(root_trace_path.name + GZIP_SUFFIX))
        results["trace_compression"] = {"format": "gzip", "level": TRACE_GZIP_LEVEL,
                                        "record": str(data_dir / TRACE_COMPRESSION_RECORD),
                                        "decision": "SPEC-015 D-M3-70"}

    if salvage_kept:
        salvage_path = data_dir / "results_salvage.json"
        root_salvage_path = output_dir / "results_salvage.json"
        _write_json_mirrors([salvage_path, root_salvage_path], results)
        fsync_file(salvage_path)
        print(
            f"[{algorithm.lower()}] preserved canonical results.json; "
            f"wrote salvage snapshot -> {salvage_path}",
            flush=True,
        )
    else:
        _write_json_mirrors([results_path, root_results_path], results)
        fsync_file(results_path)
        fsync_file(root_results_path)
        if (
            target_episodes is not None
            and recorded_episodes >= int(target_episodes)
            and _checkpoint_exists_for_algorithm(output_dir, algorithm)
        ):
            write_job_launcher_complete_marker(
                output_dir,
                algorithm=algorithm,
                scenario=str(getattr(args, "scenario", "") or ""),
                target_episodes=int(target_episodes),
                episodes_completed=int(recorded_episodes),
                source="write_training_artifacts",
            )
    flush_filesystem_buffers()
    comparison_dir = _write_statistical_comparison_artifacts(
        output_dir=output_dir,
        algorithm=algorithm,
        scenario=str(getattr(args, "scenario", "unknown")),
        results_path=root_results_path,
        timeseries_path=root_timeseries_path,
        trace_path=root_trace_path,
        include_trace=include_statistical_trace,
    )
    if compress_trace:
        for path in trace_outputs:
            if Path(path).is_file():
                compress_trace_file(Path(path))
    return {
        "artifact_layout": _artifact_layout_payload(dirs),
        "artifact_profile": artifact_profile,
        "artifact_write_policy": results["artifact_write_policy"],
        "results_json": str(results_path),
        "results_json_root": str(root_results_path),
        "timeseries_csv": str(timeseries_path),
        "timeseries_csv_root": str(root_timeseries_path) if write_root_timeseries else None,
        "trace_csv": results["trace_csv"],
        "trace_csv_root": results["trace_csv_root"],
        "trace_compression": results.get("trace_compression"),
        "building_detail": building_detail_paths,
        "checkpoint_manifest": str(checkpoint_manifest_path),
        "checkpoint_manifest_root": str(root_checkpoint_manifest_path),
        "artifact_audit": artifact_audit,
        "artifact_audit_json": str(artifact_audit_path),
        "artifact_audit_json_root": str(root_artifact_audit_path),
        "figures_manifest": str(dirs["figures"] / "figures_manifest.json"),
        "figures_dir": str(dirs["figures"]),
        "tables_dir": str(dirs["tables"]),
        "figure_count": figures_manifest["figure_count"],
        "table_count": figures_manifest["table_count"],
        "checkpoint_count": len(checkpoints),
        "timeseries_rows": len(timeseries_rows),
        "trace_rows": len(trace_rows),
        "statistical_comparison_dir": str(comparison_dir),
    }


def write_training_summary(output_dir: Path, summary: Mapping[str, Any]) -> Dict[str, str]:
    dirs = ensure_artifact_layout(output_dir)
    payload = dict(summary)
    payload.setdefault("artifact_layout", _artifact_layout_payload(dirs))
    root_path = output_dir / "training_summary.json"
    data_path = dirs["data"] / "training_summary.json"
    _write_json_mirrors([data_path, root_path], payload)
    return {
        "training_summary_json": str(data_path),
        "training_summary_json_root": str(root_path),
    }


def _pad(values: Sequence[float] | np.ndarray, target_dim: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    output = np.zeros(target_dim, dtype=np.float32)
    output[: array.size] = array
    return output


def build_discrete_action_table(
    *,
    action_bins: int,
    action_dim: int,
    mode: str = "axis",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build a backend-compatible discrete action table for CityLearn actions.

    ``cartesian`` enumerates every simultaneous actuator combination and grows as
    action_bins ** action_dim. ``axis`` keeps one no-op action plus one-axis
    actuator moves, which grows linearly and is suitable for discrete MADRL
    backends that require a single Discrete action id per agent.
    """

    action_bins = int(action_bins)
    action_dim = int(action_dim)
    mode = str(mode or "axis").strip().lower()

    if action_bins < 2:
        raise ValueError("action_bins must be >= 2 for discrete CityLearn actions.")

    if action_dim < 1:
        table = np.zeros((1, 0), dtype=np.float32)
        return table, {
            "mode": mode,
            "action_bins": action_bins,
            "max_action_dim": action_dim,
            "n_discrete_actions": 1,
            "cartesian_action_count": 1,
        }

    action_values = np.linspace(-1.0, 1.0, action_bins, dtype=np.float32)
    cartesian_action_count = int(action_bins ** action_dim)

    if mode in {"cartesian", "full"}:
        table = np.asarray(
            list(itertools.product(action_values, repeat=action_dim)),
            dtype=np.float32,
        )
        canonical_mode = "cartesian"
    elif mode in {"axis", "axiswise", "compact", "linear"}:
        rows = [np.zeros(action_dim, dtype=np.float32)]

        for dim in range(action_dim):
            for value in action_values:
                if np.isclose(float(value), 0.0):
                    continue

                row = np.zeros(action_dim, dtype=np.float32)
                row[dim] = value
                rows.append(row)

        table = np.asarray(rows, dtype=np.float32)
        canonical_mode = "axis"
    elif mode in {"shared", "scalar"}:
        rows = [np.full(action_dim, value, dtype=np.float32) for value in action_values]

        if not any(np.allclose(row, 0.0) for row in rows):
            rows.insert(0, np.zeros(action_dim, dtype=np.float32))

        table = np.asarray(rows, dtype=np.float32)
        canonical_mode = "shared"
    else:
        raise ValueError(
            "Unsupported discrete_action_mode: "
            f"{mode}. Use axis, shared or cartesian."
        )

    metadata = {
        "mode": canonical_mode,
        "action_bins": action_bins,
        "max_action_dim": action_dim,
        "n_discrete_actions": int(table.shape[0]),
        "cartesian_action_count": cartesian_action_count,
        "growth": "linear" if canonical_mode == "axis" else ("constant" if canonical_mode == "shared" else "exponential"),
        "note": (
            "Axis mode avoids the cartesian explosion from MultiDiscrete-style "
            "joint actuator combinations while preserving a single Discrete "
            "action id required by discrete external backends (MAAC)."
        )
        if canonical_mode == "axis"
        else "",
    }
    return table, metadata


@contextlib.contextmanager
def _csv_read_cache(schema_path: Optional[str]):
    """Monkey-patch pd.read_csv with a two-level cache during CityLearnEnv init.

    CityLearn's loading.py reads weather.csv, carbon_intensity.csv and pricing.csv
    once per building (N times each). This context manager intercepts pd.read_csv,
    serves repeated reads from an in-process dict, and persists the full cache to a
    pickle keyed by schema SHA256 so that subsequent training runs skip all CSV I/O.
    Cache TTL is 24 hours; any schema change (new SHA256) invalidates the cache.
    """
    import pandas as pd

    cache_key = None
    mem_cache: dict = {}

    if schema_path:
        try:
            schema_bytes = Path(schema_path).read_bytes()
            cache_key = hashlib.sha256(schema_bytes).hexdigest()[:20]
            cache_file = _CSV_CACHE_DIR / f"citylearn_csv_{cache_key}.pkl"
            meta_file = cache_file.with_suffix(".meta.json")
            if cache_file.exists() and meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                age_h = (datetime.now(timezone.utc) - datetime.fromisoformat(meta.get("ts", "1970-01-01T00:00:00+00:00"))).total_seconds() / 3600
                if meta.get("key") == cache_key and age_h <= 24:
                    with cache_file.open("rb") as fh:
                        mem_cache = pickle.load(fh)
        except Exception:
            cache_key = None
            mem_cache = {}

    original_read_csv = pd.read_csv

    def _cached(filepath_or_buffer, *args, **kwargs):
        fp = str(filepath_or_buffer) if isinstance(filepath_or_buffer, (str, Path)) else None
        if fp and fp in mem_cache:
            return mem_cache[fp].copy()
        df = original_read_csv(filepath_or_buffer, *args, **kwargs)
        if fp:
            # Audit 2026-12-05 (SPEC-015 D-M3-48): the cache keeps its own copy. Storing the returned frame let a caller's in-place change
            # (loading.py popped electricity_export_pricing) reach the pickle, so a resumed process loaded other data.
            mem_cache[fp] = df.copy()
        return df

    pd.read_csv = _cached
    try:
        yield
    finally:
        pd.read_csv = original_read_csv
        if cache_key and mem_cache:
            try:
                cache_file = _CSV_CACHE_DIR / f"citylearn_csv_{cache_key}.pkl"
                meta_file = cache_file.with_suffix(".meta.json")
                _CSV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                # SPEC-015 D-M3-72 (M-1): write to a private temporary file and move it into place, the pickle
                # first and its meta last, so a cut never leaves a truncated pickle under the final name.
                suffix = f".tmp{os.getpid()}"
                tmp_cache = cache_file.with_name(cache_file.name + suffix)
                tmp_meta = meta_file.with_name(meta_file.name + suffix)
                try:
                    with tmp_cache.open("wb") as fh:
                        pickle.dump(mem_cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
                    os.replace(tmp_cache, cache_file)
                    tmp_meta.write_text(
                        json.dumps({"key": cache_key, "ts": datetime.now(timezone.utc).isoformat()}),
                        encoding="utf-8",
                    )
                    os.replace(tmp_meta, meta_file)
                finally:
                    for leftover in (tmp_cache, tmp_meta):
                        if leftover.exists():
                            leftover.unlink()
            except Exception:
                pass


def _first_space_dimension(space: Any) -> int:
    """Return the leading dimension for a non-scalar Gym space."""
    shape = space.shape
    if not shape:
        raise ValueError(f"Expected a non-scalar space, got shape={shape!r}")
    return int(shape[0])


# WP-ALG (owner 2026-12-04): per-episode evidence of each learner (phase, policy spread, actor saturation, entropy).
ALGORITHM_DIAGNOSTICS = "algorithm_diagnostics.jsonl"
TRAINING_PHASES = ("warmup", "train")


# D-M3-30: end of split = time limit (Pardo et al., 2018).
def time_limit_truncations(dones: Mapping[str, bool]) -> Dict[str, bool]:
    """WP-ALG item 3: which episode ends are time limits (Pardo et al. 2018, ICML "Time Limits in RL").

    CityLearn has no absorbing state: ``terminated`` only says the split's data ran out
    (citylearn/citylearn.py ``terminated``: ``time_step >= time_steps``) and ``truncated`` is always False, so
    every episode end is the time limit of an infinite-horizon control task and the learner must bootstrap.
    """
    return {agent: bool(done) for agent, done in dones.items()}


def terminal_flags(dones, infos) -> np.ndarray:
    """Done flags that are terminal states: an end marked ``bad_transition`` (time limit) is not one."""
    dones = np.asarray(dones, dtype=bool)
    truncated = np.array([bool(isinstance(info, Mapping) and info.get("bad_transition", False))
                          for info in (infos or [])], dtype=bool)
    if truncated.shape[0] != dones.shape[0]:
        return dones
    return dones & ~truncated.reshape((-1,) + (1,) * (dones.ndim - 1))


def _json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def append_algorithm_diagnostics(output_dir: Path, record: Mapping[str, Any]) -> Path:
    """Append one episode record to ``<output>/data/algorithm_diagnostics.jsonl``.

    Written before the episode checkpoint, so the exact-resume rewind (episode_resume) cuts it back with the
    other series the launcher appends to.
    """
    path = Path(output_dir) / "data" / ALGORITHM_DIAGNOSTICS
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(record), default=_json_scalar, sort_keys=True) + "\n")
        stream.flush()
    return path


# WP-ALG audit M5 (2026-12-04): how a policy output becomes the action the simulator receives. Written to
# results.json (hyperparameters.action_semantics_version / action_semantics) so an evaluation can refuse a policy
# trained under other semantics. v1 (until factura_v21): linear MATD3 head, a [-1, 1] output clipped to each
# channel's bounds, evenly spaced BESS levels. v2: the semantics below.
ACTION_SEMANTICS_VERSION = "madrl.action_semantics.v2"
_POLICY_OUTPUT = {
    "HAPPO": "HARL DiagGaussian action (mean when deterministic) in [-1, 1] (clipped)",
    "MATD3": "tanh-squashed deterministic actor onto the [-1, 1] Box (TD3), Gaussian exploration clipped to the Box",
    "MAAC": "one categorical level index per real equipment (multi-discrete head)",
}


# D-M3-33(6): action semantics version written to results.json.
def action_semantics(algorithm: str, adapter) -> Dict[str, Any]:
    """The results.json fields that pin the policy-to-simulator action mapping of one attempt."""
    from citylearn.v3.action_grid import BESS_ACTION_NAME, BESS_LEVELS, LEVELS
    algorithm = str(algorithm).upper()
    continuous = algorithm != "MAAC"
    return {
        "action_semantics_version": ACTION_SEMANTICS_VERSION,
        "action_semantics": {
            "version": ACTION_SEMANTICS_VERSION,
            "policy_output": _POLICY_OUTPUT.get(algorithm, "unknown"),
            "rescale": ("a' = low + (clip(a, -1, 1) + 1) / 2 (high - low) per channel (policy_action_to_env)"
                        if continuous else "level index -> ActionGrid.decode (no rescale)"),
            "grid_levels": int(LEVELS),
            "grid_rounding": "nearest level (ActionGrid.round)" if continuous else "decode of the chosen level",
            "bess_action_name": BESS_ACTION_NAME,
            "bess_levels": [float(v) for v in BESS_LEVELS],
            "inert_outputs": "padded outputs (index >= the building's action count) are cut before the simulator",
        },
    }


# D-M3-33(5): critics read state() with extras (bounds 0 and 10/10/1).
def critic_input_description(adapter) -> Dict[str, Any]:
    """WP-ALG audit M2: what a centralized critic reads (CityLearnDecPOMDPEnv.state() with its critic-only extras)."""
    return {"ctde_share_observation": "dec_pomdp_state_with_critic_extras",
            "state_dim": int(adapter.state_dim), "critic_extra_dim": int(adapter.critic_extra_dim),
            "critic_extra_names": list(getattr(adapter.env, "CRITIC_EXTRA_NAMES", ()) or ())}


EV_TYPE_CODES: Dict[str, float] = {'moto_lineal': 1/3, 'mototaxi': 2/3, 'v2g': 1.0, 'camioneta': 1.0}


def ev_type_codes(schema_data: Mapping, agents, *, aggregated: bool) -> Dict[str, np.ndarray]:
    """Static EV-type code per charger socket of each agent, appended after CityLearn's observations.

    Encoding (already in [0, 1]): moto_lineal 1/3, mototaxi 2/3, v2g and camioneta 1.0, read from the schema
    ``hardware.ev_type`` of each charger (an unknown or missing type counts as moto_lineal). With class-aggregated
    charger observations (SPEC-016 D-V6-49) every agent gets none."""
    codes = {}
    for agent in agents:
        chargers = {} if aggregated else (schema_data.get("buildings", {}).get(agent, {}).get("chargers", {}) or {})
        codes[agent] = np.array([EV_TYPE_CODES.get((chargers[key].get("hardware", {}) or {}).get("ev_type",
                                                                                        "moto_lineal"), 1/3)
                                 for key in chargers], dtype=np.float32)
    return codes


class CityLearnV3BackendAdapter:
    """Common adapter around ``citylearn.v3`` for external backend launchers."""

    @property
    def training_phase(self) -> str:
        """WP-ALG item 8: ``warmup`` (random-action replay filling) or ``train``."""
        return self.__dict__.get("_training_phase", "train")

    # D-M3-34: warmup/train phase per episode.
    def set_training_phase(self, phase: str) -> None:
        """Tag the episodes that follow; the attribute is also set on the environment the reward supervisor
        observes (CityLearnDecPOMDPEnv), so its episode records can carry the phase."""
        if phase not in TRAINING_PHASES:
            raise ValueError(f"unknown training phase {phase!r}; expected one of {TRAINING_PHASES}")
        self.__dict__["_training_phase"] = phase
        env = getattr(self, "env", None)
        if env is not None:
            setattr(env, "training_phase", phase)

    def __init__(
        self,
        *,
        schema_path: Optional[str] = None,
        scenario: Optional[str] = None,
        seed: int = 0,
        episode_time_steps: int = 4,
        action_bins: int = 3,
        discrete_action_mode: str = "axis",
        algorithm: str = "MADRL",
        action_grid: bool = False,
        live_progress_path: Optional[str] = None,
        live_progress_interval: int = 100,
        trace_record_interval: int = 1,
        trace_detail: str = "full",
        normalize_observations: bool = True,
        resume_completed_episodes: int = 0,
        resume_preload_lightweight: bool = False,
    ):
        # Audit 2026-12-04 (WP-ENV make_citylearn_v3_env): the scenario fixes the reward's axis weights; it is
        # required, never E1 by default (the adapter used to default to "E1" silently).
        if scenario is None or not str(scenario).strip():
            raise ValueError("CityLearnV3BackendAdapter needs scenario (E1, E2 or E3); there is no default")
        ensure_project_paths()
        from citylearn.v3 import make_citylearn_v3_env

        self.normalize_observations = bool(normalize_observations)

        # SPEC-016 D-V6-117: the schema of the site's split is required; there is no default schema.
        if not schema_path or not str(schema_path).strip():
            raise ValueError("CityLearnV3BackendAdapter needs schema_path: there is no default schema (D-V6-117)")

        with _csv_read_cache(schema_path):
            self.env = make_citylearn_v3_env(
                schema_path=schema_path,
                scenario=scenario,
                seed=seed,
                episode_time_steps=episode_time_steps,
                madrl_algorithm=algorithm,
                normalize_observations=self.normalize_observations,
            )

        # Cache stable env traversal — identity never changes after init; avoids wrapper
        # traversal in every step-level hot path (_record_step, _write_live_progress, etc.)
        from citylearn.madrl_kpis import unwrap_citylearn_core_env

        _obj = getattr(self.env, "env", None) or self.env
        self._cached_objective_env = _obj
        self._cached_core_env = unwrap_citylearn_core_env(_obj)

        self.scenario = scenario
        self.algorithm = str(algorithm).upper()
        self.seed_value = seed
        self.episode_time_steps = int(episode_time_steps)
        self.agents = list(self.env.possible_agents)
        self._agent_index_map: Dict[str, int] = {a: i for i, a in enumerate(self.agents)}
        self.n_agents = len(self.agents)
        self.num_agents = self.n_agents
        self.action_bins = int(action_bins)
        self.discrete_action_mode = str(discrete_action_mode or "axis").strip().lower()
        # SPEC-015 D-M3-7/D-M3-10: one grid of levels per equipment for every MADRL backend (factura_v21: HAPPO,
        # MATD3, MAAC). ``grid`` discrete mode for MAAC (one level per equipment), ``action_grid`` rounding for
        # HAPPO and MATD3.
        self.action_grid_round = bool(action_grid)
        if action_grid:
            from citylearn.v3.action_grid import LEVELS as _GRID_LEVELS
            if int(action_grid) not in (1, _GRID_LEVELS):   # True or the declared number of levels
                raise ValueError(f"action grid of {int(action_grid)} levels; the common grid has {_GRID_LEVELS}")
        self.live_progress_path = Path(live_progress_path) if live_progress_path else None
        self.live_progress_interval = max(1, int(live_progress_interval))
        self.trace_record_interval = max(0, int(trace_record_interval))
        self.trace_detail = str(trace_detail or "full").strip().lower()
        if self.trace_detail not in {"full", "compact"}:
            self.trace_detail = "full"

        self._obs_spaces = {agent: self.env.observation_space(agent) for agent in self.agents}
        self._act_spaces = {agent: self.env.action_space(agent) for agent in self.agents}

        # Static EV-type code observations appended after CityLearn's own observations.
        # Encoding (already normalized [0,1]): moto_lineal=1/3, mototaxi=2/3, v2g=1.0
        # One value per charger socket in the building, read from schema hardware.ev_type.
        # SPEC-016 D-V6-49: with class-aggregated charger observations the class is in the observation names, so
        # no per-socket type code is appended. Without aggregation the codes come from the schema of this run
        # (schema_path); a schema that cannot be read raises instead of silently dropping the codes (audit
        # 2026-12-15: the old block read an undefined name and its blanket except hid it).
        _aggregated = getattr(self.env, "_charger_aggregator", None) is not None
        _schema_data = {} if _aggregated else json.loads(Path(schema_path).read_text(encoding="utf-8"))
        self._ev_type_codes_per_agent: Dict[str, np.ndarray] = ev_type_codes(_schema_data, self.agents,
                                                                             aggregated=_aggregated)

        # CityLearn's own dims (before appending type codes)
        self._citylearn_observation_dims = {
            agent: _first_space_dimension(space)
            for agent, space in self._obs_spaces.items()
        }
        self.observation_dims = {
            agent: self._citylearn_observation_dims[agent] + len(self._ev_type_codes_per_agent.get(agent, []))
            for agent in self.agents
        }
        self.action_dims = {
            agent: _first_space_dimension(space)
            for agent, space in self._act_spaces.items()
        }
        self.observation_names_by_agent = self._variable_names_by_agent(
            "observation_names",
            self.observation_dims,
            "observation",
        )
        self.action_names_by_agent = self._variable_names_by_agent(
            "action_names",
            self.action_dims,
            "action",
        )
        self.max_observation_dim = max(self.observation_dims.values())
        self.max_action_dim = max(self.action_dims.values())
        self.state_dim = int(self.env.state_space.shape[0])
        self.padded_joint_observation_dim = self.n_agents * self.max_observation_dim

        obs_low = 0.0 if self.normalize_observations else -SPACE_BOUND
        obs_high = 1.0 if self.normalize_observations else SPACE_BOUND
        self.continuous_observation_space = [
            spaces.Box(
                low=obs_low,
                high=obs_high,
                shape=(self.max_observation_dim,),
                dtype=np.float32,
            )
            for _ in self.agents
        ]
        # WP-ALG item 5: state() ends with the critic-only day accumulators (SPEC-016 D-V6-64); they keep their
        # own bounds (ratios up to 10) instead of the [0, 1] clip of the normalized observations.
        self.critic_extra_dim = len(getattr(self.env, "CRITIC_EXTRA_NAMES", ()) or ())
        state_high = np.full(self.state_dim, obs_high, dtype=np.float32)
        state_low = np.full(self.state_dim, obs_low, dtype=np.float32)
        if self.critic_extra_dim:
            state_high[-self.critic_extra_dim:] = np.asarray(
                self.env.state_space.high, dtype=np.float32).reshape(-1)[-self.critic_extra_dim:]
            state_low[-self.critic_extra_dim:] = np.asarray(
                self.env.state_space.low, dtype=np.float32).reshape(-1)[-self.critic_extra_dim:]
        self.ctde_share_observation_space = [
            spaces.Box(low=state_low, high=state_high, dtype=np.float32)
            for _ in self.agents
        ]
        self.padded_share_observation_space = [
            spaces.Box(
                low=obs_low,
                high=obs_high,
                shape=(self.padded_joint_observation_dim,),
                dtype=np.float32,
            )
            for _ in self.agents
        ]
        self.continuous_action_space = [
            spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(self.max_action_dim,),
                dtype=np.float32,
            )
            for _ in self.agents
        ]

        from citylearn.v3.action_grid import ActionGrid
        # SPEC-016 D-V6-66: the action names select the uneven BESS levels (BESS_LEVELS); without them the
        # adapter's grid kept evenly spaced BESS levels while MARLlib's (marllib_env.py) used the uneven ones.
        self.action_grid = ActionGrid([self._act_spaces[agent] for agent in self.agents],
                                      [list(self.action_names_by_agent[agent]) for agent in self.agents])
        self._check_bess_levels()
        self.discrete_action_table, self.discrete_action_metadata = build_discrete_action_table(
            action_bins=self.action_bins,
            action_dim=self.max_action_dim,
            mode="axis" if self.discrete_action_mode == "grid" else self.discrete_action_mode,
        )
        self.n_discrete_actions = int(self.discrete_action_table.shape[0])
        self.discrete_action_space = [
            spaces.Discrete(self.n_discrete_actions)
            for _ in self.agents
        ]
        # D03 (owner, 2026-11-06): the table is padded to the largest equipment count, so a row that
        # moves a padded actuator acts on equipment the building does not have. Valid rows per agent
        # move only its real actuators (the no-op row 0 always qualifies).
        table = np.asarray(self.discrete_action_table)
        self.discrete_action_rows_by_agent = {
            agent: [row for row in range(table.shape[0]) if not np.any(table[row, self.action_dims[agent]:])]
            for agent in self.agents
        }
        self.discrete_action_mask_by_agent = {
            agent: np.isin(np.arange(self.n_discrete_actions), rows).astype(np.float32)
            for agent, rows in self.discrete_action_rows_by_agent.items()
        }
        if self.discrete_action_mode != "grid":
            # SPEC-015 D-M3-72 (M-3): shared moves every axis at once and cartesian with an even number of bins has
            # no zero level, so an agent with fewer actuators than the largest building may keep only the no-op or
            # no row at all. Such a mode cannot train that agent: it is refused here, never run as a no-op.
            idle = [agent for agent, rows in self.discrete_action_rows_by_agent.items()
                    if self.action_dims[agent] > 0 and not any(np.any(table[row]) for row in rows)]
            if idle:
                raise ValueError(
                    f"discrete_action_mode {self.discrete_action_mode!r} with action_bins {self.action_bins} leaves "
                    f"{len(idle)} agent(s) ({idle[:3]}) with no discrete action that moves only its own equipment; "
                    "use 'axis' or 'grid'")
        if self.discrete_action_mode == "grid":
            # D-M3-9: flat multi-discrete head of max equipments x levels; padded branches only take PAD_LEVEL
            self.n_discrete_actions = self.action_grid.n_actions
            self.discrete_action_space = [spaces.Discrete(self.n_discrete_actions) for _ in self.agents]
            self.discrete_action_mask_by_agent = {
                agent: self.action_grid.avail_mask(i).astype(np.float32) for i, agent in enumerate(self.agents)}
            self.discrete_action_metadata = {**self.action_grid.describe(), "mode": "grid"}
        self._live_progress_lock = threading.Lock()
        self._live_fps_last_step: Optional[int] = None
        self._live_fps_last_mono: Optional[float] = None
        self._live_fps_ema: Optional[float] = None

        self._last_observations: Dict[str, np.ndarray] = {}
        self.global_step = 0
        self.reset_count = 0
        self.trace_records: List[Dict[str, Any]] = []
        self.timeseries_records: List[Dict[str, Any]] = []
        # Resume-safe incremental persistence: flush each finished episode to
        # data/{timeseries,trace}.csv so an interrupted Colab run keeps every
        # already-trained episode on Drive, and a resumed run CONTINUES the same
        # files instead of overwriting them with only the new tail.
        _inc_data_dir = (
            self.live_progress_path.parent / DATA_DIR_NAME
            if self.live_progress_path is not None
            else None
        )
        self._incremental_ts_path = (_inc_data_dir / "timeseries.csv") if _inc_data_dir else None
        self._incremental_trace_path = (_inc_data_dir / "trace.csv") if _inc_data_dir else None
        self._ts_flushed_count = 0
        self._trace_flushed_count = 0
        self._ts_fieldnames: Optional[List[str]] = None
        self._trace_fieldnames: Optional[List[str]] = None
        self._live_progress_mirror_path: Optional[str] = (
            str(os.environ.get("CITYLEARN_LIVE_PROGRESS_MIRROR", "") or "").strip() or None
        )
        self._incremental_enabled = self.live_progress_path is not None
        self.completed_episode_count = 0
        self.last_completed_episode: Optional[int] = None
        self.last_completed_global_step: Optional[int] = None
        self.last_completed_time_step: Optional[int] = None
        self.last_completed_objectives: Optional[Dict[str, Any]] = None
        self.last_completed_kpi_frame_rows: List[Dict[str, Any]] = []
        self.last_completed_snapshot_error: Optional[str] = None
        self._reset_reward_accumulators()
        self.reward_metadata = self._reward_metadata()
        self.normalization_metadata = self._normalization_metadata()
        # SPEC-015 D-M3-61 (total audit 2026-12-08, critical): the adapter used to replace the runtime's
        # simulate_unconnected_ev_soc with a CSV lookup that skipped the endogenous trip (SPEC-016 D-V6-41) and the
        # served-trip record (D-V6-97); the environment's own EV simulation now runs unchanged.
        # Resume offset applied INSIDE the constructor so it also runs in HAPPO's
        # SubprocVecEnv worker processes (where the live_progress/CSV-writing adapter
        # actually lives). Single-process backends (MATD3/MAAC) can also use it.
        if int(resume_completed_episodes or 0) > 0:
            self.preload_resume_artifacts(
                int(resume_completed_episodes),
                lightweight=bool(resume_preload_lightweight),
            )

    def seed(self, seed: int) -> None:
        self.seed_value = int(seed)

    def clear_records(self) -> None:
        self.global_step = 0
        self.reset_count = 0
        self.trace_records = []
        self.timeseries_records = []
        self._ts_flushed_count = 0
        self._trace_flushed_count = 0
        self.completed_episode_count = 0
        self.last_completed_episode = None
        self.last_completed_global_step = None
        self.last_completed_time_step = None
        self.last_completed_objectives = None
        self.last_completed_kpi_frame_rows = []
        self.last_completed_snapshot_error = None
        self._reset_reward_accumulators()

    def _reset_reward_accumulators(self) -> None:
        self._episode_reward_sums: Dict[int, float] = {}
        self._episode_reward_mean_sums: Dict[int, float] = {}
        self._episode_reward_counts: Dict[int, int] = {}
        self._episode_reward_mean_counts: Dict[int, int] = {}
        self._total_reward_sum = 0.0
        self._total_reward_mean_sum = 0.0
        self._total_reward_count = 0
        self._total_reward_mean_count = 0

    def _update_reward_accumulators(self, episode: int, timeseries_row: Mapping[str, Any]) -> None:
        reward_sum = _as_float(timeseries_row.get("reward_sum"))
        reward_mean = _as_float(timeseries_row.get("reward_mean"))

        if reward_sum is None and reward_mean is None:
            return

        self._episode_reward_counts[episode] = self._episode_reward_counts.get(episode, 0) + 1
        self._total_reward_count += 1

        if reward_sum is not None:
            self._episode_reward_sums[episode] = self._episode_reward_sums.get(episode, 0.0) + reward_sum
            self._total_reward_sum += reward_sum

        if reward_mean is not None:
            self._episode_reward_mean_sums[episode] = self._episode_reward_mean_sums.get(episode, 0.0) + reward_mean
            self._episode_reward_mean_counts[episode] = self._episode_reward_mean_counts.get(episode, 0) + 1
            self._total_reward_mean_sum += reward_mean
            self._total_reward_mean_count += 1

    def reset(self) -> List[np.ndarray]:
        observations, _infos = self.env.reset(seed=self.seed_value)
        self.reset_count += 1
        self._last_observations = {
            agent: self._observation_array_for_agent(agent, observation)
            for agent, observation in observations.items()
        }
        return self.padded_observations(self._last_observations)

    def close(self) -> None:
        self.env.close()

    def preload_resume_artifacts(
        self,
        completed_episodes: int,
        *,
        lightweight: bool = False,
    ) -> Dict[str, int]:
        """Resume-safe preload: keep prior per-step rows for already COMPLETED episodes
        so the resumed job continues timeseries.csv/trace.csv instead of restarting them.

        Truncates any partial-episode tail (that episode is re-run from checkpoint),
        rewrites the incremental CSVs to the clean kept set, and advances global_step /
        reset_count so episode numbering stays continuous (episodes 0..N seamless).

        ``lightweight=True`` (HAPPO salvage KPI tail, 1 ep left): only advance step
        counters — skip streaming ~49×8760 CSV rows from Google Drive FUSE (minutes of
        idle GPU/RAM before env step 1).
        """
        summary = {"timeseries_rows": 0, "trace_rows": 0, "completed_episodes": 0}
        completed = max(0, int(completed_episodes))
        if not self._incremental_enabled or completed <= 0:
            return summary

        episode_length = max(int(self.episode_time_steps), 1)
        if lightweight:
            self.global_step = completed * episode_length
            self.reset_count = completed
            self.completed_episode_count = completed
            summary["completed_episodes"] = completed
            if self.live_progress_path is not None:
                self._atomic_write_live_payload(
                    {
                        "global_step": self.global_step,
                        "episode": completed,
                        "episode_step": 0,
                        "completed_episode_count": completed,
                        "scenario": self.scenario,
                        "algorithm": self.algorithm,
                        "episode_time_steps": episode_length,
                        "live_status": "resume_preload_lightweight",
                        "live_status_note": (
                            f"Skipped Drive CSV rewrite for {completed} completed episodes; "
                            "continuing ep tail from checkpoint."
                        ),
                        "live_status_updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
            return summary

        if self.live_progress_path is not None:
            self.write_live_heartbeat(
                stage="resume_preload",
                note=(
                    f"Preloading resume artifacts for {completed} completed episodes "
                    "(reading incremental CSVs from disk)."
                ),
            )

        # timeseries: stream-filter on disk (49 ep x 8760 rows ~= 400k+; loading all
        # into RAM on Google Drive can stall resume for many minutes before step 1).
        if self._incremental_ts_path is not None:
            kept_ts_count, ts_fields = _stream_rewrite_csv_rows_lt_episode(
                self._incremental_ts_path,
                completed_episodes=completed,
                dedup_keys=("episode", "episode_step"),
            )
            if kept_ts_count > 0:
                # Flushed counts index the in-memory buffer. Retain the same
                # prefix there, otherwise new episodes are silently skipped.
                self.timeseries_records = _decoded_csv_rows(self._incremental_ts_path)
                self._ts_fieldnames = sorted(ts_fields) if ts_fields else None
                self._ts_flushed_count = kept_ts_count
                summary["timeseries_rows"] = kept_ts_count
                if self.live_progress_path is not None:
                    self.write_live_heartbeat(
                        stage="resume_preload",
                        note=f"Timeseries preload complete ({kept_ts_count} rows retained, stream).",
                    )

        # trace: same streaming filter (can be much larger than timeseries).
        if self._incremental_trace_path is not None:
            kept_trace_count, trace_fields = _stream_rewrite_csv_rows_lt_episode(
                self._incremental_trace_path,
                completed_episodes=completed,
                dedup_keys=("episode", "episode_step", "agent"),
            )
            if kept_trace_count > 0:
                # SPEC-015 D-M3-20: the kept rows stay on disk, never back in memory; only the count and
                # the header are restored, and new episodes are appended to the same file.
                self.trace_records = []
                self._trace_fieldnames = sorted(trace_fields) if trace_fields else None
                self._trace_flushed_count = kept_trace_count
                summary["trace_rows"] = kept_trace_count

        # Continue numbering from the completed-episode boundary.
        self.global_step = completed * episode_length
        self.reset_count = completed
        self.completed_episode_count = completed
        summary["completed_episodes"] = completed
        if self.live_progress_path is not None:
            self._atomic_write_live_payload(
                {
                    "global_step": self.global_step,
                    "episode": completed,
                    "episode_step": 0,
                    "completed_episode_count": completed,
                    "scenario": self.scenario,
                    "algorithm": self.algorithm,
                    "episode_time_steps": episode_length,
                    "live_status": "resume_preload",
                    "live_status_updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        return summary

    def _incremental_flush_records(
        self,
        *,
        path: Optional[Path],
        all_records: List[Dict[str, Any]],
        flushed_count: int,
        fieldnames_ref: Optional[List[str]],
    ) -> Tuple[int, Optional[List[str]]]:
        """Flush new records to an incremental CSV.

        - Stable schema (no new columns): fast append.
        - Schema growth (new columns appear): full atomic rewrite from memory so
          the on-disk file stays a valid, complete CSV for analysis.
        """
        if path is None or len(all_records) <= flushed_count:
            return flushed_count, fieldnames_ref
        new_rows = all_records[flushed_count:]
        new_keys = sorted({k for r in new_rows for k in r.keys()})
        if fieldnames_ref is None:
            fieldnames_ref = new_keys
            _append_csv_rows_stable_schema(path, new_rows, fieldnames_ref)
        elif set(new_keys) - set(fieldnames_ref):
            # Schema grew (e.g. trace_detail=full adds action_i columns mid-run).
            fieldnames_ref = sorted({k for r in all_records for k in r.keys()})
            write_csv(path, all_records)
        else:
            _append_csv_rows_stable_schema(path, new_rows, fieldnames_ref)
        return len(all_records), fieldnames_ref

    def _flush_incremental_artifacts(self) -> None:
        """Persist finished-episode rows to data/{timeseries,trace}.csv on Drive."""
        if not self._incremental_enabled:
            return
        self._ts_flushed_count, self._ts_fieldnames = self._incremental_flush_records(
            path=self._incremental_ts_path,
            all_records=self.timeseries_records,
            flushed_count=self._ts_flushed_count,
            fieldnames_ref=self._ts_fieldnames,
        )
        self._flush_trace_records()

    def _flush_trace_records(self) -> None:
        """Append the unwritten trace rows to data/trace.csv and drop them from memory (SPEC-015 D-M3-20).

        ``trace_records`` holds only the rows not yet on disk and ``_trace_flushed_count`` the rows the
        file holds, so memory stays at one episode of trace whatever the number of episodes. A schema
        that grows (new columns mid-run) rewrites the file streaming, with the widened header.
        """
        path = self._incremental_trace_path
        rows = self.trace_records
        if path is None or not rows:
            return
        new_keys = sorted({k for r in rows for k in r.keys()})
        if self._trace_fieldnames is None:
            self._trace_fieldnames = new_keys
        elif set(new_keys) - set(self._trace_fieldnames):
            self._trace_fieldnames = sorted(set(self._trace_fieldnames) | set(new_keys))
            _rewrite_csv_with_header(path, self._trace_fieldnames)
        _append_csv_rows_stable_schema(path, rows, self._trace_fieldnames)
        self._trace_flushed_count += len(rows)
        self.trace_records = []

    def trace_row_count(self) -> int:
        """Trace rows of the attempt: those on disk plus those not yet written."""
        return int(self._trace_flushed_count) + len(self.trace_records)

    def flushed_trace_rows(self) -> Sequence[Mapping[str, Any]]:
        """The whole trace of the attempt for the end-of-run artifacts, without loading it into memory.

        With incremental persistence the unwritten rows are flushed first and the file is streamed
        (PersistedTraceRows); without it (no live-progress folder) the rows never left memory.
        """
        if not self._incremental_enabled or self._incremental_trace_path is None:
            return list(self.trace_records)
        self._flush_trace_records()
        # The file may start with rows written before clear_records (a warm-up); the records of the
        # attempt are its last ``_trace_flushed_count`` rows, as the in-memory list held them.
        held = int(self._trace_flushed_count)
        total = count_csv_rows(self._incremental_trace_path)
        return PersistedTraceRows(self._incremental_trace_path, count=min(held, total), skip=max(0, total - held))

    def _reward_metadata(self) -> Dict[str, Any]:
        reward_function = getattr(self._core_env(), "reward_function", None)
        metadata = getattr(reward_function, "metadata", None)

        if isinstance(metadata, Mapping):
            return dict(metadata)

        return {
            "function": reward_function.__class__.__name__ if reward_function is not None else None,
            "algorithm": self.algorithm,
            "scenario": self.scenario,
        }

    def _normalization_metadata(self) -> Dict[str, Any]:
        return {
            "normalize_observations": self.normalize_observations,
            "observation_method": (
                "CityLearn NormalizedObservationWrapper plus adapter clipping to [0, 1]."
                if self.normalize_observations
                else "Raw CityLearn observations in physical/source units."
            ),
            "normalize_actions": False,
            "action_note": "CityLearn storage/EV actions already use the native control-space bounds exposed by action_space.",
        }

    def _variable_names_by_agent(
        self,
        attribute_name: str,
        dimensions: Mapping[str, int],
        fallback_prefix: str,
    ) -> Dict[str, List[str]]:
        objective_env = self._objective_env()
        core_env = self._core_env()
        source_env = objective_env if attribute_name == "observation_names" else core_env
        all_names = getattr(source_env, attribute_name, []) or getattr(core_env, attribute_name, []) or []
        # WP-ALG (Dec-POMDP audit 2026-12-04): the agent's observation is the Dec-POMDP vector (chargers aggregated,
        # bill fields appended); its names come from CityLearnDecPOMDPEnv.observation_names(agent), not from the raw
        # per-socket CityLearn names cut to the aggregated size (which left the 3 bill fields unnamed).
        dec_pomdp_names = getattr(self.env, "observation_names", None)
        output: Dict[str, List[str]] = {}

        for index, agent in enumerate(self.agents):
            if attribute_name == "observation_names" and callable(dec_pomdp_names):
                names = list(dec_pomdp_names(agent))
            else:
                names = list(all_names[index]) if index < len(all_names) else []
            dimension = int(dimensions.get(agent, len(names)))

            if len(names) < dimension:
                names.extend(f"{fallback_prefix}_{idx}" for idx in range(len(names), dimension))

            output[agent] = names[:dimension]

        return output

    def _observation_array_for_agent(self, agent: str, observation) -> np.ndarray:
        cl_dim = self._citylearn_observation_dims[agent]
        array = np.asarray(observation, dtype=np.float32).reshape(-1)[:cl_dim]

        if self.normalize_observations:
            array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0)
            array = np.clip(array, 0.0, 1.0)

        type_codes = self._ev_type_codes_per_agent.get(agent)
        if type_codes is not None and len(type_codes) > 0:
            array = np.concatenate([array, type_codes])

        return array.astype(np.float32)

    def _state_array(self) -> np.ndarray:
        state = np.asarray(self.env.state(), dtype=np.float32).reshape(-1)

        if self.normalize_observations:
            state = np.nan_to_num(state, nan=0.0, posinf=1.0, neginf=0.0)
            # WP-ALG item 5: the critic-only extras keep their bounds (a day peak above the no-control mean is > 1).
            space = self.ctde_share_observation_space[0] if getattr(self, "ctde_share_observation_space", None) else None
            if space is not None and space.shape == state.shape:
                state = np.clip(state, space.low, space.high)
            else:
                state = np.clip(state, 0.0, 1.0)

        return state.astype(np.float32)

    def padded_observations(self, observations: Mapping[str, np.ndarray]) -> List[np.ndarray]:
        return [
            _pad(self._observation_array_for_agent(agent, observations[agent]), self.max_observation_dim)
            for agent in self.agents
        ]

    def ctde_state(self) -> np.ndarray:
        return self._state_array()

    def repeated_ctde_state(self) -> List[np.ndarray]:
        state = self.ctde_state()
        return [state.copy() for _ in self.agents]

    def padded_joint_observation(self, observations: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.concatenate(self.padded_observations(observations)).astype(np.float32, copy=False)

    def repeated_padded_joint_observation(self, observations: Mapping[str, np.ndarray]) -> List[np.ndarray]:
        state = self.padded_joint_observation(observations)
        return [state.copy() for _ in self.agents]

    def _continuous_action_for_agent(self, agent: str, action: Sequence[float] | np.ndarray) -> np.ndarray:
        dim = self.action_dims[agent]
        action_array = np.asarray(action, dtype=np.float32).reshape(-1)[:dim]
        space = cast(spaces.Box, self._act_spaces[agent])
        return np.clip(action_array, np.asarray(space.low).reshape(-1), np.asarray(space.high).reshape(-1)).astype(np.float32)

    def _discrete_index(self, action: object) -> int:
        array = np.asarray(action)

        if array.ndim == 0 or array.size == 1:
            return int(array.reshape(-1)[0])

        return int(np.argmax(array.reshape(-1)))

    def grid_action_map(self) -> Dict[str, List[Dict[str, Any]]]:
        """D-M3-9: each branch of every agent, the equipment it drives and its levels."""
        return {agent: [{'branch': k, 'equipment': self.action_names_by_agent[agent][k],
                         'levels': [float(v) for v in self.action_grid.levels(i, k)]}
                        for k in range(self.action_grid.branches[i])]
                for i, agent in enumerate(self.agents)}

    def discrete_action_map(self) -> Dict[str, List[Dict[str, Any]]]:
        """Valid discrete actions of every agent with the equipment each one moves (D03)."""
        if self.discrete_action_mode == "grid":
            return self.grid_action_map()
        table = np.asarray(self.discrete_action_table)
        mapping: Dict[str, List[Dict[str, Any]]] = {}
        for agent, rows in self.discrete_action_rows_by_agent.items():
            names = self.action_names_by_agent[agent]
            entries = []
            for local, row in enumerate(rows):
                moved = np.flatnonzero(table[row])
                dim = int(moved[0]) if moved.size else None
                # SPEC-015 D-M3-72 (M-2): 'index' is the row of the shared table; 'local_index' is what MAAC emits.
                entries.append({'index': int(row), 'local_index': local,
                                'equipment': None if dim is None else names[dim],
                                'value': 0.0 if dim is None else float(table[row, dim])})
            mapping[agent] = entries
        return mapping

    def continuous_action_map(self) -> Dict[str, List[Dict[str, Any]]]:
        """Padded continuous outputs of every agent and the equipment each one drives (D03).

        Outputs beyond the building's own actuators have no equipment: they are inert, the
        adapter drops them, and the map declares them so every attempt records them.
        """
        mapping: Dict[str, List[Dict[str, Any]]] = {}
        for agent in self.agents:
            names = self.action_names_by_agent[agent]
            mapping[agent] = [
                {'index': index, 'equipment': names[index] if index < len(names) else None,
                 'inert': index >= len(names)}
                for index in range(self.max_action_dim)
            ]
        return mapping

    def discrete_to_continuous(self, agent: str, action: object) -> np.ndarray:
        if self.discrete_action_mode == "grid":   # one level index per branch (D-M3-9)
            return self.action_grid.decode(self._agent_index_map[agent], action).astype(np.float32)
        # SPEC-015 D-M3-72 (M-4): an index outside the agent's valid rows (a padded actuator, or beyond the table)
        # is refused; a modulo used to wrap it into some other action without a word.
        index = self._discrete_index(action)
        if index not in self.discrete_action_rows_by_agent[agent]:
            raise ValueError(f"{index} is not a valid discrete action of {agent} "
                             f"(valid rows {self.discrete_action_rows_by_agent[agent]})")
        return self._continuous_action_for_agent(agent, self.discrete_action_table[index])

    # D-M3-33(2): BESS levels -1/-0.25/0/0.25/1 (D-V6-66) need a [-1, 1] channel; no silent fallback.
    def _check_bess_levels(self) -> None:
        """WP-ALG audit B7: the uneven BESS levels (D-V6-66) apply only to a [-1, 1] BESS channel; for any other range
        ActionGrid falls back to evenly spaced levels without a word. A grid run refuses that silent change.

        With a uniform policy output over [-1, 1] and nearest-level rounding, the BESS levels -1, -0.25, 0, 0.25 and 1
        (midpoints -0.625, -0.125, 0.125, 0.625) receive 18.75 %, 25 %, 12.5 %, 25 % and 18.75 % of the range; the
        evenly spaced channels 12.5 %, 25 %, 25 %, 25 % and 12.5 %.
        """
        from citylearn.v3.action_grid import BESS_ACTION_NAME
        uses_grid = bool(getattr(self, "action_grid_round", False)) or self.discrete_action_mode == "grid"
        if not uses_grid:
            return
        for agent in self.agents:
            space = cast(spaces.Box, self._act_spaces[agent])
            low = np.asarray(space.low, dtype=np.float64).reshape(-1)
            high = np.asarray(space.high, dtype=np.float64).reshape(-1)
            for index, name in enumerate(self.action_names_by_agent[agent]):
                if name == BESS_ACTION_NAME and not (np.isclose(low[index], -1.0) and np.isclose(high[index], 1.0)):
                    raise ValueError(
                        f"{agent}: the BESS channel spans [{low[index]}, {high[index]}], not [-1, 1]; ActionGrid would "
                        "use evenly spaced levels instead of BESS_LEVELS (SPEC-016 D-V6-66)")

    # D-M3-33(1): a' = low + (clip(a)+1)/2*(high-low) before the grid.
    def policy_action_to_env(self, agent: str, action: Sequence[float] | np.ndarray) -> np.ndarray:
        """WP-ALG (Dec-POMDP audit 2026-12-04): map a [-1, 1] policy output onto each channel's real bounds.

        HAPPO and MATD3 act in the declared continuous_action_space [-1, 1]; an equipment whose range is [0, 1]
        (air conditioning, motorcycle and mototaxi sockets) used to be clipped, so half of the policy range fell
        on level 0 while MAAC samples its 5 levels uniformly. a' = low + (a + 1) / 2 (high - low), then the grid.
        """
        dim = self.action_dims[agent]
        space = cast(spaces.Box, self._act_spaces[agent])
        low = np.asarray(space.low, dtype=np.float64).reshape(-1)
        high = np.asarray(space.high, dtype=np.float64).reshape(-1)
        unit = np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[:dim], -1.0, 1.0)
        return (low + (unit + 1.0) * 0.5 * (high - low)).astype(np.float32)

    def step_continuous(self, actions: Sequence[Sequence[float]]):
        action_dict = {
            agent: self._continuous_action_for_agent(agent, self.policy_action_to_env(agent, actions[i]))
            for i, agent in enumerate(self.agents)
        }
        # WP-ALG item 2: the trace keeps the requested action (policy output in the channel's units) beside the one
        # sent to the simulator (after the grid and the bounds); CityLearnDecPOMDPEnv does not expose the action
        # finally applied after the charger, thermostat and SOC limits.
        self._last_requested_actions = {agent: value.copy() for agent, value in action_dict.items()}
        if self.action_grid_round:              # D-M3-7: HAPPO and MATD3 act on the same levels
            action_dict = {agent: self.action_grid.round(self._agent_index_map[agent], value).astype(np.float32)
                           for agent, value in action_dict.items()}
        self._remember_sent_actions(action_dict)
        return self._step(action_dict)

    # SPEC-015 D-M3-42: actions already in each channel's units (RBC, no-storage reference, trace replay).
    def step_env_units(self, actions: Sequence[Sequence[float]]):
        """Step actions given in each channel's own units, without the [-1, 1] policy rescale of D-M3-33(1).

        For the reference controllers (uc3m policy_inference RbcPolicy and NoStorageReferencePolicy: the as-billed
        air conditioning is a fraction in [0, 1], an idle socket is 0) and for replays of the sent action columns.
        Exactly what step_continuous did before the rescale (HEAD 32a2c989, CityLearn 15e105a0): clip to the channel
        bounds, the grid if action_grid_round is on, then _step. step_continuous stays the path of HAPPO and MATD3.
        """
        action_dict = {
            agent: self._continuous_action_for_agent(agent, actions[i])
            for i, agent in enumerate(self.agents)
        }
        self._last_requested_actions = {agent: value.copy() for agent, value in action_dict.items()}
        if self.action_grid_round:              # D-M3-7
            action_dict = {agent: self.action_grid.round(self._agent_index_map[agent], value).astype(np.float32)
                           for agent, value in action_dict.items()}
        self._remember_sent_actions(action_dict)
        return self._step(action_dict)

    def step_discrete(self, actions: Sequence[object]):
        action_dict = {
            agent: self.discrete_to_continuous(agent, actions[i])
            for i, agent in enumerate(self.agents)
        }
        self._last_requested_actions = {agent: np.asarray(value).copy() for agent, value in action_dict.items()}
        self._remember_sent_actions(action_dict)
        return self._step(action_dict)

    def _remember_sent_actions(self, action_dict: Mapping[str, np.ndarray]) -> None:
        """SPEC-015 D-M3-42 (audit M4): a copy of the actions the environment receives at this step, kept just
        before _step so the trace reads what CityLearnDecPOMDPEnv.step gets (after the clip and the grid)."""
        self._last_sent_actions = {agent: np.asarray(value, dtype=np.float32).copy()
                                   for agent, value in action_dict.items()}

    def _step(self, action_dict: Mapping[str, np.ndarray]):
        self._clear_current_step_device_consumption()
        observations, rewards, terminations, truncations, infos = self.env.step(action_dict)
        self._last_observations = {
            agent: self._observation_array_for_agent(agent, observations[agent])
            for agent in self.agents
        }
        dones = {
            agent: bool(terminations.get(agent, False) or truncations.get(agent, False))
            for agent in self.agents
        }
        self._record_step(action_dict, observations, rewards, dones, infos)
        return self._last_observations, rewards, dones, infos

    def _clear_current_step_device_consumption(self) -> None:
        citylearn_env = self._core_env()

        for building in getattr(citylearn_env, "buildings", []) or []:
            for attribute in (
                "cooling_device",
                "heating_device",
                "dhw_device",
                "non_shiftable_load_device",
                "electrical_storage",
            ):
                self._set_device_electricity_consumption(getattr(building, attribute, None), 0.0)

            for charger in getattr(building, "electric_vehicle_chargers", []) or []:
                self._set_device_electricity_consumption(charger, 0.0)

            for washing_machine in getattr(building, "washing_machines", []) or []:
                self._set_device_electricity_consumption(washing_machine, 0.0)

    @staticmethod
    def _set_device_electricity_consumption(device, value: float) -> None:
        setter = getattr(device, "set_electricity_consumption", None)

        if setter is None:
            return

        try:
            setter(value, enforce_polarity=False)
        except TypeError:
            setter(value)

    def _objective_env(self):
        return self._cached_objective_env

    def _core_env(self):
        return self._cached_core_env

    def _building_for_agent(self, citylearn_env, agent: str):
        buildings = list(getattr(citylearn_env, "buildings", []) or [])
        agent_index = self._agent_index_map.get(agent, 0)
        return buildings[agent_index] if agent_index < len(buildings) else None

    def _building_step_metrics(self, building, time_step: int) -> Dict[str, Any]:
        if building is None:
            return {}

        net = _series_value(building, "net_electricity_consumption", time_step)
        net_without_storage = _series_value(building, "net_electricity_consumption_without_storage", time_step)
        solar = _series_value(building, "solar_generation", time_step)
        storage = getattr(building, "electrical_storage", None)
        ev_consumption = 0.0
        ev_has_value = False

        for charger in getattr(building, "electric_vehicle_chargers", []) or []:
            value = _series_value(charger, "electricity_consumption", time_step)

            if value is not None:
                ev_has_value = True
                ev_consumption += value

        metrics = {
            "net_electricity_consumption_kwh": net,
            "grid_import_kwh": None if net is None else max(net, 0.0),
            "grid_export_kwh": None if net is None else max(-net, 0.0),
            "net_electricity_consumption_without_storage_kwh": net_without_storage,
            "net_electricity_consumption_cost": _series_value(building, "net_electricity_consumption_cost", time_step),
            "net_electricity_consumption_emission": _series_value(building, "net_electricity_consumption_emission", time_step),
            "solar_generation_raw_kwh": solar,
            "pv_generation_kwh": None if solar is None else max(-solar, 0.0),
            "pv_export_kwh": None if net is None or solar is None else min(max(-solar, 0.0), max(-net, 0.0)),
            "electrical_storage_soc": _series_value(storage, "soc", time_step) if storage is not None else None,
            "electrical_storage_energy_balance_kwh": _series_value(storage, "energy_balance", time_step) if storage is not None else None,
            "electrical_storage_electricity_consumption_kwh": _series_value(building, "electrical_storage_electricity_consumption", time_step),
            "ev_electricity_consumption_kwh": ev_consumption if ev_has_value else None,
            "ev_charge_kwh": max(ev_consumption, 0.0) if ev_has_value else None,
            "ev_v2g_export_kwh": max(-ev_consumption, 0.0) if ev_has_value else None,
            "electricity_price": _series_value(getattr(building, "pricing", None), "electricity_pricing", time_step),
            "carbon_intensity": _series_value(getattr(building, "carbon_intensity", None), "carbon_intensity", time_step),
        }
        return metrics

    # D-M3-33(3): applied__* trace from CityLearnDecPOMDPEnv.applied_actions.
    def _applied_action(self, agent: str, infos) -> Optional[np.ndarray]:
        """The applied action of the last step: from the step infos, else from the Dec-POMDP env (None if neither)."""
        info = infos.get(agent, {}) if isinstance(infos, Mapping) else {}
        applied = info.get("applied_action") if isinstance(info, Mapping) else None
        if applied is None and hasattr(self.env, "applied_actions"):
            applied = self.env.applied_actions(agent)
        return None if applied is None else np.asarray(applied, dtype=float).reshape(-1)

    def _named_action_values(self, agent: str, action: np.ndarray, prefix: str = "action") -> Dict[str, Any]:
        output: Dict[str, Any] = {}

        for index, value in enumerate(action):
            if index >= len(self.action_names_by_agent.get(agent, [])):
                continue

            name = self.action_names_by_agent[agent][index]
            column = f"{prefix}__{_slug_name(name)}"
            if column in output:
                column = f"{column}_{index}"
            output[column] = _as_float(value)

        return output

    def _selected_observation_values(self, agent: str, observation: np.ndarray) -> Dict[str, Any]:
        output: Dict[str, Any] = {}
        names = self.observation_names_by_agent.get(agent, [])

        for index, value in enumerate(observation):
            if index >= len(names):
                continue

            name = names[index]
            normalized_name = str(name)
            if (
                normalized_name not in KEY_OBSERVATION_NAMES
                and "electric_vehicle" not in normalized_name
                and not normalized_name.startswith("charging_")
            ):
                continue

            column = f"observation__{_slug_name(normalized_name)}"
            if column in output:
                column = f"{column}_{index}"
            output[column] = _as_float(value)

        return output

    def _record_step(self, action_dict, observations, rewards, dones, infos) -> None:
        # Fast path for non-persisting rollout workers (HAPPO SubprocVecEnv rank>0:
        # live_progress_path is None -> _incremental_enabled is False). Their
        # timeseries/trace records are never flushed to disk nor read by the main
        # process, so all per-step bookkeeping here is dead work that steals CPU from
        # the single-thread env.step (the throughput bottleneck). Only advance
        # global_step to keep the worker's episode counter consistent. Convergence-
        # neutral: rewards returned to the runner come from env.step(), not from here.
        if not self._incremental_enabled:
            self.global_step += 1
            return

        episode_length = max(int(self.episode_time_steps), 1)
        episode = int(self.global_step // episode_length)
        episode_step = int(self.global_step % episode_length)
        citylearn_env = self._core_env()
        # SPEC-015 D-M3-57 (factura_v26 pilot, 2026-12-08): CityLearn advances env.time_step at the end of step()
        # (runtime.next_time_step), so the hour just simulated is time_step - 1. Reading time_step itself took the
        # next, not yet simulated hour and left grid import, EV charge and SOC at 0 in the trace and the timeseries.
        current = getattr(citylearn_env, "time_step", None)
        time_step = episode_step if current is None else max(int(current) - 1, 0)
        reward_values = [_as_float(rewards.get(agent)) for agent in self.agents]
        reward_values = [value for value in reward_values if value is not None]
        all_done = bool(all(dones.values())) if dones else False
        timeseries_row = {
            "global_step": self.global_step,
            "episode": episode,
            "episode_step": episode_step,
            "reset_count": self.reset_count,
            "time_step": time_step,
            "scenario": self.scenario,
            "algorithm": self.algorithm,
            "reward_function": self.reward_metadata.get("function"),
            "reward_profile": self.reward_metadata.get("profile", {}).get("profile_name")
            if isinstance(self.reward_metadata.get("profile"), Mapping)
            else self.reward_metadata.get("profile"),
            "reward_axis_weights": self.reward_metadata.get("axis_weights"),
            "reward_sum": None if not reward_values else float(np.sum(reward_values)),
            "reward_mean": None if not reward_values else float(np.mean(reward_values)),
            "all_done": all_done,
            "district_net_electricity_consumption": _district_current_scalar(citylearn_env, "net_electricity_consumption", time_step),
            "district_net_electricity_consumption_without_storage": _district_current_scalar(citylearn_env, "net_electricity_consumption_without_storage", time_step),
            "district_net_electricity_consumption_cost": _district_current_scalar(citylearn_env, "net_electricity_consumption_cost", time_step),
            "district_net_electricity_consumption_emission": _district_current_scalar(citylearn_env, "net_electricity_consumption_emission", time_step),
            "electricity_price_mean": _mean_current_building_signal(citylearn_env, "pricing", "electricity_pricing", time_step),
            "carbon_intensity_mean": _mean_current_building_signal(citylearn_env, "carbon_intensity", "carbon_intensity", time_step),
        }
        self.timeseries_records.append(timeseries_row)
        self._update_reward_accumulators(episode, timeseries_row)
        self._write_live_progress(timeseries_row)

        record_trace = (
            self.trace_record_interval > 0
            and (self.global_step % self.trace_record_interval == 0 or all_done)
        )

        if record_trace:
            state_stats = _compact_array_stats(self.ctde_state())
            for agent in self.agents:
                action = np.asarray(action_dict.get(agent, []), dtype=float).reshape(-1)
                observation = np.asarray(observations.get(agent, []), dtype=float).reshape(-1)
                action_stats = _compact_array_stats(action)
                observation_stats = _compact_array_stats(observation)
                row = {
                    "global_step": self.global_step,
                    "episode": episode,
                    "episode_step": episode_step,
                    "time_step": time_step,
                    "scenario": self.scenario,
                    "algorithm": self.algorithm,
                    "reward_function": self.reward_metadata.get("function"),
                    "reward_profile": timeseries_row.get("reward_profile"),
                    "agent": agent,
                    "agent_index": self._agent_index_map[agent],
                    "state_dim": int(self.state_dim),
                    "state_mean": state_stats["mean"],
                    "state_min": state_stats["min"],
                    "state_max": state_stats["max"],
                    "state_l2": state_stats["l2"],
                    "reward": _as_float(rewards.get(agent)),
                    "done": bool(dones.get(agent, False)),
                    "action_dim": int(action.size),
                    "action_mean": action_stats["mean"],
                    "action_min": action_stats["min"],
                    "action_max": action_stats["max"],
                    "action_l2": action_stats["l2"],
                    "observation_dim": int(observation.size),
                    "observation_mean": observation_stats["mean"],
                    "observation_min": observation_stats["min"],
                    "observation_max": observation_stats["max"],
                    "observation_l2": observation_stats["l2"],
                }
                row.update(self._building_step_metrics(self._building_for_agent(citylearn_env, agent), time_step))

                if self.trace_detail == "full":
                    row.update(self._named_action_values(agent, action))
                    requested = (getattr(self, "_last_requested_actions", None) or {}).get(agent)
                    if requested is not None:
                        row.update(self._named_action_values(
                            agent, np.asarray(requested, dtype=float).reshape(-1), prefix="requested"))
                    # WP-ENV 2026-12-04: the action the building really applied after the SOC, charger, nominal power
                    # and thermostat limits (CityLearnDecPOMDPEnv.applied_actions, infos[agent]["applied_action"]),
                    # in action_names order, in [-1, 1], NaN for equipment without a power scale.
                    applied = self._applied_action(agent, infos)
                    if applied is not None:
                        row.update(self._named_action_values(agent, applied, prefix="applied"))
                    row.update(self._selected_observation_values(agent, observation))

                    for idx, value in enumerate(action[: self.max_action_dim]):
                        row[f"action_{idx}"] = _as_float(value)

                info = dict(infos.get(agent, {})) if isinstance(infos, Mapping) else {}
                if "individual_reward" in info:
                    row["individual_reward"] = _as_float(info["individual_reward"])

                self.trace_records.append(row)

            # SPEC-015 D-M3-20: one 8760-step episode is ~149k trace rows (~6 GiB as dicts); write them in
            # blocks inside the episode too. A resume drops the rows of an unfinished episode from the file
            # (rewind to the checkpoint size, or the episode filter of preload_resume_artifacts).
            if self._incremental_enabled and len(self.trace_records) >= TRACE_FLUSH_ROWS:
                self._flush_trace_records()

        if timeseries_row.get("all_done") is True:
            self._capture_completed_episode_snapshot(timeseries_row)
            self._flush_incremental_artifacts()
        elif int(timeseries_row.get("episode_step") or 0) >= episode_length - 1:
            # HAPPO/CityLearn year episodes often omit all_done on the true final step
            # (8759/8760). Without this flush, timeseries.csv on Drive stops one step
            # short and cell 2.1b reports target-1 completed (the 49/50 resume loop).
            self.completed_episode_count = max(
                self.completed_episode_count,
                int(timeseries_row.get("episode") or 0) + 1,
            )
            self._flush_incremental_artifacts()

        self.global_step += 1

    def _capture_completed_episode_snapshot(self, timeseries_row: Mapping[str, Any]) -> None:
        """Snapshot official KPIs before backend wrappers reset the environment."""

        self.completed_episode_count += 1
        self.last_completed_episode = _as_int(timeseries_row.get("episode"))
        self.last_completed_global_step = _as_int(timeseries_row.get("global_step"))
        self.last_completed_time_step = _as_int(timeseries_row.get("time_step"))

        try:
            from citylearn.v3.objectives import evaluate_objectives

            objective_env = self._objective_env()
            self.last_completed_objectives = dict(evaluate_objectives(objective_env))

            frame = None
            if hasattr(objective_env, "get_kpi_frame"):
                frame = objective_env.get_kpi_frame()
            else:
                evaluate_v2 = getattr(objective_env, "evaluate_v2", None)
                nested_evaluate_v2 = getattr(getattr(objective_env, "env", None), "evaluate_v2", None)
                if callable(evaluate_v2):
                    frame = evaluate_v2()
                elif callable(nested_evaluate_v2):
                    frame = nested_evaluate_v2()

            self.last_completed_kpi_frame_rows = _dataframe_like_rows(frame)
            self.last_completed_snapshot_error = None
        except Exception as exc:  # pragma: no cover - defensive reporting fallback
            self.last_completed_snapshot_error = str(exc)

    def _write_live_progress(self, timeseries_row: Mapping[str, Any]) -> None:
        if self.live_progress_path is None:
            return

        # Always emit a snapshot on the episode boundary (all_done or the final env step).
        # The final step (episode_step = episode_len - 1) is almost never a multiple of
        # live_progress_interval, which previously left the dashboard stuck at 8460/8760.
        episode_length = max(int(self.episode_time_steps), 1)
        ep_step = int(timeseries_row.get("episode_step") or 0)
        is_episode_boundary = bool(timeseries_row.get("all_done")) or ep_step >= episode_length - 1
        # Use episode_step (not global_step) so resumed jobs (e.g. ep 49 -> gs=428040)
        # do not spuriously flush live_progress at ep_step 60 when 428100 % 300 == 0.
        if (
            not is_episode_boundary
            and ep_step % self.live_progress_interval != 0
        ):
            return

        episode = int(timeseries_row.get("episode", 0))
        episode_steps_recorded = self._episode_reward_counts.get(episode, 0)
        episode_return_cumulative = self._episode_reward_sums.get(episode)
        episode_reward_mean_sum = self._episode_reward_mean_sums.get(episode)
        episode_reward_mean_count = self._episode_reward_mean_counts.get(episode, 0)
        episode_reward_mean_cumulative = (
            None
            if episode_reward_mean_sum is None or episode_reward_mean_count == 0
            else float(episode_reward_mean_sum / episode_reward_mean_count)
        )
        total_reward_mean_cumulative = (
            None
            if self._total_reward_mean_count == 0
            else float(self._total_reward_mean_sum / self._total_reward_mean_count)
        )

        _reward_fn = getattr(self._core_env(), "reward_function", None)
        _breakdown = getattr(_reward_fn, "_last_component_breakdown", {})
        _comps = _breakdown.get("components") or []
        _cstats: Dict[str, Any] = {}
        if _comps:
            for _k in (
                "flex",
                "carbon",
                "cost",
                "weighted_flex",
                "weighted_carbon",
                "weighted_cost",
                "effective_flex_share",
                "effective_carbon_share",
                "effective_cost_share",
                "ev",
            ):
                _vals = [c.get(_k, 0.0) for c in _comps if _k in c]
                if _vals:
                    _cstats[f"reward_component_{_k}_mean"] = float(np.mean(_vals))

        global_step = int(timeseries_row["global_step"])
        now_mono = time.monotonic()
        fps: Optional[float] = self._live_fps_ema
        if self._live_fps_last_step is not None and self._live_fps_last_mono is not None:
            step_delta = global_step - self._live_fps_last_step
            time_delta = now_mono - self._live_fps_last_mono
            if step_delta > 0 and time_delta > 0.05:
                instant_fps = step_delta / time_delta
                if self._live_fps_ema is None:
                    self._live_fps_ema = instant_fps
                else:
                    self._live_fps_ema = 0.65 * self._live_fps_ema + 0.35 * instant_fps
                fps = self._live_fps_ema
        self._live_fps_last_step = global_step
        self._live_fps_last_mono = now_mono

        payload = {
            "global_step": global_step,
            "episode": int(timeseries_row["episode"]),
            "episode_step": int(timeseries_row["episode_step"]),
            "time_step": int(timeseries_row["time_step"]),
            "completed_episode_count": int(self.completed_episode_count),
            "scenario": self.scenario,
            "algorithm": self.algorithm,
            "reward_function": self.reward_metadata.get("function"),
            "reward_profile": timeseries_row.get("reward_profile"),
            "reward_axis_weights": self.reward_metadata.get("axis_weights"),
            "instant_reward_sum": timeseries_row.get("reward_sum"),
            "instant_reward_mean": timeseries_row.get("reward_mean"),
            "reward_sum": timeseries_row.get("reward_sum"),
            "reward_mean": timeseries_row.get("reward_mean"),
            "reward_sum_semantics": "instant_step_sum_kept_for_backward_compatibility",
            "reward_mean_semantics": "instant_step_mean_kept_for_backward_compatibility",
            "episode_return_cumulative": episode_return_cumulative,
            "episode_reward_mean_cumulative": episode_reward_mean_cumulative,
            "episode_steps_recorded": episode_steps_recorded,
            "total_return_cumulative": float(self._total_reward_sum) if self._total_reward_count else None,
            "total_reward_mean_cumulative": total_reward_mean_cumulative,
            "total_steps_recorded": self._total_reward_count,
            "district_net_electricity_consumption": timeseries_row.get("district_net_electricity_consumption"),
            "district_net_electricity_consumption_cost": timeseries_row.get("district_net_electricity_consumption_cost"),
            "district_net_electricity_consumption_emission": timeseries_row.get("district_net_electricity_consumption_emission"),
            "electricity_price_mean": timeseries_row.get("electricity_price_mean"),
            "carbon_intensity_mean": timeseries_row.get("carbon_intensity_mean"),
            "reward_component_flex_mean": _cstats.get("reward_component_flex_mean"),
            "reward_component_carbon_mean": _cstats.get("reward_component_carbon_mean"),
            "reward_component_cost_mean": _cstats.get("reward_component_cost_mean"),
            "reward_component_weighted_flex_mean": _cstats.get("reward_component_weighted_flex_mean"),
            "reward_component_weighted_carbon_mean": _cstats.get("reward_component_weighted_carbon_mean"),
            "reward_component_weighted_cost_mean": _cstats.get("reward_component_weighted_cost_mean"),
            "reward_effective_flex_share_mean": _cstats.get("reward_component_effective_flex_share_mean"),
            "reward_effective_carbon_share_mean": _cstats.get("reward_component_effective_carbon_share_mean"),
            "reward_effective_cost_share_mean": _cstats.get("reward_component_effective_cost_share_mean"),
            "reward_effective_share_scope": _breakdown.get("effective_share_scope"),
            "reward_component_ev_mean": _cstats.get("reward_component_ev_mean"),
            "reward_team_reward": _breakdown.get("team_reward"),
            "reward_district_import_kwh": _breakdown.get("district_import"),
            "fps": fps,
            "mean_return": episode_reward_mean_cumulative,
            "episode_time_steps": self.episode_time_steps,
            "live_status": "env_step",
            "live_status_updated_at": datetime.now(timezone.utc).isoformat(),
            "backend_training_active": False,
            "live_progress_semantics": (
                "global_step changes only when CityLearn advances the environment; "
                "heartbeat fields change while an external backend is updating neural networks."
            ),
        }
        # Episode boundary: episode_step is 0-indexed (last step = episode_len - 1, e.g.
        # 8759), and completed_episode_count is incremented AFTER this write. Present a
        # clean N/N (full step bar) and count the just-finished episode so the dashboard
        # renders 100% at completion instead of e.g. 8759/8760 or 8460/8760.
        if is_episode_boundary:
            payload["episode_step"] = episode_length
            finished_episodes = int(timeseries_row.get("episode") or 0) + 1
            payload["completed_episode_count"] = max(
                int(self.completed_episode_count) + (1 if timeseries_row.get("all_done") else 0),
                finished_episodes,
            )
            payload["episode_steps_recorded"] = episode_length
        self._atomic_write_live_payload(payload)

    def finalize_training_session(self, *, target_episodes: Optional[int] = None) -> Dict[str, Any]:
        """Flush pending incremental rows and write a truthful completion snapshot."""
        summary: Dict[str, Any] = {
            "completed_episodes": int(self.completed_episode_count),
            "target_episodes": target_episodes,
            "timeseries_rows_flushed": 0,
        }
        if not self._incremental_enabled:
            return summary

        episode_length = max(int(self.episode_time_steps), 1)
        completed_from_step = max(0, int((int(self.global_step) + 1) // episode_length))
        if target_episodes is not None:
            completed_from_step = min(completed_from_step, int(target_episodes))
        self.completed_episode_count = max(int(self.completed_episode_count), completed_from_step)
        summary["completed_episodes"] = int(self.completed_episode_count)

        self._flush_incremental_artifacts()
        summary["timeseries_rows_flushed"] = int(self._ts_flushed_count)

        if self.live_progress_path is not None:
            last_step = max(int(self.global_step), 0)
            ep_idx = max(0, int(last_step // episode_length))
            self._atomic_write_live_payload(
                {
                    "global_step": last_step,
                    "episode": ep_idx,
                    "episode_step": int(self.episode_time_steps),
                    "completed_episode_count": int(self.completed_episode_count),
                    "scenario": self.scenario,
                    "algorithm": self.algorithm,
                    "episode_time_steps": episode_length,
                    "live_status": "training_finalized",
                    "live_status_updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        flush_filesystem_buffers()
        return summary

    def write_live_heartbeat(self, *, stage: str, note: Optional[str] = None) -> None:
        """Refresh live_progress.json while external backends train between env steps."""

        if self.live_progress_path is None:
            return

        now = datetime.now(timezone.utc).isoformat()
        with self._live_progress_lock:
            payload: Dict[str, Any] = {}

            if self.live_progress_path.exists():
                try:
                    payload = json.loads(self.live_progress_path.read_text(encoding="utf-8"))
                except Exception:
                    payload = {}

            if not payload:
                episode_length = max(int(self.episode_time_steps), 1)
                last_recorded_step = max(int(self.global_step) - 1, 0)
                payload = {
                    "global_step": last_recorded_step,
                    "episode": int(last_recorded_step // episode_length),
                    "episode_step": int(last_recorded_step % episode_length),
                    "time_step": int(last_recorded_step % episode_length),
                    "scenario": self.scenario,
                    "algorithm": self.algorithm,
                    "reward_function": self.reward_metadata.get("function"),
                    "reward_profile": self.reward_metadata.get("profile", {}).get("profile_name")
                    if isinstance(self.reward_metadata.get("profile"), Mapping)
                    else self.reward_metadata.get("profile"),
                    "reward_axis_weights": self.reward_metadata.get("axis_weights"),
                }

            payload["live_status"] = str(stage)
            payload["live_status_updated_at"] = now
            payload["backend_training_active"] = True
            payload["backend_training_heartbeat_count"] = int(payload.get("backend_training_heartbeat_count") or 0) + 1
            payload["live_progress_semantics"] = (
                "global_step changes only when CityLearn advances the environment; "
                "heartbeat fields change while an external backend is updating neural networks."
            )
            if note:
                payload["live_status_note"] = str(note)

            self._write_live_payload_locked(payload)

    def _atomic_write_live_payload(self, payload: Mapping[str, Any]) -> None:
        with self._live_progress_lock:
            self._write_live_payload_locked(payload)

    def _write_live_payload_locked(self, payload: Mapping[str, Any]) -> None:
        path = self.live_progress_path
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
        do_fsync = _live_progress_should_fsync(payload)
        fsync_file(tmp_path, allow_mydrive=do_fsync)

        try:
            tmp_path.replace(path)
        except PermissionError:
            try:
                path.unlink(missing_ok=True)
                tmp_path.replace(path)
            except PermissionError:
                tmp_path.unlink(missing_ok=True)
                return
        fsync_file(path, allow_mydrive=do_fsync)
        mirror = self._live_progress_mirror_path
        if mirror and str(Path(mirror).resolve()) != str(path.resolve()):
            try:
                mp = Path(mirror)
                mp.parent.mkdir(parents=True, exist_ok=True)
                mp.write_text(
                    json.dumps(payload, indent=2, sort_keys=True, default=str),
                    encoding="utf-8",
                )
            except Exception:
                pass

    def kpi_summary(self) -> Dict[str, Any]:
        return {
            "kpis": self.env.get_kpis(),
            "kpi_frame_shape": tuple(self.env.get_kpi_frame().shape),
        }


def open_action_map_adapter(report_candidate: Any, env_kwargs: Mapping[str, Any],
                            factory: Any = None) -> Tuple[Any, Any]:
    """The adapter that describes the schema's actions and the function that releases it.

    In process, the runner's own adapter (released with the runner). With SubprocVecEnv the parent has no adapter, so
    a probe adapter of the same schema is built; SPEC-015 D-M3-72 (M-1): the caller closes it as soon as it has read
    what it needs, so a whole district no longer stays in memory for the rest of the run.
    """
    live = getattr(report_candidate, "adapter", None)
    if live is not None:
        return live, (lambda: None)
    probe = (factory or CityLearnHARLEnv)(**dict(env_kwargs))
    return probe.adapter, probe.close


def probe_continuous_action_map(report_candidate: Any, env_kwargs: Mapping[str, Any],
                                factory: Any = None) -> Tuple[Dict[str, List[Dict[str, Any]]], List[str]]:
    """D03 action map of the schema and its agents; a probe adapter is closed once read (D-M3-72, M-1)."""
    adapter, release = open_action_map_adapter(report_candidate, env_kwargs, factory)
    try:
        return adapter.continuous_action_map(), list(adapter.agents)
    finally:
        release()


class CityLearnHARLEnv:
    """HARL ShareVecEnv-compatible CityLearn v3 adapter."""

    def __init__(self, **kwargs):
        self.adapter = CityLearnV3BackendAdapter(**kwargs)
        self.n_agents = self.adapter.n_agents
        self.observation_space = self.adapter.continuous_observation_space
        self.share_observation_space = self.adapter.ctde_share_observation_space
        self.action_space = self.adapter.continuous_action_space

    def seed(self, seed: int) -> None:
        self.adapter.seed(seed)

    def reset(self):
        obs = self.adapter.reset()
        return obs, self.adapter.repeated_ctde_state(), None

    def step(self, actions):
        observations, rewards, dones, infos = self.adapter.step_continuous(actions)
        obs = self.adapter.padded_observations(observations)
        # WP-ALG item 3: HARL's use_proper_time_limits (happo.yaml train) reads bad_transition; without it the end
        # of the split was a terminal state with no bootstrap.
        truncated = time_limit_truncations(dones)
        info_list = [
            {"agent": agent, **dict(infos.get(agent, {})), "bad_transition": bool(truncated.get(agent, False))}
            for agent in self.adapter.agents
        ]
        return (
            obs,
            self.adapter.repeated_ctde_state(),
            [[float(rewards[agent])] for agent in self.adapter.agents],
            [bool(dones[agent]) for agent in self.adapter.agents],
            info_list,
            None,
        )

    def close(self) -> None:
        self.adapter.close()


class CityLearnMAACVecEnv:
    """Single-thread MAAC-compatible discrete CityLearn v3 adapter."""

    def __init__(self, **kwargs):
        self.adapter = CityLearnV3BackendAdapter(**kwargs)
        self.num_envs = 1
        self.n_agents = self.adapter.n_agents
        self.observation_space = self.adapter.continuous_observation_space
        # D03: MAAC admits a different action size per agent, so each agent only has the actions of
        # its real equipment; its local index is translated to the row of the shared table.
        self.action_space = [
            spaces.Discrete(len(self.adapter.discrete_action_rows_by_agent[agent]))
            for agent in self.adapter.agents
        ]
        if self.adapter.discrete_action_mode == "grid":   # D-M3-9: one branch of levels per real equipment
            from citylearn.v3.action_grid import LEVELS
            self.action_space = [spaces.MultiDiscrete([LEVELS]*k) for k in self.adapter.action_grid.branches]

    def grid_indices(self, agent_index: int, action: object) -> np.ndarray:
        """Flat one-hot blocks of a MAAC multi-discrete action -> one level index per equipment."""
        from citylearn.v3.action_grid import LEVELS
        k = self.adapter.action_grid.branches[int(agent_index)]
        return np.asarray(action, dtype=np.float32).reshape(k, LEVELS).argmax(axis=1)

    def global_discrete_index(self, agent_index: int, action: object) -> int:
        rows = self.adapter.discrete_action_rows_by_agent[self.adapter.agents[int(agent_index)]]
        local = self.adapter._discrete_index(action)
        if not 0 <= local < len(rows):
            raise ValueError(f"MAAC action {local} outside the {len(rows)} actions of agent {agent_index}")
        return int(rows[local])

    def reset(self):
        return np.asarray([self.adapter.reset()], dtype=np.float32)

    def step(self, actions):
        if self.adapter.discrete_action_mode == "grid":
            env_actions = [self.grid_indices(i, action) for i, action in enumerate(actions[0])]
        else:
            env_actions = [self.global_discrete_index(i, action) for i, action in enumerate(actions[0])]
        observations, rewards, dones, infos = self.adapter.step_discrete(env_actions)
        obs = np.asarray([self.adapter.padded_observations(observations)], dtype=np.float32)
        reward_array = np.asarray(
            [[float(rewards[agent]) for agent in self.adapter.agents]],
            dtype=np.float32,
        )
        done_array = np.asarray(
            [[bool(dones[agent]) for agent in self.adapter.agents]],
            dtype=bool,
        )
        # WP-ALG item 3: the learner stores the end of the split as a time limit (terminal_flags).
        truncated = all(time_limit_truncations(dones).values()) and bool(done_array.all())
        return obs, reward_array, done_array, [{"citylearn_infos": infos, "bad_transition": truncated}]

    def close(self):
        self.adapter.close()


class CityLearnOffPolicyVecEnv:
    """Single-thread off-policy PyTorch MATD3-compatible CityLearn v3 adapter."""

    def __init__(self, **kwargs):
        self.adapter = CityLearnV3BackendAdapter(**kwargs)
        self.num_envs = 1
        self.num_agents = self.adapter.n_agents
        self.n_agents = self.adapter.n_agents
        self.observation_space = self.adapter.continuous_observation_space
        # WP-ALG item 5: the centralized critic reads the Dec-POMDP state() (as HAPPO's EP state), with its
        # critic-only day accumulators, instead of the runner's concatenation of the padded observations.
        self.share_observation_space = self.adapter.ctde_share_observation_space
        self.action_space = self.adapter.continuous_action_space

    def share_observation(self) -> np.ndarray:
        """[threads, state_dim] critic state of the current step (read by the off-policy MPE runner)."""
        return np.asarray([self.adapter.ctde_state()], dtype=np.float32)

    def reset(self):
        return np.asarray([self.adapter.reset()], dtype=np.float32)

    def step(self, actions):
        observations, rewards, dones, infos = self.adapter.step_continuous(actions[0])
        obs = np.asarray([self.adapter.padded_observations(observations)], dtype=np.float32)
        reward_array = np.asarray(
            [[float(rewards[agent]) for agent in self.adapter.agents]],
            dtype=np.float32,
        )
        done_array = np.asarray(
            [[bool(dones[agent]) for agent in self.adapter.agents]],
            dtype=bool,
        )
        # WP-ALG item 3: the learner stores the end of the split as a time limit (terminal_flags).
        truncated = all(time_limit_truncations(dones).values()) and bool(done_array.all())
        return obs, reward_array, done_array, [{"citylearn_infos": infos, "bad_transition": truncated}]

    def close(self):
        self.adapter.close()


class NoOpLogger:
    def add_scalar(self, *args, **kwargs):
        return None

    def add_scalars(self, *args, **kwargs):
        return None

    def export_scalars_to_json(self, *args, **kwargs):
        return None

    def close(self):
        return None


class FiniteTensorBoardWriter:
    """SummaryWriter guard that skips non-finite scalar values and audits them."""

    def __init__(self, writer, audit_path: Optional[Path] = None):
        self.writer = writer
        self.audit_path = Path(audit_path) if audit_path is not None else None
        self.skipped_count = 0
        if self.audit_path is not None:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)

    def _scalar(self, value):
        if isinstance(value, np.ndarray):
            if value.size != 1:
                return None
            value = value.reshape(-1)[0]
        elif hasattr(value, "detach"):
            try:
                detached = value.detach()
                if hasattr(detached, "numel") and detached.numel() != 1:
                    return None
                value = detached.cpu().item()
            except Exception:
                return None

        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None

        return numeric if np.isfinite(numeric) else None

    def _audit_skip(self, tag: str, global_step, value) -> None:
        self.skipped_count += 1
        if self.audit_path is None:
            return
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tag": str(tag),
            "global_step": global_step,
            "value_repr": repr(value),
            "reason": "non_finite_tensorboard_scalar",
        }
        with self.audit_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def add_scalar(self, tag, scalar_value, global_step=None, *args, **kwargs):
        clean_value = self._scalar(scalar_value)
        if clean_value is None:
            self._audit_skip(str(tag), global_step, scalar_value)
            return None
        return self.writer.add_scalar(tag, clean_value, global_step, *args, **kwargs)

    def add_scalars(self, main_tag, tag_scalar_dict, global_step=None, *args, **kwargs):
        clean_values = {}
        for key, value in dict(tag_scalar_dict or {}).items():
            clean_value = self._scalar(value)
            tag = f"{main_tag}/{key}"
            if clean_value is None:
                self._audit_skip(tag, global_step, value)
            else:
                clean_values[key] = clean_value
        if not clean_values:
            return None
        return self.writer.add_scalars(main_tag, clean_values, global_step, *args, **kwargs)

    def export_scalars_to_json(self, *args, **kwargs):
        return self.writer.export_scalars_to_json(*args, **kwargs)

    def close(self):
        return self.writer.close()


def install_finite_optimizer_step_guard(
    optimizer_specs: Sequence[Mapping[str, Any]],
    audit_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Skip optimizer steps whose gradients contain NaN or Inf values."""

    import torch

    path = Path(audit_path) if audit_path is not None else None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)

    installed = 0
    seen_optimizers = set()

    def iter_named_parameters(spec: Mapping[str, Any]):
        module = spec.get("module")
        if module is not None and hasattr(module, "named_parameters"):
            yield from cast(Any, module).named_parameters()
            return

        parameters = spec.get("parameters")
        if parameters is None:
            return
        for index, parameter in enumerate(list(cast(Any, parameters))):
            yield f"parameter_{index}", parameter

    def audit_skip(owner: str, bad_gradients: Sequence[str]) -> None:
        if path is None:
            return
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "owner": owner,
            "bad_gradients": list(bad_gradients),
            "reason": "non_finite_gradient_optimizer_step_skipped",
        }
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")

    for spec in optimizer_specs:
        optimizer_obj = spec.get("optimizer")
        if optimizer_obj is None:
            continue
        optimizer: Any = optimizer_obj

        optimizer_id = id(optimizer)
        if optimizer_id in seen_optimizers or getattr(optimizer, "_citylearn_finite_guard_installed", False):
            continue

        owner = str(spec.get("owner") or f"optimizer_{installed}")
        parameters = list(iter_named_parameters(spec))
        if not parameters:
            continue

        seen_optimizers.add(optimizer_id)
        original_step = optimizer.step

        def guarded_step(
            *args,
            _owner=owner,
            _parameters=parameters,
            _optimizer=optimizer,
            _original_step=original_step,
            **kwargs,
        ):
            bad_gradients = []
            for name, parameter in _parameters:
                gradient = getattr(parameter, "grad", None)
                if gradient is None:
                    continue
                try:
                    is_finite = bool(torch.isfinite(gradient.detach()).all().item())
                except Exception as exc:
                    bad_gradients.append(f"{name}:finite_check_error={exc!r}")
                    continue
                if not is_finite:
                    bad_gradients.append(str(name))

            if bad_gradients:
                try:
                    _optimizer.zero_grad(set_to_none=True)
                except TypeError:
                    _optimizer.zero_grad()
                audit_skip(_owner, bad_gradients)
                return None

            return _original_step(*args, **kwargs)

        optimizer.step = guarded_step
        optimizer._citylearn_finite_guard_installed = True
        installed += 1

    return {
        "installed_optimizers": installed,
        "audit_path": str(path) if path is not None else None,
    }


def install_harl_finite_optimizer_step_guard(runner, audit_path: Optional[Path] = None) -> Dict[str, Any]:
    """Skip HARL optimizer steps that contain non-finite gradients."""

    return install_finite_optimizer_step_guard(harl_optimizer_specs(runner), audit_path)


def harl_optimizer_specs(runner) -> List[Dict[str, Any]]:
    """Owner/module/optimizer triples for a HARL on-policy runner."""

    specs = []
    for agent_index, actor_policy in enumerate(getattr(runner, "actor", []) or []):
        specs.append(
            {
                "owner": f"actor_agent{agent_index}",
                "module": getattr(actor_policy, "actor", None),
                "optimizer": getattr(actor_policy, "actor_optimizer", None),
            }
        )

    critic_policy = getattr(runner, "critic", None)
    specs.append(
        {
            "owner": "critic",
            "module": getattr(critic_policy, "critic", None),
            "optimizer": getattr(critic_policy, "critic_optimizer", None),
        }
    )

    return specs
