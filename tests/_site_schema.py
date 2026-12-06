"""Schema of the configured site for the fork's integration tests (SPEC-016 D-V6-117).

The library has no default schema: the integration tests read the train split of the parent's configured dataset
(configs/experiments/iquitos.yaml dataset_root, splits/train_2023) and are skipped when it is not in this checkout.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/experiments/iquitos.yaml'
_DATASET = (yaml.safe_load(CONFIG.read_text(encoding='utf-8')) or {}).get('dataset_root') if CONFIG.exists() else None
SITE_SCHEMA = (ROOT / _DATASET / 'splits/train_2023/schema.json') if _DATASET else ROOT / 'missing'

needs_site_schema = pytest.mark.skipif(not SITE_SCHEMA.exists(),
                                       reason=f'configured dataset not in this checkout: {SITE_SCHEMA}')


def site_buildings() -> list:
    """Names of the site's buildings, in schema order (Building_0..n-1, SPEC-016 D-V6-74)."""
    return list(json.loads(SITE_SCHEMA.read_text(encoding='utf-8'))['buildings'])
