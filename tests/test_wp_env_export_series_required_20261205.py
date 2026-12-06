"""SPEC-016 D-V6-69: a schema that declares the export tariff as a series must carry that series.

Independent audit of 2026-12-05 (WP-ENV): the loader read ``electricity_export_pricing`` only when the pricing CSV
had it and otherwise fell back, without any warning, to net billing at the purchase price
(``export_tariff.NET_BILLING_RATIO``). That is the class of silent failure behind SPEC-015 D-M3-48, where a cache
dropped the column on resume. A schema with ``export_tariff: {mode: series, column: ...}`` and no such column is
now refused when the building is loaded.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / 'data/campaigns/iquitos_v6_trial27/dataset'


def _schema(building='Building_2', steps=48):
    accepted = DATASET.parent / 'dataset_acceptance.json'
    if not (DATASET / 'schema.json').exists() or not accepted.exists():
        pytest.skip('iquitos_v6_trial27 not in this checkout')
    if not json.loads(accepted.read_text(encoding='utf-8')).get('dataset_verified'):
        pytest.skip('iquitos_v6_trial27 is not verified')
    schema = json.loads((DATASET / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(DATASET)
    for name, entry in schema['buildings'].items():
        entry['include'] = name == building
    schema['simulation_start_time_step'] = 0
    schema['simulation_end_time_step'] = steps - 1
    schema['episode_time_steps'] = steps
    return schema


def test_the_current_dataset_declares_the_export_tariff_as_a_series_and_loads_it():
    from citylearn.citylearn import CityLearnEnv
    from citylearn.v3 import export_tariff

    schema = _schema()
    assert schema['export_tariff']['mode'] == 'series'
    env = CityLearnEnv(schema, central_agent=False)
    assert export_tariff.describe(env.buildings[0])['mode'] == 'series'


def test_a_declared_series_without_its_column_is_refused(tmp_path):
    from citylearn.citylearn import CityLearnEnv

    schema = _schema()
    entry = schema['buildings']['Building_2']
    pricing = pd.read_csv(DATASET / entry['pricing'])
    assert 'electricity_export_pricing' in pricing.columns
    stripped = tmp_path / 'pricing_without_export.csv'
    pricing.drop(columns=['electricity_export_pricing']).to_csv(stripped, index=False)
    entry['pricing'] = str(stripped)
    with pytest.raises(ValueError, match='electricity_export_pricing'):
        CityLearnEnv(schema, central_agent=False)
