"""Audit 2026-12-05 (SPEC-015 D-M3-48): the CSV cache of the v3 launchers must not keep a caller's in-place change.

loading.py popped ``electricity_export_pricing`` from the frame pd.read_csv returned; the cache had stored that same
frame, so its pickle lost the export tariff and a resumed process (iquitos_v6_trial15) settled exports at the
purchase price: its reward differed from the uninterrupted attempt (tests/contract/test_exact_resume_*.py).
"""
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import citylearn_v3_training_common as common  # noqa: E402


def test_a_caller_mutation_does_not_reach_the_cache(tmp_path, monkeypatch):
    csv = tmp_path/'pricing_0.csv'
    pd.DataFrame({'electricity_pricing': [0.2, 0.3], 'electricity_export_pricing': [0.05, 0.06]}).to_csv(csv,
                                                                                                         index=False)
    schema = tmp_path/'schema.json'
    schema.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(common, '_CSV_CACHE_DIR', tmp_path/'cache')
    with common._csv_read_cache(str(schema)):
        first = pd.read_csv(str(csv))
        first.pop('electricity_export_pricing')            # what loading.py used to do
        again = pd.read_csv(str(csv))
    assert 'electricity_export_pricing' in again.columns
    stored = pickle.load(open(next((tmp_path/'cache').glob('*.pkl')), 'rb'))
    assert list(stored[str(csv)].columns) == ['electricity_pricing', 'electricity_export_pricing']
    with common._csv_read_cache(str(schema)):              # a resumed process reads the pickle
        resumed = pd.read_csv(str(csv))
    assert resumed['electricity_export_pricing'].tolist() == [0.05, 0.06]


def test_the_loader_reads_the_export_column_without_mutating_the_frame():
    source = (ROOT/'citylearn/internal/loading.py').read_text(encoding='utf-8')
    assert "pricing.pop('electricity_export_pricing')" not in source
    assert "pricing.drop(columns=['electricity_export_pricing']" in source
