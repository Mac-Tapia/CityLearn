"""Audit 2026-12-15: the adapter read the EV type codes through an undefined name (``_resolved_schema``) inside a
blanket ``except``, so without class aggregation the codes were silently dropped. They now come from the run's
schema through ``ev_type_codes``; with class aggregation (SPEC-016 D-V6-49) every agent gets none."""
import inspect
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1]/"scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import citylearn_v3_training_common as common  # noqa: E402

SCHEMA = {'buildings': {'B0': {'chargers': {
    'c1': {'hardware': {'ev_type': 'moto_lineal'}}, 'c2': {'hardware': {'ev_type': 'mototaxi'}},
    'c3': {'hardware': {'ev_type': 'camioneta'}}, 'c4': {'hardware': {}}}}, 'B1': {}}}


def test_the_codes_follow_the_schema_without_aggregation():
    codes = common.ev_type_codes(SCHEMA, ['B0', 'B1'], aggregated=False)
    np.testing.assert_allclose(codes['B0'], [1/3, 2/3, 1.0, 1/3])
    assert codes['B1'].shape == (0,) and codes['B0'].dtype == np.float32


def test_class_aggregation_appends_no_code():
    codes = common.ev_type_codes(SCHEMA, ['B0', 'B1'], aggregated=True)
    assert all(value.shape == (0,) for value in codes.values())


def test_the_adapter_no_longer_reads_an_undefined_name_or_swallows_errors():
    source = inspect.getsource(common.CityLearnV3BackendAdapter.__init__)
    assert '_resolved_schema' not in source
    assert 'ev_type_codes(' in source and 'Path(schema_path)' in source
