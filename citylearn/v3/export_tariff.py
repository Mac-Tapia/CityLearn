# Decisions implemented here (governance/decision_traceability.yaml):
#   D-V6-69: export valued with the generation component (Osinergmin PEMP of Electro Oriente MT), never at the
#            purchase price; V2G with export is a design assumption without a legal basis in force
#   D-V6-67: carbon is not priced; an exported kWh displaces thermal generation at the constant carbon intensity
"""Export tariff of the grid connection: the price paid for energy exported to the grid (SPEC-016 D-V6-69).

V2G and PV can export (SPEC-016 D-V6-63). Each kWh of a step is settled with

    cost_t = E_t x import_price_t          when the net energy E_t >= 0 (import)
    cost_t = E_t x export_price_t          when E_t < 0 (export; negative cost, a credit)

The export price is, in order of precedence:

1. the series ``electricity_export_pricing`` (a column of the building's pricing CSV, [currency/kWh]), declared in
   the schema as ``export_tariff: {mode: series, column, series_source}``. iquitos_v6_trial15 writes it from
   tools/dataset/export_tariff_periods.yaml (owner, 2026-12-04: Osinergmin effective busbar price of Electro
   Oriente MT, 048-2025-OS/CD 30.71 and 070-2026-OS/CD 33.35 ctm S/kWh, converted with the dataset's PEN/USD).
   Scenario tariff modifications never change it;
2. ``export_price_ratio`` x the import price of the step, set by the schema (``export_tariff.price_ratio`` at the
   root or per building, with ``source``) or by the scenario (``ScenarioConfig.export_price_ratio`` with
   ``export_price_source``), only when there is no series.

A dataset that declares neither (trial14 and earlier) keeps net billing, ratio 1.0, declared by
``NET_BILLING_SOURCE`` (the rule of the owner's decision of 2026-11-01 for those datasets). Every setting carries its
provenance, published by ``describe``. Carbon is not priced: an exported kWh displaces the isolated grid's thermal
generation at the step's carbon intensity whatever its price (D-V6-67).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

NET_BILLING_RATIO = 1.0
NET_BILLING_SOURCE = ('legacy default of a schema without export_tariff (owner decision 2026-11-01, trial14 and '
                      'earlier): net billing, the exported kWh credited at the purchase price of the step. '
                      'iquitos_v6_trial15 declares its export price series instead (D-V6-69)')


def settle(net, import_price, export_price):
    """Cost of the net energy: import at the import price, export at the export price (arrays or scalars)."""
    net = np.asarray(net, dtype=float)
    return np.where(net >= 0.0, net*np.asarray(import_price, dtype=float), net*np.asarray(export_price, dtype=float))


def settle_scalar(net: float, import_price: float, export_price: float) -> float:
    return float(net*import_price if net >= 0.0 else net*export_price)


def configure(building, *, ratio: Optional[float] = None, series=None, source: Optional[str] = None) -> None:
    """Set the export tariff of a building; ``series`` is the full-length export price array (not sliced)."""
    if ratio is not None:
        ratio = float(ratio)
        if not np.isfinite(ratio) or ratio < 0.0:
            raise ValueError(f'export_price_ratio must be finite and >= 0, got {ratio!r}')
        building._export_price_ratio = ratio
    if series is not None:
        building._export_pricing_full = np.clip(np.asarray(series, dtype='float32'), 0.0, None)
    if ratio is not None or series is not None:
        if not str(source or '').strip():
            raise ValueError('an export tariff needs its provenance (source)')
        building._export_price_source = str(source)


def from_schema(entry: Optional[Mapping[str, Any]]) -> dict:
    """{'ratio', 'source'} of a schema ``export_tariff`` entry; a ratio without source is refused."""
    if not entry:
        return {}
    ratio = entry.get('price_ratio', entry.get('export_price_ratio'))
    source = entry.get('source')
    if ratio is not None and not str(source or '').strip():
        raise ValueError('schema export_tariff needs a source for its price_ratio')
    return {'ratio': ratio, 'source': source}


def ratio_of(building) -> float:
    return float(getattr(building, '_export_price_ratio', NET_BILLING_RATIO))


def source_of(building) -> str:
    return str(getattr(building, '_export_price_source', NET_BILLING_SOURCE))


def export_prices(building) -> np.ndarray:
    """Export price series of the building over its current pricing window (same slice as electricity_pricing)."""
    pricing = building.pricing
    full = getattr(building, '_export_pricing_full', None)
    if full is None:
        return np.asarray(pricing.electricity_pricing, dtype=float)*ratio_of(building)
    return np.asarray(pricing._slice_variable(full, pricing.start_time_step, pricing.end_time_step), dtype=float)


def describe(building) -> dict:
    return {'mode': 'series' if getattr(building, '_export_pricing_full', None) is not None else 'ratio',
            'export_price_ratio': ratio_of(building), 'source': source_of(building)}
