# Decisions implemented here (governance/decision_traceability.yaml):
#   D-V6-50: cost axis in thirds with the bill demand charge
#   D-V6-69: the exported energy is paid the export price (generation component), never the purchase price
#   D-V6-98: the public grid is observed; its export price of the step is a local observation (bill_export_usd_kwh)
#   D-V6-101: on a held-out split the observation bounds are the ones fitted on train
#   D-V6-110: the bound of the month block peak observation is also the one fitted on train
"""Bill state of each building for the v3 reward and observations (SPEC-016 D-V6-8, FR-016.7 and FR-016.10).

The dataset ships one ``bill_tariff_Building_<b>.csv`` per building (columns ``energy_usd_kwh``,
``demand_usd_kw_month``, ``peak_block``), referenced from the schema as ``buildings.<key>.bill_tariff`` and
aligned row by row with the simulation time step. The hourly bill is

    cost(t) = E(t) x energy rate                                  when E(t) >= 0 (import)
            + E(t) x export price                                 when E(t) < 0 (export, D-V6-69)
            + demand rate x max(0, P(t) - peak of the month so far in the block),
    E(t) = net energy of the step, P(t) in kW = E(t) / (seconds_per_time_step / 3600) (SPEC-017)

The export price is the column ``electricity_export_pricing`` of the building's pricing CSV (owner, 2026-12-04:
the generation component, Osinergmin PEMP of Electro Oriente MT; citylearn.v3.export_tariff). ``energy_cost``
below is the energy part of the formula, the same settlement as the building cost series and the reward.

(``uc3m.application.dataset.bill_tariff.incremental_bill_cost`` is the oracle). This module keeps the peak of the
month in the 18:00-23:00 block for every building, in one place: the reward reads it to price the demand charge
of the step and the Dec-POMDP appends it to each agent's observation, so the reward stays Markovian in what the
agent sees.

Rules:
- the peak resets to 0 at the first step of each month and at the start of each episode (a non-consecutive
  time step); an episode that starts mid-month therefore starts without the earlier peak of that month (declared);
- a schema where only some buildings declare ``bill_tariff`` is an error; with none, the tracker is absent and the
  demand term is not applicable (the reward keeps its other cost terms).
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

COLUMNS = ('energy_usd_kwh', 'demand_usd_kw_month', 'peak_block')
# SPEC-016 D-V6-98 (owner 2026-12-05, 'la red publica es observacion'): the agent observes every signal of the public
# grid its cost depends on; besides the purchase price (electricity_pricing) and the demand charge, the export price
# of the step (the generation component paid for an exported kWh, D-V6-69), read from the building's export series.
FIELDS = ('bill_month_block_peak_kw', 'bill_in_peak_block', 'bill_demand_usd_kw_month', 'bill_export_usd_kwh')


def _base(env):
    inner = env
    while not hasattr(inner, 'buildings') and hasattr(inner, 'env'):
        inner = inner.env
    return inner


def _read(path: Path) -> Dict[str, np.ndarray]:
    with open(path, newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        missing = set(COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path.name}: bill tariff columns {sorted(missing)} are missing')
        rows = list(reader)
    table = {c: np.array([float(r[c]) for r in rows], dtype=float) for c in COLUMNS}
    if not np.all(np.isfinite(table['energy_usd_kwh'])) or not np.all(np.isfinite(table['demand_usd_kw_month'])):
        raise ValueError(f'{path.name}: a bill tariff rate is missing')
    return table


class BillTracker:
    """Tariff rows and the month peak in the block of every building, indexed like ``env.buildings``."""

    def __init__(self, env, tables: List[Dict[str, np.ndarray]]):
        self.base = _base(env)
        self.tables = tables
        # Bound of the peak observation: CityLearn's own estimate of the building's net consumption limit.
        self.peak_bound = [max(float(b.estimate_observation_space_limits(include_all=True)[1]
                                     .get('net_electricity_consumption', 1.0)), 1.0) for b in self.base.buildings]
        self.peak = [0.0]*len(tables)
        self.month: List[Optional[int]] = [None]*len(tables)
        self.last_time_step: Optional[int] = None
        # D-V6-98: bound of the export price observation, the largest price the building can be paid for an exported
        # kWh (its export series; without one CityLearn settles the export at the purchase price, so that rate counts).
        self.export_bound = [max(float(np.nanmax(np.asarray(b.electricity_export_pricing, dtype=float)))
                                 if len(b.electricity_export_pricing) else 0.0,
                                 float(np.nanmax(t['energy_usd_kwh'])), 1e-9)
                             for b, t in zip(self.base.buildings, tables)]
        self.demand_bound = [float(np.max(t['demand_usd_kw_month'])) for t in tables]
        # SPEC-016 D-V6-101 (audit 2026-12-05, I1): a held-out split reuses the bounds fitted on train
        # (citylearn.v3.reward.frozen_baseline_references), so its tariff never rescales the observation.
        # SPEC-016 D-V6-110 (audit 2026-12-05, I2): the bound of the month block peak too, else re-estimated on the
        # held-out split's net consumption (Kapoor & Narayanan 2023, leakage L1.2, pre-processing on train and test).
        from citylearn.v3.reward import _FROZEN_BASELINE_REFERENCES
        frozen = _FROZEN_BASELINE_REFERENCES.get("refs") or {}
        for key, attribute in (('bill_export_bound', 'export_bound'), ('bill_demand_bound', 'demand_bound'),
                               ('bill_peak_bound', 'peak_bound')):
            values = frozen.get(key)
            if values is not None:
                if len(values) != len(tables):
                    raise ValueError(f'frozen {key} covers {len(values)} buildings, the split has {len(tables)}')
                setattr(self, attribute, [float(v) for v in values])

    def _export_price(self, index: int, t: int) -> float:
        """Export price of episode step t (the building's series is cut to the episode, like CityLearn's)."""
        series = self.base.buildings[index].electricity_export_pricing
        return float(series[min(int(t), len(series) - 1)]) if len(series) else 0.0

    def _row(self, index: int, t: int) -> int:
        """Row of the tariff file for episode step t. CityLearn's time step is relative to the episode start and its
        series are cut to the episode; the terminal observation (t = episode length) reads the last row."""
        tracker = getattr(self.base, 'episode_tracker', None)
        start = int(getattr(tracker, 'episode_start_time_step', 0) or 0)
        length = len(self.base.buildings[index].energy_simulation.month)
        row = start + min(int(t), length - 1)
        if row >= len(self.tables[index]['peak_block']):
            raise ValueError(f'{self.base.buildings[index].name}: bill tariff has '
                             f'{len(self.tables[index]["peak_block"])} rows, the episode needs row {row}')
        return row

    def _month(self, index: int, t: int) -> int:
        months = self.base.buildings[index].energy_simulation.month       # re-cut by CityLearn at every reset
        return int(months[min(int(t), len(months) - 1)])

    @classmethod
    def from_env(cls, env) -> Optional['BillTracker']:
        base = _base(env)
        schema = getattr(base, 'schema', None)
        if not isinstance(schema, dict):
            return None
        declared = schema.get('buildings') or {}
        names = [b.name for b in base.buildings]
        refs = {n: (declared.get(n) or {}).get('bill_tariff') for n in names}
        if not any(refs.values()):
            return None
        missing = [n for n, ref in refs.items() if not ref]
        if missing:
            raise ValueError(f'bill_tariff declared for some buildings but not for {missing}')
        root = Path(getattr(base, 'root_directory', None) or schema.get('root_directory') or '.')
        return cls(env, [_read(root/refs[n]) for n in names])

    def reset(self):
        """Start of an episode: no peak carried over, even when the next episode is contiguous."""
        self.peak = [0.0]*len(self.tables)
        self.month = [None]*len(self.tables)
        self.last_time_step = None

    def _sync(self, t: int):
        """New episode (non-consecutive step) resets every peak; a new month resets that building's peak."""
        if self.last_time_step is None or t != self.last_time_step + 1:
            self.peak = [0.0]*len(self.tables)
            self.month = [None]*len(self.tables)
        for i in range(len(self.tables)):
            month = self._month(i, t)
            if self.month[i] != month:
                self.peak[i], self.month[i] = 0.0, month
        self.last_time_step = t

    def fields(self, index: int, t: int) -> Dict[str, float]:
        """Bill state seen at step t, before its power is known (the peak of earlier hours of the month)."""
        table, row = self.tables[index], self._row(index, t)
        same_month = (self.month[index] == self._month(index, t)
                      and self.last_time_step is not None and t == self.last_time_step + 1)
        return {'bill_month_block_peak_kw': float(self.peak[index]) if same_month else 0.0,
                'bill_in_peak_block': float(table['peak_block'][row]),
                'bill_demand_usd_kw_month': float(table['demand_usd_kw_month'][row]),
                'bill_export_usd_kwh': self._export_price(index, t)}

    def reward_fields(self, t: int) -> List[Dict[str, float]]:
        """Fields the reward of step t reads; syncs month and episode first (the only mutation besides update)."""
        self._sync(t)
        out = []
        for i, table in enumerate(self.tables):
            row = self._row(i, t)
            out.append({'bill_month_block_peak_kw': float(self.peak[i]),
                        'bill_in_peak_block': float(table['peak_block'][row]),
                        'bill_demand_usd_kw_month': float(table['demand_usd_kw_month'][row]),
                        'bill_export_usd_kwh': self._export_price(i, t)})
        return out

    def update(self, t: int, net_kw: List[float]):
        """After the reward of step t: the block peak of the month takes this hour's power."""
        for i, power in enumerate(net_kw):
            if self.tables[i]['peak_block'][self._row(i, t)] and power > self.peak[i]:
                self.peak[i] = float(power)

    def bounds(self, index: int, normalized: bool):
        if normalized:
            return [1.0]*len(FIELDS)
        return [self.peak_bound[index], 1.0, self.demand_bound[index], self.export_bound[index]]

    def observe(self, index: int, t: int, normalized: bool) -> List[float]:
        row = self.fields(index, t)
        values = [row[f] for f in FIELDS]
        if normalized:
            high = self.bounds(index, False)
            # SPEC-016 D-V6-110: a held-out value over a train-fitted bound is not clamped here; the Dec-POMDP clips it
            # to the space and records it (D-V6-100, CityLearnDecPOMDPEnv._clip_and_record)
            values = [max(v/max(h, 1e-9), 0.0) for v, h in zip(values, high)]
        return values


def energy_cost(net_kwh, import_price, export_price):
    """Energy part of the hourly bill (D-V6-69): import at the energy rate, export at the export price."""
    from citylearn.v3.export_tariff import settle
    return settle(net_kwh, import_price, export_price)


def tracker_for(env) -> Optional[BillTracker]:
    """The env's tracker, created once and attached to the core env (shared by runtime, reward and Dec-POMDP)."""
    base = _base(env)
    if not hasattr(base, '_bill_tracker'):
        base._bill_tracker = BillTracker.from_env(base)
    return base._bill_tracker
