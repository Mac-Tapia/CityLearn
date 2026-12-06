"""Common action grid of the MADRL backends in the CityLearn v3 layer (SPEC-015 D-M3-7, D-M3-9 and D-M3-10; one head per equipment, P-M3-2).

The current campaign (factura_v24, declared in the parent configs/experiments/iquitos.yaml) trains the 3 MADRL HAPPO, MATD3 and MAAC; any backend registered in the v3 layer
can use the same grid.

Every equipment action (BESS, each charger socket, the air conditioning) takes one of ``LEVELS`` values over its
own range: -1, -0.5, 0, 0.5 and 1 for a [-1, 1] charger action, 0 to 1 in quarters for the air conditioning, and
-1, -0.25, 0, 0.25 and 1 for the BESS when the adapter passes the action names (D-V6-66, ``BESS_LEVELS``).
HAPPO and MATD3 keep their continuous output and ``round`` sends the nearest level to the environment; MAAC chooses
one level per equipment (a multi-discrete head, one branch per equipment, ``decode``). Agents with fewer
equipments than the largest one get padded branches whose only available level is ``PAD_LEVEL`` (``avail_mask``),
so backends that need one action size for all agents can share it.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

LEVELS = 5            # D-M3-10 (owner, 2026-11-08): 11 levels did not fit in memory on an 80 GB GPU
PAD_LEVEL = 0
# SPEC-016 D-V6-66 (audit 2026-12-04): with 5 evenly spaced levels the smallest non-zero BESS action was half its
# nominal power (1 676 kW in Building_12), too coarse to follow a building's own load. The BESS keeps 5 levels but
# uneven: full power both ways (PV surplus and peak block) and a quarter of it both ways. Fractions of the
# [-1, 1] range; only equipment named ``electrical_storage`` uses them (``action_names`` of the adapter).
BESS_LEVELS = (-1.0, -0.25, 0.0, 0.25, 1.0)
BESS_ACTION_NAME = 'electrical_storage'


def _equipment_levels(lo: float, hi: float, name: str = None) -> np.ndarray:
    if name == BESS_ACTION_NAME and np.isclose(lo, -1.0) and np.isclose(hi, 1.0):
        return np.asarray(BESS_LEVELS, dtype=np.float64)
    return np.linspace(lo, hi, LEVELS)


class ActionGrid:
    def __init__(self, action_spaces: Sequence, action_names: Sequence[Sequence[str]] = None):
        """``action_names`` (one list per agent, the environment's action names) selects the uneven BESS levels;
        without it every equipment keeps evenly spaced levels."""
        self.low: List[np.ndarray] = [np.asarray(s.low, dtype=np.float64).reshape(-1) for s in action_spaces]
        self.high: List[np.ndarray] = [np.asarray(s.high, dtype=np.float64).reshape(-1) for s in action_spaces]
        self.branches = [len(lo) for lo in self.low]
        self.max_branches = max(self.branches) if self.branches else 0
        names = list(action_names) if action_names is not None else [None]*len(self.low)
        if len(names) != len(self.low):
            raise ValueError(f'{len(names)} action name lists for {len(self.low)} agents')
        self._levels = []
        for lo, hi, row in zip(self.low, self.high, names):
            row = list(row) if row is not None else [None]*len(lo)
            if len(row) != len(lo):
                raise ValueError(f'{len(row)} action names for {len(lo)} equipments')
            self._levels.append(np.stack([_equipment_levels(lo[k], hi[k], row[k]) for k in range(len(lo))])
                                if len(lo) else np.zeros((0, LEVELS)))

    @property
    def n_actions(self) -> int:
        """Size of the flat multi-discrete head shared by all agents (max branches x levels)."""
        return self.max_branches*LEVELS

    def levels(self, agent: int, equipment: int) -> np.ndarray:
        return self._levels[agent][equipment]

    def round(self, agent: int, values) -> np.ndarray:
        """Nearest level of each equipment to a continuous output (clipped to the range first)."""
        values = np.clip(np.asarray(values, dtype=np.float64).reshape(-1), self.low[agent], self.high[agent])
        table = self._levels[agent]
        return table[np.arange(len(values)), np.abs(table - values[:, None]).argmin(axis=1)]

    def decode(self, agent: int, indices) -> np.ndarray:
        """Level index per branch -> action values of the agent's equipments (padded branches ignored)."""
        indices = np.asarray(indices, dtype=int).reshape(-1)
        k = self.branches[agent]
        if len(indices) not in (k, self.max_branches):
            raise ValueError(f'agent {agent}: {len(indices)} indices for {k} equipments')
        real = indices[:k]
        if real.min(initial=0) < 0 or real.max(initial=0) >= LEVELS:
            raise ValueError(f'agent {agent}: level indices must be in [0, {LEVELS})')
        return self._levels[agent][np.arange(k), real]

    def avail_mask(self, agent: int) -> np.ndarray:
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[:self.branches[agent]*LEVELS] = True
        for branch in range(self.branches[agent], self.max_branches):
            mask[branch*LEVELS + PAD_LEVEL] = True
        return mask

    def onehot(self, agent: int, indices) -> np.ndarray:
        indices = np.asarray(indices, dtype=int).reshape(-1)
        out = np.zeros(self.n_actions, dtype=np.float32)
        for branch in range(self.max_branches):
            level = indices[branch] if branch < len(indices) else PAD_LEVEL
            out[branch*LEVELS + int(level)] = 1.0
        return out

    def indices_from_onehot(self, onehot) -> np.ndarray:
        return np.asarray(onehot, dtype=np.float32).reshape(self.max_branches, LEVELS).argmax(axis=1)

    def describe(self) -> dict:
        return {'levels': LEVELS, 'pad_level': PAD_LEVEL, 'branches_by_agent': list(self.branches),
                'max_branches': self.max_branches, 'n_actions': self.n_actions, 'bess_levels': list(BESS_LEVELS),
                'decision': 'SPEC-015 D-M3-7, D-M3-9, D-M3-10; SPEC-016 D-V6-66 (uneven BESS levels)'}
