# Decisions implemented here (governance/decision_traceability.yaml):
#   D-V6-12: one agent per building
#   D-M3-25: the reward axis references from the uncontrolled run of the loaded split
#   D-V6-75: the pending demand charge of the reward as a local observation (bill_demand_charge_debt)
#   D-V6-110: on a held-out split the debt bound is the one fitted on train (bill_debt_bound)
#   D-V6-111: every socket observed after the class aggregates (citylearn.v3.charger_aggregate)
#   D-V6-112: the remaining fraction of the episode as the last local observation (episode_remaining_fraction)
"""PettingZoo Dec-POMDP wrapper for CityLearn MADRL experiments.

The thesis experiments use CityLearn as a decentralized partially observable
Markov game: each building observes and controls only its own local features,
while training algorithms may use the concatenated global state for CTDE.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, cast

import numpy as np
from gymnasium import spaces
try:
    from pettingzoo.utils.env import ParallelEnv
except ImportError:  # PettingZoo <=1.12 exposed ParallelEnv at package root.
    from pettingzoo import ParallelEnv

from citylearn.citylearn import CityLearnEnv
from citylearn.madrl_kpis import (
    evaluate_citylearn_v2_all_kpis,
    evaluate_citylearn_v2_kpi_frame,
    evaluate_citylearn_v2_kpis,
    unwrap_citylearn_core_env,
)


# SPEC-016 D-V6-117: there is no default schema. The retired inherited package dataset and its default were removed
# (2026-12-06); every environment names the schema of its site, so no retired building can enter a simulation.
CITYLEARN_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def resolve_citylearn_schema_path(schema_path: Path | str) -> Path | str:
    """Resolve local schema paths without blocking CityLearn dataset names."""

    path = Path(schema_path).expanduser()

    if path.exists():
        return path

    package_relative_path = CITYLEARN_PACKAGE_ROOT / path

    if package_relative_path.exists():
        return package_relative_path

    return schema_path


class CityLearnDecPOMDPEnv(ParallelEnv):
    """Parallel PettingZoo environment backed by decentralized CityLearn.

    Agents are CityLearn buildings. EV flexibility remains attached to the
    building action/observation spaces through CityLearn's charger features.
    Rewards can be exposed as individual values or as a shared team reward for
    cooperative MARL.
    """

    metadata = {"name": "citylearn_dec_pomdp_v0", "render_modes": []}

    def __init__(
        self,
        env: Any,
        *,
        reward_aggregation: str = "team_mean",
        scenario: Optional[str] = None,
    ):
        self.env = env
        self.reward_aggregation = reward_aggregation
        self.scenario = scenario

        self.possible_agents = self._agent_names()
        self.agents = self.possible_agents[:]
        self._agent_index = {agent: i for i, agent in enumerate(self.possible_agents)}

        self._observation_spaces = {
            agent: self._copy_box_space(space)
            for agent, space in zip(self.possible_agents, self.env.observation_space)
        }
        self._action_spaces = {
            agent: self._copy_box_space(space)
            for agent, space in zip(self.possible_agents, self.env.action_space)
        }
        # SPEC-016 D-V6-49: charger observations aggregated per vehicle class (every socket stays an action)
        from citylearn.v3.charger_aggregate import aggregator_for
        self._charger_aggregator = aggregator_for(env)
        if self._charger_aggregator is not None:
            self._observation_spaces = {
                agent: self._charger_aggregator.space(i, space)
                for i, (agent, space) in enumerate(self._observation_spaces.items())
            }
        # SPEC-016 D-V6-99 (owner 2026-12-05, 'la red publica es observacion'): the public grid connection point of
        # the district is observed by every agent (GRID_FIELDS, before the bill fields), the quantities the shared
        # flexibility terms and the peak, ramp and load factor KPIs are computed on.
        self._bill_normalized = _normalized_observations(env)
        self._grid = hasattr(getattr(getattr(env, "unwrapped", env), "reward_function", None), "observed_grid_state")
        if self._grid:
            self._observation_spaces = {agent: self._with_grid_space(space)
                                        for agent, space in self._observation_spaces.items()}
        # SPEC-016 D-V6-8 / FR-016.10: the bill state the reward prices (month peak in the 18:00-23:00 block,
        # block membership and demand rate) is part of every agent's observation.
        from citylearn.v3.bill import tracker_for
        self._bill = tracker_for(env)
        if self._bill is not None:
            self._observation_spaces = {
                agent: self._with_bill_space(i, space)
                for i, (agent, space) in enumerate(self._observation_spaces.items())
            }
        # SPEC-015 D-M3-23: the v3 reward scales each building's references to its own load in the loaded split.
        core = getattr(env, "unwrapped", env)
        reward_function = getattr(core, "reward_function", None)
        if hasattr(reward_function, "attach_buildings"):
            reward_function.attach_buildings(getattr(core, "buildings", []))
        if hasattr(reward_function, "set_building_load_series"):
            # Base load plus the uncontrolled cooling and heating, an upper bound of the uncontrolled electric
            # demand (every COP is >= 1): in a 5R1C dataset the air conditioning is not in non_shiftable_load.
            reward_function.set_building_load_series([
                np.asarray(b.energy_simulation.non_shiftable_load, dtype=float)
                + np.asarray(b.energy_simulation.cooling_demand_without_control, dtype=float)
                + np.asarray(b.energy_simulation.heating_demand_without_control, dtype=float)
                for b in getattr(core, "buildings", [])])
        if hasattr(reward_function, "set_baseline_series"):
            # SPEC-015 D-M3-25: every term and axis relative to its magnitude in the uncontrolled run of this split.
            from citylearn.v3.baseline import attach_uncontrolled_ev_charging, uncontrolled_net_series
            buildings = getattr(core, "buildings", [])
            # SPEC-016 D-V6-70: the uncontrolled run includes unmanaged EV charging (cached on each building).
            if hasattr(core, "electric_vehicles"):
                attach_uncontrolled_ev_charging(core)
            # The demand charge of the uncontrolled run is replayed with the bill tariff rows of this episode
            # (citylearn.v3.bill): its block and month, so the cost axis reference includes cost_peak_billing.
            bill_series = None
            if self._bill is not None:
                tracker = getattr(core, "episode_tracker", None)
                start = int(getattr(tracker, "episode_start_time_step", 0) or 0)
                bill_series = []
                for table, b in zip(self._bill.tables, buildings):
                    months = np.asarray(b.energy_simulation.month)
                    bill_series.append({"peak_block": np.asarray(table["peak_block"])[start:start + months.size],
                                        "month": months,
                                        "rate": np.asarray(table["demand_usd_kw_month"],
                                                           dtype=float)[start:start + months.size]})
            # SPEC-016 D-V6-97 (owner 2026-12-05): per-class factors of the direct CO2 term and the uncontrolled run's
            # avoided CO2, from the trip energy its batteries served (its own queue, the runtime's arrival physics).
            ev_direct_series = None
            if hasattr(reward_function, "attach_ev_direct_factors"):
                factors = reward_function.ev_direct_factors(getattr(core, "schema", None) or {}, buildings)
                reward_function.attach_ev_direct_factors(factors)
                served = (getattr(core, "_uncontrolled_ev_charging", None) or {}).get("_served_trip_kwh_by_class") or {}
                ev_direct_series = [reward_function.ev_direct_series(row, served.get(b.name) or {})
                                    for b, row in zip(buildings, factors)]
            reward_function.set_baseline_series(
                [uncontrolled_net_series(b) for b in buildings],
                [np.asarray(b.pricing.electricity_pricing, dtype=float) for b in buildings],
                [np.asarray(b.carbon_intensity.carbon_intensity, dtype=float) for b in buildings],
                bill_series=bill_series,
                export_price_series=[np.asarray(b.electricity_export_pricing, dtype=float)
                                     if hasattr(b, "electricity_export_pricing") else None for b in buildings],
                ev_direct_series=ev_direct_series)
        # SPEC-016 D-V6-75: the pending demand charge of the reward, over c x p_ref_i, is a local observation of every
        # agent (after the bill fields), so actor and critic see the state the spread reward depends on (MAAC's
        # critic reads only local observations). Its space is [0, the bound declared by peak_debt_bound].
        self._debt_high: List[float] = []
        if self._bill is not None:
            n_steps = int(getattr(core, "time_steps", 0) or 0)
            for i in range(len(self.possible_agents)):
                if hasattr(reward_function, "peak_debt_bound"):
                    self._debt_high.append(float(reward_function.peak_debt_bound(
                        i, float(self._bill.demand_bound[i]), self._bill.peak_bound[i],
                        n_steps)))
                else:
                    self._debt_high.append(1.0)
            # SPEC-016 D-V6-110 (audit 2026-12-05, I2): on a held-out split the debt bound is the one fitted on train
            # (fresh_observations.fit_v3_references, 'bill_debt_bound'), like the bill bounds of D-V6-101; recomputing
            # it from the loaded split is pre-processing fitted on test data (Kapoor & Narayanan 2023, leakage L1.2).
            from citylearn.v3.reward import _FROZEN_BASELINE_REFERENCES
            frozen = (_FROZEN_BASELINE_REFERENCES.get("refs") or {}).get("bill_debt_bound")
            if frozen is not None:
                if len(frozen) != len(self.possible_agents):
                    raise ValueError(f"frozen bill_debt_bound covers {len(frozen)} buildings, "
                                     f"the split has {len(self.possible_agents)}")
                self._debt_high = [float(v) for v in frozen]
            self._observation_spaces = {
                agent: self._with_debt_space(i, space)
                for i, (agent, space) in enumerate(self._observation_spaces.items())
            }
        # SPEC-016 D-V6-125 (owner 2026-12-06): the pending direct CO2 credit of the reward, over c x d_ref_i, is a
        # local observation of every agent (after the debt) when the direct term applies to some building, so the
        # spread carbon_ev_direct stays Markovian. Its space is [0, direct_credit_bound], frozen from train with the
        # reward references (D-V6-101); 0 for a building without the term.
        refs = getattr(reward_function, "_baseline_refs", None) or {}
        self._credit = hasattr(reward_function, "direct_credit_state") and any(
            v is not None for v in (refs.get("carbon_ev_direct_term") or []))
        self._credit_high: List[float] = []
        if self._credit:
            self._credit_high = [float(reward_function.direct_credit_bound(i)) for i in range(len(self.possible_agents))]
            self._observation_spaces = {
                agent: self._with_credit_space(i, space)
                for i, (agent, space) in enumerate(self._observation_spaces.items())
            }
        # SPEC-016 D-V6-112 (audit 2026-12-05, M1): the v3 reward settles the pending demand charge at the episode's
        # last step (episode_final_step, D-V6-75), so every agent observes the remaining fraction of the episode, last
        # in its vector: 'a notion of the remaining time should be included as part of the agent's input to avoid
        # violation of the Markov property' (Pardo, Tavakoli, Levdik and Kormushev 2018, ICML, PMLR 80:4045-4054).
        # Only for an env that exposes its episode clock (time_step, time_steps).
        self._time_limit = isinstance(getattr(core, "time_steps", None), (int, np.integer)) \
            and isinstance(getattr(core, "time_step", None), (int, np.integer))
        if self._time_limit:
            self._observation_spaces = {agent: self._with_time_space(space)
                                        for agent, space in self._observation_spaces.items()}
        self.state_space = self._build_state_space()
        self._last_observations: Dict[str, np.ndarray] = {}

    @property
    def num_agents(self) -> int:
        return len(self.possible_agents)

    def observation_space(self, agent: str) -> spaces.Space:
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Space:
        return self._action_spaces[agent]

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Mapping] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, dict]]:
        if getattr(self, "_bill", None) is not None:
            self._bill.reset()
        self._out_of_range = {}
        if seed is None and options is None:
            observations, info = self.env.reset()
        elif seed is None:
            observations, info = self.env.reset(options=options)
        elif options is None:
            observations, info = self.env.reset(seed=seed)
        else:
            observations, info = self.env.reset(seed=seed, options=options)
        self.agents = self.possible_agents[:]
        self._last_observations = self._observations_to_dict(observations)
        infos = {agent: dict(info) for agent in self.agents}

        for agent in self.agents:
            infos[agent]["agent_index"] = self._agent_index[agent]

        return self._last_observations, infos

    def step(self, actions: Mapping[str, Iterable[float]]):
        if not self.agents:
            return {}, {}, {}, {}, {}

        missing = [agent for agent in self.agents if agent not in actions]
        if missing:
            raise KeyError(f"Missing actions for active CityLearn agents: {missing}")

        ordered_actions = [
            self._clip_action(agent, actions[agent]).tolist()
            for agent in self.agents
        ]

        core = getattr(self.env, "unwrapped", self.env)
        self._applied_step = int(getattr(core, "time_step", 0))
        result = cast(Tuple, self.env.step(ordered_actions))
        if len(result) == 5:
            observations, rewards, terminated, truncated, info = result
        elif len(result) == 4:
            observations, rewards, done, info = result
            terminated, truncated = bool(done), False
        else:
            raise ValueError(f"Unexpected CityLearn step result with {len(result)} values.")

        observation_dict = self._observations_to_dict(observations)
        individual_rewards = self._reward_vector(rewards)
        reward_dict = self._aggregate_rewards(individual_rewards)
        terminations = {agent: bool(terminated) for agent in self.agents}
        truncations = {agent: bool(truncated) for agent in self.agents}
        infos = self._infos(info, individual_rewards)

        self._last_observations = observation_dict

        if bool(terminated) or bool(truncated):
            self.agents = []

        return observation_dict, reward_dict, terminations, truncations, infos

    def state(self) -> np.ndarray:
        """Return the CTDE global state as concatenated local observations."""

        if not self._last_observations:
            observations = getattr(self.env, "observations", [])
            self._last_observations = self._observations_to_dict(observations)

        values = [
            np.asarray(self._last_observations[agent], dtype=np.float32).reshape(-1)
            for agent in self.possible_agents
            if agent in self._last_observations
        ]

        if not values:
            return np.zeros(self.state_space.shape, dtype=np.float32)

        return np.concatenate(values + [self._critic_extra()]).astype(np.float32, copy=False)

    # SPEC-016 D-V6-64 (audit 2026-12-04): the daily flexibility terms of the v3 reward depend on accumulators of
    # the day (max|P|, mean|P|, step of the day) that no agent observes. They are appended, normalized, to the
    # centralized critic state (HAPPO and MATD3 critics read state()). MAAC's critic is built on the agents'
    # observations and actions (Iqbal and Sha), not on state(); since D-V6-99 the day max|P| and mean|P| (and the
    # district power of the last step) are local observations (GRID_FIELDS), so MAAC's critic and every actor see them.
    CRITIC_EXTRA_NAMES = ("critic_day_max_abs_power", "critic_day_mean_abs_power", "critic_day_step_fraction")

    def _critic_extra(self) -> np.ndarray:
        reward_function = getattr(getattr(self.env, "unwrapped", self.env), "reward_function", None)
        if not hasattr(reward_function, "day_state"):
            return np.zeros(3, dtype=np.float32)
        day_max, day_mean, step = reward_function.day_state()
        scale = self._flex_scale(reward_function, day_max)
        steps = float(reward_function._steps_per_day())
        # SPEC-016 D-V6-101, audit 2026-12-05 (M3): the accumulators the next step's reward reads, 0 when that step opens a day (the
        # rule of GRID_FIELDS), bounded to the state space (10, 10, 1) like every other dimension.
        if hasattr(reward_function, "observed_grid_state"):
            _, seen_max, seen_mean = reward_function.observed_grid_state(self._next_hour())
            if seen_max == 0.0 and seen_mean == 0.0 and day_max > 0.0:
                day_max, day_mean, step = 0.0, 0.0, 0
        values = np.asarray([day_max / scale, day_mean / scale, min(step / steps, 1.0)], dtype=np.float32)
        return np.clip(values, 0.0, np.asarray([10.0, 10.0, 1.0], dtype=np.float32))

    def _next_hour(self):
        """Hour of the step the next action applies to (None without buildings)."""
        core = unwrap_citylearn_core_env(self.env)
        buildings = getattr(core, "buildings", None) or []
        if not buildings:
            return None
        hours = np.asarray(buildings[0].energy_simulation.hour, dtype=float)
        return float(hours[min(int(core.time_step), hours.size - 1)]) if hours.size else None

    @staticmethod
    def _flex_scale(reward_function, fallback: float) -> float:
        """Unit of the district power observations: the mean daily peak |P| of the uncontrolled run of the split
        (the reward's daily_peak reference, SPEC-015 D-M3-25); without it, max(fallback, 1 kW)."""
        refs = getattr(reward_function, "_baseline_refs", None) or {}
        scale = float((refs.get("flex_terms") or {}).get("daily_peak") or 0.0)
        return scale if scale > 0.0 else max(float(fallback), 1.0)

    # SPEC-016 D-V6-99 (owner 2026-12-05, 'la red publica es observacion'): the public grid connection point of the
    # district, as the flexibility terms of the next step read it (CityLearnV3MADRLRewardFunction.observed_grid_state):
    # the coincident district net power of the last step (signed, the ramp reference), the max|P| and the mean|P| of
    # the day so far (0 when the next step opens a day). In units of the uncontrolled mean daily peak, bounded to
    # [-10, 10] and [0, 10] (the critic extras' bound); normalized, the power is (x / 10 + 1) / 2 and the day values
    # are over 10, all in [0, 1]. One meter at the connection point measures them in the field (SPEC-019 D-19.6, one MADRL team per connection point). They make the shared
    # flexibility terms Markovian for every actor and for MAAC's critic, which reads the agents' observations.
    # SPEC-016 D-V6-103 (owner 2026-12-05, 'aprender los limites'): the headroom of the last step's district power to
    # the import and export limits of the connection point (CityLearnV3MADRLRewardFunction.grid_headroom), signed
    # (negative over the limit) and in the same unit; a site without limits observes the full bound (no constraint).
    # SPEC-016 D-V6-135 (owner 2026-12-15): import limit only; the export headroom is no longer observed.
    GRID_FIELDS = ("grid_district_net_power", "grid_day_max_abs_power", "grid_day_mean_abs_power",
                   "grid_import_headroom")
    GRID_BOUND = 10.0
    _GRID_SIGNED = (0, 3)

    def _grid_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        # SPEC-016 D-V6-101, audit 2026-12-05 finding 1: normalized observations live in [0, 1] (the training adapter clips them there), so
        # the signed district power is encoded as (x / GRID_BOUND + 1) / 2: 0.5 is no exchange, below 0.5 export.
        n = len(self.GRID_FIELDS)
        if self._bill_normalized:
            return np.zeros(n, dtype=np.float32), np.ones(n, dtype=np.float32)
        bound = self.GRID_BOUND
        low = np.zeros(n, dtype=np.float32)
        low[list(self._GRID_SIGNED)] = -bound
        return low, np.full(n, bound, dtype=np.float32)

    def _with_grid_space(self, space: spaces.Box) -> spaces.Box:
        low, high = self._grid_bounds()
        return spaces.Box(
            low=np.concatenate([np.asarray(space.low, dtype=np.float32), low]),
            high=np.concatenate([np.asarray(space.high, dtype=np.float32), high]),
            dtype=np.float32,
        )

    def _grid_observation(self) -> np.ndarray:
        core = unwrap_citylearn_core_env(self.env)
        reward_function = getattr(core, "reward_function", None)
        last, day_max, day_mean = reward_function.observed_grid_state(self._next_hour())
        scale = self._flex_scale(reward_function, day_max)
        headroom = reward_function.grid_headroom() if hasattr(reward_function, "grid_headroom") else None
        values = np.asarray([last, day_max, day_mean], dtype=np.float64) / scale
        values = np.concatenate([values, [self.GRID_BOUND if headroom is None else float(headroom) / scale]])
        if self._bill_normalized:
            values = values / self.GRID_BOUND
            signed = list(self._GRID_SIGNED)
            values[signed] = (values[signed] + 1.0) / 2.0
        low, high = self._grid_bounds()
        return np.clip(values, low, high).astype(np.float32)

    def get_kpis(self) -> Dict[str, float]:
        """Return CityLearn v2 KPI summary for reporting."""

        return evaluate_citylearn_v2_kpis(unwrap_citylearn_core_env(self.env))

    def get_kpi_frame(self):
        """Return the complete CityLearn v2 KPI DataFrame."""

        return evaluate_citylearn_v2_kpi_frame(unwrap_citylearn_core_env(self.env))

    def get_all_kpis(self) -> Dict[str, Dict[str, float]]:
        """Return all CityLearn v2 KPIs grouped by district/building name."""

        return evaluate_citylearn_v2_all_kpis(unwrap_citylearn_core_env(self.env))

    def close(self):
        self.env.close()

    def render(self, mode: str = "human"):
        del mode  # CityLearn v2 render does not take a mode argument.
        return self.env.render()

    def _agent_names(self) -> List[str]:
        buildings = getattr(unwrap_citylearn_core_env(self.env), "buildings", [])
        names = [getattr(building, "name", None) for building in buildings]
        names = [str(name) for name in names if name is not None]

        if len(names) == len(self.env.action_space):
            return names

        return [f"Building_{i + 1}" for i in range(len(self.env.action_space))]

    @staticmethod
    def _copy_box_space(space: spaces.Space) -> spaces.Box:
        if not isinstance(space, spaces.Box):
            raise TypeError(f"CityLearn MADRL expects Box spaces, got {type(space).__name__}.")

        return spaces.Box(
            low=np.asarray(space.low, dtype=np.float32),
            high=np.asarray(space.high, dtype=np.float32),
            dtype=np.float32,
        )

    def _build_state_space(self) -> spaces.Box:
        lows = []
        highs = []

        for agent in self.possible_agents:
            space = self._observation_spaces[agent]
            lows.append(np.asarray(space.low, dtype=np.float32).reshape(-1))
            highs.append(np.asarray(space.high, dtype=np.float32).reshape(-1))

        # critic-only day accumulators (_critic_extra): |P| over the mean daily peak without control, step share
        lows.append(np.zeros(3, dtype=np.float32))
        highs.append(np.asarray([10.0, 10.0, 1.0], dtype=np.float32))
        return spaces.Box(
            low=np.concatenate(lows).astype(np.float32, copy=False),
            high=np.concatenate(highs).astype(np.float32, copy=False),
            dtype=np.float32,
        )

    def observation_names(self, agent: str) -> List[str]:
        """Names of the agent's observation, in the order of its vector."""
        index = self._agent_index[agent]
        if self._charger_aggregator is not None:
            names = self._charger_aggregator.names(index)
        else:
            names = list(self.env.observation_names[index])
        if getattr(self, "_grid", False):
            names = names + list(self.GRID_FIELDS)
        if getattr(self, "_bill", None) is not None:
            from citylearn.v3.bill import FIELDS
            names = names + list(FIELDS) + [self.DEBT_FIELD]
        if getattr(self, "_credit", False):
            names = names + [self.CREDIT_FIELD]
        if getattr(self, "_time_limit", False):
            names = names + [self.TIME_FIELD]
        return names

    # SPEC-016 D-V6-112: remaining fraction of the episode, (T - 1 - t) / max(T - 1, 1) in [0, 1]: 1 at reset, 0 at
    # the observation of the last step (the one whose reward emits the rest of the debt) and at the terminal one.
    TIME_FIELD = "episode_remaining_fraction"

    def _with_time_space(self, space: spaces.Box) -> spaces.Box:
        return spaces.Box(
            low=np.concatenate([np.asarray(space.low, dtype=np.float32), np.zeros(1, dtype=np.float32)]),
            high=np.concatenate([np.asarray(space.high, dtype=np.float32), np.ones(1, dtype=np.float32)]),
            dtype=np.float32,
        )

    def _time_observation(self) -> float:
        core = unwrap_citylearn_core_env(self.env)
        steps, t = int(core.time_steps), int(core.time_step)
        return min(max((steps - 1 - t) / max(steps - 1, 1), 0.0), 1.0)    # same raw and normalized

    # SPEC-016 D-V6-75: name of the pending demand charge observation (debt / (c x p_ref_i)).
    DEBT_FIELD = "bill_demand_charge_debt"

    def _with_debt_space(self, index: int, space: spaces.Box) -> spaces.Box:
        high = 1.0 if self._bill_normalized else self._debt_high[index]
        return spaces.Box(
            low=np.concatenate([np.asarray(space.low, dtype=np.float32), np.zeros(1, dtype=np.float32)]),
            high=np.concatenate([np.asarray(space.high, dtype=np.float32), np.asarray([high], dtype=np.float32)]),
            dtype=np.float32,
        )

    def _debt_observation(self, index: int) -> float:
        reward_function = getattr(getattr(self.env, "unwrapped", self.env), "reward_function", None)
        state = reward_function.peak_debt_state() if hasattr(reward_function, "peak_debt_state") else []
        value = float(state[index]) if index < len(state) else 0.0
        highs = getattr(self, "_debt_high", None) or []
        high = highs[index] if index < len(highs) else 1.0
        if self._bill_normalized:
            # SPEC-016 D-V6-110: with the train-fitted bound a held-out debt may exceed it; normalized, the excess is
            # left to _clip_and_record (D-V6-100), which clips it to the space and records it
            return max(value, 0.0) / high
        return min(max(value, 0.0), high)        # declared bound; peak_debt_bound documents when it holds

    # SPEC-016 D-V6-125: name of the pending direct CO2 credit observation (credit / (c x d_ref_i)).
    CREDIT_FIELD = "ev_direct_co2_credit"

    def _with_credit_space(self, index: int, space: spaces.Box) -> spaces.Box:
        high = 1.0 if self._bill_normalized else self._credit_high[index]
        return spaces.Box(
            low=np.concatenate([np.asarray(space.low, dtype=np.float32), np.zeros(1, dtype=np.float32)]),
            high=np.concatenate([np.asarray(space.high, dtype=np.float32), np.asarray([high], dtype=np.float32)]),
            dtype=np.float32,
        )

    def _credit_observation(self, index: int) -> float:
        reward_function = getattr(getattr(self.env, "unwrapped", self.env), "reward_function", None)
        state = reward_function.direct_credit_state() if hasattr(reward_function, "direct_credit_state") else []
        value = float(state[index]) if index < len(state) else 0.0
        highs = getattr(self, "_credit_high", None) or []
        high = highs[index] if index < len(highs) else 1.0
        if self._bill_normalized:
            return max(value, 0.0) / high          # an excess is clipped and recorded by _clip_and_record (D-V6-100)
        return min(max(value, 0.0), high)

    def _with_bill_space(self, index: int, space: spaces.Box) -> spaces.Box:
        high = self._bill.bounds(index, self._bill_normalized)
        return spaces.Box(
            low=np.concatenate([np.asarray(space.low, dtype=np.float32), np.zeros(len(high), dtype=np.float32)]),
            high=np.concatenate([np.asarray(space.high, dtype=np.float32), np.asarray(high, dtype=np.float32)]),
            dtype=np.float32,
        )

    def _observations_to_dict(self, observations) -> Dict[str, np.ndarray]:
        if isinstance(observations, Mapping):
            out = {
                str(agent): np.asarray(value, dtype=np.float32)
                for agent, value in observations.items()
            }
        else:
            out = {
                agent: np.asarray(observations[i], dtype=np.float32)
                for i, agent in enumerate(self.possible_agents)
            }
        aggregator = getattr(self, '_charger_aggregator', None)
        if aggregator is not None:
            out = {agent: aggregator.transform(self._agent_index[agent], value) for agent, value in out.items()}
        if getattr(self, "_grid", False):
            grid = self._grid_observation()
            out = {agent: np.concatenate([value, grid]).astype(np.float32) for agent, value in out.items()}
        bill = getattr(self, "_bill", None)
        if bill is not None:
            t = int(bill.base.time_step)
            out = {
                agent: np.concatenate([
                    value,
                    np.asarray(bill.observe(self._agent_index[agent], t, self._bill_normalized), dtype=np.float32),
                    np.asarray([self._debt_observation(self._agent_index[agent])], dtype=np.float32),
                ]).astype(np.float32)
                for agent, value in out.items()
            }
        if getattr(self, "_credit", False):
            out = {
                agent: np.concatenate([
                    value, np.asarray([self._credit_observation(self._agent_index[agent])], dtype=np.float32),
                ]).astype(np.float32)
                for agent, value in out.items()
            }
        if getattr(self, "_time_limit", False):
            remaining = np.asarray([self._time_observation()], dtype=np.float32)
            out = {agent: np.concatenate([value, remaining]).astype(np.float32) for agent, value in out.items()}
        if self._bill_normalized:
            out = self._clip_and_record(out)
        return out

    # SPEC-016 D-V6-100 (audit 2026-12-05): the frozen normalizer declares out_of_range_policy 'clip_and_record'
    # (uc3m splits.fit_normalizer), but CityLearn's min-max scaling does not clip, so a held-out value outside the
    # train bounds reached the policy outside its observation space (electricity_pricing of 2024 at -0.67). With
    # normalized observations every value is clipped to its declared space and recorded: the names clipped at the
    # last step (infos 'observation_clipped') and the count per agent and name since reset (out_of_range_record).
    def _clip_and_record(self, out: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        clipped_now: Dict[str, List[str]] = {}
        record = self.__dict__.setdefault("_out_of_range", {})
        for agent, value in out.items():
            space = self._observation_spaces.get(agent)
            if space is None or space.shape != value.shape:
                continue
            outside = (value < space.low - 1e-6) | (value > space.high + 1e-6)
            if outside.any():
                names = self.observation_names(agent)
                hit = [names[i] for i in np.flatnonzero(outside)]
                clipped_now[agent] = hit
                row = record.setdefault(agent, {})
                for name in hit:
                    row[name] = row.get(name, 0) + 1
                out[agent] = np.clip(value, space.low, space.high).astype(np.float32)
        self._clipped_last = clipped_now
        return out

    def out_of_range_record(self) -> Dict[str, Dict[str, int]]:
        """Steps each agent's observation was clipped to its space since reset, by observation name (D-V6-100)."""
        return {agent: dict(row) for agent, row in (getattr(self, "_out_of_range", None) or {}).items()}

    def _clip_action(self, agent: str, action) -> np.ndarray:
        space = self._action_spaces[agent]
        array = np.asarray(action, dtype=np.float32)
        return np.clip(array, space.low, space.high).astype(np.float32, copy=False)

    def _reward_vector(self, rewards) -> np.ndarray:
        array = np.asarray(rewards, dtype=np.float32).reshape(-1)

        if array.size == self.num_agents:
            return array

        # Audit 2026-12-04: a reward of another size is only legitimate for a central agent (one scalar for the
        # district); otherwise broadcasting the mean hid a reward function that did not return one value per agent.
        base = getattr(self.env, "unwrapped", self.env)
        if bool(getattr(base, "central_agent", False)) and array.size == 1:
            return np.full(self.num_agents, float(array[0]), dtype=np.float32)
        raise ValueError(
            f"reward function returned {array.size} values for {self.num_agents} agents; only a central agent "
            "may return one scalar"
        )

    def _aggregate_rewards(self, individual_rewards: np.ndarray) -> Dict[str, float]:
        if self.reward_aggregation == "individual":
            values = individual_rewards
        elif self.reward_aggregation == "team_sum":
            values = np.full(self.num_agents, float(individual_rewards.sum()), dtype=np.float32)
        elif self.reward_aggregation == "mixed":
            team_mean = float(individual_rewards.mean()) if individual_rewards.size > 0 else 0.0
            values = 0.7 * individual_rewards + 0.3 * team_mean
        elif self.reward_aggregation == "team_mean":
            team_mean = float(individual_rewards.mean()) if individual_rewards.size > 0 else 0.0
            values = np.full(self.num_agents, team_mean, dtype=np.float32)
        else:
            raise ValueError(
                "reward_aggregation must be one of "
                "{'individual', 'team_mean', 'team_sum', 'mixed'}."
            )

        return {
            agent: float(values[self._agent_index[agent]])
            for agent in self.possible_agents
        }

    def applied_actions(self, agent: str) -> np.ndarray:
        """Action the building really applied at the last step, after the SOC, charger, nominal power and
        thermostat limits, in the order of the building's action_names (audit 2026-12-04, for the training trace).

        Each value is the delivered electric power over the equipment's own scale, as a fraction in the action
        range: BESS = its electricity consumption / (nominal power x hours); air conditioning = cooling device
        consumption / (nominal power x hours); charger = its consumption / (max charging power x hours) when
        charging and / (max discharging power x hours) when discharging. Exposed in step() infos as
        ``applied_action``. Other equipment (storage tanks, washing machines) reports NaN.
        """
        core = getattr(self.env, "unwrapped", self.env)
        buildings = getattr(core, "buildings", None)
        if not buildings or self._agent_index[agent] >= len(buildings):
            return np.full(self._action_spaces[agent].shape, np.nan, dtype=np.float32)   # not a CityLearn core env
        building = buildings[self._agent_index[agent]]
        t = int(getattr(self, "_applied_step", max(int(getattr(core, "time_step", 1)) - 1, 0)))
        hours = float(getattr(core, "seconds_per_time_step", 3600.0)) / 3600.0
        if not hasattr(building, "active_actions"):
            return np.full(self._action_spaces[agent].shape, np.nan, dtype=np.float32)
        chargers = {c.charger_id: c for c in (getattr(building, "electric_vehicle_chargers", None) or [])}

        def at(series):
            values = np.asarray(series, dtype=float).reshape(-1)
            return float(values[t]) if t < values.size else 0.0

        out = []
        for name in building.active_actions:
            value = np.nan
            if name == "electrical_storage":
                power = float(getattr(building.electrical_storage, "nominal_power", 0.0) or 0.0)
                value = at(building.electrical_storage.electricity_consumption) / (power * hours) if power > 0 else 0.0
            elif name in ("cooling_device", "cooling_or_heating_device"):
                power = float(getattr(building.cooling_device, "nominal_power", 0.0) or 0.0)
                value = at(building.cooling_device.electricity_consumption) / (power * hours) if power > 0 else 0.0
            elif name.startswith("electric_vehicle_storage_"):
                charger = chargers.get(name[len("electric_vehicle_storage_"):])
                if charger is not None:
                    energy = at(charger.electricity_consumption)
                    power = float(charger.max_charging_power if energy >= 0 else charger.max_discharging_power) or 0.0
                    value = energy / (power * hours) if power > 0 else 0.0
            out.append(float(np.clip(value, -1.0, 1.0)) if np.isfinite(value) else np.nan)
        return np.asarray(out, dtype=np.float32)

    def export_tariff_description(self) -> List[dict]:
        """Export tariff in force per building: mode, ratio and provenance (citylearn.v3.export_tariff)."""
        from citylearn.v3 import export_tariff
        return [{"building": getattr(b, "name", str(i)), **export_tariff.describe(b)}
                for i, b in enumerate(getattr(getattr(self.env, "unwrapped", self.env), "buildings", []) or [])]

    def _infos(self, info: Mapping, individual_rewards: np.ndarray) -> Dict[str, dict]:
        base_info = dict(info)
        team_reward = float(individual_rewards.mean()) if individual_rewards.size > 0 else 0.0

        return {
            agent: {
                **base_info,
                "agent_index": self._agent_index[agent],
                "individual_reward": float(individual_rewards[self._agent_index[agent]]),
                "team_reward": team_reward,
                "scenario": self.scenario,
                "applied_action": self.applied_actions(agent),
                "observation_clipped": list((getattr(self, "_clipped_last", None) or {}).get(agent, [])),
            }
            for agent in self.possible_agents
        }


def _normalized_observations(env) -> bool:
    from citylearn.wrappers import NormalizedObservationWrapper

    inner = env
    while inner is not None:
        if isinstance(inner, NormalizedObservationWrapper):
            return True
        inner = getattr(inner, "env", None)
    return False


def make_citylearn_v3_simulator(
    schema: Path | str | Mapping[str, Any],
    *,
    scenario: Optional[str] = None,
    central_agent: bool = False,
    offline: bool = True,
    **citylearn_kwargs,
) -> CityLearnEnv:
    """The single constructor of the CityLearn v3 simulator (SPEC-016 D-V6-115, owner 2026-12-06).

    Every CityLearn environment of a v3 project is built here: training, evaluation, baselines, dataset checks,
    frozen observation limits, design draws and the tutorials. It creates the CityLearn v2 simulator of ``schema``
    (a path, a CityLearn dataset name or a schema dict) and applies, before the first step, every v3 adjustment:

    - D-V6-114: a battery without declared curves behaves as its datasheet (citylearn/v3/battery.py);
    - D-V6-100: with a scenario, the observation limits are re-estimated on the series the scenario rewrote.

    A bare ``CityLearnEnv`` is CityLearn v2 and skips them; the project's harness forbids it outside this fork
    (tests/fresh_training/test_v3_single_simulator_factory.py).
    """

    if not isinstance(schema, Mapping):
        schema = str(resolve_citylearn_schema_path(schema))
    env = CityLearnEnv(schema, central_agent=central_agent, offline=offline, **citylearn_kwargs)
    # SPEC-016 D-V6-114 (owner 2026-12-06): a battery without declared curves behaves as its datasheet, not as the
    # random generic curves CityLearn v2 draws from the seed (citylearn/v3/battery.py).
    from citylearn.v3.battery import apply_datasheet_curves

    apply_datasheet_curves(env)

    if scenario is not None:
        from citylearn.scenario_manager import ScenarioManager

        manager = ScenarioManager()
        manager.select_scenario(scenario)
        manager.apply_scenario_modifications(env)
        # SPEC-016 D-V6-100 (audit 2026-12-05): a Building caches its normalization limits when its observation space
        # is set, at construction, before the scenario rewrites the purchase price (E1 and E3 reshape it, E2 flattens
        # it); the stale limits put the normalized price outside [0, 1] in 72-77 % of the hours. Setting the space
        # again re-estimates them on the modified series (inside frozen_observation_limits the frozen bounds hold).
        for building in getattr(env, "buildings", []):
            building.observation_space = building.estimate_observation_space(include_all=False, normalize=False)

    return env


def make_citylearn_dec_pomdp(
    schema_path: Path | str | Mapping[str, Any],
    *,
    episode_time_steps: Optional[int] = None,
    random_seed: Optional[int] = None,
    scenario: Optional[str] = None,
    reward_aggregation: str = "team_mean",
    normalize_observations: bool = False,
    offline: bool = True,
    **citylearn_kwargs,
) -> CityLearnDecPOMDPEnv:
    """Create the CityLearn v3 Dec-POMDP of any CityLearn schema/dataset (simulator: make_citylearn_v3_simulator)."""

    init_kwargs = dict(citylearn_kwargs)
    if episode_time_steps is not None:
        init_kwargs["episode_time_steps"] = episode_time_steps
    if random_seed is not None:
        init_kwargs["random_seed"] = random_seed
    env = make_citylearn_v3_simulator(schema_path, scenario=scenario, central_agent=False, offline=offline,
                                      **init_kwargs)

    if normalize_observations:
        from citylearn.wrappers import NormalizedObservationWrapper

        env = NormalizedObservationWrapper(env)

    return CityLearnDecPOMDPEnv(
        env,
        reward_aggregation=reward_aggregation,
        scenario=scenario,
    )


def make_citylearn_ev_dec_pomdp(
    schema_path: Path | str,
    *,
    episode_time_steps: Optional[int] = None,
    random_seed: Optional[int] = None,
    scenario: Optional[str] = None,
    reward_aggregation: str = "team_mean",
    normalize_observations: bool = False,
    offline: bool = True,
    **citylearn_kwargs,
) -> CityLearnDecPOMDPEnv:
    """Create the Dec-POMDP environment of ``schema_path``.

    ``schema_path`` is required (SPEC-016 D-V6-117: no default schema, so no retired building can be simulated)."""

    if schema_path is None or not str(schema_path).strip():
        raise ValueError('make_citylearn_ev_dec_pomdp needs schema_path: there is no default schema (D-V6-117)')
    schema = Path(schema_path)
    return make_citylearn_dec_pomdp(
        schema,
        episode_time_steps=episode_time_steps,
        random_seed=random_seed,
        scenario=scenario,
        reward_aggregation=reward_aggregation,
        normalize_observations=normalize_observations,
        offline=offline,
        **citylearn_kwargs,
    )
