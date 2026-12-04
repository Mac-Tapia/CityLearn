# Decisions implemented here (governance/decision_traceability.yaml):
#   D-V6-12: one agent per building
#   D-M3-25: the reward axis references from the uncontrolled run of the loaded split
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


# Library default inherited from the retired 17-building dataset; the thesis campaign never uses it (D-V6-62).
DEFAULT_17_BUILDING_EV_SCHEMA = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "datasets"
    / "citylearn_iquitos_2023_2025"
    / "schema.json"
)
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
        # SPEC-016 D-V6-8 / FR-016.10: the bill state the reward prices (month peak in the 18:00-23:00 block,
        # block membership and demand rate) is part of every agent's observation.
        from citylearn.v3.bill import tracker_for
        self._bill = tracker_for(env)
        self._bill_normalized = _normalized_observations(env)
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
            from citylearn.v3.baseline import uncontrolled_net_series
            buildings = getattr(core, "buildings", [])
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
                                        "month": months})
            reward_function.set_baseline_series(
                [uncontrolled_net_series(b) for b in buildings],
                [np.asarray(b.pricing.electricity_pricing, dtype=float) for b in buildings],
                [np.asarray(b.carbon_intensity.carbon_intensity, dtype=float) for b in buildings],
                bill_series=bill_series)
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

        return np.concatenate(values).astype(np.float32, copy=False)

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
        if getattr(self, "_bill", None) is not None:
            from citylearn.v3.bill import FIELDS
            names = names + list(FIELDS)
        return names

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
        bill = getattr(self, "_bill", None)
        if bill is not None:
            t = int(bill.base.time_step)
            out = {
                agent: np.concatenate([
                    value,
                    np.asarray(bill.observe(self._agent_index[agent], t, self._bill_normalized), dtype=np.float32),
                ]).astype(np.float32)
                for agent, value in out.items()
            }
        return out

    def _clip_action(self, agent: str, action) -> np.ndarray:
        space = self._action_spaces[agent]
        array = np.asarray(action, dtype=np.float32)
        return np.clip(array, space.low, space.high).astype(np.float32, copy=False)

    def _reward_vector(self, rewards) -> np.ndarray:
        array = np.asarray(rewards, dtype=np.float32).reshape(-1)

        if array.size == self.num_agents:
            return array

        scalar = float(array.mean()) if array.size > 0 else 0.0
        return np.full(self.num_agents, scalar, dtype=np.float32)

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


def make_citylearn_dec_pomdp(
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
    """Create a Dec-POMDP wrapper for any CityLearn v2 schema/dataset."""

    schema = resolve_citylearn_schema_path(schema_path)
    init_kwargs = dict(citylearn_kwargs)
    if episode_time_steps is not None:
        init_kwargs["episode_time_steps"] = episode_time_steps
    if random_seed is not None:
        init_kwargs["random_seed"] = random_seed
    env = CityLearnEnv(
        str(schema),
        central_agent=False,
        offline=offline,
        **init_kwargs,
    )

    if scenario is not None:
        from citylearn.scenario_manager import ScenarioManager

        manager = ScenarioManager()
        manager.select_scenario(scenario)
        manager.apply_scenario_modifications(env)

    if normalize_observations:
        from citylearn.wrappers import NormalizedObservationWrapper

        env = NormalizedObservationWrapper(env)

    return CityLearnDecPOMDPEnv(
        env,
        reward_aggregation=reward_aggregation,
        scenario=scenario,
    )


def make_citylearn_17_building_ev_dec_pomdp(
    schema_path: Optional[Path | str] = None,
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

    Without ``schema_path`` it falls back to the library default inherited from the retired 17-building dataset
    (kept for the earlier tests); the thesis campaign passes the schema of its configured site explicitly
    (14 buildings in iquitos_v6_trial14, SPEC-016 D-V6-62)."""

    schema = Path(schema_path) if schema_path is not None else DEFAULT_17_BUILDING_EV_SCHEMA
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
