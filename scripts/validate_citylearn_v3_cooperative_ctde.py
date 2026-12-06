"""Validate the CityLearn v3 MADRL cooperative CTDE contract.

Covers the 3 MADRL built into the v3 layer (HAPPO, MATD3, MAAC), the ones the thesis campaign trains. The site
schema is required (SPEC-016 D-V6-117) and the expected agent count is the number of buildings it includes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from citylearn.v3 import describe_environment, make_citylearn_v3_env


ALGORITHMS = ["HAPPO", "MATD3", "MAAC"]
SCENARIOS = ["E1", "E2", "E3"]


def _included_buildings(schema_path: Path) -> int:
    """Buildings the schema includes: one agent per building."""

    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    return sum(1 for building in schema.get("buildings", {}).values() if building.get("include", True))


def validate_contract(schema_path: Path, seed: int, episode_time_steps: int) -> Dict[str, Any]:
    """Validate cooperative rewards and CTDE state for all MADRL backends."""

    rows: List[Dict[str, Any]] = []
    expected_agents = _included_buildings(schema_path)

    for algorithm in ALGORITHMS:
        for scenario in SCENARIOS:
            env = make_citylearn_v3_env(
                schema_path=schema_path,
                scenario=scenario,
                seed=seed,
                episode_time_steps=episode_time_steps,
                madrl_algorithm=algorithm,
            )
            description = describe_environment(env)
            observation_dim_sum = sum(description["observation_dims"].values())

            if description["reward_aggregation"] != "team_mean":
                raise AssertionError(
                    f"{algorithm} {scenario} reward aggregation is "
                    f"{description['reward_aggregation']!r}, expected 'team_mean'."
                )

            if description["num_agents"] != expected_agents:
                raise AssertionError(
                    f"{algorithm} {scenario} has {description['num_agents']} agents, "
                    f"expected {expected_agents} (buildings included by the schema)."
                )

            if description["state_dim"] != observation_dim_sum:
                raise AssertionError(
                    f"{algorithm} {scenario} CTDE state_dim={description['state_dim']} "
                    f"does not match observation sum={observation_dim_sum}."
                )

            if description["reward_metadata"]["not_using_marl_base_weights"] is not True:
                raise AssertionError(
                    f"{algorithm} {scenario} is using MARL base reward weights."
                )

            _, _ = env.reset(seed=seed)
            actions = {
                agent: np.zeros(env.action_space(agent).shape, dtype=np.float32)
                for agent in env.agents
            }
            _, rewards, _, _, infos = env.step(actions)
            rounded_rewards = {round(float(value), 8) for value in rewards.values()}

            if len(rounded_rewards) != 1:
                raise AssertionError(
                    f"{algorithm} {scenario} does not share one team reward: {rewards}."
                )

            if not all("team_reward" in info for info in infos.values()):
                raise AssertionError(f"{algorithm} {scenario} is missing team_reward.")

            if not all("individual_reward" in info for info in infos.values()):
                raise AssertionError(
                    f"{algorithm} {scenario} is missing individual_reward."
                )

            rows.append(
                {
                    "algorithm": algorithm,
                    "scenario": scenario,
                    "agents": description["num_agents"],
                    "reward_aggregation": description["reward_aggregation"],
                    "state_dim": description["state_dim"],
                    "obs_dim_sum": observation_dim_sum,
                    "shared_reward_value": next(iter(rounded_rewards)),
                    "reward_profile": description["reward_metadata"].get("profile"),
                    "not_using_marl_base_weights": description["reward_metadata"].get(
                        "not_using_marl_base_weights"
                    ),
                }
            )
            env.close()

    return {"status": "passed", "rows": rows}


def main() -> None:
    """Run the CLI validator."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schema-path",
        type=Path,
        required=True,
        help="CityLearn schema of the site; there is no default dataset (SPEC-016 D-V6-117).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/validation/cooperative_ctde_validation.json"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-time-steps", type=int, default=2)
    args = parser.parse_args()

    payload = validate_contract(
        schema_path=args.schema_path,
        seed=args.seed,
        episode_time_steps=args.episode_time_steps,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"status": payload["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
