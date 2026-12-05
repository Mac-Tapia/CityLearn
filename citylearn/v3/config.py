"""Configuration objects for CityLearn v3 MADRL experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple

from citylearn.dec_pomdp import DEFAULT_17_BUILDING_EV_SCHEMA

# Inherited library default (audit 2026-12-04), NOT the campaign seeds: factura_v21 reads them from the parent's
# configs/experiments/iquitos.yaml (development 901-903, confirmatory 1001-1012).
N_SEEDS = 12
SEEDS: Tuple[int, ...] = tuple(range(N_SEEDS))  # 0..11


@dataclass(frozen=True)
class CityLearnV3ExperimentConfig:
    """Configuration for a CityLearn v3 MADRL experiment.

    The defaults are the library's inherited ones: the earlier 17-building +
    EV Iquitos dataset bundled under ``CityLearn/data/datasets/`` (kept because
    older code and tests depend on it; it is not the current thesis dataset)
    and the 3 MADRL of the thesis. The current
    campaign (factura_v21, parent ``configs/experiments/iquitos.yaml``) passes
    ``schema_path`` explicitly (``data/campaigns/iquitos_v6_trial14``, 14
    buildings, SPEC-016 D-V6-62) and trains HAPPO, MATD3 and MAAC. The v3 layer is generic for
    any CityLearn v2 schema. Algorithm internals must come from the official
    repositories recorded in ``citylearn.official_madrl``.
    """

    # Inherited library default (earlier 17-building dataset); the thesis passes schema_path explicitly.
    schema_path: Path = DEFAULT_17_BUILDING_EV_SCHEMA
    # The 3 MADRL of the thesis (owner, 2026-12-03); other backends register through citylearn.v3.backend_contract.
    algorithms: Tuple[str, ...] = ("HAPPO", "MATD3", "MAAC")
    scenarios: Tuple[str, ...] = ("E1", "E2", "E3")
    seeds: Tuple[int, ...] = SEEDS
    episode_time_steps: int = 8760
    reward_aggregation: str = "team_mean"
    reward_function: str = "citylearn.v3.reward.CityLearnV3MADRLRewardFunction"
    central_agent: bool = False
    normalize_observations: bool = False
    backend_policy: str = "official_repository"
    use_citylearn_v2_kpis: bool = True
    multiobjective_method: str = "TOPSIS"   # inherited default; the campaign selection is uc3m/multicriteria (SPEC-015)
    marl_framework: str = "MARLlib"
    expose_all_citylearn_v2_kpis: bool = True
    citylearn_kwargs: Dict[str, Any] = field(default_factory=dict)
    model: Dict[str, Any] = field(
        default_factory=lambda: {
            "hidden_sizes": [512, 512],
            "core_arch": "mlp",
            "recurrent_option": ["gru", "lstm"],
        }
    )
    hyperparameters: Dict[str, Any] = field(
        default_factory=lambda: {
            "actor_lr": 1e-4,
            "critic_lr": 5e-4,
            "gamma": 0.9999,   # inherited default; the campaign searches gamma in {0.99, 0.999} (configs/algorithms/native.yaml)
            "batch_size": 256,
            "replay_buffer_size": 1_000_000,
            "tau": 0.005,
            "ppo_clip": 0.2,
            "matd3_policy_delay": 2,
            "maac_attention_heads": 4,
        }
    )

    @property
    def experiment_count(self) -> int:
        return len(self.algorithms) * len(self.scenarios) * len(self.seeds)

    def for_smoke_test(self, *, episode_time_steps: int = 4) -> "CityLearnV3ExperimentConfig":
        """Return a tiny config that preserves the same schema and interfaces."""

        return CityLearnV3ExperimentConfig(
            schema_path=self.schema_path,
            algorithms=self.algorithms,
            scenarios=("E1",),
            seeds=(0,),
            episode_time_steps=episode_time_steps,
            reward_aggregation=self.reward_aggregation,
            central_agent=self.central_agent,
            normalize_observations=self.normalize_observations,
            backend_policy=self.backend_policy,
            use_citylearn_v2_kpis=self.use_citylearn_v2_kpis,
            multiobjective_method=self.multiobjective_method,
            marl_framework=self.marl_framework,
            expose_all_citylearn_v2_kpis=self.expose_all_citylearn_v2_kpis,
            citylearn_kwargs=self.citylearn_kwargs,
            model=self.model,
            hyperparameters=self.hyperparameters,
        )
