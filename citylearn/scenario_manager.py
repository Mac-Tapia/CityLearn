"""
Experimental Scenario Manager for MADRL Experiments

Implements the current 3-axis thesis setup:
- E1: Energy flexibility
- E2: Carbon emissions reduction
- E3: Economic cost optimization with integrated flexibility and carbon context

The previous resilience/demand-response wording is retained only in legacy
fields for compatibility; the active thesis axes are flexibility, CO2 and cost.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class ScenarioConfig:
    """Configuration for experimental scenario"""
    name: str  # 'E1', 'E2', 'E3'
    description: str
    
    # Tariff settings
    use_time_of_use: bool
    use_real_time_pricing: bool
    tariff_multiplier: float  # Base rate multiplier
    
    # Outage settings
    enable_outages: bool
    outage_frequency: float  # Outages per year
    outage_duration_min: int  # Hours
    outage_duration_max: int  # Hours
    
    # Legacy signal settings retained for backward compatibility with older runs.
    enable_dr_signals: bool
    dr_signal_threshold: float
    dr_response_required: bool
    
    # Reward weights (flexibility, carbon, cost)
    reward_weights: Dict[str, float]
    
    # KPI focus
    primary_kpi: str  # Which KPI to optimize for

    # Recorded tariff (catalog tariff_policy.mode == 'recorded', configs/scenarios_recorded.yaml): the prices of
    # each building's CSV are kept untouched (audit 2026-12-04; before, they were flattened to the annual mean
    # outside uc3m's recorded_tariff context).
    use_recorded_tariff: bool = False

    # Export tariff (SPEC-016 D-V6-69, owner 2026-12-04; citylearn.v3.export_tariff): the exported kWh is credited at
    # export_price_ratio x the import price of the step. None keeps the schema's setting, whose default is net
    # billing at the purchase price (export_tariff.NET_BILLING_SOURCE, a design assumption). A ratio needs its
    # provenance in export_price_source. An explicit export price series in the pricing CSV is never modified.
    export_price_ratio: Optional[float] = None
    export_price_source: Optional[str] = None


class ScenarioManager:
    """Manages experimental scenarios"""
    
    # E1: Flexibility Focus
    E1_CONFIG = ScenarioConfig(
        name="E1",
        description="Flexibility Scenario - load shifting, storage, EV flexibility and PV self-consumption",
        use_time_of_use=False,
        use_real_time_pricing=True,
        tariff_multiplier=1.0,
        enable_outages=False,
        outage_frequency=0,
        outage_duration_min=2,
        outage_duration_max=8,
        enable_dr_signals=False,
        dr_signal_threshold=0.8,
        dr_response_required=False,
        reward_weights={"flex": 0.60, "carbon": 0.15, "cost": 0.25},
        primary_kpi="peak_average"
    )
    
    # E2: Carbon Emissions Focus
    E2_CONFIG = ScenarioConfig(
        name="E2",
        description="Carbon Emissions Scenario - carbon-aware operation without legacy resilience reward",
        use_time_of_use=False,
        use_real_time_pricing=False,
        tariff_multiplier=1.0,
        enable_outages=False,
        outage_frequency=0,
        outage_duration_min=2,
        outage_duration_max=8,
        enable_dr_signals=False,
        dr_signal_threshold=0.8,
        dr_response_required=False,
        reward_weights={"flex": 0.25, "carbon": 0.60, "cost": 0.15},
        primary_kpi="carbon_emissions_total"
    )
    
    # E3: Economic Cost Focus
    E3_CONFIG = ScenarioConfig(
        name="E3",
        description="Cost Scenario - RTP pricing, peak reduction and dynamic-tariff optimization",
        use_time_of_use=False,
        use_real_time_pricing=True,
        tariff_multiplier=1.2,
        enable_outages=False,
        outage_frequency=0,
        outage_duration_min=2,
        outage_duration_max=8,
        enable_dr_signals=False,
        dr_signal_threshold=0.75,
        dr_response_required=False,
        reward_weights={"flex": 0.15, "carbon": 0.25, "cost": 0.60},
        primary_kpi="electricity_cost_total"
    )
    
    SCENARIOS = {
        "E1": E1_CONFIG,
        "E2": E2_CONFIG,
        "E3": E3_CONFIG,
    }
    
    def __init__(self):
        """Initialize scenario manager"""
        self.current_scenario: Optional[str] = None
        self.current_config: Optional[ScenarioConfig] = None
        self.outage_schedule: List[Tuple[int, int]] = []
    
    def select_scenario(self, scenario_name: str) -> ScenarioConfig:
        """Select and initialize a scenario
        
        Args:
            scenario_name: 'E1', 'E2', or 'E3'
        
        Returns:
            ScenarioConfig for the selected scenario
        """
        if scenario_name not in self.SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario_name}. Must be one of {list(self.SCENARIOS.keys())}")
        
        self.current_scenario = scenario_name
        self.current_config = self.SCENARIOS[scenario_name]
        # Explicit opt-in for new reproducible runs; legacy launchers retain
        # their historical composite tariffs and are never relabelled.
        import os
        catalog_path = os.environ.get('UC3M_SCENARIO_CATALOG')
        if catalog_path:
            from dataclasses import replace
            from pathlib import Path
            from uc3m.application.configuration import load_scenario_catalog
            definition = load_scenario_catalog(Path(catalog_path))[scenario_name]
            # The v3 reward reads its axis weights from this same catalog
            # (citylearn.reward_function.scenario_catalog_axis_weights), so a
            # validated derived policy (weight sensitivity) is supported; the
            # loader already rejects drift of the canonical E1-E3 policies.
            if not (definition.constraint_policy.ev_service_enabled
                    and definition.constraint_policy.bess_limits_enabled):
                raise ValueError('native simulator does not support disabled EV/BESS constraints')
            weights = definition.objective_policy.as_dict()['weights']
            self.current_config = replace(
                self.current_config,
                use_time_of_use=definition.tariff_policy.mode == 'tou',
                use_real_time_pricing=definition.tariff_policy.mode == 'rtp',
                use_recorded_tariff=definition.tariff_policy.mode == 'recorded',
                # Optional fields of the catalog tariff policy (uc3m); absent, the schema's export tariff holds.
                export_price_ratio=getattr(definition.tariff_policy, 'export_price_ratio', None),
                export_price_source=getattr(definition.tariff_policy, 'export_price_source', None),
                tariff_multiplier=definition.tariff_policy.multiplier,
                reward_weights={'flex': weights['flexibility'],
                                'carbon': weights['co2_emissions'],
                                'cost': weights['energy_cost']},
            )
        
        # Generate outage schedule if needed
        if self.current_config.enable_outages:
            self.outage_schedule = self._generate_outage_schedule()
        
        logger.info(
            "Selected scenario %s: %s",
            scenario_name,
            self.current_config.description,
        )
        
        return self.current_config
    
    def _generate_outage_schedule(self, year_hours: int = 8760, seed: Optional[int] = None) -> List[Tuple[int, int]]:
        """Generate random outage schedule for the year
        
        Args:
            year_hours: Total hours in year (8760 for standard year)
            seed: Random seed for reproducibility
        
        Returns:
            List of (start_hour, end_hour) tuples for outages
        """
        if seed is not None:
            np.random.seed(seed)
        
        config = self.current_config
        if config is None:
            raise RuntimeError("No scenario selected; call select_scenario() first")
        n_outages = int(np.random.poisson(config.outage_frequency))  # Random number of outages
        
        outages = []
        for _ in range(n_outages):
            # Random start hour
            start_hour = int(np.random.randint(0, year_hours))
            # Random duration
            duration = int(np.random.randint(config.outage_duration_min, config.outage_duration_max + 1))
            end_hour = min(start_hour + duration, year_hours)
            
            outages.append((start_hour, end_hour))
        
        # Sort by start hour
        outages.sort(key=lambda x: x[0])
        
        logger.info(
            "Generated %d outages for scenario %s",
            len(outages),
            self.current_scenario,
        )
        
        return outages
    
    def is_outage_hour(self, hour: int) -> bool:
        """Check if given hour is during an outage
        
        Args:
            hour: Hour of the year (0-8759)
        
        Returns:
            True if hour is during an outage, False otherwise
        """
        if self.current_config is None or not self.current_config.enable_outages:
            return False
        
        for start, end in self.outage_schedule:
            if start <= hour < end:
                return True
        
        return False
    
    def get_tariff_multiplier(self, hour: int) -> float:
        """Get tariff multiplier for given hour (TOU or RTP)
        
        Args:
            hour: Hour of the day (0-23)
        
        Returns:
            Tariff multiplier (1.0 = base rate)
        """
        config = self.current_config
        if config is None:
            return 1.0
        if config.use_time_of_use:
            # TOU: Peak (8-22h) = 1.5x, Off-peak = 0.5x
            hour_of_day = hour % 24
            if 8 <= hour_of_day < 22:
                return 1.5 * config.tariff_multiplier
            else:
                return 0.5 * config.tariff_multiplier
        
        elif config.use_real_time_pricing:
            # RTP: Simulate variable pricing with sinusoidal pattern + noise
            hour_of_year = hour % 8760
            base_price = 1.0 + 0.5 * np.sin(2 * np.pi * hour_of_year / 8760)
            noise = np.random.normal(0, 0.1)
            rtp = float(np.clip(base_price + noise, 0.5, 1.5))
            return rtp * config.tariff_multiplier
        
        else:
            return config.tariff_multiplier
    
    def get_dr_signal(self, hour: int, grid_load: float, threshold: float = 0.8) -> Optional[Dict]:
        """Get demand response signal if scenario enables it
        
        Args:
            hour: Current hour
            grid_load: Current grid load (0-1 normalized)
            threshold: Load threshold for triggering DR signal
        
        Returns:
            DR signal dict or None if not applicable
        """
        del hour  # Retained in the public API for compatibility with callers.
        config = self.current_config
        if config is None or not config.enable_dr_signals:
            return None
        
        # Trigger DR signal if grid load is high
        if grid_load > config.dr_signal_threshold:
            return {
                "type": "load_reduction",
                "target_reduction": 0.2 + 0.3 * (grid_load - threshold),  # 20-50% reduction
                "duration_hours": 2,
                "reward_bonus": 0.5 if config.dr_response_required else 0.0,
                "penalty": -0.3 if config.dr_response_required else 0.0
            }
        
        return None
    
    def _apply_export_tariff(self, env, config) -> None:
        """SPEC-016 D-V6-69 (owner 2026-12-04): the scenario's export price ratio, with its provenance, on every building."""
        ratio = getattr(config, 'export_price_ratio', None)
        if ratio is None:
            return
        from citylearn.v3 import export_tariff
        source = getattr(config, 'export_price_source', None)
        if not str(source or '').strip():
            raise ValueError(f'scenario {self.current_scenario}: export_price_ratio needs export_price_source')
        for building in getattr(env, 'buildings', []):
            if getattr(building, '_export_pricing_full', None) is None:
                export_tariff.configure(building, ratio=ratio, source=f'scenario {self.current_scenario}: {source}')

    def export_tariff_description(self, env) -> List[dict]:
        """Export tariff in force per building (mode, ratio, provenance)."""
        from citylearn.v3 import export_tariff
        return [{'building': b.name, **export_tariff.describe(b)} for b in getattr(env, 'buildings', [])]

    def apply_scenario_modifications(self, env) -> None:
        """Apply scenario-specific modifications to CityLearn environment.

        E1 (RTP, multiplier=1.0): Emphasize existing daily price variation (daily shape 1 ± 0.35)
            so the agent sees a meaningful peak/off-peak signal for load shifting.
        E2 (flat, multiplier=1.0): Replace dynamic pricing with the annual mean price so
            the agent must rely on the carbon intensity signal rather than price arbitrage.
        E3 (RTP, multiplier=1.2): Same daily amplification as E1 plus a 1.2× scale-up to
            increase the economic incentive for demand-response.

        The modifications are applied in-place to each building's pricing series. The
        original series shape (seasonal trend) is preserved; only amplitude and mean shift
        change to create scenario-appropriate incentive structures.
        """
        if self.current_config is None:
            logger.warning("No scenario selected. Call select_scenario() first.")
            return

        config = self.current_config
        modified_count = 0
        self._apply_export_tariff(env, config)
        if getattr(config, 'use_recorded_tariff', False):
            logger.info("Scenario %s: recorded tariffs kept for %d buildings.", self.current_scenario,
                        len(getattr(env, "buildings", [])))
            return

        for building in getattr(env, "buildings", []):
            pricing = getattr(building, "pricing", None)
            if pricing is None:
                continue

            # Access the FULL underlying array directly from __dict__ to avoid the
            # episode-window slice that TimeSeriesData.__getattribute__ applies.
            # Using the sliced property reads only the current episode window (e.g.,
            # rows 0–8759 for episode 0), and writing that slice back truncates the
            # full multi-year array — causing an IndexError on episode 2+ when
            # reset_data_sets() sets start_time_step=8760 and the pricing array
            # only has 8760 rows instead of the full simulation length.
            ep_full = getattr(pricing, "__dict__", {}).get("_electricity_pricing", None)
            if ep_full is None:
                continue

            prices = np.asarray(ep_full, dtype=float)
            n = len(prices)
            if n == 0:
                continue

            hours_of_day = np.arange(n) % 24

            if not config.use_real_time_pricing and config.tariff_multiplier == 1.0:
                # E2: flatten to annual-mean price so carbon signal dominates
                modified = np.full(n, float(np.nanmean(prices)))
            else:
                # E1 / E3: amplify existing daily variation and apply tariff multiplier.
                # daily_shape = 1 + 0.35 sin(2 pi (h - 3) / 24): 1.35 at hour 9, 0.65 at hour 21 and 1.0 at
                # hours 3 and 15 (the former comment said peak at 14 and trough at 3, which is false).
                daily_shape = 1.0 + 0.35 * np.sin(2.0 * np.pi * (hours_of_day - 3) / 24.0)
                modified = prices * daily_shape * config.tariff_multiplier

            # Write the full modified array directly into __dict__ so the entire
            # simulation range is preserved (not just the current episode window).
            # np.clip matches the [0, 1] bounds applied in Pricing.__init__.
            try:
                pricing.__dict__["_electricity_pricing"] = np.clip(
                    modified, 0.0, 1.0
                ).astype("float32")
                modified_count += 1
            except (AttributeError, TypeError):
                # Fall back to writing into the underlying DataFrame if the
                # property has no setter (older CityLearn v2 variants).
                data = getattr(pricing, "_data", None) or getattr(pricing, "data", None)
                if data is not None and hasattr(data, "__setitem__"):
                    col = "electricity_pricing"
                    if hasattr(data, "columns") and col in data.columns:
                        data.loc[data.index[:n], col] = modified
                        modified_count += 1

        scenario_type = (
            "flat_mean_price" if not config.use_real_time_pricing
            else f"rtp_daily_amplified_x{config.tariff_multiplier}"
        )
        logger.info(
            "Scenario %s: applied %s tariff to %d buildings.",
            self.current_scenario,
            scenario_type,
            modified_count,
        )

        if config.enable_outages:
            logger.info(
                "Outages enabled: %d scheduled outages",
                len(self.outage_schedule),
            )
    
    def get_scenario_description(self) -> Dict:
        """Get human-readable scenario description"""
        if self.current_config is None:
            return {}
        
        return {
            "scenario": self.current_scenario,
            "description": self.current_config.description,
            "tariff": "RECORDED" if getattr(self.current_config, "use_recorded_tariff", False) else (
                "TOU" if self.current_config.use_time_of_use
                else ("RTP" if self.current_config.use_real_time_pricing else "FLAT")),
            "outages_enabled": self.current_config.enable_outages,
            "n_outages": len(self.outage_schedule) if self.current_config.enable_outages else 0,
            "legacy_dr_signals_enabled": self.current_config.enable_dr_signals,
            "reward_weights": self.current_config.reward_weights,
            "primary_kpi": self.current_config.primary_kpi
        }
    
    @staticmethod
    def get_all_scenarios() -> Dict[str, str]:
        """Get all available scenarios"""
        return {
            "E1": ScenarioManager.E1_CONFIG.description,
            "E2": ScenarioManager.E2_CONFIG.description,
            "E3": ScenarioManager.E3_CONFIG.description,
        }


class ExperimentalDesign:
    """Earlier algorithm x scenario x seed experimental design (kept for older code and tests)

    Design:
    - 3 algorithms: HAPPO, MATD3, MAAC
    - 3 scenarios: E1 (flexibility), E2 (carbon), E3 (cost)
    - 12 random seeds
    - Total: 3 × 3 × 12 = 108 experiments

    This is not the current thesis design. The current campaign, factura_v24 (parent repository
    configs/experiments/iquitos.yaml) trains the 3 MADRL (HAPPO, MATD3, MAAC) and its stages, treatments and seeds come from that configuration
    and the parent campaign CLI, not from this class.
    """
    
    N_ALGORITHMS = 3
    N_SCENARIOS = 3
    N_SEEDS = 12
    N_EXPERIMENTS = N_ALGORITHMS * N_SCENARIOS * N_SEEDS
    
    ALGORITHMS = ["HAPPO", "MATD3", "MAAC"]
    SCENARIOS = ["E1", "E2", "E3"]
    SEEDS = list(range(N_SEEDS))  # 0..11 (canonical, matches citylearn.v3.config)
    
    def __init__(self):
        """Initialize experiment design"""
        self.experiments = self._generate_experiment_plan()
    
    def _generate_experiment_plan(self) -> List[Dict]:
        """Generate complete experiment plan"""
        experiments = []
        exp_id = 1
        
        for algo in self.ALGORITHMS:
            for scenario in self.SCENARIOS:
                for seed in self.SEEDS:
                    experiments.append({
                        "id": exp_id,
                        "algorithm": algo,
                        "scenario": scenario,
                        "seed": seed,
                        "n_episodes": 50,
                        "n_timesteps": 8760,  # 1 year hourly
                    })
                    exp_id += 1
        
        return experiments
    
    def get_experiment(self, exp_id: int) -> Dict:
        """Get experiment configuration by ID"""
        if 1 <= exp_id <= len(self.experiments):
            return self.experiments[exp_id - 1]
        else:
            raise ValueError(f"Invalid experiment ID: {exp_id}")
    
    def get_experiments_for_algorithm(self, algorithm: str) -> List[Dict]:
        """Get all experiments for a specific algorithm"""
        return [e for e in self.experiments if e["algorithm"] == algorithm]
    
    def get_experiments_for_scenario(self, scenario: str) -> List[Dict]:
        """Get all experiments for a specific scenario"""
        return [e for e in self.experiments if e["scenario"] == scenario]
    
    def get_experiments_for_seed(self, seed: int) -> List[Dict]:
        """Get all experiments for a specific seed"""
        return [e for e in self.experiments if e["seed"] == seed]
    
    def get_total_experiments(self) -> int:
        """Get total number of experiments"""
        return len(self.experiments)
    
    def summary(self) -> Dict:
        """Get experimental design summary"""
        return {
            "total_experiments": self.N_EXPERIMENTS,
            "algorithms": self.ALGORITHMS,
            "n_algorithms": self.N_ALGORITHMS,
            "scenarios": self.SCENARIOS,
            "n_scenarios": self.N_SCENARIOS,
            "seeds": self.SEEDS,
            "n_seeds": self.N_SEEDS,
            "episodes_per_experiment": 50,
            "timesteps_per_episode": 8760,
            "total_timesteps": self.N_EXPERIMENTS * 50 * 8760
        }
