# Decisions implemented here (governance/decision_traceability.yaml):
#   D-V6-50: cost axis in thirds with the bill demand charge
#   D-M3-25: terms and axes normalized by their magnitude in the uncontrolled run (set_baseline_series)
#   D-V6-75: the demand charge spread through a pending debt (cap c x p_ref per step, the rest at the last step)
#   D-V6-97: carbon_ev_direct, the direct CO2 the EVs avoid, half of the CO2 axis (profile thesis_indicators_v9):
#            tailpipe CO2 of the replaced combustion vehicle over the km of the trips the EV batteries served
#   D-V6-125: carbon_ev_direct spread through a pending credit (cap c x d_ref per step, the rest at the last step)
#   D-V6-135: the connection point has an import limit only; export is never limited nor penalized (owner 2026-12-15)
"""CityLearn v3 MADRL thesis reward (moved from citylearn.reward_function, 2026-11-01).

Canonical dotted path: ``citylearn.v3.reward.CityLearnV3MADRLRewardFunction``.
``citylearn.reward_function`` keeps a lazy alias to this same class object so
older dotted paths and checkpoints keep resolving. Base CityLearn rewards
(MARL, SolarPenaltyReward, ...) stay in ``citylearn.reward_function``.

Current profile: thesis_indicators_v9 (SPEC-016 D-V6-97, 2026-12-05: the v8 profile of SPEC-015 D-M3-25 with
the CO2 axis split into an indirect half, the grid terms carbon_net and carbon_ci_import, and a direct half,
carbon_ev_direct: the tailpipe CO2 of the combustion vehicle each EV replaces, over the km of the trips its battery
served, owner 2026-12-05), shared by the 3 MADRL (HAPPO, MATD3, MAAC) and by the generic MADRL
profile that any other backend registered in the v3 layer receives. One
dense term per thesis indicator, grouped in three axes (flexibility, CO2, cost)
with subweights in thirds. Every term and every axis is divided by its mean
magnitude in the uncontrolled run of the loaded split (``set_baseline_series``):
the cost axis reference includes the peak-demand billing replayed with the
``BillTracker`` rule, and the import-weighted carbon term has its own reference.
Without control each weighted axis therefore has mean magnitude equal to its
E1/E2/E3 weight; SPEC-015 D-M3-25 records this on iquitos_v6_trial14 train_2023
(8760 steps) for E1, E2 and E3, with the daily_peak term saturating (its sat_daily_peak flag in calculate) in 11 % of
the steps. The team_mean payoff keeps one identical-interest game.

Demand charge (SPEC-016 D-V6-75, owner 2026-12-04): the reward does not emit the demand charge in the step that
raises the month block peak. The gross charge (rate x increase) joins a pending debt of the building; every step
emits min(debt, c x p_ref_i), c = ``peak_billing_spread_c`` (10, a reward-scaling design parameter) and p_ref_i
the building's cost_term reference, and the last step of the episode emits the rest, so the episode total is the
gross charge. The debt over c x p_ref_i is a local observation of every agent (``bill_demand_charge_debt``,
citylearn.dec_pomdp), so the reward stays Markovian for actor and critic. The bill and the KPIs settle the real
month peak unchanged (citylearn.v3.bill).

Direct CO2 (SPEC-016 D-V6-125, owner 2026-12-06): the avoided tailpipe CO2 of carbon_ev_direct is counted at the
step a served trip is recorded, an impulse; it joins a pending credit of the building and every step emits
min(credit, c x d_ref_i), c = ``ev_direct_spread_c`` (10), the last step the rest. The credit over c x d_ref_i is a
local observation of every agent (``ev_direct_co2_credit``, citylearn.dec_pomdp); the KPI keeps each step's value.

Export (SPEC-016 D-V6-69, owner 2026-12-04): PV and V2G surplus is stored in the BESS or exported to the public
grid, never wasted, and the export enters the three axes: cost and CO2 on building net consumption, flexibility on
the bidirectional district net power (|P| peak, |dP| ramp). The exported kWh is paid the export price of the step,
the observation key ``electricity_export_pricing`` (column of the pricing CSV; iquitos_v6_trial15: Osinergmin
PEMP of Electro Oriente MT, generation component only, a design assumption without a legal basis in force), never
the purchase price; it displaces thermal generation at the constant carbon intensity (D-V6-67). Net billing at the
purchase price (owner decision 2026-11-01, fresh_kpi_aligned_v6_net_billing) holds only for datasets without
``export_tariff`` (trial14 and earlier; citylearn.v3.export_tariff.NET_BILLING_SOURCE). The
store-or-export decision is left to the weighted E1/E2/E3 compromise under the
team_mean common payoff.
"""
from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union

import contextlib
import copy
import numpy as np

from citylearn.data import ZERO_DIVISION_PLACEHOLDER
from citylearn.reward_function import Electric_Vehicles_Reward_Function
from citylearn.v3.export_tariff import settle_scalar as _settle_step

# SPEC-016 D-V6-101: references fitted on the training split, installed by frozen_baseline_references().
_FROZEN_BASELINE_REFERENCES: dict = {"refs": None}


@contextlib.contextmanager
def frozen_baseline_references(refs):
    """Serve train-fitted v3 reward references to every reward built inside the block (None: no override)."""
    previous = _FROZEN_BASELINE_REFERENCES["refs"]
    _FROZEN_BASELINE_REFERENCES["refs"] = copy.deepcopy(dict(refs)) if refs else None
    try:
        yield
    finally:
        _FROZEN_BASELINE_REFERENCES["refs"] = previous


# SPEC-016 D-V6-103 (owner 2026-12-05, «aprender los límites», «máxima demanda de 2023»): import limit of the
# connection point with the public grid, kW (SPEC-016 D-V6-135, owner 2026-12-15: no export limit is read). The
# campaign fits it from the design-year bills (uc3m.application.dataset.grid_connection) and installs it here; a reward
# built inside the block keeps it and its dso_excess term is active. Nothing is curtailed: the limit is a learning
# signal, every surplus kWh is exported.
_GRID_CONNECTION: dict = {"limits": None}


@contextlib.contextmanager
def grid_connection_limits(limits):
    """Serve {'import_kw', 'export_kw'} of the connection point to every reward built inside the block (None: none)."""
    previous = _GRID_CONNECTION["limits"]
    _GRID_CONNECTION["limits"] = dict(limits) if limits else None
    try:
        yield
    finally:
        _GRID_CONNECTION["limits"] = previous

CITYLEARN_V3_HIERARCHY_LEVELS = {
    "primary": 0.60,
    "secondary": 0.25,
    "residual": 0.15,
}

# Compensatory hierarchy: the primary objective has a strict majority of the
# normalized axis reward, while the other objectives remain active.  This is a
# weighted-sum preference hierarchy, not lexicographic/pre-emptive optimization.
# The cyclic order is balanced: every axis receives each hierarchy level once
# across E1/E2/E3, so no thesis objective has greater aggregate exposure.
CITYLEARN_V3_AXIS_PRIORITY_ORDER = {
    "E1": ("flex", "cost", "carbon"),
    "E2": ("carbon", "flex", "cost"),
    "E3": ("cost", "carbon", "flex"),
}


def _build_hierarchical_axis_reward_weights() -> Mapping[str, Mapping[str, float]]:
    axes = {"flex", "carbon", "cost"}
    levels = CITYLEARN_V3_HIERARCHY_LEVELS

    if not levels["primary"] > levels["secondary"] > levels["residual"] > 0.0:
        raise ValueError("CityLearn v3 hierarchy must satisfy primary > secondary > residual > 0")
    if levels["primary"] <= levels["secondary"] + levels["residual"]:
        raise ValueError("CityLearn v3 primary hierarchy weight must exceed the non-primary sum")
    if not np.isclose(sum(levels.values()), 1.0, atol=1.0e-12):
        raise ValueError("CityLearn v3 hierarchy levels must sum to 1.0")

    weights = {}
    for scenario, order in CITYLEARN_V3_AXIS_PRIORITY_ORDER.items():
        if len(order) != 3 or set(order) != axes:
            raise ValueError(f"Invalid CityLearn v3 axis priority order for {scenario}: {order}")
        weights[scenario] = {
            order[0]: levels["primary"],
            order[1]: levels["secondary"],
            order[2]: levels["residual"],
        }

    for axis in axes:
        assigned = sorted(weights[scenario][axis] for scenario in weights)
        if not np.allclose(assigned, sorted(levels.values()), atol=1.0e-12):
            raise ValueError(f"CityLearn v3 hierarchy is not cyclically balanced for axis {axis}")

    return weights


CITYLEARN_V3_AXIS_REWARD_WEIGHTS = _build_hierarchical_axis_reward_weights()


def _catalog_digest(catalog_path) -> str:
    """sha256 of a scenario catalog plus the objective policies file it references.

    Same digest as ``uc3m.application.training.fresh_campaign.catalog_sha256``.
    """
    import hashlib
    from pathlib import Path

    import yaml

    catalog_path = Path(catalog_path)
    payload = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    policies = catalog_path.parent / payload["objective_policies_file"]
    digest = hashlib.sha256()
    for path in (catalog_path, policies):
        digest.update(path.name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def scenario_catalog_axis_weights(scenario: str, catalog_path=None):
    """Axis weights of ``scenario`` read from the project scenario catalog.

    The catalog (``UC3M_SCENARIO_CATALOG`` when ``catalog_path`` is None) is the
    single source of the E1/E2/E3 weights (configs/objective_policies.yaml) or a
    generated sensitivity catalog. Returns ``(weights, source)`` or ``None`` when
    no catalog is configured. A configured but unreadable catalog raises: the
    reward never silently falls back to another table.
    """
    import os
    from pathlib import Path

    path = catalog_path or os.environ.get("UC3M_SCENARIO_CATALOG")
    if not path:
        return None
    from uc3m.application.configuration import load_scenario_catalog

    definition = load_scenario_catalog(Path(path))[str(scenario).upper()]
    weights = definition.objective_policy.as_dict()["weights"]
    return (
        {
            "flex": float(weights["flexibility"]),
            "carbon": float(weights["co2_emissions"]),
            "cost": float(weights["energy_cost"]),
        },
        {
            "kind": "scenario_catalog",
            "path": str(path),
            "sha256": _catalog_digest(path),
            "objective_policy_id": definition.objective_policy.policy_id,
        },
    )


# v6 — fresh_kpi_aligned_v6_net_billing (owner decision 2026-11-01): as v5, but the
#   export enters the three axes (CO2 displaced by injected PV, bidirectional |P| peak); signed terms are bounded
#   symmetrically. Since D-V6-69 (2026-12-04) the export is paid electricity_export_pricing; net billing at the
#   purchase price remains only for datasets without export_tariff (trial14 and earlier).
# v5 — fresh_kpi_aligned_v5 (audit 2026-11-01, authorized by the owner):
# · no internal team mixing: the reward returns local terms and the Dec-POMDP
#   wrapper applies reward_aggregation="team_mean", so every agent receives the
#   same common-payoff team reward (the former 0.70/0.30 mixing had no effect
#   under team_mean and is removed; passing team_reward_ratio is an error);
# · flexibility on the coincident district net power: convex (squared) peak and
#   linear ramp, normalized per building by peak/ramp references;
# · CO2 = building import x carbon intensity, cost = building import x price,
#   linear and without offsets or export credits, as the KPI catalog
#   (configs/evaluation/kpis.yaml) defined them then (superseded: v6 credits the export, D-V6-69);
# · EV service/violation and BESS cycling are penalties only, outside the
#   weighted three-axis vector; the base EV self-production/self-consumption
#   energy incentives are not used;
# · every normalized term is bounded (term_bound for axes, 1.0 for constraint
#   terms) and its saturation recorded.
# v7 — thesis_indicators_v7 (owner 2026-11-01: «implementar todos los KPIs en el
#   entrenamiento»): one dense term per thesis indicator (tesis Tabla 2.1, ~548-600;
#   cap2 §2.2.8), grouped in its axis with declared subweights that sum 1; terms whose
#   formula or parameter is not defined in the thesis are declared pending_owner with
#   weight 0 (never invented). See CITYLEARN_V3_REWARD_TERMS.
# v8 — thesis_indicators_v8 (owner 2026-12-03, SPEC-015 D-M3-25): the v7 terms, each term and each axis
#   divided by its mean magnitude in the uncontrolled run of the loaded split (set_baseline_series), so without
#   control every weighted axis contributes exactly its E1/E2/E3 weight. Profile of factura_v21 (retired).
# v9 — thesis_indicators_v9 (owner 2026-12-05, SPEC-016 D-V6-97, order 'añadelo'): the v8 profile plus the direct
#   CO2 the EVs avoid (tailpipe CO2 of the combustion vehicle of each class over the km of the trips the EV batteries
#   served, owner 2026-12-05: «el CO2 directo es por cambio de VE de combustión interna») as the direct half of the CO2 axis (the grid terms are the indirect half; the E1/E2/E3 axis weights do
#   not change), normalized by its own uncontrolled magnitude like the others.
#   Without the class factors in the schema the term is not applicable and the axis keeps the v8 halves.
CITYLEARN_V3_REWARD_PROFILE_VERSION = "thesis_indicators_v9"   # D-V6-97: CO2 axis = indirect (grid) + direct (EV)

# term -> (axis, thesis indicator / CityLearn KPI, source, status). Subweights per axis
# live in the profile (flex_subweights, carbon_subweights, cost_subweights).
CITYLEARN_V3_REWARD_TERMS = {
    "daily_peak": ("flex", "peak_average", "tesis Tabla 2.1 D-VD.1 Dim1 (~553); increment of the daily max|P| (the v3 KPI definition; the fork's evaluate_v2 uses |P| too since D-V6-64, upstream CityLearn signed P)", "defined"),
    "ramp": ("flex", "ramping_average", "tesis D-VD.1 Dim2 (~558); |P(t)-P(t-1)| both directions, linear since 2026-12-04 (cap2 §2.2.8 wrote beta1*(dP)^2)", "defined"),
    "load_factor": ("flex", "one_minus_load_factor_average", "tesis D-VD.1 Dim3 (~563); exact daily increment of 1-mean|P|/max|P|", "defined"),
    "dso_excess": ("flex", "dso_excess", "cap2.md:345-349 r^(3) beta2 term; SPEC-016 D-V6-103 (owner 2026-12-05): max(0, P - L_imp) on the district net power, L_imp = sum of the design-year bill maximum demand (2655.5 kW), linear like the ramp (D-V6-64); SPEC-016 D-V6-135 (owner 2026-12-15): export is never an excess, no export limit; not applicable without a limit", "defined"),
    "carbon_net": ("carbon", "carbon_emissions_total", "tesis D-VD.2 Dim1 (~568); cap2 §2.2.8 xi*max(0,P)-xi_disp*max(0,-P), xi_disp = xi (export displaces thermal generation, D-V6-67)", "defined"),
    "carbon_delta": ("carbon", "carbon_emissions_delta", "tesis D-VD.2 Dim2 (~573); per step (P - P_baseline)*xi, baseline = CityLearn WITHOUT_STORAGE_BUT_WITH_PV", "defined"),
    "carbon_ci_import": ("carbon", "ci_weighted_consumption", "tesis D-VD.2 Dim3 (~578): CI-weighted consumption, import weighted by hourly CI, max(0,P)*xi", "defined"),
    "carbon_ev_direct": ("carbon", "ev_co2_avoided_direct", "SPEC-016 D-V6-97 (owner 2026-12-05, 'el CO2 directo es por cambio de VE de combustion interna'): minus the tailpipe CO2 the EVs avoid in the step, sum over vehicle classes of the trip energy the batteries served (internal/runtime.py _endogenous_trip, above the 1 - DoD floor) / kwh_per_km x tailpipe_co2_kg_per_km of the class (schema electric_vehicle_classes, ev_v6.yaml); unserved trips, V2G cycles, losses and the final SOC do not count", "defined"),
    "cost_net": ("cost", "electricity_cost_total", "tesis D-VD.3 Dim1 (~583); cap2 §2.2.8 p_imp*max(0,P)-p_exp*max(0,-P), p_exp = electricity_export_pricing (D-V6-69; = p_imp only without export_tariff)", "defined"),
    "cost_delta": ("cost", "electricity_cost_delta", "tesis D-VD.3 Dim2 (~588); per step settle(P) - settle(P_baseline), import at p_imp and export at electricity_export_pricing (SPEC-016 D-V6-121)", "defined"),
    "cost_peak_billing": ("cost", "peak_billing", "tesis D-VD.3 Dim3 (~593, 974); SPEC-016 D-V6-8 / D04: in a block hour p_pot*max(0, P - month peak so far in 18:00-23:00), p_pot from bill_tariff_<b>.csv (Osinergmin, D02); monthly sum = p_pot*block peak; 15-min window = 1 hourly step", "defined"),
    "cost_price_signal": ("cost", "price_signal_deviation", "tesis D-VD.3 Dim3 (~593); CityLearn v3 defines it per episode (objectives.py:360), no per-step form", "pending_owner"),
}
_CITYLEARN_V3_BASE_PROFILE = {
    "axis_weight_multipliers": {"flex": 1.00, "carbon": 1.00, "cost": 1.00},
    "ev_weight": 0.25,
    # SPEC-016 D-V6-53 / P-V6-25 (confirmed by the owner, 2026-11-08): comfort penalty outside the weighted axes, like the
    # EV and BESS constraints, with the EV weight; only occupied hours of buildings with a cooling set point.
    "comfort_weight": 0.25,
    "reward_scale": 1.00,
    # Within-axis shares of the flexibility term (sum 1).
    # Subweights inside each axis (sum 1, identical for every MADRL profile and E1/E2/E3: the 3 MADRL of
    # the current campaign and the generic MADRL profile); the
    # thesis gives no beta values, so defined terms share the axis equally and
    # pending_owner terms carry 0 until the owner fixes their formula or parameter.
    # SPEC-016 D-V6-103: dso_excess joins the defined flexibility terms (1/4 each); a site without connection limits
    # drops it and keeps 1/3 each (_without_term).
    "flex_subweights": {"daily_peak": 0.25, "ramp": 0.25, "load_factor": 0.25, "dso_excess": 0.25},
    # SPEC-016 D-V6-64 (audit 2026-12-04): the uncontrolled net P_b is exogenous, so xi (P - P_b) = xi P - const and
    # the delta terms only doubled the weight of the net term (effective 2/3 net, 1/3 import). They leave the
    # weighted reward (subweight 0, still computed and still KPIs); the remaining terms share each axis 1/2-1/2.
    # SPEC-016 D-V6-97 (owner 2026-12-05: "los pesos de emisiones de CO2 deberían dividirse en 2, indirecta y
    # directa, para no variar la matriz"): the CO2 axis keeps its E1/E2/E3 weight and is split in halves, the
    # indirect reduction (grid: carbon_net and carbon_ci_import, 1/4 each) and the direct reduction
    # (carbon_ev_direct, 1/2). A building or schema without the EV class factors drops the direct term and keeps
    # the v8 halves of the indirect terms (_without_term).
    "carbon_subweights": {"carbon_net": 0.25, "carbon_delta": 0.0, "carbon_ci_import": 0.25,
                          "carbon_ev_direct": 0.5},
    # Owner 2026-11-07 (D04) split the cost axis in thirds; D-V6-64 (2026-12-04) drops cost_delta to 0 for the reason
    # above, so cost_net and cost_peak_billing share it 1/2-1/2. Without a bill tariff in the schema the demand
    # term is not applicable and its half goes back to cost_net (weight 1; cost_delta stays 0, _without_term).
    "cost_subweights": {"cost_net": 0.5, "cost_delta": 0.0, "cost_peak_billing": 0.5,
                        "cost_price_signal": 0.0},
    "dso_limit_kw": None,
    # Per-building references used to normalize district and building terms.
    "peak_reference_kw": 25.0,
    "ramp_reference_kw": 15.0,
    "import_reference_kwh": 20.0,
    # SPEC-015 D-M3-23: each building's import and peak references grow by max(1, q / import_reference_kwh), q this
    # quantile of its own uncontrolled load (base + cooling + heating, citylearn.dec_pomdp) in the loaded split. With one 20 kWh reference for every building the
    # carbon and cost terms of five buildings sat at term_bound in 88-100 % of the train_2023 hours (measured before D-V6-62).
    "building_reference_quantile": 0.95,
    "term_bound": 4.0,
    # SPEC-016 D-V6-75 (owner 2026-12-04): the demand charge of a step (rate x increase of the month block peak) is
    # added to a pending debt of the building; each step emits min(debt, c x p_ref_i), p_ref_i the building's
    # cost_term reference of the uncontrolled run, and the last step of the episode emits the rest, so the
    # episode total equals the gross charge exactly. c is a reward-scaling design parameter (Henderson et al. 2018,
    # Engstrom et al. 2020): no step but the last exceeds c in normalized units. trial15 E1 measured the gross term
    # at 500 x its mean (Building_13, t = 7314), which made term_bound 1000, i.e. no bound in practice.
    "peak_billing_spread_c": 10.0,
    # SPEC-016 D-V6-125 (owner 2026-12-06, «repartir con deuda»): the avoided tailpipe CO2 of carbon_ev_direct
    # (D-V6-97) is an impulse, recorded only at the step a served trip is counted. Measured on iquitos_v6_trial27
    # train_2023 E1 without control: non-zero in about 3 % of the hours and up to 331 x its mean (Building_11,
    # t = 7593), which raised the global term_bound to 662 for every term. The same rule as D-V6-75: each step's
    # avoided kg joins a pending credit of the building, every step emits min(credit, c x d_ref_i) (d_ref_i the
    # building's carbon_ev_direct_term reference) and the last step emits the rest, so the episode total, the KPI
    # and the reference are unchanged; the pending credit over c x d_ref_i is a local observation.
    "ev_direct_spread_c": 10.0,
    "bess_cycle_weight": 0.10,
    # Audit 2026-12-04: the cycling term is |delta SOC| x capacity / (nominal power x step), the energy moved as a
    # share of what the BESS can move in one step (linear, 1 only at full power). bess_cycle_scale (|delta SOC|
    # that saturated the former term) is kept for a reward function without the buildings attached.
    "bess_cycle_scale": 0.05,
    # Audit 2026-12-04: comfort applies from one occupant (occupant_count >= 1, the data is people x schedule x
    # zone share) and grows linearly with the excess over set point + band, bounded at term_bound (not at 1 band).
    "comfort_min_occupants": 1.0,
    "ev_violation_reference_kwh": 10.0,
    "ev_soc_tolerance": 0.05,
    "ev_soc_critical_deficit": 0.25,
    "ev_urgency_hours": 8.0,
    "ev_departure_deficit_weight": 0.70,
    "ev_urgency_deficit_weight": 0.30,
    "ev_idle_deficit_weight": 0.25,
}
CITYLEARN_V3_MADRL_REWARD_PROFILES = {
    algorithm: dict(
        _CITYLEARN_V3_BASE_PROFILE,
        axis_weight_multipliers=dict(_CITYLEARN_V3_BASE_PROFILE["axis_weight_multipliers"]),
        profile_name=(
            f"{algorithm.lower()}_{CITYLEARN_V3_REWARD_PROFILE_VERSION}"
            if algorithm != "MADRL"
            else f"generic_citylearn_v3_madrl_{CITYLEARN_V3_REWARD_PROFILE_VERSION}"
        ),
    )
    for algorithm in ("HAPPO", "MATD3", "MAAC", "MADRL")
}
_REMOVED_PROFILE_KEYS = {"team_reward_ratio"}


class CityLearnV3MADRLRewardFunction(Electric_Vehicles_Reward_Function):
    """CityLearn v3 thesis reward for MADRL training.

    The original CityLearn v2 schema keeps the EV-aware MARL reward for
    backward compatibility. This reward is used only by the v3 MADRL adapters:
    a weighted three-axis vector (flexibility, CO2, cost) aligned with the
    confirmatory KPIs plus separate EV/BESS constraint penalties. Axis weights
    come from the scenario catalog (``UC3M_SCENARIO_CATALOG``) unless passed
    explicitly; the embedded table is a legacy fallback only. When the
    Dec-POMDP wrapper supplies the uncontrolled run (``set_baseline_series``,
    SPEC-015 D-M3-25) terms and axes are normalized by it; a bare reward
    function without that run keeps the fixed kW references of the profile.
    """

    def __init__(
        self,
        env_metadata: Mapping[str, Any],
        algorithm: str = None,
        scenario: str = None,
        axis_weights: Mapping[str, float] = None,
        profile: Mapping[str, Any] = None,
        ev_weights: Mapping[str, float] = None,
        price_reference: float = 0.20,
        carbon_reference: float = 0.35,
    ):
        super().__init__(env_metadata, weights=ev_weights)
        self.algorithm = str(algorithm or "MADRL").upper()
        self.scenario = str(scenario or "E1").upper()
        self.price_reference = float(price_reference)
        self.carbon_reference = float(carbon_reference)
        self.profile = self._build_profile(profile)
        self.axis_weights_source = {}
        self.axis_weights = self._build_axis_weights(axis_weights)
        self._last_district_power = None
        self._last_component_breakdown = {}
        self._last_bess_socs: dict = {}
        self._building_scales: List[float] = []
        self._baseline_refs = None
        self._peak_debt: List[float] = []      # D-V6-75: pending demand charge per building, in currency
        self._direct_credit: List[float] = []  # D-V6-125: pending avoided tailpipe CO2 per building, in kg
        self._step_index = 0
        self._reset_day()

    # --- SPEC-016 D-V6-75: spread demand charge -------------------------------------------------------------------
    def _spread_c(self) -> float:
        return max(float(self.profile.get("peak_billing_spread_c", 10.0)), ZERO_DIVISION_PLACEHOLDER)

    @staticmethod
    def spread_demand_charge(gross: Sequence[float], cap: float) -> np.ndarray:
        """D-V6-75 rule over one episode: the debt takes each step's gross charge, every step emits
        min(debt, cap) and the last step emits the rest, so ``emitted.sum() == gross.sum()``."""
        gross = np.asarray(gross, dtype=float).reshape(-1)
        emitted = np.zeros_like(gross)
        debt = 0.0
        for t, charge in enumerate(gross):
            debt += max(float(charge), 0.0)
            out = debt if t == gross.size - 1 else min(debt, cap)
            emitted[t] = out
            debt -= out
        return emitted

    def peak_debt_state(self) -> List[float]:
        """Pending demand charge of each building over c x p_ref_i (the steps of full emission still owed): the
        local observation that keeps the spread reward Markovian (D-V6-75). 0 without the uncontrolled references."""
        refs = (self._baseline_refs or {}).get("cost_term") or []
        c = self._spread_c()
        return [float(self._peak_debt[i]) / (c * float(refs[i])) if i < len(self._peak_debt) and i < len(refs)
                else 0.0 for i in range(len(refs))]

    # --- SPEC-016 D-V6-125: spread direct CO2 credit --------------------------------------------------------------
    def _direct_spread_c(self) -> float:
        return max(float(self.profile.get("ev_direct_spread_c", 10.0)), ZERO_DIVISION_PLACEHOLDER)

    def direct_credit_state(self) -> List[float]:
        """Pending avoided tailpipe CO2 of each building over c x d_ref_i (the steps of full emission still owed): the
        local observation that keeps the spread direct term Markovian (D-V6-125). 0 where the term does not apply."""
        refs = (self._baseline_refs or {}).get("carbon_ev_direct_term") or []
        c = self._direct_spread_c()
        return [float(self._direct_credit[i]) / (c * float(refs[i]))
                if i < len(self._direct_credit) and refs[i] else 0.0 for i in range(len(refs))]

    def direct_credit_bound(self, index: int) -> float:
        """Declared upper bound of ``direct_credit_state()[index]`` (D-V6-125): twice the largest pending credit of
        the uncontrolled run of the fitted split (``ev_direct_credit_peak``, frozen from train with the other
        references, D-V6-101), at least 1. The uncontrolled run charges every EV immediately, so it serves at least
        the trip energy a controlled run serves; a held-out excess is clipped and recorded (D-V6-100)."""
        peaks = (self._baseline_refs or {}).get("ev_direct_credit_peak") or []
        peak = peaks[index] if index < len(peaks) and peaks[index] is not None else 0.0
        return max(2.0 * float(peak), 1.0)

    def peak_debt_bound(self, index: int, rate_max: float, peak_bound_kw: float, episode_steps: int) -> float:
        """Declared upper bound of ``peak_debt_state()[index]`` (D-V6-75).

        In one calendar month the gross charges sum to sum_t rate_t x increase_t <= rate_max x block peak
        <= M = rate_max x peak_bound_kw (peak_bound_kw: the bound of the bill peak observation, CityLearn's estimate
        of the building's net consumption limit). Let s be the last step the debt was 0: since then every step
        emitted the cap d = c x p_ref, so debt_t = charges(s, t] - (t - s) d. A window of T steps touches at most
        floor(T / L) + 2 months, L the steps of the shortest month (28 days), and drains T d >= floor(T / L) L d.
        If M <= L d the debt is therefore <= 2 M; otherwise it is <= the charges of every month the episode
        touches, (floor(steps / L) + 2) M. The bound is that value over d."""
        refs = (self._baseline_refs or {}).get("cost_term") or []
        if index >= len(refs):
            return 1.0
        d = self._spread_c() * float(refs[index])
        month_cap = max(float(rate_max), 0.0) * max(float(peak_bound_kw), 0.0)
        shortest_month = 28 * self._steps_per_day()
        months = 2 if month_cap <= shortest_month * d else int(episode_steps) // shortest_month + 2
        return max(months * month_cap / d, 1.0)

    def set_building_load_series(self, loads: Sequence[Any]) -> List[float]:
        """Per-building reference scales from each building's uncontrolled load series (SPEC-015 D-M3-23).

        Called by the v3 Dec-POMDP with the series of the loaded split (the training split while training), so the
        references come from the data of any building and place, never from a constant tuned to one site.
        """
        quantile = float(self.profile.get("building_reference_quantile", 0.95))
        reference = max(float(self.profile.get("import_reference_kwh", 20.0)), ZERO_DIVISION_PLACEHOLDER)
        scales = []
        for series in loads:
            values = np.asarray(series, dtype=float).reshape(-1)
            values = values[np.isfinite(values)]
            level = float(np.quantile(values, quantile)) if values.size else 0.0
            scales.append(max(1.0, level / reference))
        self._building_scales = scales
        return list(scales)

    def set_baseline_series(self, net_series: Sequence[Any], price_series: Sequence[Any],
                            carbon_series: Sequence[Any],
                            bill_series: Sequence[Any] = None,
                            export_price_series: Sequence[Any] = None,
                            ev_direct_series: Sequence[Any] = None) -> Mapping[str, Any]:
        """Term and axis references from the uncontrolled run of the loaded split (SPEC-015 D-M3-25).

        Each term is divided by a reference of the uncontrolled run and each axis by its mean magnitude without
        control, so without control every axis has mean magnitude 1 and contributes its E1/E2/E3 weight. The
        references are constants of the data, fixed before training and common to every agent.

        Revision of 2026-12-04 (audit of the Dec-POMDP formulation, SPEC-016 D-V6-64):
        - power is energy per step / hours per step (kW for any ``seconds_per_time_step``, SPEC-017);
        - the daily-peak reference is the mean daily peak max|P| without control (the mean increment per step made
          the first hour of every day saturate); the ramp is linear, |dP| / mean |dP| without control;
        - ``cost_peak_billing`` is the demand charge of the step in currency, demand rate x increase of the month
          block peak (``bill_series`` carries ``rate``), over the same per-building reference as ``cost_net``;
        - ``term_bound`` is raised to twice the largest normalized magnitude of any term without control, so the
          uncontrolled run never saturates (``uncontrolled_saturation_fraction`` = 0);
        - each building's carbon and cost axes carry a district weight N x share of the uncontrolled total.
        The delta terms are not in the weighted reward any more (their subweight is 0, they stay KPIs).
        """
        eps = ZERO_DIVISION_PLACEHOLDER
        hours = self._hours_per_step()
        nets = [np.nan_to_num(np.asarray(s, dtype=float).reshape(-1)) for s in net_series]
        if not nets:
            self._baseline_refs = None
            return {}
        length = min(s.size for s in nets)
        nets = [s[:length] for s in nets]
        district = np.sum(nets, axis=0) / hours
        magnitude = np.abs(district)
        steps = self._steps_per_day()
        peak_increment = np.zeros(length)
        lf_increment = np.zeros(length)
        day_peaks = []
        for start in range(0, length, steps):
            day = magnitude[start:start + steps]
            day_max = np.maximum.accumulate(day)
            day_peaks.append(float(day_max[-1]))
            peak_increment[start:start + day.size] = day_max - np.concatenate(([0.0], day_max[:-1]))
            mean = np.cumsum(day) / np.arange(1, day.size + 1)
            lf = np.where(day_max > eps, 1.0 - mean / np.maximum(day_max, eps), 0.0)
            lf_increment[start:start + day.size] = lf - np.concatenate(([0.0], lf[:-1]))
        ramp = np.abs(np.diff(district, prepend=district[0]))
        refs = {
            "daily_peak": max(float(np.mean(day_peaks)), eps),
            "ramp": max(float(np.mean(ramp)), eps),
            "load_factor": max(float(np.mean(np.abs(lf_increment))), eps),
        }
        flex_norm = {"daily_peak": peak_increment / refs["daily_peak"], "ramp": ramp / refs["ramp"],
                     "load_factor": lf_increment / refs["load_factor"]}
        # SPEC-016 D-V6-103: the excess over the connection-point limits of the uncontrolled run sets its reference.
        self._grid_limits = self._connection_limits()
        if self._grid_limits is not None:
            excess = self._excess(district, self._grid_limits)
            refs["dso_excess"] = max(float(np.mean(excess)), eps)
            flex_norm["dso_excess"] = excess / refs["dso_excess"]
        carbon_w = dict(self.profile.get("carbon_subweights") or {})
        cost_w = dict(self.profile.get("cost_subweights") or {})
        bills = list(bill_series) if bill_series is not None else [None] * len(nets)
        if len(bills) != len(nets) or len(price_series) != len(nets) or len(carbon_series) != len(nets):
            raise ValueError("set_baseline_series needs one net, price, carbon and bill series per building")
        carbon_refs, import_refs, cost_refs = [], [], []
        building_norms = []
        exports = list(export_price_series) if export_price_series is not None else [None]*len(nets)
        if len(exports) != len(nets):
            raise ValueError("set_baseline_series needs one export price series per building")
        # SPEC-016 D-V6-97: the tailpipe CO2 the uncontrolled run's EVs avoid per step (kg, None: not applicable).
        directs = list(ev_direct_series) if ev_direct_series is not None else [None]*len(nets)
        if len(directs) != len(nets):
            raise ValueError("set_baseline_series needs one direct CO2 series (or None) per building")
        direct_refs, credit_peaks = [], []
        for i, (net, price, carbon, bill) in enumerate(zip(nets, price_series, carbon_series, bills)):
            price = np.nan_to_num(np.asarray(price, dtype=float).reshape(-1)[:length])
            # SPEC-016 D-V6-69 (owner 2026-12-04): the uncontrolled export is credited at the export tariff (net billing if absent).
            export = price if exports[i] is None else np.nan_to_num(
                np.asarray(exports[i], dtype=float).reshape(-1)[:length])
            cost = np.where(net >= 0.0, net * price, net * export)
            carbon = np.nan_to_num(np.asarray(carbon, dtype=float).reshape(-1)[:length])
            imported = np.maximum(net, 0.0)
            c_ref = max(float(np.mean(np.abs(net * carbon))), eps)
            i_ref = max(float(np.mean(imported * carbon)), eps)
            p_ref = max(float(np.mean(np.abs(cost))), eps)
            # The demand charge of the uncontrolled run (BillTracker rule): in a block hour, demand rate x the
            # increase of the month block peak so far, in currency, over the cost_net reference.
            peak0 = np.zeros(length)
            if bill is not None:
                block = np.asarray(bill["peak_block"], dtype=float).reshape(-1)[:length]
                month = np.asarray(bill["month"]).reshape(-1)[:length]
                rate = np.asarray(bill.get("rate", np.zeros(length)), dtype=float).reshape(-1)[:length]
                if block.size < length or month.size < length or rate.size < length:
                    raise ValueError(f"building {i}: bill series shorter than the episode ({block.size} < {length})")
                power = net / hours
                month_peak, current = 0.0, None
                gross = np.zeros(length)
                for t in range(length):
                    if month[t] != current:
                        month_peak, current = 0.0, month[t]
                    if block[t] > 0.5:
                        gross[t] = rate[t] * max(0.0, power[t] - month_peak)
                        month_peak = max(month_peak, float(power[t]))
                # D-V6-75: the same spread rule as calculate (cap c x p_ref, the last step emits the rest).
                peak0 = self.spread_demand_charge(gross, self._spread_c() * p_ref) / p_ref
            direct = None if directs[i] is None else np.nan_to_num(np.asarray(directs[i], dtype=float).reshape(-1))
            d_ref = None
            direct0, credit_peak = None, None
            if direct is not None and direct.size >= length and float(np.mean(np.abs(direct[:length]))) > eps:
                direct = direct[:length]
                d_ref = float(np.mean(np.abs(direct)))
                # D-V6-125: the same spread rule as calculate (cap c x d_ref, the last step emits the rest); the
                # pending credit of the replay, over c x d_ref, gives the declared bound of its observation.
                cap = self._direct_spread_c() * d_ref
                emitted = self.spread_demand_charge(direct, cap)
                pending = np.cumsum(np.maximum(direct, 0.0)) - np.cumsum(emitted)
                direct0 = emitted / d_ref
                credit_peak = float(np.max(pending)) / cap if pending.size else 0.0
            direct_refs.append(d_ref)
            credit_peaks.append(credit_peak)
            building_norms.append({"carbon_net": net * carbon / c_ref, "carbon_ci_import": imported * carbon / i_ref,
                                   "carbon_ev_direct": (-direct0) if d_ref else None,
                                   "cost_net": cost / p_ref, "cost_peak_billing": peak0,
                                   "bill": bill is not None})
            carbon_refs.append(c_ref)
            import_refs.append(i_ref)
            cost_refs.append(p_ref)
        largest = max([float(np.max(np.abs(v))) for v in flex_norm.values()]
                      + [float(np.max(np.abs(v))) for row in building_norms for k, v in row.items()
                         if k != "bill" and v is not None])
        # term_bound is one global bound. The audit of 2026-12-05 (M-4) declared that the impulse of carbon_ev_direct
        # could raise it for every term; measured on trial27 (331 x its mean), D-V6-125 spreads that term like the
        # demand charge, so it enters ``largest`` at most c except for the rest emitted at the last step.
        bound = max(float(self.profile.get("term_bound", 4.0)), 2.0 * largest, eps)
        flex_w = self._flex_weights()
        flex0 = -sum(float(flex_w.get(k, 0.0)) * np.clip(v, -bound, bound) for k, v in flex_norm.items())
        carbon_axis, cost_axis = [], []
        for row in building_norms:
            step_w = cost_w if row["bill"] else self._without_term(cost_w, "cost_peak_billing")
            # D-V6-97: without the direct series the building keeps the indirect terms at the same axis total.
            step_carbon_w = carbon_w if row["carbon_ev_direct"] is not None else self._without_term(carbon_w, "carbon_ev_direct")
            carbon0 = -sum(float(step_carbon_w.get(k, 0.0)) * np.clip(row[k], -bound, bound)
                           for k in ("carbon_net", "carbon_ci_import") if row[k] is not None)
            # D-V6-125: the spread direct credit is bounded by c by construction and is not clipped (as in calculate),
            # so its episode total stays the avoided CO2 of the run.
            if row["carbon_ev_direct"] is not None:
                carbon0 = carbon0 - float(step_carbon_w.get("carbon_ev_direct", 0.0)) * row["carbon_ev_direct"]
            # D-V6-75: the spread demand charge is bounded by c by construction and is not clipped (as in calculate),
            # so its episode total stays the gross charge.
            cost0 = -(float(step_w.get("cost_net", 0.0)) * np.clip(row["cost_net"], -bound, bound)
                      + float(step_w.get("cost_peak_billing", 0.0)) * row["cost_peak_billing"])
            carbon_axis.append(max(float(np.mean(np.abs(carbon0))), eps))
            cost_axis.append(max(float(np.mean(np.abs(cost0))), eps))
        # Each building's carbon and cost axis is weighted by N x its share of the uncontrolled district total
        # (mean |net x carbon| and mean |net x price|), so the team_mean reward follows the district KPIs. The
        # per-building references still set the scale: without control the mean magnitude of each weighted axis
        # is sum_i share_i x 1 = its E1/E2/E3 weight.
        # Declared (audit 2026-12-05, M-8, not changed in code; to be measured in the pilot): the district weight of
        # the CO2 axis is each building's share of the uncontrolled GRID CO2 (carbon_refs, mean |net x carbon|), the
        # indirect half only; the direct half (carbon_ev_direct) does not enter that share, so a building with many
        # EVs and little grid CO2 gets a small weight on its direct term too.
        n = len(nets)
        carbon_total, cost_total = float(np.sum(carbon_refs)), float(np.sum(cost_refs))
        self._baseline_refs = {
            "method": "uncontrolled_mean_magnitude",
            "steps": int(length),
            "hours_per_step": hours,
            "term_bound": bound,
            "largest_uncontrolled_term": largest,
            "peak_billing_spread_c": self._spread_c(),
            "uncontrolled_saturation_fraction": 0.0,
            "flex_terms": refs,
            "flex_axis": max(float(np.mean(np.abs(flex0))), eps),
            "carbon_term": carbon_refs,
            "carbon_import_term": import_refs,
            "carbon_ev_direct_term": direct_refs,
            "ev_direct_spread_c": self._direct_spread_c(),
            "ev_direct_credit_peak": credit_peaks,
            "cost_term": cost_refs,
            "carbon_axis": carbon_axis,
            "cost_axis": cost_axis,
            "carbon_district_weight": [n * c / carbon_total if carbon_total > eps else 1.0 for c in carbon_refs],
            "cost_district_weight": [n * c / cost_total if cost_total > eps else 1.0 for c in cost_refs],
        }
        if self._grid_limits is not None:
            self._baseline_refs["grid_connection"] = dict(self._grid_limits)
        frozen = _FROZEN_BASELINE_REFERENCES.get("refs")
        if frozen is not None:
            # SPEC-016 D-V6-101 (audit 2026-12-05, I1): a held-out split reuses the references fitted on train, so a
            # physical value is scaled alike in every split (grid fields, debt, its spread cap) and nothing is fitted
            # on held-out data. Only the episode length is the loaded one.
            if len(frozen.get("cost_term") or []) != n:
                raise ValueError(f"frozen baseline references cover {len(frozen.get('cost_term') or [])} buildings, "
                                 f"the loaded split has {n}")
            self._baseline_refs = {**copy.deepcopy(frozen), "steps": int(length), "frozen_from": "train"}
            if frozen.get("grid_connection"):
                self._grid_limits = dict(frozen["grid_connection"])
        return dict(self._baseline_refs)

    def _connection_limits(self):
        """SPEC-016 D-V6-103: {'import_kw'} of the connection point, or None (no limit): the installed campaign
        limit, else the profile's dso_limit_kw (a bare reward function). SPEC-016 D-V6-135 (owner 2026-12-15): no
        export limit, the site exports every surplus kWh without a cap, so an installed export_kw is not read."""
        installed = _GRID_CONNECTION.get("limits")
        if installed:
            return {"import_kw": installed.get("import_kw"), "export_kw": None}
        limit = self.profile.get("dso_limit_kw")
        return None if limit is None else {"import_kw": float(limit), "export_kw": None}

    @staticmethod
    def _excess(power, limits):
        """kW of district net power over the import limit; export is never an excess (SPEC-016 D-V6-135)."""
        power = np.asarray(power, dtype=float)
        excess = np.zeros_like(power)
        if limits.get("import_kw") is not None:
            excess = excess + np.maximum(0.0, power - float(limits["import_kw"]))
        return excess

    def _flex_weights(self) -> Mapping[str, float]:
        weights = dict(self.profile.get("flex_subweights") or {})
        return weights if getattr(self, "_grid_limits", None) is not None else self._without_term(weights, "dso_excess")

    def grid_headroom(self) -> Optional[float]:
        """SPEC-016 D-V6-103: kW the last step's district power leaves to the import limit (negative over it; None
        without a limit), as the agents observe it before the next step. No export headroom (D-V6-135)."""
        limits = getattr(self, "_grid_limits", None) or {}
        last = 0.0 if self._last_district_power is None else float(self._last_district_power)
        imp = limits.get("import_kw")
        return None if imp is None else float(imp) - last

    def _hours_per_step(self) -> float:
        seconds = self._safe_float((self.env_metadata or {}).get("seconds_per_time_step"), 3600.0) or 3600.0
        return seconds / 3600.0

    def day_state(self) -> Tuple[float, float, int]:
        """Daily accumulators of the flexibility terms: (max|P| so far, mean|P| so far, steps of the day so far).
        They make the daily terms Markovian; the Dec-POMDP appends them, normalized, to the critic state only."""
        mean = self._day_sum / self._day_steps if self._day_steps else 0.0
        return float(self._day_max), float(mean), int(self._day_steps)

    def observed_grid_state(self, next_hour: float = None) -> Tuple[float, float, float]:
        """SPEC-016 D-V6-99: what the flexibility terms of the next step read from the public grid connection point,
        before that step: (coincident district net power of the last step in kW, signed, 0 before the first step;
        max|P| of the day so far; mean|P| of the day so far). When the next step opens a new day (the rule of
        _new_day) the daily accumulators it will use are 0, so the observation carries 0 too."""
        last = 0.0 if self._last_district_power is None else float(self._last_district_power)
        day_max, day_mean, _ = self.day_state()
        if next_hour is not None and np.isfinite(next_hour):
            new_day = self._last_hour is None or float(next_hour) < self._last_hour
        else:
            new_day = self._day_step_count % self._steps_per_day() == 0
        return (last, 0.0, 0.0) if new_day else (last, day_max, day_mean)

    def _baseline_ref(self, key: str, index: int = None) -> float:
        refs = getattr(self, "_baseline_refs", None)
        if not refs:
            return None
        value = refs.get(key)
        if value is None:
            return None
        if index is None:
            return float(value)
        if index >= len(value) or value[index] is None:      # D-V6-97: a building without the direct term
            return None
        return float(value[index])

    def attach_buildings(self, buildings: Sequence[Any]) -> None:
        """The buildings whose per-step uncontrolled reference the delta terms use (SPEC-015 D-M3-23)."""
        self._buildings = list(buildings)

    @staticmethod
    def ev_direct_factors(schema: Mapping[str, Any], buildings: Sequence[Any]) -> List[Mapping[str, float]]:
        """SPEC-016 D-V6-97 (owner 2026-12-05): per building, vehicle class -> kg CO2 avoided per kWh of trip served.

        kg/kWh = tailpipe_co2_kg_per_km / kwh_per_km of the class (schema ``electric_vehicle_classes``), for the
        classes of the building's sockets (``buildings.<name>.chargers.<id>.hardware.vehicle_class``). A building
        without any socket of a class with factors has an empty mapping (term not applicable)."""
        classes = (schema or {}).get("electric_vehicle_classes") or {}
        per_kwh = {}
        for kind, row in classes.items():
            if isinstance(row, Mapping) and row.get("kwh_per_km") and row.get("tailpipe_co2_kg_per_km") is not None:
                per_kwh[kind] = float(row["tailpipe_co2_kg_per_km"]) / max(float(row["kwh_per_km"]), ZERO_DIVISION_PLACEHOLDER)
        out = []
        for building in buildings:
            declared = (((schema or {}).get("buildings") or {}).get(building.name) or {}).get("chargers") or {}
            factors = {}
            for charger in getattr(building, "electric_vehicle_chargers", None) or []:
                kind = ((declared.get(charger.charger_id) or {}).get("hardware") or {}).get("vehicle_class")
                if kind in per_kwh:
                    factors[kind] = per_kwh[kind]
            out.append(factors)
        return out

    @staticmethod
    def ev_direct_series(factors: Mapping[str, float], served_by_class: Mapping[Any, Any]) -> Optional[np.ndarray]:
        """D-V6-97: kg CO2 avoided per step = sum over classes of served trip kWh x kg/kWh of the class (None when no
        class of ``factors`` has a series). The same formula for the environment, the KPI and the reference."""
        series = None
        for kind, kg_per_kwh in (factors or {}).items():
            kwh = (served_by_class or {}).get(kind)
            if kwh is None:
                continue
            part = np.asarray(kwh, dtype=float) * float(kg_per_kwh)
            series = part if series is None else series[:part.size] + part[:series.size]
        return series

    def attach_ev_direct_factors(self, factors: Sequence[Mapping[str, float]]) -> None:
        """D-V6-97: the factors of :meth:`ev_direct_factors`, one mapping per building (empty: not applicable)."""
        self._ev_direct = [dict(f or {}) for f in factors]

    def _ev_direct_kg(self, index: int) -> Optional[float]:
        """D-V6-97 (owner 2026-12-05, «el CO2 directo es por cambio de VE de combustión interna»): tailpipe CO2 the
        combustion vehicles replaced by the EVs of building ``index`` would emit over the km of the trips the EV
        batteries served in the current step (served trip kWh of each class, internal/runtime.py
        _record_served_trip, / kwh_per_km x tailpipe_co2_kg_per_km); kg >= 0. Unserved trip energy (not driven
        electrically), charging without a later trip, V2G cycles, losses and the final SOC do not count. None when
        the term is not applicable to the building."""
        factors = (getattr(self, "_ev_direct", None) or [])
        buildings = getattr(self, "_buildings", None)
        if index >= len(factors) or not factors[index] or not buildings or index >= len(buildings):
            return None
        building = buildings[index]
        t = int(building.time_step)
        served = getattr(building, "_ev_served_trip_kwh_by_class", None) or {}
        avoided = 0.0
        for kind, kg_per_kwh in factors[index].items():
            series = served.get(kind)
            if series is not None and 0 <= t < len(series):
                avoided += float(series[t]) * float(kg_per_kwh)
        return avoided

    def _baseline_net(self, index: int, observation: Mapping[str, Any], net_value: float) -> float:
        """evaluate_v2's baseline of the step (citylearn.v3.baseline); the observation-only fallback without it."""
        buildings = getattr(self, "_buildings", None)
        if buildings and index < len(buildings):
            from citylearn.v3.baseline import uncontrolled_net_kwh
            building = buildings[index]
            return uncontrolled_net_kwh(building, int(building.time_step))
        return net_value - sum(
            self._safe_float(observation.get(key), 0.0)
            for key in ("cooling_storage_electricity_consumption", "heating_storage_electricity_consumption",
                        "dhw_storage_electricity_consumption", "electrical_storage_electricity_consumption")
        ) - sum(self._safe_float(d.get("last_charged_kwh"), 0.0)
                for d in (observation.get("electric_vehicles_chargers_dict") or {}).values())

    def _bess_step_soc(self, index: int, fallback: float) -> float:
        """SOC a BESS moves in one step at nominal power (nominal power x step / capacity), from the attached
        building; ``fallback`` (bess_cycle_scale) without it."""
        buildings = getattr(self, "_buildings", None)
        if buildings and index < len(buildings):
            storage = getattr(buildings[index], "electrical_storage", None)
            capacity = self._safe_float(getattr(storage, "capacity", 0.0), 0.0)
            power = self._safe_float(getattr(storage, "nominal_power", 0.0), 0.0)
            hours = self._safe_float((self.env_metadata or {}).get("seconds_per_time_step"), 3600.0) / 3600.0
            if capacity > ZERO_DIVISION_PLACEHOLDER and power > ZERO_DIVISION_PLACEHOLDER:
                return max(power * hours / capacity, ZERO_DIVISION_PLACEHOLDER)
        return fallback

    def _building_scale(self, index: int) -> float:
        return self._building_scales[index] if index < len(self._building_scales) else 1.0

    def _reset_day(self):
        self._day_max = 0.0
        self._day_sum = 0.0
        self._day_steps = 0
        self._day_lf = 0.0
        self._day_step_count = 0
        self._last_hour = None

    def _steps_per_day(self) -> int:
        seconds = self._safe_float((self.env_metadata or {}).get("seconds_per_time_step"), 3600.0) or 3600.0
        return max(1, int(round(86400.0 / seconds)))

    def _new_day(self, observations) -> bool:
        hour = self._safe_float(observations[0].get("hour"), default=np.nan) if observations else np.nan
        if np.isfinite(hour):
            new = self._last_hour is None or hour < self._last_hour
            self._last_hour = hour
            return new
        new = self._day_step_count % self._steps_per_day() == 0
        self._day_step_count += 1
        return new

    def _comfort_terms(self, observation) -> Mapping[str, Any]:
        """D-V6-53: excess of the indoor temperature over set point + comfort band in an occupied hour, in bands,
        growing with the excess up to term_bound (audit 2026-12-04; it was bounded at 1 band). Not applicable (0)
        without a cooling set point or with fewer than comfort_min_occupants occupants."""
        set_point = self._safe_float(observation.get("indoor_dry_bulb_temperature_cooling_set_point"))
        occupants = self._safe_float(observation.get("occupant_count"))
        min_occupants = float(self.profile.get("comfort_min_occupants", 1.0))
        applicable = set_point > 0.0 and occupants >= min_occupants
        excess = 0.0
        band = max(self._safe_float(observation.get("comfort_band"), 2.0) or 2.0, ZERO_DIVISION_PLACEHOLDER)
        if applicable:
            indoor = self._safe_float(observation.get("indoor_dry_bulb_temperature"))
            excess = max(0.0, indoor - (set_point + band))
        bounded, saturated = self._bounded(excess / band, max(float(self.profile.get("term_bound", 4.0)), 1.0))
        return {"comfort_applicable": bool(applicable), "raw_comfort_excess_c": float(excess),
                "norm_comfort": float(excess / band), "bounded_comfort": bounded, "sat_comfort": saturated}

    @staticmethod
    def _without_term(weights: Mapping[str, float], term: str) -> Mapping[str, float]:
        """Weights of an axis with a not-applicable term removed and the rest rescaled to the same total."""
        total = float(sum(weights.values()))
        kept = {k: float(v) for k, v in weights.items() if k != term}
        rest = float(sum(kept.values()))
        if rest <= ZERO_DIVISION_PLACEHOLDER:
            return {**kept, term: 0.0}
        return {**{k: v * total / rest for k, v in kept.items()}, term: 0.0}

    def reset(self):
        self._reset_day()
        self._last_district_power = None
        self._last_component_breakdown = {}
        self._last_bess_socs = {}
        # D-V6-75: the debt starts at 0 every episode. Resume is per episode (D-M3-14, scripts/episode_resume.py):
        # checkpoints are taken at episode ends, where the last step has emitted the whole debt, and the resumed
        # attempt starts with reset(), so the debt never needs to be stored in a checkpoint.
        self._peak_debt = []
        # D-V6-125: the pending direct CO2 credit starts at 0 every episode, for the same reason as the debt.
        self._direct_credit = []
        self._step_index = 0

    @property
    def metadata(self) -> Mapping[str, Any]:
        return {
            "function": self.__class__.__name__,
            "algorithm": self.algorithm,
            "scenario": self.scenario,
            "axis_weights": dict(self.axis_weights),
            "axis_weights_source": dict(self.axis_weights_source),
            "weighting_method": "compensatory_hierarchical_weighted_sum",
            "hierarchy_levels": dict(CITYLEARN_V3_HIERARCHY_LEVELS),
            "axis_priority_order": list(CITYLEARN_V3_AXIS_PRIORITY_ORDER.get(self.scenario, ())),
            "profile": dict(self.profile),
            "building_reference_scales": list(self._building_scales),
            "axis_references": dict(self._baseline_refs or {}),
            "aggregation": "local_terms; team payoff applied by CityLearnDecPOMDPEnv.reward_aggregation",
            "base_reward": "CityLearnV3MADRLRewardFunction",
            "not_using_marl_base_weights": True,
        }

    def _build_profile(self, profile: Mapping[str, Any] = None) -> Mapping[str, Any]:
        base = dict(
            CITYLEARN_V3_MADRL_REWARD_PROFILES.get(
                self.algorithm,
                CITYLEARN_V3_MADRL_REWARD_PROFILES["MADRL"],
            )
        )
        base["axis_weight_multipliers"] = dict(base.get("axis_weight_multipliers", {}))

        if profile:
            removed = _REMOVED_PROFILE_KEYS & set(profile)
            if removed:
                raise ValueError(
                    f"reward profile keys {sorted(removed)} were removed: the team payoff is applied "
                    "by the Dec-POMDP reward_aggregation, not mixed inside the reward"
                )
            for key, value in profile.items():
                if key == "axis_weight_multipliers":
                    merged = dict(base.get("axis_weight_multipliers", {}))
                    merged.update(dict(value))
                    base[key] = merged
                else:
                    base[key] = value

        return base

    def _build_axis_weights(self, axis_weights: Mapping[str, float] = None) -> Mapping[str, float]:
        if axis_weights:
            raw_weights = dict(axis_weights)
            self.axis_weights_source = {"kind": "explicit_argument"}
        else:
            resolved = scenario_catalog_axis_weights(self.scenario)
            if resolved is not None:
                raw_weights, self.axis_weights_source = resolved
            else:
                raw_weights = dict(
                    CITYLEARN_V3_AXIS_REWARD_WEIGHTS.get(
                        self.scenario,
                        {"flex": 1.0 / 3.0, "carbon": 1.0 / 3.0, "cost": 1.0 / 3.0},
                    )
                )
                self.axis_weights_source = {"kind": "embedded_legacy_table"}
        multipliers = dict(self.profile.get("axis_weight_multipliers", {}))
        weighted = {
            key: max(0.0, float(raw_weights.get(key, 0.0)) * float(multipliers.get(key, 1.0)))
            for key in ("flex", "carbon", "cost")
        }
        total = sum(weighted.values())

        if total <= ZERO_DIVISION_PLACEHOLDER:
            return {"flex": 1.0 / 3.0, "carbon": 1.0 / 3.0, "cost": 1.0 / 3.0}
        if np.isclose(total, 1.0, rtol=0.0, atol=1.0e-12):
            return weighted

        return {key: value / total for key, value in weighted.items()}

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            output = float(value)
        except (TypeError, ValueError):
            return default

        return output if np.isfinite(output) else default

    @staticmethod
    def _bounded(value: float, bound: float) -> Tuple[float, float]:
        """Clip a non-negative normalized term to ``bound``; returns (value, saturated flag)."""
        value = max(float(value), 0.0)
        return (float(bound), 1.0) if value > bound else (value, 0.0)

    @staticmethod
    def _bounded_signed(value: float, bound: float) -> Tuple[float, float]:
        """Clip a signed normalized term to [-bound, bound]; returns (value, saturated flag)."""
        value = float(value)
        if abs(value) > bound:
            return (float(np.copysign(bound, value)), 1.0)
        return (value, 0.0)

    def _ev_term(self, observation: Mapping[str, Union[int, float, dict]]) -> float:
        """EV constraint penalty in [-1, 0] (service deficit plus charging violation)."""
        return self._ev_terms(observation)["ev_raw"]

    def _ev_terms(self, observation: Mapping[str, Union[int, float, dict]]) -> Mapping[str, float]:
        violation = max(0.0, self._safe_float(observation.get("charging_constraint_violation_kwh"), 0.0))
        reference = max(
            self._safe_float(self.profile.get("ev_violation_reference_kwh"), 10.0), ZERO_DIVISION_PLACEHOLDER
        )
        norm_violation = violation * self.charging_constraint_penalty_coefficient / reference
        bounded_violation, saturated = self._bounded(norm_violation, 1.0)
        service = self._ev_service_constraint_term(observation)
        # Audit 2026-12-04: trip energy the battery could not give above its minimum SOC (runtime
        # _endogenous_arrival), normalized by the battery capacity of the building's fleet and bounded at 1.
        unserved = max(0.0, self._safe_float(observation.get("electric_vehicle_unserved_trip_kwh"), 0.0))
        norm_unserved = unserved / self._ev_fleet_kwh(observation)
        bounded_unserved, sat_unserved = self._bounded(norm_unserved, 1.0)
        return {
            "raw_ev_violation_kwh": violation,
            "norm_ev_violation": norm_violation,
            "bounded_ev_violation": bounded_violation,
            "sat_ev_violation": saturated,
            "raw_ev_unserved_trip_kwh": unserved,
            "norm_ev_unserved_trip": norm_unserved,
            "bounded_ev_unserved_trip": bounded_unserved,
            "sat_ev_unserved_trip": sat_unserved,
            "ev_service": service,
            # three penalties in [0, 1] each, summed without a common clip so none masks another
            "ev_raw": float(service - bounded_violation - bounded_unserved),
        }

    def _ev_fleet_kwh(self, observation: Mapping[str, Any]) -> float:
        """Battery capacity of the building's fleet (runtime.ev_fleet_capacity_kwh); without it, the capacity of
        the vehicles connected now."""
        fleet = self._safe_float(observation.get("electric_vehicle_fleet_capacity_kwh"), 0.0)
        if fleet <= ZERO_DIVISION_PLACEHOLDER:
            fleet = sum(self._safe_float(d.get("battery_capacity"), 0.0)
                        for d in (observation.get("electric_vehicles_chargers_dict") or {}).values()
                        if d.get("connected", False))
        return max(fleet, ZERO_DIVISION_PLACEHOLDER)

    def _ev_service_constraint_term(self, observation: Mapping[str, Union[int, float, dict]]) -> float:
        """Penalize unmet EV service obligations independently of energy KPIs."""

        ev_chargers: Mapping[str, Mapping[str, Any]] = observation.get("electric_vehicles_chargers_dict", {})
        if not ev_chargers:
            return 0.0

        tolerance = max(self._safe_float(self.profile.get("ev_soc_tolerance"), 0.05), ZERO_DIVISION_PLACEHOLDER)
        critical_deficit = max(
            self._safe_float(self.profile.get("ev_soc_critical_deficit"), 0.25),
            tolerance,
        )
        urgency_hours = max(self._safe_float(self.profile.get("ev_urgency_hours"), 4.0), 0.0)
        departure_weight = max(self._safe_float(self.profile.get("ev_departure_deficit_weight"), 0.55), 0.0)
        urgency_weight = max(self._safe_float(self.profile.get("ev_urgency_deficit_weight"), 0.30), 0.0)
        idle_weight = max(self._safe_float(self.profile.get("ev_idle_deficit_weight"), 0.15), 0.0)

        # Audit 2026-12-04: each vehicle contributes its deficit in kWh (capped at the critical deficit), so the
        # penalty grows with the number of vehicles in deficit; the sum is normalized by the critical deficit of
        # the whole fleet of the building. The former mean of ratios did not grow with that number.
        fleet_kwh = self._ev_fleet_kwh(observation)
        departure_terms = []
        urgency_terms = []
        idle_terms = []

        for data in ev_chargers.values():
            if not data.get("connected", False):
                continue

            soc_now = self._safe_float(data.get("battery_soc"), default=np.nan)
            required_soc = self._safe_float(data.get("required_soc"), default=np.nan)
            if not np.isfinite(soc_now) or not np.isfinite(required_soc):
                continue

            deficit = max(0.0, required_soc - soc_now)
            if deficit <= tolerance:
                continue

            hours_until_departure = max(self._safe_float(data.get("hours_until_departure"), 0.0), 0.0)
            last_charged_kwh = self._safe_float(data.get("last_charged_kwh"), 0.0)
            capacity = max(self._safe_float(data.get("battery_capacity"), 0.0), 0.0)
            deficit_ratio = float(np.clip((deficit - tolerance) / critical_deficit, 0.0, 1.0)) * capacity
            urgency_factor = 0.0

            if hours_until_departure <= urgency_hours:
                urgency_factor = float((urgency_hours - hours_until_departure + 1.0) / (urgency_hours + 1.0))
                urgency_terms.append(deficit_ratio * urgency_factor)

            if hours_until_departure <= ZERO_DIVISION_PLACEHOLDER:
                departure_terms.append(deficit_ratio)

            if urgency_factor > 0.0 and last_charged_kwh <= ZERO_DIVISION_PLACEHOLDER:
                idle_terms.append(deficit_ratio * urgency_factor)

        penalty = (
            departure_weight * float(np.sum(departure_terms))
            + urgency_weight * float(np.sum(urgency_terms))
            + idle_weight * float(np.sum(idle_terms))
        ) / fleet_kwh
        return -float(np.clip(penalty, 0.0, 1.0))

    def calculate(self, observations: List[Mapping[str, Union[int, float, dict]]]) -> List[float]:
        profile = self.profile
        net_values = [self._safe_float(o.get("net_electricity_consumption")) for o in observations]
        n_buildings = max(len(observations), 1)
        hours = self._hours_per_step()          # SPEC-017: energy per step / hours = kW for any step length
        # Coincident district net power: the KPI sums building power before the peak/ramp.
        district_power = float(np.sum(net_values)) / hours
        district_ramp = 0.0 if self._last_district_power is None else abs(district_power - self._last_district_power)
        self._last_district_power = district_power

        term_bound = max(float((self._baseline_refs or {}).get("term_bound") or profile.get("term_bound", 4.0)),
                         ZERO_DIVISION_PLACEHOLDER)
        peak_reference = max(float(profile.get("peak_reference_kw", 25.0)), ZERO_DIVISION_PLACEHOLDER)
        ramp_reference = max(float(profile.get("ramp_reference_kw", 15.0)), ZERO_DIVISION_PLACEHOLDER)
        import_reference = max(float(profile.get("import_reference_kwh", 20.0)), ZERO_DIVISION_PLACEHOLDER)
        ev_weight = float(profile.get("ev_weight", 0.25))
        reward_scale = float(profile.get("reward_scale", 1.0))
        bess_cycle_weight = float(profile.get("bess_cycle_weight", 0.0))
        bess_cycle_scale = max(float(profile.get("bess_cycle_scale", 0.05)), ZERO_DIVISION_PLACEHOLDER)
        flex_w = self._flex_weights()
        carbon_w = dict(profile.get("carbon_subweights") or {})
        cost_w = dict(profile.get("cost_subweights") or {})

        # Shared flexibility terms on the bidirectional district power |P| (identical for every building). Daily
        # peak and 1-LF are increments of max|P| and 1 - mean|P|/max|P| of the day, so their sum over a calendar
        # day equals those values of the day (the v3 KPI definitions; CityLearn's evaluate_v2 uses signed P and
        # up-ramps only, see SPEC-016 D-V6-64).
        if self._new_day(observations):
            self._day_max = 0.0
            self._day_sum = 0.0
            self._day_steps = 0
            self._day_lf = 0.0
        magnitude = abs(district_power)
        day_max = max(self._day_max, magnitude)
        peak_increment = day_max - self._day_max
        self._day_sum += magnitude
        self._day_steps += 1
        day_lf = 0.0 if day_max <= ZERO_DIVISION_PLACEHOLDER else 1.0 - (self._day_sum / self._day_steps) / day_max
        lf_increment = day_lf - self._day_lf
        self._day_max, self._day_lf = day_max, day_lf
        limits = getattr(self, "_grid_limits", None)
        if limits is None and not self._baseline_refs:
            limits = self._grid_limits = self._connection_limits()
        dso_excess = 0.0 if limits is None else float(self._excess(district_power, limits))
        # SPEC-015 D-M3-25: with the uncontrolled references each term is relative to its own mean magnitude without
        # control; without them (a bare reward function) the fixed kW references remain.
        flex_refs = (self._baseline_refs or {}).get("flex_terms") or {}
        peak_scale, ramp_scale, lf_scale = (flex_refs.get(k) for k in ("daily_peak", "ramp", "load_factor"))
        flex_terms = {
            "daily_peak": (peak_increment, peak_increment / (peak_scale or n_buildings * peak_reference)),
            "ramp": (district_ramp, district_ramp / (ramp_scale or n_buildings * ramp_reference)),
            "load_factor": (lf_increment, lf_increment / (lf_scale or 1.0)),
            # D-V6-103: linear, over its uncontrolled mean magnitude (a bare reward function: n x peak_reference)
            "dso_excess": (dso_excess, dso_excess / (flex_refs.get("dso_excess") or n_buildings * peak_reference)),
        }
        shared = {}
        flex_component = 0.0
        for name, (raw, norm) in flex_terms.items():
            bounded, saturated = self._bounded_signed(norm, term_bound)
            shared.update({f"raw_{name}": float(raw), f"norm_{name}": float(norm),
                           f"bounded_{name}": bounded, f"sat_{name}": saturated})
            flex_component -= float(flex_w.get(name, 0.0)) * bounded
        flex_axis_scale = self._baseline_ref("flex_axis") or 1.0
        flex_component /= flex_axis_scale

        rewards = []
        components = []
        # D-V6-75: the runtime marks the last step of the episode (episode_final_step); a caller without the flag
        # (a bare reward function) is at its last step when the step count reaches the uncontrolled run's length.
        step_index = self._step_index
        self._step_index += 1
        flags = [o.get("episode_final_step") for o in observations if o.get("episode_final_step") is not None]
        if flags:
            final_step = bool(flags[0])
        else:
            steps = int((self._baseline_refs or {}).get("steps") or 0)
            final_step = steps > 0 and step_index >= steps - 1
        if len(self._peak_debt) != len(observations):
            self._peak_debt = [0.0] * len(observations)
        if len(self._direct_credit) != len(observations):
            self._direct_credit = [0.0] * len(observations)
        spread_c = self._spread_c()
        direct_c = self._direct_spread_c()

        for i, (observation, net_value) in enumerate(zip(observations, net_values)):
            import_kwh = max(net_value, 0.0)
            price = max(self._safe_float(observation.get("electricity_pricing")), 0.0)
            # SPEC-016 D-V6-69 (owner 2026-12-04): the exported kWh is credited at the export tariff (citylearn.v3.export_tariff);
            # without the key, net billing at the purchase price. Carbon is not priced: CO2 terms keep net x CI.
            export_price = observation.get("electricity_export_pricing")
            export_price = price if export_price is None else max(self._safe_float(export_price), 0.0)
            step_price = price if net_value >= 0.0 else export_price
            carbon = max(self._safe_float(observation.get("carbon_intensity")), 0.0)
            # SPEC-015 D-M3-23: the per-step baseline of evaluate_v2 for this building (WITHOUT_STORAGE_AND_PARTIAL_
            # LOAD_BUT_WITH_PV for a DynamicsBuilding): without storage and charger flexibility, with the as-billed
            # cooling, so the agent's air conditioning, BESS and EV all count in the delta terms as in the KPIs.
            baseline_net = self._baseline_net(i, observation, net_value)
            building_scale = self._building_scale(i)
            carbon_scale = self._baseline_ref("carbon_term", i) or import_reference * building_scale * self.carbon_reference
            cost_scale = self._baseline_ref("cost_term", i) or import_reference * building_scale * self.price_reference
            import_scale = self._baseline_ref("carbon_import_term", i) or carbon_scale
            # SPEC-016 D-V6-8: demand charge of the step, from the bill state of the v3 layer (citylearn.v3.bill).
            demand_rate = observation.get("bill_demand_usd_kw_month")
            bill_applicable = demand_rate is not None
            peak_billing, peak_increment_kw = 0.0, 0.0
            if bill_applicable and self._safe_float(observation.get("bill_in_peak_block")) > 0.5:
                month_peak = self._safe_float(observation.get("bill_month_block_peak_kw"))
                peak_increment_kw = max(0.0, net_value / hours - month_peak)
                peak_billing = self._safe_float(demand_rate) * peak_increment_kw
            # D-V6-75: with the uncontrolled references the gross charge joins the building's debt and the step
            # emits min(debt, c x p_ref_i), the rest at the last step; the bill and the KPIs keep the gross charge.
            gross_peak_billing = peak_billing
            spread = bill_applicable and bool(self._baseline_ref("cost_term", i))
            if spread:
                debt = self._peak_debt[i] + max(gross_peak_billing, 0.0)
                peak_billing = debt if final_step else min(debt, spread_c * cost_scale)
                self._peak_debt[i] = debt - peak_billing
            step_cost_w = cost_w if bill_applicable else self._without_term(cost_w, "cost_peak_billing")
            # SPEC-016 D-V6-97: the direct CO2 the EVs avoid, over its uncontrolled reference; not applicable (weight
            # back to the indirect terms) without the class factors or the reference.
            direct_kg = self._ev_direct_kg(i)
            direct_ref = self._baseline_ref("carbon_ev_direct_term", i)
            direct_applicable = direct_kg is not None and bool(direct_ref)
            step_carbon_w = carbon_w if direct_applicable else self._without_term(carbon_w, "carbon_ev_direct")
            # D-V6-125: the avoided kg of the step joins the building's pending credit and the step emits
            # min(credit, c x d_ref_i), the rest at the last step; the KPI keeps the avoided CO2 of each step.
            gross_direct_kg = max(direct_kg or 0.0, 0.0)
            emitted_direct_kg = gross_direct_kg
            if direct_applicable:
                credit = self._direct_credit[i] + gross_direct_kg
                emitted_direct_kg = credit if final_step else min(credit, direct_c * direct_ref)
                self._direct_credit[i] = credit - emitted_direct_kg
            # D-V6-69: export paid electricity_export_pricing (net billing only without export_tariff) and
            # displacing thermal generation.
            axis_terms = {
                "carbon_net": (net_value * carbon, net_value * carbon / carbon_scale, step_carbon_w),
                "carbon_delta": ((net_value - baseline_net) * carbon,
                                 (net_value - baseline_net) * carbon / carbon_scale, step_carbon_w),
                "carbon_ci_import": (import_kwh * carbon, import_kwh * carbon / import_scale, step_carbon_w),
                # D-V6-97: an avoided tailpipe emission lowers the axis's emissions (raw = - avoided kg).
                "carbon_ev_direct": (-emitted_direct_kg,
                                     -emitted_direct_kg / direct_ref if direct_applicable else 0.0, step_carbon_w),
                "cost_net": (net_value * step_price, net_value * step_price / cost_scale, step_cost_w),
                # SPEC-016 D-V6-121: the delta settles both nets as the bill and the KPI electricity_cost_delta do
                # (import at the purchase price, export, V2G included, at the export price), never (P - P0) x p_imp.
                "cost_delta": (_settle_step(net_value, price, export_price)
                               - _settle_step(baseline_net, price, export_price),
                               (_settle_step(net_value, price, export_price)
                                - _settle_step(baseline_net, price, export_price)) / cost_scale, step_cost_w),
                # P-V6-24: normalized as daily_peak, kW increment / peak_reference_kw (the USD value / the generic
                # cost scale would saturate above about 1.2 kW and make the term binary).
                # D-V6-64: the demand charge in currency over the cost_net reference of the uncontrolled run; a bare
                # reward function keeps P-V6-24 (kW increment / peak_reference_kw).
                "cost_peak_billing": (peak_billing,
                                      peak_billing / cost_scale if self._baseline_ref("cost_term", i)
                                      else peak_increment_kw / (peak_reference * building_scale), step_cost_w),
                "cost_price_signal": (0.0, 0.0, step_cost_w),
            }
            building_terms = {}
            carbon_component = 0.0
            cost_component = 0.0
            for name, (raw, norm, weights) in axis_terms.items():
                if (spread and name == "cost_peak_billing") or (direct_applicable and name == "carbon_ev_direct"):
                    # D-V6-75 and D-V6-125: bounded by c by construction, not clipped
                    bounded, saturated = float(norm), 0.0
                else:
                    bounded, saturated = self._bounded_signed(norm, term_bound)
                building_terms.update({f"raw_{name}": float(raw), f"norm_{name}": float(norm),
                                       f"bounded_{name}": bounded, f"sat_{name}": saturated})
                if name.startswith("carbon"):
                    carbon_component -= float(weights.get(name, 0.0)) * bounded
                else:
                    cost_component -= float(weights.get(name, 0.0)) * bounded

            carbon_component /= self._baseline_ref("carbon_axis", i) or 1.0
            # The cost axis reference is the mean magnitude of the whole uncontrolled cost axis (cost_net and the
            # replayed demand charge), so it carries the step's subweights already.
            cost_component /= self._baseline_ref("cost_axis", i) or 1.0
            # Audit 2026-12-04: district weight N x share of the uncontrolled total (1 without the references).
            carbon_component *= self._baseline_ref("carbon_district_weight", i) or 1.0
            cost_component *= self._baseline_ref("cost_district_weight", i) or 1.0

            ev_terms = self._ev_terms(observation)
            ev_component = ev_weight * ev_terms["ev_raw"]

            # BESS cycling constraint: -w * min(|soc_t - soc_{t-1}| / scale, 1).
            delta_soc = 0.0
            if bess_cycle_weight > ZERO_DIVISION_PLACEHOLDER:
                bess_soc_now = self._safe_float(observation.get("electrical_storage_soc"), default=np.nan)
                bess_soc_prev = self._last_bess_socs.get(i, np.nan)
                if np.isfinite(bess_soc_now) and np.isfinite(bess_soc_prev):
                    delta_soc = abs(bess_soc_now - bess_soc_prev)
                if np.isfinite(bess_soc_now):
                    self._last_bess_socs[i] = bess_soc_now
            norm_bess = delta_soc / self._bess_step_soc(i, bess_cycle_scale)
            bounded_bess, sat_bess = self._bounded(norm_bess, 1.0)
            bess_cycle_component = -bess_cycle_weight * bounded_bess
            comfort_terms = self._comfort_terms(observation)
            comfort_component = -float(profile.get("comfort_weight", 0.0)) * comfort_terms["bounded_comfort"]

            axis_contributions = {
                "flex": self.axis_weights["flex"] * flex_component,
                "carbon": self.axis_weights["carbon"] * carbon_component,
                "cost": self.axis_weights["cost"] * cost_component,
            }
            axis_absolute_total = float(sum(abs(value) for value in axis_contributions.values()))
            axis_effective_shares = {
                key: (
                    abs(value) / axis_absolute_total
                    if axis_absolute_total > ZERO_DIVISION_PLACEHOLDER
                    else 0.0
                )
                for key, value in axis_contributions.items()
            }

            local_reward = reward_scale * (
                sum(axis_contributions.values())
                + ev_component
                + bess_cycle_component
                + comfort_component
            )
            rewards.append(float(local_reward))
            components.append({
                "net": net_value,
                "baseline_net": baseline_net,
                "price": price,
                "carbon_intensity": carbon,
                "import_kwh": import_kwh,
                "raw_district_power_kw": district_power,
                **shared,
                **building_terms,
                "raw_ev_violation_kwh": ev_terms["raw_ev_violation_kwh"],
                "raw_ev_unserved_trip_kwh": ev_terms["raw_ev_unserved_trip_kwh"],
                "bounded_ev_unserved_trip": ev_terms["bounded_ev_unserved_trip"],
                "sat_ev_unserved_trip": ev_terms["sat_ev_unserved_trip"],
                "raw_bess_delta_soc": delta_soc,
                "cost_peak_billing_applicable": bool(bill_applicable),
                # D-V6-75: the gross charge of the step (what the bill settles) and the debt still to emit
                "raw_cost_peak_billing_gross": float(gross_peak_billing),
                "cost_peak_billing_spread": bool(spread),
                "peak_billing_debt": float(self._peak_debt[i]),
                # D-V6-125: the avoided tailpipe CO2 of the step (what the KPI counts) and the credit still to emit
                "raw_carbon_ev_direct_gross": -float(gross_direct_kg),
                "ev_direct_credit": float(self._direct_credit[i]),
                "norm_ev_violation": ev_terms["norm_ev_violation"],
                "norm_bess_cycle": norm_bess,
                "bounded_ev_violation": ev_terms["bounded_ev_violation"],
                "bounded_bess_cycle": bounded_bess,
                "sat_ev_violation": ev_terms["sat_ev_violation"],
                "sat_bess_cycle": sat_bess,
                "ev_service": ev_terms["ev_service"],
                "flex": flex_component,
                "carbon": carbon_component,
                "cost": cost_component,
                "weighted_flex": axis_contributions["flex"],
                "weighted_carbon": axis_contributions["carbon"],
                "weighted_cost": axis_contributions["cost"],
                "effective_flex_share": axis_effective_shares["flex"],
                "effective_carbon_share": axis_effective_shares["carbon"],
                "effective_cost_share": axis_effective_shares["cost"],
                "ev": ev_component,
                "bess_cycle": bess_cycle_component,
                **comfort_terms,
                "comfort": comfort_component,
                "local_reward": float(local_reward),
            })

        team_reward = float(np.mean(rewards)) if rewards else 0.0
        self._last_component_breakdown = {
            "algorithm": self.algorithm,
            "scenario": self.scenario,
            "axis_weights": dict(self.axis_weights),
            "axis_weights_source": dict(self.axis_weights_source),
            "weighting_method": "compensatory_hierarchical_weighted_sum",
            "effective_share_scope": "absolute_weighted_axis_terms_excluding_ev_and_bess",
            "aggregation": "local_terms; team payoff applied by CityLearnDecPOMDPEnv.reward_aggregation",
            "profile_name": self.profile.get("profile_name"),
            "reward_scale": reward_scale,
            "district": {
                "net_power_kw": district_power,
                "ramp_kw": district_ramp,
                "import_kwh": float(sum(max(v, 0.0) for v in net_values)),
            },
            "district_import": float(sum(max(v, 0.0) for v in net_values)),
            "district_ramp": district_ramp,
            "team_reward": team_reward,
            "components": components,
        }

        if self.central_agent:
            return [float(np.sum(rewards))]

        return [float(value) for value in rewards]
