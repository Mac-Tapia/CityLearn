# CityLearn v3 MADRL Layer

CityLearn v3 in this project is an experimental MADRL layer on top of the
existing CityLearn v2 simulator. CityLearn v2 remains the source of truth for
all datasets, building physics, EV chargers, observations, actions, rewards and
`evaluate_v2` KPIs.

The goal is not to replace or limit CityLearn v2. The goal is to evolve the
current project from MARL support to source-backed MADRL support while
preserving every current CityLearn v2 dataset and KPI surface. Under this
design, CityLearn v3 is the research extension that makes CityLearn usable for
decentralized, collaborative, scalable and multi-objective MADRL studies.

## Scientific Contribution

This layer can be treated as a scientific contribution because it provides a
reproducible bridge between:

- the CityLearn v2 building-energy simulator;
- any current CityLearn v2 schema/dataset as a decentralized energy community;
- Dec-POMDP/CTDE training interfaces;
- complete CityLearn v2 KPI reporting, plus thesis KPI summaries for
  flexibility, CO2 emissions and energy costs;
- official MADRL algorithm sources instead of locally invented implementations.

Future studies can reuse the same environment contract and swap algorithms,
datasets, reward aggregation, scenario definitions or KPI weighting without
changing CityLearn v2 internals.

## Architecture

- `citylearn.citylearn.CityLearnEnv`: unchanged CityLearn v2 simulator.
- `citylearn.dec_pomdp.make_citylearn_v3_simulator`: the single constructor of
  the CityLearn v3 simulator (SPEC-016 D-V6-115). It builds `CityLearnEnv` from a
  schema path, dataset name or dict and applies every v3 adjustment before the
  first step (datasheet battery curves, D-V6-114; scenario with re-estimated
  observation limits, D-V6-100). Training, evaluation, baselines, dataset checks
  and tutorials use it; the project harness forbids a bare `CityLearnEnv`.
- `citylearn.dec_pomdp.CityLearnDecPOMDPEnv`: generic PettingZoo ParallelEnv
  wrapper for any CityLearn v2 schema as a decentralized partially observable
  Markov game.
- `citylearn.v3`: research-facing package that builds generic CityLearn v2
  Dec-POMDP environments and exposes MARLlib/RLlib-compatible adapters.
- `external/`: official upstream repositories cloned as source-backed MADRL
  backends. These repositories are part of the project as pinned scientific
  dependencies, not duplicated algorithm code inside `citylearn.agents`.

## Official Sources

- HAPPO: `external/HARL`
- MATD3: `external/MATD3implementation`
- MAAC: `external/MAAC`
- MARLlib framework: `external/MARLlib`

There are no local `citylearn.agents.*` MADRL implementations. Thesis-grade
training must use the official upstream sources through the v3 adapters or an
isolated compatible environment.

## Naming Boundary

- `citylearn.__version__` remains the upstream CityLearn v2 package version so
  dataset resolution and existing APIs keep working.
- `citylearn.v3.__version__` identifies the MADRL research layer.
- A future distributable release can promote this layer to a formal CityLearn
  v3 package once training backends, dependency locks and experiment pipelines
  are fully reproducible.

## Dataset Scope

The v3 environment factory is generic:

```python
from citylearn.v3 import make_citylearn_v3_env

env = make_citylearn_v3_env(
    schema_path="data/datasets/baeda_3dem/schema.json",
    episode_time_steps=24,
)
```

The current thesis campaign passes its dataset explicitly: the schema of a
configured split, `<dataset_root>/splits/train_2023/schema.json`, where
`dataset_root` is read from the parent's `configs/experiments/iquitos.yaml`
(`data/campaigns/iquitos_v6_trial27` for `factura_v24`). The parent loads it
inside its `recorded_tariff` context so the buildings keep their recorded
tariffs, and every environment is built by the single v3 constructor
(SPEC-016 D-V6-115). From the parent repository root:

```python
from citylearn.dec_pomdp import make_citylearn_v3_simulator
from uc3m.adapters.citylearn.tariff import recorded_tariff

dataset_root = "data/campaigns/iquitos_v6_trial27"  # dataset_root in iquitos.yaml
with recorded_tariff("configs/scenarios_recorded.yaml", "E1"):
    env = make_citylearn_v3_simulator(
        f"{dataset_root}/splits/train_2023/schema.json",
        scenario="E1",
    )
```

The library has no default Iquitos schema: the earlier package dataset under
`CityLearn/data/datasets/` and its default-schema constant were deleted
(SPEC-016 D-V6-117), so every caller passes the schema of its campaign. The
default algorithms are the 3 MADRL of the thesis (HAPPO, MATD3, MAAC).

## Thesis Environment (factura_v24, 2026-12-06)

The current thesis campaign is `factura_v24`
(`fresh_iquitos_20261206_factura_v24`, alias `iquitos_factura_v24`, SPEC-018
D-18.21): five stages authorized, nothing trained yet, and
`scientific_acceptance` false. `factura_v22` (trial15) and `factura_v23`
(trial24) were retired without being launched, as was `factura_v21`
(trial14). The environment is built by the parent repository's campaign CLI
(`python -m uc3m.application.training.cli`, configured by
`configs/experiments/iquitos.yaml`) through `make_citylearn_v3_simulator`
(SPEC-016 D-V6-115) and uses:

- Schema: the split schemas `<dataset_root>/splits/<split>/schema.json` of
  `data/campaigns/iquitos_v6_trial27` (under construction, hash `263dde3d…`),
  loaded inside the parent's `recorded_tariff` context
- Agents: 14 real Iquitos buildings `Building_0..13` (one code in the sources and the dataset, D-V6-118; SPEC-016
  D-V6-62). The number of agents is read from the
  schema; no count is fixed.
- Battery: datasheet curves in the v3 layer (`citylearn/v3/battery.py`,
  SPEC-016 D-V6-114); each building's BESS is the MicroGrids LP optimum with
  the catalog battery (PowerPlus LiFe2433P), with no design rule (D-V6-116,
  which replaces D-V6-104).
- MADRL: HAPPO, MATD3 and MAAC in a single phase (MASAC was retired,
  SPEC-015 D-M3-26, and is left as future work)
- EV: charger loadpoints embedded in the building spaces; pickup (camioneta)
  loadpoints are bidirectional with V2G export in the 14 buildings (SPEC-016
  D-V6-63) and motorcycle/mototaxi EVs remain charge-only. The charger
  inventory is the one of the dataset build manifest.
- Reward: `thesis_indicators_v9`, collaborative team mean (identical-interest
  game). Every term and every axis (flexibility, CO2, cost) is normalized by
  its mean magnitude in the uncontrolled run of the loaded split, including
  the peak-demand billing in the cost axis reference and a separate reference
  for the import-weighted carbon term (SPEC-015 D-M3-25), so without control
  each weighted axis contributes exactly its E1/E2/E3 weight
- CTDE state: concatenated local observations plus 3 daily accumulators
  `critic_day_*` (`critic_day_max_abs_power`, `critic_day_mean_abs_power`,
  `critic_day_step_fraction`; `citylearn/dec_pomdp.py`), seen only by the
  centralized critic
- KPIs: full CityLearn v2 `evaluate_v2` table, plus the 26 thesis KPIs

## Iquitos Dataset Provenance

The current thesis dataset is `data/campaigns/iquitos_v6_trial27` of the parent
repository (the 14 buildings of the site, SPEC-016 D-V6-62; under construction
on 2026-12-06), built by the parent's
`tools/dataset/build_fresh_campaign_dataset.py`; its provenance is in that
folder's `dataset_build_manifest.json` and `provenance.json`. The measured
monthly bills of the 14 buildings are in `CityLearn/data/buildingcsv/`
(one `B_<id>.csv` per site building, `Building_0.csv` ... `Building_13.csv`). The
earlier package dataset distilled inside this fork was deleted (SPEC-016
D-V6-117) and stays only in the Git history. The environment has
`env.num_agents` equal to the buildings of the loaded schema; its state and
action dimensions follow from that dataset and are not fixed in this document.

## Training Observation Normalization

Training launchers normalize observations before they enter the MADRL backend.
This step is applied at the environment-wrapper layer, not by modifying the
dataset CSV files. The Iquitos dataset keeps physical units such as kWh, kgCO2,
prices, SOC percentages and charger states so CityLearn simulation, KPIs and
audits remain traceable to source data.

The common training adapter uses CityLearn's `NormalizedObservationWrapper` by
default. Temporal observations such as `month`, `day_type` and `hour` are
encoded cyclically, then active observations are min-max scaled to `[0, 1]`.
EV observations/actions remain exposed; the CTDE state dimension follows from
the loaded schema.

Use `--raw-observations` only to reproduce legacy raw-input runs. The default
training behavior is normalized input. In the current campaign the backends
are not called by hand: the parent CLI (`uc3m.application.training.cli`)
starts each attempt through `uc3m.adapters.algorithms.native_entrypoint` with
the dataset's `normalizer.json` and the native arguments of
`configs/algorithms/native.yaml`.

## Thesis Objective KPIs

The objective manifest is implemented in `citylearn.v3.objectives` and is
validated by `CityLearn/scripts/validate_citylearn_v3_objectives.py`.

- OE1, energy flexibility: load-shape KPIs (`peak_average`,
  `ramping_average`, `one_minus_load_factor_average`), grid import/export and
  net-exchange KPIs, PV/autoconsumption KPIs, battery KPIs and EV KPIs.
- OE2, CO2 emissions: `carbon_emissions`, total control/baseline/delta
  emissions in kgCO2, and daily-average control/baseline/delta emissions.
- OE3, energy costs: `electricity_cost`, total and daily-average
  control/baseline/delta costs in EUR, demand peak/ramping/load-factor cost
  support KPIs, and `price_signal_deviation`.

Project metrics are the three thesis axes: OE1, OE2 and OE3. CO2 is no longer
an additional metric; it is the complete second objective axis. The
`axis_kpis` section contains the KPI values for the three axes, and every KPI
report includes a baseline comparison when CityLearn v2 exposes the required
baseline/control/delta values.

`electricity_cost` and `carbon_emissions` are CityLearn v2 ratios to baseline.
Raw totals are exposed separately as `*_control`, `*_baseline` and `*_delta`
to avoid mixing normalized ratios with EUR or kgCO2.

`price_signal_deviation` is not a native CityLearn `evaluate_v2` KPI in this
codebase. It is explicitly marked as a derived project KPI and is computed from
CityLearn v2 district net import and `electricity_pricing` time series.

Run the objective validation report:

```powershell
python -B CityLearn\scripts\validate_citylearn_v3_objectives.py `
  --scenario E3 `
  --episode-time-steps 4 `
  --include-citylearn-v2-test-agents `
  --output-dir outputs\citylearn_v3_madrl_validation
```

## Smoke Usage

```python
from citylearn.v3 import CityLearnV3ExperimentConfig, make_citylearn_v3_env

config = CityLearnV3ExperimentConfig(
    # From the parent repository root; dataset_root is read from
    # configs/experiments/iquitos.yaml (iquitos_v6_trial27 for factura_v24).
    schema_path="data/campaigns/iquitos_v6_trial27/splits/train_2023/schema.json",
    algorithms=("HAPPO", "MATD3", "MAAC"),
).for_smoke_test()
env = make_citylearn_v3_env(config, scenario="E1", seed=0)
obs, infos = env.reset()
state = env.state()
all_citylearn_v2_kpis = env.get_all_kpis()
thesis_kpi_summary = env.get_kpis()
env.close()
```

## Python 3.9 Training Environment

The validated local training environment is:

- Virtual environment: `.venv39-citylearn-v3`
- Python: `3.9.25`
- CityLearn: editable install from `CityLearn/`
- MARLlib/RLlib stack: `ray==1.8.0`, `gym==0.20.0`
- CityLearn compatibility stack: `gymnasium==0.28.1`, `numpy==1.23.5`

Recreate it from PowerShell:

```powershell
.\CityLearn\scripts\setup_citylearn_v3_training_env.ps1
```

Activate and validate it:

```powershell
.\.venv39-citylearn-v3\Scripts\Activate.ps1
python -B CityLearn\scripts\check_citylearn_v3_training_ready.py `
  --strict `
  --schema-path data\campaigns\iquitos_v6_trial27\splits\train_2023\schema.json `
  --scenario E1
python -B CityLearn\scripts\run_citylearn_v3_env_smoke.py `
  --schema-path data\campaigns\iquitos_v6_trial27\splits\train_2023\schema.json `
  --scenario E1 `
  --episode-time-steps 4 `
  --steps 3
```

Both scripts require `--schema-path`: there is no default dataset (SPEC-016
D-V6-117). `data/campaigns/iquitos_v6_trial27` is the dataset of
`configs/experiments/iquitos.yaml` (under construction on 2026-12-06).

The readiness check verifies:

- CityLearn v3 builds the Dec-POMDP of the loaded schema, one agent per
  building, with its EVs.
- Every pickup (camioneta) charger is bidirectional (V2G) and no other is; the
  bidirectional and charge-only EV action counts equal the ones the schema
  declares.
- CTDE global state and local decentralized observations/actions are exposed.
- Full CityLearn v2 KPI tables are available.
- MARLlib imports and registers `citylearn_v3`.
- HAPPO and MAAC official sources import in Python 3.9.
- MATD3 PyTorch imports through the `marlbenchmark/off-policy` backend.
- MATD3 legacy TensorFlow 1.x source is present as reference only; active
  training uses the PyTorch off-policy backend.
- `pip check` is reported as metadata consistency only unless
  `--require-pip-check` is explicitly requested. The validated stack keeps
  `numpy==1.23.5` for Ray/CityLearn compatibility.

## Training Launch Boundary

Full training must not be launched as part of file/documentation validation.
Use smoke checks first. Training is launched only through the parent
repository's campaign CLI, run from its root, and each stage (pilot,
hpo_screen, hpo, confirm, sensitivity) needs the owner's explicit
authorization:

```powershell
.\.venv39-citylearn-v3\Scripts\python.exe -B -m uc3m.application.training.cli --config configs/experiments/iquitos.yaml --stage prepare
```

`prepare` builds the DAG and manifests and does not train. The tutorial
notebook `examples_madrl_v3/madrl_citylearn_v3_tutorial.ipynb` drives the same
CLI. The earlier PowerShell launchers of this fork were removed and stay in
the Git history.

MAAC uses the official discrete-action backend, while CityLearn buildings expose multi-dimensional
continuous control actions. In the current campaign every backend shares the
common action grid of `citylearn.v3.action_grid` (SPEC-015 D-M3-7, D-M3-9 and
D-M3-10): 5 levels per equipment; MAAC chooses one level per equipment
(`--discrete-action-mode grid`, a multi-discrete head) and HAPPO and MATD3
keep their continuous output, rounded to the nearest level. The earlier
default mapped each discrete output to a compact one-axis action basis
(`--discrete-action-mode axis`) to avoid enumerating the exponential cartesian
product of all actuator bins.

## MATD3 PyTorch Backend

The original MATD3 author repository remains pinned as
`external/MATD3implementation`. It is the paper source, but it targets Python
3.6, TensorFlow 1.x and Gym 0.10.

For Python 3.9 PyTorch training, this project also pins:

- Repository: `https://github.com/marlbenchmark/off-policy`
- Local path: `external/off-policy`
- Branch: `release`
- Commit: `41fd5eb46d12df2847e1c2e29842997ff2c24998`
- Classes verified in the Python 3.9 environment:
  - `offpolicy.algorithms.matd3.matd3.MATD3`
  - `offpolicy.algorithms.r_matd3.r_matd3.R_MATD3`
  - `offpolicy.algorithms.matd3.algorithm.MATD3Policy`

This backend is source-backed PyTorch MATD3/RMATD3. It must be documented as a
compatible PyTorch reference backend, not as the original author repository.

## MARLlib Adapter

`citylearn.v3.CityLearnV3MARLlibEnv` exposes a Ray/RLlib-style multi-agent
environment. Because the buildings of an Iquitos EV dataset (the 14 of the
site in the current `iquitos_v6_trial27`) have heterogeneous observation
and action dimensions, the adapter pads observations/actions to the maximum
local dimension and slices actions back before stepping CityLearn.

MARLlib itself is cloned under `external/MARLlib`. Its upstream setup pins
Ray/RLlib 1.8.0. The project environment keeps that Ray version and uses
`numpy==1.23.5` so CityLearn/Gymnasium remain functional under Python 3.9.
