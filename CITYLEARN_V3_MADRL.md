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
- MASAC/mSAC: `external/MARL` (retired from the `factura_v21` campaign,
  SPEC-015 D-M3-26; kept to reproduce earlier campaigns)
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

The current thesis campaign passes its dataset explicitly. From the parent
repository root:

```python
from citylearn.v3 import make_citylearn_v3_env

env = make_citylearn_v3_env(
    schema_path="data/campaigns/iquitos_v6_trial14/dataset/schema.json",
    scenario="E1",
    seed=0,
)
```

The library's built-in project default (the earlier 17-building Iquitos
dataset under `CityLearn/data/datasets/` and four backends) is kept only so
older code and tests keep resolving; it is retired as a thesis input.

## Thesis Environment (factura_v21, 2026-12-03)

The current thesis environment is built by the parent repository's campaign
CLI (`python -m uc3m.application.training.cli`, configured by
`configs/experiments/iquitos.yaml`) and uses:

- Schema: `data/campaigns/iquitos_v6_trial14/dataset/schema.json` of the
  parent repository
- Agents: 14 real Iquitos buildings (B02-B05, B07-B10, B12-B17); B01, B06 and
  B11 left the site (SPEC-016 D-V6-62). Up to trial13 there were 17 buildings.
- MADRL: HAPPO, MATD3 and MAAC in a single phase; MASAC is retired from the
  campaign (SPEC-015 D-M3-26) and its backend is kept for earlier campaigns
- EV: charger loadpoints embedded in the building spaces; pickup (camioneta)
  loadpoints are bidirectional (V2L/V2B) and motorcycle/mototaxi EVs remain
  charge-only. The charger inventory is the one of the dataset build manifest.
- Reward: `thesis_indicators_v8`, collaborative team mean (identical-interest
  game). Every term and every axis (flexibility, CO2, cost) is normalized by
  its mean magnitude in the uncontrolled run of the loaded split, including
  the peak-demand billing in the cost axis reference and a separate reference
  for the import-weighted carbon term (SPEC-015 D-M3-25), so without control
  each weighted axis contributes exactly its E1/E2/E3 weight
- CTDE state: concatenated local observations
- KPIs: full CityLearn v2 `evaluate_v2` table, plus thesis summary extraction

## Iquitos Dataset Distillation (historical, 2026-06-04)

HISTORICAL (2026-12-03): this section and the next one describe the earlier
17-building dataset distilled inside this fork. The current thesis dataset is
`data/campaigns/iquitos_v6_trial14` of the parent repository (14 buildings,
SPEC-016 D-V6-62), built by the parent's
`tools/dataset/build_fresh_campaign_dataset.py`; its provenance is in that
folder's `dataset_build_manifest.json` and `provenance.json`.

The earlier dataset was generated from real building inputs in
`CityLearn/data/buildingcsv/` and integrated into the library's built-in
project dataset under `CityLearn/data/datasets/`.

### Real building parameters (updated 2026-06-04)

`building.csv` provided the building inventory for the earlier 17 buildings:
real official names, exact roof areas, CityLearn use types, large cooling systems
(Chiller Water-Cooled, Multi-Chiller Plant, Clinical Chiller + HEPA,
DataCenter Precision AC, Industrial Mobile Vessel AC, Scientific Ultra-Freezers -80C),
estimated split AC unit counts, and predominant vehicle types.

Key area corrections from building.csv vs previous estimates:

| ID | Building | Area m2 | Cooling system |
|---|---|---:|---|
| B05 | Hotel Plaza S.A. | 1,141.89 | Commercial Kitchen Cold Rooms |
| B09 | Gobierno Regional COER | 4,479.67 | DataCenter Precision AC (N+1) |
| B10 | Gobierno Regional de Loreto | 14,295.73 | Duct Central Split System |
| B11 | Hospital Regional de Loreto | 42,649.33 | Clinical Chiller + HEPA + Blood Bank |
| B12 | Seguro Social EsSalud | 18,197.48 | Medical Archive AC System |
| B14 | Autoridad Portuaria Nacional | 17,761.00 | Splits autonomos |
| B15 | DREL Colegio Nacional | 9,889.92 | Splits autonomos |
| B16 | SIMA Iquitos S.R.Ltda | 10,294.00 | Industrial Mobile Vessel AC |
| B17 | Asociacion Civil Selva Amazonica | 1,611.23 | Scientific Ultra-Freezers -80C |

`cooling_peak` is estimated as `split_units * 3.5 kW` plus large system capacity.
COP is assigned per real cooling system type (Chiller=4.5, Multi-Chiller=5.0,
Precision AC=2.0, Ultra-Freezers=0.8, splits=2.8).

### Distillation from monthly measurements

- `B_02.csv` through `B_17.csv` provide monthly measured meter inputs.
  `Building_1.csv` is preserved because there is no matching `buildingcsv`
  source for B_01. All building CSVs keep the 12-column, 26,304-row structure.
- `tools/dataset/distill_building_loads.py` converts monthly measurements into hourly
  CityLearn loads by calendar-aware transformations, not arbitrary synthesis.
  `EnergiaActivaHoraPunta` and `EnergiaActivaFueraPunta` are the physical kWh
  source; `totalEnergiaActiva` is used as fallback only when the peak/off-peak
  split is missing.
- The distilled `non_shiftable_load` is residual:
  `NSL = E_medido_mes - cooling_demand/COP - dhw_demand/COP`.
  Monthly balance delta is guaranteed < 0.1%. EV, BESS and PV are control/DER
  assets and are not subtracted from historical building meter energy.
- `TotalFacturado` and `Tarifa` calibrate `pricing.csv` via
  `C_mes = p_punta * E_punta + p_fuera * E_fuera`. Output is the
  CityLearn-compatible hourly `electricity_pricing` plus 1/2/3-hour forecasts.
- Missing months are forecasted with `calendar_month_mean_overlap_scaled` and
  documented in `tools/dataset_docs/distillation_report.csv`.
- `tools/dataset/generate_iquitos_dataset.py` synchronizes names, areas, PV sizing
  (pvlib SAPM, SunPower SPR-315E), BESS sizing (Hesse 2017 method), EV charger
  profiles (50 files) and carbon intensity (0.671-0.790 kgCO2/kWh, RAGEI 2019).
- `dhw_demand` is non-zero only for B05 (Hotel, 614 kWh/day), B11 (Hospital,
  1200 kWh/day) and B12 (EsSalud, 780 kWh/day). All other buildings have
  dhw_demand=0 because tropical Iquitos (28-38 degC) does not require domestic
  hot water heating in commercial buildings without dedicated DHW devices.

Full pipeline documentation: `docs/dataset_construction_pipeline.md`.

The earlier validated 17-building environment exposed 17 agents, EV
actions/observations, `state_dim=1856`, 31 bidirectional V2G EV actions and
full CityLearn v2 KPI tables. The current 14-building environment has
`env.num_agents == 14`; its state and action dimensions follow from the
rebuilt dataset and are not fixed in this document.

## Training Observation Normalization

Training launchers normalize observations before they enter the MADRL backend.
This step is applied at the environment-wrapper layer, not by modifying the
dataset CSV files. The Iquitos dataset keeps physical units such as kWh, kgCO2,
prices, SOC percentages and charger states so CityLearn simulation, KPIs and
audits remain traceable to source data.

The common training adapter uses CityLearn's `NormalizedObservationWrapper` by
default. Temporal observations such as `month`, `day_type` and `hour` are
encoded cyclically, then active observations are min-max scaled to `[0, 1]`.
EV observations/actions remain exposed (the earlier 17-building schema had a
validated CTDE state dimension `state_dim=1856`).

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
    schema_path="data/campaigns/iquitos_v6_trial14/dataset/schema.json",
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
  --schema-path CityLearn\data\datasets\citylearn_iquitos_2023_2025\schema.json `
  --scenario E1
python -B CityLearn\scripts\run_citylearn_v3_env_smoke.py `
  --schema-path CityLearn\data\datasets\citylearn_iquitos_2023_2025\schema.json `
  --scenario E1 `
  --episode-time-steps 4 `
  --steps 3
```

HISTORICAL (2026-12-03): the schema paths above and the `--strict` charger
counts of the readiness check (31 bidirectional and 154 charge-only EV
actions) belong to the earlier 17-building dataset. The current dataset
`data/campaigns/iquitos_v6_trial14` is accepted by the parent repository
(`dataset_acceptance.json` in that folder and `tests/fresh_training/`); the
smoke script still accepts its schema through `--schema-path`.

The readiness check verifies:

- CityLearn v3 builds the earlier Iquitos 17-building + EV Dec-POMDP.
- The dataset exposes exactly 31 camioneta V2G loadpoints and 154 charge-only
  EV loadpoints (earlier dataset).
- CTDE global state and local decentralized observations/actions are exposed.
- Full CityLearn v2 KPI tables are available.
- MARLlib imports and registers `citylearn_v3`.
- HAPPO, MASAC and MAAC official sources import in Python 3.9.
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
CLI. The PowerShell launcher examples at the end of this section are
HISTORICAL (2026-12-03): they ran the retired 4 backends x 3 scenarios job
chain on the earlier 17-building dataset and are kept only as history.

The historical launchers activated the project environment before spawning training jobs:
`VIRTUAL_ENV` is set to `.venv39-citylearn-v3`, that environment's `Scripts`
directory is prepended to `PATH`, and `PYTHONPATH` is set to the project root
plus `CityLearn/`. Each manifest records the resolved `python.exe`,
`virtual_env` and `pythonpath` under `active_project_environment`.

MAAC (and MASAC, kept for earlier campaigns) use the official
discrete-action backends, while CityLearn buildings expose multi-dimensional
continuous control actions. In the current campaign every backend shares the
common action grid of `citylearn.v3.action_grid` (SPEC-015 D-M3-7, D-M3-9 and
D-M3-10): 5 levels per equipment; MAAC chooses one level per equipment
(`--discrete-action-mode grid`, a multi-discrete head) and HAPPO and MATD3
keep their continuous output, rounded to the nearest level. The earlier
default mapped each discrete output to a compact one-axis action basis
(`--discrete-action-mode axis`) to avoid enumerating the exponential cartesian
product of all actuator bins.

Historical launcher examples (earlier 17-building dataset; not the current path):

```powershell
powershell -ExecutionPolicy Bypass -File CityLearn\scripts\launch_citylearn_v3_official_training.ps1 `
  -Scenario E1 `
  -EpisodeTimeSteps 4 `
  -Episodes 1 `
  -SchemaPath CityLearn\data\datasets\citylearn_iquitos_2023_2025\schema.json `
  -OutputRoot outputs\citylearn_v3_env_dryrun `
  -DryRun
```

```powershell
powershell -ExecutionPolicy Bypass -File CityLearn\scripts\launch_citylearn_v3_official_training.ps1 `
  -Scenario ALL `
  -Seed 0 `
  -EpisodeTimeSteps 8760 `
  -Episodes 5 `
  -SchemaPath CityLearn\data\datasets\citylearn_iquitos_2023_2025\schema.json `
  -OutputRoot outputs\citylearn_v3_madrl_iquitos_official_full_cuda_v1 `
  -TorchThreads 12 `
  -LiveProgressInterval 250 `
  -LiveOutput `
  -Cuda
```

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
environment. Because the Iquitos EV datasets (17 buildings up to trial13, 14 in
`iquitos_v6_trial14`) have heterogeneous observation
and action dimensions, the adapter pads observations/actions to the maximum
local dimension and slices actions back before stepping CityLearn.

MARLlib itself is cloned under `external/MARLlib`. Its upstream setup pins
Ray/RLlib 1.8.0. The project environment keeps that Ray version and uses
`numpy==1.23.5` so CityLearn/Gymnasium remain functional under Python 3.9.
