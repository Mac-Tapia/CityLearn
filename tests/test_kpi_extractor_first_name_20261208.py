"""SPEC-015 D-M3-62 (total audit 2026-12-08, high): a logical KPI takes the first CityLearn v2 name present, never the
mean of different KPIs.

_extract_value averaged every row whose name was in the tuple: carbon_emissions_delta was (total + daily)/2, about
half of the declared total, and peak_average mixed the daily-peak ratio with the all-time-peak ratio, so 4 of the 26
comparable KPI gains were diluted. The tuple is now a preference list; peak_average and cost_peak_average name the
average of the daily peaks first (CityLearn's daily_peak_average, the quantity the reward's daily_peak term targets).
"""
import pandas as pd

from citylearn.madrl_kpis import _extract_value, extract_citylearn_v2_kpis


def _frame(rows):
    return pd.DataFrame([{"level": "district", "name": "District", "cost_function": n, "value": v} for n, v in rows])


def test_the_first_declared_name_wins():
    frame = _frame([("district_emissions_total_delta_kgco2", -36500.0),
                    ("district_emissions_daily_average_delta_kgco2", -100.0)])
    assert _extract_value(frame, ("district_emissions_total_delta_kgco2",
                                  "district_emissions_daily_average_delta_kgco2")) == -36500.0
    assert _extract_value(frame, ("missing", "district_emissions_daily_average_delta_kgco2")) == -100.0


def test_peak_average_is_the_daily_peak_ratio():
    frame = _frame([("district_energy_grid_shape_quality_peak_daily_average_to_baseline_ratio", 0.90),
                    ("district_energy_grid_shape_quality_peak_all_time_average_to_baseline_ratio", 1.00)])
    kpis = extract_citylearn_v2_kpis(frame)
    assert kpis["peak_average"] == 0.90 and kpis["cost_peak_average"] == 0.90
