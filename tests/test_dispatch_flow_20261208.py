"""SPEC-016 D-V6-131 (owner, 2026-12-08): the dispatch flow every MADRL learns inside (citylearn.v3.dispatch)."""
import pytest

from citylearn.v3 import dispatch


def test_the_bess_charges_only_with_the_pv_surplus_outside_the_valley():
    # loads 50, PV 100 -> base -50; EV 20 -> surplus 30
    assert dispatch.project(-50.0, 20.0, 0.0, 80.0, valley=False) == (30.0, 0.0)
    # no surplus: no charge outside the valley, free charge from the grid in the valley
    assert dispatch.project(10.0, 0.0, 0.0, 40.0, valley=False) == (0.0, 0.0)
    assert dispatch.project(10.0, 0.0, 0.0, 40.0, valley=True) == (40.0, 0.0)


def test_the_bess_discharges_only_past_the_balance_point_and_never_exports():
    assert dispatch.project(-5.0, 0.0, 0.0, -30.0, valley=False) == (0.0, 0.0)      # PV still covers: hold
    bess, v2b = dispatch.project(20.0, 5.0, 0.0, -60.0, valley=False)
    assert bess == pytest.approx(-25.0) and v2b == 0.0                              # EV + loads, no export


def test_the_v2b_serves_the_building_or_the_bess_and_never_the_grid():
    # deficit 25, BESS gives 10, the pickup covers the remaining 15 only
    assert dispatch.project(25.0, 0.0, 40.0, -10.0, valley=False) == (pytest.approx(-10.0), pytest.approx(15.0))
    # surplus 5 and the pickup feeds the BESS charge: 5 PV + 20 V2B
    assert dispatch.project(-5.0, 0.0, 20.0, 50.0, valley=False) == (pytest.approx(25.0), pytest.approx(20.0))
    # nothing to serve and no BESS charge: no V2B at all
    assert dispatch.project(-5.0, 0.0, 20.0, 0.0, valley=False) == (0.0, 0.0)


def test_the_valley_hours_are_the_lowest_of_the_building_profile_outside_the_peak_block():
    # iquitos_v6 convention: the hour column is the clock hour 0-23; peak block 18:00-23:00 = 18..22
    profile = {h: (5.0 if h < 6 or h == 23 else 80.0 if 18 <= h <= 22 else 50.0) for h in range(24)}
    hours = dispatch.valley_hours(profile, count=8, excluded=range(18, 23))
    assert hours[:6] == [0, 1, 2, 3, 4, 5] and 23 in hours and len(hours) == 8
    assert not set(hours) & set(range(18, 23))
    assert dispatch.valley_flag({'valley_hours': hours}, 3) and not dispatch.valley_flag({'valley_hours': hours}, 20)
    assert not dispatch.valley_flag(None, 3)
    # another dataset convention (1-24) stays in its own convention
    shifted = dispatch.valley_hours({h + 1: v for h, v in profile.items()}, count=8, excluded=range(19, 24))
    assert shifted == [h + 1 for h in hours]
