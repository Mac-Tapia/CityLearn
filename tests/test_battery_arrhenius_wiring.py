"""Aporte A1: the Arrhenius factor of Battery.degrade() is active in the simulation.

Building.update_electrical_storage passes the outdoor dry-bulb temperature of the step as the cell temperature
(declared assumption: BESS without a thermal model of the cell). Before 2026-12-03 degrade() was always called
at the 25 °C reference, so f_T = 1 and the temperature term never acted.
"""
from pathlib import Path

import numpy as np
import pytest

from citylearn.citylearn import CityLearnEnv

SCHEMA = Path(__file__).resolve().parents[1]/'data'/'datasets'/'citylearn_challenge_2022_phase_1'/'schema.json'


def _arrhenius(temperature_celsius):
    from citylearn.energy_model import Battery
    return float(np.exp(Battery._ARRHENIUS_Ea/Battery._ARRHENIUS_R
                        * (1.0/Battery._ARRHENIUS_T_REF - 1.0/(temperature_celsius + 273.15))))


@pytest.mark.skipif(not SCHEMA.is_file(), reason='local CityLearn 2022 phase 1 dataset not present')
def test_the_bess_step_uses_the_outdoor_temperature_of_the_step():
    env = CityLearnEnv(str(SCHEMA), central_agent=False, episode_time_steps=6, random_seed=0)
    env.reset()
    building = env.buildings[0]
    storage = building.electrical_storage
    index = building.active_actions.index('electrical_storage')
    actions = []
    for b in env.buildings:
        a = np.zeros(len(b.active_actions), dtype='float32')
        if b is building:
            a[index] = 0.5
        actions.append(a)
    env.step(actions)
    step = building.time_step - 1 if building.time_step > 0 else 0
    expected = float(building.weather.outdoor_dry_bulb_temperature[step])
    assert storage.cell_temperature_celsius == pytest.approx(expected)
    # The capacity loss of the step carries the Arrhenius factor of that temperature.
    loss = storage.capacity_history[0] - storage.capacity_history[-1]
    assert loss > 0.0
    reference = storage.degrade(25.0)
    assert storage.degrade(expected) == pytest.approx(reference*_arrhenius(expected), rel=1e-9)


def test_arrhenius_factor_values_documented_in_the_docstring():
    assert _arrhenius(25.0) == pytest.approx(1.0)
    assert _arrhenius(30.0) == pytest.approx(1.18, abs=0.005)
    assert _arrhenius(35.0) == pytest.approx(1.38, abs=0.005)
