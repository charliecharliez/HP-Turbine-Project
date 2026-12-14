import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

SRC_DIRECTORY = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIRECTORY))

from Helpers.cooling_penalty import CoolingPenalty, uncooled_design
from Helpers.design_optimizer import DesignSpace, screen_turbine
from Helpers.stage_solver import StageDesign, cooling_constraints, cooling_note
from Helpers.turbine_solver import TurbineDesign
from Pipeline.Cooling.cooling_demand import CoolingAssumptions, GasZone, row_cooling_demand
from Pipeline.Meanline.gas_props import AirState
from Pipeline.RadialEquilibrium.radial_equilibrium_solver import FREE_VORTEX
from Helpers.design_config import SELECTED_DESIGN, load_turbine_design

COOLED_STAGE = StageDesign(cooling=CoolingAssumptions())


def demand_at_inlet_pressure(row_inlet_total_pressure_pa: float):
    state = AirState.from_temperature_pressure(1600, 12e5)
    return row_cooling_demand("stator", (GasZone(1.0, 2000),), state, 600, 0.05, 0.1, 750,
                              row_inlet_total_pressure_pa, CoolingAssumptions())


def fake_solution(specific_work: float, total_to_total: float, total_to_static: float,
                  coolant_mass_flow: float) -> SimpleNamespace:
    meanline = SimpleNamespace(coolant=SimpleNamespace(total_mass_flow=coolant_mass_flow))
    return SimpleNamespace(
        design=SimpleNamespace(inlet=SimpleNamespace(m_dot=30.0)),
        stages=(SimpleNamespace(final=SimpleNamespace(meanline=meanline)),),
        performance=SimpleNamespace(specific_work=specific_work, power_w=30.0 * specific_work,
                                    total_to_total=total_to_total, total_to_static=total_to_static),
    )


class CoolingPenaltyTests(unittest.TestCase):
    def test_uncooled_design_strips_every_stage_cooling(self) -> None:
        design = TurbineDesign(stages=(COOLED_STAGE,))

        self.assertTrue(all(stage.cooling is None for stage in uncooled_design(design).stages))
        with self.assertRaises(ValueError):
            uncooled_design(TurbineDesign())

    def test_penalty_compares_on_the_main_flow_basis(self) -> None:
        penalty = CoolingPenalty(fake_solution(510e3, 0.84, 0.78, 2.1), fake_solution(500e3, 0.86, 0.80, 0.0))

        self.assertAlmostEqual(penalty.specific_work_change_j_kg, 10e3, places=6)
        self.assertAlmostEqual(penalty.power_change_w, 300e3, places=6)
        self.assertAlmostEqual(penalty.total_to_total_change, -0.02, places=12)
        self.assertAlmostEqual(penalty.total_to_static_change, -0.02, places=12)
        self.assertAlmostEqual(penalty.coolant_percentage, 7.0, places=12)
        self.assertAlmostEqual(penalty.compressor_delivery_mass_flow_kg_s, 32.1, places=12)


class CoolingConstraintTests(unittest.TestCase):
    def test_supply_must_reach_the_ejection_total_pressure(self) -> None:
        assumptions = CoolingAssumptions()
        fed, starved = cooling_constraints((demand_at_inlet_pressure(20e5), demand_at_inlet_pressure(22e5)),
                                           assumptions)

        self.assertTrue(fed.satisfied)
        self.assertFalse(starved.satisfied)
        self.assertFalse(fed.is_upper_limit)
        self.assertEqual(fed.limit, assumptions.ejection_total_pressure_ratio)

    def test_uncooled_rows_add_no_constraints(self) -> None:
        self.assertEqual(cooling_constraints((None, None), CoolingAssumptions()), ())

    def test_note_says_whether_cooling_was_checked(self) -> None:
        self.assertIn("not checked", cooling_note((StageDesign(),)))
        self.assertIn("not checked", cooling_note((COOLED_STAGE, StageDesign())))
        self.assertIn("1250 K", cooling_note((COOLED_STAGE,)))


class CooledDesignDefaultTests(unittest.TestCase):
    def test_selected_design_and_optimizer_are_cooled(self) -> None:
        self.assertTrue(all(stage.cooling is not None for stage in SELECTED_DESIGN.stages))
        self.assertIsNotNone(DesignSpace(1).base_stage.cooling)

    def test_configuration_can_switch_cooling_off(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "uncooled.json"
            config_path.write_text(json.dumps({"stage_count": 1, "stages": [{"cooled": False}]}), encoding="utf-8")
            uncooled = load_turbine_design(config_path)
            config_path.write_text(json.dumps({"stage_count": 1, "stages": [{}]}), encoding="utf-8")
            cooled = load_turbine_design(config_path)
            config_path.write_text(json.dumps({"stage_count": 1, "stages": [{"cooled": 1}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_turbine_design(config_path)

        self.assertIsNone(uncooled.stages[0].cooling)
        self.assertIsNotNone(cooled.stages[0].cooling)


class CooledScreeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        stages = tuple(replace(stage, vortex_exponent=FREE_VORTEX) for stage in SELECTED_DESIGN.stages)
        cooled = replace(SELECTED_DESIGN, stages=stages)
        cls.cooled = screen_turbine(cooled)
        cls.uncooled = screen_turbine(uncooled_design(cooled))

    def test_screening_sizes_coolant_and_checks_its_supply(self) -> None:
        names = [constraint.name for constraint in self.cooled.constraints]

        self.assertEqual(self.cooled.error, "")
        self.assertGreater(self.cooled.coolant_percentage, 5.0)
        self.assertLess(self.cooled.coolant_percentage, 10.0)
        self.assertIn("Stator coolant supply P_c/P_0", names)
        self.assertIn("Rotor coolant supply P_c/P_0", names)
        self.assertEqual(self.uncooled.coolant_percentage, 0.0)

    def test_cooling_costs_screened_efficiency(self) -> None:
        self.assertLess(self.cooled.performance.total_to_total, self.uncooled.performance.total_to_total)
        self.assertLess(self.cooled.performance.total_to_static, self.uncooled.performance.total_to_static)
        self.assertTrue(math.isfinite(self.cooled.performance.power_w))


if __name__ == "__main__":
    unittest.main()
