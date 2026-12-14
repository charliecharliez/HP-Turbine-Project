import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path

SRC_DIRECTORY = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIRECTORY))

from Pipeline.Meanline.gas_props import AirState
from Pipeline.Meanline.solve_meanline import BAR, Inputs, StageCoolant, solve_meanline
from Pipeline.RadialEquilibrium.radial_equilibrium_solver import EXPONENTIAL, solve_radial_equilibrium

REFERENCE_INPUTS = Inputs(
    degree_of_reaction=0.27,
    N_shaft=12790,
    radius_2=0.3732,
    radius_3=0.3733,
    alpha_2=70.0,
    beta_3=-70.0,
    loss_kinetic_stator=0.08,
    loss_kinetic_rotor=0.10,
)
COOLANT = StageCoolant(vane_mass_flow=1.4, rotor_mass_flow=0.75)


class MeanlineCoolantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.uncooled = solve_meanline(REFERENCE_INPUTS)
        cls.cooled = solve_meanline(replace(REFERENCE_INPUTS, coolant=COOLANT))

    def test_zero_coolant_keeps_one_mass_flow(self) -> None:
        meanline = self.uncooled

        self.assertEqual(meanline.m_dot_2, meanline.m_dot)
        self.assertEqual(meanline.m_dot_3, meanline.m_dot)
        self.assertAlmostEqual(meanline.shaft_power, meanline.m_dot * meanline.work_thermo, delta=1e-3)

    def test_mass_flows_add_coolant_and_rotor_exit_passes_mixed_flow(self) -> None:
        meanline = self.cooled

        self.assertAlmostEqual(meanline.m_dot_2, meanline.m_dot + 1.4, places=12)
        self.assertAlmostEqual(meanline.m_dot_3, meanline.m_dot + 2.15, places=12)
        self.assertLess(abs(meanline.residual), 1e-8)
        self.assertAlmostEqual(meanline.exit_state().m_dot, meanline.m_dot_3, places=12)

    def test_shaft_power_matches_euler_work_less_rotor_coolant_pumping(self) -> None:
        meanline = self.cooled
        euler_power = (
            meanline.m_dot_2 * meanline.work_euler
            - COOLANT.rotor_mass_flow * meanline.rotor_coolant_pumping_work
        )

        self.assertAlmostEqual(meanline.shaft_power, euler_power, delta=1e-4 * abs(euler_power))

    def test_vane_coolant_dilutes_rotor_inlet_and_widens_annulus(self) -> None:
        self.assertLess(self.cooled.T_2, self.uncooled.T_2)
        self.assertLess(self.cooled.rotor_inlet_total_enthalpy, self.uncooled.rotor_inlet_total_enthalpy)
        self.assertGreater(self.cooled.blade_height_2, self.uncooled.blade_height_2)

    def test_efficiency_charges_every_stream_its_own_isentropic_work(self) -> None:
        meanline = self.cooled
        inlet = AirState.from_temperature_pressure(meanline.T_01, meanline.P_01 * BAR)
        main_drop = inlet.enthalpy_j_kg - AirState.isentropic_from_state(inlet, meanline.P_s3 * BAR).enthalpy_j_kg
        supply = AirState.from_temperature_pressure(750, 21 * BAR)
        coolant_drop = supply.enthalpy_j_kg - AirState.isentropic_from_state(supply, meanline.P_s3 * BAR).enthalpy_j_kg
        ideal_power = meanline.m_dot * main_drop + COOLANT.total_mass_flow * coolant_drop

        self.assertAlmostEqual(meanline.eta_ts, meanline.shaft_power / ideal_power, places=9)

    def test_rotor_coolant_without_pre_swirl_takes_full_blade_speed_work(self) -> None:
        coolant = replace(COOLANT, pre_swirl_ratio=0.0)
        meanline = solve_meanline(replace(REFERENCE_INPUTS, coolant=coolant))

        self.assertAlmostEqual(meanline.rotor_coolant_pumping_work, meanline.u_3**2, places=6)

    def test_radial_equilibrium_passes_each_station_mass_flow(self) -> None:
        flow = solve_radial_equilibrium(self.cooled, EXPONENTIAL)
        stator_exit_temperature = AirState.from_enthalpy_pressure(
            self.cooled.rotor_inlet_total_enthalpy,
            self.cooled.P_01 * BAR,
        ).temperature_k

        self.assertAlmostEqual(flow.total_temperature(flow.annulus[2].mean_radius, 2), stator_exit_temperature,
                               places=9)
        self.assertAlmostEqual(flow.rotor_through_flow_fraction, self.cooled.m_dot_2 / self.cooled.m_dot_3,
                               places=12)


class StageCoolantLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from Helpers.stage_solver import evaluate_stage
        from Helpers.turbine_solver import stage_in_turbine
        from Pipeline.Cooling.cooling_demand import CoolingAssumptions, stage_coolant
        from Helpers.design_config import SELECTED_DESIGN

        first_exit_pressure = SELECTED_DESIGN.stage_exit_pressures()[0]
        cooled_stage = stage_in_turbine(SELECTED_DESIGN.stages[0], SELECTED_DESIGN.inlet, first_exit_pressure, 1)
        stage = replace(cooled_stage, cooling=None)
        inputs = replace(stage.inputs, coolant=stage_coolant(CoolingAssumptions(), 1.4, 0.75))
        cls.uncooled_evaluation = evaluate_stage(stage.inputs, stage)
        cls.cooled_evaluation = evaluate_stage(inputs, cooled_stage)

    def test_uncooled_stage_has_no_coolant_change(self) -> None:
        self.assertIsNone(self.uncooled_evaluation.stator_cooling)
        self.assertEqual(self.uncooled_evaluation.coolant_change, 0.0)

    def test_next_pass_mixes_in_the_coolant_the_rows_need(self) -> None:
        evaluation = self.cooled_evaluation
        next_coolant = evaluation.next_inputs().coolant

        self.assertAlmostEqual(next_coolant.vane_mass_flow, evaluation.stator_cooling.coolant_mass_flow_kg_s,
                               places=12)
        self.assertAlmostEqual(next_coolant.rotor_mass_flow, evaluation.rotor_cooling.coolant_mass_flow_kg_s,
                               places=12)
        expected_change = max(abs(next_coolant.vane_mass_flow - 1.4), abs(next_coolant.rotor_mass_flow - 0.75))
        self.assertAlmostEqual(evaluation.coolant_change, expected_change, places=12)
        self.assertTrue(math.isclose(next_coolant.total_temperature, 750))

    def test_row_losses_carry_the_hartsel_mixing_loss(self) -> None:
        evaluation = self.cooled_evaluation

        self.assertAlmostEqual(evaluation.stator_loss.coolant_mixing,
                               evaluation.stator_mixing.pressure_loss_coefficient, places=15)
        self.assertAlmostEqual(evaluation.rotor_loss.coolant_mixing,
                               evaluation.rotor_mixing.pressure_loss_coefficient, places=15)
        self.assertIsNone(self.uncooled_evaluation.stator_loss.coolant_mixing)

    def test_next_pass_carries_the_rotor_jet_swirl(self) -> None:
        evaluation = self.cooled_evaluation

        self.assertAlmostEqual(evaluation.next_inputs().coolant.rotor_ejection_relative_swirl,
                               evaluation.predicted_ejection_swirl, places=12)


if __name__ == "__main__":
    unittest.main()
