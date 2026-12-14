import math
import sys
import unittest
from pathlib import Path

SRC_DIRECTORY = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIRECTORY))

from Pipeline.Cooling.cooling_demand import (
    CoolingAssumptions,
    GasZone,
    coated_heat_transfer_coefficient,
    cooling_effectiveness,
    effectiveness_for_mass_ratio,
    estimated_wetted_area_m2,
    flat_plate_heat_transfer_coefficient,
    metal_temperature_for_effectiveness,
    required_mass_ratio,
    rotor_coolant_relative_temperature,
    rotor_cooling_demand,
    row_cooling_demand,
    section_perimeter_m,
    stanton_number,
    stator_cooling_demand,
    stator_gas_zones,
    wetted_area_m2,
)
from Pipeline.Meanline.gas_props import AirState


class MassRatioMethodTests(unittest.TestCase):
    def test_highlights_worked_example(self) -> None:
        effectiveness = cooling_effectiveness(1850, 1250, 850)

        self.assertAlmostEqual(effectiveness, 0.6, places=12)
        self.assertAlmostEqual(required_mass_ratio(effectiveness, 0.6, 0.0), 2.5, places=12)

    def test_film_cooling_reduces_the_worked_example(self) -> None:
        self.assertAlmostEqual(required_mass_ratio(0.6, 0.6, 0.4), 0.296 / 0.24, places=12)

    def test_gas_no_hotter_than_metal_needs_no_coolant(self) -> None:
        effectiveness = cooling_effectiveness(1200, 1250, 750)

        self.assertEqual(required_mass_ratio(effectiveness, 0.6, 0.4), 0.0)

    def test_inverse_recovers_effectiveness(self) -> None:
        for film_effectiveness in (0.0, 0.25, 0.4):
            mass_ratio = required_mass_ratio(0.675, 0.6, film_effectiveness)
            recovered = effectiveness_for_mass_ratio(mass_ratio, 0.6, film_effectiveness)
            self.assertAlmostEqual(recovered, 0.675, places=12)

    def test_five_percent_coolant_moves_metal_within_highlights_range(self) -> None:
        gas_temperature, coolant_temperature = 2290.0, 750.0
        effectiveness = cooling_effectiveness(gas_temperature, 1250, coolant_temperature)
        mass_ratio = required_mass_ratio(effectiveness, 0.6, 0.4)
        richer_effectiveness = effectiveness_for_mass_ratio(1.05 * mass_ratio, 0.6, 0.4)
        richer_metal = metal_temperature_for_effectiveness(gas_temperature, coolant_temperature,
                                                           richer_effectiveness)

        self.assertGreaterEqual(1250 - richer_metal, 9.0)
        self.assertLessEqual(1250 - richer_metal, 15.0)


class GasAndCoolantTemperatureTests(unittest.TestCase):
    def test_first_vane_peak_covers_middle_two_thirds(self) -> None:
        zones = stator_gas_zones(1850, CoolingAssumptions())

        self.assertAlmostEqual(math.fsum(zone.area_fraction for zone in zones), 1.0, places=12)
        self.assertAlmostEqual(zones[0].area_fraction, 2 / 3, places=12)
        self.assertAlmostEqual(zones[0].gas_temperature_k, 1850 + 0.4 * 1100, places=9)
        self.assertAlmostEqual(zones[1].gas_temperature_k, 1850, places=9)

    def test_pre_swirl_of_half_blade_speed_at_root_leaves_rothalpy_unchanged(self) -> None:
        temperature = rotor_coolant_relative_temperature(750, 400, 1100, 0.5, 1.0)

        self.assertAlmostEqual(temperature, 750, places=9)

    def test_no_pre_swirl_heats_coolant_in_rotor_frame(self) -> None:
        temperature = rotor_coolant_relative_temperature(750, 400, 1100, 0.0, 1.0)

        self.assertAlmostEqual(temperature, 750 + 400**2 / 2 / 1100, places=9)


class HeatTransferTests(unittest.TestCase):
    def test_coating_resistance_equal_to_gas_side_halves_coefficient(self) -> None:
        self.assertEqual(coated_heat_transfer_coefficient(4000, 0.0), 4000)
        self.assertAlmostEqual(coated_heat_transfer_coefficient(4000, 1 / 4000), 2000, places=9)

    def test_flat_plate_stanton_number_is_in_turbine_range(self) -> None:
        state = AirState.from_temperature_pressure(1600, 12e5)
        coefficient = flat_plate_heat_transfer_coefficient(state, 600, 0.05)

        self.assertGreater(stanton_number(coefficient, state, 600), 0.002)
        self.assertLess(stanton_number(coefficient, state, 600), 0.004)

    def test_row_coolant_scales_with_wetted_area(self) -> None:
        state = AirState.from_temperature_pressure(1600, 12e5)
        zones = (GasZone(1.0, 2000),)
        arguments = dict(row_kind="stator", zones=zones, gas_exit_state=state,
                         row_frame_exit_speed_m_s=600, chord_m=0.05, coolant_temperature_k=750,
                         row_inlet_total_pressure_pa=20e5, assumptions=CoolingAssumptions())
        single = row_cooling_demand(wetted_area=0.1, **arguments)
        double = row_cooling_demand(wetted_area=0.2, **arguments)

        self.assertAlmostEqual(double.coolant_mass_flow_kg_s, 2 * single.coolant_mass_flow_kg_s, places=12)
        self.assertAlmostEqual(single.supply_pressure_ratio, 21 / 20, places=12)


class SelectedDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from Helpers.stage_solver import evaluate_stage
        from Helpers.turbine_solver import stage_in_turbine
        from Helpers.design_config import SELECTED_DESIGN

        first_exit_pressure = SELECTED_DESIGN.stage_exit_pressures()[0]
        stage = stage_in_turbine(SELECTED_DESIGN.stages[0], SELECTED_DESIGN.inlet, first_exit_pressure, 1)
        cls.final = evaluate_stage(stage.inputs, stage)

    def test_section_perimeter_is_a_few_chords(self) -> None:
        section = self.final.stator.midspan

        self.assertGreater(section_perimeter_m(section) / section.chord, 2.0)
        self.assertLess(section_perimeter_m(section) / section.chord, 3.0)

    def test_rows_need_positive_coolant_within_historical_mass_ratio(self) -> None:
        final = self.final
        demands = (
            stator_cooling_demand(final.meanline, final.stator),
            rotor_cooling_demand(final.meanline, final.rotor),
        )

        for demand in demands:
            self.assertGreater(demand.coolant_mass_flow_kg_s, 0.0)
            self.assertFalse(demand.exceeds_historical_mass_ratio)
            self.assertGreater(demand.stanton_number, 0.002)
            self.assertLess(demand.stanton_number, 0.004)
            self.assertGreater(demand.supply_pressure_ratio, 1.0)

    def test_rotor_designs_for_relative_temperature_below_vane_peak(self) -> None:
        final = self.final
        stator = stator_cooling_demand(final.meanline, final.stator)
        rotor = rotor_cooling_demand(final.meanline, final.rotor)

        self.assertLess(rotor.limiting_gas_temperature_k, stator.limiting_gas_temperature_k)

    def test_screening_wetted_area_estimate_matches_built_rows(self) -> None:
        final = self.final
        for row, loss_inputs in ((final.stator, final.stator_loss_inputs), (final.rotor, final.rotor_loss_inputs)):
            geometry = loss_inputs.geometry
            mean_radius = (geometry.hub_radius_exit + geometry.tip_radius_exit) / 2
            estimate = estimated_wetted_area_m2(row.kind, geometry.pitch_chord, geometry.height, mean_radius)
            with self.subTest(row=row.kind):
                self.assertAlmostEqual(estimate / wetted_area_m2(row), 1.0, delta=0.02)


if __name__ == "__main__":
    unittest.main()
