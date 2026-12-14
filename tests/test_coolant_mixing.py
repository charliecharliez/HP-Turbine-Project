import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path

SRC_DIRECTORY = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIRECTORY))

from Pipeline.Cooling.cooling_demand import (
    ROTOR_EJECTION_SITES,
    VANE_EJECTION_SITES,
    CoolantMixing,
    CoolingAssumptions,
    EjectionSite,
    coolant_ejection_temperature,
    coolant_mixing,
    heat_pickup,
    stage_coolant,
    ejection_speed,
    hartsel_total_pressure_loss,
    pressure_loss_coefficient,
    rotor_ejection_relative_swirl,
)
from Pipeline.Losses.losses_solver import RowLoss, kinetic_loss_from_pressure_loss, with_coolant_mixing
from Pipeline.Meanline.gas_props import AirState
from Pipeline.Meanline.solve_meanline import Inputs, StageCoolant, solve_meanline

KACKER_OKAPUU_LOSS = RowLoss(
    kind="stator",
    profile=0.03,
    hub_shock=0.0,
    secondary=0.02,
    trailing_edge=0.01,
    supersonic=0.0,
    total=0.06,
    kinetic_loss=kinetic_loss_from_pressure_loss(0.06, 0.9, 1.33),
    tip_efficiency_debit=0.0,
    mach_correction=1.0,
    reynolds_correction=1.0,
    supersonic_correction=1.0,
    profile_base=0.03,
)


class HartselTests(unittest.TestCase):
    def test_expression_matches_dailey_fig_16(self) -> None:
        loss = hartsel_total_pressure_loss(1.4, 0.9, 0.01, 0.5, 0.8, 30.0)
        expected = 0.7 * 0.81 * 0.01 * (1.5 - 2 * 0.8 * math.cos(math.radians(30.0)))

        self.assertAlmostEqual(loss, expected, places=15)

    def test_no_coolant_no_loss(self) -> None:
        self.assertEqual(hartsel_total_pressure_loss(1.4, 0.9, 0.0, 0.5, 0.8, 30.0), 0.0)

    def test_cold_fast_aligned_jet_raises_total_pressure(self) -> None:
        self.assertLess(hartsel_total_pressure_loss(1.4, 0.9, 0.01, 0.5, 1.0, 0.0), 0.0)

    def test_stalled_jet_loses_most(self) -> None:
        stalled = hartsel_total_pressure_loss(1.4, 0.9, 0.01, 0.5, 0.0, 30.0)
        aligned = hartsel_total_pressure_loss(1.4, 0.9, 0.01, 0.5, 0.8, 30.0)

        self.assertGreater(stalled, aligned)

    def test_applied_loss_excludes_thermal_mixing_the_meanline_resolves(self) -> None:
        exit_state = AirState.from_temperature_pressure(1500, 11e5)
        mixing = coolant_mixing("stator", 1.4, 30.0, exit_state, 900.0, 1.2, 1850.0, 20e5, 750.0,
                                VANE_EJECTION_SITES, CoolingAssumptions())
        momentum_only = (exit_state.gamma / 2 * 1.2**2 * mixing.mass_fraction
                         * 2 * (1 - mixing.velocity_ratio * math.cos(math.radians(30.0))))

        self.assertAlmostEqual(mixing.total_pressure_loss_ratio, momentum_only, places=12)
        self.assertGreater(mixing.total_pressure_loss_ratio, mixing.hartsel_total_pressure_loss_ratio)

    def test_rotor_sites_each_lose_momentum_by_their_own_jet_angle(self) -> None:
        exit_state = AirState.from_temperature_pressure(1300, 5e5)
        mixing = coolant_mixing("rotor", 0.75, 31.4, exit_state, 700.0, 1.0, 1600.0, 10e5, 650.0,
                                ROTOR_EJECTION_SITES, CoolingAssumptions())
        site_terms = math.fsum(
            site.flow_fraction * 2 * (1 - mixing.velocity_ratio * math.cos(math.radians(site.angle_deg)))
            for site in ROTOR_EJECTION_SITES
        )

        self.assertAlmostEqual(mixing.total_pressure_loss_ratio,
                               exit_state.gamma / 2 * mixing.mass_fraction * site_terms, places=12)
        self.assertAlmostEqual(mixing.streamwise_fraction, 0.30, places=12)

    def test_loss_coefficient_scales_by_exit_dynamic_head(self) -> None:
        exit_total_to_static = (1 + 0.2) ** 3.5

        self.assertAlmostEqual(pressure_loss_coefficient(0.01, 1.0, 1.4),
                               0.01 * exit_total_to_static / (exit_total_to_static - 1), places=12)


class EjectionTests(unittest.TestCase):
    def test_coolant_leaves_heated_by_the_cooling_efficiency(self) -> None:
        self.assertAlmostEqual(coolant_ejection_temperature(750, CoolingAssumptions()), 750 + 0.6 * 500, places=9)

    def test_no_pressure_margin_gives_no_jet(self) -> None:
        self.assertEqual(ejection_speed(1050, 10e5, 10e5), 0.0)

    def test_jet_speed_is_isentropic(self) -> None:
        total = AirState.from_temperature_pressure(1050, 20e5)
        jet = AirState.isentropic_from_state(total, 11e5)

        self.assertAlmostEqual(ejection_speed(1050, 20e5, 11e5),
                               math.sqrt(2 * (total.enthalpy_j_kg - jet.enthalpy_j_kg)), places=9)

    def test_rotor_jet_aligned_with_exit_flow_swirls_against_rotation(self) -> None:
        meanline = solve_meanline(Inputs())
        sites = (EjectionSite("trailing edge", 0.4, 0.0), EjectionSite("tip", 0.6, 90.0))
        mixing = CoolantMixing("rotor", 0.02, 0.9, 0.6, 400.0, 0.8, sites, 0.0005, 0.001, 0.003)
        swirl = rotor_ejection_relative_swirl(mixing, meanline)

        self.assertAlmostEqual(swirl, 0.4 * 400.0 * math.sin(math.radians(meanline.beta_3)), places=9)
        self.assertLess(swirl, 0.0)

    def test_site_fractions_must_cover_the_row_coolant(self) -> None:
        with self.assertRaises(ValueError):
            CoolingAssumptions(rotor_ejection_sites=(EjectionSite("trailing edge", 0.5, 0.0),))

    def test_jet_swirl_against_rotation_reduces_pumping_work(self) -> None:
        coolant = StageCoolant(vane_mass_flow=1.0, rotor_mass_flow=0.5)
        at_blade_speed = solve_meanline(replace(Inputs(), coolant=coolant))
        swirled = solve_meanline(replace(Inputs(), coolant=replace(coolant, rotor_ejection_relative_swirl=-200.0)))

        self.assertAlmostEqual(at_blade_speed.rotor_coolant_pumping_work - swirled.rotor_coolant_pumping_work,
                               200.0 * swirled.u_3, delta=1e-6 * at_blade_speed.u_3**2)


class HeatPickupTests(unittest.TestCase):
    def test_pickup_is_the_enthalpy_rise_to_the_ejection_temperature(self) -> None:
        inlet = AirState.from_temperature_pressure(750, 21e5)
        ejected = AirState.from_temperature_pressure(1050, 21e5)

        self.assertAlmostEqual(heat_pickup(750, CoolingAssumptions()), ejected.enthalpy_j_kg - inlet.enthalpy_j_kg,
                               places=6)
        self.assertAlmostEqual(stage_coolant(CoolingAssumptions()).vane_heat_pickup,
                               heat_pickup(750, CoolingAssumptions()), places=9)

    def test_mainstream_pays_for_the_pickup_without_changing_the_mixed_energy(self) -> None:
        coolant = StageCoolant(vane_mass_flow=1.4, rotor_mass_flow=0.75)
        picked_up = replace(coolant, vane_heat_pickup=3.3e5, rotor_heat_pickup=4.2e5)
        without = solve_meanline(replace(Inputs(), coolant=coolant))
        with_pickup = solve_meanline(replace(Inputs(), coolant=picked_up))

        self.assertLess(with_pickup.v_2, without.v_2)
        self.assertAlmostEqual(with_pickup.rotor_inlet_total_enthalpy, without.rotor_inlet_total_enthalpy,
                               delta=1e-6 * without.rotor_inlet_total_enthalpy)
        self.assertAlmostEqual(with_pickup.rotor_heat_removed, 0.75 * 4.2e5 / with_pickup.m_dot_2, places=6)

    def test_euler_work_closes_with_rotor_heat_pickup(self) -> None:
        coolant = StageCoolant(vane_mass_flow=1.4, rotor_mass_flow=0.75, vane_heat_pickup=3.3e5,
                               rotor_heat_pickup=4.2e5, rotor_ejection_relative_swirl=-150.0)
        meanline = solve_meanline(replace(Inputs(), coolant=coolant))
        euler_power = meanline.m_dot_2 * meanline.work_euler - 0.75 * meanline.rotor_coolant_pumping_work

        self.assertAlmostEqual(meanline.work_euler, meanline.work_thermo, delta=1e-6)
        self.assertAlmostEqual(meanline.shaft_power, euler_power, delta=1e-6 * abs(euler_power))


class RowLossMixingTests(unittest.TestCase):
    def test_mixing_adds_to_total_and_kinetic_loss(self) -> None:
        mixed = with_coolant_mixing(KACKER_OKAPUU_LOSS, 0.02, 0.9, 1.33)

        self.assertAlmostEqual(mixed.total, 0.08, places=15)
        self.assertAlmostEqual(mixed.kinetic_loss, kinetic_loss_from_pressure_loss(0.08, 0.9, 1.33), places=15)
        self.assertGreater(mixed.kinetic_loss, KACKER_OKAPUU_LOSS.kinetic_loss)

    def test_mixing_is_its_own_reconciled_component(self) -> None:
        mixed = with_coolant_mixing(KACKER_OKAPUU_LOSS, 0.02, 0.9, 1.33)

        self.assertIn(("coolant_mixing", 0.02), mixed.incremental_pressure_components)
        self.assertAlmostEqual(mixed.accounting_residual, 0.0, places=15)
        self.assertNotIn("coolant_mixing", dict(KACKER_OKAPUU_LOSS.incremental_pressure_components))

    def test_mixing_is_applied_once(self) -> None:
        mixed = with_coolant_mixing(KACKER_OKAPUU_LOSS, 0.02, 0.9, 1.33)

        with self.assertRaises(ValueError):
            with_coolant_mixing(mixed, 0.02, 0.9, 1.33)


if __name__ == "__main__":
    unittest.main()
