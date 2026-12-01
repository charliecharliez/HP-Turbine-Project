from dataclasses import dataclass

from Constraints.boundary_conditions import boundary_conditions


@dataclass(frozen=True)
class AmbraFacility:
    """AMBRA and PETAL supply data from Ruan et al., Measurement 272 (2026) 121017, and the project instructions."""

    min_hub_tip_ratio: float = boundary_conditions.rig_min_hub_tip_ratio
    max_hub_tip_ratio: float = boundary_conditions.rig_max_hub_tip_ratio
    min_exit_reynolds: float = 3e4  # chord-based
    max_exit_reynolds: float = 4e6

    storage_volume_m3: float = 310.0
    storage_pressure_pa: float = 138e5
    heated_line_temperature_k: float = 1090.0
    heated_line_max_mass_flow_kg_s: float = 4.0
    heated_line_max_pressure_pa: float = 55e5
    cold_line_temperature_k: float = 300.0
    cold_line_max_mass_flow_kg_s: float = 23.0  # read from the PETAL schematic, Fig. 7a
    commissioned_min_mass_flow_kg_s: float = 6.7
    commissioned_max_mass_flow_kg_s: float = 8.2

    vacuum_tank_volume_m3: float = 283.0
    vacuum_tank_min_pressure_pa: float = 10e3

    inlet_plane_gap_m: float = 0.020  # plane P2 upstream of the blade leading edge
    exit_plane_axial_chords: float = 0.5  # plane P3 downstream of the blade trailing edge
    gauze_mixing_axial_chords: float = 5.2  # plane P2 downstream of the gauze, in gauze axial chords
    traverse_min_rpm: float = 0.5
    traverse_max_rpm: float = 1.2

    probe_min_calibrated_mach: float = 0.2  # five-hole probes
    probe_max_calibrated_mach: float = 1.0
    probe_calibrated_angle_deg: float = 24.0  # five-hole probes, yaw and pitch about the probe axis
    kiel_insensitive_angle_deg: float = 16.0
    gauze_target_turbulence_intensity: float = 0.06
    blade_loss_uncertainty: float = 0.003  # on Y_p after the P2 total-pressure reconstruction


ambra_facility = AmbraFacility()
