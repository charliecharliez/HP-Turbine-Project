"""Solve a chosen turbine design and run only its midspan blade-to-blade CFD."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

SRC_DIRECTORY = Path(__file__).resolve().parents[1]
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from Helpers.turbine_solver import solve_turbine
from Pipeline.CFD.cfd_study import DEFAULT_WORKERS
from Pipeline.CFD.leo_files import COARSE_MESH, FINE_MESH, MODEL_SPAN_PLANES, SolverSettings
from Pipeline.CFD.leo_runner import ADS_BIN_ENVIRONMENT_VARIABLE, ads_cfd_available
from Runner.cfd_outputs import CFD_DIRECTORY_NAME, run_cfd_stage
from Runner.main import default_output_directory
from Helpers.design_config import load_turbine_design

MESHES = {mesh.name: mesh for mesh in (COARSE_MESH, FINE_MESH)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Midspan blade-to-blade ADS CFD of a turbine design.")
    parser.add_argument("--config", type=Path, help="JSON design file, as for main.py; each stage needs a vortex_law.")
    parser.add_argument("--output-directory", type=Path,
                        help="Directory for the CFD cases and report; defaults to the design's run folder.")
    parser.add_argument("--stages", type=int, help="Number of stages, from the first, to simulate; defaults to all.")
    parser.add_argument("--meshes", nargs="+", choices=sorted(MESHES), default=["coarse", "fine"],
                        help="Meshes to solve on, coarsest first; two or more give the mesh check.")
    parser.add_argument("--iterations", type=int, default=SolverSettings().iterations)
    parser.add_argument("--model", choices=tuple(MODEL_SPAN_PLANES), default=SolverSettings().model,
                        help="2D blade-to-blade mesh (two span planes), or the quasi-3D five-plane mesh for loss values.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help="Solver processes run at once; defaults to the number of CPU cores.")
    arguments = parser.parse_args(argv)

    if not ads_cfd_available():
        print(f"ADS CFD Code Leo was not found; install it or set {ADS_BIN_ENVIRONMENT_VARIABLE}")
        return 2
    design = load_turbine_design(arguments.config)
    if any(stage.vortex_exponent is None for stage in design.stages):
        print("Every stage needs an explicit 'vortex_law' in the configuration before running CFD")
        return 2

    solution = solve_turbine(design)
    if not solution.converged:
        print("The turbine design did not converge; CFD needs a converged design")
        return 2

    output_directory = arguments.output_directory or (
        default_output_directory(len(design.stages)) / CFD_DIRECTORY_NAME
    )
    study = run_cfd_stage(
        solution,
        output_directory,
        settings=SolverSettings(iterations=arguments.iterations, model=arguments.model),
        meshes=sorted({MESHES[name] for name in arguments.meshes}, key=lambda mesh: mesh.pitchwise_points),
        stage_count=arguments.stages,
        workers=arguments.workers,
    )
    return 0 if study.converged else 2


if __name__ == "__main__":
    raise SystemExit(main())
