"""Runs Code Wand, Code Leo and ads-vtk on one blade-to-blade case directory."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from Pipeline.CFD.blade_to_blade import BladeToBladeCase
from Pipeline.CFD.leo_files import MODEL_SPAN_PLANES, MeshResolution, SolverSettings, span_planes, write_case_files

ADS_BIN_ENVIRONMENT_VARIABLE = "ADS_CFD_BIN"
DEFAULT_ADS_BIN = Path(r"C:\Program Files\ADS\bin")
MESHER = "WAND.exe"
SOLVER = "LEO.exe"
VTK_CONVERTER = "ADS-VTK.exe"
TOOL_TIMEOUT_S = 6 * 3600  # s, longest any one ADS tool may run before the case is failed


@dataclass(frozen=True)
class CaseRun:
    """Files of one finished case; stem names every ADS output file in directory."""

    case: BladeToBladeCase
    mesh: MeshResolution
    directory: Path
    stem: str
    span_planes: int = MODEL_SPAN_PLANES["2d"]

    def output(self, extension: str) -> Path:
        return self.directory / f"{self.stem}.{extension}"

    @property
    def solution_restart(self) -> Path:
        return self.directory / f"{self.stem}#.REST"

    @property
    def mesh_blocks(self) -> Path:
        return self.directory / f"{self.stem}Solution.vtm"


def ads_bin_directory() -> Path:
    configured = os.environ.get(ADS_BIN_ENVIRONMENT_VARIABLE)
    directory = Path(configured) if configured else DEFAULT_ADS_BIN
    if not (directory / SOLVER).is_file():
        raise FileNotFoundError(
            f"Code Leo not found in {directory}; install ADS CFD or set {ADS_BIN_ENVIRONMENT_VARIABLE} "
            "to the folder holding LEO.exe"
        )
    return directory


def ads_cfd_available() -> bool:
    try:
        ads_bin_directory()
    except FileNotFoundError:
        return False
    return True


def _ads_environment(bin_directory: Path) -> dict[str, str]:
    environment = dict(os.environ)
    library_directory = bin_directory.parent / "lib"
    environment["PATH"] = os.pathsep.join((str(bin_directory), str(library_directory), environment.get("PATH", "")))
    return environment


def _run_tool(arguments: list[str], directory: Path, log_name: str, environment: dict[str, str],
              standard_input: Path | None = None) -> None:
    log_path = directory / log_name
    with log_path.open("w", encoding="utf-8") as log:
        input_stream = standard_input.open("r", encoding="ascii") if standard_input is not None else None
        try:
            completed = subprocess.run(arguments, cwd=directory, stdin=input_stream, stdout=log,
                                       stderr=subprocess.STDOUT, env=environment, check=False,
                                       timeout=TOOL_TIMEOUT_S)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"{Path(arguments[0]).name} exceeded {TOOL_TIMEOUT_S} s; see {log_path}") from error
        finally:
            if input_stream is not None:
                input_stream.close()
    if completed.returncode != 0:
        raise RuntimeError(f"{Path(arguments[0]).name} failed with exit code {completed.returncode}; see {log_path}")


def execute_case_files(directory: Path, stem: str) -> None:
    """Run Code Wand, Code Leo and ads-vtk on the stem's .WAND and .LEO files already in directory."""
    bin_directory = ads_bin_directory()
    environment = _ads_environment(bin_directory)
    (directory / f"{stem}.REST").unlink(missing_ok=True)
    (directory / f"{stem}#.REST").unlink(missing_ok=True)
    _run_tool([str(bin_directory / MESHER)], directory, "wand.log", environment,
              standard_input=directory / f"{stem}.WAND")
    if not (directory / f"{stem}.REST").is_file():
        raise RuntimeError(f"Code Wand wrote no mesh for {stem}; see {directory / 'wand.log'}")

    _run_tool([str(bin_directory / SOLVER), f"{stem}.LEO"], directory, "leo.log", environment)
    solution_restart = directory / f"{stem}#.REST"
    if not solution_restart.is_file():
        raise RuntimeError(f"Code Leo wrote no solution for {stem}; see {directory / 'leo.log'}")

    _run_tool([str(bin_directory / VTK_CONVERTER), "-i", solution_restart.name, "-o", f"{stem}Solution", "-u"],
              directory, "vtk.log", environment)


def run_case(case: BladeToBladeCase, mesh: MeshResolution, settings: SolverSettings, directory: Path) -> CaseRun:
    """Mesh and solve one case in its own directory, then export the solution blocks to VTK."""
    stem = write_case_files(case, mesh, settings, directory)
    execute_case_files(directory, stem)
    return CaseRun(case, mesh, directory, stem, span_planes(settings))
