"""Run the unittest suite across CPU cores, one process per test or per test class, and list the slowest."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import unittest
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

TESTS_DIRECTORY = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Outcome:
    target: str
    passed: bool
    seconds: float
    output: str


def test_ids(suite: unittest.TestSuite) -> Iterator[str]:
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from test_ids(item)
        else:
            yield item.id()


def run_targets(names: Sequence[str], by_class: bool) -> list[str]:
    """Test ids, or their class ids, that contain any of names; all of them when names is empty."""
    suite = unittest.defaultTestLoader.discover(str(TESTS_DIRECTORY))
    targets: list[str] = []
    for test_id in test_ids(suite):
        target = test_id.rsplit(".", 1)[0] if by_class else test_id
        selected = not names or any(name in test_id for name in names)
        if selected and target not in targets:
            targets.append(target)
    return targets


def run_target(target: str) -> Outcome:
    environment = dict(os.environ, MPLBACKEND="Agg")
    start = time.perf_counter()
    completed = subprocess.run([sys.executable, "-m", "unittest", target], cwd=TESTS_DIRECTORY,
                               capture_output=True, text=True, env=environment, check=False)
    return Outcome(target, completed.returncode == 0, time.perf_counter() - start,
                   completed.stdout + completed.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="Run only tests whose id contains one of these names.")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--by-class", action="store_true",
                        help="One process per test class, so each setUpClass runs once.")
    parser.add_argument("--slowest", type=int, default=10, help="Number of slowest targets to list.")
    arguments = parser.parse_args(argv)

    targets = run_targets(arguments.names, arguments.by_class)
    print(f"Running {len(targets)} targets on {arguments.workers} workers")
    start = time.perf_counter()
    outcomes: list[Outcome] = []
    with ThreadPoolExecutor(max_workers=arguments.workers) as executor:
        futures = [executor.submit(run_target, target) for target in targets]
        for future in as_completed(futures):
            outcome = future.result()
            outcomes.append(outcome)
            print(f"{'ok  ' if outcome.passed else 'FAIL'} {outcome.seconds:7.1f}s  {outcome.target}", flush=True)
    elapsed = time.perf_counter() - start

    failures = [outcome for outcome in outcomes if not outcome.passed]
    for outcome in failures:
        print(f"\n{'=' * 70}\nFAIL: {outcome.target}\n{outcome.output}")
    print(f"\nSlowest {min(arguments.slowest, len(outcomes))}:")
    for outcome in sorted(outcomes, key=lambda item: item.seconds, reverse=True)[:arguments.slowest]:
        print(f"  {outcome.seconds:7.1f}s  {outcome.target}")
    serial_seconds = sum(outcome.seconds for outcome in outcomes)
    print(f"\n{len(outcomes)} targets in {elapsed:.1f}s wall time ({serial_seconds:.1f}s if run one at a time)")
    print("FAILED" if failures else "OK")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
