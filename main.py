"""Entry point for the FloodFirst simulation project."""

import argparse
import sys
from typing import Optional, Sequence

from config import DEFAULT_CONFIG
from experiments import run_experiment_suite
from planners import ALL_PLANNER_NAMES
from simulate import run_mission
from view import FloodFirstView


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for FloodFirst."""
    parser = argparse.ArgumentParser(description="FloodFirst autonomous search simulation")
    parser.add_argument(
        "--run-mission",
        action="store_true",
        help="Run a headless single-drone mission without opening Pygame.",
    )
    parser.add_argument(
        "--run-experiments",
        action="store_true",
        help="Run the multi-seed experiment suite and save CSVs/plots to results/.",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=DEFAULT_CONFIG.default_num_eval_seeds,
        help="Number of evaluation seeds when --run-experiments is set.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the interactive Pygame dashboard.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Launch Pygame side-by-side comparison (Zigzag vs Full FloodFirst).",
    )
    parser.add_argument(
        "--planner",
        choices=ALL_PLANNER_NAMES,
        default="floodfirst",
        help="Planner to use when --run-mission or --gui is set.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_CONFIG.default_seed,
        help="Random seed for reproducible scenario generation.",
    )
    parser.add_argument(
        "--show-log",
        action="store_true",
        help="Print the full timestamped mission event log.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Initialize FloodFirst, run a mission/experiment, or launch the GUI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else [])

    if args.gui or args.compare:
        view = FloodFirstView(
            config=DEFAULT_CONFIG,
            seed=args.seed,
            planner_name=args.planner,
            compare_mode=args.compare,
        )
        view.run()
        return 0

    if args.run_experiments:
        seeds = list(range(1001, 1001 + args.num_seeds))
        report = run_experiment_suite(seeds=seeds, config=DEFAULT_CONFIG)
        print(f"Completed {len(report.seeds)} scenarios in {report.elapsed_seconds:.2f}s")
        for pname in ALL_PLANNER_NAMES:
            s = report.summaries[pname]["pct_detected_before_deadline"]
            print(
                f"{pname:<22s} | mean={s.mean:6.2f}% | median={s.median:6.2f}% | "
                f"std={s.std:5.2f} | 95% CI=[{s.ci95_low:6.2f}, {s.ci95_high:6.2f}]"
            )
        return 0

    if not args.run_mission:
        print("FloodFirst initialized successfully.")
        return 0

    result = run_mission(planner_name=args.planner, seed=args.seed, config=DEFAULT_CONFIG)
    print(
        f"Planner={result.planner_name} | Seed={result.seed} | "
        f"Duration={result.mission_duration_s:.1f}s | "
        f"Occupied={result.total_occupied} | "
        f"FoundBeforeDeadline={result.found_before_deadline} | "
        f"Late={result.late_detections} | "
        f"NeverFound={result.people_never_found} | "
        f"Visited={result.buildings_visited} | "
        f"Batteries={result.batteries_used} | "
        f"Distance={result.total_distance_m:.1f}m | "
        f"SafeReturn={result.returned_safely}"
    )
    if args.show_log:
        for ev in result.events:
            print(f"[{ev.time_s:7.2f}s] {ev.event_type.value:<22s} | {ev.message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
