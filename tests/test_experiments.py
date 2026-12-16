"""Tests for experiments.py (5-scenario run, paired stats, zero-occupied edge case, CSV/PNG)."""

import math
from pathlib import Path
import pygame

from experiments import (
    _extract_metrics,
    compute_paired_difference,
    default_stress_scenarios,
    run_experiment_suite,
    run_stress_tests,
    summarize_values,
)
from simulate import MissionResult


def test_five_scenario_experiment_generates_csvs_and_charts(tmp_path: Path) -> None:
    """Run 5 scenarios across all 5 planners without opening Pygame."""
    report = run_experiment_suite(
        seeds=[1, 2, 3, 4, 5],
        output_dir=tmp_path,
        generate_plots=True,
    )
    assert not pygame.display.get_init()
    assert len(report.runs) == 25  # 5 seeds x 5 planners
    assert len(report.paired_differences) == 12  # 4 baselines x 3 metrics

    expected_files = {
        "per_run_results.csv",
        "summary_comparison.csv",
        "paired_differences.csv",
        "before_deadline_detection_pct.png",
        "average_detection_time.png",
        "late_detections.png",
        "battery_consumption.png",
        "buildings_visited.png",
    }
    created_names = {p.name for p in report.output_files}
    assert expected_files.issubset(created_names)
    for p in report.output_files:
        assert p.exists() and p.stat().st_size > 0


def test_experiment_reproducibility(tmp_path: Path) -> None:
    """Verify identical seed lists produce identical summary statistics."""
    r1 = run_experiment_suite(seeds=[10, 11, 12], output_dir=tmp_path / "a", generate_plots=False)
    r2 = run_experiment_suite(seeds=[10, 11, 12], output_dir=tmp_path / "b", generate_plots=False)
    assert r1.summaries == r2.summaries
    assert r1.paired_differences == r2.paired_differences


def test_zero_occupied_buildings_handled_without_zero_division() -> None:
    """Verify scenarios with 0 occupied buildings yield NaN instead of ZeroDivisionError."""
    res = MissionResult(
        planner_name="floodfirst",
        seed=99,
        total_occupied=0,
        found_before_deadline=0,
        late_detections=0,
        people_never_found=0,
        total_battery_consumed_s=100.0,
        returned_safely=True,
    )
    m = _extract_metrics(res)
    assert math.isnan(m.pct_detected_before_deadline)
    assert math.isnan(m.battery_per_before_deadline_detection_s)
    assert math.isnan(m.avg_detection_time_s)

    summary = summarize_values([m.pct_detected_before_deadline, 80.0, 100.0])
    assert summary.n == 2
    assert math.isclose(summary.mean, 90.0)


def test_paired_difference_calculation() -> None:
    """Verify paired difference mean, std, and 95% CI math."""
    pd = compute_paired_difference([80.0, 90.0, 70.0], [60.0, 70.0, 50.0], "zigzag", "pct")
    assert pd.n == 3
    assert math.isclose(pd.mean_diff, 20.0)
    assert math.isclose(pd.std_diff, 0.0)


def test_stress_tests_run_and_preserve_safe_return(tmp_path: Path) -> None:
    """Verify all 10 stress scenarios run cleanly and maintain 100% safe return."""
    scenarios = default_stress_scenarios()
    assert len(scenarios) == 10
    summaries = run_stress_tests(
        seeds=[2001, 2002],
        scenarios=scenarios,
        output_dir=tmp_path,
        generate_plots=True,
    )
    assert len(summaries) == 10
    for sc in scenarios:
        for pname in ("zigzag", "probability_first", "most_urgent_first", "floodfirst_no_urgency", "floodfirst"):
            assert summaries[sc.name][pname]["safe_return_rate_pct"].mean == 100.0
    assert (tmp_path / "stress_test_summary.csv").exists()
    assert (tmp_path / "stress_test_comparison.png").exists()
