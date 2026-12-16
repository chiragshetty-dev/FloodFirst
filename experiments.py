"""Multi-seed experiment runner, paired statistics, and Matplotlib plotting."""

import csv
from dataclasses import dataclass, replace
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence
import matplotlib
import numpy as np

matplotlib.use("Agg")  # Headless backend; never opens a GUI window
import matplotlib.pyplot as plt

from config import DEFAULT_CONFIG, SimConfig
from planners import ALL_PLANNER_NAMES, create_planner
from simulate import MissionResult, Simulator
from world import generate_world


@dataclass(frozen=True)
class RunMetrics:
    """Per-scenario, per-planner evaluation metrics."""

    seed: int
    planner_name: str
    total_occupied: int
    found_before_deadline: int
    pct_detected_before_deadline: float
    avg_detection_time_s: float
    people_never_found: int
    late_detections: int
    battery_per_before_deadline_detection_s: float
    total_battery_consumed_s: float
    safe_return_rate_pct: float
    buildings_visited: int
    total_distance_m: float


@dataclass(frozen=True)
class MetricSummary:
    """Descriptive statistics and 95% confidence interval for a single metric."""

    n: int
    mean: float
    median: float
    std: float
    ci95_low: float
    ci95_high: float


@dataclass(frozen=True)
class PairedDifference:
    """Paired comparison (Full FloodFirst minus Baseline) on identical seeds."""

    baseline_name: str
    metric_name: str
    n: int
    mean_diff: float
    std_diff: float
    ci95_low: float
    ci95_high: float


@dataclass
class ExperimentReport:
    """Complete output of an experiment suite."""

    seeds: List[int]
    elapsed_seconds: float
    runs: List[RunMetrics]
    summaries: Dict[str, Dict[str, MetricSummary]]
    paired_differences: List[PairedDifference]
    output_files: List[Path]


def _extract_metrics(result: MissionResult) -> RunMetrics:
    """Compute all evaluation metrics from a `MissionResult` without zero-division."""
    if result.total_occupied > 0:
        pct_before = 100.0 * result.found_before_deadline / result.total_occupied
    else:
        pct_before = float("nan")

    avg_det = (
        float(result.average_detection_time_s)
        if result.average_detection_time_s is not None
        else float("nan")
    )

    if result.found_before_deadline > 0:
        batt_per_find = result.total_battery_consumed_s / result.found_before_deadline
    else:
        batt_per_find = float("nan")

    return RunMetrics(
        seed=result.seed,
        planner_name=result.planner_name,
        total_occupied=result.total_occupied,
        found_before_deadline=result.found_before_deadline,
        pct_detected_before_deadline=pct_before,
        avg_detection_time_s=avg_det,
        people_never_found=result.people_never_found,
        late_detections=result.late_detections,
        battery_per_before_deadline_detection_s=batt_per_find,
        total_battery_consumed_s=result.total_battery_consumed_s,
        safe_return_rate_pct=100.0 if result.returned_safely else 0.0,
        buildings_visited=result.buildings_visited,
        total_distance_m=result.total_distance_m,
    )


def summarize_values(values: Sequence[float]) -> MetricSummary:
    """Compute mean, median, sample std, and 95% CI ignoring NaN values."""
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    n = int(valid.size)
    if n == 0:
        nan = float("nan")
        return MetricSummary(n=0, mean=nan, median=nan, std=nan, ci95_low=nan, ci95_high=nan)

    mean = float(np.mean(valid))
    median = float(np.median(valid))
    std = float(np.std(valid, ddof=1)) if n > 1 else 0.0
    half_width = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return MetricSummary(
        n=n,
        mean=mean,
        median=median,
        std=std,
        ci95_low=mean - half_width,
        ci95_high=mean + half_width,
    )


def compute_paired_difference(
    floodfirst_vals: Sequence[float],
    baseline_vals: Sequence[float],
    baseline_name: str,
    metric_name: str,
) -> PairedDifference:
    """Compute paired (FloodFirst - Baseline) mean difference and 95% CI."""
    ff = np.asarray(floodfirst_vals, dtype=np.float64)
    bl = np.asarray(baseline_vals, dtype=np.float64)
    mask = (~np.isnan(ff)) & (~np.isnan(bl))
    diffs = ff[mask] - bl[mask]
    n = int(diffs.size)
    if n == 0:
        nan = float("nan")
        return PairedDifference(baseline_name, metric_name, 0, nan, nan, nan, nan)

    mean_d = float(np.mean(diffs))
    std_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    half = 1.96 * std_d / math.sqrt(n) if n > 1 else 0.0
    return PairedDifference(
        baseline_name=baseline_name,
        metric_name=metric_name,
        n=n,
        mean_diff=mean_d,
        std_diff=std_d,
        ci95_low=mean_d - half,
        ci95_high=mean_d + half,
    )


def _save_csvs(
    output_dir: Path,
    runs: List[RunMetrics],
    summaries: Dict[str, Dict[str, MetricSummary]],
    paired: List[PairedDifference],
) -> List[Path]:
    """Write per-run, summary comparison, and paired-difference CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files: List[Path] = []

    per_run_path = output_dir / "per_run_results.csv"
    with per_run_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "seed",
            "planner_name",
            "total_occupied",
            "found_before_deadline",
            "pct_detected_before_deadline",
            "avg_detection_time_s",
            "people_never_found",
            "late_detections",
            "battery_per_before_deadline_detection_s",
            "total_battery_consumed_s",
            "safe_return_rate_pct",
            "buildings_visited",
            "total_distance_m",
        ])
        for r in runs:
            writer.writerow([
                r.seed,
                r.planner_name,
                r.total_occupied,
                r.found_before_deadline,
                f"{r.pct_detected_before_deadline:.4f}",
                f"{r.avg_detection_time_s:.4f}",
                r.people_never_found,
                r.late_detections,
                f"{r.battery_per_before_deadline_detection_s:.4f}",
                f"{r.total_battery_consumed_s:.4f}",
                f"{r.safe_return_rate_pct:.2f}",
                r.buildings_visited,
                f"{r.total_distance_m:.4f}",
            ])
    files.append(per_run_path)

    summary_path = output_dir / "summary_comparison.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["planner_name", "metric", "n", "mean", "median", "std", "ci95_low", "ci95_high"])
        for pname, metrics_map in summaries.items():
            for mname, s in metrics_map.items():
                writer.writerow([
                    pname,
                    mname,
                    s.n,
                    f"{s.mean:.4f}",
                    f"{s.median:.4f}",
                    f"{s.std:.4f}",
                    f"{s.ci95_low:.4f}",
                    f"{s.ci95_high:.4f}",
                ])
    files.append(summary_path)

    paired_path = output_dir / "paired_differences.csv"
    with paired_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["baseline", "metric", "n", "mean_diff", "std_diff", "ci95_low", "ci95_high"])
        for p in paired:
            writer.writerow([
                p.baseline_name,
                p.metric_name,
                p.n,
                f"{p.mean_diff:.4f}",
                f"{p.std_diff:.4f}",
                f"{p.ci95_low:.4f}",
                f"{p.ci95_high:.4f}",
            ])
    files.append(paired_path)

    return files


def _save_charts(
    output_dir: Path,
    summaries: Dict[str, Dict[str, MetricSummary]],
    planners: Sequence[str],
    num_scenarios: int,
) -> List[Path]:
    """Generate Matplotlib comparison bar charts with 95% CI error bars."""
    chart_specs = [
        ("pct_detected_before_deadline", "Before-Deadline Detection (%)", "before_deadline_detection_pct.png"),
        ("avg_detection_time_s", "Average Detection Time (s)", "average_detection_time.png"),
        ("late_detections", "Late Detections (count)", "late_detections.png"),
        ("total_battery_consumed_s", "Total Battery Consumed (s)", "battery_consumption.png"),
        ("buildings_visited", "Buildings Visited (count)", "buildings_visited.png"),
    ]
    labels = [p.replace("_", "\n") for p in planners]
    colors = ["#7f8c8d", "#3498db", "#e67e22", "#9b59b6", "#2ecc71"]
    files: List[Path] = []

    for metric_key, ylabel, filename in chart_specs:
        means = [summaries[p][metric_key].mean for p in planners]
        errs = [
            summaries[p][metric_key].ci95_high - summaries[p][metric_key].mean
            for p in planners
        ]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        x = np.arange(len(planners))
        ax.bar(x, means, yerr=errs, capsize=5, color=colors[: len(planners)], edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} — {num_scenarios} Scenarios (95% CI)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()

        out_path = output_dir / filename
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        files.append(out_path)

    return files


def run_experiment_suite(
    seeds: Optional[Sequence[int]] = None,
    config: SimConfig = DEFAULT_CONFIG,
    output_dir: Path | str = Path("results"),
    generate_plots: bool = True,
) -> ExperimentReport:
    """Run all five planners on identical seeded scenarios and analyze results."""
    t_start = time.perf_counter()
    if seeds is None:
        eval_seeds = list(range(1001, 1001 + config.default_num_eval_seeds))
    else:
        eval_seeds = list(seeds)

    out_path = Path(output_dir)
    runs: List[RunMetrics] = []
    by_planner: Dict[str, List[RunMetrics]] = {p: [] for p in ALL_PLANNER_NAMES}

    for seed in eval_seeds:
        for planner_name in ALL_PLANNER_NAMES:
            world = generate_world(seed=seed, config=config)
            planner = create_planner(planner_name, config=config)
            sim = Simulator(world=world, planner=planner, seed=seed, config=config)
            result = sim.run()
            metrics = _extract_metrics(result)
            runs.append(metrics)
            by_planner[planner_name].append(metrics)

    metric_fields = (
        "pct_detected_before_deadline",
        "avg_detection_time_s",
        "people_never_found",
        "late_detections",
        "battery_per_before_deadline_detection_s",
        "total_battery_consumed_s",
        "safe_return_rate_pct",
        "buildings_visited",
        "total_distance_m",
    )

    summaries: Dict[str, Dict[str, MetricSummary]] = {}
    for planner_name in ALL_PLANNER_NAMES:
        planner_runs = by_planner[planner_name]
        summaries[planner_name] = {
            field: summarize_values([float(getattr(r, field)) for r in planner_runs])
            for field in metric_fields
        }

    paired: List[PairedDifference] = []
    ff_runs = by_planner["floodfirst"]
    for baseline_name in ALL_PLANNER_NAMES:
        if baseline_name == "floodfirst":
            continue
        bl_runs = by_planner[baseline_name]
        for field in ("pct_detected_before_deadline", "avg_detection_time_s", "late_detections"):
            paired.append(
                compute_paired_difference(
                    [float(getattr(r, field)) for r in ff_runs],
                    [float(getattr(r, field)) for r in bl_runs],
                    baseline_name=baseline_name,
                    metric_name=field,
                )
            )

    output_files = _save_csvs(out_path, runs, summaries, paired)
    if generate_plots:
        output_files.extend(_save_charts(out_path, summaries, ALL_PLANNER_NAMES, len(eval_seeds)))

    elapsed = time.perf_counter() - t_start
    return ExperimentReport(
        seeds=eval_seeds,
        elapsed_seconds=elapsed,
        runs=runs,
        summaries=summaries,
        paired_differences=paired,
        output_files=output_files,
    )


@dataclass(frozen=True)
class StressScenario:
    """Named stress-test configuration overriding `DEFAULT_CONFIG`."""

    name: str
    config: SimConfig
    belief_noise_std: float = 0.0
    belief_bias: float = 0.0


def default_stress_scenarios(base_config: SimConfig = DEFAULT_CONFIG) -> List[StressScenario]:
    """Return the 10 stress-test scenarios covering all simulation parameters."""
    return [
        StressScenario(
            name="slow_water_rise",
            config=replace(base_config, water_rise_rate_m_per_s=0.0005),
        ),
        StressScenario(
            name="rapid_water_rise",
            config=replace(
                base_config,
                initial_water_level_m=2.0,
                water_rise_rate_m_per_s=0.006,
            ),
        ),
        StressScenario(
            name="weak_camera",
            config=replace(base_config, camera_detection_prob=0.4),
        ),
        StressScenario(
            name="strong_camera",
            config=replace(base_config, camera_detection_prob=0.95),
        ),
        StressScenario(
            name="low_battery",
            config=replace(base_config, battery_capacity_s=400.0),
        ),
        StressScenario(
            name="high_battery",
            config=replace(base_config, battery_capacity_s=2400.0),
        ),
        StressScenario(
            name="dense_village",
            config=replace(base_config, num_buildings=100, mission_duration_s=1800.0),
        ),
        StressScenario(
            name="sparse_village",
            config=replace(base_config, num_buildings=12),
        ),
        StressScenario(
            name="inaccurate_beliefs_slow_drone",
            config=replace(
                base_config,
                drone_speed_m_per_s=8.0,
                scan_duration_s=25.0,
            ),
            belief_noise_std=0.30,
            belief_bias=-0.15,
        ),
        StressScenario(
            name="very_short_deadlines",
            config=replace(
                base_config,
                initial_water_level_m=2.5,
                water_rise_rate_m_per_s=0.005,
                safety_margin_m=1.0,
                mission_duration_s=1200.0,
            ),
        ),
    ]


def _apply_belief_perturbation(
    world,
    seed: int,
    noise_std: float,
    bias: float,
) -> None:
    """Perturb planner-visible probabilities without altering hidden truth."""
    if noise_std == 0.0 and bias == 0.0:
        return
    rng = np.random.default_rng(seed + 100000)
    for b in world.get_planner_buildings():
        noise = float(rng.normal(0.0, noise_std)) if noise_std > 0.0 else 0.0
        perturbed = float(np.clip(b.initial_p + bias + noise, 0.01, 0.99))
        world.set_building_belief(b.building_id, perturbed, inspected=False, found=False)


def run_stress_tests(
    seeds: Optional[Sequence[int]] = None,
    scenarios: Optional[Sequence[StressScenario]] = None,
    output_dir: Path | str = Path("results"),
    generate_plots: bool = True,
) -> Dict[str, Dict[str, Dict[str, MetricSummary]]]:
    """Run all five planners across stress-test scenarios and save summary CSV/plot."""
    eval_seeds = list(seeds) if seeds is not None else list(range(2001, 2101))
    stress_list = list(scenarios) if scenarios is not None else default_stress_scenarios()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    metric_fields = (
        "pct_detected_before_deadline",
        "late_detections",
        "people_never_found",
        "total_battery_consumed_s",
        "safe_return_rate_pct",
    )

    all_summaries: Dict[str, Dict[str, Dict[str, MetricSummary]]] = {}
    csv_path = out_path / "stress_test_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "scenario",
            "planner_name",
            "n",
            "pct_before_deadline_mean",
            "late_detections_mean",
            "people_never_found_mean",
            "total_battery_consumed_s_mean",
            "safe_return_rate_pct",
        ])

        for sc in stress_list:
            by_planner: Dict[str, List[RunMetrics]] = {p: [] for p in ALL_PLANNER_NAMES}
            for seed in eval_seeds:
                for pname in ALL_PLANNER_NAMES:
                    world = generate_world(seed=seed, config=sc.config)
                    _apply_belief_perturbation(world, seed, sc.belief_noise_std, sc.belief_bias)
                    planner = create_planner(pname, config=sc.config)
                    result = Simulator(world=world, planner=planner, seed=seed, config=sc.config).run()
                    by_planner[pname].append(_extract_metrics(result))

            all_summaries[sc.name] = {}
            for pname in ALL_PLANNER_NAMES:
                pruns = by_planner[pname]
                smap = {
                    field: summarize_values([float(getattr(r, field)) for r in pruns])
                    for field in metric_fields
                }
                all_summaries[sc.name][pname] = smap
                writer.writerow([
                    sc.name,
                    pname,
                    smap["pct_detected_before_deadline"].n,
                    f"{smap['pct_detected_before_deadline'].mean:.4f}",
                    f"{smap['late_detections'].mean:.4f}",
                    f"{smap['people_never_found'].mean:.4f}",
                    f"{smap['total_battery_consumed_s'].mean:.4f}",
                    f"{smap['safe_return_rate_pct'].mean:.2f}",
                ])

    if generate_plots:
        sc_names = [sc.name for sc in stress_list]
        x = np.arange(len(sc_names))
        width = 0.16
        fig, ax = plt.subplots(figsize=(13, 5.5))
        for idx, pname in enumerate(ALL_PLANNER_NAMES):
            vals = [
                all_summaries[s][pname]["pct_detected_before_deadline"].mean
                for s in sc_names
            ]
            ax.bar(x + (idx - 2) * width, vals, width=width, label=pname)
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("_", "\n") for s in sc_names], fontsize=8)
        ax.set_ylabel("Before-Deadline Detection (%)")
        ax.set_title(f"Stress-Test Comparison ({len(eval_seeds)} seeds/scenario)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_path / "stress_test_comparison.png", dpi=150)
        plt.close(fig)

    return all_summaries
