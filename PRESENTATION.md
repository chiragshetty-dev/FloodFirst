# FloodFirst — Project Presentation Material

## 1. Problem Statement
During urban or village flooding, an autonomous search drone has limited battery life and limited mission time before rising water reaches dangerous levels at low-lying refuges. Standard area-sweeping or probability-only strategies waste flight time on safe or empty locations while urgent buildings submerge.

## 2. Motivation
- Covering the most ground area is not the same as finding the most stranded people before their danger deadlines.
- Search decisions must jointly weigh **occupancy likelihood (`p`)**, **camera detection (`d`)**, **flood urgency**, **travel + scan time**, and **safe return-to-base battery constraints**.

## 3. Existing Approaches
- **Spatial Sweeps (Zigzag)**: Systematic coverage, blind to occupancy likelihood and flood deadlines.
- **Probability-First**: Targets high-`p` buildings, ignoring distance and urgency.
- **Urgency-First**: Targets earliest deadlines, wasting time on low-probability or already-expired sites.
- **Efficiency-Only (`p * d / time`)**: Maximizes short-term detection rate, ignoring impending submergence.

## 4. Proposed System (FloodFirst)
A modular Python simulation that:
- Strictly separates hidden ground truth (`BuildingTruth`) from planner belief (`BuildingBelief`).
- Updates beliefs after imperfect camera scans (`d = 0.8`) via Bayes' rule.
- Uses a deadline-aware greedy scoring rule (`p * d * urgency / (travel_time + scan_time)`) with hard deadline and round-trip battery/mission-time feasibility filters.

## 5. System Architecture
- **Core Simulation**: `config.py`, `world.py`, `drone.py`, `camera.py`, `belief.py`, `planners.py`, `simulate.py`.
- **Visualization**: `view.py` (Pygame dashboard replaying `Simulator` events; zero duplicated logic; side-by-side Zigzag vs. FloodFirst demo; post-mission truth reveal).
- **Evaluation**: `experiments.py` (500-seed paired comparisons, 95% CIs, 10 stress-test regimes, CSV + Matplotlib outputs).

## 6. Algorithm (Full FloodFirst)
1. Exclude already-inspected buildings.
2. Filter out buildings that fail round-trip battery (`20%` reserve) or mission-duration (`2400 s`) constraints.
3. Reject buildings where `current_time + travel_time + scan_time > deadline` (logging urgent rescue alerts).
4. Compute `slack = deadline - (current_time + travel_time + scan_time)` and `urgency = 300 / (300 + slack)`.
5. Select the building maximizing `(p * d * urgency) / (travel_time + scan_time)`.
6. Scan, update belief via Bayes' rule, and re-score remaining candidates.

## 7. Implementation Highlights
- Event-stepped simulator with analytical mid-flight interruption when flood-rise rate `k` changes.
- Deterministic camera randomness keyed by `(seed, building_id, inspection_number)` for fair cross-planner comparison.
- 64 automated `pytest` tests verifying unit math, invariants, no truth leakage, and 100% safe return.

## 8. Experimental Results (500 Independent Scenarios)
- **Full FloodFirst**: `79.60%` before-deadline detection (`0.000` late detections, `585.21 s` avg detection time, `92.92 s` battery per timely find).
- **Paired Gains**: `+10.83%` over `zigzag`, `+10.17%` over `probability_first`, `+4.51%` over `floodfirst_no_urgency`.
- **Stress Tests**: Under `rapid_water_rise` (`56.95%` vs. `5.33%` for `most_urgent_first`) and `very_short_deadlines` (`51.24%` vs. `0.00%`), deadline feasibility filtering prevents catastrophic wasted sorties. Under `dense_village` (`100` buildings), `floodfirst_no_urgency` (`53.05%`) slightly edges out `floodfirst` (`52.44%`), motivating future multi-step lookahead.

## 9. Limitations
- Software simulation only (not real hardware, PX4, or Gazebo).
- Uniform flat-plane flood model; probabilistic camera (`d = 0.8, f = 0`), not computer vision.
- Simulated occupancy estimates; detection does not model physical rescue; does not prove real-world drone safety.

## 10. Future Scope
- Per-building variable camera detection probability `d_i`.
- Spatially varying floodwater & correlated terrain.
- Multi-step tour planning for dense time-starved scenarios and multi-drone coordination.
