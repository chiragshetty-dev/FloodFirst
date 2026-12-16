# FloodFirst

**FloodFirst** is a Python-based autonomous search-drone simulation over a flooded village, designed to evaluate deadline-aware target selection under rising floodwater, imperfect camera detection, and limited battery capacity.

---

## 1. Problem Statement

During a village flood, covering the largest ground area or inspecting the highest-probability buildings first is not the same as finding the most stranded people in time. A drone can spend its limited battery searching empty buildings or high ground while a low-lying building is about to reach its danger threshold.

## 2. Project Objectives

- Simulate a flooded village with separated **hidden ground truth** and **planner belief** states.
- Model drone kinematics, energy consumption, protected battery reserve, battery replacement, and mission duration limits.
- Model an imperfect probabilistic camera with Bayesian belief updates.
- Implement and compare **Full FloodFirst** against four baseline planners on identical seeded scenarios.
- Visualize missions interactively in Pygame without duplicating simulation logic.
- Quantify performance across 500 independent scenarios and 10 stress-test regimes with paired 95% confidence intervals.

## 3. System Architecture

FloodFirst follows a strict modular layering with zero circular imports and zero truth leakage:

- `config.py` — Immutable `SimConfig` dataclass holding all shared constants.
- `world.py` — `500 m × 500 m` (`50 × 50` grid, `10 m` cells) terrain, buildings (`BuildingTruth` vs. truth-free `BuildingBelief`), piecewise flood model, and deadline calculations.
- `drone.py` — Euclidean kinematics, energy/time accounting, protected 20% reserve, and 120 s battery swaps.
- `camera.py` — Deterministic, visit-order-independent probabilistic camera (`SeedSequence([seed, building_id, inspection_number])`).
- `belief.py` — Bayesian probability updates and observation logging.
- `planners.py` — All five truth-blind planners and non-duplicating `AlertState` tracking.
- `simulate.py` — Headless event-stepped mission loop, mid-flight rate-change interruption, and `MissionResult`.
- `view.py` — Pygame dashboard replaying/interpolating `Simulator` output (single-mission and side-by-side comparison modes, plus post-mission truth reveal).
- `experiments.py` — Multi-seed paired evaluation, stress-test suite, CSV export, and Matplotlib charts.
- `main.py` — Unified CLI entry point.

## 4. Technologies Used

- **Python 3.14** (`.venv`)
- **NumPy** (`>=1.26,<3.0`)
- **Pygame Community Edition (`pygame-ce`)** (`>=2.5,<3.0`)
- **Matplotlib** (`>=3.8,<4.0`)
- **pytest** (`>=8.0,<10.0`)

## 5. Installation Instructions

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 6. How to Run the Simulation

- **Startup check**:
  ```powershell
  .\.venv\Scripts\python.exe main.py
  ```
- **Headless single mission (with full timestamped event log)**:
  ```powershell
  .\.venv\Scripts\python.exe main.py --run-mission --planner floodfirst --seed 42 --show-log
  ```
- **Interactive Pygame dashboard**:
  ```powershell
  .\.venv\Scripts\python.exe main.py --gui --planner floodfirst --seed 42
  ```
- **Side-by-side comparison (Zigzag vs. Full FloodFirst)**:
  ```powershell
  .\.venv\Scripts\python.exe main.py --compare --seed 42
  ```

## 7. How to Run Experiments & Tests

- **Run all unit and integration tests**:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- **Run 500-seed paired evaluation** (saves CSVs and Matplotlib PNGs to `results/`):
  ```powershell
  .\.venv\Scripts\python.exe main.py --run-experiments --num-seeds 500
  ```

## 8. Planners Compared

All five planners share identical physical battery, safe-return, mission-duration, and Version 1 one-inspection-per-building constraints:

1. **Zigzag (`zigzag`)**: Fixed row-by-row alternating spatial sweep; skips physically infeasible buildings without ranking by `p` or `deadline`.
2. **Probability-first (`probability_first`)**: Selects the physically feasible uninspected building with highest `current_p`.
3. **Most-urgent-first (`most_urgent_first`)**: Selects the physically feasible building (`p >= 0.05`) with the earliest `deadline`, without filtering out already-expired deadlines.
4. **FloodFirst without urgency (`floodfirst_no_urgency`)**: Maximizes `(p * d) / (travel_time + scan_time)` without deadline filtering.
5. **Full FloodFirst (`floodfirst`)**: Rejects buildings whose scan cannot finish before `deadline`, then maximizes `(p * d * urgency) / (travel_time + scan_time)`.

## 9. Mathematical Formulas

- **Floodwater level**: $\text{water\_level}(t) = W_{\text{ref}} + k \cdot (t - t_{\text{ref}})$
- **Danger deadline** ($H_i = \text{ground}_i + \text{refuge}_i - m$):
  - $\text{deadline}_i = t_{\text{ref}}$ if $H_i \le W_{\text{ref}}$
  - $\text{deadline}_i = t_{\text{ref}} + \dfrac{H_i - W_{\text{ref}}}{k}$ if $H_i > W_{\text{ref}}$ and $k > 0$
  - $\text{deadline}_i = \infty$ if $H_i > W_{\text{ref}}$ and $k = 0$
- **Drone round-trip feasibility**:
  $$t_{\text{to}} + T_{\text{scan}} + t_{\text{back}} \le B_{\text{remaining}} - B_{\text{reserve}} \quad \text{AND} \quad t_{\text{now}} + t_{\text{to}} + T_{\text{scan}} + t_{\text{back}} \le T_{\text{mission}}$$
- **Bayesian belief update** ($d = 0.8$, $f = 0$):
  $$p_{\text{new}} = \frac{p (1 - d)}{1 - p d} \quad (\text{on negative scan}), \qquad p_{\text{new}} = 1.0 \quad (\text{on positive scan})$$
- **Full FloodFirst score** ($U = 300\text{ s}$):
  $$\text{slack} = \text{deadline} - (t_{\text{now}} + t_{\text{to}} + T_{\text{scan}}), \quad \text{urgency} = \frac{U}{U + \text{slack}}, \quad \text{score} = \frac{p \cdot d \cdot \text{urgency}}{t_{\text{to}} + T_{\text{scan}}}$$

## 10. Experimental Methodology & Results

- **500 independent evaluation scenarios** (`seeds 1001..1500`), separate from tuning seeds (`1..100`), using common random numbers per `(seed, building_id, inspection_number)`.
- **500-seed Before-Deadline Detection (%)**:
  - `zigzag`: `68.77%` (`95% CI [67.83, 69.72]`), avg detection `795.32 s`, `2.210` late/run
  - `probability_first`: `69.43%` (`95% CI [68.54, 70.32]`), avg detection `723.29 s`, `2.126` late/run
  - `floodfirst_no_urgency`: `75.09%` (`95% CI [74.22, 75.96]`), avg detection `493.49 s`, `0.976` late/run
  - `floodfirst`: `79.60%` (`95% CI [78.80, 80.40]`), avg detection `585.21 s`, `0.000` late/run
  - `most_urgent_first`: `79.93%` (`95% CI [79.14, 80.72]`), avg detection `1004.32 s`, `0.006` late/run
- **Safe return rate**: `100.00%` across all planners and all 500 scenarios.
- **Stress tests**: Across 10 stress regimes (`50` seeds each), `floodfirst` achieves the largest gains under `rapid_water_rise` (`56.95%` vs. `5.33%` for `most_urgent_first`), `very_short_deadlines` (`51.24%` vs. `0.00%`), `low_battery` (`79.81%`), and `inaccurate_beliefs_slow_drone` (`74.19%`).

## 11. Explicit Limitations

- **FloodFirst is a software simulation**, not a hardware or field-tested rescue system.
- **The initial flood model is simplified**: water rises uniformly across the map without currents, drainage, or terrain-blocked flow.
- **The camera is probabilistic (`d = 0.8`, `f = 0`)**, not a real computer-vision detector operating on aerial imagery.
- **Detection is not equivalent to rescue**: locating stranded people does not model boat dispatch, extraction, or medical triage.
- **The simulation does not establish real-world drone safety**, wind/weather tolerance, or regulatory compliance.
- **Occupancy probabilities are simulated estimates**, not verified real-world census or emergency-call measurements.

## 12. Future Scope

- Per-building variable camera detection probability (`d_i` varying by tree cover, smoke, or lighting).
- Correlated terrain and spatially varying floodwater propagation.
- Multi-step lookahead / tour optimization for dense, time-starved villages.
- Multi-drone coordination and rescue-boat assignment after core single-drone validation.
