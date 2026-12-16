"""Secondary screens for FloodFirst: Analytics, Experiments (threaded), and Settings."""

from dataclasses import replace
import threading
from typing import Dict, List, Optional, Tuple
import pygame

from config import SimConfig
from experiments import ExperimentReport, run_experiment_suite
from planners import ALL_PLANNER_NAMES
from simulate import EventType
from ui import theme
from ui.charts import draw_bar_chart, draw_line_chart
from ui.components import Button, draw_panel, draw_progress_bar


class AnalyticsScreen:
    """Single-mission analytics screen with 6 data-driven performance charts."""

    def draw(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        fonts: theme.ThemeFonts,
        playback,
        has_run: bool,
    ) -> None:
        draw_panel(surface, rect, "Single-Mission Analytics (Completed Simulation Log)", fonts)
        if not has_run or playback is None:
            surface.blit(
                fonts.body.render("Run or step through a mission on the Simulation screen to view analytics.", True, theme.TEXT_SECONDARY),
                (rect.x + 20, rect.y + 54),
            )
            return

        res = playback.result
        y_top = rect.y + 44
        summary = (
            f"Planner: {res.planner_name}  |  Seed: {res.seed}  |  "
            f"Timely: {res.found_before_deadline}/{res.total_occupied}  |  "
            f"Late: {res.late_detections}  |  Missed: {res.people_never_found}  |  "
            f"Inspected: {res.buildings_visited}  |  "
            f"Avg Det Time: {f'{res.average_detection_time_s:.1f}s' if res.average_detection_time_s is not None else 'N/A'}  |  "
            f"Dist: {res.total_distance_m:.0f}m  |  Batt: {res.total_battery_consumed_s:.0f}s  |  "
            f"Safe Return: {'100%' if res.returned_safely else '0%'}"
        )
        surface.blit(fonts.body.render(summary, True, theme.CYAN), (rect.x + 16, y_top))

        # Build time-series from actual MissionResult.events
        det_pts: List[Tuple[float, float]] = [(0.0, 0.0)]
        insp_pts: List[Tuple[float, float]] = [(0.0, 0.0)]
        water_pts: List[Tuple[float, float]] = []
        batt_pts: List[Tuple[float, float]] = [(0.0, 100.0)]
        det_count = 0
        insp_count = 0
        for ev in res.events:
            if ev.event_type == EventType.SCAN_COMPLETED:
                insp_count += 1
                insp_pts.append((ev.time_s, float(insp_count)))
            elif ev.event_type in (EventType.PERSON_DETECTED, EventType.LATE_DETECTION):
                det_count += 1
                pct = 100.0 * det_count / max(1, res.total_occupied)
                det_pts.append((ev.time_s, pct))
            if "battery_remaining_s" in ev.details:
                batt_pct = 100.0 * float(ev.details["battery_remaining_s"]) / playback.config.battery_capacity_s
                batt_pts.append((ev.time_s, batt_pct))

        t_max = max(1.0, res.mission_duration_s)
        for i in range(25):
            st = (i / 24.0) * t_max
            w_val, _ = playback._water_at(st)
            water_pts.append((st, w_val))

        # Elevation buckets for detections
        low_det = mid_det = high_det = 0
        for r in res.observation_records:
            if r.detected:
                elev = playback.world.get_building_belief(r.building_id).ground_elevation
                if elev < 1.5:
                    low_det += 1
                elif elev < 2.8:
                    mid_det += 1
                else:
                    high_det += 1

        # 3x2 grid of charts
        pad = 12
        gx0 = rect.x + 16
        gy0 = y_top + 28
        cw = (rect.width - 32 - pad * 2) // 3
        ch = (rect.bottom - gy0 - 16 - pad) // 2

        draw_line_chart(surface, pygame.Rect(gx0, gy0, cw, ch), fonts, "1. Detection Rate Over Time (%)", [("Det %", det_pts, theme.SUCCESS_GREEN)], x_label="Time (s)", y_min=0.0, y_max=100.0)
        draw_line_chart(surface, pygame.Rect(gx0 + cw + pad, gy0, cw, ch), fonts, "2. Water-Level Progression (m)", [("Water", water_pts, theme.CYAN)], x_label="Time (s)")
        draw_line_chart(surface, pygame.Rect(gx0 + (cw + pad) * 2, gy0, cw, ch), fonts, "3. Buildings Inspected Over Time", [("Inspected", insp_pts, theme.PRIMARY_BLUE)], x_label="Time (s)", y_min=0.0)

        gy1 = gy0 + ch + pad
        draw_bar_chart(surface, pygame.Rect(gx0, gy1, cw, ch), fonts, "4. Timely vs. Late vs. Missed", [("Timely", float(res.found_before_deadline), theme.SUCCESS_GREEN), ("Late", float(res.late_detections), theme.WARNING_AMBER), ("Missed", float(res.people_never_found), theme.CRITICAL_RED)])
        draw_line_chart(surface, pygame.Rect(gx0 + cw + pad, gy1, cw, ch), fonts, "5. Battery Remaining (%)", [("Batt %", batt_pts, theme.WARNING_AMBER)], x_label="Time (s)", y_min=0.0, y_max=100.0)
        draw_bar_chart(surface, pygame.Rect(gx0 + (cw + pad) * 2, gy1, cw, ch), fonts, "6. Detections by Ground Elevation", [("Low <1.5m", float(low_det), theme.CRITICAL_RED), ("Mid", float(mid_det), theme.WARNING_AMBER), ("High >=2.8m", float(high_det), theme.SUCCESS_GREEN)])


class ExperimentsScreen:
    """Multi-scenario experiment runner (background thread) and comparison table."""

    SEED_COUNTS: Tuple[int, ...] = (5, 25, 50, 100, 500)

    def __init__(self) -> None:
        self.count_idx: int = 1  # 25 default for quick interactive runs
        self.start_seed: int = 1001
        self.running: bool = False
        self.status_msg: str = "Idle — select scenario count and click Run Experiments."
        self.report: Optional[ExperimentReport] = None
        self.buttons: List[Button] = []
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    @property
    def num_scenarios(self) -> int:
        return self.SEED_COUNTS[self.count_idx]

    def start_experiments(self, config: SimConfig) -> None:
        with self._lock:
            if self.running:
                return
            self.running = True
            n = self.num_scenarios
            self.status_msg = f"Running {n} scenarios across all 5 planners in background..."

        def _worker() -> None:
            try:
                seeds = list(range(self.start_seed, self.start_seed + n))
                rep = run_experiment_suite(seeds=seeds, config=config, generate_plots=True)
                with self._lock:
                    self.report = rep
                    self.status_msg = f"Completed {n} scenarios in {rep.elapsed_seconds:.2f}s. Saved CSVs & PNGs to results/."
            except Exception as exc:
                with self._lock:
                    self.status_msg = f"Experiment error: {exc}"
            finally:
                with self._lock:
                    self.running = False

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def handle_click(self, pos: Tuple[int, int], config: SimConfig) -> bool:
        for btn in self.buttons:
            if btn.hit_test(pos):
                if btn.action == "exp_count":
                    self.count_idx = (self.count_idx + 1) % len(self.SEED_COUNTS)
                elif btn.action == "exp_run":
                    self.start_experiments(config)
                return True
        return False

    def draw(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        fonts: theme.ThemeFonts,
        hover_pos: Tuple[int, int],
    ) -> None:
        draw_panel(surface, rect, "Multi-Scenario Planner Comparison (Background Worker)", fonts)
        x = rect.x + 16
        y = rect.y + 44

        with self._lock:
            is_running = self.running
            status = self.status_msg
            rep = self.report

        self.buttons = [
            Button(pygame.Rect(x, y, 160, 30), f"Scenarios: {self.num_scenarios}", "exp_count", enabled=not is_running),
            Button(pygame.Rect(x + 172, y, 170, 30), "Running..." if is_running else "Run Experiments", "exp_run", primary=True, enabled=not is_running),
        ]
        for btn in self.buttons:
            btn.draw(surface, fonts.body, hovered=btn.rect.collidepoint(hover_pos))

        surface.blit(fonts.body.render(status, True, theme.CYAN if is_running else theme.TEXT_SECONDARY), (x + 360, y + 6))
        y += 46

        if rep is None:
            surface.blit(
                fonts.body.render("No multi-scenario experiment run yet. Single simulations cannot establish statistical superiority.", True, theme.TEXT_MUTED),
                (x, y + 10),
            )
            return

        # Comparison Table
        cols = ["Metric", "Zigzag", "Prob-First", "Urgent-First", "FF No-Urg", "Full FF"]
        col_w = (rect.width - 32) // len(cols)
        for ci, cname in enumerate(cols):
            surface.blit(fonts.heading.render(cname, True, theme.CYAN), (x + ci * col_w, y))
        y += 24
        pygame.draw.line(surface, theme.BORDER, (x, y), (rect.right - 16, y), 1)
        y += 8

        table_rows = [
            ("Timely Det. % (95% CI)", "pct_detected_before_deadline", "{:.1f}%"),
            ("Late Detections", "late_detections", "{:.2f}"),
            ("Missed Occupied", "people_never_found", "{:.2f}"),
            ("Avg Det. Time (s)", "avg_detection_time_s", "{:.1f}"),
            ("Buildings Inspected", "buildings_visited", "{:.1f}"),
            ("Distance (m)", "total_distance_m", "{:.0f}"),
            ("Battery Used (s)", "total_battery_consumed_s", "{:.0f}"),
            ("Safe Return %", "safe_return_rate_pct", "{:.1f}%"),
        ]
        for label, key, fmt in table_rows:
            surface.blit(fonts.small.render(label, True, theme.TEXT_SECONDARY), (x, y))
            for pi, pname in enumerate(ALL_PLANNER_NAMES):
                s = rep.summaries[pname][key]
                val_s = fmt.format(s.mean) if s.n > 0 else "N/A"
                if key == "pct_detected_before_deadline" and s.n > 1:
                    val_s += f" (±{s.ci95_high - s.mean:.1f})"
                surface.blit(fonts.mono.render(val_s, True, theme.TEXT_PRIMARY), (x + (pi + 1) * col_w, y))
            y += 24

        # Bar chart below table
        chart_rect = pygame.Rect(x, y + 16, rect.width - 32, max(140, rect.bottom - y - 30))
        bars = [
            (pname.replace("_", " "), rep.summaries[pname]["pct_detected_before_deadline"].mean, theme.SUCCESS_GREEN if pname == "floodfirst" else theme.PRIMARY_BLUE)
            for pname in ALL_PLANNER_NAMES
        ]
        draw_bar_chart(surface, chart_rect, fonts, f"Before-Deadline Detection % ({len(rep.seeds)} Scenarios)", bars, y_max=100.0)


class SettingsScreen:
    """Editable scenario & simulation settings with clean Apply & Reset."""

    def __init__(self, config: SimConfig, seed: int) -> None:
        self.draft_config: SimConfig = config
        self.draft_seed: int = seed
        self.buttons: List[Button] = []

    def handle_click(self, pos: Tuple[int, int], map_view) -> Optional[Tuple[SimConfig, int]]:
        """Handle button clicks; returns `(new_config, new_seed)` when Apply is pressed."""
        for btn in self.buttons:
            if btn.hit_test(pos):
                act = btn.action
                if act == "set_seed_dec":
                    self.draft_seed = max(0, self.draft_seed - 1)
                elif act == "set_seed_inc":
                    self.draft_seed += 1
                elif act == "set_bld_dec":
                    self.draft_config = replace(self.draft_config, num_buildings=max(5, self.draft_config.num_buildings - 5))
                elif act == "set_bld_inc":
                    self.draft_config = replace(self.draft_config, num_buildings=min(200, self.draft_config.num_buildings + 5))
                elif act == "set_k_dec":
                    self.draft_config = replace(self.draft_config, water_rise_rate_m_per_s=max(0.0, round(self.draft_config.water_rise_rate_m_per_s - 0.001, 4)))
                elif act == "set_k_inc":
                    self.draft_config = replace(self.draft_config, water_rise_rate_m_per_s=min(0.02, round(self.draft_config.water_rise_rate_m_per_s + 0.001, 4)))
                elif act == "set_d_dec":
                    self.draft_config = replace(self.draft_config, camera_detection_prob=max(0.1, round(self.draft_config.camera_detection_prob - 0.05, 2)))
                elif act == "set_d_inc":
                    self.draft_config = replace(self.draft_config, camera_detection_prob=min(1.0, round(self.draft_config.camera_detection_prob + 0.05, 2)))
                elif act == "set_grid":
                    map_view.show_grid = not map_view.show_grid
                elif act == "set_elev":
                    map_view.show_elevation = not map_view.show_elevation
                elif act == "set_apply":
                    return (self.draft_config, self.draft_seed)
        return None

    def draw(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        fonts: theme.ThemeFonts,
        map_view,
        hover_pos: Tuple[int, int],
    ) -> None:
        draw_panel(surface, rect, "Simulation & Visual Settings", fonts)
        x = rect.x + 24
        y = rect.y + 52
        self.buttons = []

        rows = [
            ("Scenario Seed", f"{self.draft_seed}", "set_seed_dec", "set_seed_inc"),
            ("Number of Buildings", f"{self.draft_config.num_buildings}", "set_bld_dec", "set_bld_inc"),
            ("Water-Rise Rate (m/s)", f"{self.draft_config.water_rise_rate_m_per_s:.4f}", "set_k_dec", "set_k_inc"),
            ("Camera Detection Prob (d)", f"{self.draft_config.camera_detection_prob:.2f}", "set_d_dec", "set_d_inc"),
        ]
        for label, val, dec_act, inc_act in rows:
            surface.blit(fonts.body.render(label, True, theme.TEXT_PRIMARY), (x, y + 6))
            self.buttons.append(Button(pygame.Rect(x + 260, y, 32, 28), "-", dec_act))
            val_r = pygame.Rect(x + 300, y, 90, 28)
            pygame.draw.rect(surface, theme.INPUT_BG, val_r, border_radius=4)
            surface.blit(fonts.mono.render(val, True, theme.CYAN), (val_r.x + 14, val_r.y + 7))
            self.buttons.append(Button(pygame.Rect(x + 398, y, 32, 28), "+", inc_act))
            y += 42

        y += 10
        self.buttons.append(Button(pygame.Rect(x, y, 160, 32), f"Show Grid: {'ON' if map_view.show_grid else 'OFF'}", "set_grid", active=map_view.show_grid))
        self.buttons.append(Button(pygame.Rect(x + 174, y, 180, 32), f"Show Elevation: {'ON' if map_view.show_elevation else 'OFF'}", "set_elev", active=map_view.show_elevation))
        y += 52
        self.buttons.append(Button(pygame.Rect(x, y, 220, 36), "Apply & Reset Scenario", "set_apply", primary=True))

        for btn in self.buttons:
            btn.draw(surface, fonts.body, hovered=btn.rect.collidepoint(hover_pos))
