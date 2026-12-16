"""Simulation screen panels: Mission Overview, Planner Control, Alerts, Building Details, Bottom Progress."""

import math
from typing import Dict, List, Optional, Tuple
import pygame

from config import SimConfig
from planners import ALL_PLANNER_NAMES
from ui import theme
from ui.charts import draw_line_chart
from ui.components import Button, Dropdown, draw_badge, draw_panel, draw_progress_bar


PLANNER_DESCRIPTIONS: Dict[str, str] = {
    "zigzag": "Fixed row-by-row spatial sweep; ignores p & deadlines.",
    "probability_first": "Picks highest current occupancy belief p.",
    "most_urgent_first": "Picks earliest deadline (p >= 0.05); allows late finds.",
    "floodfirst_no_urgency": "Scores (p * d) / (travel + scan); no deadline filter.",
    "floodfirst": "Rejects impossible deadlines; maximizes p*d*urgency/time.",
}

ALERT_FILTERS: Tuple[str, ...] = (
    "ALL",
    "EXPIRED",
    "DEADLINE_INFEASIBLE",
    "TEMPORARILY_PHYSICALLY_INFEASIBLE",
    "FOUND",
)

ALERT_SHORT_LABELS: Dict[str, str] = {
    "ALL": "All",
    "EXPIRED": "Expired",
    "DEADLINE_INFEASIBLE": "At Risk",
    "TEMPORARILY_PHYSICALLY_INFEASIBLE": "Battery",
    "FOUND": "Found",
}


class SimulationPanels:
    """Manages controls and rendering for Left, Right, and Bottom Simulation panels."""

    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.planner_dropdown = Dropdown(
            rect=pygame.Rect(0, 0, 200, 30),
            options=list(ALL_PLANNER_NAMES),
            selected_index=ALL_PLANNER_NAMES.index("floodfirst"),
        )
        self.alert_filter: str = "ALL"
        self.control_buttons: List[Button] = []
        self.filter_buttons: List[Button] = []
        self.alert_row_rects: List[Tuple[pygame.Rect, int]] = []
        self.scrubber_rect: pygame.Rect = pygame.Rect(0, 0, 100, 10)

    def draw_left_panel(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        fonts: theme.ThemeFonts,
        snap,
        planner_name: str,
        running: bool,
        speed: float,
        reveal_truth: bool,
        hover_pos: Tuple[int, int],
    ) -> None:
        draw_panel(surface, rect, "Mission Overview & Controls", fonts)
        x = rect.x + 14
        w = rect.width - 28
        y = rect.y + 44

        # Time & Battery progress bars
        surface.blit(
            fonts.body.render(f"Time: {snap.time_s:.1f} / {self.config.mission_duration_s:.0f} s", True, theme.TEXT_PRIMARY),
            (x, y),
        )
        draw_progress_bar(surface, pygame.Rect(x, y + 20, w, 9), snap.time_s / self.config.mission_duration_s, theme.CYAN)
        y += 38

        batt_s = (snap.battery_pct / 100.0) * self.config.battery_capacity_s
        batt_col = theme.SUCCESS_GREEN if snap.battery_pct > 25.0 else theme.WARNING_AMBER
        surface.blit(
            fonts.body.render(f"Battery: {snap.battery_pct:.1f}% ({batt_s:.0f} s)", True, theme.TEXT_PRIMARY),
            (x, y),
        )
        draw_progress_bar(
            surface, pygame.Rect(x, y + 20, w, 9), snap.battery_pct / 100.0,
            batt_col, marker_fraction=self.config.battery_reserve_fraction,
        )
        y += 38

        telemetry = [
            ("Water Level", f"{snap.water_level_m:.2f} m (+{snap.water_rise_rate_m_per_s:.4f}/s)"),
            ("Drone Pos", f"({snap.drone_pos[0]:.1f}, {snap.drone_pos[1]:.1f}) m"),
            ("Drone State", snap.drone_status),
            ("Inspected", f"{snap.buildings_searched} / {self.config.num_buildings}"),
            ("Detected", f"{snap.people_detected} (Late: {snap.late_detections})"),
        ]
        for lbl, val in telemetry:
            surface.blit(fonts.small.render(lbl, True, theme.TEXT_SECONDARY), (x, y))
            val_s = fonts.mono.render(val, True, theme.TEXT_PRIMARY)
            surface.blit(val_s, (rect.right - 14 - val_s.get_width(), y))
            y += 20

        # Planner Control Section
        y += 8
        pygame.draw.line(surface, theme.BORDER, (x, y), (rect.right - 14, y), 1)
        y += 8
        surface.blit(fonts.heading.render("Planner Control", True, theme.TEXT_PRIMARY), (x, y))
        y += 24

        can_switch = snap.time_s <= 1e-6 and not running
        self.planner_dropdown.enabled = can_switch
        self.planner_dropdown.selected_index = ALL_PLANNER_NAMES.index(planner_name)
        self.planner_dropdown.rect = pygame.Rect(x, y, w, 30)
        self.planner_dropdown.draw(surface, fonts.body)
        y += 36

        desc = PLANNER_DESCRIPTIONS.get(planner_name, "")
        surface.blit(fonts.small.render(desc[:46], True, theme.TEXT_SECONDARY), (x, y))
        y += 16
        if not can_switch:
            surface.blit(fonts.small.render("Reset mission to switch planner.", True, theme.WARNING_AMBER), (x, y))
        y += 20

        # Playback Buttons
        bw = (w - 8) // 2
        self.control_buttons = [
            Button(
                pygame.Rect(x, y, bw, 32),
                "Pause" if running else ("Resume" if snap.time_s > 0 and not snap.mission_finished else "Start Mission"),
                "toggle_run",
                primary=not running and not snap.mission_finished,
                enabled=not snap.mission_finished,
            ),
            Button(pygame.Rect(x + bw + 8, y, bw, 32), "Reset", "reset"),
            Button(pygame.Rect(x, y + 38, bw, 28), "< Step", "step_back", enabled=snap.time_s > 0),
            Button(pygame.Rect(x + bw + 8, y + 38, bw, 28), "Step >", "step_fwd", enabled=not snap.mission_finished),
            Button(pygame.Rect(x, y + 72, bw, 28), f"Speed: {speed:.0f}x", "speed"),
            Button(
                pygame.Rect(x + bw + 8, y + 72, bw, 28),
                "Hide Truth" if reveal_truth else "Reveal Truth",
                "truth",
                active=reveal_truth,
                enabled=snap.mission_finished,
            ),
        ]
        for btn in self.control_buttons:
            btn.draw(surface, fonts.small, hovered=btn.rect.collidepoint(hover_pos))

    def draw_right_panel(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        fonts: theme.ThemeFonts,
        snap,
        world,
        selected_id: Optional[int],
        reveal_truth: bool,
        observation_records,
        hover_pos: Tuple[int, int],
    ) -> None:
        alerts_h = int(rect.height * 0.50)
        alerts_rect = pygame.Rect(rect.x, rect.y, rect.width, alerts_h)
        details_rect = pygame.Rect(rect.x, alerts_rect.bottom + theme.PADDING, rect.width, rect.height - alerts_h - theme.PADDING)

        # 1. Rescue Alerts Panel
        draw_panel(surface, alerts_rect, "Rescue Alerts", fonts)
        x = alerts_rect.x + 12
        w = alerts_rect.width - 24
        y = alerts_rect.y + 40

        # Filter buttons
        fw = (w - 16) // 5
        self.filter_buttons = [
            Button(
                pygame.Rect(x + i * (fw + 4), y, fw, 22),
                ALERT_SHORT_LABELS[f],
                f"filter_{f}",
                active=(self.alert_filter == f),
            )
            for i, f in enumerate(ALERT_FILTERS)
        ]
        for btn in self.filter_buttons:
            btn.draw(surface, fonts.small, hovered=btn.rect.collidepoint(hover_pos))
        y += 28

        # Build deduplicated alert items from actual planner alerts + found status
        alert_items: List[Tuple[int, str, float, bool]] = []
        for b in world.get_planner_buildings():
            st = snap.building_states.get(b.building_id, "UNSEARCHED")
            if st in ("EXPIRED", "DEADLINE_INFEASIBLE", "TEMPORARILY_PHYSICALLY_INFEASIBLE", "FOUND"):
                if self.alert_filter == "ALL" or self.alert_filter == st:
                    alert_items.append((b.building_id, st, b.deadline, b.inspected))

        self.alert_row_rects = []
        max_rows = max(1, (alerts_rect.bottom - y - 10) // 40)
        for bid, st, dl, _ in alert_items[:max_rows]:
            row_r = pygame.Rect(x, y, w, 36)
            self.alert_row_rects.append((row_r, bid))
            bg = theme.SECONDARY_PANEL_BG if (selected_id == bid or row_r.collidepoint(hover_pos)) else theme.INPUT_BG
            pygame.draw.rect(surface, bg, row_r, border_radius=5)
            col = theme.ALERT_COLORS.get(st, theme.TEXT_SECONDARY)
            pygame.draw.rect(surface, col, pygame.Rect(row_r.x, row_r.y, 4, row_r.height), border_radius=2)
            surface.blit(fonts.body.render(f"Bldg #{bid} — {ALERT_SHORT_LABELS.get(st, st)}", True, theme.TEXT_PRIMARY), (row_r.x + 10, row_r.y + 3))
            if math.isinf(dl):
                dl_str = "Deadline: inf"
            elif snap.time_s >= dl:
                dl_str = f"Overdue by {snap.time_s - dl:.0f}s (dl {dl:.0f}s)"
            else:
                dl_str = f"In {dl - snap.time_s:.0f}s (dl {dl:.0f}s)"
            surface.blit(fonts.small.render(dl_str, True, col), (row_r.x + 10, row_r.y + 19))
            y += 40

        if not alert_items:
            surface.blit(fonts.small.render("No alerts in selected filter.", True, theme.TEXT_MUTED), (x, y + 6))

        # 2. Building Details Panel
        draw_panel(surface, details_rect, "Building Details", fonts)
        dx = details_rect.x + 14
        dy = details_rect.y + 42

        if selected_id is None:
            surface.blit(fonts.body.render("Click a building on the map or alert list.", True, theme.TEXT_SECONDARY), (dx, dy))
            return

        b = world.get_building_belief(selected_id)
        st = snap.building_states.get(selected_id, "UNSEARCHED")
        cur_p = snap.building_probs.get(selected_id, b.initial_p)
        obs_for_b = [r for r in observation_records if r.building_id == selected_id and r.observation_time_s <= snap.time_s + 1e-9]
        inspected_now = len(obs_for_b) > 0
        found_now = any(r.detected for r in obs_for_b)
        insp_t = f"{obs_for_b[-1].observation_time_s:.1f}s" if inspected_now else "—"
        det_t = f"{obs_for_b[-1].detection_time_s:.1f}s" if found_now and obs_for_b[-1].detection_time_s is not None else "—"

        rows = [
            ("Building ID", f"#{b.building_id} ({st})"),
            ("Coordinates", f"({b.x:.1f}, {b.y:.1f}) m"),
            ("Ground / Refuge", f"{b.ground_elevation:.2f}m + {b.refuge_height:.2f}m"),
            ("Abs. Refuge Elev", f"{b.ground_elevation + b.refuge_height:.2f} m"),
            ("Initial / Belief p", f"{b.initial_p:.3f} -> {cur_p:.3f}"),
            ("Deadline / Water", f"{b.deadline:.1f}s | {snap.water_level_m:.2f}m"),
            ("Inspected / Found", f"{'Yes' if inspected_now else 'No'} ({insp_t}) | {'Yes' if found_now else 'No'} ({det_t})"),
        ]
        if reveal_truth and snap.mission_finished:
            occ = world.is_occupied_truth(selected_id)
            rows.append(("Actual Truth (Post)", "OCCUPIED" if occ else "EMPTY"))

        for lbl, val in rows:
            if dy + 18 > details_rect.bottom - 8:
                break
            surface.blit(fonts.small.render(lbl, True, theme.TEXT_SECONDARY), (dx, dy))
            vs = fonts.mono.render(val, True, theme.TEXT_PRIMARY)
            surface.blit(vs, (details_rect.right - 14 - vs.get_width(), dy))
            dy += 20

    def draw_bottom_panel(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        fonts: theme.ThemeFonts,
        playback,
        snap,
        reveal_truth: bool,
    ) -> None:
        draw_panel(surface, rect, "Mission Progress & Water Rise Forecast", fonts)
        x = rect.x + 14
        y = rect.y + 42

        total_b = max(1, self.config.num_buildings)
        comp_pct = 100.0 * snap.buildings_searched / total_b
        missed_txt = ""
        if reveal_truth and snap.mission_finished:
            missed_txt = f"  |  Missed Occupied: {playback.result.people_never_found}"

        stats_line = (
            f"Inspected: {snap.buildings_searched}/{total_b} ({comp_pct:.0f}%)  |  "
            f"Detected: {snap.people_detected}  |  Timely: {snap.timely_detections}  |  "
            f"Late: {snap.late_detections}{missed_txt}"
        )
        surface.blit(fonts.body.render(stats_line, True, theme.TEXT_PRIMARY), (x, y))
        draw_progress_bar(surface, pygame.Rect(x, y + 24, min(520, rect.width // 2 - 30), 10), comp_pct / 100.0, theme.SUCCESS_GREEN)

        # Timeline Scrubber
        scrubber_w = min(520, rect.width // 2 - 30)
        self.scrubber_rect = pygame.Rect(x, y + 54, scrubber_w, 12)
        surface.blit(fonts.small.render("Timeline Scrubber (click to seek):", True, theme.TEXT_SECONDARY), (x, y + 38))
        total_t = max(1.0, playback.result.mission_duration_s)
        draw_progress_bar(surface, self.scrubber_rect, snap.time_s / total_t, theme.PRIMARY_BLUE)

        # Water Rise Forecast Chart on right half of bottom bar
        chart_x = x + scrubber_w + 24
        chart_w = max(220, rect.right - chart_x - 14)
        chart_rect = pygame.Rect(chart_x, rect.y + 38, chart_w, rect.height - 46)

        t_max = self.config.mission_duration_s
        forecast_pts: List[Tuple[float, float]] = []
        for step_i in range(25):
            st = (step_i / 24.0) * t_max
            w_val, _ = playback._water_at(st)
            forecast_pts.append((st, w_val))

        draw_line_chart(
            surface=surface,
            rect=chart_rect,
            fonts=fonts,
            title="Water Level Forecast (m vs. s)",
            series=[("Water", forecast_pts, theme.CYAN)],
            x_label="Time (s)",
            v_line_x=snap.time_s,
        )
