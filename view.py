"""Pygame Search-and-Rescue Command Centre for FloodFirst.

Integrates:
- Top navigation (`Simulation`, `Analytics`, `Experiments`, `Settings`)
- Interactive 500m x 500m village map with zoom/pan, uniform flood, drone & routes
- Left Mission Overview & Planner Controls (with Step Forward/Backward & Speed)
- Right Rescue Alerts (filterable, click-to-locate) & Building Details
- Bottom Mission Progress & Water Rise Forecast chart
- Analytics (6 charts), Experiments (threaded 5-planner comparison), and Settings
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import pygame

from config import DEFAULT_CONFIG, SimConfig
from planners import ALL_PLANNER_NAMES, create_planner
from simulate import EventType, MissionResult, Simulator
from ui import theme
from ui.map_view import VillageMapView
from ui.navigation import TopNavBar
from ui.panels import SimulationPanels
from ui.screens import AnalyticsScreen, ExperimentsScreen, SettingsScreen
from world import World, generate_world


@dataclass
class PlaybackSnapshot:
    """Interpolated visual state of a mission at `playback_time_s`."""

    time_s: float
    water_level_m: float
    water_rise_rate_m_per_s: float
    drone_pos: Tuple[float, float]
    battery_pct: float
    drone_status: str
    current_target: Optional[int]
    path_points: List[Tuple[float, float]]
    buildings_searched: int
    people_detected: int
    timely_detections: int
    late_detections: int
    expected_remaining_people: float
    building_states: Dict[int, str]
    building_probs: Dict[int, float]
    planner_alerts: Dict[int, str] = field(default_factory=dict)
    approaching_deadlines: List[int] = field(default_factory=list)
    expired_buildings: List[int] = field(default_factory=list)
    missed_in_time: List[int] = field(default_factory=list)
    detected_buildings: List[Tuple[int, float]] = field(default_factory=list)
    mission_finished: bool = False
    batteries_used: int = 1


class MissionPlayback:
    """Runs a headless `Simulator` mission and interpolates state at any time `t`."""

    def __init__(
        self,
        planner_name: str = "floodfirst",
        seed: int = DEFAULT_CONFIG.default_seed,
        config: SimConfig = DEFAULT_CONFIG,
    ) -> None:
        self.planner_name = planner_name
        self.seed = seed
        self.config = config
        self.world: World = generate_world(seed=seed, config=config)
        self.planner = create_planner(planner_name, config=config)
        self.simulator = Simulator(
            world=self.world,
            planner=self.planner,
            seed=seed,
            config=config,
        )
        self.result: MissionResult = self.simulator.run()
        self._initial_buildings = {
            b.building_id: (b.initial_p, b.deadline, (b.x, b.y))
            for b in generate_world(seed=seed, config=config).get_planner_buildings()
        }
        self._event_times: List[float] = sorted({ev.time_s for ev in self.result.events})

    def _water_at(self, t: float) -> Tuple[float, float]:
        """Evaluate piecewise linear water level and active rise rate at time `t`."""
        ref_t = 0.0
        ref_w = self.config.initial_water_level_m
        rate = self.config.water_rise_rate_m_per_s
        for ev in self.result.events:
            if ev.time_s > t + 1e-9:
                break
            if ev.event_type == EventType.WATER_RATE_CHANGED:
                ref_w = ref_w + rate * (ev.time_s - ref_t)
                ref_t = ev.time_s
                rate = float(ev.details["new_rate_m_per_s"])
        return ref_w + rate * (t - ref_t), rate

    def snapshot_at(self, t: float) -> PlaybackSnapshot:
        """Compute exact interpolated visual state at timestamp `t`."""
        t = max(0.0, min(float(t), self.result.mission_duration_s))
        base_pos = self.config.base_position
        drone_pos = base_pos
        battery_s = self.config.battery_capacity_s
        drone_status = "IDLE_AT_BASE"
        current_target: Optional[int] = None
        path_points: List[Tuple[float, float]] = [base_pos]
        batteries_used = 1

        probs: Dict[int, float] = {bid: info[0] for bid, info in self._initial_buildings.items()}
        deadlines: Dict[int, float] = {bid: info[1] for bid, info in self._initial_buildings.items()}
        inspected: Dict[int, bool] = {bid: False for bid in self._initial_buildings}
        found: Dict[int, bool] = {bid: False for bid in self._initial_buildings}
        planner_alerts: Dict[int, str] = {}
        detected_list: List[Tuple[int, float]] = []
        timely = 0
        late = 0

        active_travel: Optional[Tuple[Tuple[float, float], Tuple[float, float], float, float]] = None
        last_event_t = 0.0

        events = self.result.events
        for idx, ev in enumerate(events):
            if ev.time_s > t + 1e-9:
                break

            dt = max(0.0, ev.time_s - last_event_t)
            if drone_status in ("FLYING", "SCANNING", "RETURNING"):
                battery_s = max(0.0, battery_s - dt)
            last_event_t = ev.time_s

            et = ev.event_type
            if "alerts" in ev.details:
                planner_alerts = {int(k): str(v) for k, v in ev.details["alerts"].items()}

            if et == EventType.DRONE_LAUNCHED:
                drone_status = "IDLE"
            elif et == EventType.TARGET_SELECTED:
                current_target = ev.details.get("building_id")
            elif et == EventType.TRAVEL_STARTED:
                from_p = tuple(ev.details["from_pos"])
                to_p = tuple(ev.details["to_pos"])
                dur = float(ev.details["travel_time_s"])
                drone_status = "FLYING"
                active_travel = (from_p, to_p, ev.time_s, ev.time_s + dur)
                drone_pos = from_p
            elif et == EventType.TRAVEL_COMPLETED:
                to_p = tuple(ev.details["pos"])
                drone_pos = to_p
                path_points.append(to_p)
                active_travel = None
            elif et == EventType.SCAN_STARTED:
                drone_status = "SCANNING"
            elif et == EventType.SCAN_COMPLETED:
                bid = int(ev.details["building_id"])
                inspected[bid] = True
                drone_status = "IDLE"
            elif et == EventType.PROBABILITY_UPDATED:
                bid = int(ev.details["building_id"])
                probs[bid] = float(ev.details["posterior_p"])
            elif et == EventType.PERSON_DETECTED:
                bid = int(ev.details["building_id"])
                found[bid] = True
                timely += 1
                detected_list.append((bid, ev.time_s))
            elif et == EventType.LATE_DETECTION:
                bid = int(ev.details["building_id"])
                found[bid] = True
                late += 1
                detected_list.append((bid, ev.time_s))
            elif et == EventType.RETURN_INITIATED:
                from_p = tuple(ev.details["from_pos"])
                end_t = ev.time_s
                for later in events[idx + 1 :]:
                    if later.event_type == EventType.RETURN_COMPLETED:
                        end_t = later.time_s
                        break
                drone_status = "RETURNING"
                current_target = None
                active_travel = (from_p, base_pos, ev.time_s, end_t)
                drone_pos = from_p
            elif et == EventType.RETURN_COMPLETED:
                drone_pos = base_pos
                path_points.append(base_pos)
                active_travel = None
                drone_status = "IDLE_AT_BASE"
            elif et == EventType.BATTERY_REPLACED:
                battery_s = self.config.battery_capacity_s
                batteries_used += 1
                drone_status = "IDLE_AT_BASE"
            elif et == EventType.MISSION_ENDED:
                drone_status = "MISSION_ENDED"
                current_target = None
                active_travel = None

        rem_dt = max(0.0, t - last_event_t)
        if drone_status in ("FLYING", "SCANNING", "RETURNING"):
            battery_s = max(0.0, battery_s - rem_dt)

        if active_travel is not None:
            from_p, to_p, t0, t1 = active_travel
            if t1 > t0 and t0 <= t <= t1:
                frac = (t - t0) / (t1 - t0)
                drone_pos = (
                    from_p[0] + frac * (to_p[0] - from_p[0]),
                    from_p[1] + frac * (to_p[1] - from_p[1]),
                )
                path_points.append(drone_pos)

        building_states: Dict[int, str] = {}
        approaching: List[int] = []
        expired: List[int] = []
        missed_in_time: List[int] = []

        for bid, dl in deadlines.items():
            alert_st = planner_alerts.get(bid)
            if found[bid]:
                building_states[bid] = "FOUND"
            elif inspected[bid]:
                building_states[bid] = "SCANNED_NEGATIVE"
            elif alert_st in ("EXPIRED", "DEADLINE_INFEASIBLE", "TEMPORARILY_PHYSICALLY_INFEASIBLE"):
                building_states[bid] = alert_st
                if alert_st == "EXPIRED":
                    expired.append(bid)
                    missed_in_time.append(bid)
                elif alert_st == "DEADLINE_INFEASIBLE":
                    approaching.append(bid)
            elif t >= dl:
                building_states[bid] = "EXPIRED"
                expired.append(bid)
                missed_in_time.append(bid)
            else:
                building_states[bid] = "UNSEARCHED"

        water_lvl, water_rate = self._water_at(t)
        battery_pct = 100.0 * (battery_s / self.config.battery_capacity_s)
        expected_remaining = sum(probs[bid] for bid in probs if not found[bid])

        return PlaybackSnapshot(
            time_s=t,
            water_level_m=water_lvl,
            water_rise_rate_m_per_s=water_rate,
            drone_pos=drone_pos,
            battery_pct=battery_pct,
            drone_status=drone_status,
            current_target=current_target,
            path_points=path_points,
            buildings_searched=sum(1 for v in inspected.values() if v),
            people_detected=len(detected_list),
            timely_detections=timely,
            late_detections=late,
            expected_remaining_people=expected_remaining,
            building_states=building_states,
            building_probs=probs,
            planner_alerts=planner_alerts,
            approaching_deadlines=approaching,
            expired_buildings=expired,
            missed_in_time=missed_in_time,
            detected_buildings=detected_list,
            mission_finished=(t >= self.result.mission_duration_s - 1e-6),
            batteries_used=batteries_used,
        )


@dataclass(frozen=True)
class SimulationLayout:
    """Computed responsive rectangles for the 3-column + bottom-bar Simulation screen."""

    left_rect: pygame.Rect
    center_rect: pygame.Rect
    right_rect: pygame.Rect
    bottom_rect: pygame.Rect


class FloodFirstView:
    """Responsive Pygame desktop command-centre application for FloodFirst."""

    SPEED_OPTIONS: Tuple[float, ...] = (1.0, 2.0, 5.0, 10.0)

    def __init__(
        self,
        config: SimConfig = DEFAULT_CONFIG,
        seed: int = DEFAULT_CONFIG.default_seed,
        planner_name: str = "floodfirst",
        compare_mode: bool = False,
    ) -> None:
        self.config = config
        self.seed = seed
        self.planner_index = (
            ALL_PLANNER_NAMES.index(planner_name)
            if planner_name in ALL_PLANNER_NAMES
            else ALL_PLANNER_NAMES.index("floodfirst")
        )
        self.compare_mode = compare_mode
        self.speed_index = 2  # 5x default
        self.running_playback = False
        self.playback_time_s = 0.0
        self.reveal_truth = False
        self.has_started_mission = False

        self.window_size: Tuple[int, int] = theme.DEFAULT_WINDOW_SIZE
        self.nav = TopNavBar()
        self.map_view = VillageMapView(config)
        self.panels = SimulationPanels(config)
        self.analytics_screen = AnalyticsScreen()
        self.experiments_screen = ExperimentsScreen()
        self.settings_screen = SettingsScreen(config, seed)

        self.hover_pos: Tuple[int, int] = (0, 0)
        self.selected_building_id: Optional[int] = None
        self.hovered_building_id: Optional[int] = None

        self.primary: Optional[MissionPlayback] = None
        self.secondary: Optional[MissionPlayback] = None

        self._screen: Optional[pygame.Surface] = None
        self._fonts: Optional[theme.ThemeFonts] = None

    @property
    def current_planner_name(self) -> str:
        return ALL_PLANNER_NAMES[self.planner_index]

    @property
    def speed_multiplier(self) -> float:
        return self.SPEED_OPTIONS[self.speed_index]

    @property
    def active_screen(self) -> str:
        return self.nav.active_tab

    def load_mission(self) -> None:
        """Create/reset mission playback(s) using the current planner and seed."""
        self.playback_time_s = 0.0
        self.reveal_truth = False
        self.has_started_mission = False
        self.map_view = VillageMapView(self.config)
        self.panels.config = self.config
        if self.compare_mode:
            self.primary = MissionPlayback("zigzag", self.seed, self.config)
            self.secondary = MissionPlayback("floodfirst", self.seed, self.config)
        else:
            self.primary = MissionPlayback(self.current_planner_name, self.seed, self.config)
            self.secondary = None

    def start(self) -> None:
        if self.primary is None:
            self.load_mission()
        self.running_playback = True
        self.has_started_mission = True

    def pause(self) -> None:
        self.running_playback = False

    def reset(self) -> None:
        self.running_playback = False
        self.load_mission()

    def cycle_speed(self) -> None:
        self.speed_index = (self.speed_index + 1) % len(self.SPEED_OPTIONS)

    def cycle_planner(self) -> None:
        self.planner_index = (self.planner_index + 1) % len(ALL_PLANNER_NAMES)
        if not self.compare_mode:
            self.reset()

    def step_forward(self) -> None:
        if self.primary is None:
            return
        self.running_playback = False
        self.has_started_mission = True
        for t_ev in self.primary._event_times:
            if t_ev > self.playback_time_s + 1e-6:
                self.playback_time_s = t_ev
                return
        self.playback_time_s = self.primary.result.mission_duration_s

    def step_backward(self) -> None:
        if self.primary is None:
            return
        self.running_playback = False
        prev_t = 0.0
        for t_ev in self.primary._event_times:
            if t_ev < self.playback_time_s - 1e-6:
                prev_t = t_ev
            else:
                break
        self.playback_time_s = prev_t
        if self.playback_time_s < self.primary.result.mission_duration_s - 1e-6:
            self.reveal_truth = False

    def scrub_to_fraction(self, frac: float) -> None:
        if self.primary is None:
            return
        self.has_started_mission = True
        max_t = self.primary.result.mission_duration_s
        self.playback_time_s = max(0.0, min(1.0, frac)) * max_t
        if self.playback_time_s < max_t - 1e-6:
            self.reveal_truth = False

    def toggle_truth_reveal(self) -> bool:
        if self.primary is None:
            return False
        max_t = self.primary.result.mission_duration_s
        if self.playback_time_s >= max_t - 1e-6:
            self.reveal_truth = not self.reveal_truth
            return True
        self.reveal_truth = False
        return False

    def advance_time(self, real_dt_s: float) -> None:
        if not self.running_playback or self.primary is None:
            return
        max_t = self.primary.result.mission_duration_s
        self.playback_time_s = min(max_t, self.playback_time_s + real_dt_s * self.speed_multiplier)
        if self.playback_time_s >= max_t - 1e-6:
            self.running_playback = False

    def compute_simulation_layout(self, width: int, height: int) -> SimulationLayout:
        """Compute non-overlapping responsive layout rects for any window size."""
        pad = theme.PADDING
        top_y = theme.NAV_HEIGHT + pad
        bottom_h = max(140, min(185, int(height * 0.20)))
        body_h = max(300, height - top_y - bottom_h - pad * 2)

        left_w = max(290, min(350, int(width * 0.22)))
        right_w = max(310, min(380, int(width * 0.24)))
        center_w = max(360, width - left_w - right_w - pad * 4)

        left_rect = pygame.Rect(pad, top_y, left_w, body_h)
        center_rect = pygame.Rect(left_rect.right + pad, top_y, center_w, body_h)
        right_rect = pygame.Rect(center_rect.right + pad, top_y, right_w, body_h)
        bottom_rect = pygame.Rect(pad, left_rect.bottom + pad, width - pad * 2, bottom_h)
        return SimulationLayout(left_rect, center_rect, right_rect, bottom_rect)

    def _init_pygame(self) -> None:
        if not pygame.get_init():
            pygame.init()
        self._screen = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)
        pygame.display.set_caption("FloodFirst — Search & Rescue Command Centre")
        self._fonts = theme.load_fonts()

    def _status_indicator(self, snap: Optional[PlaybackSnapshot]) -> Tuple[str, theme.Color]:
        if snap is None:
            return ("Ready", theme.SUCCESS_GREEN)
        if self.running_playback:
            return ("Running", theme.CYAN)
        if snap.mission_finished:
            return ("Completed", theme.SUCCESS_GREEN)
        if snap.time_s > 0.0:
            return ("Paused", theme.WARNING_AMBER)
        return ("Ready", theme.SUCCESS_GREEN)

    def _draw_simulation_screen(self, surface: pygame.Surface, snap: PlaybackSnapshot) -> None:
        assert self._fonts is not None and self.primary is not None
        layout = self.compute_simulation_layout(surface.get_width(), surface.get_height())

        self.panels.draw_left_panel(
            surface=surface,
            rect=layout.left_rect,
            fonts=self._fonts,
            snap=snap,
            planner_name=self.current_planner_name,
            running=self.running_playback,
            speed=self.speed_multiplier,
            reveal_truth=self.reveal_truth,
            hover_pos=self.hover_pos,
        )
        self.map_view.draw(
            surface=surface,
            rect=layout.center_rect,
            fonts=self._fonts,
            world=self.primary.world,
            water_level_m=snap.water_level_m,
            drone_pos=snap.drone_pos,
            drone_status=snap.drone_status,
            current_target=snap.current_target,
            completed_path=snap.path_points,
            building_states=snap.building_states,
            selected_id=self.selected_building_id,
            hovered_id=self.hovered_building_id,
            reveal_truth=self.reveal_truth,
            mission_finished=snap.mission_finished,
            hover_pos=self.hover_pos,
            title=f"Village Map — {self.primary.planner_name} (Seed {self.seed})",
        )
        self.panels.draw_right_panel(
            surface=surface,
            rect=layout.right_rect,
            fonts=self._fonts,
            snap=snap,
            world=self.primary.world,
            selected_id=self.selected_building_id,
            reveal_truth=self.reveal_truth,
            observation_records=self.primary.result.observation_records,
            hover_pos=self.hover_pos,
        )
        self.panels.draw_bottom_panel(
            surface=surface,
            rect=layout.bottom_rect,
            fonts=self._fonts,
            playback=self.primary,
            snap=snap,
            reveal_truth=self.reveal_truth,
        )
        # Draw open dropdown menu on top of all panels
        self.panels.planner_dropdown.draw_menu(surface, self._fonts.body, self.hover_pos)

    def render_frame(self) -> None:
        """Render one complete frame for the active navigation screen."""
        if self._screen is None or self._fonts is None or self.primary is None:
            return
        self._screen.fill(theme.BG_DARK)
        snap = self.primary.snapshot_at(self.playback_time_s)
        status_txt, status_col = self._status_indicator(snap)
        self.nav.draw(self._screen, self._fonts, status_txt, status_col, self.hover_pos)

        pad = theme.PADDING
        full_rect = pygame.Rect(
            pad,
            theme.NAV_HEIGHT + pad,
            self._screen.get_width() - pad * 2,
            self._screen.get_height() - theme.NAV_HEIGHT - pad * 2,
        )

        tab = self.nav.active_tab
        if tab == "Simulation":
            self._draw_simulation_screen(self._screen, snap)
        elif tab == "Analytics":
            self.analytics_screen.draw(self._screen, full_rect, self._fonts, self.primary, self.has_started_mission)
        elif tab == "Experiments":
            self.experiments_screen.draw(self._screen, full_rect, self._fonts, self.hover_pos)
        elif tab == "Settings":
            self.settings_screen.draw(self._screen, full_rect, self._fonts, self.map_view, self.hover_pos)

        pygame.display.flip()

    def handle_resize(self, width: int, height: int) -> None:
        w = max(theme.MIN_WINDOW_SIZE[0], width)
        h = max(theme.MIN_WINDOW_SIZE[1], height)
        self.window_size = (w, h)
        if self._screen is not None:
            self._screen = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)

    def _handle_simulation_click(self, pos: Tuple[int, int]) -> None:
        assert self.primary is not None
        # 1. Dropdown takes priority if open or clicked
        if self.panels.planner_dropdown.handle_click(pos):
            self.planner_index = self.panels.planner_dropdown.selected_index
            self.reset()
            return

        # 2. Left playback control buttons
        for btn in self.panels.control_buttons:
            if btn.hit_test(pos):
                if btn.action == "toggle_run":
                    if self.running_playback:
                        self.pause()
                    else:
                        self.start()
                elif btn.action == "reset":
                    self.reset()
                elif btn.action == "step_fwd":
                    self.step_forward()
                elif btn.action == "step_back":
                    self.step_backward()
                elif btn.action == "speed":
                    self.cycle_speed()
                elif btn.action == "truth":
                    self.toggle_truth_reveal()
                return

        # 3. Alert filters & alert rows
        for btn in self.panels.filter_buttons:
            if btn.hit_test(pos):
                self.panels.alert_filter = btn.action.split("_", 1)[1]
                return
        for row_r, bid in self.panels.alert_row_rects:
            if row_r.collidepoint(pos):
                self.selected_building_id = bid
                return

        # 4. Bottom timeline scrubber
        if self.panels.scrubber_rect.collidepoint(pos):
            frac = (pos[0] - self.panels.scrubber_rect.x) / max(1, self.panels.scrubber_rect.width)
            self.scrub_to_fraction(frac)
            return

        # 5. Center map click / drag
        lay = self.compute_simulation_layout(*self.window_size)
        if lay.center_rect.collidepoint(pos):
            picked = self.map_view.handle_click(pos, lay.center_rect, self.primary.world.get_planner_buildings())
            if picked is not None:
                self.selected_building_id = picked
            elif not any(b.rect.collidepoint(pos) for b in self.map_view.buttons):
                self.map_view.dragging = True
                self.map_view._last_drag_pos = pos

    def run(self, max_frames: Optional[int] = None) -> None:
        """Launch the interactive Pygame display loop (or bounded frames for testing)."""
        self.load_mission()
        self._init_pygame()
        clock = pygame.time.Clock()
        frames = 0
        running = True

        try:
            while running:
                dt_s = clock.tick(60) / 1000.0
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.VIDEORESIZE:
                        self.handle_resize(event.w, event.h)
                    elif event.type == pygame.MOUSEMOTION:
                        self.hover_pos = event.pos
                        if self.nav.active_tab == "Simulation" and self.primary is not None:
                            lay = self.compute_simulation_layout(*self.window_size)
                            if self.map_view.dragging:
                                dx = event.pos[0] - self.map_view._last_drag_pos[0]
                                dy = event.pos[1] - self.map_view._last_drag_pos[1]
                                self.map_view._last_drag_pos = event.pos
                                self.map_view.pan_by_pixels(dx, dy, lay.center_rect)
                            else:
                                self.hovered_building_id = self.map_view.pick_building(
                                    event.pos, lay.center_rect, self.primary.world.get_planner_buildings()
                                )
                    elif event.type == pygame.MOUSEWHEEL and self.nav.active_tab == "Simulation":
                        lay = self.compute_simulation_layout(*self.window_size)
                        if lay.center_rect.collidepoint(self.hover_pos):
                            self.map_view.zoom_at(1.15 if event.y > 0 else 1.0 / 1.15, self.hover_pos, lay.center_rect)
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        if self.nav.handle_click(event.pos):
                            continue
                        tab = self.nav.active_tab
                        if tab == "Simulation" and self.primary is not None:
                            self._handle_simulation_click(event.pos)
                        elif tab == "Experiments":
                            self.experiments_screen.handle_click(event.pos, self.config)
                        elif tab == "Settings":
                            applied = self.settings_screen.handle_click(event.pos, self.map_view)
                            if applied is not None:
                                self.config, self.seed = applied
                                self.reset()
                    elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                        self.map_view.dragging = False

                self.advance_time(dt_s)
                self.render_frame()
                frames += 1
                if max_frames is not None and frames >= max_frames:
                    running = False
        finally:
            self.experiments_screen.shutdown()
            pygame.quit()
