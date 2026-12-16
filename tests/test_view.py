"""Tests for view.py and ui/ Stage 1 components, layout, navigation, and playback."""

import pygame

from config import DEFAULT_CONFIG
from simulate import run_mission
from ui.components import Button, Dropdown
from ui.map_view import VillageMapView
from ui.navigation import TopNavBar
from view import FloodFirstView, MissionPlayback


def test_view_init_does_not_open_window() -> None:
    """Verify instantiating FloodFirstView does not create a Pygame display."""
    view = FloodFirstView()
    assert view is not None
    assert view.window_size == (1600, 900)
    assert not pygame.display.get_init()


def test_playback_matches_headless_simulation_and_interpolates() -> None:
    """Verify GUI playback uses exact Simulator results and interpolates state."""
    pb = MissionPlayback(planner_name="floodfirst", seed=42)
    headless = run_mission(planner_name="floodfirst", seed=42)
    assert pb.result.found_before_deadline == headless.found_before_deadline
    assert pb.result.buildings_visited == headless.buildings_visited

    snap0 = pb.snapshot_at(0.0)
    assert snap0.battery_pct == 100.0
    assert snap0.buildings_searched == 0
    assert snap0.mission_finished is False

    snap_end = pb.snapshot_at(pb.result.mission_duration_s)
    assert snap_end.mission_finished is True
    assert snap_end.people_detected == headless.found_before_deadline + headless.late_detections


def test_responsive_layout_and_navigation_tabs() -> None:
    """Verify 3-column + bottom layout never overlaps and all 4 nav tabs switch cleanly."""
    view = FloodFirstView(seed=42, planner_name="floodfirst")
    for w, h in ((1600, 900), (1200, 720)):
        lay = view.compute_simulation_layout(w, h)
        assert not lay.left_rect.colliderect(lay.center_rect)
        assert not lay.center_rect.colliderect(lay.right_rect)
        assert not lay.left_rect.colliderect(lay.bottom_rect)
        assert not lay.center_rect.colliderect(lay.bottom_rect)
        assert not lay.right_rect.colliderect(lay.bottom_rect)

    nav = TopNavBar()
    nav.layout(1600)
    for btn in nav.buttons:
        assert nav.handle_click(btn.rect.center) is True
        assert nav.active_tab == btn.label


def test_reusable_dropdown_and_button_components() -> None:
    """Verify Dropdown opens, selects option, and closes cleanly."""
    picked = []
    dd = Dropdown(
        rect=pygame.Rect(10, 10, 200, 30),
        options=["zigzag", "floodfirst"],
        on_select=lambda idx, val: picked.append((idx, val)),
    )
    assert dd.handle_click((20, 20)) is True
    assert dd.is_open is True
    # Simulate option rects built during draw_menu
    dd._option_rects = [pygame.Rect(10, 42, 200, 30), pygame.Rect(10, 72, 200, 30)]
    assert dd.handle_click((20, 80)) is True
    assert dd.selected_value == "floodfirst"
    assert dd.is_open is False
    assert picked == [(1, "floodfirst")]

    btn = Button(rect=pygame.Rect(0, 0, 50, 20), label="Go", action="go")
    assert btn.hit_test((10, 10)) is True
    assert btn.hit_test((100, 100)) is False


def test_pygame_window_opens_resizes_and_closes_cleanly(monkeypatch) -> None:
    """Verify Pygame 1600x900 window opens, renders all 4 tabs, resizes, and quits cleanly."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    view = FloodFirstView(seed=42, planner_name="floodfirst")
    view.load_mission()
    view._init_pygame()
    try:
        for tab in ("Simulation", "Analytics", "Experiments", "Settings"):
            view.nav.active_tab = tab
            view.render_frame()
        view.handle_resize(1280, 760)
        assert view.window_size == (1280, 760)
        view.render_frame()
    finally:
        pygame.quit()
    assert not pygame.display.get_init()


def test_map_coordinate_conversion_zoom_pan_and_building_pick() -> None:
    """Verify world<->screen coordinate conversion, zoom/pan/reset, and building selection."""
    mv = VillageMapView(DEFAULT_CONFIG)
    rect = pygame.Rect(400, 70, 700, 600)

    sx, sy = mv.world_to_screen(250.0, 250.0, rect)
    wx, wy = mv.screen_to_world(sx, sy, rect)
    assert abs(wx - 250.0) < 1.5
    assert abs(wy - 250.0) < 1.5

    mv.zoom_at(1.5, rect.center, rect)
    assert mv.zoom > 1.0
    mv.pan_by_pixels(20, -15, rect)
    assert mv.pan_m != (0.0, 0.0)
    mv.reset_view()
    assert mv.zoom == 1.0
    assert mv.pan_m == (0.0, 0.0)

    pb = MissionPlayback("floodfirst", seed=42)
    b0 = pb.world.get_building_belief(0)
    b0_px = mv.world_to_screen(b0.x, b0.y, rect)
    assert mv.pick_building(b0_px, rect, pb.world.get_planner_buildings()) == 0


def test_step_forward_backward_truth_gating_and_analytics_render(monkeypatch) -> None:
    """Verify event stepping, post-mission truth gating, and Analytics/Experiments/Settings render."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    view = FloodFirstView(seed=42, planner_name="floodfirst")
    view.load_mission()

    # Step forward & backward
    view.step_forward()
    t1 = view.playback_time_s
    assert t1 > 0.0
    view.step_backward()
    assert view.playback_time_s == 0.0

    # Truth reveal blocked before end, allowed at end
    assert view.toggle_truth_reveal() is False
    view.scrub_to_fraction(1.0)
    assert view.toggle_truth_reveal() is True

    # Render all 4 screens with active/completed mission data
    view._init_pygame()
    try:
        view.selected_building_id = 0
        for tab in ("Simulation", "Analytics", "Experiments", "Settings"):
            view.nav.active_tab = tab
            view.render_frame()
    finally:
        pygame.quit()
