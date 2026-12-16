"""Interactive 500m x 500m village map widget with zoom, pan, flood, and drone layers."""

import math
from typing import Dict, List, Optional, Tuple
import pygame

from config import SimConfig
from ui import theme
from ui.components import Button, draw_panel
from world import BuildingBelief, World


class VillageMapView:
    """Renders the 50x50 village grid, uniform flood overlay, buildings, and drone."""

    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.zoom: float = 1.0
        self.pan_m: Tuple[float, float] = (0.0, 0.0)
        self.show_grid: bool = True
        self.show_elevation: bool = True
        self.dragging: bool = False
        self._last_drag_pos: Tuple[int, int] = (0, 0)
        self.buttons: List[Button] = []

    def reset_view(self) -> None:
        """Reset zoom and pan to fit the full 500m x 500m village."""
        self.zoom = 1.0
        self.pan_m = (0.0, 0.0)

    def _base_scale_and_origin(self, rect: pygame.Rect) -> Tuple[float, float, float]:
        inner_pad = 16
        avail_w = max(100, rect.width - inner_pad * 2)
        avail_h = max(100, rect.height - 48 - inner_pad)
        side = min(avail_w, avail_h)
        base_scale = side / self.config.map_size_m
        eff_scale = base_scale * self.zoom
        ox = rect.x + (rect.width - side) / 2.0
        oy = rect.y + 42 + (rect.height - 48 - side) / 2.0
        return eff_scale, ox, oy

    def world_to_screen(self, wx: float, wy: float, rect: pygame.Rect) -> Tuple[int, int]:
        """Convert world coordinates (metres) to screen pixel coordinates."""
        scale, ox, oy = self._base_scale_and_origin(rect)
        sx = ox + (wx - self.pan_m[0]) * scale
        sy = oy + (wy - self.pan_m[1]) * scale
        return int(round(sx)), int(round(sy))

    def screen_to_world(self, sx: int, sy: int, rect: pygame.Rect) -> Tuple[float, float]:
        """Convert screen pixel coordinates to world coordinates (metres)."""
        scale, ox, oy = self._base_scale_and_origin(rect)
        wx = (sx - ox) / scale + self.pan_m[0]
        wy = (sy - oy) / scale + self.pan_m[1]
        return float(wx), float(wy)

    def zoom_at(self, factor: float, screen_pos: Tuple[int, int], rect: pygame.Rect) -> None:
        """Zoom centered around `screen_pos`."""
        before_wx, before_wy = self.screen_to_world(screen_pos[0], screen_pos[1], rect)
        new_zoom = max(0.75, min(4.0, self.zoom * factor))
        if math.isclose(new_zoom, self.zoom):
            return
        self.zoom = new_zoom
        after_wx, after_wy = self.screen_to_world(screen_pos[0], screen_pos[1], rect)
        self.pan_m = (
            self.pan_m[0] + (before_wx - after_wx),
            self.pan_m[1] + (before_wy - after_wy),
        )

    def pan_by_pixels(self, dx_px: int, dy_px: int, rect: pygame.Rect) -> None:
        """Pan map by pixel delta."""
        scale, _, _ = self._base_scale_and_origin(rect)
        self.pan_m = (
            self.pan_m[0] - dx_px / scale,
            self.pan_m[1] - dy_px / scale,
        )

    def _layout_toolbar(self, rect: pygame.Rect) -> None:
        bx = rect.right - 270
        by = rect.y + 6
        self.buttons = [
            Button(pygame.Rect(bx, by, 28, 24), "+", "map_zoom_in"),
            Button(pygame.Rect(bx + 32, by, 28, 24), "-", "map_zoom_out"),
            Button(pygame.Rect(bx + 64, by, 72, 24), "Reset", "map_reset"),
            Button(pygame.Rect(bx + 140, by, 56, 24), "Grid", "map_grid", active=self.show_grid),
            Button(pygame.Rect(bx + 200, by, 58, 24), "Elev", "map_elev", active=self.show_elevation),
        ]

    def handle_click(
        self,
        pos: Tuple[int, int],
        rect: pygame.Rect,
        buildings: List[BuildingBelief],
    ) -> Optional[int]:
        """Handle toolbar clicks or building selection; returns selected building_id or None."""
        self._layout_toolbar(rect)
        for btn in self.buttons:
            if btn.hit_test(pos):
                if btn.action == "map_zoom_in":
                    self.zoom_at(1.2, rect.center, rect)
                elif btn.action == "map_zoom_out":
                    self.zoom_at(1.0 / 1.2, rect.center, rect)
                elif btn.action == "map_reset":
                    self.reset_view()
                elif btn.action == "map_grid":
                    self.show_grid = not self.show_grid
                elif btn.action == "map_elev":
                    self.show_elevation = not self.show_elevation
                return None

        return self.pick_building(pos, rect, buildings)

    def pick_building(
        self,
        pos: Tuple[int, int],
        rect: pygame.Rect,
        buildings: List[BuildingBelief],
    ) -> Optional[int]:
        """Return nearest building_id within 14px of `pos`, or None."""
        if not rect.collidepoint(pos):
            return None
        best_id: Optional[int] = None
        best_d2 = 196.0
        for b in buildings:
            bx, by = self.world_to_screen(b.x, b.y, rect)
            d2 = (pos[0] - bx) ** 2 + (pos[1] - by) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best_id = b.building_id
        return best_id

    def draw(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        fonts: theme.ThemeFonts,
        world: World,
        water_level_m: float,
        drone_pos: Tuple[float, float],
        drone_status: str,
        current_target: Optional[int],
        completed_path: List[Tuple[float, float]],
        building_states: Dict[int, str],
        selected_id: Optional[int],
        hovered_id: Optional[int],
        reveal_truth: bool,
        mission_finished: bool,
        hover_pos: Tuple[int, int],
        title: str,
    ) -> None:
        draw_panel(surface, rect, title, fonts)
        self._layout_toolbar(rect)
        for btn in self.buttons:
            btn.draw(surface, fonts.small, hovered=btn.rect.collidepoint(hover_pos))

        clip_rect = pygame.Rect(rect.x + 8, rect.y + 38, rect.width - 16, rect.height - 46)
        prev_clip = surface.get_clip()
        surface.set_clip(clip_rect)

        scale, _, _ = self._base_scale_and_origin(rect)
        cell_m = self.config.cell_size_m
        g_min, g_max = self.config.ground_elevation_range
        g_span = max(0.1, g_max - g_min)

        # 1. Terrain & Uniform Floodwater Overlay
        elev = world.ground_elevation
        flood_overlay = pygame.Surface((clip_rect.width, clip_rect.height), pygame.SRCALPHA)
        for r in range(self.config.grid_rows):
            for c in range(self.config.grid_cols):
                x0, y0 = self.world_to_screen(c * cell_m, r * cell_m, rect)
                x1, y1 = self.world_to_screen((c + 1) * cell_m, (r + 1) * cell_m, rect)
                cell_rect = pygame.Rect(x0, y0, max(1, x1 - x0), max(1, y1 - y0))
                if not cell_rect.colliderect(clip_rect):
                    continue

                g = float(elev[r, c])
                if self.show_elevation:
                    t_e = max(0.0, min(1.0, (g - g_min) / g_span))
                    land_col = (
                        int(theme.TERRAIN_LOW[0] * (1 - t_e) + theme.TERRAIN_HIGH[0] * t_e),
                        int(theme.TERRAIN_LOW[1] * (1 - t_e) + theme.TERRAIN_HIGH[1] * t_e),
                        int(theme.TERRAIN_LOW[2] * (1 - t_e) + theme.TERRAIN_HIGH[2] * t_e),
                    )
                else:
                    land_col = theme.TERRAIN_LOW
                pygame.draw.rect(surface, land_col, cell_rect)

                if g <= water_level_m:
                    depth = min(1.0, (water_level_m - g) / 3.0)
                    w_col = (
                        int(theme.FLOOD_SHALLOW[0] * (1 - depth) + theme.FLOOD_DEEP[0] * depth),
                        int(theme.FLOOD_SHALLOW[1] * (1 - depth) + theme.FLOOD_DEEP[1] * depth),
                        int(theme.FLOOD_SHALLOW[2] * (1 - depth) + theme.FLOOD_DEEP[2] * depth),
                        165,
                    )
                    rel_rect = pygame.Rect(cell_rect.x - clip_rect.x, cell_rect.y - clip_rect.y, cell_rect.width, cell_rect.height)
                    pygame.draw.rect(flood_overlay, w_col, rel_rect)

        surface.blit(flood_overlay, clip_rect.topleft)

        # 2. Optional 10m / 50m Grid + Village Pathways
        if self.show_grid:
            step = 5 if scale * cell_m < 10 else 1
            for i in range(0, self.config.grid_rows + 1, step):
                p0 = self.world_to_screen(i * cell_m, 0.0, rect)
                p1 = self.world_to_screen(i * cell_m, self.config.map_size_m, rect)
                pygame.draw.line(surface, theme.GRID_LINE, p0, p1, 1)
                q0 = self.world_to_screen(0.0, i * cell_m, rect)
                q1 = self.world_to_screen(self.config.map_size_m, i * cell_m, rect)
                pygame.draw.line(surface, theme.GRID_LINE, q0, q1, 1)

        # Village boundary
        tl = self.world_to_screen(0.0, 0.0, rect)
        br = self.world_to_screen(self.config.map_size_m, self.config.map_size_m, rect)
        pygame.draw.rect(surface, theme.CYAN, pygame.Rect(tl[0], tl[1], br[0] - tl[0], br[1] - tl[1]), 1)

        # 3. Completed Route & Planned Active Route
        if len(completed_path) >= 2:
            pts = [self.world_to_screen(px, py, rect) for px, py in completed_path]
            pygame.draw.lines(surface, theme.PRIMARY_BLUE, False, pts, 2)

        buildings = world.get_planner_buildings()
        by_id = {b.building_id: b for b in buildings}
        if current_target is not None and current_target in by_id and drone_status in ("FLYING", "SCANNING"):
            tgt = by_id[current_target]
            dp = self.world_to_screen(drone_pos[0], drone_pos[1], rect)
            tp = self.world_to_screen(tgt.x, tgt.y, rect)
            bp = self.world_to_screen(self.config.base_position[0], self.config.base_position[1], rect)
            pygame.draw.line(surface, theme.CYAN, dp, tp, 2)
            pygame.draw.line(surface, theme.TEXT_MUTED, tp, bp, 1)

        # 4. Base Helipad
        bx, by = self.world_to_screen(self.config.base_position[0], self.config.base_position[1], rect)
        pygame.draw.circle(surface, theme.PANEL_BG, (bx, by), 11)
        pygame.draw.circle(surface, theme.CYAN, (bx, by), 11, 2)
        h_lbl = fonts.small.render("H", True, theme.TEXT_PRIMARY)
        surface.blit(h_lbl, h_lbl.get_rect(center=(bx, by)))

        # 5. Buildings with Distinct Visual States
        state_colors = {
            "UNSEARCHED": theme.BLD_UNINSPECTED,
            "SCANNED_NEGATIVE": theme.BLD_SCANNED_NONE,
            "FOUND": theme.BLD_FOUND,
            "DEADLINE_INFEASIBLE": theme.BLD_DEADLINE_INFEASIBLE,
            "EXPIRED": theme.BLD_EXPIRED,
            "TEMPORARILY_PHYSICALLY_INFEASIBLE": theme.BLD_TEMP_INFEASIBLE,
        }
        for b in buildings:
            px, py = self.world_to_screen(b.x, b.y, rect)
            st = building_states.get(b.building_id, "UNSEARCHED")
            col = state_colors.get(st, theme.BLD_UNINSPECTED)
            if current_target == b.building_id and drone_status == "SCANNING":
                col = theme.BLD_INSPECTING

            pygame.draw.rect(surface, col, pygame.Rect(px - 5, py - 5, 10, 10), border_radius=2)
            pygame.draw.rect(surface, theme.BG_DARK, pygame.Rect(px - 5, py - 5, 10, 10), 1, border_radius=2)

            if selected_id == b.building_id or hovered_id == b.building_id:
                pygame.draw.circle(surface, theme.CYAN, (px, py), 10, 2)
            if reveal_truth and mission_finished and world.is_occupied_truth(b.building_id):
                pygame.draw.circle(surface, theme.BLD_TRUTH_RING, (px, py), 9, 2)

        # 6. Drone Sprite
        dx, dy = self.world_to_screen(drone_pos[0], drone_pos[1], rect)
        if drone_status == "SCANNING":
            pygame.draw.circle(surface, theme.CYAN, (dx, dy), 14, 2)
        for rx, ry in ((-6, -6), (6, -6), (-6, 6), (6, 6)):
            pygame.draw.line(surface, theme.TEXT_PRIMARY, (dx, dy), (dx + rx, dy + ry), 2)
            pygame.draw.circle(surface, theme.CYAN, (dx + rx, dy + ry), 2)
        pygame.draw.circle(surface, theme.TEXT_PRIMARY, (dx, dy), 4)

        # 7. Water-Level Legend & Scale Bar (map corners)
        leg = pygame.Rect(clip_rect.right - 154, clip_rect.y + 8, 146, 62)
        draw_panel(surface, leg, None, fonts, bg=theme.PANEL_BG, border=theme.BORDER)
        surface.blit(fonts.small.render(f"Water: {water_level_m:.2f} m", True, theme.CYAN), (leg.x + 8, leg.y + 6))
        surface.blit(fonts.small.render("Uniform flood model", True, theme.TEXT_SECONDARY), (leg.x + 8, leg.y + 22))
        surface.blit(fonts.small.render("(cells <= water level)", True, theme.TEXT_MUTED), (leg.x + 8, leg.y + 38))

        surface.set_clip(prev_clip)
