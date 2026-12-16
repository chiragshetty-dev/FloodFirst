"""Top navigation bar for switching between Simulation, Analytics, Experiments, and Settings."""

from typing import List, Tuple
import pygame

from ui import theme
from ui.components import Button, draw_badge


NAV_TABS: Tuple[str, ...] = ("Simulation", "Analytics", "Experiments", "Settings")


class TopNavBar:
    """Responsive top navigation bar with logo, screen tabs, and live status."""

    def __init__(self) -> None:
        self.active_tab: str = "Simulation"
        self.buttons: List[Button] = []

    def layout(self, window_width: int) -> None:
        """Recompute tab button rects for the current window width."""
        tab_w = 128
        gap = 8
        start_x = max(230, (window_width - (len(NAV_TABS) * tab_w + (len(NAV_TABS) - 1) * gap)) // 2)
        self.buttons = [
            Button(
                rect=pygame.Rect(start_x + i * (tab_w + gap), 11, tab_w, 34),
                label=tab,
                action=f"nav_{tab}",
                active=(self.active_tab == tab),
            )
            for i, tab in enumerate(NAV_TABS)
        ]

    def handle_click(self, pos: Tuple[int, int]) -> bool:
        """Switch active tab if clicked; returns True if consumed."""
        for btn in self.buttons:
            if btn.hit_test(pos):
                self.active_tab = btn.label
                return True
        return False

    def draw(
        self,
        surface: pygame.Surface,
        fonts: theme.ThemeFonts,
        status_text: str,
        status_color: theme.Color,
        hover_pos: Tuple[int, int],
    ) -> None:
        w = surface.get_width()
        self.layout(w)
        pygame.draw.rect(surface, theme.PANEL_BG, pygame.Rect(0, 0, w, theme.NAV_HEIGHT))
        pygame.draw.line(surface, theme.BORDER, (0, theme.NAV_HEIGHT), (w, theme.NAV_HEIGHT), 1)

        # Logo & app name
        logo_rect = pygame.Rect(14, 11, 34, 34)
        pygame.draw.rect(surface, theme.PRIMARY_BLUE, logo_rect, border_radius=8)
        pygame.draw.rect(surface, theme.CYAN, logo_rect, 1, border_radius=8)
        surface.blit(fonts.heading.render("FF", True, theme.TEXT_PRIMARY), (22, 19))
        surface.blit(fonts.title.render("FloodFirst", True, theme.TEXT_PRIMARY), (56, 12))
        surface.blit(fonts.small.render("Search. Rescue. Save Lives.", True, theme.TEXT_SECONDARY), (56, 33))

        # Navigation tabs
        for btn in self.buttons:
            btn.draw(surface, fonts.body, hovered=btn.rect.collidepoint(hover_pos))

        # Status badge on right
        draw_badge(surface, (w - 150, 15), status_text, status_color, fonts.small)
