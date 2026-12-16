"""Reusable Pygame UI components for FloodFirst."""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple
import pygame

from ui import theme


def draw_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    title: Optional[str] = None,
    fonts: Optional[theme.ThemeFonts] = None,
    bg: theme.Color = theme.PANEL_BG,
    border: theme.Color = theme.BORDER,
) -> None:
    """Draw a rounded command-centre panel with optional header title."""
    pygame.draw.rect(surface, bg, rect, border_radius=theme.RADIUS)
    pygame.draw.rect(surface, border, rect, 1, border_radius=theme.RADIUS)
    if title and fonts is not None:
        lbl = fonts.heading.render(title, True, theme.TEXT_PRIMARY)
        surface.blit(lbl, (rect.x + 14, rect.y + 10))
        pygame.draw.line(
            surface,
            theme.BORDER,
            (rect.x + 12, rect.y + 34),
            (rect.right - 12, rect.y + 34),
            1,
        )


def draw_badge(
    surface: pygame.Surface,
    pos: Tuple[int, int],
    text: str,
    color: theme.Color,
    font: pygame.font.Font,
) -> pygame.Rect:
    """Draw a compact status pill badge and return its bounding rect."""
    txt_surf = font.render(text, True, theme.TEXT_PRIMARY)
    rect = pygame.Rect(pos[0], pos[1], txt_surf.get_width() + 16, txt_surf.get_height() + 6)
    bg = (max(0, color[0] // 4), max(0, color[1] // 4), max(0, color[2] // 4))
    pygame.draw.rect(surface, bg, rect, border_radius=10)
    pygame.draw.rect(surface, color, rect, 1, border_radius=10)
    surface.blit(txt_surf, (rect.x + 8, rect.y + 3))
    return rect


def draw_progress_bar(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fraction: float,
    fill_color: theme.Color = theme.PRIMARY_BLUE,
    marker_fraction: Optional[float] = None,
    marker_color: theme.Color = theme.CRITICAL_RED,
) -> None:
    """Draw a clean progress bar with optional threshold marker (e.g. 20% reserve)."""
    clamped = max(0.0, min(1.0, fraction))
    pygame.draw.rect(surface, theme.INPUT_BG, rect, border_radius=4)
    pygame.draw.rect(surface, theme.BORDER, rect, 1, border_radius=4)
    if clamped > 0.0:
        fill_w = max(2, int(rect.width * clamped))
        pygame.draw.rect(
            surface,
            fill_color,
            pygame.Rect(rect.x, rect.y, fill_w, rect.height),
            border_radius=4,
        )
    if marker_fraction is not None:
        mx = rect.x + int(rect.width * max(0.0, min(1.0, marker_fraction)))
        pygame.draw.line(surface, marker_color, (mx, rect.y - 2), (mx, rect.bottom + 2), 2)


@dataclass
class Button:
    """Interactive push button."""

    rect: pygame.Rect
    label: str
    action: str
    active: bool = False
    enabled: bool = True
    primary: bool = False

    def draw(
        self,
        surface: pygame.Surface,
        font: pygame.font.Font,
        hovered: bool = False,
    ) -> None:
        if not self.enabled:
            bg = theme.INPUT_BG
            border = theme.BORDER
            fg = theme.TEXT_MUTED
        elif self.active or self.primary:
            bg = theme.PRIMARY_BLUE
            border = theme.CYAN if hovered else theme.PRIMARY_BLUE
            fg = theme.TEXT_PRIMARY
        elif hovered:
            bg = theme.SECONDARY_PANEL_BG
            border = theme.BORDER_BRIGHT
            fg = theme.TEXT_PRIMARY
        else:
            bg = theme.SECONDARY_PANEL_BG
            border = theme.BORDER
            fg = theme.TEXT_SECONDARY

        pygame.draw.rect(surface, bg, self.rect, border_radius=6)
        pygame.draw.rect(surface, border, self.rect, 1, border_radius=6)
        txt = font.render(self.label, True, fg)
        surface.blit(txt, txt.get_rect(center=self.rect.center))

    def hit_test(self, pos: Tuple[int, int]) -> bool:
        return self.enabled and self.rect.collidepoint(pos)


@dataclass
class Dropdown:
    """Interactive dropdown selector."""

    rect: pygame.Rect
    options: Sequence[str]
    selected_index: int = 0
    is_open: bool = False
    enabled: bool = True
    on_select: Optional[Callable[[int, str], None]] = None
    _option_rects: List[pygame.Rect] = field(default_factory=list)

    @property
    def selected_value(self) -> str:
        return self.options[self.selected_index]

    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        border = theme.CYAN if self.is_open else theme.BORDER
        bg = theme.INPUT_BG if self.enabled else theme.PANEL_BG
        fg = theme.TEXT_PRIMARY if self.enabled else theme.TEXT_MUTED

        pygame.draw.rect(surface, bg, self.rect, border_radius=6)
        pygame.draw.rect(surface, border, self.rect, 1, border_radius=6)
        lbl = font.render(self.selected_value, True, fg)
        surface.blit(lbl, (self.rect.x + 10, self.rect.y + (self.rect.height - lbl.get_height()) // 2))
        arrow = font.render("v" if not self.is_open else "^", True, theme.TEXT_SECONDARY)
        surface.blit(arrow, (self.rect.right - 20, self.rect.y + (self.rect.height - arrow.get_height()) // 2))

    def draw_menu(self, surface: pygame.Surface, font: pygame.font.Font, hover_pos: Tuple[int, int]) -> None:
        """Draw expanded dropdown menu on top of other panels."""
        self._option_rects = []
        if not self.is_open or not self.enabled:
            return
        item_h = self.rect.height
        menu_rect = pygame.Rect(self.rect.x, self.rect.bottom + 2, self.rect.width, item_h * len(self.options))
        pygame.draw.rect(surface, theme.SECONDARY_PANEL_BG, menu_rect, border_radius=6)
        pygame.draw.rect(surface, theme.BORDER_BRIGHT, menu_rect, 1, border_radius=6)

        for idx, opt in enumerate(self.options):
            r = pygame.Rect(menu_rect.x, menu_rect.y + idx * item_h, menu_rect.width, item_h)
            self._option_rects.append(r)
            if r.collidepoint(hover_pos) or idx == self.selected_index:
                pygame.draw.rect(surface, theme.PRIMARY_BLUE if idx == self.selected_index else theme.PANEL_BG, r, border_radius=4)
            txt = font.render(opt, True, theme.TEXT_PRIMARY)
            surface.blit(txt, (r.x + 10, r.y + (item_h - txt.get_height()) // 2))

    def handle_click(self, pos: Tuple[int, int]) -> bool:
        """Handle mouse click; returns True if click was consumed by the dropdown."""
        if not self.enabled:
            self.is_open = False
            return False
        if self.is_open:
            for idx, r in enumerate(self._option_rects):
                if r.collidepoint(pos):
                    self.selected_index = idx
                    self.is_open = False
                    if self.on_select is not None:
                        self.on_select(idx, self.options[idx])
                    return True
            self.is_open = False
            if self.rect.collidepoint(pos):
                return True
            return False
        if self.rect.collidepoint(pos):
            self.is_open = True
            return True
        return False
