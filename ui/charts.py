"""Data-driven Pygame chart renderers for Water Forecast, Analytics, and Experiments."""

from typing import List, Optional, Sequence, Tuple
import math
import pygame

from ui import theme


def draw_line_chart(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fonts: theme.ThemeFonts,
    title: str,
    series: Sequence[Tuple[str, Sequence[Tuple[float, float]], theme.Color]],
    x_label: str = "",
    y_label: str = "",
    y_min: Optional[float] = None,
    y_max: Optional[float] = None,
    v_line_x: Optional[float] = None,
    h_line_y: Optional[Tuple[float, str, theme.Color]] = None,
) -> None:
    """Render a clean, restrained dark-theme line chart from actual simulation data."""
    pygame.draw.rect(surface, theme.INPUT_BG, rect, border_radius=6)
    pygame.draw.rect(surface, theme.BORDER, rect, 1, border_radius=6)
    surface.blit(fonts.small.render(title, True, theme.TEXT_PRIMARY), (rect.x + 10, rect.y + 6))

    plot = pygame.Rect(rect.x + 44, rect.y + 24, max(40, rect.width - 56), max(30, rect.height - 44))
    pygame.draw.line(surface, theme.BORDER_BRIGHT, (plot.x, plot.y), (plot.x, plot.bottom), 1)
    pygame.draw.line(surface, theme.BORDER_BRIGHT, (plot.x, plot.bottom), (plot.right, plot.bottom), 1)

    all_pts = [pt for _, pts, _ in series for pt in pts]
    if not all_pts:
        surface.blit(fonts.small.render("No simulation data", True, theme.TEXT_MUTED), (plot.x + 10, plot.centery - 6))
        return

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    x_lo, x_hi = min(xs), max(xs)
    if math.isclose(x_lo, x_hi):
        x_hi = x_lo + 1.0
    y_lo = y_min if y_min is not None else min(ys)
    y_hi = y_max if y_max is not None else max(ys)
    if math.isclose(y_lo, y_hi):
        y_hi = y_lo + 1.0

    def to_px(xv: float, yv: float) -> Tuple[int, int]:
        px = plot.x + int(((xv - x_lo) / (x_hi - x_lo)) * plot.width)
        py = plot.bottom - int(((yv - y_lo) / (y_hi - y_lo)) * plot.height)
        return px, max(plot.y, min(plot.bottom, py))

    # Subtle horizontal gridlines
    for frac in (0.25, 0.5, 0.75, 1.0):
        gy = plot.bottom - int(frac * plot.height)
        pygame.draw.line(surface, theme.GRID_LINE, (plot.x + 1, gy), (plot.right, gy), 1)

    if h_line_y is not None:
        hy_val, hy_lbl, hy_col = h_line_y
        if y_lo <= hy_val <= y_hi:
            _, hy = to_px(x_lo, hy_val)
            pygame.draw.line(surface, hy_col, (plot.x, hy), (plot.right, hy), 1)
            surface.blit(fonts.small.render(hy_lbl, True, hy_col), (plot.right - 95, max(plot.y, hy - 14)))

    for _, pts, col in series:
        if len(pts) >= 2:
            px_pts = [to_px(px, py) for px, py in pts]
            pygame.draw.lines(surface, col, False, px_pts, 2)
        elif len(pts) == 1:
            pygame.draw.circle(surface, col, to_px(*pts[0]), 3)

    if v_line_x is not None and x_lo <= v_line_x <= x_hi:
        vx, _ = to_px(v_line_x, y_lo)
        pygame.draw.line(surface, theme.CYAN, (vx, plot.y), (vx, plot.bottom), 1)

    surface.blit(fonts.small.render(f"{y_hi:.1f}", True, theme.TEXT_MUTED), (rect.x + 6, plot.y - 2))
    surface.blit(fonts.small.render(f"{y_lo:.1f}", True, theme.TEXT_MUTED), (rect.x + 6, plot.bottom - 10))
    if x_label:
        lbl_s = fonts.small.render(x_label, True, theme.TEXT_MUTED)
        surface.blit(lbl_s, (plot.centerx - lbl_s.get_width() // 2, plot.bottom + 3))
    if y_label:
        surface.blit(fonts.small.render(y_label, True, theme.TEXT_MUTED), (rect.x + 6, plot.centery - 6))


def draw_bar_chart(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fonts: theme.ThemeFonts,
    title: str,
    bars: Sequence[Tuple[str, float, theme.Color]],
    y_max: Optional[float] = None,
) -> None:
    """Render a clean vertical bar chart."""
    pygame.draw.rect(surface, theme.INPUT_BG, rect, border_radius=6)
    pygame.draw.rect(surface, theme.BORDER, rect, 1, border_radius=6)
    surface.blit(fonts.small.render(title, True, theme.TEXT_PRIMARY), (rect.x + 10, rect.y + 6))

    if not bars:
        surface.blit(fonts.small.render("No data", True, theme.TEXT_MUTED), (rect.x + 12, rect.centery))
        return

    plot = pygame.Rect(rect.x + 36, rect.y + 26, max(40, rect.width - 48), max(30, rect.height - 50))
    max_v = y_max if y_max is not None else max(1e-6, max(v for _, v, _ in bars))
    n = len(bars)
    slot_w = plot.width / max(1, n)
    bar_w = max(8, int(slot_w * 0.55))

    for i, (lbl, val, col) in enumerate(bars):
        bx = int(plot.x + i * slot_w + (slot_w - bar_w) / 2)
        bh = int((max(0.0, val) / max_v) * plot.height)
        by = plot.bottom - bh
        pygame.draw.rect(surface, col, pygame.Rect(bx, by, bar_w, bh), border_radius=3)
        val_txt = fonts.small.render(f"{val:.1f}" if val % 1 else f"{int(val)}", True, theme.TEXT_PRIMARY)
        surface.blit(val_txt, (bx + bar_w // 2 - val_txt.get_width() // 2, max(plot.y, by - 14)))
        cat_txt = fonts.small.render(lbl[:10], True, theme.TEXT_SECONDARY)
        surface.blit(cat_txt, (bx + bar_w // 2 - cat_txt.get_width() // 2, plot.bottom + 4))
