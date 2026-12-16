"""Visual theme, colour palette, typography, and layout spacing for FloodFirst."""

from dataclasses import dataclass
from typing import Dict, Tuple
import pygame


Color = Tuple[int, int, int]

# Core Command-Centre Palette
BG_DARK: Color = (7, 19, 33)              # #071321
PANEL_BG: Color = (13, 30, 50)            # #0D1E32
SECONDARY_PANEL_BG: Color = (18, 41, 67)  # #122943
INPUT_BG: Color = (9, 22, 37)             # #091625
BORDER: Color = (35, 63, 93)              # #233F5D
BORDER_BRIGHT: Color = (54, 96, 140)

PRIMARY_BLUE: Color = (8, 126, 255)       # #087EFF
CYAN: Color = (32, 200, 245)              # #20C8F5
SUCCESS_GREEN: Color = (32, 217, 138)     # #20D98A
WARNING_AMBER: Color = (255, 170, 50)     # #FFAA32
CRITICAL_RED: Color = (255, 67, 87)       # #FF4357

TEXT_PRIMARY: Color = (243, 247, 252)     # #F3F7FC
TEXT_SECONDARY: Color = (169, 184, 202)   # #A9B8CA
TEXT_MUTED: Color = (114, 134, 158)

# Map & Terrain Colours
TERRAIN_LOW: Color = (40, 74, 64)
TERRAIN_HIGH: Color = (88, 114, 92)
GRID_LINE: Color = (28, 52, 68)
FLOOD_SHALLOW: Color = (18, 92, 168)
FLOOD_DEEP: Color = (8, 44, 96)

# Building States
BLD_UNINSPECTED: Color = (220, 228, 238)
BLD_SELECTED: Color = CYAN
BLD_INSPECTING: Color = PRIMARY_BLUE
BLD_SCANNED_NONE: Color = (94, 114, 138)
BLD_FOUND: Color = SUCCESS_GREEN
BLD_DEADLINE_INFEASIBLE: Color = WARNING_AMBER
BLD_EXPIRED: Color = CRITICAL_RED
BLD_TEMP_INFEASIBLE: Color = (168, 142, 92)
BLD_TRUTH_RING: Color = (236, 72, 153)

# Layout Constants
DEFAULT_WINDOW_SIZE: Tuple[int, int] = (1600, 900)
MIN_WINDOW_SIZE: Tuple[int, int] = (1180, 700)
NAV_HEIGHT: int = 56
PADDING: int = 12
RADIUS: int = 8


@dataclass
class ThemeFonts:
    """Typography hierarchy initialized once after `pygame.init()`."""

    title: pygame.font.Font
    heading: pygame.font.Font
    body: pygame.font.Font
    small: pygame.font.Font
    mono: pygame.font.Font


def load_fonts() -> ThemeFonts:
    """Load clean system sans/mono fonts with safe fallbacks."""
    return ThemeFonts(
        title=pygame.font.SysFont("segoeui,arial,consolas", 18, bold=True),
        heading=pygame.font.SysFont("segoeui,arial,consolas", 15, bold=True),
        body=pygame.font.SysFont("segoeui,arial,consolas", 13),
        small=pygame.font.SysFont("segoeui,arial,consolas", 11),
        mono=pygame.font.SysFont("consolas,couriernew", 12),
    )


ALERT_COLORS: Dict[str, Color] = {
    "EXPIRED": CRITICAL_RED,
    "DEADLINE_INFEASIBLE": WARNING_AMBER,
    "TEMPORARILY_PHYSICALLY_INFEASIBLE": (168, 142, 92),
    "FOUND": SUCCESS_GREEN,
}
