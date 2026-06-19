"""Shot direction arrows, angular margin arcs, and ranked shot text overlays."""

import math
from typing import List, Optional, Tuple

from pool_ai.simulation.shot_evaluator import ShotResult


def draw_shot_arrow(
    surface: "pygame.Surface",
    start: Tuple[float, float],
    angle_deg: float,
    length: float = 120.0,
    colour: Tuple[int, int, int] = (255, 255, 255),
    line_width: int = 2,
) -> None:
    """Draw a directional arrow from `start` in `angle_deg` direction."""
    import pygame
    import math

    rad = math.radians(angle_deg)
    end = (
        start[0] + math.cos(rad) * length,
        start[1] + math.sin(rad) * length,
    )

    si, ei = (int(start[0]), int(start[1])), (int(end[0]), int(end[1]))
    pygame.draw.line(surface, colour, si, ei, line_width)

    # Arrowhead
    head_len = 12
    head_angle = math.radians(25)
    for side in (+1, -1):
        ax = end[0] - math.cos(rad + side * head_angle) * head_len
        ay = end[1] - math.sin(rad + side * head_angle) * head_len
        pygame.draw.line(surface, colour, ei, (int(ax), int(ay)), line_width)


def draw_margin_arc(
    surface: "pygame.Surface",
    center: Tuple[float, float],
    centre_angle: float,
    margin_degrees: float,
    radius: float = 80.0,
) -> None:
    """
    Draw a coloured arc indicating the angular tolerance band.

    Colour coding:  green > 10°,  yellow 5-10°,  red < 5°
    """
    import pygame
    import math

    if margin_degrees <= 0:
        return

    if margin_degrees > 10:
        colour = (50, 220, 50)
    elif margin_degrees > 5:
        colour = (240, 200, 30)
    else:
        colour = (220, 50, 50)

    # pygame.draw.arc uses angles in radians, measured from 3-o'clock counter-clockwise
    # Screen coords have y-down, so flip sign
    start_rad = math.radians(-(centre_angle + margin_degrees / 2))
    end_rad   = math.radians(-(centre_angle - margin_degrees / 2))

    rect = pygame.Rect(
        int(center[0] - radius),
        int(center[1] - radius),
        int(radius * 2),
        int(radius * 2),
    )

    # Ensure start < end for pygame.draw.arc
    lo = min(start_rad, end_rad)
    hi = max(start_rad, end_rad)
    pygame.draw.arc(surface, colour, rect, lo, hi, 3)


def draw_shot_ranking(
    surface: "pygame.Surface",
    ranked_shots: List[ShotResult],
    top_n: int = 3,
) -> None:
    """Render a ranked shot list as text in the top-right corner."""
    import pygame

    font = pygame.font.SysFont("monospace", 14)
    x_offset = surface.get_width() - 220
    y_offset = 10

    header = font.render("TOP SHOTS", True, (255, 255, 200))
    surface.blit(header, (x_offset, y_offset))
    y_offset += 20

    for i, shot in enumerate(ranked_shots[:top_n]):
        colour = (255, 255, 255) if i == 0 else (180, 180, 180)
        text = (
            f"#{i+1} {shot.candidate.angle_deg:6.1f}° "
            f"pow={shot.candidate.power:.0f} "
            f"tol=±{shot.margin_degrees/2:.1f}° "
            f"score={shot.score:.0f}"
        )
        label = font.render(text, True, colour)
        surface.blit(label, (x_offset, y_offset))
        y_offset += 18

    # Confidence bar for best shot
    if ranked_shots:
        best = ranked_shots[0]
        _draw_confidence_bar(surface, best.margin_degrees, x_offset, y_offset + 4)


def _draw_confidence_bar(
    surface: "pygame.Surface",
    margin_degrees: float,
    x: int,
    y: int,
    bar_width: int = 200,
    bar_height: int = 10,
) -> None:
    import pygame

    fill = min(1.0, margin_degrees / 20.0)  # 20° = 100%
    colour = (50, 220, 50) if fill > 0.5 else (240, 200, 30) if fill > 0.25 else (220, 50, 50)

    pygame.draw.rect(surface, (60, 60, 60), (x, y, bar_width, bar_height))
    pygame.draw.rect(surface, colour, (x, y, int(bar_width * fill), bar_height))
    pygame.draw.rect(surface, (200, 200, 200), (x, y, bar_width, bar_height), 1)
