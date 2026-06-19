"""
Pygame-based renderer for table, balls, and shot visualisation.

This module has ZERO physics logic — it only consumes GameState and ShotResult.
All rendering is done to an explicit pygame.Surface; the caller controls display.
"""

import io
import logging
from typing import List, Optional, Tuple

import numpy as np

from pool_ai import config
from pool_ai.simulation.state_builder import GameState
from pool_ai.simulation.shot_evaluator import ShotResult

logger = logging.getLogger(__name__)

# Colour palette (R, G, B)
_FELT_GREEN   = (39, 119, 58)
_CUSHION      = (28, 90, 42)
_POCKET_BLACK = (10, 10, 10)
_BALL_COLOURS = {
    "white":  (240, 240, 240),
    "red":    (220, 40,  40),
    "yellow": (240, 200, 20),
}
_TEXT_WHITE = (255, 255, 255)


def init_pygame() -> None:
    """Initialise pygame display subsystem if not already done."""
    import pygame
    if not pygame.get_init():
        pygame.init()


def create_surface(width: int = config.TABLE_WIDTH, height: int = config.TABLE_HEIGHT) -> "pygame.Surface":
    import pygame
    return pygame.Surface((width, height))


def render_game_state(
    game_state: GameState,
    shot_result: Optional[ShotResult] = None,
    surface: Optional["pygame.Surface"] = None,
) -> "pygame.Surface":
    """
    Draw table, cushions, pockets, balls, and optionally the recommended shot.

    Does NOT call pygame.display.flip() — the caller handles that.
    Returns the rendered surface.
    """
    import pygame

    if surface is None:
        surface = create_surface(game_state.table_width, game_state.table_height)

    # Table felt
    surface.fill(_FELT_GREEN)

    # Cushion border
    b = game_state.border_thickness
    w = game_state.table_width
    h = game_state.table_height
    pygame.draw.rect(surface, _CUSHION, (0, 0, w, h), b)

    # Pockets
    for pocket in game_state.pockets:
        pygame.draw.circle(
            surface,
            _POCKET_BLACK,
            (int(pocket.position[0]), int(pocket.position[1])),
            int(pocket.radius),
        )

    # Balls
    for ball in game_state.active_balls:
        colour = _BALL_COLOURS.get(ball.color, (180, 180, 180))
        pos = (int(ball.position[0]), int(ball.position[1]))
        pygame.draw.circle(surface, colour, pos, int(ball.radius))
        # Ball outline for visibility
        pygame.draw.circle(surface, (0, 0, 0), pos, int(ball.radius), 1)

    return surface


def render_shot_preview(
    game_state: GameState,
    shot_result: ShotResult,
    surface: Optional["pygame.Surface"] = None,
) -> "pygame.Surface":
    """Render table state with shot trajectory trail and directional arrow."""
    import pygame
    from pool_ai.visualization import overlays

    surface = render_game_state(game_state, surface=surface)

    wb = game_state.white_ball
    white_pos = (wb.position[0], wb.position[1])

    # Draw trajectory if available
    if shot_result.outcome.trajectory:
        pts = [(int(x), int(y)) for x, y in shot_result.outcome.trajectory]
        if len(pts) >= 2:
            pygame.draw.lines(surface, (200, 200, 200), False, pts, 1)

    overlays.draw_shot_arrow(surface, white_pos, shot_result.candidate.angle_deg)
    overlays.draw_margin_arc(
        surface,
        white_pos,
        shot_result.candidate.angle_deg,
        shot_result.margin_degrees,
    )

    return surface


def render_full_analysis(
    game_state: GameState,
    ranked_shots: List[ShotResult],
    show_top_n: int = 3,
) -> "pygame.Surface":
    """Render the table with all ranked shots overlaid, best shot highlighted."""
    import pygame
    from pool_ai.visualization import overlays

    surface = render_game_state(game_state)

    if not ranked_shots:
        return surface

    # Draw top N shots (dimmed), best shot highlighted
    for i, shot in enumerate(ranked_shots[1:show_top_n]):
        alpha_colour = (100, 200, 100)  # muted green
        wb = game_state.white_ball
        overlays.draw_shot_arrow(
            surface,
            (wb.position[0], wb.position[1]),
            shot.candidate.angle_deg,
            colour=alpha_colour,
            length=60,
        )

    # Best shot — full overlay
    best = ranked_shots[0]
    wb = game_state.white_ball
    wp = (wb.position[0], wb.position[1])

    if best.outcome.trajectory:
        pts = [(int(x), int(y)) for x, y in best.outcome.trajectory]
        if len(pts) >= 2:
            pygame.draw.lines(surface, (255, 255, 100), False, pts, 2)

    overlays.draw_shot_arrow(surface, wp, best.candidate.angle_deg, colour=(255, 255, 255))
    overlays.draw_margin_arc(surface, wp, best.candidate.angle_deg, best.margin_degrees)
    overlays.draw_shot_ranking(surface, ranked_shots[:show_top_n])

    return surface


def surface_to_jpeg_bytes(surface: "pygame.Surface", quality: int = 85) -> bytes:
    """Convert a pygame Surface to JPEG bytes (for API responses)."""
    import pygame
    from PIL import Image

    raw = pygame.image.tostring(surface, "RGB")
    w, h = surface.get_size()
    img = Image.frombytes("RGB", (w, h), raw)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def animate_simulation(
    game_state: GameState,
    shot_result: ShotResult,
    fps: int = 60,
    speed_multiplier: int = 3,
    window_title: str = "Pool AI — Shot Replay",
) -> None:
    """
    Animate the frame_history of a shot result in a Pygame window.

    speed_multiplier: advance this many physics frames per display frame
    (1 = real-time 60fps, 3 = 3× speed, etc.)
    Press Q or close to exit early.
    """
    import pygame
    from pool_ai.visualization import overlays

    frame_history = shot_result.outcome.frame_history
    if not frame_history:
        logger.warning("No frame history recorded — cannot animate")
        return

    init_pygame()
    screen = pygame.display.set_mode(
        (game_state.table_width, game_state.table_height)
    )
    pygame.display.set_caption(window_title)
    clock = pygame.time.Clock()

    # Build a lookup of ball colours by id
    colour_map = {b.id: b.color for b in game_state.balls}
    radius = int(config.BALL_RADIUS)

    # Track which balls have been potted (disappear from frame_history)
    all_ids = set(colour_map.keys())

    frame_idx = 0
    running = True
    while running and frame_idx < len(frame_history):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_q, pygame.K_ESCAPE):
                running = False

        # Draw table background
        screen.fill(_FELT_GREEN)
        b = game_state.border_thickness
        w, h = game_state.table_width, game_state.table_height
        pygame.draw.rect(screen, _CUSHION, (0, 0, w, h), b)

        # Pockets
        for pocket in game_state.pockets:
            pygame.draw.circle(
                screen, _POCKET_BLACK,
                (int(pocket.position[0]), int(pocket.position[1])),
                int(pocket.radius),
            )

        # Balls at current frame
        positions = frame_history[frame_idx]
        for ball_id, (x, y) in positions.items():
            colour = _BALL_COLOURS.get(colour_map.get(ball_id, ""), (180, 180, 180))
            pygame.draw.circle(screen, colour, (int(x), int(y)), radius)
            pygame.draw.circle(screen, (0, 0, 0), (int(x), int(y)), radius, 1)

        # HUD — frame counter and shot info
        font = pygame.font.SysFont("monospace", 13)
        info = font.render(
            f"angle={shot_result.candidate.angle_deg:.1f}°  "
            f"power={shot_result.candidate.power:.0f}  "
            f"frame {frame_idx}/{len(frame_history)}",
            True, (220, 220, 220),
        )
        screen.blit(info, (8, 8))

        pygame.display.flip()
        clock.tick(fps)
        frame_idx += speed_multiplier

    # Hold final frame until user closes
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_q, pygame.K_ESCAPE):
                running = False
        clock.tick(30)

    pygame.quit()


def display_result(
    game_state: GameState,
    ranked_shots: List[ShotResult],
    window_title: str = "Pool AI — Shot Recommendation",
) -> None:
    """
    Open a Pygame window and display the analysis result.

    Blocks until the user closes the window or presses Q/Escape.
    """
    import pygame

    init_pygame()
    screen = pygame.display.set_mode(
        (game_state.table_width, game_state.table_height)
    )
    pygame.display.set_caption(window_title)

    surface = render_full_analysis(game_state, ranked_shots)
    screen.blit(surface, (0, 0))
    pygame.display.flip()

    clock = pygame.time.Clock()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_q, pygame.K_ESCAPE):
                running = False
        clock.tick(30)

    pygame.quit()
