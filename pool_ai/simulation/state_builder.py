"""Convert vision outputs into the canonical GameState used by the simulation."""

import copy
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from pool_ai import config
from pool_ai.vision.ball_detection import DetectedBall

logger = logging.getLogger(__name__)


@dataclass
class Ball:
    id: int
    position: np.ndarray   # shape (2,), float64
    velocity: np.ndarray   # shape (2,), float64
    color: str             # "red" | "yellow" | "white"
    radius: float = float(config.BALL_RADIUS)
    is_active: bool = True

    def reset_velocity(self) -> None:
        self.velocity = np.zeros(2, dtype=np.float64)


@dataclass
class Pocket:
    id: int
    position: np.ndarray   # shape (2,), float64
    radius: float = float(config.POCKET_RADIUS)


@dataclass
class GameState:
    balls: List[Ball]
    pockets: List[Pocket]
    table_width: int = config.TABLE_WIDTH
    table_height: int = config.TABLE_HEIGHT
    border_thickness: int = config.BORDER_THICKNESS
    white_ball_id: int = 0

    @property
    def white_ball(self) -> Ball:
        return self.balls[self.white_ball_id]

    @property
    def target_balls(self) -> List[Ball]:
        return [b for b in self.balls if b.color != "white" and b.is_active]

    @property
    def active_balls(self) -> List[Ball]:
        return [b for b in self.balls if b.is_active]

    def deep_copy(self) -> "GameState":
        """Full copy for simulation; does not mutate the original."""
        new_balls = [
            Ball(
                id=b.id,
                position=b.position.copy(),
                velocity=b.velocity.copy(),
                color=b.color,
                radius=b.radius,
                is_active=b.is_active,
            )
            for b in self.balls
        ]
        new_pockets = [
            Pocket(id=p.id, position=p.position.copy(), radius=p.radius)
            for p in self.pockets
        ]
        return GameState(
            balls=new_balls,
            pockets=new_pockets,
            table_width=self.table_width,
            table_height=self.table_height,
            border_thickness=self.border_thickness,
            white_ball_id=self.white_ball_id,
        )


# ── Builder functions ────────────────────────────────────────────────────────────

def build_game_state(
    detected_balls: List[DetectedBall],
    table_width: int = config.TABLE_WIDTH,
    table_height: int = config.TABLE_HEIGHT,
    border_thickness: int = config.BORDER_THICKNESS,
) -> GameState:
    """
    Convert a list of DetectedBall (from vision) into a GameState.

    Raises ValueError if no white ball is found among detected balls.
    """
    white_balls  = [b for b in detected_balls if b.color == "white"]
    coloured     = [b for b in detected_balls if b.color != "white"]

    if not white_balls:
        raise ValueError(
            "No white (cue) ball detected. Cannot build game state. "
            "Check lighting or use --manual-homography."
        )

    if len(white_balls) > 1:
        # Keep the highest-confidence white ball detection
        white_balls.sort(key=lambda b: b.confidence, reverse=True)
        logger.warning("Multiple white ball candidates; keeping highest-confidence one at %s", white_balls[0].center)

    # White ball gets id=0 and is listed first so white_ball_id=0 always
    balls: List[Ball] = []
    ball_id = 0

    wb = white_balls[0]
    balls.append(Ball(
        id=ball_id,
        position=np.array(wb.center, dtype=np.float64),
        velocity=np.zeros(2, dtype=np.float64),
        color="white",
    ))
    ball_id += 1

    for db in coloured:
        balls.append(Ball(
            id=ball_id,
            position=np.array(db.center, dtype=np.float64),
            velocity=np.zeros(2, dtype=np.float64),
            color=db.color,
        ))
        ball_id += 1

    pockets = build_pocket_positions(table_width, table_height, border_thickness)

    logger.info(
        "GameState built: %d balls (%d coloured), %d pockets",
        len(balls), len(coloured), len(pockets),
    )
    return GameState(
        balls=balls,
        pockets=pockets,
        table_width=table_width,
        table_height=table_height,
        border_thickness=border_thickness,
        white_ball_id=0,
    )


def build_pocket_positions(
    table_width: int = config.TABLE_WIDTH,
    table_height: int = config.TABLE_HEIGHT,
    border_thickness: int = config.BORDER_THICKNESS,
) -> List[Pocket]:
    """
    Compute absolute pocket positions from config relative fractions.

    Uses the border_thickness to ensure side/corner pockets sit on the cushion,
    not off-screen (fixes the top-centre pocket bug from the notebooks).
    """
    pockets = []
    for i, (xf, yf) in enumerate(config.POCKET_RELATIVE_POSITIONS):
        x = xf * table_width
        y = yf * table_height
        # Clamp so pocket centre is always inside the table area
        x = max(border_thickness, min(table_width  - border_thickness, x))
        y = max(border_thickness, min(table_height - border_thickness, y))
        pockets.append(Pocket(id=i, position=np.array([x, y], dtype=np.float64)))
    return pockets
