"""
PyMunk-based headless physics engine.

Physics runs entirely without Pygame — space.step(dt) only.
Pygame is imported nowhere in this module.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pymunk

from pool_ai import config
from pool_ai.simulation.state_builder import Ball, GameState, Pocket

logger = logging.getLogger(__name__)

_FRICTION_COEFF = config.STATIC_FRICTION + config.ROLLING_FRICTION
_DT = 1 / 60.0  # physics time-step (seconds per tick)


@dataclass
class SimulationResult:
    potted_balls: List[int]           # IDs of non-white balls that entered pockets
    white_ball_potted: bool           # True = scratch / foul
    final_positions: Dict[int, Tuple[float, float]]
    steps_taken: int
    outcome: str                      # "pot" | "scratch" | "no_pot" | "timeout"
    wall_bounces: int = 0             # number of times white ball hit a cushion
    trajectory: List[Tuple[float, float]] = field(default_factory=list)
    # Full per-step positions for all balls: list of {ball_id: (x,y)} snapshots
    frame_history: List[Dict[int, Tuple[float, float]]] = field(default_factory=list)


# ── Space construction ─────────────────────────────────────────────────────────

def create_physics_space(
    game_state: GameState,
) -> Tuple[pymunk.Space, Dict[int, pymunk.Body]]:
    """
    Build a pymunk.Space from GameState.

    Returns (space, {ball_id: body}) mapping.
    """
    space = pymunk.Space()
    space.gravity = (0, 0)   # top-down view — no gravity

    _add_walls(space, game_state)

    bodies: Dict[int, pymunk.Body] = {}
    for ball in game_state.active_balls:
        body, shape = _make_ball_body(ball)
        space.add(body, shape)
        bodies[ball.id] = body

    return space, bodies


def _add_walls(space: pymunk.Space, gs: GameState) -> None:
    """Add four static cushion segments inside the border."""
    b = gs.border_thickness
    w = gs.table_width
    h = gs.table_height
    walls = [
        ((b, b), (w - b, b)),          # top
        ((w - b, b), (w - b, h - b)),  # right
        ((w - b, h - b), (b, h - b)),  # bottom
        ((b, h - b), (b, b)),          # left
    ]
    for a, end in walls:
        seg = pymunk.Segment(space.static_body, a, end, 1)
        seg.elasticity = config.WALL_RESTITUTION
        seg.friction = 0
        space.add(seg)


def _make_ball_body(ball: Ball) -> Tuple[pymunk.Body, pymunk.Circle]:
    mass = 1.0
    moment = pymunk.moment_for_circle(mass, 0, ball.radius)
    body = pymunk.Body(mass, moment)
    body.position = (ball.position[0], ball.position[1])
    body.velocity = (ball.velocity[0], ball.velocity[1])

    shape = pymunk.Circle(body, ball.radius)
    shape.elasticity = config.RESTITUTION
    shape.friction = 0   # friction applied manually per step for transparency
    return body, shape


# ── Simulation loop ────────────────────────────────────────────────────────────

def run_simulation_to_completion(
    game_state: GameState,
    initial_velocity: np.ndarray,
    record_trajectory: bool = False,
    record_frames: bool = False,
) -> SimulationResult:
    """
    Apply initial_velocity to white ball, run until all balls stop or a ball is potted.

    This is the hot path — called thousands of times during shot evaluation.
    Returns immediately when the first non-white ball is potted.
    """
    gs = game_state.deep_copy()
    gs.white_ball.velocity = initial_velocity.copy()

    space, bodies = create_physics_space(gs)

    potted_ids: List[int] = []
    white_potted = False
    wall_bounces = 0
    trajectory: List[Tuple[float, float]] = []
    frame_history: List[Dict[int, Tuple[float, float]]] = []

    prev_white_vel = np.array(bodies[gs.white_ball_id].velocity)

    for step in range(config.MAX_SIM_STEPS):
        _apply_friction(bodies)
        space.step(_DT)

        # Record white ball trajectory if requested
        if record_trajectory:
            wp = bodies[gs.white_ball_id].position
            trajectory.append((wp.x, wp.y))

        # Record all ball positions for visual replay
        if record_frames:
            frame_history.append(_get_positions(bodies))

        # Detect wall bounces for the white ball
        white_body = bodies[gs.white_ball_id]
        cur_vel = np.array(white_body.velocity)
        if len(prev_white_vel) and np.dot(prev_white_vel, cur_vel) < 0:
            wall_bounces += 1
        prev_white_vel = cur_vel

        # Pocket collision check
        for ball_id, body in list(bodies.items()):
            pos = np.array([body.position.x, body.position.y])
            for pocket in gs.pockets:
                if np.linalg.norm(pos - pocket.position) < pocket.radius:
                    if ball_id == gs.white_ball_id:
                        white_potted = True
                    else:
                        potted_ids.append(ball_id)
                    space.remove(body, body.shapes.pop())
                    del bodies[ball_id]
                    break

        if white_potted or potted_ids:
            # Return as soon as any ball is potted
            final_pos = _get_positions(bodies)
            outcome = "scratch" if white_potted else "pot"
            return SimulationResult(
                potted_balls=potted_ids,
                white_ball_potted=white_potted,
                final_positions=final_pos,
                steps_taken=step + 1,
                outcome=outcome,
                wall_bounces=wall_bounces,
                trajectory=trajectory,
                frame_history=frame_history,
            )

        # Check if all balls have stopped
        if not bodies or _all_stopped(bodies):
            break

    final_pos = _get_positions(bodies)
    return SimulationResult(
        potted_balls=potted_ids,
        white_ball_potted=white_potted,
        final_positions=final_pos,
        steps_taken=config.MAX_SIM_STEPS,
        outcome="timeout" if not _all_stopped(bodies) else "no_pot",
        wall_bounces=wall_bounces,
        trajectory=trajectory,
        frame_history=frame_history,
    )


def _apply_friction(bodies: Dict[int, pymunk.Body]) -> None:
    """Per-step speed-proportional deceleration (frame-rate-independent model)."""
    for body in bodies.values():
        vx, vy = body.velocity
        speed = (vx ** 2 + vy ** 2) ** 0.5
        if speed < config.VELOCITY_THRESHOLD:
            body.velocity = (0.0, 0.0)
        else:
            factor = max(0.0, 1.0 - _FRICTION_COEFF)
            body.velocity = (vx * factor, vy * factor)


def _all_stopped(bodies: Dict[int, pymunk.Body]) -> bool:
    for body in bodies.values():
        vx, vy = body.velocity
        if (vx ** 2 + vy ** 2) ** 0.5 >= config.VELOCITY_THRESHOLD:
            return False
    return True


def _get_positions(bodies: Dict[int, pymunk.Body]) -> Dict[int, Tuple[float, float]]:
    return {
        bid: (body.position.x, body.position.y)
        for bid, body in bodies.items()
    }
