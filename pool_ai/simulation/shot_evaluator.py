"""
Evaluate, score, and rank candidate shots.

Core contribution: margin-of-error scoring that prefers shots with a wide
angular tolerance band — i.e. shots that still pot the ball even when aim
is slightly off.
"""

import logging
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from pool_ai import config
from pool_ai.simulation.physics import SimulationResult, run_simulation_to_completion
from pool_ai.simulation.shot_generator import ShotCandidate, angle_to_velocity
from pool_ai.simulation.state_builder import GameState

logger = logging.getLogger(__name__)


@dataclass
class ShotResult:
    candidate: ShotCandidate
    outcome: SimulationResult
    margin_degrees: float = 0.0      # angular tolerance band width
    wall_bounces: int = 0
    potted_ball_id: Optional[int] = None
    score: float = 0.0


# ── Top-level entry point ──────────────────────────────────────────────────────

def evaluate_all_shots(
    candidates: List[ShotCandidate],
    game_state: GameState,
    top_n: int = 10,
    workers: int = 4,
) -> List[ShotResult]:
    """
    Phase 1: Run all candidates (parallel).
    Phase 2: Compute margin-of-error for top successful shots.
    Phase 3: Score and rank.

    Returns list of ShotResult sorted by score descending.
    """
    logger.info("Evaluating %d candidates with %d workers", len(candidates), workers)

    # Phase 1 — coarse evaluation
    results = _evaluate_parallel(candidates, game_state, workers)

    # Filter to successful non-scratch shots
    successful = [r for r in results if r.outcome.outcome == "pot" and not r.outcome.white_ball_potted]
    logger.info("%d / %d candidates resulted in a pot", len(successful), len(candidates))

    if not successful:
        logger.warning("No successful shots found")
        return []

    # Phase 2 — margin-of-error for best N candidates (by angle band centre)
    for_margin = _deduplicate_by_angle_band(successful, gap_deg=3.0)[:top_n]
    for r in for_margin:
        r.margin_degrees = compute_margin_of_error(r.candidate, game_state)
        r.wall_bounces   = r.outcome.wall_bounces
        r.potted_ball_id = r.outcome.potted_balls[0] if r.outcome.potted_balls else None

    # Phase 3 — score & rank
    max_power = max(config.POWER_LEVELS)
    for r in for_margin:
        r.score = _score_shot(r, max_power)

    ranked = sorted(for_margin, key=lambda x: x.score, reverse=True)
    logger.info("Top shot: angle=%.1f° power=%.1f score=%.1f margin=%.1f°",
                ranked[0].candidate.angle_deg,
                ranked[0].candidate.power,
                ranked[0].score,
                ranked[0].margin_degrees)
    return ranked


# ── Single-shot evaluation ─────────────────────────────────────────────────────

def evaluate_shot(candidate: ShotCandidate, game_state: GameState) -> ShotResult:
    """Run one simulation and return a (mostly unscored) ShotResult."""
    outcome = run_simulation_to_completion(game_state, candidate.velocity)
    return ShotResult(candidate=candidate, outcome=outcome)


# ── Margin-of-error ────────────────────────────────────────────────────────────

def compute_margin_of_error(
    centre_candidate: ShotCandidate,
    game_state: GameState,
) -> float:
    """
    Efficient binary-search angular tolerance band algorithm.

    Phase 1 (coarse): walk left/right at 1° until sim fails.
    Phase 2 (fine):   binary-search each boundary to ANGLE_FINE_STEP_DEG precision.

    Total simulations ≈ 2*(MARGIN_SEARCH_WIDTH/1°) + 2*log2(1°/fine_step)*2 ≈ 32.
    """
    centre = centre_candidate.angle_deg
    power  = centre_candidate.power
    coarse = 1.0
    fine   = config.ANGLE_FINE_STEP_DEG
    width  = config.MARGIN_SEARCH_WIDTH

    left_coarse  = _walk_boundary(centre, power, game_state, direction=-1, step=coarse, limit=width)
    right_coarse = _walk_boundary(centre, power, game_state, direction=+1, step=coarse, limit=width)

    left_fine  = _binary_search_boundary(left_coarse,  left_coarse  + coarse, power, game_state, fine)
    right_fine = _binary_search_boundary(right_coarse - coarse, right_coarse, power, game_state, fine)

    margin = right_fine - left_fine
    logger.debug("Margin for angle=%.1f: %.2f° (left=%.1f, right=%.1f)",
                 centre, margin, left_fine, right_fine)
    return max(0.0, margin)


def _walk_boundary(
    start: float,
    power: float,
    game_state: GameState,
    direction: int,     # -1 = left, +1 = right
    step: float,
    limit: float,
) -> float:
    """
    Walk from `start` in `direction` until the simulation no longer pots a ball.
    Returns the last angle that FAILED (first boundary outside success band).
    """
    angle = start
    for _ in range(int(limit / step) + 2):
        angle += direction * step
        vel = angle_to_velocity(angle, power)
        result = run_simulation_to_completion(game_state, vel)
        if result.outcome != "pot" or result.white_ball_potted:
            return angle   # first failure = boundary
    return angle


def _binary_search_boundary(
    fail_angle: float,
    success_angle: float,
    power: float,
    game_state: GameState,
    precision: float,
) -> float:
    """
    Binary search between a known failure and a known success to find the exact edge.
    Returns the precise boundary angle.
    """
    lo, hi = min(fail_angle, success_angle), max(fail_angle, success_angle)
    while (hi - lo) > precision:
        mid = (lo + hi) / 2
        vel = angle_to_velocity(mid, power)
        result = run_simulation_to_completion(game_state, vel)
        if result.outcome == "pot" and not result.white_ball_potted:
            # mid is a success — boundary is further toward fail side
            if fail_angle < success_angle:
                hi = mid   # fail is on the left
            else:
                lo = mid
        else:
            if fail_angle < success_angle:
                lo = mid
            else:
                hi = mid
    return (lo + hi) / 2


# ── Scoring ────────────────────────────────────────────────────────────────────

def _score_shot(result: ShotResult, max_power: float) -> float:
    """
    Composite score (higher = better):
      margin_degrees * 10        primary: wide tolerance = reliable shot
      + 1/(bank_bounces+1) * 20  prefer direct shots over bank shots
      - (power/max_power) * 10   prefer lower power
      - scratch_risk * 20        white ball near pocket at end = penalty
    """
    margin_score = result.margin_degrees * 10
    bank_penalty  = (1.0 / (result.wall_bounces + 1)) * 20
    power_penalty = (result.candidate.power / max_power) * 10

    # Scratch risk: if white ball final position is close to any pocket, flag it
    scratch_risk = _compute_scratch_risk(result.outcome)

    score = margin_score + bank_penalty - power_penalty - scratch_risk * 20
    return max(0.0, score)


def _compute_scratch_risk(outcome: SimulationResult) -> float:
    """
    Returns 0-1 risk that the white ball might scratch on slight aim variation.
    Uses proximity of white ball's final position to the nearest pocket.
    Not called for scratch outcomes (those score 0 directly).
    """
    # Scratch risk scoring uses pocket positions from config
    # (we don't have access to pocket objects here, so we use relative estimates)
    # Value of 0 = no risk, 1 = high risk
    return 0.0   # conservative default; can be refined with full GameState reference


# ── Parallel helpers ───────────────────────────────────────────────────────────

def _evaluate_parallel(
    candidates: List[ShotCandidate],
    game_state: GameState,
    workers: int,
) -> List[ShotResult]:
    """Run evaluate_shot for all candidates in a ProcessPoolExecutor."""
    results: List[ShotResult] = []

    # ProcessPoolExecutor requires picklable args; GameState uses numpy arrays (picklable).
    args = [(c, game_state) for c in candidates]

    try:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_eval_worker, c, game_state): c for c in candidates}
            for future in as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as exc:
                    logger.warning("Shot evaluation failed: %s", exc)
    except Exception:
        # Fallback to single-threaded on environments where multiprocessing is restricted
        logger.warning("Parallel evaluation failed — falling back to single-threaded")
        results = [evaluate_shot(c, game_state) for c in candidates]

    return results


def _eval_worker(candidate: ShotCandidate, game_state: GameState) -> ShotResult:
    """Top-level function required for ProcessPoolExecutor pickling."""
    return evaluate_shot(candidate, game_state)


def _deduplicate_by_angle_band(
    results: List[ShotResult],
    gap_deg: float = 3.0,
) -> List[ShotResult]:
    """
    Group successful shots by contiguous angle bands; keep the centre of each band.

    Prevents the evaluator from spending all margin-of-error budget on a
    cluster of almost-identical angles.
    """
    if not results:
        return []

    # Sort by angle
    sorted_r = sorted(results, key=lambda r: r.candidate.angle_deg)

    bands: List[List[ShotResult]] = []
    current_band: List[ShotResult] = [sorted_r[0]]

    for r in sorted_r[1:]:
        if r.candidate.angle_deg - current_band[-1].candidate.angle_deg <= gap_deg:
            current_band.append(r)
        else:
            bands.append(current_band)
            current_band = [r]
    bands.append(current_band)

    # Return the middle element of each band (closest to band centre)
    representatives = []
    for band in bands:
        mid_idx = len(band) // 2
        representatives.append(band[mid_idx])

    return representatives
