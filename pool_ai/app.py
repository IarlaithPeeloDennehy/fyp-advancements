"""
Pool AI — Command-line entry point.

Usage:
    python -m pool_ai.app <image_path> [options]
    python pool_ai/app.py <image_path> [options]
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from pool_ai import config


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def run_pipeline(args: argparse.Namespace) -> None:
    from pool_ai.vision import preprocessing, homography
    from pool_ai.vision.ball_detection import detect_balls
    from pool_ai.simulation.state_builder import build_game_state
    from pool_ai.simulation.shot_generator import generate_shot_grid
    from pool_ai.simulation.shot_evaluator import evaluate_all_shots
    from pool_ai.simulation import physics

    logger = logging.getLogger("pool_ai.app")

    # ── 1. Load image ────────────────────────────────────────────────────────
    logger.info("Loading image: %s", args.image)
    image = preprocessing.load_image(args.image)
    image = preprocessing.resize_image(image)

    # ── 2. Homography ────────────────────────────────────────────────────────
    H, warped = None, None
    if not args.manual_homography:
        logger.info("Attempting automatic homography…")
        result = homography.compute_auto_homography(image)
        if result is not None:
            H, warped = result
            logger.info("Auto-homography succeeded")
        else:
            logger.warning("Auto-homography failed — falling back to manual point selection")

    if warped is None:
        logger.info("Starting manual point selector (click 4 corners, press Q/Enter)")
        src_pts = homography.run_manual_point_selector(image)
        H, warped = homography.compute_manual_homography(image, src_pts)

    # ── 3. Ball detection ────────────────────────────────────────────────────
    logger.info("Detecting balls…")
    detected = detect_balls(warped)

    if not detected:
        logger.error("No balls detected — check the image or use --manual-homography")
        sys.exit(1)

    # ── 3b. White ball fallback: manual click if auto detection failed ───────
    from pool_ai.vision.ball_detection import pick_white_ball_manually, DetectedBall
    white_balls = [b for b in detected if b.color == "white"]
    if not white_balls:
        logger.warning("White ball not found automatically — opening manual selection window")
        click = pick_white_ball_manually(warped)
        if click is None:
            logger.error("No white ball selected — cannot continue")
            sys.exit(1)
        import math
        manual_white = DetectedBall(
            center=click, color="white",
            area=math.pi * config.BALL_RADIUS ** 2, confidence=1.0,
        )
        detected.append(manual_white)
        logger.info("White ball set manually at %s", click)

    # ── 4. Build game state ──────────────────────────────────────────────────
    try:
        game_state = build_game_state(detected)
    except ValueError as exc:
        logger.error("Cannot build game state: %s", exc)
        sys.exit(1)

    logger.info(
        "Table state: %d red, %d yellow, 1 white ball",
        sum(1 for b in game_state.target_balls if b.color == "red"),
        sum(1 for b in game_state.target_balls if b.color == "yellow"),
    )

    # ── 5. Shot evaluation ───────────────────────────────────────────────────
    logger.info("Generating shot candidates (angle_step=%.1f°)…", args.angle_step)
    candidates = generate_shot_grid(angle_step=args.angle_step)
    logger.info("%d candidates to evaluate", len(candidates))

    t0 = time.perf_counter()
    ranked = evaluate_all_shots(
        candidates,
        game_state,
        top_n=args.top_n,
        workers=args.workers,
    )
    elapsed = time.perf_counter() - t0
    logger.info("Evaluation complete in %.1fs — %d shots ranked", elapsed, len(ranked))

    if not ranked:
        logger.warning("No viable shots found for this table state")
        sys.exit(0)

    # ── 6. Print results ─────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  POOL AI — TOP {min(args.top_n, len(ranked))} SHOTS")
    print(f"{'='*60}")
    for i, shot in enumerate(ranked[:args.top_n]):
        print(
            f"  #{i+1}  angle={shot.candidate.angle_deg:6.1f}°  "
            f"power={shot.candidate.power:4.1f}  "
            f"tolerance=±{shot.margin_degrees/2:.1f}°  "
            f"score={shot.score:5.1f}"
            + ("  ← BEST SHOT" if i == 0 else "")
        )
    print(f"{'='*60}\n")

    # ── 7. Visualise ─────────────────────────────────────────────────────────
    if args.output:
        _save_image(game_state, ranked, args.output)

    if not args.no_display:
        from pool_ai.simulation.physics import run_simulation_to_completion
        from pool_ai.visualization.renderer import animate_simulation, display_result

        best = ranked[0]

        # Re-run best shot recording every frame for animation
        logger.info("Re-running best shot for visual replay…")
        outcome_with_frames = run_simulation_to_completion(
            game_state,
            best.candidate.velocity,
            record_trajectory=True,
            record_frames=True,
        )
        best.outcome = outcome_with_frames

        # First: animate the ball paths
        animate_simulation(
            game_state,
            best,
            fps=60,
            speed_multiplier=args.replay_speed,
        )

        # Then: static summary view with rankings
        if not args.skip_summary:
            display_result(game_state, ranked)


def _save_image(game_state, ranked, output_path: str) -> None:
    from pool_ai.visualization.renderer import render_full_analysis, surface_to_jpeg_bytes
    import pygame

    pygame.init()
    surface = render_full_analysis(game_state, ranked)
    jpeg = surface_to_jpeg_bytes(surface)
    with open(output_path, "wb") as f:
        f.write(jpeg)
    logging.getLogger("pool_ai.app").info("Saved visualisation to %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pool AI Shot Recommender — analyse a pool table photo and recommend the best shot.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("image", help="Path to pool table image (JPEG or PNG)")
    parser.add_argument("--angle-step",       type=float, default=1.0,  help="Shot grid angle resolution (degrees)")
    parser.add_argument("--top-n",            type=int,   default=5,    help="Number of ranked shots to display")
    parser.add_argument("--workers",          type=int,   default=4,    help="Parallel worker processes")
    parser.add_argument("--manual-homography",action="store_true",      help="Skip auto-homography and click corners manually")
    parser.add_argument("--output",           default=None,             help="Save result image to file path")
    parser.add_argument("--no-display",       action="store_true",      help="Headless mode — do not open Pygame window")
    parser.add_argument("--replay-speed",     type=int,   default=3,    help="Physics frames per display frame during animation (1=real-time, 3=3× faster)")
    parser.add_argument("--skip-summary",     action="store_true",      help="Skip the static summary window after animation")
    parser.add_argument("--verbose", "-v",    action="store_true",      help="Debug logging")
    args = parser.parse_args()

    _setup_logging(args.verbose)

    if not Path(args.image).exists():
        print(f"Error: image not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    run_pipeline(args)


if __name__ == "__main__":
    main()
