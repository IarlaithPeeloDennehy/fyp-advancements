"""
FastAPI web API for Pool AI.

Architecture:
  POST /api/analyse  → saves upload, kicks off background task, returns job_id
  GET  /api/jobs/{job_id}  → poll status / retrieve results
  POST /api/homography/manual  → supply 4 clicked corners when auto-H failed
  GET  /api/visualise/{job_id}  → JPEG of table with best shot overlaid
  GET  /api/health

Long-running simulation runs in a thread pool via asyncio.to_thread so the
FastAPI event loop is never blocked.
"""

import asyncio
import io
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Pool AI Shot Recommender",
    description="Upload a pool table photo and get the best shot recommendation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # restrict in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory job store (replace with Redis for production) ───────────────────
_jobs: Dict[str, Dict[str, Any]] = {}


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class JobStatus(BaseModel):
    job_id: str
    status: str                          # pending | processing | complete | failed
    message: Optional[str] = None
    shots: Optional[List[Dict]] = None   # populated when status=complete


class AnalysisResponse(BaseModel):
    job_id: str
    status: str


class HomographyRequest(BaseModel):
    points: List[Tuple[float, float]]    # 4 corners in TL→TR→BR→BL order


class HomographyResponse(BaseModel):
    job_id: str
    status: str
    message: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/api/analyse", response_model=AnalysisResponse)
async def analyse_image(
    file: UploadFile,
    background_tasks: BackgroundTasks,
    angle_step: float = 1.0,
    top_n: int = 5,
    auto_homography: bool = True,
) -> AnalysisResponse:
    """
    Full pipeline: image → vision → simulation → ranked shots.

    Returns a job_id immediately. Poll /api/jobs/{job_id} for results.
    If auto_homography fails, status will be "needs_homography" — supply
    4 clicked points via POST /api/homography/manual.
    """
    job_id = str(uuid.uuid4())
    image_bytes = await file.read()

    _jobs[job_id] = {
        "status": "pending",
        "image_bytes": image_bytes,
        "angle_step": angle_step,
        "top_n": top_n,
        "auto_homography": auto_homography,
        "results": None,
        "game_state": None,
        "ranked_shots": None,
        "created_at": time.time(),
    }

    background_tasks.add_task(_run_pipeline_task, job_id)
    logger.info("Job %s created", job_id)
    return AnalysisResponse(job_id=job_id, status="pending")


@app.get("/api/jobs/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str) -> JobStatus:
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = _jobs[job_id]
    shots_payload = None

    if job["status"] == "complete" and job["ranked_shots"]:
        shots_payload = [_shot_to_dict(s) for s in job["ranked_shots"]]

    return JobStatus(
        job_id=job_id,
        status=job["status"],
        message=job.get("message"),
        shots=shots_payload,
    )


@app.post("/api/homography/manual", response_model=HomographyResponse)
async def apply_manual_homography(
    job_id: str,
    body: HomographyRequest,
    background_tasks: BackgroundTasks,
) -> HomographyResponse:
    """
    Supply 4 clicked corner points (TL, TR, BR, BL) to resume a pipeline
    that failed auto-homography.
    """
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = _jobs[job_id]
    if job["status"] not in ("pending", "needs_homography", "failed"):
        raise HTTPException(status_code=400, detail=f"Job is in state '{job['status']}' — cannot supply homography")

    if len(body.points) != 4:
        raise HTTPException(status_code=422, detail="Exactly 4 corner points required")

    job["manual_points"] = body.points
    job["auto_homography"] = False
    job["status"] = "pending"

    background_tasks.add_task(_run_pipeline_task, job_id)
    return HomographyResponse(job_id=job_id, status="pending", message="Pipeline restarted with manual homography")


@app.get("/api/visualise/{job_id}")
async def get_visualisation(
    job_id: str,
    shot_rank: int = 0,
) -> StreamingResponse:
    """Return JPEG of the table with the Nth-ranked shot overlaid."""
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = _jobs[job_id]
    if job["status"] != "complete":
        raise HTTPException(status_code=400, detail=f"Job not complete (status={job['status']})")

    ranked = job.get("ranked_shots", [])
    if not ranked:
        raise HTTPException(status_code=404, detail="No shots found for this job")

    if shot_rank >= len(ranked):
        shot_rank = 0

    import pygame
    from pool_ai.visualization.renderer import (
        render_full_analysis,
        surface_to_jpeg_bytes,
        init_pygame,
    )

    init_pygame()
    game_state = job["game_state"]
    surface = render_full_analysis(game_state, ranked[shot_rank:])
    jpeg_bytes = surface_to_jpeg_bytes(surface)

    return StreamingResponse(
        io.BytesIO(jpeg_bytes),
        media_type="image/jpeg",
        headers={"Content-Disposition": f"inline; filename=shot_{shot_rank}.jpg"},
    )


# ── Background task ────────────────────────────────────────────────────────────

async def _run_pipeline_task(job_id: str) -> None:
    """Async wrapper — runs blocking pipeline in a thread pool."""
    _jobs[job_id]["status"] = "processing"
    try:
        await asyncio.to_thread(_blocking_pipeline, job_id)
    except Exception as exc:
        logger.exception("Pipeline failed for job %s: %s", job_id, exc)
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["message"] = str(exc)


def _blocking_pipeline(job_id: str) -> None:
    """Synchronous pipeline — runs in thread pool, safe to use blocking libs."""
    import cv2
    import numpy as np

    from pool_ai.vision import preprocessing, homography
    from pool_ai.vision.ball_detection import detect_balls
    from pool_ai.simulation.state_builder import build_game_state
    from pool_ai.simulation.shot_generator import generate_shot_grid
    from pool_ai.simulation.shot_evaluator import evaluate_all_shots

    job = _jobs[job_id]
    img_bytes = job["image_bytes"]

    # Decode image from bytes
    arr = np.frombuffer(img_bytes, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode uploaded image")
    image = preprocessing.resize_image(image)

    # Homography
    warped = None
    if job.get("auto_homography", True):
        result = homography.compute_auto_homography(image)
        if result:
            _, warped = result

    if warped is None and "manual_points" in job:
        _, warped = homography.compute_manual_homography(image, job["manual_points"])
    elif warped is None:
        _jobs[job_id]["status"] = "needs_homography"
        _jobs[job_id]["message"] = "Auto-homography failed. POST to /api/homography/manual with 4 corner points."
        return

    # Ball detection
    detected = detect_balls(warped)
    game_state = build_game_state(detected)

    # Shot evaluation
    candidates = generate_shot_grid(angle_step=job["angle_step"])
    ranked = evaluate_all_shots(candidates, game_state, top_n=job["top_n"])

    job["game_state"]   = game_state
    job["ranked_shots"] = ranked
    job["status"]       = "complete"
    logger.info("Job %s complete — %d shots ranked", job_id, len(ranked))


# ── Serialisation helpers ──────────────────────────────────────────────────────

def _shot_to_dict(shot) -> Dict:
    return {
        "angle_deg":       round(shot.candidate.angle_deg, 2),
        "power":           shot.candidate.power,
        "margin_degrees":  round(shot.margin_degrees, 2),
        "wall_bounces":    shot.wall_bounces,
        "potted_ball_id":  shot.potted_ball_id,
        "score":           round(shot.score, 2),
        "outcome":         shot.outcome.outcome,
    }


# ── Dev server ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("pool_ai.web.api:app", host="0.0.0.0", port=8000, reload=True)
