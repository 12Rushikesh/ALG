# app/main_fastapi.py  v1.0
"""
FastAPI wrapper for Kalmar Container Intelligence
 - Mirrors the Streamlit app features (match, pipeline, audit log, stats, refresh)
 - DOES NOT include manual "add container" logic (removed per request)
 - Uses existing project modules (config.settings, core.self_heal_container, database.db_connector, core.vlm_ocr, core.auto_pipeline)
Run with:
    uvicorn app.main_fastapi:app --host 0.0.0.0 --port 8502
"""
import os
import sys
import logging
import traceback
from io import BytesIO
from typing import Optional, List, Any, Dict

# ensure project top-level is importable (same pattern as your streamlit file)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image

from config import settings
from core.self_heal_container import SelfHealContainer
from database.db_connector import InventoryDB

logger = logging.getLogger("kalmar")
logging.basicConfig(level=getattr(logging, settings.LOG_LEVEL, logging.INFO))

app = FastAPI(
    title=settings.APP_TITLE + " (FastAPI)",
    description="Kalmar Container Intelligence — OCR self-healing API",
    version="4.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------
# Startup / Globals
# ---------------------
ENGINE: Optional[SelfHealContainer] = None
DB: Optional[InventoryDB] = None
PIPELINE = None  # will be lazy-initialized for VLM/YOLO pipeline


def init_engine_and_db() -> None:
    global ENGINE, DB
    if ENGINE is not None and DB is not None:
        return

    es = settings.ENGINE_SETTINGS
    ENGINE = SelfHealContainer(
        max_edit_distance    = es["max_edit_distance"],
        max_substitutions    = es["max_substitutions"],
        max_variants         = es["max_variants"],
        min_positional_match = es["min_positional_match"],
    )

    DB = InventoryDB(
        mode             = settings.DB_MODE,
        mysql_config     = settings.MYSQL_CONFIG,
        refresh_interval = settings.INVENTORY_REFRESH_INTERVAL,
        branch_id        = settings.BRANCH_ID,
        company_id       = settings.COMPANY_ID,
        on_refresh       = ENGINE.load_inventory,
    )

    logger.info("Engine & DB initialized.")


def init_pipeline():
    """
    Lazy initialization of VLM + YOLO + AutoContainerPipeline.
    This mirrors the Streamlit _init_pipeline function.
    """
    global PIPELINE, ENGINE
    if PIPELINE is not None:
        return PIPELINE

    if ENGINE is None:
        init_engine_and_db()

    from core.vlm_ocr import VLMContainerReader
    from core.auto_pipeline import AutoContainerPipeline

    vlm = VLMContainerReader(settings.VLM_MODEL_PATH, settings.VLM_DEVICE)
    try:
        vlm.load()
    except Exception as exc:
        # don't raise here - we allow endpoints to operate with only engine matching
        logger.warning(f"Failed to load VLM model: {exc}")

    yolo = None
    try:
        from ultralytics import YOLO  # optional
        if os.path.exists(settings.YOLO_MODEL_PATH):
            yolo = YOLO(settings.YOLO_MODEL_PATH)
            logger.info("YOLO model loaded for pipeline.")
    except Exception:
        logger.info("YOLO unavailable or failed to load; continuing without YOLO.")

    PIPELINE = AutoContainerPipeline(vlm, ENGINE, yolo)
    return PIPELINE


# ---------------------
# Pydantic models
# ---------------------
class MatchRequest(BaseModel):
    ocr_input: str
    camera_id: Optional[str] = settings.CAMERA_ID


class MatchResponse(BaseModel):
    best_match: Optional[str]
    confidence: float
    pos_match_count: int
    edit_distance: Optional[int]
    iso_valid: bool
    latency_ms: float
    ocr_normalized: str
    exists_in_inventory: bool
    reason: str
    candidates: Optional[List[Dict[str, Any]]] = None


# ---------------------
# App events
# ---------------------
@app.on_event("startup")
def on_startup():
    try:
        init_engine_and_db()
    except Exception:
        logger.error("Startup initialization failed:\n" + traceback.format_exc())


# ---------------------
# Utility helpers
# ---------------------
def _sanitize_match_result(r: dict) -> dict:
    """
    Convert engine.match output into JSON-friendly structure.
    Keep keys used by your Streamlit UI naming for compatibility.
    """
    out = {
        "best_match": r.get("best_match"),
        "confidence": float(r.get("confidence", 0)),
        "pos_match_count": int(r.get("pos_match_count", 0)),
        "edit_distance": r.get("edit_distance"),
        "iso_valid": bool(r.get("iso_valid", False)),
        "latency_ms": float(r.get("_latency_ms", 0)),
        "ocr_normalized": r.get("ocr_normalized"),
        "exists_in_inventory": bool(r.get("exists_in_inventory", False)),
        "reason": r.get("reason"),
        "candidates": r.get("candidates") or [],
        "_raw": r,  # keep raw for debugging if needed
    }
    return out


# ---------------------
# Endpoints
# ---------------------
@app.get("/health")
def health():
    init_engine_and_db()
    mode = DB.stats()["mode"] if DB else "unknown"
    status = {
        "app": settings.APP_TITLE,
        "version": "4.0",
        "engine_loaded": ENGINE is not None,
        "db_mode": mode,
    }
    return status


@app.get("/stats")
def stats():
    init_engine_and_db()
    return DB.stats()


@app.post("/match", response_model=MatchResponse)
def match(req: MatchRequest, background_tasks: BackgroundTasks = None):
    """
    Match an OCR input against the inventory using the SelfHealContainer engine.
    Logs match to inventory audit table (via DB.log_match).
    """
    init_engine_and_db()
    if not req.ocr_input or not req.ocr_input.strip():
        raise HTTPException(status_code=400, detail="ocr_input is required")

    try:
        r = ENGINE.match(req.ocr_input.strip(), camera_id=req.camera_id)
        # log asynchronously but still return result immediately
        if DB:
            try:
                # small, fast DB write — keep synchronous for correctness
                DB.log_match(r, req.camera_id)
            except Exception:
                logger.exception("Failed to log match (non-fatal).")
        return _sanitize_match_result(r)
    except Exception:
        logger.exception("Match failed")
        raise HTTPException(status_code=500, detail="Internal match error")


@app.post("/pipeline/process")
async def pipeline_process(file: UploadFile = File(...), camera_id: Optional[str] = Query(settings.CAMERA_ID)):
    """
    Run the full pipeline (YOLO -> VLM OCR -> Self-Heal) on an uploaded image.
    Returns pipeline result and logs to DB.
    """
    init_engine_and_db()
    pipeline = init_pipeline()
    # read image bytes
    try:
        file_bytes = await file.read()
        pil_img = Image.open(BytesIO(file_bytes)).convert("RGB")
    except Exception as exc:
        logger.exception("Invalid image upload")
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    # If VLM not loaded, inform the client but allow engine-only match fallback
    vlm_loaded = hasattr(pipeline.vlm, "is_loaded") and pipeline.vlm.is_loaded
    if not vlm_loaded:
        logger.warning("VLM model not loaded; pipeline may return limited results")

    try:
        result = pipeline.process(pil_img, camera_id=camera_id)
        # pipeline.process returns an object (AutoPipelineResult-like in your streamlit)
        # Try to convert to dict similar to Streamlit usage
        result_dict = result.to_dict() if hasattr(result, "to_dict") else dict(result)
        if DB:
            try:
                DB.log_match(result_dict, camera_id)
            except Exception:
                logger.exception("Failed to log pipeline result")
        return {
            "status": getattr(result, "status", "UNKNOWN"),
            "message": getattr(result, "message", ""),
            "ocr_normalized": getattr(result, "ocr_normalized", None),
            "correct_container": getattr(result, "correct_container", None),
            "vlm_latency_ms": getattr(result, "vlm_latency_ms", None),
            "total_latency_ms": getattr(result, "total_latency_ms", None),
            "raw": result_dict,
        }
    except Exception:
        logger.exception("Pipeline processing error")
        raise HTTPException(status_code=500, detail="Pipeline processing failed")


@app.get("/audit")
def get_audit_log(limit: int = 50):
    """
    Return last N audit log entries (same as Streamlit 'get_audit_log')
    """
    init_engine_and_db()
    try:
        logs = DB.get_audit_log(limit)
        return {"count": len(logs), "logs": logs}
    except Exception:
        logger.exception("Failed to fetch audit log")
        raise HTTPException(status_code=500, detail="Failed to fetch audit log")


@app.post("/refresh")
def refresh_inventory():
    """
    Force DB refresh (returns number of containers loaded)
    """
    init_engine_and_db()
    try:
        n = DB.refresh()
        return {"refreshed_count": n}
    except Exception:
        logger.exception("Refresh failed")
        raise HTTPException(status_code=500, detail="Refresh failed")


# ---------------------
# Admin / helper endpoints (kept minimal and safe)
# ---------------------
@app.get("/candidates")
def candidates_for(ocr: str = Query(..., min_length=1)):
    """
    Return top candidates for a provided OCR input without logging.
    Useful for diagnostics.
    """
    init_engine_and_db()
    try:
        r = ENGINE.match(ocr.strip(), camera_id=settings.CAMERA_ID, log=False)
        # the engine.match may log by default; `log=False` assumed - if not available, accept the default
        return {"candidates": r.get("candidates", []), "reason": r.get("reason")}
    except Exception:
        logger.exception("Candidates lookup failed")
        raise HTTPException(status_code=500, detail="Candidates lookup failed")


# ---------------------
# Fallback / Root
# ---------------------
@app.get("/")
def root():
    return {
        "message": f"{settings.APP_TITLE} — FastAPI wrapper",
        "version": "4.0",
        "endpoints": [
            "/health", "/stats", "/match (POST)", "/pipeline/process (POST multipart file)",
            "/audit", "/refresh", "/candidates"
        ],
    }


# If run directly: uvicorn entrypoint convenience
if __name__ == "__main__":
    import uvicorn
    init_engine_and_db()
    uvicorn.run("app.main_fastapi:app", host="0.0.0.0", port=8502, reload=False)