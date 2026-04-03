"""
core/auto_pipeline.py
══════════════════════
Full automatic pipeline: Image → YOLO crop → VLM OCR → Self-Heal → Verdict

One call: pipeline.process(image) → PipelineResult

Status codes:
  CORRECT  — found in inventory, high confidence
  PARTIAL  — OCR missed ≥3 chars, self-heal recovered the number
  WRONG    — OCR wrong chars, corrected by self-heal (use correct_container)
  UNKNOWN  — VLM couldn't read any number
"""

import time
import logging
import numpy as np
from PIL import Image as PILImage
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict

logger = logging.getLogger("kalmar.pipeline")

STATUS_CORRECT  = "CORRECT"
STATUS_WRONG    = "WRONG"
STATUS_PARTIAL  = "PARTIAL"
STATUS_UNKNOWN  = "UNKNOWN"


@dataclass
class PipelineResult:
    status:             str
    correct_container:  Optional[str]    # USE THIS — the correct container number
    message:            str
    ocr_raw:            str
    ocr_normalized:     str
    missing_chars:      int
    match_confidence:   float
    edit_distance:      int
    iso_valid:          bool
    match_reason:       str
    vlm_latency_ms:     float
    match_latency_ms:   float
    total_latency_ms:   float
    candidates:         list

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def is_actionable(self) -> bool:
        """True if a container number is safe to act on automatically."""
        return self.status in (STATUS_CORRECT, STATUS_PARTIAL) \
               and self.correct_container is not None


class AutoContainerPipeline:
    """
    Single-call pipeline: image in → PipelineResult out.

    Usage:
        pipeline = AutoContainerPipeline(vlm_reader, engine)
        result   = pipeline.process(image_path_or_pil_or_array)
        if result.is_actionable():
            gate_in(result.correct_container)
    """

    def __init__(self, vlm_reader, self_heal_engine,
                 yolo_model=None,
                 acceptance_threshold: float = 75.0,
                 partial_threshold:    int   = 3):
        self.vlm       = vlm_reader
        self.engine    = self_heal_engine
        self.yolo      = yolo_model
        self.threshold = acceptance_threshold
        self.partial_t = partial_threshold

    def process(self, image_input, camera_id: str = "AUTO") -> PipelineResult:
        """Full pipeline. Returns PipelineResult with verdict and correct container."""
        t_total = time.perf_counter()

        # Normalise input
        if isinstance(image_input, (str, Path)):
            pil_full = PILImage.open(str(image_input)).convert("RGB")
            frame    = np.array(pil_full)
        elif hasattr(image_input, "convert"):
            pil_full = image_input.convert("RGB")
            frame    = np.array(pil_full)
        else:
            frame    = image_input
            pil_full = PILImage.fromarray(frame)

        vlm_input = pil_full

        # YOLO detection + CLAHE enhancement
        if self.yolo:
            try:
                import cv2
                results = self.yolo.predict(frame, conf=0.25, verbose=False)
                if results and len(results[0].boxes) > 0:
                    best = max(results[0].boxes, key=lambda b: float(b.conf))
                    x1, y1, x2, y2 = map(int, best.xyxy[0])
                    h, w = frame.shape[:2]
                    pw, ph = int((x2 - x1) * 0.20), int((y2 - y1) * 0.20)
                    nx1, ny1 = max(0, x1 - pw), max(0, y1 - ph)
                    nx2, ny2 = min(w, x2 + pw), min(h, y2 + ph)
                    crop = frame[ny1:ny2, nx1:nx2]
                    if crop.size > 0:
                        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
                        l, a, b = cv2.split(lab)
                        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                        enhanced = cv2.merge((clahe.apply(l), a, b))
                        vlm_input = PILImage.fromarray(cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB))
                        logger.info("[%s] YOLO crop applied", camera_id)
            except Exception as e:
                logger.warning("[%s] YOLO failed: %s", camera_id, e)

        # VLM OCR
        vlm_out = self.vlm.read_image(vlm_input)
        ocr_raw, vlm_ms = vlm_out["ocr_raw"], vlm_out["latency_ms"]
        logger.info("[%s] VLM: '%s' (%.0fms)", camera_id, ocr_raw, vlm_ms)

        if ocr_raw in ("UNKNOWN", "", None) or vlm_out["confidence"] == 0.0:
            return PipelineResult(
                status=STATUS_UNKNOWN, correct_container=None,
                message="❌ VLM could not read any container number.",
                ocr_raw=ocr_raw or "", ocr_normalized="", missing_chars=11,
                match_confidence=0.0, edit_distance=0, iso_valid=False,
                match_reason="no_ocr", vlm_latency_ms=vlm_ms,
                match_latency_ms=0.0,
                total_latency_ms=(time.perf_counter() - t_total) * 1000,
                candidates=[],
            )

        # Self-Heal matching
        self.engine.acceptance_threshold = self.threshold
        t_m = time.perf_counter()
        mr  = self.engine.match(ocr_raw, camera_id=camera_id)
        match_ms = (time.perf_counter() - t_m) * 1000

        best       = mr["best_match"]
        confidence = mr["confidence"]
        dist       = mr["edit_distance"]
        iso_valid  = mr["iso_valid"]
        reason     = mr["reason"]
        candidates = mr["candidates"]
        ocr_norm   = mr["ocr_normalized"]
        missing    = ocr_norm.count("?")
        total_ms   = (time.perf_counter() - t_total) * 1000

        logger.info("[%s] Match: %s conf=%.0f dist=%d reason=%s (%.0fms)",
                    camera_id, best, confidence, dist, reason, match_ms)

        # Verdict
        if best is None:
            hint      = candidates[0]["container_no"] if candidates else None
            hint_conf = candidates[0]["confidence"]   if candidates else 0
            msg = (
                f"❌ NOT FOUND — '{ocr_norm}' not in inventory.\n"
                f"   Closest: {hint} (conf {hint_conf:.0f}%, below threshold).\n"
                f"   → Manual verification required."
            ) if hint else f"❌ NOT FOUND — '{ocr_norm}'. No close match found."
            return PipelineResult(
                status=STATUS_WRONG, correct_container=hint, message=msg,
                ocr_raw=ocr_raw, ocr_normalized=ocr_norm, missing_chars=missing,
                match_confidence=hint_conf if hint else 0.0,
                edit_distance=dist, iso_valid=iso_valid, match_reason=reason,
                vlm_latency_ms=vlm_ms, match_latency_ms=match_ms,
                total_latency_ms=total_ms, candidates=candidates,
            )

        if reason == "exact_match":
            msg = (f"✅ CORRECT — '{best}' found in inventory.\n"
                   f"   Exact match | ISO: {iso_valid} | Conf: {confidence:.0f}%")
            return PipelineResult(
                status=STATUS_CORRECT, correct_container=best, message=msg,
                ocr_raw=ocr_raw, ocr_normalized=ocr_norm, missing_chars=0,
                match_confidence=confidence, edit_distance=0,
                iso_valid=iso_valid, match_reason=reason,
                vlm_latency_ms=vlm_ms, match_latency_ms=match_ms,
                total_latency_ms=total_ms, candidates=candidates,
            )

        if missing >= self.partial_t or reason == "wildcard_match":
            msg = (f"⚠️  PARTIAL READ — OCR missed {missing} char(s).\n"
                   f"   VLM read:      '{ocr_norm}'\n"
                   f"   Correct match: '{best}'  ← USE THIS\n"
                   f"   Conf: {confidence:.0f}% | Method: {reason} | ISO: {iso_valid}")
            return PipelineResult(
                status=STATUS_PARTIAL, correct_container=best, message=msg,
                ocr_raw=ocr_raw, ocr_normalized=ocr_norm, missing_chars=missing,
                match_confidence=confidence, edit_distance=dist,
                iso_valid=iso_valid, match_reason=reason,
                vlm_latency_ms=vlm_ms, match_latency_ms=match_ms,
                total_latency_ms=total_ms, candidates=candidates,
            )

        # Wrong chars corrected
        msg = (f"⚠️  OCR CORRECTED\n"
               f"   VLM read:      '{ocr_norm}'  ← WRONG\n"
               f"   Correct match: '{best}'  ← USE THIS\n"
               f"   Conf: {confidence:.0f}% | Method: {reason} | Edit dist: {dist}")
        return PipelineResult(
            status=STATUS_WRONG if dist > 0 else STATUS_CORRECT,
            correct_container=best, message=msg,
            ocr_raw=ocr_raw, ocr_normalized=ocr_norm, missing_chars=missing,
            match_confidence=confidence, edit_distance=dist,
            iso_valid=iso_valid, match_reason=reason,
            vlm_latency_ms=vlm_ms, match_latency_ms=match_ms,
            total_latency_ms=total_ms, candidates=candidates,
        )
