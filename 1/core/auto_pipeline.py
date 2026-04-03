"""
core/auto_pipeline.py
======================
Fully automatic pipeline:
  Image → VLM OCR → Self-Heal Match → Inventory Verdict

No manual input needed. Given an image, returns:
  • CORRECT  — found in inventory, confidence ≥ threshold
  • WRONG    — read something but not in inventory (shows correct container)
  • PARTIAL  — OCR missed ≥ 3 chars, self-heal recovered from inventory
  • UNKNOWN  — could not read any container number

All results include the correct container number for downstream use.
"""

import time
import logging
import cv2
import numpy as np
from PIL import Image as PILImage
from typing import Optional, Dict, Any, Tuple
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger("kalmar.pipeline")

# ── Status constants ──────────────────────────────────────────────────────────
STATUS_CORRECT  = "CORRECT"     # exact / high-conf match in inventory
STATUS_WRONG    = "WRONG"       # OCR read a number not in inventory
STATUS_PARTIAL  = "PARTIAL"     # OCR missed chars; self-heal recovered
STATUS_UNKNOWN  = "UNKNOWN"     # could not read any number
STATUS_MANUAL   = "MANUAL"      # confidence too low for auto decision


@dataclass
class PipelineResult:
    """Single result object returned by the auto pipeline."""

    # ── Final verdict ──────────────────────────────────────────────────
    status: str                         # CORRECT / WRONG / PARTIAL / UNKNOWN
    correct_container: Optional[str]    # the container to use for next step
    message: str                        # human-readable verdict

    # ── What the VLM read ─────────────────────────────────────────────
    ocr_raw: str                        # raw VLM output
    ocr_normalized: str                 # after preprocessing
    missing_chars: int                  # how many '?' placeholders

    # ── Match details ─────────────────────────────────────────────────
    match_confidence: float             # 0–100
    edit_distance: int
    iso_valid: bool
    match_reason: str                   # exact_match / confusion_variant / wildcard / …

    # ── Timing ────────────────────────────────────────────────────────
    vlm_latency_ms: float
    match_latency_ms: float
    total_latency_ms: float

    # ── Top candidates from self-heal ─────────────────────────────────
    candidates: list

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status":             self.status,
            "correct_container":  self.correct_container,
            "message":            self.message,
            "ocr_raw":            self.ocr_raw,
            "ocr_normalized":     self.ocr_normalized,
            "missing_chars":      self.missing_chars,
            "match_confidence":   self.match_confidence,
            "edit_distance":      self.edit_distance,
            "iso_valid":          self.iso_valid,
            "match_reason":       self.match_reason,
            "vlm_latency_ms":     self.vlm_latency_ms,
            "match_latency_ms":   self.match_latency_ms,
            "total_latency_ms":   self.total_latency_ms,
            "candidates":         self.candidates,
        }

    def is_actionable(self) -> bool:
        """True if the pipeline produced a container number safe to act on."""
        return self.status in (STATUS_CORRECT, STATUS_PARTIAL) and self.correct_container is not None


# ═══════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE CLASS
# ═══════════════════════════════════════════════════════════════════════════

class AutoContainerPipeline:
    """
    Combines VLM OCR + Self-Heal matching into a single automatic call.

    Usage:
        pipeline = AutoContainerPipeline(vlm_reader, self_heal_engine)
        result   = pipeline.process(image_or_path)
        print(result.status, result.correct_container, result.message)
    """

    def __init__(
        self,
        vlm_reader,                          # VLMContainerReader instance
        self_heal_engine,                    # SelfHealContainer instance
        yolo_model=None,                     # YOLO model for bbox detection
        acceptance_threshold: float = 75.0,  # min confidence to auto-accept
        partial_threshold: int = 3,          # min missing chars to classify as PARTIAL
    ):
        self.vlm = vlm_reader
        self.engine = self_heal_engine
        self.yolo = yolo_model
        self.acceptance_threshold = acceptance_threshold
        self.partial_threshold = partial_threshold

    def process(self, image_input, camera_id: str = "AUTO") -> PipelineResult:
        """
        Full automatic pipeline: image → verdict.
        """
        t_total = time.perf_counter()

        # ── STAGE 0: Normalise Input ───────────────────────────────────
        if hasattr(image_input, 'convert'):
            pil_full = image_input.convert("RGB")
            frame = np.array(pil_full)
        elif isinstance(image_input, (str, Path)):
            pil_full = PILImage.open(str(image_input)).convert("RGB")
            frame = np.array(pil_full)
        else:
            frame = image_input
            pil_full = PILImage.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # ── STAGE 1: YOLO Detection (BBox) ─────────────────────────────
        vlm_input = pil_full
        bbox_used = None

        if self.yolo:
            results = self.yolo.predict(frame, conf=0.25, verbose=False)
            if results and len(results[0].boxes) > 0:
                # Get best box (highest confidence)
                best_box = max(results[0].boxes, key=lambda b: float(b.conf))
                x1, y1, x2, y2 = map(int, best_box.xyxy[0])
                
                # Expand box by 20% padding
                h, w = frame.shape[:2]
                pad_w = int((x2 - x1) * 0.20)
                pad_h = int((y2 - y1) * 0.20)
                
                nx1 = max(0, x1 - pad_w)
                ny1 = max(0, y1 - pad_h)
                nx2 = min(w, x2 + pad_w)
                ny2 = min(h, y2 + pad_h)
                
                crop = frame[ny1:ny2, nx1:nx2]
                if crop.size > 0:
                    # ── STAGE 1.5: Image Enhancement (CLAHE) ───────────
                    # Convert to LAB for better contrast enhancement
                    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
                    l, a, b = cv2.split(lab)
                    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
                    cl = clahe.apply(l)
                    enhanced_lab = cv2.merge((cl,a,b))
                    enhanced_crop = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
                    
                    vlm_input = PILImage.fromarray(enhanced_crop)
                    bbox_used = (nx1, ny1, nx2, ny2)
                    logger.info("[%s] YOLO detected container region. Using padded/enhanced crop.", camera_id)

        # ── STAGE 2: VLM OCR ─────────────────────────────────────────────
        vlm_out = self.vlm.read_image(vlm_input)
        ocr_raw = vlm_out["ocr_raw"]
        vlm_ms  = vlm_out["latency_ms"]

        logger.info("[%s] VLM read: '%s' (%.0f ms)", camera_id, ocr_raw, vlm_ms)

        # Check for complete failure
        if ocr_raw in ("UNKNOWN", "", None) or vlm_out["confidence"] == 0.0:
            return PipelineResult(
                status=STATUS_UNKNOWN,
                correct_container=None,
                message="❌ VLM could not read any container number from this image.",
                ocr_raw=ocr_raw,
                ocr_normalized="",
                missing_chars=11,
                match_confidence=0.0,
                edit_distance=0,
                iso_valid=False,
                match_reason="no_ocr",
                vlm_latency_ms=vlm_ms,
                match_latency_ms=0.0,
                total_latency_ms=(time.perf_counter() - t_total) * 1000,
                candidates=[],
            )

        # ── STAGE 2: Self-Heal Match ──────────────────────────────────────
        # Update engine threshold dynamically
        self.engine.acceptance_threshold = self.acceptance_threshold

        t_match = time.perf_counter()
        match_result = self.engine.match(ocr_raw)
        match_ms = (time.perf_counter() - t_match) * 1000

        ocr_norm     = match_result["ocr_normalized"]
        best_match   = match_result["best_match"]
        confidence   = match_result["confidence"]
        edit_dist    = match_result["edit_distance"]
        iso_valid    = match_result["iso_valid"]
        reason       = match_result["reason"]
        candidates   = match_result["candidates"]

        # Count missing characters (? placeholders)
        missing_chars = ocr_norm.count('?')

        total_ms = (time.perf_counter() - t_total) * 1000

        logger.info(
            "[%s] Match: best=%s conf=%.1f dist=%d reason=%s (%.0f ms)",
            camera_id, best_match, confidence, edit_dist, reason, match_ms
        )

        # ── STAGE 3: Verdict ─────────────────────────────────────────────
        return self._decide_verdict(
            ocr_raw, ocr_norm, missing_chars,
            best_match, confidence, edit_dist, iso_valid, reason, candidates,
            vlm_ms, match_ms, total_ms
        )

    # ──────────────────────────────────────────────────────────────────────
    # Decision logic
    # ──────────────────────────────────────────────────────────────────────

    def _decide_verdict(
        self,
        ocr_raw, ocr_norm, missing_chars,
        best_match, confidence, edit_dist, iso_valid, reason, candidates,
        vlm_ms, match_ms, total_ms,
    ) -> PipelineResult:

        # ── Case 1: No match found at all ────────────────────────────────
        if best_match is None:
            # Try to give a hint from candidates even if below threshold
            hint = candidates[0]["container_no"] if candidates else None
            hint_conf = candidates[0]["confidence"] if candidates else 0

            if hint and hint_conf > 40:
                msg = (
                    f"❌ WRONG — '{ocr_norm}' not found in inventory.\n"
                    f"   Closest candidate: {hint} (confidence: {hint_conf:.0f}%, but below threshold).\n"
                    f"   → Manual verification required."
                )
            else:
                msg = (
                    f"❌ WRONG — '{ocr_norm}' not found in inventory.\n"
                    f"   No close match found. Please verify manually."
                )

            return PipelineResult(
                status=STATUS_WRONG,
                correct_container=hint,  # provide best guess even if below threshold
                message=msg,
                ocr_raw=ocr_raw,
                ocr_normalized=ocr_norm,
                missing_chars=missing_chars,
                match_confidence=hint_conf if hint else 0.0,
                edit_distance=edit_dist,
                iso_valid=iso_valid,
                match_reason=reason,
                vlm_latency_ms=vlm_ms,
                match_latency_ms=match_ms,
                total_latency_ms=total_ms,
                candidates=candidates,
            )

        # ── Case 2: Exact match ───────────────────────────────────────────
        if reason == "exact_match":
            msg = (
                f"✅ CORRECT — Container '{best_match}' found in inventory.\n"
                f"   Exact match | ISO valid: {iso_valid} | Confidence: {confidence:.0f}%"
            )
            return PipelineResult(
                status=STATUS_CORRECT,
                correct_container=best_match,
                message=msg,
                ocr_raw=ocr_raw,
                ocr_normalized=ocr_norm,
                missing_chars=missing_chars,
                match_confidence=confidence,
                edit_distance=0,
                iso_valid=iso_valid,
                match_reason=reason,
                vlm_latency_ms=vlm_ms,
                match_latency_ms=match_ms,
                total_latency_ms=total_ms,
                candidates=candidates,
            )

        # ── Case 3: Partial read (≥ partial_threshold missing chars) ─────
        if missing_chars >= self.partial_threshold or reason == "wildcard_match":
            msg = (
                f"⚠️  PARTIAL READ — OCR missed {missing_chars} character(s).\n"
                f"   VLM read:      '{ocr_norm}'\n"
                f"   Correct match: '{best_match}'  ← USE THIS\n"
                f"   Confidence: {confidence:.0f}% | Method: {reason} | "
                f"Edit dist: {edit_dist} | ISO: {iso_valid}"
            )
            return PipelineResult(
                status=STATUS_PARTIAL,
                correct_container=best_match,
                message=msg,
                ocr_raw=ocr_raw,
                ocr_normalized=ocr_norm,
                missing_chars=missing_chars,
                match_confidence=confidence,
                edit_distance=edit_dist,
                iso_valid=iso_valid,
                match_reason=reason,
                vlm_latency_ms=vlm_ms,
                match_latency_ms=match_ms,
                total_latency_ms=total_ms,
                candidates=candidates,
            )

        # ── Case 4: OCR read something but it was corrected (confusion / fuzzy) ─
        if edit_dist > 0:
            msg = (
                f"⚠️  WRONG OCR → CORRECTED\n"
                f"   VLM read:      '{ocr_norm}'  ← WRONG\n"
                f"   Correct match: '{best_match}'  ← USE THIS\n"
                f"   Confidence: {confidence:.0f}% | Method: {reason} | Edit dist: {edit_dist}"
            )
            return PipelineResult(
                status=STATUS_WRONG,
                correct_container=best_match,
                message=msg,
                ocr_raw=ocr_raw,
                ocr_normalized=ocr_norm,
                missing_chars=missing_chars,
                match_confidence=confidence,
                edit_distance=edit_dist,
                iso_valid=iso_valid,
                match_reason=reason,
                vlm_latency_ms=vlm_ms,
                match_latency_ms=match_ms,
                total_latency_ms=total_ms,
                candidates=candidates,
            )

        # ── Case 5: High-confidence match (confusion corrected, dist=0) ──
        msg = (
            f"✅ CORRECT (auto-corrected) — Use '{best_match}'\n"
            f"   VLM read: '{ocr_norm}' → corrected to '{best_match}'\n"
            f"   Confidence: {confidence:.0f}% | Method: {reason}"
        )
        return PipelineResult(
            status=STATUS_CORRECT,
            correct_container=best_match,
            message=msg,
            ocr_raw=ocr_raw,
            ocr_normalized=ocr_norm,
            missing_chars=missing_chars,
            match_confidence=confidence,
            edit_distance=edit_dist,
            iso_valid=iso_valid,
            match_reason=reason,
            vlm_latency_ms=vlm_ms,
            match_latency_ms=match_ms,
            total_latency_ms=total_ms,
            candidates=candidates,
        )
