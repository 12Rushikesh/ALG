"""
core/vlm_ocr.py
================
Automatic container number extraction from images using Qwen3-VL-2B.

Supports:
  - Local Qwen3-VL model (transformers)
  - GPU / CPU inference
  - Partial / noisy OCR output → passes to self-heal engine
  - YOLO crop → VLM read pipeline

Model path: E:\\ocr\\models\\qwen3_vl_2b  (configurable)
"""

import re
import os
import time
import logging
from typing import Optional, Tuple, List, Dict, Any
from pathlib import Path

logger = logging.getLogger("kalmar.vlm_ocr")

# ─── Container number pattern (partial OK — may have ? placeholders) ─────────
# Accepts 7-11 chars, letters/digits/? — self-heal handles the rest
_CONTAINER_PATTERN = re.compile(
    r'\b([A-Z0-9?]{4}[\s\-_]?[0-9?]{6}[\s\-_]?[0-9?]?)\b',
    re.IGNORECASE
)

# Strict 11-char ISO pattern
_FULL_PATTERN = re.compile(r'[A-Z]{4}[0-9]{6}[0-9]', re.IGNORECASE)


# ═══════════════════════════════════════════════════════════════════════════
# VLM READER CLASS
# ═══════════════════════════════════════════════════════════════════════════

class VLMContainerReader:
    """
    Uses Qwen3-VL-2B to read container numbers from images.

    The model is loaded once at startup and reused for all subsequent reads.
    Falls back to a simple regex extractor if the model fails to load.
    """

    # Prompt used for every image
    PROMPT = (
        "Look carefully at this image of a shipping container. "
        "Find and read the container number (ISO 6346). "
        "The number might be printed horizontally OR vertically. "
        "It consists of 4 letters followed by 7 digits (e.g., MSCU1234567). "
        "Output ONLY the 11 characters of the container number. "
        "If you see spaces or dashes, ignore them. "
        "If characters are unclear, use '?'. "
        "If no number is visible, output: UNKNOWN"
    )

    def __init__(
        self,
        model_path: str = r"E:\ocr\models\qwen3_vl_2b",
        device: str = "auto",
        max_new_tokens: int = 32,
    ):
        self.model_path = model_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None
        self._loaded = False
        self._load_error: Optional[str] = None

    def load(self) -> bool:
        """
        Load Qwen3-VL model and processor.
        Returns True on success, False on failure (app continues in fallback mode).
        """
        try:
            logger.info("Loading Qwen3-VL model from: %s", self.model_path)
            t0 = time.perf_counter()

            # Import here so the app starts even if transformers not installed
            from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration
            from transformers import AutoProcessor
            import torch

            resolved_path = str(Path(self.model_path).resolve())

            self._processor = AutoProcessor.from_pretrained(
                resolved_path,
                trust_remote_code=True,
            )
            self._model = Qwen3VLForConditionalGeneration.from_pretrained(
                resolved_path,
                torch_dtype="auto",
                device_map=self.device,
                trust_remote_code=True,
            )
            self._model.eval()
            self._loaded = True
            elapsed = (time.perf_counter() - t0) * 1000
            logger.info("Qwen3-VL loaded in %.0f ms", elapsed)
            return True

        except FileNotFoundError:
            self._load_error = f"Model path not found: {self.model_path}"
            logger.warning(self._load_error)
        except ImportError as e:
            self._load_error = f"Missing library: {e}. Run: pip install transformers accelerate qwen-vl-utils"
            logger.warning(self._load_error)
        except Exception as e:
            self._load_error = f"Model load failed: {e}"
            logger.error(self._load_error)

        return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def read_image(self, image_input) -> Dict[str, Any]:
        """
        Read container number from an image.

        Args:
            image_input: PIL Image, numpy array, or file path (str/Path)

        Returns dict:
            {
              "raw_text":    str,   # full VLM output
              "ocr_raw":     str,   # extracted container string (may have ?)
              "confidence":  float, # 0-1 based on completeness
              "method":      str,   # "qwen_vlm" or "fallback_regex"
              "latency_ms":  float,
            }
        """
        t0 = time.perf_counter()

        if not self._loaded:
            return self._fallback_result("model_not_loaded", t0)

        try:
            from PIL import Image as PILImage
            import torch

            # ── Normalise input to PIL Image ─────────────────────────────
            if isinstance(image_input, (str, Path)):
                pil_img = PILImage.open(str(image_input)).convert("RGB")
            elif hasattr(image_input, 'convert'):
                pil_img = image_input.convert("RGB")
            else:
                # numpy array
                pil_img = PILImage.fromarray(image_input).convert("RGB")

            # ── Build Qwen chat message ───────────────────────────────────
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_img},
                        {"type": "text", "text": self.PROMPT},
                    ],
                }
            ]

            # ── Tokenize ─────────────────────────────────────────────────
            text_input = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[text_input],
                images=[pil_img],
                return_tensors="pt",
            )
            # Move to model device
            device = next(self._model.parameters()).device
            inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}

            # ── Generate ─────────────────────────────────────────────────
            with torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                )

            # Decode only new tokens
            input_len = inputs["input_ids"].shape[1]
            raw_text = self._processor.decode(
                output_ids[0][input_len:], skip_special_tokens=True
            ).strip()

            latency_ms = (time.perf_counter() - t0) * 1000
            logger.info("VLM raw output: '%s' (%.0f ms)", raw_text, latency_ms)

            ocr_raw, confidence = self._parse_vlm_output(raw_text)

            return {
                "raw_text": raw_text,
                "ocr_raw": ocr_raw,
                "confidence": confidence,
                "method": "qwen_vlm",
                "latency_ms": round(latency_ms, 2),
            }

        except Exception as e:
            logger.error("VLM inference error: %s", e)
            return self._fallback_result(str(e), t0)

    def _parse_vlm_output(self, raw_text: str) -> Tuple[str, float]:
        """
        Parse VLM output to extract container number candidate.

        Strategy:
          1. Try to find 11-char ISO pattern directly.
          2. Try looser pattern (allows ? placeholders, spaces, dashes).
          3. Strip non-container chars and return what we got.

        Returns (ocr_raw, confidence) where confidence reflects how complete the read is.
        """
        if not raw_text or raw_text.upper() in ("UNKNOWN", "NONE", "N/A", ""):
            return "UNKNOWN", 0.0

        # Clean up: remove spaces/dashes within potential container numbers
        cleaned = re.sub(r'[\s\-_]', '', raw_text.upper())
        cleaned = re.sub(r'[^A-Z0-9?]', '', cleaned)

        # Try strict 11-char match first
        m = _FULL_PATTERN.search(cleaned)
        if m:
            return m.group(0).upper(), 1.0

        # Accept partial: at least 7 chars of alphanumeric / ?
        if len(cleaned) >= 7:
            # Pad with ? if shorter than 11
            padded = cleaned[:11].ljust(11, '?')
            known_chars = sum(1 for c in padded if c != '?')
            confidence = known_chars / 11.0
            return padded, confidence

        return cleaned if cleaned else "UNKNOWN", 0.1

    def _fallback_result(self, reason: str, t0: float) -> Dict[str, Any]:
        return {
            "raw_text": "",
            "ocr_raw": "UNKNOWN",
            "confidence": 0.0,
            "method": f"failed:{reason}",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }


# ═══════════════════════════════════════════════════════════════════════════
# SINGLETON — one model instance shared across the app
# ═══════════════════════════════════════════════════════════════════════════

_vlm_reader: Optional[VLMContainerReader] = None


def get_vlm_reader(model_path: str = r"E:\ocr\models\qwen3_vl_2b") -> VLMContainerReader:
    """Return (and lazily initialise) the global VLM reader."""
    global _vlm_reader
    if _vlm_reader is None:
        _vlm_reader = VLMContainerReader(model_path=model_path)
        _vlm_reader.load()
    return _vlm_reader


def reload_vlm(model_path: str) -> VLMContainerReader:
    """Force reload with a new model path."""
    global _vlm_reader
    _vlm_reader = VLMContainerReader(model_path=model_path)
    _vlm_reader.load()
    return _vlm_reader
