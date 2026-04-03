"""
core/vlm_ocr.py
═══════════════
VLM Container Number Reader — Qwen3-VL-2B

Model path set in config/settings.py → VLM_MODEL_PATH.
Model is loaded ONCE at startup and reused for all frames.
Falls back gracefully if model is missing (dev mode).
"""

import re
import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

logger = logging.getLogger("kalmar.vlm")

_FULL_PATTERN = re.compile(r"[A-Z]{4}[0-9]{6}[0-9]", re.IGNORECASE)

_PROMPT = (
    "Look carefully at this image of a shipping container. "
    "Find and read the container number (ISO 6346 format). "
    "It consists of exactly 4 letters followed by 7 digits (e.g. MSCU1234567). "
    "The number may be printed horizontally or vertically. "
    "Output ONLY the 11 characters — no spaces, no dashes, no explanation. "
    "If a character is unclear, output '?' for that position. "
    "If no container number is visible, output: UNKNOWN"
)


class VLMContainerReader:
    """
    Qwen3-VL-2B powered container number reader.
    Configure model path in config/settings.py → VLM_MODEL_PATH.
    Call load() once at startup; then read_image() per frame.
    """

    def __init__(self, model_path: str, device: str = "auto", max_new_tokens: int = 32):
        self.model_path     = model_path
        self.device         = device
        self.max_new_tokens = max_new_tokens
        self._model         = None
        self._processor     = None
        self._loaded        = False
        self._load_error: Optional[str] = None

    def load(self) -> bool:
        """Load model. Returns True on success. Falls back gracefully on failure."""
        try:
            logger.info("Loading Qwen3-VL from: %s", self.model_path)
            t0 = time.perf_counter()
            from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration
            from transformers import AutoProcessor
            resolved = str(Path(self.model_path).resolve())
            self._processor = AutoProcessor.from_pretrained(resolved, trust_remote_code=True)
            self._model = Qwen3VLForConditionalGeneration.from_pretrained(
                resolved, torch_dtype="auto", device_map=self.device, trust_remote_code=True
            )
            self._model.eval()
            self._loaded = True
            logger.info("Qwen3-VL loaded in %.0f ms", (time.perf_counter() - t0) * 1000)
            return True
        except FileNotFoundError:
            self._load_error = f"Model not found: {self.model_path}"
        except ImportError as e:
            self._load_error = f"Missing lib: {e} — run: pip install transformers accelerate"
        except Exception as e:
            self._load_error = f"Load failed: {e}"
        logger.warning("VLM unavailable (fallback active): %s", self._load_error)
        return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def read_image(self, image_input) -> Dict[str, Any]:
        """
        Extract container number from image.
        Returns: {raw_text, ocr_raw, confidence, method, latency_ms}
        """
        t0 = time.perf_counter()
        if not self._loaded:
            return self._fail("model_not_loaded", t0)
        try:
            from PIL import Image as PILImage
            import torch
            if isinstance(image_input, (str, Path)):
                img = PILImage.open(str(image_input)).convert("RGB")
            elif hasattr(image_input, "convert"):
                img = image_input.convert("RGB")
            else:
                img = PILImage.fromarray(image_input).convert("RGB")

            messages = [{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": _PROMPT},
            ]}]
            text_input = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(text=[text_input], images=[img], return_tensors="pt")
            device = next(self._model.parameters()).device
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.no_grad():
                out = self._model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
                )
            raw = self._processor.decode(
                out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            ).strip()
            ms  = (time.perf_counter() - t0) * 1000
            logger.info("VLM output: '%s' (%.0f ms)", raw, ms)
            ocr_raw, conf = self._parse(raw)
            return {"raw_text": raw, "ocr_raw": ocr_raw, "confidence": conf,
                    "method": "qwen_vlm", "latency_ms": round(ms, 2)}
        except Exception as e:
            logger.error("VLM inference error: %s", e)
            return self._fail(str(e), t0)

    def _parse(self, raw: str) -> Tuple[str, float]:
        if not raw or raw.upper() in ("UNKNOWN", "NONE", "N/A", ""):
            return "UNKNOWN", 0.0
        cleaned = re.sub(r"[\s\-_]", "", raw.upper())
        cleaned = re.sub(r"[^A-Z0-9?]", "", cleaned)
        m = _FULL_PATTERN.search(cleaned)
        if m:
            return m.group(0).upper(), 1.0
        if len(cleaned) >= 7:
            padded = cleaned[:11].ljust(11, "?")
            return padded, sum(1 for c in padded if c != "?") / 11.0
        return cleaned or "UNKNOWN", 0.1

    def _fail(self, reason: str, t0: float) -> Dict[str, Any]:
        return {"raw_text": "", "ocr_raw": "UNKNOWN", "confidence": 0.0,
                "method": f"failed:{reason}",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}


# Singleton — one model loaded once, shared across all requests
_reader: Optional[VLMContainerReader] = None


def get_vlm_reader(model_path: str) -> VLMContainerReader:
    """Return (and lazily init) the global VLM reader singleton."""
    global _reader
    if _reader is None:
        _reader = VLMContainerReader(model_path=model_path)
        _reader.load()
    return _reader
