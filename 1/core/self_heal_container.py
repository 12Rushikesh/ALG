"""
Self-Healing Container Identification Module
============================================
Matches noisy OCR strings from Kalmar reach-stacker cameras
against yard inventory (MySQL aigatein table).

Author: Self-Heal Container System
Version: 1.0.0
"""

import re
import time
import logging
import itertools
from typing import Optional, List, Dict, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("self_heal_container")


# ===========================================================================
# 1. ISO 6346 VALIDATOR
# ===========================================================================

_ISO_CHAR_VALUES: Dict[str, int] = {}
_val = 0
for _c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    if _val % 11 == 10:
        _val += 1
    _ISO_CHAR_VALUES[_c] = _val
    _val += 1
for _d in "0123456789":
    _ISO_CHAR_VALUES[_d] = int(_d)


def calculate_iso6346_check_digit(prefix10: str) -> Optional[int]:
    prefix10 = prefix10.upper().strip()
    if len(prefix10) != 10:
        return None
    total = 0
    for i, ch in enumerate(prefix10):
        val = _ISO_CHAR_VALUES.get(ch)
        if val is None:
            return None
        total += val * (2 ** i)
    remainder = total % 11
    return 0 if remainder == 10 else remainder


def validate_iso6346(container11: str) -> bool:
    container11 = container11.upper().strip()
    if len(container11) != 11:
        return False
    prefix10 = container11[:10]
    try:
        claimed_check = int(container11[10])
    except ValueError:
        return False
    expected = calculate_iso6346_check_digit(prefix10)
    return expected is not None and expected == claimed_check


# ===========================================================================
# 2. BK-TREE
# ===========================================================================

def levenshtein(s1: str, s2: str) -> int:
    if s1 == s2:
        return 0
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    len2 = len(s2)
    prev = list(range(len2 + 1))
    curr = [0] * (len2 + 1)
    for i, c1 in enumerate(s1, 1):
        curr[0] = i
        for j, c2 in enumerate(s2, 1):
            if c1 == c2:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev, curr = curr, prev
    return prev[len2]


def hamming(s1: str, s2: str) -> Optional[int]:
    if len(s1) != len(s2):
        return None
    return sum(a != b for a, b in zip(s1, s2))


class BKTree:
    def __init__(self):
        self._root: Optional[Tuple[str, Dict]] = None
        self._size = 0

    def add(self, item: str) -> None:
        if self._root is None:
            self._root = (item, {})
            self._size += 1
            return
        node = self._root
        while True:
            word, children = node
            d = levenshtein(item, word)
            if d == 0:
                return
            if d in children:
                node = children[d]
            else:
                children[d] = (item, {})
                self._size += 1
                return

    def search(self, query: str, max_dist: int) -> List[Tuple[str, int]]:
        if self._root is None:
            return []
        results = []
        stack = [self._root]
        while stack:
            word, children = stack.pop()
            d = levenshtein(query, word)
            if d <= max_dist:
                results.append((word, d))
            lo = max(1, d - max_dist)
            hi = d + max_dist
            for dist_key, child_node in children.items():
                if lo <= dist_key <= hi:
                    stack.append(child_node)
        results.sort(key=lambda x: x[1])
        return results

    def __len__(self):
        return self._size


# ===========================================================================
# 3. CONFUSION PERMUTATION ENGINE
# ===========================================================================

CONFUSION_MAP: Dict[str, List[str]] = {
    '8': ['B'], 'B': ['8'],
    '0': ['O'], 'O': ['0'],
    '5': ['S'], 'S': ['5'],
    '1': ['I', 'L'], 'I': ['1', 'L'], 'L': ['1', 'I'],
    '2': ['Z'], 'Z': ['2'],
    '6': ['G'], 'G': ['6'],
    '4': ['A'], 'A': ['4'],
}


def generate_confusion_variants(ocr: str, max_substitutions: int = 2, max_variants: int = 200) -> List[str]:
    confusable_positions = [
        (i, CONFUSION_MAP[ch])
        for i, ch in enumerate(ocr)
        if ch in CONFUSION_MAP
    ]
    variants: List[str] = []
    seen = {ocr}
    for num_subs in range(1, max_substitutions + 1):
        for positions in itertools.combinations(confusable_positions, num_subs):
            option_lists = [[(pos, alt) for alt in alts] for pos, alts in positions]
            for combo in itertools.product(*option_lists):
                candidate = list(ocr)
                for pos, alt_char in combo:
                    candidate[pos] = alt_char
                variant = "".join(candidate)
                if variant not in seen:
                    seen.add(variant)
                    variants.append(variant)
                    if len(variants) >= max_variants:
                        return variants
    return variants


# ===========================================================================
# 4. WILDCARD HANDLER
# ===========================================================================

def wildcard_matches(pattern: str, candidate: str) -> bool:
    if len(pattern) != len(candidate):
        return False
    return all(p == '?' or p == c for p, c in zip(pattern, candidate))


def generate_wildcard_patterns(ocr: str) -> List[str]:
    patterns = []
    if '?' in ocr and len(ocr) == 11:
        patterns.append(ocr)
        return patterns
    n = len(ocr)
    if n == 11:
        patterns.append(ocr)
    elif n < 11:
        missing = 11 - n
        if missing == 1:
            for i in range(12):
                new_str = ocr[:i] + '?' + ocr[i:]
                if len(new_str) == 11:
                    patterns.append(new_str)
        else:
            for positions in itertools.combinations(range(11), missing):
                chars = list(ocr)
                result = ['?'] * 11
                non_wild = [j for j in range(11) if j not in positions]
                for j, c in zip(non_wild, chars):
                    result[j] = c
                patterns.append("".join(result))
                if len(patterns) > 500:
                    break
    return patterns


def filter_inventory_by_wildcard(patterns: List[str], inventory: List[str]) -> List[str]:
    matched = set()
    for pattern in patterns:
        for item in inventory:
            if wildcard_matches(pattern, item):
                matched.add(item)
    return list(matched)


# ===========================================================================
# 5. CONFIDENCE SCORING
# ===========================================================================

def compute_confidence(candidate: str, ocr_raw: str, substitutions_used: int,
                       iso_valid: bool, dist: int, weights: Optional[Dict] = None) -> float:
    if weights is None:
        weights = {}
    base = weights.get("base", 40)
    iso_bonus = weights.get("iso_bonus", 30) if iso_valid else 0
    max_dist = weights.get("max_dist", 2)
    dist_bonus = weights.get("dist_bonus", 30) * max(0, 1 - dist / (max_dist + 1))
    confusion_penalty = weights.get("confusion_penalty", 5) * substitutions_used
    score = base + iso_bonus + dist_bonus - confusion_penalty
    return max(0.0, min(100.0, round(score, 2)))


# ===========================================================================
# 6. OCR PREPROCESSOR
# ===========================================================================

_UNICODE_FIXES = str.maketrans({
    '\u0030': '0', '\u004F': 'O', '\u006F': 'O',
    '\u0049': 'I', '\u006C': 'L', '\u0031': '1',
    '\u0042': 'B', '\u0038': '8',
})


def preprocess_ocr(raw: str) -> str:
    s = raw.upper()
    s = s.translate(_UNICODE_FIXES)
    s = re.sub(r"[^A-Z0-9?]", "", s)
    return s


# ===========================================================================
# 7. MAIN ENGINE
# ===========================================================================

class SelfHealContainer:
    def __init__(self, max_edit_distance: int = 2, max_substitutions: int = 2,
                 max_variants: int = 200, acceptance_threshold: float = 80.0,
                 weights: Optional[Dict] = None):
        self.max_edit_distance = max_edit_distance
        self.max_substitutions = max_substitutions
        self.max_variants = max_variants
        self.acceptance_threshold = acceptance_threshold
        self.weights = weights or {}
        self._inventory_set: set = set()
        self._inventory_list: List[str] = []
        self._bktree = BKTree()
        self._loaded_at: Optional[datetime] = None

    def load_inventory(self, container_nos: List[str]) -> None:
        self._inventory_set = set(container_nos)
        self._inventory_list = list(container_nos)
        self._bktree = BKTree()
        for cn in container_nos:
            self._bktree.add(cn)
        self._loaded_at = datetime.now()
        logger.info("Inventory loaded: %d containers, BK-tree size: %d",
                    len(container_nos), len(self._bktree))

    def inventory_size(self) -> int:
        return len(self._inventory_set)

    def match(self, ocr_raw: str, branch_id: Optional[str] = None,
              company_id: Optional[str] = None, camera_id: Optional[str] = None,
              missing_index: Optional[int] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        candidates: Dict[str, Dict] = {}

        ocr = preprocess_ocr(ocr_raw)

        # Exact match
        if len(ocr) == 11 and ocr in self._inventory_set:
            iso_ok = validate_iso6346(ocr)
            conf = compute_confidence(ocr, ocr, 0, iso_ok, 0, self.weights)
            self._add_candidate(candidates, ocr, conf, 0, 0, iso_ok, "exact_match")

        # Confusion variants
        variants = generate_confusion_variants(ocr, self.max_substitutions, self.max_variants)
        for variant in variants:
            subs_used = sum(a != b for a, b in zip(variant, ocr) if len(variant) == len(ocr))
            if len(variant) == 11 and variant in self._inventory_set:
                iso_ok = validate_iso6346(variant)
                dist = levenshtein(ocr, variant)
                conf = compute_confidence(variant, ocr, subs_used, iso_ok, dist, self.weights)
                self._add_candidate(candidates, variant, conf, dist, subs_used, iso_ok, "confusion_variant")

        # Wildcard
        if len(ocr) != 11 or '?' in ocr:
            patterns = generate_wildcard_patterns(ocr)
            if missing_index is not None:
                patterns = [p for p in patterns if p[missing_index] == '?' and
                            sum(1 for c in p if c == '?') == 1]
            wc_matches = filter_inventory_by_wildcard(patterns, self._inventory_list)
            for match in wc_matches:
                iso_ok = validate_iso6346(match)
                dist = levenshtein(ocr.replace('?', ''), match.replace('?', ''))
                conf = compute_confidence(match, ocr, 0, iso_ok, dist, self.weights)
                self._add_candidate(candidates, match, conf, dist, 0, iso_ok, "wildcard_match")

        # BK-Tree fuzzy
        bk_results = self._bktree.search(ocr, self.max_edit_distance)
        for bk_word, bk_dist in bk_results:
            if bk_word in self._inventory_set:
                iso_ok = validate_iso6346(bk_word)
                conf = compute_confidence(bk_word, ocr, 0, iso_ok, bk_dist, self.weights)
                self._add_candidate(candidates, bk_word, conf, bk_dist, 0, iso_ok, "fuzzy_bktree")

        sorted_candidates = sorted(candidates.values(),
                                   key=lambda x: (-x["confidence"], x["edit_distance"]))
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if not sorted_candidates:
            result = self._build_result(None, 0.0, 0, False, False, [], "no_match")
        else:
            best = sorted_candidates[0]
            if best["confidence"] >= self.acceptance_threshold:
                reason = best.get("reason", "fuzzy_match")
                result = self._build_result(best["container_no"], best["confidence"],
                                            best["edit_distance"], best["iso_valid"],
                                            True, sorted_candidates[:5], reason)
            else:
                result = self._build_result(None, best["confidence"], best["edit_distance"],
                                            best["iso_valid"], False, sorted_candidates[:5], "no_match")

        result["_latency_ms"] = round(elapsed_ms, 2)
        result["ocr_raw"] = ocr_raw
        result["ocr_normalized"] = ocr
        return result

    def _add_candidate(self, pool, container_no, confidence, dist, subs, iso_valid, reason):
        existing = pool.get(container_no)
        if existing is None or confidence > existing["confidence"]:
            pool[container_no] = {
                "container_no": container_no,
                "confidence": confidence,
                "edit_distance": dist,
                "substitutions_used": subs,
                "iso_valid": iso_valid,
                "reason": reason
            }

    def _build_result(self, best_match, confidence, edit_distance, iso_valid,
                      exists_in_inventory, candidates, reason):
        clean_candidates = [
            {"container_no": c["container_no"], "confidence": c["confidence"],
             "edit_distance": c["edit_distance"], "iso_valid": c["iso_valid"],
             "reason": c.get("reason", "")}
            for c in candidates
        ]
        return {
            "best_match": best_match,
            "confidence": confidence,
            "edit_distance": edit_distance,
            "iso_valid": iso_valid,
            "exists_in_inventory": exists_in_inventory,
            "candidates": clean_candidates,
            "reason": reason
        }
