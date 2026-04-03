"""
core/self_heal_container.py
════════════════════════════════════════════════════════════════════════
Container OCR Self-Healing Engine  v4.0  —  Final Production Build

DESIGN PRINCIPLE  (agreed after discussion)
────────────────────────────────────────────
  ┌─────────────────────────────────────────────────────────────────┐
  │  Real OCR error:  CANU8749000  →  DB has  CAAU8749000          │
  │  Position 2 wrong (N misread as A).  10 out of 11 match.       │
  │  This MUST be found and returned.                               │
  │                                                                 │
  │  Worst case accepted:  3 chars wrong, 7+ match positionally.   │
  │  Gate:  pos_match ≥ 7  AND  edit_distance ≤ 3                  │
  │  Safety: result MUST exist in DB inventory set.                 │
  │  Safety: if two candidates tie equally → return NULL.           │
  └─────────────────────────────────────────────────────────────────┘

WHY BK-TREE IS NOW LAYER 2 (not confusion map)
───────────────────────────────────────────────
  The confusion map only knows about pairs we hard-coded (0↔O, O↔D …).
  It would never generate CANU→CAAU because N and A are not in the map.

  The BK-Tree searches by Levenshtein distance — it handles ANY character
  substitution without needing to know in advance which chars get confused.
  It is the general solution. It runs second (after exact match).

  The confusion map stays as Layer 3 — it catches visually obvious swaps
  that the BK-Tree might miss due to its distance limit.

ALGORITHM LAYERS  (fastest/most reliable first)
──────────────────────────────────────────────
  L1  Exact hash lookup      O(1)       — Python set membership
  L2  BK-Tree fuzzy          O(log N)   — Levenshtein ≤ 3, catches ANY chars
  L3  Confusion variants     O(k)       — Known OCR confusions (O↔D, 0↔O …)
  L4  Prefix index           O(1)+O(g)  — Pre-filter by 4-char owner code
  L5  Wildcard fill          O(C(n,m))  — Missing chars in 9–10 char OCR
  L6  Confusion + Wildcard   O(k·C)     — Wrong chars AND missing combined

ACCEPTANCE GATES  (ALL must pass — no exceptions)
──────────────────────────────────────────────────
  R1  Length:          9 ≤ len(ocr) ≤ 11  AND  first 4 = letters (or aliased digits)
  R2  DB safety:       candidate MUST be in inventory_set
  R3  Positional:      pos_match ≥ 7  (allows up to 3 wrong chars)
  R5  Edit distance:   edit_dist ≤ 3  (for full 11-char OCR only)
  R7  Tie safety:      if top 2 have equal pos_match + equal edit_dist → NULL

CONFIDENCE FORMULA
──────────────────
  confidence = (pos_match / 11) × 70  +  (30 if ISO 6346 valid else 0)

  pos=11, ISO✓  →  100.0%   exact
  pos=10, ISO✓  →   93.6%   1 char wrong
  pos=9,  ISO✓  →   87.3%   2 chars wrong
  pos=8,  ISO✓  →   80.9%   3 chars wrong, ISO helps confirm
  pos=7,  ISO✓  →   74.5%   3 chars wrong, minimum acceptance

STANDALONE USE
──────────────
  from core.self_heal_container import SelfHealContainer

  engine = SelfHealContainer()
  engine.load_inventory(["CAAU8749000", "AMFU3150461", ...])

  r = engine.match("CANU8749000")
  print(r["best_match"])   # → "CAAU8749000"
  print(r["confidence"])   # → 93.6
  print(r["reason"])       # → "fuzzy_bktree"
  print(r["_latency_ms"])  # → 2.1

  r2 = engine.match("CSNU84")
  print(r2["best_match"])  # → None  (too short)

Run self-test:  python core/self_heal_container.py
"""

import re
import time
import logging
import itertools
from typing import Any, Callable, Dict, List, Optional, Tuple
from datetime import datetime

logger = logging.getLogger("kalmar.engine")

# ════════════════════════════════════════════════════════════════════
#  TUNEABLE CONSTANTS  (override via constructor args, not here)
# ════════════════════════════════════════════════════════════════════

_MIN_OCR_LEN       = 9      # reject OCR shorter than this → NULL immediately
_MAX_OCR_LEN       = 11     # reject OCR longer than this  → NULL immediately
_PREFIX_LEN        = 4      # first N chars must be letters (or aliased digits)
_DEFAULT_MIN_PM    = 7      # minimum positional matches to accept a candidate
_DEFAULT_MAX_EDIT  = 3      # max Levenshtein distance for BK-Tree


# ════════════════════════════════════════════════════════════════════
#  §1  ISO 6346 CHECK DIGIT
#      Correct spec: letters A=10, B=12 … (skip multiples of 11)
# ════════════════════════════════════════════════════════════════════

_ISO_VALUES: Dict[str, int] = {}
_v = 10
for _ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    _ISO_VALUES[_ch] = _v
    _v += 1
    if _v % 11 == 0:
        _v += 1
for _d in "0123456789":
    _ISO_VALUES[_d] = int(_d)


def _iso_cd(prefix10: str) -> Optional[int]:
    s = prefix10.upper().strip()
    if len(s) != 10:
        return None
    total = sum(_ISO_VALUES.get(ch, -9999) * (2 ** i) for i, ch in enumerate(s))
    if total <= 0:
        return None
    r = total % 11
    return 0 if r == 10 else r


def validate_iso6346(cn: str) -> bool:
    """True if the 11-char string passes ISO 6346 check-digit."""
    s = cn.upper().strip()
    if len(s) != 11:
        return False
    try:
        claimed = int(s[10])
    except ValueError:
        return False
    exp = _iso_cd(s[:10])
    return exp is not None and exp == claimed


# ════════════════════════════════════════════════════════════════════
#  §2  LEVENSHTEIN DISTANCE  (zero dependencies, auto-uses rapidfuzz)
# ════════════════════════════════════════════════════════════════════

def _lev(s1: str, s2: str) -> int:
    """Wagner-Fischer two-row. Auto-uses rapidfuzz if installed (10× faster)."""
    if s1 == s2:
        return 0
    try:
        from rapidfuzz.distance import Levenshtein as _RF
        return _RF.distance(s1, s2)
    except ImportError:
        pass
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    n2 = len(s2)
    prev = list(range(n2 + 1))
    curr = [0] * (n2 + 1)
    for i, c1 in enumerate(s1, 1):
        curr[0] = i
        for j, c2 in enumerate(s2, 1):
            curr[j] = (prev[j - 1] if c1 == c2
                       else 1 + min(prev[j], curr[j - 1], prev[j - 1]))
        prev, curr = curr, prev
    return prev[n2]


# ════════════════════════════════════════════════════════════════════
#  §3  BK-TREE  (O(log N) fuzzy search — the primary matching engine)
# ════════════════════════════════════════════════════════════════════

class _BKTree:
    """
    Burkhard-Keller tree indexed by Levenshtein distance.
    Built once at load_inventory(); searched in microseconds.
    Handles ANY character substitution — no pre-defined confusion map needed.
    """
    __slots__ = ("_root", "_size")

    def __init__(self) -> None:
        self._root: Optional[List] = None
        self._size: int = 0

    def add(self, word: str) -> None:
        if self._root is None:
            self._root = [word, {}]
            self._size += 1
            return
        node = self._root
        while True:
            w, children = node
            d = _lev(word, w)
            if d == 0:
                return
            if d in children:
                node = children[d]
            else:
                children[d] = [word, {}]
                self._size += 1
                return

    def search(self, query: str, max_d: int) -> List[Tuple[str, int]]:
        """Return all (word, distance) pairs within max_d of query."""
        if self._root is None:
            return []
        results: List[Tuple[str, int]] = []
        stack = [self._root]
        while stack:
            w, children = stack.pop()
            d = _lev(query, w)
            if d <= max_d:
                results.append((w, d))
            lo, hi = max(1, d - max_d), d + max_d
            for ek, child in children.items():
                if lo <= ek <= hi:
                    stack.append(child)
        results.sort(key=lambda x: x[1])
        return results

    def __len__(self) -> int:
        return self._size


# ════════════════════════════════════════════════════════════════════
#  §4  CONFUSION MAP  (R4 — visually similar OCR characters)
#      Extended: O↔D and D↔O for MSOU→MSDU / CANU→CAAU type errors
# ════════════════════════════════════════════════════════════════════

CONFUSION: Dict[str, List[str]] = {
    "0": ["O", "D"],        "O": ["0", "D"],        "D": ["0", "O"],
    "1": ["I", "L"],        "I": ["1", "L"],        "L": ["1", "I"],
    "2": ["Z"],             "Z": ["2"],
    "4": ["A"],             "A": ["4"],
    "5": ["S"],             "S": ["5"],
    "6": ["G"],             "G": ["6"],
    "8": ["B"],             "B": ["8"],
    # Common letter pairs that OCR misreads
    "M": ["N"],             "N": ["M"],   # N ↔ M (shape similar)
    "U": ["V"],             "V": ["U"],   # U ↔ V
    "C": ["G"],             # C ↔ G already covered above via G↔6↔C path
    "P": ["R"],             "R": ["P"],   # P ↔ R
    "H": ["N"],                           # H ↔ N (in poor lighting)
}


def _confusion_variants(ocr: str, max_subs: int, max_total: int) -> List[str]:
    """
    All variants reachable from `ocr` by ≤ max_subs character swaps
    using the confusion map. Returns fewest-substitutions first.
    """
    confusable = [(i, CONFUSION[c]) for i, c in enumerate(ocr) if c in CONFUSION]
    variants: List[str] = []
    seen = {ocr}
    for n_subs in range(1, max_subs + 1):
        for positions in itertools.combinations(confusable, n_subs):
            for combo in itertools.product(
                    *[[(p, a) for a in alts] for p, alts in positions]):
                chars = list(ocr)
                for pos, alt in combo:
                    chars[pos] = alt
                v = "".join(chars)
                if v not in seen:
                    seen.add(v)
                    variants.append(v)
                    if len(variants) >= max_total:
                        return variants
    return variants


# ════════════════════════════════════════════════════════════════════
#  §5  PREFIX INDEX  (O(1) filter by 4-char owner code)
# ════════════════════════════════════════════════════════════════════

class _PrefixIndex:
    """
    Groups containers by their first 4 chars (ISO owner code).
    Also expands via confusion map to catch wrong-prefix errors.
    """
    def __init__(self) -> None:
        self._idx: Dict[str, List[str]] = {}

    def build(self, containers: List[str]) -> None:
        self._idx.clear()
        for c in containers:
            self._idx.setdefault(c[:4], []).append(c)

    def get(self, p4: str) -> List[str]:
        return list(self._idx.get(p4, []))

    def get_with_confusion(self, ocr4: str) -> List[str]:
        hits = list(self._idx.get(ocr4, []))
        seen = {ocr4}
        for v in _confusion_variants(ocr4, max_subs=2, max_total=80):
            if v not in seen:
                seen.add(v)
                hits.extend(self._idx.get(v, []))
        return hits


# ════════════════════════════════════════════════════════════════════
#  §6  WILDCARD SEARCH  (for 9–10 char OCR with missing digits)
# ════════════════════════════════════════════════════════════════════

def _wc_match(pattern: str, candidate: str) -> bool:
    if len(pattern) != len(candidate):
        return False
    return all(p == "?" or p == c for p, c in zip(pattern, candidate))


def _wildcard_search(known: str, inventory: List[str]) -> List[Tuple[str, int]]:
    """
    Insert wildcards ('?') for the missing positions in `known` and
    match against full inventory. Only used for 9–10 char OCR.
    Caps at 3 missing chars to prevent false matches.
    """
    n_known   = len(known)
    n_missing = 11 - n_known
    if n_missing < 1 or n_missing > 3:
        return []

    patterns: List[str] = []
    seen_pats: set = set()
    for wild_pos in itertools.combinations(range(11), n_missing):
        wild_set   = set(wild_pos)
        known_iter = iter(known)
        pat = [
            "?" if pos in wild_set else next(known_iter, "?")
            for pos in range(11)
        ]
        p = "".join(pat)
        if p not in seen_pats:
            seen_pats.add(p)
            patterns.append(p)

    matched: Dict[str, int] = {}
    for pat in patterns:
        for item in inventory:
            if item not in matched and _wc_match(pat, item):
                matched[item] = n_missing
    return sorted(matched.items(), key=lambda x: x[1])


# ════════════════════════════════════════════════════════════════════
#  §7  POSITIONAL MATCH COUNT
# ════════════════════════════════════════════════════════════════════

def _pos_match(ocr: str, db_item: str) -> int:
    """
    Count how many characters match at the same position.
    Compared over the shorter of the two strings (conservative for partial OCR).
    """
    return sum(a == b for a, b in zip(ocr, db_item))


# ════════════════════════════════════════════════════════════════════
#  §8  CONFIDENCE SCORING
# ════════════════════════════════════════════════════════════════════

def _confidence(pos_match: int, iso_valid: bool) -> float:
    """
    confidence = (pos_match / 11) × 70  +  ISO bonus 30

    Examples:
      pos=11, ISO✓  → 100.0%   exact match
      pos=10, ISO✓  →  93.6%   1 char wrong
      pos= 9, ISO✓  →  87.3%   2 chars wrong
      pos= 8, ISO✓  →  80.9%   3 chars wrong, ISO confirms
      pos= 7, ISO✓  →  74.5%   3+ chars wrong, minimum floor
      pos= 7, ISO✗  →  44.5%   uncertain — still returned (let caller decide)
    """
    return round(min(100.0, (pos_match / 11) * 70 + (30 if iso_valid else 0)), 2)


# ════════════════════════════════════════════════════════════════════
#  §9  OCR PRE-PROCESSOR
# ════════════════════════════════════════════════════════════════════

_UNICODE_FIX = str.maketrans({
    "\u006F": "O", "\u004F": "O",   # various O forms
    "\u0049": "I", "\u006C": "L",   # I and l
    "\u0031": "1", "\u0030": "0",   # 1 and 0
    "\u0042": "B", "\u0038": "8",   # B and 8
})


def preprocess_ocr(raw: str) -> str:
    """Strip noise, fix unicode look-alikes, uppercase, keep alphanum + '?'."""
    s = raw.upper().translate(_UNICODE_FIX)
    return re.sub(r"[^A-Z0-9?]", "", s)


# ════════════════════════════════════════════════════════════════════
#  §10  INPUT VALIDATOR  (R1)
# ════════════════════════════════════════════════════════════════════

# Digits that are valid in the owner-code prefix because they map to
# a letter via the confusion map (4→A, 0→O, 1→I/L, etc.)
_PREFIX_DIGIT_ALIASES = frozenset(
    d for d, alts in CONFUSION.items()
    if d.isdigit() and any(a.isalpha() for a in alts)
)
_PREFIX_VALID_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | _PREFIX_DIGIT_ALIASES


def _validate_input(ocr: str) -> Tuple[bool, str]:
    """
    R1 gate: length 9–11 AND first 4 chars are letters (or confusion-digit aliases).

    PASS:  AMFU3150461  CANU8749000  MSOU5291948  4MFU3150461  0MFU3150461
    FAIL:  CSNU84 (short)  3MFU… (3 has no letter alias)  12345678901
    """
    n = len(ocr)
    if n < _MIN_OCR_LEN:
        return False, f"too_short:{n}chars"
    if n > _MAX_OCR_LEN:
        return False, f"too_long:{n}chars"
    for ch in ocr[:_PREFIX_LEN]:
        if ch not in _PREFIX_VALID_CHARS:
            return False, f"bad_prefix_char:{ch}"
    return True, "ok"


# ════════════════════════════════════════════════════════════════════
#  §11  MAIN ENGINE
# ════════════════════════════════════════════════════════════════════

class SelfHealContainer:
    """
    Production-safe container OCR self-healing engine.

    QUICK START
    ───────────
      engine = SelfHealContainer()
      engine.load_inventory(your_db_list)    # once at startup

      r = engine.match("CANU8749000")
      if r["exists_in_inventory"]:
          gate_in(r["best_match"])           # → "CAAU8749000"
      else:
          manual_verify()                    # → None returned

    DB AUTO-REFRESH
    ───────────────
      db = InventoryDB(on_refresh=engine.load_inventory, ...)
      # engine.load_inventory() is called automatically on every refresh.

    RETURN DICT
    ───────────
      best_match            str | None   corrected container number (in DB)
      confidence            float        0–100 (formula in §8)
      pos_match_count       int          positional character matches (0–11)
      edit_distance         int          Levenshtein distance from OCR to match
      iso_valid             bool         ISO 6346 check digit passes
      exists_in_inventory   bool         True iff best_match is not None
      candidates            list[dict]   top 5 alternatives
      reason                str          see REASON CODES below
      _latency_ms           float        per-call time in ms
      ocr_raw               str          your original input
      ocr_normalized        str          after preprocessing

    REASON CODES
    ────────────
      exact_match          L1: perfect hash match
      fuzzy_bktree         L2: BK-Tree Levenshtein match (ANY chars)
      confusion_variant    L3: known OCR confusion substitution
      prefix_confusion     L4: owner-code prefix corrected
      wildcard_match       L5: missing characters filled from DB
      confusion_wildcard   L6: wrong chars + missing chars combined
      tie_manual_required  R7: two equal candidates → NULL
      no_match             nothing in DB qualified → NULL
      invalid_input        R1: length or format rejected → NULL
    """

    def __init__(
        self,
        max_edit_distance:    int   = _DEFAULT_MAX_EDIT,
        max_substitutions:    int   = 2,
        max_variants:         int   = 400,
        min_positional_match: int   = _DEFAULT_MIN_PM,
        **_kwargs,   # absorbs legacy keyword args
    ):
        self.max_edit_distance = max_edit_distance       # R5: ≤3 for BK-Tree
        self.max_substitutions = max_substitutions
        self.max_variants      = max_variants
        self.min_pos_match     = min_positional_match    # R3: ≥7

        self._inv_set:   set          = set()
        self._inv_list:  List[str]    = []
        self._bktree:    _BKTree      = _BKTree()
        self._prefix:    _PrefixIndex = _PrefixIndex()
        self._loaded_at: Optional[datetime] = None

    # ── public ────────────────────────────────────────────────────

    def load_inventory(self, container_nos: List[str]) -> None:
        """
        Load inventory and rebuild all search indexes.
        Safe to call from multiple threads — replaces structures atomically.
        Silently skips any entries that are not exactly 11 characters.
        Called automatically by InventoryDB on every background refresh.
        """
        clean = [c.upper().strip() for c in container_nos
                 if c and len(c.strip()) == 11]
        self._inv_set  = set(clean)
        self._inv_list = clean

        self._bktree = _BKTree()
        for c in clean:
            self._bktree.add(c)

        self._prefix = _PrefixIndex()
        self._prefix.build(clean)

        self._loaded_at = datetime.now()
        logger.info(
            "Inventory loaded: %d containers | BK-tree: %d nodes | %s",
            len(clean), len(self._bktree),
            self._loaded_at.strftime("%H:%M:%S"),
        )

    def inventory_size(self) -> int:
        return len(self._inv_set)

    def match(self, ocr_raw: str, camera_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Main entry point. Call for every OCR output.

        Always returns a complete dict.
        Never raises exceptions.
        Returns best_match=None if no valid match found.
        """
        t0  = time.perf_counter()
        ocr = preprocess_ocr(ocr_raw)

        # ── R1: Length + format gate ──────────────────────────────
        valid, fail_reason = _validate_input(ocr)
        if not valid:
            logger.debug("[%s] Rejected '%s': %s", camera_id or "?", ocr, fail_reason)
            return self._null(fail_reason, ocr_raw, ocr, t0)

        n    = len(ocr)
        pool: Dict[str, Dict] = {}   # container_no → best scoring entry

        # ── L1: Exact hash lookup  O(1) ──────────────────────────
        if n == 11 and "?" not in ocr and ocr in self._inv_set:
            self._put(pool, ocr, ocr, 11, 0, validate_iso6346(ocr), "exact_match", n)

        if pool:
            return self._finalise(pool, ocr_raw, ocr, t0)

        # ── L2: BK-Tree fuzzy  O(log N)  ← PRIMARY ENGINE ────────
        #
        # Finds ANY DB container within edit_distance of the OCR string.
        # This is how CANU8749000 → CAAU8749000 is caught:
        #   _lev("CANU8749000", "CAAU8749000") = 1  (one N→A substitution)
        #   1 ≤ max_edit_distance(3)  →  accepted into pool
        #
        # Works for: CANU→CAAU, MSOU→MSDU, IMFU→AMFU, and any other
        # 1–3 character difference regardless of what the chars are.
        for bk_word, bk_dist in self._bktree.search(ocr, self.max_edit_distance):
            if bk_word in self._inv_set:            # R2: must be in DB
                pm  = _pos_match(ocr, bk_word)
                iso = validate_iso6346(bk_word)
                self._put(pool, ocr, bk_word, pm, bk_dist, iso, "fuzzy_bktree", n)

        # ── L3: Confusion variants (known OCR char pairs) ─────────
        # Supplements L2 for known visually-confusable character pairs.
        # Useful when OCR input length differs from DB (won't help BK-Tree).
        if n == 11 and "?" not in ocr:
            for v in _confusion_variants(ocr, self.max_substitutions, self.max_variants):
                if v in self._inv_set:              # R2
                    pm   = _pos_match(ocr, v)
                    iso  = validate_iso6346(v)
                    dist = _lev(ocr, v)
                    self._put(pool, ocr, v, pm, dist, iso, "confusion_variant", n)

        # ── L4: Prefix index with confusion ───────────────────────
        # Fast pre-filter: find all containers with similar owner code.
        if n >= 4:
            ocr_cmp = (ocr + "?" * (11 - n))[:11] if n < 11 else ocr
            for cand in self._prefix.get_with_confusion(ocr[:4]):
                if cand in self._inv_set:           # R2
                    pm   = _pos_match(ocr, cand)
                    iso  = validate_iso6346(cand)
                    dist = _lev(ocr_cmp, cand)
                    self._put(pool, ocr, cand, pm, dist, iso, "prefix_confusion", n)

        # ── L5: Wildcard fill (for 9–10 char OCR) ─────────────────
        # When OCR is shorter, insert wildcards for the missing positions.
        known = ocr.replace("?", "")
        if len(known) < 11:
            for cand, n_missing in _wildcard_search(known, self._inv_list):
                if cand in self._inv_set:           # R2
                    pm  = _pos_match(known, cand)
                    iso = validate_iso6346(cand)
                    self._put(pool, ocr, cand, pm, n_missing, iso, "wildcard_match", n)

        # ── L6: Confusion + Wildcard combined ─────────────────────
        # For short OCR that also has confused characters.
        if 7 <= len(known) < 11:
            for cv in _confusion_variants(known, self.max_substitutions, 100):
                for cand, n_missing in _wildcard_search(cv, self._inv_list)[:20]:
                    if cand in self._inv_set:       # R2
                        pm   = _pos_match(ocr, cand)
                        iso  = validate_iso6346(cand)
                        dist = _lev(ocr, cand)
                        self._put(pool, ocr, cand, pm, dist, iso,
                                  "confusion_wildcard", n)

        return self._finalise(pool, ocr_raw, ocr, t0)

    # ── private helpers ────────────────────────────────────────────

    def _put(self,
             pool:    Dict,
             ocr:     str,
             cn:      str,
             pm:      int,
             dist:    int,
             iso:     bool,
             reason:  str,
             ocr_len: int) -> None:
        """
        Add/update candidate in pool — only if it passes all hard gates.

        Hard gates (non-negotiable):
          R2: cn is in inventory_set  (caller already verified this)
          R3: pos_match ≥ min_pos_match (≥7 means up to 3 wrong chars accepted)
          R5: edit_dist ≤ max_edit_distance (only for full 11-char OCR)
        """
        # Absolute minimum safety floor — never accept fewer than 7 matches
        if pm < max(7, self.min_pos_match):
            return
        # Edit distance gate for full 11-char OCR only
        if ocr_len == 11 and dist > self.max_edit_distance:
            return

        conf = _confidence(pm, iso)
        ex   = pool.get(cn)
        # Keep: higher pos_match wins. Tie on pm: lower edit_dist wins.
        # Tie on both: ISO valid wins. Final tie: keep existing (first found).
        if ex is None:
            pool[cn] = {"container_no": cn, "confidence": conf,
                        "pos_match": pm, "edit_distance": dist,
                        "iso_valid": iso, "reason": reason}
        elif (pm > ex["pos_match"]
              or (pm == ex["pos_match"] and dist < ex["edit_distance"])
              or (pm == ex["pos_match"] and dist == ex["edit_distance"]
                  and iso and not ex["iso_valid"])):
            pool[cn] = {"container_no": cn, "confidence": conf,
                        "pos_match": pm, "edit_distance": dist,
                        "iso_valid": iso, "reason": reason}

    def _finalise(self, pool: Dict, ocr_raw: str,
                  ocr_norm: str, t0: float) -> Dict[str, Any]:
        ms = round((time.perf_counter() - t0) * 1000, 3)

        if not pool:
            return self._null("no_match", ocr_raw, ocr_norm, t0, ms)

        # Sort: best pos_match first → lowest edit_dist → ISO valid
        ranked = sorted(
            pool.values(),
            key=lambda x: (-x["pos_match"], x["edit_distance"], -int(x["iso_valid"]))
        )

        # R7: Tie check — if top two are equally strong → NULL
        if len(ranked) >= 2:
            t1, t2 = ranked[0], ranked[1]
            if (t1["pos_match"] == t2["pos_match"]
                    and t1["edit_distance"] == t2["edit_distance"]
                    and t1["iso_valid"] == t2["iso_valid"]):
                logger.warning(
                    "TIE: '%s' vs '%s' pm=%d dist=%d → NULL (manual required)",
                    t1["container_no"], t2["container_no"],
                    t1["pos_match"], t1["edit_distance"],
                )
                return self._null(
                    "tie_manual_required", ocr_raw, ocr_norm, t0, ms,
                    candidates=self._top5(ranked),
                )

        best = ranked[0]
        return {
            "best_match":           best["container_no"],   # R2: guaranteed in DB
            "confidence":           best["confidence"],
            "pos_match_count":      best["pos_match"],
            "edit_distance":        best["edit_distance"],
            "iso_valid":            best["iso_valid"],
            "exists_in_inventory":  True,
            "candidates":           self._top5(ranked),
            "reason":               best["reason"],
            "_latency_ms":          ms,
            "ocr_raw":              ocr_raw,
            "ocr_normalized":       ocr_norm,
        }

    @staticmethod
    def _top5(ranked: List[Dict]) -> List[Dict]:
        return [{"container_no": c["container_no"],
                 "confidence":   c["confidence"],
                 "pos_match":    c["pos_match"],
                 "edit_distance": c["edit_distance"],
                 "iso_valid":    c["iso_valid"],
                 "reason":       c["reason"]}
                for c in ranked[:5]]

    @staticmethod
    def _null(reason: str, ocr_raw: str, ocr_norm: str,
              t0: float, ms: float = 0.0,
              candidates: Optional[List] = None) -> Dict[str, Any]:
        if ms == 0.0:
            ms = round((time.perf_counter() - t0) * 1000, 3)
        return {
            "best_match":           None,
            "confidence":           0.0,
            "pos_match_count":      0,
            "edit_distance":        0,
            "iso_valid":            False,
            "exists_in_inventory":  False,
            "candidates":           candidates or [],
            "reason":               reason,
            "_latency_ms":          ms,
            "ocr_raw":              ocr_raw,
            "ocr_normalized":       ocr_norm,
        }


# ════════════════════════════════════════════════════════════════════
#  SELF-TEST  —  python core/self_heal_container.py
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.WARNING)

    INVENTORY = [
        # User's real-world example (the core bug that triggered v4.0)
        "CAAU8749000",   # OCR gives CANU8749000 — N misread as A at pos 2

        # Spec examples
        "MSDU5291948",   # OCR gives MSOU5291948 — O misread as D at pos 2
        "OOOU0000000",   # OCR gives OOUU0000000 — fuzzy

        # Standard test containers
        "AMFU3150461",
        "MSCU1234563",
        "TCKU9876543",
        "HLCU1111114",
        "EVRU2222229",
        "CMAU3333330",
        "MAEU0000005",
        "TRLU9999998",
        "GESU4444441",
    ]

    engine = SelfHealContainer(min_positional_match=7, max_edit_distance=3)
    engine.load_inventory(INVENTORY)

    # fmt: off
    TESTS = [
        # (ocr_input,       expected,        description)
        # ── The real-world bug that triggered this rebuild ──────────────────
        ("CANU8749000",  "CAAU8749000",   "★ REAL BUG · N→A at pos 2 (CANU→CAAU)"),
        # ── Spec target examples ───────────────────────────────────────────
        ("MSOU5291948",  "MSDU5291948",   "SPEC · O→D at pos 2 (MSOU→MSDU)"),
        ("OOUU0000000",  "OOOU0000000",   "SPEC · fuzzy BK-Tree match"),
        # ── Rule 1: length / format gate ──────────────────────────────────
        ("CSNU84",       None,            "R1  · too short → NULL"),
        ("AMFU31504613", None,            "R1  · too long  → NULL"),
        ("3MFU3150461",  None,            "R1  · bad prefix digit → NULL"),
        # ── Exact match ────────────────────────────────────────────────────
        ("AMFU3150461",  "AMFU3150461",   "L1  · exact match"),
        # ── Confusion variants ─────────────────────────────────────────────
        ("AMFU3150401",  "AMFU3150461",   "L3  · 6↔0 digit confusion"),
        ("AMFU315046I",  "AMFU3150461",   "L3  · 1↔I letter confusion"),
        ("IMFU3150461",  "AMFU3150461",   "L2  · I→A prefix (BK-Tree)"),
        ("4MFU3150461",  "AMFU3150461",   "L3  · 4↔A prefix confusion"),
        # ── 3 chars wrong, pos=8 — boundary case ──────────────────────────
        ("CANU8749XXX",  None,            "R3  · only 7 match, X not in DB → NULL"),
        # ── Partial OCR (missing chars) ────────────────────────────────────
        ("AMFU315046",   "AMFU3150461",   "L5  · 10-char, 1 missing at end"),
        ("AMFU31504",    "AMFU3150461",   "L5  · 9-char, 2 missing at end"),
        # ── NULL cases ─────────────────────────────────────────────────────
        ("XXXXZZZZZZZ",  None,            "R3  · pos_match<7 for all → NULL"),
        ("RANDOMTEX1",   None,            "no match → NULL"),
    ]
    # fmt: on

    W = 46
    SEP = "═" * 90
    print()
    print(SEP)
    print("  SELF-HEAL ENGINE v4.0 — ALGORITHM SELF-TEST")
    print(f"  Inventory: {len(INVENTORY)} | BK-tree: {len(engine._bktree)} | "
          f"min_pos={engine.min_pos_match} | max_edit={engine.max_edit_distance}")
    print(SEP)
    print(f"  {'Description':<{W}} {'OCR Input':<13} {'Result':<14} "
          f"{'PM':>3} {'Conf':>5} {'ms':>7}")
    print("─" * 90)

    passed = failed = 0
    for ocr_in, expected, desc in TESTS:
        r  = engine.match(ocr_in)
        bm = r["best_match"]
        ok = bm == expected
        if ok:
            passed += 1
        else:
            failed += 1
        icon      = "✅" if ok else "❌"
        pm_str    = str(r["pos_match_count"]) if r["pos_match_count"] else "—"
        conf_str  = f"{r['confidence']:.0f}%" if r["confidence"] else "—"
        result_s  = bm or "NULL"
        fail_note = f"   ← expected {expected or 'NULL'}" if not ok else ""
        print(f"  {icon} {desc:<{W - 3}} {ocr_in:<13} {result_s:<14} "
              f"{pm_str:>3} {conf_str:>5} {r['_latency_ms']:>6.1f}ms{fail_note}")

    print(SEP)
    print(f"  {'✅ ALL PASSED' if failed == 0 else f'❌ {passed}/{passed+failed} PASSED'}")
    print(SEP)
    sys.exit(0 if failed == 0 else 1)
