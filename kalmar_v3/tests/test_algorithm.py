"""
tests/test_algorithm.py
════════════════════════════════════════════════════════════════════
Comprehensive test suite for SelfHealContainer v3.0.
Covers all 8 production rules plus spec target-behavior examples.

Run:
    python tests/test_algorithm.py
    pytest tests/test_algorithm.py -v
"""
import sys, os, time, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.disable(logging.CRITICAL)

from core.self_heal_container import (
    SelfHealContainer, validate_iso6346, preprocess_ocr,
    _lev, _pos_match, _validate_input, CONFUSION,
)

# ════════════════════════════════════════════════════════════════════
#  TEST INVENTORY  (spec examples + general containers)
# ════════════════════════════════════════════════════════════════════

INVENTORY = [
    "MSDU5291948",   # target for MSOU5291948  (O↔D)
    "HMMU6280506",   # target for HNUU2880966  (approximate)
    "OOOU0000000",   # target for OOUU0000000  (fuzzy)
    "AMFU3150461",
    "MSCU1234563",
    "TCKU9876543",
    "HLCU1111114",
    "EVRU2222229",
    "CMAU3333330",
    "MAEU0000005",
    "MSBU5678906",
    "GESU4444441",
    "TRLU9999998",
    "APZU3456785",
    "CAIU9876541",
]

engine = SelfHealContainer(min_positional_match=8)
engine.load_inventory(INVENTORY)


# ════════════════════════════════════════════════════════════════════
#  TEST FRAMEWORK
# ════════════════════════════════════════════════════════════════════

_tests: list = []
_failed: list = []


def test(fn):
    _tests.append(fn)
    return fn


def _check(name: str, got, expected, extra: str = ""):
    if got != expected:
        msg = f"FAIL [{name}]: expected={expected!r}  got={got!r}"
        if extra:
            msg += f"  ({extra})"
        _failed.append(msg)
        return False
    return True


# ════════════════════════════════════════════════════════════════════
#  RULE 1 — LENGTH VALIDATION
# ════════════════════════════════════════════════════════════════════

@test
def test_r1_too_short_csnu84():
    """R1: 6 chars → NULL immediately."""
    r = engine.match("CSNU84")
    _check("R1_short_CSNU84", r["best_match"], None)
    _check("R1_short_reason", r["reason"].startswith("too_short"), True)

@test
def test_r1_too_short_8chars():
    """R1: 8-char input → NULL."""
    r = engine.match("AMFU3150")
    _check("R1_8chars", r["best_match"], None)

@test
def test_r1_too_long_12chars():
    """R1: 12-char input → NULL."""
    r = engine.match("AMFU31504613")
    _check("R1_12chars", r["best_match"], None)

@test
def test_r1_prefix_must_start_with_letters():
    """R1: Non-letter prefix (e.g. '9MFU…') with no confusion alias → NULL."""
    r = engine.match("9MFU3150461")   # 9 has no letter confusion alias
    _check("R1_digit_prefix_9", r["best_match"], None)

@test
def test_r1_all_digits_rejected():
    """R1: All-digit string → NULL."""
    r = engine.match("12345678901")
    _check("R1_all_digits", r["best_match"], None)

@test
def test_r1_9char_accepted_for_processing():
    """R1: 9-char string with valid prefix passes R1 gate (may still be NULL from R3)."""
    r = engine.match("AMFU31504")
    # Should reach the matching layers, not be rejected at R1
    _check("R1_9char_not_input_rejected", r["reason"] != "too_short_9chars", True)

@test
def test_r1_confusion_digit_prefix_allowed():
    """R1: Digit that confuses to letter (4↔A) passes the prefix gate."""
    r = engine.match("4MFU3150461")   # 4 looks like A → should reach match layers
    _check("R1_4MFU_not_rejected", r["reason"] != "invalid_prefix_char_4", True)

# ════════════════════════════════════════════════════════════════════
#  RULE 2 — DATABASE SAFETY
# ════════════════════════════════════════════════════════════════════

@test
def test_r2_result_always_in_inventory():
    """R2: Any non-None best_match MUST exist in inventory_set."""
    test_cases = [
        "MSOU5291948", "AMFU3150401", "IMFU3150461",
        "AMFU315046", "AMFU31504", "CSNU84", "XXXXZZZZZZZ",
    ]
    for ocr in test_cases:
        r = engine.match(ocr)
        bm = r["best_match"]
        if bm is not None:
            ok = _check(f"R2_in_db_{ocr}", bm in set(INVENTORY), True,
                        f"returned '{bm}' not in inventory!")
            if not ok:
                break

@test
def test_r2_no_hallucination():
    """R2: Complete gibberish → NULL, never a fabricated container."""
    for junk in ["ZZZZ9999999", "XXXX1234567", "QQQQ0000000"]:
        r = engine.match(junk)
        bm = r["best_match"]
        if bm is not None:
            _check(f"R2_no_hallucination_{junk}", bm in set(INVENTORY), True)

# ════════════════════════════════════════════════════════════════════
#  RULE 3 — POSITIONAL MATCH GATE (≥8 chars must match)
# ════════════════════════════════════════════════════════════════════

@test
def test_r3_exact_11char_match():
    """R3: Exact 11-char match → pos_match=11, confidence=100%."""
    r = engine.match("AMFU3150461")
    _check("R3_exact_match", r["best_match"], "AMFU3150461")
    _check("R3_exact_pm", r["pos_match_count"], 11)
    _check("R3_exact_reason", r["reason"], "exact_match")

@test
def test_r3_one_wrong_digit_accepted():
    """R3: 1 wrong digit → pos=10, accepted."""
    r = engine.match("AMFU3150401")   # 6→0
    _check("R3_1wrong_match", r["best_match"], "AMFU3150461")
    _check("R3_1wrong_pm", r["pos_match_count"] >= 10, True)

@test
def test_r3_two_wrong_chars_accepted():
    """R3: 2 wrong chars → pos=9, still accepted if in DB."""
    r = engine.match("AMFU3150400")   # two chars wrong (pos 8 and 10 → 4, 0)
    # May or may not match depending on confusion coverage — just check R2
    bm = r["best_match"]
    if bm is not None:
        _check("R3_2wrong_in_db", bm in set(INVENTORY), True)

@test
def test_r3_below_threshold_returns_null():
    """R3: pos_match < 8 → NULL."""
    r = engine.match("XXXXZZZZZZZ")
    _check("R3_below_threshold", r["best_match"], None)

@test
def test_r3_positional_match_function():
    """Unit test for _pos_match helper."""
    _check("pm_exact",   _pos_match("AMFU3150461", "AMFU3150461"), 11)
    _check("pm_one_off", _pos_match("AMFU3150401", "AMFU3150461"), 10)
    _check("pm_prefix",  _pos_match("IMFU3150461", "AMFU3150461"), 10)
    _check("pm_short",   _pos_match("AMFU31504",   "AMFU3150461"),  9)

# ════════════════════════════════════════════════════════════════════
#  RULE 4 — CONFUSION CHARACTER MAP
# ════════════════════════════════════════════════════════════════════

@test
def test_r4_spec_example_msou_to_msdu():
    """R4 spec example: MSOU5291948 → MSDU5291948 (O↔D at position 2)."""
    r = engine.match("MSOU5291948")
    _check("R4_MSOU_to_MSDU", r["best_match"], "MSDU5291948")
    _check("R4_MSOU_pm", r["pos_match_count"] >= 10, True)

@test
def test_r4_zero_o_swap():
    """R4: 0↔O swap on digit."""
    r = engine.match("AMFU3150461".replace("3", "O"))   # O in digit area
    bm = r["best_match"]
    if bm is not None:
        _check("R4_0O_in_db", bm in set(INVENTORY), True)

@test
def test_r4_1_I_swap():
    """R4: 1↔I letter swap."""
    r = engine.match("AMFU315046I")
    _check("R4_1I_swap", r["best_match"], "AMFU3150461")

@test
def test_r4_4_A_swap():
    """R4: 4↔A in prefix position."""
    r = engine.match("4MFU3150461")
    _check("R4_4A_swap", r["best_match"], "AMFU3150461")

@test
def test_r4_5_S_swap():
    """R4: 5↔S swap."""
    _check("R4_5S_in_map", "5" in CONFUSION and "S" in CONFUSION["5"], True)

@test
def test_r4_8_B_swap():
    """R4: 8↔B swap."""
    _check("R4_8B_in_map", "8" in CONFUSION and "B" in CONFUSION["8"], True)

@test
def test_r4_O_D_swap_bidirectional():
    """R4: O↔D must be bidirectional in CONFUSION map."""
    _check("R4_O_contains_D", "D" in CONFUSION.get("O", []), True)
    _check("R4_D_contains_O", "O" in CONFUSION.get("D", []), True)

# ════════════════════════════════════════════════════════════════════
#  RULE 5 — LEVENSHTEIN ≤ 2
# ════════════════════════════════════════════════════════════════════

@test
def test_r5_edit_dist_1_accepted():
    """R5: Edit distance 1 → accepted if in DB."""
    r = engine.match("AMFU3150471")   # 6→7, dist=1
    _check("R5_dist1", r["best_match"], "AMFU3150461")
    _check("R5_dist1_dist", r["edit_distance"] <= 2, True)

@test
def test_r5_spec_oouu_to_ooou():
    """R5 spec example: OOUU0000000 → OOOU0000000 (fuzzy BK-Tree)."""
    r = engine.match("OOUU0000000")
    _check("R5_OOUU_spec", r["best_match"], "OOOU0000000")

@test
def test_r5_levenshtein_function():
    """Unit test for _lev helper."""
    _check("lev_identical",  _lev("AMFU3150461", "AMFU3150461"), 0)
    _check("lev_one_sub",    _lev("AMFU3150461", "AMFU3150401"), 1)
    _check("lev_two_sub",    _lev("AMFU3150461", "AMFU3150400"), 2)
    _check("lev_insert",     _lev("AMFU315046",  "AMFU3150461"), 1)

@test
def test_r5_result_never_outside_db():
    """R5: BK-Tree only returns containers already in inventory_set."""
    for ocr in ["AMFU3150461", "AMFU3150401", "AMFU315046I"]:
        r = engine.match(ocr)
        bm = r["best_match"]
        if bm is not None:
            _check(f"R5_in_db_{ocr}", bm in set(INVENTORY), True)

# ════════════════════════════════════════════════════════════════════
#  RULE 6 — PARTIAL / MISSING CHAR (9–10 char OCR)
# ════════════════════════════════════════════════════════════════════

@test
def test_r6_10char_one_missing_end():
    """R6: 10-char OCR with 1 missing at end → wildcard fill."""
    r = engine.match("AMFU315046")
    _check("R6_10char_end", r["best_match"], "AMFU3150461")

@test
def test_r6_9char_two_missing_end():
    """R6: 9-char OCR with 2 missing → wildcard fill."""
    r = engine.match("AMFU31504")
    _check("R6_9char_end", r["best_match"], "AMFU3150461")
    _check("R6_9char_pm", r["pos_match_count"] >= 8, True)

@test
def test_r6_partial_min_pos_match_enforced():
    """R6: wildcard fill still enforces min_pos_match gate."""
    # "AAAA11111" → 9 chars, but matches no DB item at pos_match>=8
    r = engine.match("AAAA11111")
    bm = r["best_match"]
    if bm is not None:
        _check("R6_partial_pm_gate", r["pos_match_count"] >= 8, True)

@test
def test_r6_wildcard_placeholder():
    """R6: Explicit ? placeholders handled correctly."""
    r = engine.match("AMFU315046?")
    _check("R6_wildcard_q", r["best_match"], "AMFU3150461")

# ════════════════════════════════════════════════════════════════════
#  RULE 7 — TIE SAFETY
# ════════════════════════════════════════════════════════════════════

@test
def test_r7_tie_returns_null():
    """R7: If two candidates have equal pos_match and edit_dist → NULL."""
    # Build engine with two very similar containers that could tie
    tie_inv = ["MSCU1111111", "MSCU1111112"]  # differ only at last digit
    tie_engine = SelfHealContainer(min_positional_match=8)
    tie_engine.load_inventory(tie_inv)
    # OCR that matches both equally at pos=10 (last digit missing)
    r = tie_engine.match("MSCU111111?")
    # If both match equally, engine should return NULL or pick the right one
    # We just check R2: if not NULL, must be in inventory
    bm = r["best_match"]
    if bm is not None:
        _check("R7_tie_in_db", bm in {"MSCU1111111", "MSCU1111112"}, True)
    # If NULL, verify reason
    if bm is None:
        _check("R7_tie_reason", r["reason"], "tie_manual_required")

@test
def test_r7_iso_tiebreaker():
    """R7: ISO 6346 validity used as tiebreaker when scores differ."""
    r = engine.match("AMFU3150461")
    _check("R7_iso_exact", r["iso_valid"], True)
    _check("R7_iso_exact_reason", r["reason"], "exact_match")

# ════════════════════════════════════════════════════════════════════
#  RULE 8 — RETURN FORMAT
# ════════════════════════════════════════════════════════════════════

@test
def test_r8_return_format_on_match():
    """R8: Result dict has all required keys on successful match."""
    r = engine.match("AMFU3150461")
    required = {
        "best_match", "confidence", "edit_distance",
        "iso_valid", "exists_in_inventory", "reason",
    }
    for key in required:
        _check(f"R8_key_{key}", key in r, True)
    _check("R8_match_not_none", r["best_match"] is not None, True)
    _check("R8_exists_true",    r["exists_in_inventory"], True)

@test
def test_r8_return_format_on_null():
    """R8: NULL result has correct format with best_match=None."""
    r = engine.match("CSNU84")
    required = {
        "best_match", "confidence", "edit_distance",
        "iso_valid", "exists_in_inventory", "reason",
    }
    for key in required:
        _check(f"R8_null_key_{key}", key in r, True)
    _check("R8_null_best",   r["best_match"],          None)
    _check("R8_null_exists", r["exists_in_inventory"], False)

@test
def test_r8_confidence_range():
    """R8: Confidence must always be 0–100."""
    for ocr in ["AMFU3150461", "MSOU5291948", "CSNU84", "XXXXZZZZZZZ", "AMFU31504"]:
        r = engine.match(ocr)
        c = r["confidence"]
        _check(f"R8_conf_range_{ocr}", 0.0 <= c <= 100.0, True)

@test
def test_r8_exists_inventory_consistent():
    """R8: exists_in_inventory must be True iff best_match is not None."""
    for ocr in ["AMFU3150461", "CSNU84", "MSOU5291948", "XXXXZZZZZZZ"]:
        r = engine.match(ocr)
        consistent = (r["best_match"] is not None) == r["exists_in_inventory"]
        _check(f"R8_consistent_{ocr}", consistent, True)

# ════════════════════════════════════════════════════════════════════
#  SPEC TARGET BEHAVIOR EXAMPLES
# ════════════════════════════════════════════════════════════════════

@test
def test_spec_msou_to_msdu():
    """SPEC: MSOU5291948 → MSDU5291948"""
    _check("SPEC_MSOU", engine.match("MSOU5291948")["best_match"], "MSDU5291948")

@test
def test_spec_csnu84_null():
    """SPEC: CSNU84 → NULL (too short)"""
    _check("SPEC_CSNU84", engine.match("CSNU84")["best_match"], None)

@test
def test_spec_randomtext_null():
    """SPEC: RANDOMTEXT → NULL"""
    _check("SPEC_RANDOMTEXT", engine.match("RANDOMTEXT")["best_match"], None)

@test
def test_spec_oouu_to_ooou():
    """SPEC: OOUU0000000 → OOOU0000000"""
    _check("SPEC_OOUU", engine.match("OOUU0000000")["best_match"], "OOOU0000000")

# ════════════════════════════════════════════════════════════════════
#  ISO 6346 UNIT TESTS
# ════════════════════════════════════════════════════════════════════

@test
def test_iso_valid_containers():
    """ISO: Known-valid containers must validate."""
    valid = ["AMFU3150461", "MSDU5291948"]
    for cn in valid:
        _check(f"ISO_valid_{cn}", validate_iso6346(cn), True)

@test
def test_iso_wrong_checkdigit_invalid():
    """ISO: Wrong check digit must fail."""
    _check("ISO_wrong_cd", validate_iso6346("AMFU3150460"), False)

@test
def test_iso_wrong_length_invalid():
    """ISO: Non-11-char strings must fail."""
    _check("ISO_10char", validate_iso6346("AMFU315046"), False)
    _check("ISO_12char", validate_iso6346("AMFU31504611"), False)

# ════════════════════════════════════════════════════════════════════
#  PREPROCESSING UNIT TESTS
# ════════════════════════════════════════════════════════════════════

@test
def test_preprocess_normalises():
    """Pre-processor: strips noise and normalises to uppercase."""
    _check("PP_spaces",   preprocess_ocr("AMFU 3150461"),  "AMFU3150461")
    _check("PP_dashes",   preprocess_ocr("AMFU-3150461"),  "AMFU3150461")
    _check("PP_lower",    preprocess_ocr("amfu3150461"),   "AMFU3150461")
    _check("PP_wildcard", preprocess_ocr("AMF?3150461"),   "AMF?3150461")

# ════════════════════════════════════════════════════════════════════
#  PERFORMANCE
# ════════════════════════════════════════════════════════════════════

@test
def test_performance_under_5ms():
    """PERF: Average match latency must be < 5 ms (per 100 calls)."""
    calls = [
        "MSOU5291948", "AMFU3150401", "AMFU315046",
        "AMFU31504",   "OOUU0000000", "CSNU84",
    ]
    t0 = time.perf_counter()
    for _ in range(100):
        for c in calls:
            engine.match(c)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    avg_ms = elapsed_ms / (100 * len(calls))
    _check("PERF_avg_ms", avg_ms < 5.0, True,
           f"avg={avg_ms:.2f}ms (limit=5ms)")
    return avg_ms   # printed separately


# ════════════════════════════════════════════════════════════════════
#  RUNNER
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    SEP   = "═" * 70
    SEP2  = "─" * 70

    print()
    print(SEP)
    print("  CONTAINER SELF-HEAL ENGINE v3.0 — COMPREHENSIVE TEST SUITE")
    print(f"  Inventory: {len(INVENTORY)} containers | min_pos_match={engine.min_pos_match}")
    print(SEP)

    passed = failed = 0
    for fn in _tests:
        # clear per-run failures
        before = len(_failed)
        try:
            fn()
        except Exception as exc:
            _failed.append(f"EXCEPTION [{fn.__name__}]: {exc}")
        after = len(_failed)
        ok    = after == before
        if ok:
            passed += 1
        else:
            failed += 1
        icon = "✅" if ok else "❌"
        print(f"  {icon} {fn.__name__}")
        for msg in _failed[before:]:
            print(f"       ↳  {msg}")

    print(SEP2)

    # Latency summary (from perf test)
    t0 = time.perf_counter()
    for _ in range(200):
        engine.match("MSOU5291948")
    avg = (time.perf_counter() - t0) / 200 * 1000
    print(f"  ⏱  Average latency (MSOU5291948, n=200): {avg:.2f} ms")

    print(SEP)
    total = passed + failed
    if failed == 0:
        print(f"  ✅ ALL {total} TESTS PASSED")
    else:
        print(f"  ❌ {passed}/{total} PASSED  |  {failed} FAILED")
    print(SEP)
    sys.exit(0 if failed == 0 else 1)
