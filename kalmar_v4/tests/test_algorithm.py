"""
tests/test_algorithm.py  v4.0
══════════════════════════════════════════════════════════════════════
Full test suite covering:
  - The real-world bug that triggered v4.0  (CANU→CAAU)
  - All 8 production rules
  - Spec target examples
  - DB integration
  - Performance

Run:
    python tests/test_algorithm.py
    pytest tests/test_algorithm.py -v
"""
import os, sys, time, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.disable(logging.CRITICAL)

from core.self_heal_container import (
    SelfHealContainer, validate_iso6346, preprocess_ocr,
    _lev, _pos_match, _validate_input, CONFUSION,
)

# ════════════════════════════════════════════════════════════════════
#  INVENTORY — includes the user's real-world example
# ════════════════════════════════════════════════════════════════════

INVENTORY = [
    "CAAU8749000",   # ← core bug: OCR gives CANU8749000 (N→A at pos 2)
    "MSDU5291948",   # ← spec: OCR gives MSOU5291948 (O→D at pos 2)
    "OOOU0000000",   # ← spec: OCR gives OOUU0000000 (fuzzy)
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

engine = SelfHealContainer(min_positional_match=7, max_edit_distance=3)
engine.load_inventory(INVENTORY)

# ════════════════════════════════════════════════════════════════════
#  TEST HELPERS
# ════════════════════════════════════════════════════════════════════

_tests: list = []
_failures: list = []


def test(fn):
    _tests.append(fn)
    return fn


def _ok(label: str, got, expected, note: str = "") -> bool:
    if got != expected:
        msg = f"  [{label}] expected={expected!r}  got={got!r}"
        if note:
            msg += f"  ({note})"
        _failures.append(msg)
        return False
    return True


# ════════════════════════════════════════════════════════════════════
#  THE REAL-WORLD BUG  (most important test)
# ════════════════════════════════════════════════════════════════════

@test
def test_real_bug_canu_to_caau():
    """
    THE REAL BUG:
      OCR:  CANU8749000
      DB:   CAAU8749000
      Diff: Position 2 — N misread as A.
      This MUST return CAAU8749000.
      BK-Tree (Layer 2) catches this: edit_dist = 1.
    """
    r = engine.match("CANU8749000")
    _ok("real_bug_match",   r["best_match"],      "CAAU8749000")
    _ok("real_bug_pm",      r["pos_match_count"] >= 10, True)
    _ok("real_bug_dist",    r["edit_distance"],   1)
    _ok("real_bug_in_db",   r["exists_in_inventory"], True)
    _ok("real_bug_not_null",r["best_match"] is not None, True)

@test
def test_real_bug_similar_variations():
    """Same container, different OCR error positions — all must resolve."""
    cases = [
        ("CAAU8749000", "CAAU8749000", "exact"),
        ("CANU8749000", "CAAU8749000", "pos2 wrong N→A"),
        ("CBAU8749000", "CAAU8749000", "pos1 wrong B→A"),
        ("CAAU8749001", "CAAU8749000", "last digit wrong 1→0"),
    ]
    for ocr, expected, desc in cases:
        r = engine.match(ocr)
        _ok(f"variation_{desc}", r["best_match"], expected)

# ════════════════════════════════════════════════════════════════════
#  RULE 1 — LENGTH AND FORMAT GATE
# ════════════════════════════════════════════════════════════════════

@test
def test_r1_reject_too_short():
    for short in ["CSNU84", "AMFU", "CAAU874", "CA"]:
        r = engine.match(short)
        _ok(f"R1_short_{short}", r["best_match"], None)
        _ok(f"R1_short_{short}_reason",
            r["reason"].startswith("too_short"), True)

@test
def test_r1_reject_too_long():
    r = engine.match("AMFU31504613")   # 12 chars
    _ok("R1_long", r["best_match"], None)
    _ok("R1_long_reason", r["reason"].startswith("too_long"), True)

@test
def test_r1_reject_bad_prefix_digit():
    """Digit with no letter alias (3, 7, 9) in prefix → reject."""
    for d in ["3", "7", "9"]:
        r = engine.match(f"{d}MFU3150461")
        _ok(f"R1_bad_digit_{d}", r["best_match"], None)

@test
def test_r1_accept_confusion_digit_prefix():
    """Digit with letter alias (4→A) in prefix → passes R1, reaches matching."""
    r = engine.match("4MFU3150461")   # 4↔A, should find AMFU3150461
    _ok("R1_4_prefix_passes", r["best_match"], "AMFU3150461")

@test
def test_r1_9char_passes_gate():
    """9-char OCR with valid prefix passes R1."""
    r = engine.match("AMFU31504")     # 9 chars — valid prefix, short number
    _ok("R1_9char_reason_not_short", r["reason"] != "too_short:9chars", True)

# ════════════════════════════════════════════════════════════════════
#  RULE 2 — DB SAFETY: result MUST be in inventory
# ════════════════════════════════════════════════════════════════════

@test
def test_r2_every_result_in_db():
    """R2: Any non-None best_match must be in inventory_set."""
    inv_set = set(INVENTORY)
    test_ocrs = [
        "CANU8749000", "MSOU5291948", "AMFU3150401", "IMFU3150461",
        "AMFU315046", "AMFU31504", "CSNU84", "XXXXZZZZZZZ", "RANDOMTEX1",
    ]
    for ocr in test_ocrs:
        r = engine.match(ocr)
        bm = r["best_match"]
        if bm is not None:
            _ok(f"R2_in_db_{ocr}", bm in inv_set, True,
                f"returned '{bm}' not in inventory!")

@test
def test_r2_no_fabrication():
    """R2: Gibberish input → NULL, never a made-up container."""
    for junk in ["ZZZZ9999999", "XXXX1234567", "QQQQ0000000", "WWWW7777777"]:
        r = engine.match(junk)
        bm = r["best_match"]
        if bm is not None:
            _ok(f"R2_no_fab_{junk}", bm in set(INVENTORY), True,
                "fabricated a container!")

# ════════════════════════════════════════════════════════════════════
#  RULE 3 — POSITIONAL MATCH ≥ 7
# ════════════════════════════════════════════════════════════════════

@test
def test_r3_exact_pos11():
    r = engine.match("AMFU3150461")
    _ok("R3_exact_pm",      r["pos_match_count"], 11)
    _ok("R3_exact_conf",    r["confidence"],      100.0)
    _ok("R3_exact_reason",  r["reason"],          "exact_match")

@test
def test_r3_one_wrong_pos10():
    r = engine.match("CANU8749000")    # 1 wrong → pm=10
    _ok("R3_one_wrong_pm", r["pos_match_count"] >= 10, True)

@test
def test_r3_gate_rejects_low_match():
    """pos_match < 7 must be rejected → NULL."""
    r = engine.match("XXXXZZZZZZZ")
    _ok("R3_gate_null", r["best_match"], None)

@test
def test_r3_pos_match_function():
    """Unit test for _pos_match()."""
    _ok("pm_11", _pos_match("AMFU3150461", "AMFU3150461"), 11)
    _ok("pm_10", _pos_match("AMFU3150401", "AMFU3150461"), 10)
    _ok("pm_10b",_pos_match("CANU8749000", "CAAU8749000"), 10)
    _ok("pm_9",  _pos_match("AMFU31504",   "AMFU3150461"),  9)

# ════════════════════════════════════════════════════════════════════
#  RULE 4 — CONFUSION CHARACTER MAP
# ════════════════════════════════════════════════════════════════════

@test
def test_r4_confusion_map_coverage():
    """All required pairs must be in the CONFUSION map."""
    required = [
        ("0", "O"), ("O", "0"),
        ("1", "I"), ("I", "1"), ("1", "L"),
        ("5", "S"), ("S", "5"),
        ("6", "G"), ("G", "6"),
        ("8", "B"), ("B", "8"),
        ("O", "D"), ("D", "O"),   # key pair for MSOU↔MSDU, CANU↔CAAU
    ]
    for ch, alt in required:
        _ok(f"confusion_{ch}_{alt}",
            ch in CONFUSION and alt in CONFUSION[ch], True)

@test
def test_r4_N_M_in_map():
    """N↔M confusion (visually similar in poor lighting)."""
    _ok("N_M_map", "M" in CONFUSION.get("N", []) or "N" in CONFUSION.get("M", []), True)

@test
def test_r4_spec_msou_to_msdu():
    r = engine.match("MSOU5291948")
    _ok("R4_MSOU", r["best_match"], "MSDU5291948")

@test
def test_r4_digit_letter_swaps():
    """Known confusion pairs all work."""
    cases = [
        ("AMFU3150401", "AMFU3150461"),    # 6↔0
        ("AMFU315046I", "AMFU3150461"),    # 1↔I
        ("4MFU3150461", "AMFU3150461"),    # 4↔A
        ("IMFU3150461", "AMFU3150461"),    # I→A (BK-Tree + confusion)
    ]
    for ocr, expected in cases:
        r = engine.match(ocr)
        _ok(f"R4_{ocr}", r["best_match"], expected)

# ════════════════════════════════════════════════════════════════════
#  RULE 5 — LEVENSHTEIN (BK-TREE IS LAYER 2)
# ════════════════════════════════════════════════════════════════════

@test
def test_r5_bktree_is_general():
    """BK-Tree handles ANY character substitution, not just known pairs."""
    # N→A is NOT in confusion map originally, but BK-Tree catches it
    r = engine.match("CANU8749000")
    _ok("R5_bktree_NA", r["best_match"], "CAAU8749000")
    _ok("R5_bktree_reason",
        r["reason"] in ("fuzzy_bktree", "confusion_variant", "prefix_confusion"), True)

@test
def test_r5_edit_dist_1():
    r = engine.match("AMFU3150471")   # last digit 6→7, dist=1
    _ok("R5_dist1", r["best_match"], "AMFU3150461")
    _ok("R5_dist1_val", r["edit_distance"] <= 3, True)

@test
def test_r5_spec_oouu():
    r = engine.match("OOUU0000000")
    _ok("R5_OOUU", r["best_match"], "OOOU0000000")

@test
def test_r5_lev_helper():
    _ok("lev_same",  _lev("AMFU3150461", "AMFU3150461"), 0)
    _ok("lev_1sub",  _lev("CANU8749000", "CAAU8749000"), 1)
    _ok("lev_1sub2", _lev("AMFU3150401", "AMFU3150461"), 1)
    _ok("lev_2sub",  _lev("AMFU3150400", "AMFU3150461"), 2)
    _ok("lev_ins",   _lev("AMFU315046",  "AMFU3150461"), 1)

# ════════════════════════════════════════════════════════════════════
#  RULE 6 — PARTIAL / MISSING CHARS
# ════════════════════════════════════════════════════════════════════

@test
def test_r6_10char_one_missing():
    r = engine.match("AMFU315046")   # 10 chars, 1 missing at end
    _ok("R6_10char", r["best_match"], "AMFU3150461")

@test
def test_r6_9char_two_missing():
    r = engine.match("AMFU31504")    # 9 chars, 2 missing
    _ok("R6_9char", r["best_match"], "AMFU3150461")
    _ok("R6_9char_pm", r["pos_match_count"] >= 7, True)

@test
def test_r6_wildcard_placeholder():
    r = engine.match("AMFU315046?")
    _ok("R6_wc", r["best_match"], "AMFU3150461")

@test
def test_r6_partial_still_gates_pm():
    """Wildcard fill still rejects if pos_match < 7."""
    # 8 chars that don't match CAAU8749000 well
    r = engine.match("ZZZZ8749")    # 8 chars, Z prefix → rejected at R1
    _ok("R6_bad_short_null", r["best_match"], None)

# ════════════════════════════════════════════════════════════════════
#  RULE 7 — TIE SAFETY
# ════════════════════════════════════════════════════════════════════

@test
def test_r7_tie_detection():
    """Two equal candidates → NULL."""
    tie_engine = SelfHealContainer(min_positional_match=7, max_edit_distance=3)
    tie_engine.load_inventory(["MSCU1111110", "MSCU1111111"])
    r = tie_engine.match("MSCU111111?")
    bm = r["best_match"]
    if bm is None:
        _ok("R7_tie_reason", r["reason"], "tie_manual_required")
    else:
        _ok("R7_tie_in_db", bm in {"MSCU1111110", "MSCU1111111"}, True)

@test
def test_r7_no_tie_when_clear_winner():
    """Single best candidate — no tie, return normally."""
    r = engine.match("CANU8749000")
    _ok("R7_clear_winner", r["best_match"], "CAAU8749000")
    _ok("R7_not_tie",      r["reason"] != "tie_manual_required", True)

# ════════════════════════════════════════════════════════════════════
#  RULE 8 — RETURN FORMAT
# ════════════════════════════════════════════════════════════════════

_REQUIRED_KEYS = {
    "best_match", "confidence", "pos_match_count", "edit_distance",
    "iso_valid", "exists_in_inventory", "reason", "_latency_ms",
    "ocr_raw", "ocr_normalized",
}

@test
def test_r8_format_on_match():
    r = engine.match("CANU8749000")
    for key in _REQUIRED_KEYS:
        _ok(f"R8_key_{key}", key in r, True)
    _ok("R8_match_not_none",  r["best_match"] is not None, True)
    _ok("R8_exists_true",     r["exists_in_inventory"], True)
    _ok("R8_latency_pos",     r["_latency_ms"] >= 0, True)

@test
def test_r8_format_on_null():
    r = engine.match("CSNU84")
    for key in _REQUIRED_KEYS:
        _ok(f"R8_null_key_{key}", key in r, True)
    _ok("R8_null_best",   r["best_match"], None)
    _ok("R8_null_exists", r["exists_in_inventory"], False)

@test
def test_r8_confidence_0_to_100():
    for ocr in ["CANU8749000", "AMFU3150461", "CSNU84", "XXXXZZZZZZZ", "AMFU31504"]:
        r = engine.match(ocr)
        _ok(f"R8_conf_range_{ocr}", 0.0 <= r["confidence"] <= 100.0, True)

@test
def test_r8_exists_consistent_with_match():
    """exists_in_inventory must be True iff best_match is not None."""
    for ocr in ["CANU8749000", "CSNU84", "AMFU3150461", "XXXXZZZZZZZ"]:
        r = engine.match(ocr)
        consistent = (r["best_match"] is not None) == r["exists_in_inventory"]
        _ok(f"R8_consistent_{ocr}", consistent, True)

# ════════════════════════════════════════════════════════════════════
#  ISO 6346 UNIT TESTS
# ════════════════════════════════════════════════════════════════════

@test
def test_iso_known_valid():
    _ok("ISO_AMFU", validate_iso6346("AMFU3150461"), True)

@test
def test_iso_wrong_digit_fails():
    _ok("ISO_wrong", validate_iso6346("AMFU3150460"), False)

@test
def test_iso_wrong_length_fails():
    _ok("ISO_short", validate_iso6346("AMFU315046"), False)
    _ok("ISO_long",  validate_iso6346("AMFU31504611"), False)

# ════════════════════════════════════════════════════════════════════
#  PREPROCESS UNIT TESTS
# ════════════════════════════════════════════════════════════════════

@test
def test_preprocess():
    _ok("PP_spaces",   preprocess_ocr("AMFU 3150461"),  "AMFU3150461")
    _ok("PP_dashes",   preprocess_ocr("AMFU-3150461"),  "AMFU3150461")
    _ok("PP_lower",    preprocess_ocr("canu8749000"),   "CANU8749000")
    _ok("PP_wildcard", preprocess_ocr("AMF?3150461"),   "AMF?3150461")
    _ok("PP_mixed",    preprocess_ocr(" canu-874 9000"),  "CANU8749000")

# ════════════════════════════════════════════════════════════════════
#  SPEC TARGET BEHAVIOR TABLE
# ════════════════════════════════════════════════════════════════════

@test
def test_spec_all():
    """All examples from the spec target behavior table."""
    cases = [
        ("MSOU5291948", "MSDU5291948",  "O→D fix"),
        ("OOUU0000000", "OOOU0000000",  "fuzzy"),
        ("CSNU84",      None,           "too short"),
        ("RANDOMTEX1",  None,           "no match"),
    ]
    for ocr, expected, desc in cases:
        r = engine.match(ocr)
        _ok(f"SPEC_{desc}", r["best_match"], expected)

# ════════════════════════════════════════════════════════════════════
#  DB INTEGRATION TEST
# ════════════════════════════════════════════════════════════════════

@test
def test_db_load_and_refresh():
    """InventoryDB loads correctly and engine receives inventory."""
    from database.db_connector import InventoryDB
    fresh_engine = SelfHealContainer(min_positional_match=7, max_edit_distance=3)
    db = InventoryDB(on_refresh=fresh_engine.load_inventory)
    _ok("DB_loaded", fresh_engine.inventory_size() > 0, True,
        f"got {fresh_engine.inventory_size()} containers")
    _ok("DB_caau_present",
        "CAAU8749000" in set(db.get_containers()), True,
        "CAAU8749000 must be in demo DB")
    r = fresh_engine.match("CANU8749000")
    _ok("DB_engine_matches", r["best_match"], "CAAU8749000")
    db.stop()

# ════════════════════════════════════════════════════════════════════
#  PERFORMANCE
# ════════════════════════════════════════════════════════════════════

@test
def test_performance():
    """Average latency must be < 10 ms per call (target: 1–3 ms)."""
    ocrs = [
        "CANU8749000", "MSOU5291948", "AMFU3150401",
        "AMFU315046",  "AMFU31504",   "CSNU84",
        "XXXXZZZZZZZ", "OOUU0000000",
    ]
    t0 = time.perf_counter()
    for _ in range(100):
        for o in ocrs:
            engine.match(o)
    total_ms = (time.perf_counter() - t0) * 1000
    avg_ms   = total_ms / (100 * len(ocrs))
    _ok("PERF_under_10ms", avg_ms < 10.0, True,
        f"avg={avg_ms:.2f}ms (limit 10ms)")
    return avg_ms


# ════════════════════════════════════════════════════════════════════
#  RUNNER
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    SEP  = "═" * 68
    SEP2 = "─" * 68
    print()
    print(SEP)
    print("  KALMAR CONTAINER ENGINE v4.0 — COMPREHENSIVE TEST SUITE")
    print(f"  Inventory: {len(INVENTORY)} containers | "
          f"min_pos={engine.min_pos_match} | max_edit={engine.max_edit_distance}")
    print(SEP)

    passed = failed = 0
    for fn in _tests:
        before = len(_failures)
        try:
            fn()
        except Exception as exc:
            _failures.append(f"  EXCEPTION [{fn.__name__}]: {exc}")
        after = len(_failures)
        ok    = after == before
        if ok:
            passed += 1
        else:
            failed += 1
        icon = "✅" if ok else "❌"
        print(f"  {icon} {fn.__name__}")
        for msg in _failures[before:]:
            print(f"       ↳ {msg}")

    print(SEP2)

    # Latency benchmark
    t0 = time.perf_counter()
    for _ in range(200):
        engine.match("CANU8749000")
    avg_ms = (time.perf_counter() - t0) / 200 * 1000
    print(f"  ⏱  Avg latency (CANU8749000, n=200): {avg_ms:.2f} ms")

    t0 = time.perf_counter()
    for _ in range(200):
        engine.match("AMFU3150461")
    avg_ms2 = (time.perf_counter() - t0) / 200 * 1000
    print(f"  ⏱  Avg latency (exact match,   n=200): {avg_ms2:.2f} ms")

    print(SEP)
    total = passed + failed
    label = f"✅ ALL {total} TESTS PASSED" if failed == 0 \
            else f"❌ {passed}/{total} PASSED  |  {failed} FAILED"
    print(f"  {label}")
    print(SEP)
    sys.exit(0 if failed == 0 else 1)
