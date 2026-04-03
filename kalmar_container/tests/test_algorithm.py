"""
tests/test_algorithm.py
════════════════════════
Unit tests for the self-heal algorithm.

Run:
    python tests/test_algorithm.py
    # or
    pytest tests/test_algorithm.py -v
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.self_heal_container import (
    SelfHealContainer, validate_iso6346,
    preprocess_ocr, _check_digit, _lev
)

INVENTORY = [
    "AMFU3150461", "MSCU1234563", "TCKU9876543",
    "HLCU1111114", "EVRU2222229", "CMAU3333330",
    "MAEU0000005", "MSBU5678906", "OHCU1234567",
    "GESU4444441", "TRLU9999998", "APZU3456785",
]

engine = SelfHealContainer(acceptance_threshold=55.0)
engine.load_inventory(INVENTORY)


def check(ocr, expected, desc):
    r = engine.match(ocr)
    ok = r["best_match"] == expected
    status = "PASS" if ok else "FAIL"
    if not ok:
        print(f"  ❌ {desc}: expected={expected} got={r['best_match']} "
              f"conf={r['confidence']:.0f}% reason={r['reason']}")
    return ok


def test_exact_match():
    assert check("AMFU3150461", "AMFU3150461", "exact match")

def test_digit_confusion():
    assert check("AMFU3150401", "AMFU3150461", "6↔0 digit confusion")

def test_letter_confusion():
    assert check("AMFU315046I", "AMFU3150461", "1↔I letter confusion")

def test_prefix_confusion_i_a():
    assert check("IMFU3150461", "AMFU3150461", "I↔A prefix confusion")

def test_prefix_confusion_4_a():
    assert check("4MFU3150461", "AMFU3150461", "4↔A prefix confusion")

def test_one_missing_end():
    assert check("AMFU315046", "AMFU3150461", "1 missing at end")

def test_one_wildcard():
    assert check("AMFU315046?", "AMFU3150461", "1 wildcard")

def test_two_missing():
    assert check("AMFU31504", "AMFU3150461", "2 chars missing")

def test_three_missing():
    assert check("AMFU3150", "AMFU3150461", "3 chars missing")

def test_four_missing():
    assert check("AMFU315", "AMFU3150461", "4 chars missing")

def test_two_wildcards():
    assert check("AMF?315046?", "AMFU3150461", "2 wildcards")

def test_mixed_prefix_and_missing():
    assert check("IMFU31504", "AMFU3150461", "wrong prefix + 2 missing")

def test_iso6346_valid():
    # AMFU3150461: correct ISO 6346 check digit is 1
    assert validate_iso6346("AMFU3150461")

def test_iso6346_invalid():
    assert not validate_iso6346("AMFU3150460")  # wrong check digit

def test_preprocess():
    assert preprocess_ocr(" amfu-315046 1 ") == "AMFU3150461"
    assert preprocess_ocr("AMF?315046?") == "AMF?315046?"

def test_levenshtein():
    assert _lev("AMFU3150461", "AMFU3150461") == 0
    assert _lev("AMFU3150461", "AMFU3150401") == 1
    assert _lev("AMFU3150461", "IMFU3150461") == 1

def test_no_match():
    r = engine.match("XXXX0000000")
    assert r["best_match"] is None or r["confidence"] < 55

def test_latency():
    import time
    t0 = time.perf_counter()
    for _ in range(100):
        engine.match("AMFU3150401")
    ms_per = (time.perf_counter() - t0) * 10   # /100 * 1000
    print(f"\n  Avg latency: {ms_per:.2f} ms/match (100 iterations)")
    assert ms_per < 100, f"Too slow: {ms_per:.1f} ms"


if __name__ == "__main__":
    tests = [
        test_exact_match,
        test_digit_confusion,
        test_letter_confusion,
        test_prefix_confusion_i_a,
        test_prefix_confusion_4_a,
        test_one_missing_end,
        test_one_wildcard,
        test_two_missing,
        test_three_missing,
        test_four_missing,
        test_two_wildcards,
        test_mixed_prefix_and_missing,
        test_iso6346_valid,
        test_iso6346_invalid,
        test_preprocess,
        test_levenshtein,
        test_no_match,
        test_latency,
    ]

    passed = 0
    print("\n══════════════════════════════════════════")
    print("  UNIT TESTS")
    print("══════════════════════════════════════════")
    for t in tests:
        try:
            t()
            print(f"  ✅ {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  ❌ {t.__name__}: {e}")
        except Exception as e:
            print(f"  💥 {t.__name__}: {e}")
    print("══════════════════════════════════════════")
    print(f"  {passed}/{len(tests)} passed")
    print("══════════════════════════════════════════")
    sys.exit(0 if passed == len(tests) else 1)
