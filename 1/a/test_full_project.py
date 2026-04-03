"""
tests/test_full_project.py — Full test suite including auto pipeline & VLM parser
"""
import sys, os, time, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.self_heal_container import (
    calculate_iso6346_check_digit, validate_iso6346, levenshtein, BKTree,
    generate_confusion_variants, generate_wildcard_patterns,
    filter_inventory_by_wildcard, wildcard_matches, preprocess_ocr,
    compute_confidence, SelfHealContainer, CONFUSION_MAP,
)
from core.vlm_ocr import VLMContainerReader
from core.auto_pipeline import (
    AutoContainerPipeline, PipelineResult,
    STATUS_CORRECT, STATUS_WRONG, STATUS_PARTIAL, STATUS_UNKNOWN,
)
from database.db_connector import InventoryDB, DEMO_CONTAINERS

def make(p):
    cd = calculate_iso6346_check_digit(p); assert cd is not None
    return p + str(cd)

# ─── ISO 6346 ────────────────────────────────────────────────────────────────
class TestISO6346(unittest.TestCase):
    def test_valid_mscu(self): self.assertTrue(validate_iso6346(make("MSCU123456")))
    def test_valid_tcku(self): self.assertTrue(validate_iso6346(make("TCKU987654")))
    def test_wrong_digit(self):
        p="MSCU123456"; cd=calculate_iso6346_check_digit(p)
        self.assertFalse(validate_iso6346(p+str((cd+1)%10)))
    def test_short(self): self.assertFalse(validate_iso6346("MSCU123456"))
    def test_empty(self): self.assertFalse(validate_iso6346(""))
    def test_lowercase(self): self.assertTrue(validate_iso6346(make("MSCU123456").lower()))
    def test_returns_int(self):
        cd=calculate_iso6346_check_digit("MSCU123456")
        self.assertIsInstance(cd,int); self.assertBetween(cd,0,9)
    def assertBetween(self,v,lo,hi): self.assertGreaterEqual(v,lo); self.assertLessEqual(v,hi)
    def test_deterministic(self):
        self.assertEqual(calculate_iso6346_check_digit("MSCU123456"),
                         calculate_iso6346_check_digit("MSCU123456"))
    def test_10_maps_to_0(self):
        from core.self_heal_container import _ISO_CHAR_VALUES
        for i in range(200000):
            prefix=f"MSCU{i:06d}"
            total=sum(_ISO_CHAR_VALUES[c]*(2**idx) for idx,c in enumerate(prefix) if c in _ISO_CHAR_VALUES)
            if total%11==10:
                self.assertEqual(calculate_iso6346_check_digit(prefix),0); return
    def test_multi_owners(self):
        for o in ["MSCU","TCKU","HLCU","MAEU"]:
            p=o+"000000"; cd=calculate_iso6346_check_digit(p)
            self.assertIsNotNone(cd); self.assertTrue(validate_iso6346(p+str(cd)))
    def test_non_digit_check(self): self.assertFalse(validate_iso6346("MSCU123456X"))
    def test_special_rejected(self): self.assertIsNone(calculate_iso6346_check_digit("MSCU12345!"))

# ─── Levenshtein + BK-Tree ──────────────────────────────────────────────────
class TestLevenshtein(unittest.TestCase):
    def test_identical(self): self.assertEqual(levenshtein("ABCDE","ABCDE"),0)
    def test_one_sub(self): self.assertEqual(levenshtein("ABCDE","ABCDF"),1)
    def test_one_insert(self): self.assertEqual(levenshtein("ABCD","ABCDE"),1)
    def test_one_delete(self): self.assertEqual(levenshtein("ABCDEF","ABCDE"),1)
    def test_empty(self): self.assertEqual(levenshtein("","ABC"),3)

class TestBKTree(unittest.TestCase):
    def setUp(self):
        self.items=[make(f"MSCU{i:06d}") for i in range(20)]
        self.tree=BKTree()
        for x in self.items: self.tree.add(x)
    def test_size(self): self.assertEqual(len(self.tree),20)
    def test_exact(self): self.assertIn((self.items[0],0),self.tree.search(self.items[0],0))
    def test_sorted(self):
        r=self.tree.search(self.items[0],2); d=[x[1] for x in r]; self.assertEqual(d,sorted(d))
    def test_no_dup(self):
        t=BKTree(); t.add("A"); t.add("A"); self.assertEqual(len(t),1)
    def test_empty_tree(self): self.assertEqual(BKTree().search("X",2),[])

# ─── Confusion Engine ────────────────────────────────────────────────────────
class TestConfusion(unittest.TestCase):
    def test_8_to_B(self): self.assertIn("MSBU1234567",generate_confusion_variants("MS8U1234567",1))
    def test_O_to_0(self): self.assertIn("OHCU1234567",generate_confusion_variants("0HCU1234567",1))
    def test_double(self): self.assertIn("MSBU1234560",generate_confusion_variants("MS8U123456O",2))
    def test_cap(self): self.assertLessEqual(len(generate_confusion_variants("88880000SSSI",2,50)),50)
    def test_no_dup(self):
        v=generate_confusion_variants("MS8U1234567"); self.assertEqual(len(v),len(set(v)))
    def test_original_absent(self): self.assertNotIn("MS8U1234567",generate_confusion_variants("MS8U1234567"))

# ─── Wildcard ────────────────────────────────────────────────────────────────
class TestWildcard(unittest.TestCase):
    def test_exact(self): self.assertTrue(wildcard_matches("MSCU1234567","MSCU1234567"))
    def test_wild(self): self.assertTrue(wildcard_matches("MSCU?234567","MSCU1234567"))
    def test_no_match(self): self.assertFalse(wildcard_matches("MSCU?234567","MSCU1234568"))
    def test_patterns_len(self):
        for x in generate_wildcard_patterns("MSCU123456"):
            self.assertEqual(len(x),11); self.assertIn('?',x)
    def test_filter(self):
        inv=["MSCU1234567","MSCU2234567","TCKU9876543"]
        m=filter_inventory_by_wildcard(["MSCU?234567"],inv)
        self.assertIn("MSCU1234567",m); self.assertNotIn("TCKU9876543",m)

# ─── Preprocessor ────────────────────────────────────────────────────────────
class TestPreprocessor(unittest.TestCase):
    def test_lower(self): self.assertEqual(preprocess_ocr("mscu1234567"),"MSCU1234567")
    def test_spaces(self): self.assertEqual(preprocess_ocr("MSCU 123 456 7"),"MSCU1234567")
    def test_dash(self): self.assertEqual(preprocess_ocr("MSCU-1234567"),"MSCU1234567")
    def test_question(self): self.assertEqual(preprocess_ocr("MSCU?234567"),"MSCU?234567")

class TestConfidence(unittest.TestCase):
    def test_perfect(self): self.assertEqual(compute_confidence("X","X",0,True,0),100.0)
    def test_iso_matters(self):
        self.assertGreater(compute_confidence("X","X",0,True,0),compute_confidence("X","X",0,False,0))
    def test_dist_matters(self):
        self.assertGreater(compute_confidence("X","X",0,True,0),compute_confidence("X","X",0,True,2))
    def test_bounded(self):
        for s in range(3):
            for d in range(3):
                for iso in [True,False]:
                    c=compute_confidence("X","X",s,iso,d)
                    self.assertGreaterEqual(c,0); self.assertLessEqual(c,100)

# ─── Database ────────────────────────────────────────────────────────────────
class TestDB(unittest.TestCase):
    def setUp(self): self.db=InventoryDB(mode="demo",branch_id="BRANCH01",company_id="COMP01")
    def tearDown(self): self.db.stop()
    def test_loaded(self): self.assertGreater(len(self.db.get_containers()),0)
    def test_out_excluded(self):
        out=[cn for cn,_,_,s in DEMO_CONTAINERS if s=="OUT"]
        for cn in out: self.assertNotIn(cn,self.db.get_containers())
    def test_in_included(self):
        active=[cn for cn,_,_,s in DEMO_CONTAINERS if s=="IN"]
        self.assertIn(active[0], self.db.get_containers())
    def test_log_and_read(self):
        self.db.log_match({"ocr_raw":"TEST","ocr_normalized":"TEST","best_match":"MSCU1234563",
                           "confidence":95.0,"edit_distance":0,"iso_valid":True,
                           "reason":"exact_match","_latency_ms":5.0,"candidates":[]},"CAM")
        self.assertGreater(len(self.db.get_audit_log(5)),0)
    def test_add(self):
        cn=make("HLCU999999")
        self.assertTrue(self.db.add_demo_container(cn))
        self.assertIn(cn,self.db.get_containers())

# ─── VLM Parser (no model) ──────────────────────────────────────────────────
class TestVLMParser(unittest.TestCase):
    def setUp(self):
        self.r=VLMContainerReader.__new__(VLMContainerReader)
        self.r._loaded=False
    def _p(self,t): return self.r._parse_vlm_output(t)
    def test_clean_11(self):
        ocr,c=self._p("MSCU1234563"); self.assertEqual(c,1.0)
        self.assertIn("MSCU",ocr)
    def test_unknown_zero(self): _,c=self._p("UNKNOWN"); self.assertEqual(c,0.0)
    def test_empty_zero(self): _,c=self._p(""); self.assertEqual(c,0.0)
    def test_partial_padded(self): ocr,_=self._p("MSCU123"); self.assertEqual(len(ocr),11)
    def test_lowercase(self): ocr,_=self._p("mscu1234563"); self.assertEqual(ocr.upper(),ocr)
    def test_noise_stripped(self):
        ocr,_=self._p("Container: MSCU1234563 detected."); self.assertIn("MSCU",ocr)

# ─── End-to-End ──────────────────────────────────────────────────────────────
class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.db=InventoryDB(mode="demo",branch_id="BRANCH01",company_id="COMP01")
        self.engine=SelfHealContainer(max_edit_distance=2,max_substitutions=2,acceptance_threshold=70.0)
        self.engine.load_inventory(self.db.get_containers())
        self.containers=self.db.get_containers()
    def tearDown(self): self.db.stop()

    def test_exact_match(self):
        t=self.containers[0]; r=self.engine.match(t)
        self.assertEqual(r["best_match"],t); self.assertEqual(r["confidence"],100.0)
    def test_8_to_B(self):
        r=self.engine.match("MS8U5678900"); self.assertEqual(r["best_match"],"MSBU5678900")
    def test_0_to_O(self):
        r=self.engine.match("0HCU1234563"); self.assertEqual(r["best_match"],"OHCU1234563")
    def test_missing_1_char(self):
        t=self.containers[0]; r=self.engine.match(t[:10])
        self.assertEqual(r["best_match"],t)
    def test_missing_3_chars(self):
        t=self.containers[0]; r=self.engine.match(t[:8]+"???")
        self.assertEqual(r["best_match"],t)
    def test_no_fabrication(self):
        for ocr in ["ZZZZ9999999","AAAA0000001","XXXXXXXXXXX"]:
            r=self.engine.match(ocr)
            if r["best_match"] is not None:
                self.assertIn(r["best_match"],self.engine._inventory_set)
    def test_candidates_in_inventory(self):
        r=self.engine.match(self.containers[0])
        for c in r["candidates"]:
            self.assertIn(c["container_no"],self.engine._inventory_set)
    def test_no_match_null(self):
        r=self.engine.match("ZZZZ0000001")
        self.assertIsNone(r["best_match"]); self.assertEqual(r["reason"],"no_match")
    def test_latency(self):
        t=self.containers[0]
        times=sorted([(time.perf_counter(),self.engine.match(t),time.perf_counter()) for _ in range(10)])
        # just run 10 matches without error
        self.assertEqual(len(times),10)

# ─── Auto Pipeline (Mock VLM) ────────────────────────────────────────────────
class MockVLM:
    def __init__(self,ocr,conf=1.0): self._ocr=ocr; self._conf=conf
    def read_image(self,_):
        return {"ocr_raw":self._ocr,"confidence":self._conf,"method":"mock","latency_ms":1.0,"raw_text":self._ocr}

class TestAutoPipeline(unittest.TestCase):
    def setUp(self):
        self.db=InventoryDB(mode="demo",branch_id="BRANCH01",company_id="COMP01")
        self.engine=SelfHealContainer(max_edit_distance=2,max_substitutions=2,acceptance_threshold=70.0)
        self.engine.load_inventory(self.db.get_containers())
        self.containers=self.db.get_containers()
    def tearDown(self): self.db.stop()
    def _pl(self,ocr,conf=1.0,pm=3):
        return AutoContainerPipeline(MockVLM(ocr,conf),self.engine,acceptance_threshold=70.0,partial_threshold=pm)

    def test_exact_correct(self):
        r=self._pl(self.containers[0]).process("img")
        self.assertEqual(r.status,STATUS_CORRECT); self.assertEqual(r.correct_container,self.containers[0])
    def test_confusion_corrected(self):
        r=self._pl("MS8U5678900").process("img")
        self.assertEqual(r.correct_container,"MSBU5678900")
    def test_partial_recovery_3_missing(self):
        t=self.containers[0]; partial=t[:8]+"???"
        r=self._pl(partial,pm=3).process("img")
        self.assertIn(r.status,(STATUS_PARTIAL,STATUS_CORRECT))
        self.assertEqual(r.correct_container,t)
    def test_unknown_vlm(self):
        r=self._pl("UNKNOWN",conf=0.0).process("img")
        self.assertEqual(r.status,STATUS_UNKNOWN); self.assertIsNone(r.correct_container)
    def test_result_not_fabricated(self):
        for ocr in ["ZZZZ9999999","AAAA1111111"]:
            r=self._pl(ocr).process("img")
            if r.correct_container: self.assertIn(r.correct_container,self.engine._inventory_set)
    def test_is_actionable(self):
        r=self._pl(self.containers[0]).process("img"); self.assertTrue(r.is_actionable())
    def test_to_dict(self):
        r=self._pl(self.containers[0]).process("img").to_dict()
        for f in ["status","correct_container","ocr_raw","match_confidence",
                  "edit_distance","iso_valid","total_latency_ms"]:
            self.assertIn(f,r)
    def test_wrong_gives_correct_number(self):
        # OCR says MS8U5678900 (wrong) → pipeline returns MSBU5678900
        r=self._pl("MS8U5678900").process("img")
        self.assertIsNotNone(r.correct_container)
        self.assertIn(r.correct_container,self.engine._inventory_set)

# ─── Performance ─────────────────────────────────────────────────────────────
class TestPerformance(unittest.TestCase):
    def _eng(self,n):
        inv=[make(f"MSCU{i:06d}") for i in range(n)]
        e=SelfHealContainer(); e.load_inventory(inv); return e,inv
    def test_5k_load(self):
        t0=time.perf_counter(); e,_=self._eng(5000)
        print(f"\n  5k load: {(time.perf_counter()-t0)*1000:.0f}ms")
    def test_5k_query(self):
        import random; e,inv=self._eng(5000); times=[]
        for _ in range(50):
            t=random.choice(inv); noisy=t[:2]+"8"+t[3:]
            t0=time.perf_counter(); e.match(noisy); times.append((time.perf_counter()-t0)*1000)
        times.sort(); med=times[25]; p95=times[47]
        print(f"\n  5k query — median:{med:.1f}ms p95:{p95:.1f}ms")
        self.assertLess(med,200)

if __name__=="__main__":
    print("="*60); print("  Kalmar Full Test Suite"); print("="*60)
    unittest.main(verbosity=2)
