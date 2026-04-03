# Kalmar Container Intelligence v4.0

Production-safe container OCR self-healing system.

## The Problem This Solves

```
OCR reads:   CANU8749000
DB has:      CAAU8749000   ← N misread as A at position 2

Without this engine:  no_match (wrong)
With this engine:     CAAU8749000 ✅ (found in DB, 10/11 chars match)
```

The engine finds the correct container even when OCR gets **up to 3 characters wrong**, as long as at least 7 characters match positionally.

---

## Setup — 3 Steps

### Step 1 — Edit `config/settings.py`

```python
DB_MODE = "mysql"              # change from "demo"

MYSQL_CONFIG = {
    "host":     "your-mysql-host",
    "database": "aigatein",
    "user":     "your-username",
    "password": "your-password",
}

BRANCH_ID  = "YOUR_BRANCH"    # must match your DB rows
COMPANY_ID = "YOUR_COMPANY"
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Run

```bash
streamlit run app/main_app.py
```

---

## How the Matching Works

```
OCR Input:  CANU8749000
              ↓
[R1] Length gate: 9–11 chars, starts with 4 letters ✓
              ↓
[L1] Exact lookup in DB → not found
              ↓
[L2] BK-Tree fuzzy search (edit distance ≤ 3)
     _lev("CANU8749000", "CAAU8749000") = 1 → FOUND ✓
              ↓
[R3] pos_match("CANU8749000", "CAAU8749000") = 10 ≥ 7 → ACCEPTED ✓
[R2] "CAAU8749000" in inventory_set → TRUE ✓
              ↓
Return: CAAU8749000  confidence=94%  pos_match=10  edit_dist=1
```

### Safety Rules (all enforced simultaneously)

| Rule | What it does |
|------|-------------|
| R1 | Reject OCR shorter than 9 or longer than 11 chars → NULL |
| R2 | ONLY return containers present in your DB — no exceptions |
| R3 | At least 7 of 11 characters must match positionally |
| R4 | Known OCR confusion pairs: 0↔O, O↔D, N↔M, 1↔I, 5↔S, 8↔B … |
| R5 | Levenshtein edit distance ≤ 3 |
| R6 | Fill missing chars with wildcards (for 9–10 char OCR) |
| R7 | If two candidates score equally → return NULL (tie = manual check) |

### What "3 characters wrong, 7 match" means

```
OCR: C A X Y Z 7 4 9 0 0 0
DB:  C A A U 8 7 4 9 0 0 0
         ↑ ↑ ↑
     3 wrong, 7 match correctly → accepted if in DB
```

---

## Standalone Usage (no UI)

```python
from core.self_heal_container import SelfHealContainer

engine = SelfHealContainer(
    min_positional_match = 7,   # accept if ≥7 chars match
    max_edit_distance    = 3,   # BK-Tree search radius
)
engine.load_inventory(["CAAU8749000", "MSDU5291948", ...])

result = engine.match("CANU8749000")

if result["exists_in_inventory"]:
    gate_in(result["best_match"])   # → "CAAU8749000"
else:
    manual_verify()                 # → None returned

# Full result dict:
# {
#   "best_match":           "CAAU8749000",
#   "confidence":           93.6,
#   "pos_match_count":      10,
#   "edit_distance":        1,
#   "iso_valid":            True/False,
#   "exists_in_inventory":  True,
#   "reason":               "fuzzy_bktree",
#   "_latency_ms":          0.8,
# }
```

---

## MySQL Setup (production)

```bash
mysql -u root -p < database/mysql_setup.sql
```

Creates two tables: `aigatein` (inventory) and `ocr_match_log` (audit log).

---

## Run Tests

```bash
python core/self_heal_container.py   # algorithm self-test (16 cases)
python tests/test_algorithm.py       # full test suite (38 tests)
```

Expected output: `✅ ALL 38 TESTS PASSED` · avg latency ~0.8ms

---

## Project Structure

```
kalmar_final/
├── config/
│   └── settings.py          ← ONLY FILE YOU EDIT
├── core/
│   ├── self_heal_container.py   ← matching engine (standalone)
│   ├── vlm_ocr.py               ← Qwen3-VL OCR reader
│   └── auto_pipeline.py         ← YOLO + VLM + engine
├── database/
│   ├── db_connector.py          ← MySQL/SQLite, background refresh
│   └── mysql_setup.sql          ← one-time DB setup
├── app/
│   └── main_app.py              ← Streamlit UI
├── tests/
│   └── test_algorithm.py        ← 38 unit tests
└── requirements.txt
```

---

## Performance

| Case | Latency |
|------|---------|
| Exact match | ~0.01 ms |
| BK-Tree fuzzy (CANU→CAAU) | ~0.8 ms |
| Full confusion search | ~5 ms |
| 9-char wildcard fill | ~20 ms |

All matching runs from RAM — database is never queried during matching.
