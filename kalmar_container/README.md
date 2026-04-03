# 🚢 Kalmar Container Intelligence
**Self-Healing Container Number Identification System**

Matches noisy/incomplete OCR output from Kalmar cameras against yard inventory in **milliseconds**.

---

## What It Fixes

| Failure Mode | OCR Returns | Correct Answer | How Fixed |
|---|---|---|---|
| Wrong digit | `AMFU3150401` | `AMFU3150461` | 6↔0 confusion swap |
| Wrong prefix letter | `IMFU3150461` | `AMFU3150461` | I↔A via BK-Tree |
| 1 char missing | `AMFU315046` | `AMFU3150461` | Wildcard fill |
| 2 chars missing | `AMFU31504` | `AMFU3150461` | Wildcard fill |
| 3+ chars missing | `AMFU3150` | `AMFU3150461` | Wildcard fill |
| Wildcards | `AMF?315046?` | `AMFU3150461` | Pattern match |
| Mixed errors | `IMFU31504` | `AMFU3150461` | Confusion + wildcard |

---

## Project Structure

```
kalmar_container/
│
├── config/
│   └── settings.py          ← ⭐ ALL CREDENTIALS & CONFIG HERE
│
├── core/
│   ├── self_heal_container.py   ← Main algorithm (standalone, no deps)
│   ├── vlm_ocr.py               ← Qwen3-VL OCR reader
│   └── auto_pipeline.py         ← YOLO + VLM + Self-Heal in one call
│
├── database/
│   ├── db_connector.py          ← MySQL + SQLite abstraction
│   └── mysql_setup.sql          ← Run once to create DB tables
│
├── app/
│   └── main_app.py              ← Streamlit UI
│
├── tests/
│   └── test_algorithm.py        ← Unit tests
│
├── requirements.txt
└── README.md
```

---

## Quick Setup

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Configure (edit ONE file only)
Open **`config/settings.py`** and set:

```python
# Switch to mysql for production
DB_MODE = "mysql"           # or "demo" for local testing

MYSQL_CONFIG = {
    "host":     "YOUR_SERVER_IP",
    "database": "aigatein",
    "user":     "YOUR_USERNAME",
    "password": "YOUR_PASSWORD",
}

BRANCH_ID  = "YOUR_BRANCH_ID"
COMPANY_ID = "YOUR_COMPANY_ID"

YOLO_MODEL_PATH = r"C:\path\to\your\model.pt"
VLM_MODEL_PATH  = r"C:\path\to\qwen3_vl_2b"
```

### Step 3 — Set up MySQL (production only)
```bash
mysql -u root -p < database/mysql_setup.sql
```

### Step 4 — Run
```bash
# Test the algorithm (no DB or models needed)
python core/self_heal_container.py

# Run the full Streamlit app
streamlit run app/main_app.py
```

---

## Use the Algorithm in Your Own Code

```python
from core.self_heal_container import SelfHealContainer

engine = SelfHealContainer()
engine.load_inventory(["AMFU3150461", "MSCU1234563", ...])

result = engine.match("AMFU3150401")  # wrong digit
print(result["best_match"])           # → "AMFU3150461"
print(result["confidence"])           # → 90.0
print(result["reason"])               # → "confusion_variant"
print(result["_latency_ms"])          # → 1.2
```

---

## Algorithm Performance

| Inventory Size | Typical Latency |
|---|---|
| 1 000 containers | 0.2 – 1 ms |
| 10 000 containers | 0.5 – 4 ms |
| 100 000 containers | 2 – 15 ms |

All matching runs from RAM — **zero database I/O per match**.
Inventory refreshes automatically in background every 30 seconds.

---

## How It Works (6 Layers)

1. **Exact hash** — O(1) Python set lookup
2. **Confusion variants** — swap 0↔O, 1↔I, 5↔S, 6↔G, 8↔B, 4↔A
3. **Prefix index** — filter by 4-letter owner code + confusion variants
4. **Wildcard fill** — try all positions for missing characters (1–5)
5. **Confusion + Wildcard** — combined layer for mixed errors
6. **BK-Tree fuzzy** — Levenshtein distance catch-all + adaptive distance for short strings

Plus **ISO 6346 check digit** validation to boost/verify every candidate.
