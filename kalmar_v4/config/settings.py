"""
╔══════════════════════════════════════════════════════════════════════╗
║   config/settings.py  ·  ALL CONFIG, CREDENTIALS AND TUNING HERE   ║
║   This is the ONLY file you need to edit for your live project.     ║
╚══════════════════════════════════════════════════════════════════════╝

QUICK SETUP — 4 STEPS ONLY
────────────────────────────
 1. DATABASE → set DB_MODE and fill MYSQL_CONFIG
 2. MODELS   → set YOLO_MODEL_PATH and VLM_MODEL_PATH
 3. TUNING   → adjust ENGINE_SETTINGS if match quality needs tweaking
 4. Run:  streamlit run app/main_app.py
"""

# ═══════════════════════════════════════════════════════════════════
#  1.  DATABASE   ← YOUR CREDENTIALS GO HERE
# ═══════════════════════════════════════════════════════════════════

# "demo"  → SQLite in-memory, zero setup, great for testing
# "mysql" → Your production MySQL server
DB_MODE = "mysql"   # ← change to "mysql" for production

MYSQL_CONFIG = {
    "host":            "localhost",           # ← MySQL server IP / hostname
    "port":            3306,                  # ← MySQL port (default 3306)
    "database":        "yard1",            # ← database name  ★ CHANGE ★
    "user":            "root",                # ← MySQL username ★ CHANGE ★
    "password":        "rapport",  # ← MySQL password ★ CHANGE ★
    "connect_timeout": 5,
}

# Inventory is filtered by these two values in the aigatein table.
# Must match the actual column values in your database.
BRANCH_ID  = "B00001"    # ← your branch_id value   ★ CHANGE THIS ★
COMPANY_ID = "C00001"      # ← your company_id value  ★ CHANGE THIS ★

# How often (seconds) the background thread re-fetches inventory from DB.
# Containers that gate OUT are automatically excluded on the next cycle.
INVENTORY_REFRESH_INTERVAL = 30

# ═══════════════════════════════════════════════════════════════════
#  2.  YOLO MODEL   ← YOUR MODEL PATH HERE
# ═══════════════════════════════════════════════════════════════════

YOLO_MODEL_PATH   = r"D:\Rushikesh\project\kalmarContainerN\kalmarcon.pt"  # ← CHANGE THIS
YOLO_CONF         = 0.35
YOLO_IOU          = 0.60
YOLO_IMG_SIZE     = 1024
YOLO_CROP_PADDING = 0.20   # expand detected bbox by 20% on each side

# ═══════════════════════════════════════════════════════════════════
#  3.  VLM OCR MODEL   ← YOUR MODEL PATH HERE
# ═══════════════════════════════════════════════════════════════════

VLM_MODEL_PATH    = r"E:\ocr\models\qwen3_vl_2b"   # ← CHANGE THIS
VLM_DEVICE        = "auto"   # "auto" | "cuda" | "cuda:0" | "cpu"
VLM_MAX_NEW_TOKENS = 32

# ═══════════════════════════════════════════════════════════════════
#  4.  ENGINE TUNING
#      See core/self_heal_container.py §§ 1-11 for details on each param.
# ═══════════════════════════════════════════════════════════════════

ENGINE_SETTINGS = {
    # ── Safety gates ───────────────────────────────────────────────
    # Minimum chars that must match positionally for a candidate to qualify.
    # 8 = allows up to 3 wrong characters.  NEVER go below 7.
    "min_positional_match": 7,

    # Max Levenshtein edit distance (for full 11-char OCR).
    # 2 handles most real-world OCR errors. Increase to 3 only if needed.
    "max_edit_distance": 3,

    # ── Confusion substitution ─────────────────────────────────────
    # How many confusion swaps to try per candidate (1 or 2 is enough).
    "max_substitutions": 2,

    # Hard cap on total confusion variants generated per query.
    "max_variants": 300,

    # ── Acceptance thresholds ──────────────────────────────────────
    # Minimum confidence % to auto-accept a match (0–100).
    # Below this → returned as candidate but NOT auto-confirmed.
    "acceptance_threshold": 50.0,


    # ── Partial OCR (R6) ───────────────────────────────────────────
    # Max missing characters to attempt wildcard fill.
    # 2 = handles 9 and 10-char OCR. 3 = also handles 8-char (slower).
    "max_missing_chars": 2,

    # ── Pipeline thresholds ────────────────────────────────────────
    # Minimum match count before pipeline treats result as PARTIAL vs WRONG.
    "partial_threshold": 3,
}

# ═══════════════════════════════════════════════════════════════════
#  5.  APP SETTINGS
# ═══════════════════════════════════════════════════════════════════

CAMERA_ID = "CAM_SPREADER_01"
APP_TITLE = "Kalmar Container Intelligence"
LOG_LEVEL = "INFO"   # DEBUG | INFO | WARNING | ERROR
