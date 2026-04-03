"""
╔══════════════════════════════════════════════════════════════════╗
║          config/settings.py  —  ALL CONFIG LIVES HERE           ║
║  This is the ONLY file you need to edit for your live project.  ║
╚══════════════════════════════════════════════════════════════════╝

QUICK SETUP GUIDE
─────────────────
1. DATABASE  → set DB_MODE and fill MYSQL_CONFIG with your credentials
2. YOLO      → set YOLO_MODEL_PATH to your .pt model file
3. VLM OCR   → set VLM_MODEL_PATH to your Qwen3-VL folder
4. TUNING    → adjust ENGINE_SETTINGS thresholds if needed
5. Done.  Never need to touch any other file.
"""

# ═══════════════════════════════════════════════════════════════════
#  1.  DATABASE  ← YOUR CREDENTIALS GO HERE
# ═══════════════════════════════════════════════════════════════════

# Switch between modes:
#   "demo"  → uses built-in SQLite (no MySQL needed, great for testing)
#   "mysql" → connects to your production MySQL database
DB_MODE = "mysql"   # ← change to "mysql" for production

# ── MySQL credentials (only used when DB_MODE = "mysql") ──────────
MYSQL_CONFIG = {
    "host":            "localhost",           # ← YOUR MySQL server IP or hostname
    "port":            3306,                  # ← MySQL port (usually 3306)
    "database":        "yard1",            # ← Your database name
    "user":            "root",                # ← MySQL username
    "password":        "rapport",  # ← MySQL password  ★ CHANGE THIS ★
    "pool_size":       5,                     # connection pool (keep 3-10)
    "connect_timeout": 5,                     # seconds before timeout
}

# ── Inventory filter — which rows to load from aigatein table ─────
# These must match the actual values in your aigatein table columns
BRANCH_ID  = "B00001"    # ← your branch_id value   ★ CHANGE THIS ★
COMPANY_ID = "C00001"      # ← your company_id value  ★ CHANGE THIS ★

# How often (seconds) the background thread re-fetches inventory from DB.
# Containers gated OUT are automatically excluded on next refresh.
# Lower = fresher data, higher = less DB load. 30s is good for most yards.
INVENTORY_REFRESH_INTERVAL = 30   # seconds

# ═══════════════════════════════════════════════════════════════════
#  2.  YOLO MODEL  ← YOUR MODEL PATH HERE
# ═══════════════════════════════════════════════════════════════════

# Full path to your trained YOLO .pt file
YOLO_MODEL_PATH    = r"D:\Rushikesh\project\kalmarContainerN\kalmarcon.pt"   # ← CHANGE THIS

YOLO_CONF          = 0.35    # detection confidence threshold
YOLO_IOU           = 0.60    # NMS IoU threshold
YOLO_IMG_SIZE      = 1024    # inference image size (pixels)
YOLO_CROP_PADDING  = 0.20    # expand detected bbox by 20% each side

# ═══════════════════════════════════════════════════════════════════
#  3.  VLM OCR MODEL  ← YOUR MODEL PATH HERE
# ═══════════════════════════════════════════════════════════════════

# Full path to your downloaded Qwen3-VL-2B model folder
VLM_MODEL_PATH     = r"E:\ocr\models\qwen3_vl_2b"      # ← CHANGE THIS

VLM_DEVICE         = "auto"   # "auto" | "cuda" | "cuda:0" | "cpu"
VLM_MAX_NEW_TOKENS = 32       # keep low — container numbers are short

# ═══════════════════════════════════════════════════════════════════
#  4.  SELF-HEAL ENGINE TUNING
# ═══════════════════════════════════════════════════════════════════

ENGINE_SETTINGS = {
    # ── Match sensitivity ──────────────────────────────────────────
    # Max Levenshtein edit distance for BK-Tree fuzzy search.
    # 2 → handles up to 2 wrong characters (recommended)
    # 3 → allows more misreads but slightly slower
    "max_edit_distance":   2,

    # Max visual-confusion substitutions to try (0↔O, 1↔I, 5↔S …)
    # 2 is almost always sufficient
    "max_substitutions":   2,

    # Upper bound on confusion variants generated per query
    # Higher = more thorough but tiny bit slower
    "max_variants":        300,

    # ── Acceptance thresholds ──────────────────────────────────────
    # Minimum confidence % to auto-accept a match (0–100).
    # Below this → returned as candidate but NOT auto-confirmed.
    "acceptance_threshold": 50.0,

    # Minimum missing chars (from OCR) to classify result as PARTIAL
    # vs WRONG. PARTIAL means "OCR got most of it, we filled the rest."
    "partial_threshold":    3,

    # ── Confidence score weights ────────────────────────────────────
    # Tune these only if your match confidence feels off.
    "weights": {
        "base":              40,   # base score for any candidate found
        "iso_bonus":         30,   # bonus if ISO 6346 check digit is valid
        "dist_bonus":        30,   # bonus when edit distance is 0
        "confusion_penalty":  5,   # penalty per confusion substitution used
        "max_dist":           2,   # normaliser for dist_bonus calculation
    },
}

# ═══════════════════════════════════════════════════════════════════
#  5.  APP / CAMERA SETTINGS
# ═══════════════════════════════════════════════════════════════════

CAMERA_ID  = "CAM_SPREADER_01"    # ← identifier logged with each match
APP_TITLE  = "Kalmar Container Intelligence"
LOG_LEVEL  = "INFO"               # DEBUG | INFO | WARNING | ERROR
