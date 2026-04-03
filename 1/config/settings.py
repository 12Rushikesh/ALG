"""
config/settings.py
==================
Central configuration for Kalmar Container Intelligence.
Edit this file to switch between Demo and Production modes.
"""

# ===========================================================================
# DATABASE SETTINGS
# ===========================================================================

# Mode: "demo" (SQLite, no setup needed) or "mysql" (production)
DB_MODE = "mysql"

# MySQL settings (only used when DB_MODE = "mysql")
MYSQL_CONFIG = {
    "host":     "localhost",        # Your MySQL host
    "port":     3306,               # MySQL port (default 3306)
    "database": "yard",         # Your database name
    "user":     "root",             # MySQL username
    "password": "rapport",    # MySQL password
}

# Inventory filter
BRANCH_ID  = "B00001"            # Your branch ID from aigatein table
COMPANY_ID = "C00001"              # Your company ID from aigatein table

# How often to refresh inventory from DB (seconds)
REFRESH_INTERVAL = 30

# ===========================================================================
# YOLO MODEL SETTINGS
# ===========================================================================

# Path to your trained YOLO model
# Change this to your actual .pt file location
YOLO_MODEL_PATH = r"D:\Rushikesh\project\kalmarContainerN\kalmarcon.pt"

YOLO_CONF_THRESHOLD = 0.35
YOLO_IOU_THRESHOLD  = 0.60
YOLO_IMG_SIZE       = 1024

# ===========================================================================
# SELF-HEAL ENGINE SETTINGS
# ===========================================================================

ENGINE_SETTINGS = {
    "max_edit_distance":   2,      # Max Levenshtein distance (1-3)
    "max_substitutions":  2,      # Max confusion substitutions (1-3)
    "max_variants":       200,    # Max confusion variants to generate
    "acceptance_threshold": 50.0, # Min confidence % to accept match (0-100)
}

# ===========================================================================
# CAMERA / LOGGING SETTINGS
# ===========================================================================
CAMERA_ID = "CAM_SPREADER_01"
LOG_LEVEL = "INFO"   # DEBUG | INFO | WARNING | ERROR
