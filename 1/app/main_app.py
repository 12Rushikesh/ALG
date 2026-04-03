"""
app/main_app.py  —  Kalmar Container Damage Detection + Self-Healing OCR
=========================================================================
Streamlit UI integrating:
  • YOLO container damage detection
  • Self-healing OCR container number matching
  • MySQL / SQLite inventory lookup
  • Real-time audit logging
"""

import os
import sys
import time
import json
import logging
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime
from typing import Optional, Dict, Any

# ── path setup ──────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "core"))
sys.path.insert(0, os.path.join(ROOT, "database"))

from core.self_heal_container import SelfHealContainer
from database.db_connector import InventoryDB

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kalmar.app")

# ═══════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Kalmar Container Intelligence",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 20px 30px;
        border-radius: 12px;
        margin-bottom: 20px;
        text-align: center;
    }
    .main-header h1 { color: #e94560; font-size: 2.2rem; margin: 0; }
    .main-header p  { color: #a8b2d8; margin: 6px 0 0; font-size: 1rem; }

    .metric-card {
        background: #1e2a3a;
        border: 1px solid #2d3f5a;
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
    }
    .metric-card .val { font-size: 2rem; font-weight: 700; color: #4fc3f7; }
    .metric-card .lbl { font-size: 0.8rem; color: #78909c; margin-top: 4px; }

    .match-success {
        background: linear-gradient(135deg, #0d3b26, #1a5c3a);
        border: 1px solid #2ecc71;
        border-radius: 10px;
        padding: 16px 22px;
        margin: 10px 0;
    }
    .match-fail {
        background: linear-gradient(135deg, #3b0d0d, #5c1a1a);
        border: 1px solid #e74c3c;
        border-radius: 10px;
        padding: 16px 22px;
        margin: 10px 0;
    }
    .match-warn {
        background: linear-gradient(135deg, #3b2e0d, #5c4a1a);
        border: 1px solid #f39c12;
        border-radius: 10px;
        padding: 16px 22px;
        margin: 10px 0;
    }
    .conf-bar-wrap { background: #1e2a3a; border-radius: 6px; height: 16px; overflow: hidden; }
    .conf-bar { height: 100%; border-radius: 6px; transition: width 0.4s ease; }

    .step-pill {
        display: inline-block;
        background: #0f3460;
        color: #4fc3f7;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 3px;
    }
    .tag { display:inline-block; background:#162744; color:#90caf9;
           border-radius:5px; padding:2px 10px; font-size:0.78rem; margin:2px; }
    stButton > button { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# SESSION STATE INIT
# ═══════════════════════════════════════════════════════════════════════════

def init_session():
    if "db" not in st.session_state:
        st.session_state.db = None
    if "engine" not in st.session_state:
        st.session_state.engine = None
    if "match_history" not in st.session_state:
        st.session_state.match_history = []
    if "db_mode" not in st.session_state:
        st.session_state.db_mode = "demo"
    if "inventory_loaded" not in st.session_state:
        st.session_state.inventory_loaded = False
    if "total_processed" not in st.session_state:
        st.session_state.total_processed = 0
    if "total_matched" not in st.session_state:
        st.session_state.total_matched = 0

init_session()


# ═══════════════════════════════════════════════════════════════════════════
# CACHED LOADERS
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_resource
def load_yolo_model(model_path: str):
    """Load YOLO model (cached across reruns)."""
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        logger.info("YOLO model loaded: %s", model_path)
        return model, None
    except Exception as e:
        logger.warning("YOLO load failed: %s", e)
        return None, str(e)


@st.cache_resource
def init_inventory_engine(mode: str, mysql_config: Optional[Dict], branch: str, company: str):
    """Initialize DB + self-heal engine (cached)."""
    db = InventoryDB(mode=mode, mysql_config=mysql_config, branch_id=branch, company_id=company)
    engine = SelfHealContainer(
        max_edit_distance=2,
        max_substitutions=2,
        acceptance_threshold=75.0,
    )
    containers = db.get_containers()
    engine.load_inventory(containers)
    return db, engine


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Settings")

    # ── YOLO Model ──────────────────────────────────────────────────────
    st.markdown("### 🤖 YOLO Model")
    model_path = st.text_input(
        "Model path (.pt)",
        value=r"D:\Rushikesh\project\conkalmarYOLO26\kalmarfrontcam26.pt",
        help="Full path to your trained YOLO .pt file"
    )
    confidence_thresh = st.slider("Confidence Threshold", 0.10, 1.0, 0.35, 0.05)
    iou_thresh = st.slider("IoU Threshold", 0.30, 0.90, 0.60, 0.05)
    img_size = st.selectbox("Inference Image Size", [640, 800, 1024, 1280], index=2)

    st.divider()

    # ── Database ─────────────────────────────────────────────────────────
    st.markdown("### 🗄️ Inventory Database")
    db_mode = st.radio("Mode", ["🧪 Demo (SQLite)", "🏭 Production (MySQL)"],
                       help="Demo uses built-in test data. Production connects to your MySQL.")

    use_mysql = "MySQL" in db_mode
    mysql_cfg = {}

    if use_mysql:
        st.markdown("**MySQL Connection**")
        mysql_cfg["host"]     = st.text_input("Host", "localhost")
        mysql_cfg["port"]     = st.number_input("Port", 3306, 65535, 3306)
        mysql_cfg["database"] = st.text_input("Database", "aigatein")
        mysql_cfg["user"]     = st.text_input("Username", "root")
        mysql_cfg["password"] = st.text_input("Password", type="password")

    branch_id  = st.text_input("Branch ID",  "BRANCH01")
    company_id = st.text_input("Company ID", "COMP01")

    if st.button("🔌 Connect & Load Inventory", use_container_width=True):
        with st.spinner("Connecting to database..."):
            try:
                mode_key = "mysql" if use_mysql else "demo"
                # Clear cache to force reload
                init_inventory_engine.clear()
                db, engine = init_inventory_engine(mode_key, mysql_cfg if use_mysql else None,
                                                    branch_id, company_id)
                st.session_state.db = db
                st.session_state.engine = engine
                st.session_state.inventory_loaded = True
                cnt = engine.inventory_size()
                st.success(f"✅ {cnt} containers loaded!")
            except Exception as e:
                st.error(f"Connection failed: {e}")

    st.divider()

    # ── OCR Settings ─────────────────────────────────────────────────────
    st.markdown("### 🔍 OCR Matching")
    manual_ocr = st.text_input("Manual OCR Input (override YOLO)",
                               placeholder="e.g. MSCU123456 or MS8U1234567",
                               help="Type a container number to test matching directly")
    accept_thresh = st.slider("Match Acceptance Threshold", 50, 100, 75,
                              help="Minimum confidence % to accept a match")

    st.divider()
    st.markdown("### ℹ️ About")
    st.caption("Kalmar Container Intelligence v1.0\nYOLO + Self-Healing OCR Engine\n© 2025")


# ═══════════════════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="main-header">
  <h1>🚢 Kalmar Container Intelligence</h1>
  <p>YOLO Damage Detection  •  Self-Healing OCR  •  Real-time Inventory Matching</p>
</div>
""", unsafe_allow_html=True)

# ── Auto-load engine on first visit ──────────────────────────────────────────
if st.session_state.engine is None:
    try:
        db, engine = init_inventory_engine("demo", None, branch_id, company_id)
        st.session_state.db = db
        st.session_state.engine = engine
        st.session_state.inventory_loaded = True
    except Exception as e:
        st.warning(f"Auto-init failed: {e}")

# ── Top metrics row ──────────────────────────────────────────────────────────
inv_count = st.session_state.engine.inventory_size() if st.session_state.engine else 0
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f'<div class="metric-card"><div class="val">{inv_count}</div><div class="lbl">Active Containers</div></div>', unsafe_allow_html=True)
with m2:
    st.markdown(f'<div class="metric-card"><div class="val">{st.session_state.total_processed}</div><div class="lbl">Images Processed</div></div>', unsafe_allow_html=True)
with m3:
    hit_rate = (st.session_state.total_matched / max(st.session_state.total_processed, 1) * 100)
    st.markdown(f'<div class="metric-card"><div class="val">{hit_rate:.0f}%</div><div class="lbl">Match Rate</div></div>', unsafe_allow_html=True)
with m4:
    db_status = "🟢 Connected" if st.session_state.inventory_loaded else "🔴 Disconnected"
    st.markdown(f'<div class="metric-card"><div class="val" style="font-size:1.2rem">{db_status}</div><div class="lbl">Database</div></div>', unsafe_allow_html=True)

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════
# MAIN TABS
# ═══════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs(["📸 Detection", "🔍 OCR Matcher", "📊 Audit Log", "📚 How It Works"])


# ───────────────────────────────────────────────────────────────────────────
# TAB 1 — IMAGE DETECTION
# ───────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("### Upload Container Image")
    uploaded_file = st.file_uploader(
        "Drop an image from the Kalmar spreader camera",
        type=["jpg", "jpeg", "png"],
        help="JPEG or PNG image from the reach-stacker camera"
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        image_np = np.array(image)

        col_orig, col_det = st.columns(2)
        with col_orig:
            st.subheader("📷 Original")
            st.image(image, use_column_width=True)

        # Load YOLO model
        yolo_model, yolo_err = load_yolo_model(model_path)

        if yolo_model is None:
            with col_det:
                st.subheader("⚠️ YOLO Not Available")
                st.image(image, use_column_width=True)
                st.warning(f"YOLO model could not load: `{yolo_err}`\n\nUse the **OCR Matcher** tab to test container matching manually.")
            detected_classes = []
            annotated_img = image_np
        else:
            with st.spinner("Running YOLO inference..."):
                t_inf = time.perf_counter()
                results = yolo_model.predict(
                    source=image_np,
                    imgsz=img_size,
                    conf=confidence_thresh,
                    iou=iou_thresh,
                    max_det=50,
                    save=False,
                    verbose=False,
                )
                inf_time_ms = (time.perf_counter() - t_inf) * 1000
                annotated_img = results[0].plot()
                boxes = results[0].boxes
                detected_classes = []
                if boxes is not None and len(boxes) > 0:
                    for i in range(len(boxes)):
                        cls_id = int(boxes.cls[i])
                        conf_score = float(boxes.conf[i])
                        class_name = yolo_model.names[cls_id]
                        detected_classes.append({"class": class_name, "conf": conf_score})

            with col_det:
                st.subheader("🔎 Detected Regions")
                st.image(annotated_img, use_column_width=True)

            # Detection results
            st.markdown(f"**Inference time:** `{inf_time_ms:.1f} ms`")
            if detected_classes:
                st.markdown("**Detected damage / regions:**")
                for det in detected_classes:
                    bar_color = "#e74c3c" if det["conf"] > 0.7 else "#f39c12"
                    pct = int(det["conf"] * 100)
                    st.markdown(f"""
                    <div style="margin:6px 0;">
                      <span class="tag">{det['class']}</span>
                      <span style="color:#a0aec0; font-size:0.8rem;"> {pct}% confidence</span>
                      <div class="conf-bar-wrap" style="margin-top:4px;">
                        <div class="conf-bar" style="width:{pct}%; background:{bar_color};"></div>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No damage regions detected. Try lowering the confidence threshold.")

        # ── Container Number Matching ──────────────────────────────────────
        st.markdown("---")
        st.markdown("### 🔍 Container Number Matching")

        ocr_input = manual_ocr.strip() if manual_ocr.strip() else ""

        if not ocr_input:
            st.info("💡 Enter a container number in the sidebar **Manual OCR Input** field to test matching, or integrate your OCR reader output here.")
            ocr_input_demo = st.text_input("Quick OCR test input:", placeholder="e.g. MS8U1234567 (confusion error)")
            ocr_input = ocr_input_demo.strip()

        if ocr_input and st.session_state.engine:
            _run_match_and_display(ocr_input, accept_thresh)
            st.session_state.total_processed += 1


# ───────────────────────────────────────────────────────────────────────────
# HELPER — run match + render result (used by both tabs)
# ───────────────────────────────────────────────────────────────────────────
def _run_match_and_display(ocr_input: str, threshold: int):
    """Run self-heal match and render result cards."""
    engine: SelfHealContainer = st.session_state.engine
    db: InventoryDB = st.session_state.db

    if engine is None:
        st.error("Engine not loaded. Connect to database first.")
        return

    # Update threshold
    engine.acceptance_threshold = float(threshold)

    with st.spinner(f"Matching `{ocr_input}`..."):
        result = engine.match(ocr_input)

    if db:
        db.log_match(result)

    best = result["best_match"]
    conf = result["confidence"]
    reason = result["reason"]
    dist  = result["edit_distance"]
    lat   = result["_latency_ms"]
    iso   = result["iso_valid"]
    candidates = result["candidates"]

    if best:
        st.session_state.total_matched += 1
        st.markdown(f"""
        <div class="match-success">
          <h3 style="color:#2ecc71; margin:0;">✅ MATCH FOUND</h3>
          <p style="font-size:1.8rem; font-weight:800; color:#fff; margin:8px 0;">
            {best}
          </p>
          <div style="display:flex; gap:16px; flex-wrap:wrap; font-size:0.85rem; color:#a8e6cf;">
            <span>🎯 Confidence: <strong>{conf:.1f}%</strong></span>
            <span>📏 Edit Distance: <strong>{dist}</strong></span>
            <span>⚡ Latency: <strong>{lat:.1f} ms</strong></span>
            <span>🔖 Method: <strong>{reason.replace('_',' ').title()}</strong></span>
            <span>{'✅ ISO Valid' if iso else '⚠️ ISO Check'}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)
    elif conf > 0:
        st.markdown(f"""
        <div class="match-warn">
          <h3 style="color:#f39c12; margin:0;">⚠️ LOW CONFIDENCE — Manual Review Required</h3>
          <p style="color:#ffeaa7; margin:6px 0;">Best candidate: <strong>{candidates[0]['container_no'] if candidates else 'None'}</strong>
            &nbsp;|&nbsp; Confidence: <strong>{conf:.1f}%</strong> (below {threshold}% threshold)</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="match-fail">
          <h3 style="color:#e74c3c; margin:0;">❌ NO MATCH FOUND</h3>
          <p style="color:#fab1a0; margin:6px 0;">OCR: <code>{ocr_input}</code>
            &nbsp;|&nbsp; Latency: <strong>{lat:.1f} ms</strong></p>
        </div>
        """, unsafe_allow_html=True)

    # Candidates table
    if candidates:
        st.markdown("**Top Candidates:**")
        cols = st.columns([3, 2, 2, 2, 3])
        cols[0].markdown("**Container**")
        cols[1].markdown("**Confidence**")
        cols[2].markdown("**Distance**")
        cols[3].markdown("**ISO Valid**")
        cols[4].markdown("**Method**")
        for c in candidates[:5]:
            c0, c1, c2, c3, c4 = st.columns([3, 2, 2, 2, 3])
            c0.code(c["container_no"])
            bar_col = "#2ecc71" if c["confidence"] >= threshold else "#f39c12"
            c1.markdown(f'<div class="conf-bar-wrap" style="margin-top:6px;"><div class="conf-bar" style="width:{c["confidence"]}%;background:{bar_col};"></div></div><small>{c["confidence"]:.1f}%</small>', unsafe_allow_html=True)
            c2.markdown(f"`{c['edit_distance']}`")
            c3.markdown("✅" if c["iso_valid"] else "❌")
            c4.markdown(f'<span class="step-pill">{c["reason"].replace("_"," ")}</span>', unsafe_allow_html=True)

    st.session_state.match_history.append({
        "time": datetime.now().strftime("%H:%M:%S"),
        "ocr": ocr_input,
        "match": best or "—",
        "conf": f"{conf:.1f}%",
        "lat": f"{lat:.1f}ms",
        "reason": reason,
    })


# ───────────────────────────────────────────────────────────────────────────
# TAB 2 — STANDALONE OCR MATCHER
# ───────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("### 🔍 Self-Healing OCR Container Matcher")
    st.markdown("""
    Test the self-healing algorithm directly. Enter a noisy or partial container number
    to see how the engine matches it against the live inventory.
    """)

    ocr_col, btn_col = st.columns([4, 1])
    with ocr_col:
        test_ocr = st.text_input("Enter OCR string:", placeholder="e.g. MS8U1234567 | MSCU12345 | 0HCU1234567",
                                 label_visibility="collapsed")
    with btn_col:
        run_btn = st.button("🔍 Match", use_container_width=True)

    # Quick test buttons
    st.markdown("**Quick test examples:**")
    qcols = st.columns(6)
    test_cases = [
        ("Exact", "MSCU1234567"),
        ("8→B confusion", "MS8U1234567"),
        ("0→O confusion", "0HCU1234568"),
        ("Missing char", "MSCU123456"),
        ("Two errors", "MSCU1B34567"),
        ("Unknown", "ZZZZ9999999"),
    ]
    for i, (label, val) in enumerate(test_cases):
        if qcols[i].button(label, use_container_width=True):
            test_ocr = val

    if (run_btn or test_ocr) and st.session_state.engine:
        ocr_val = test_ocr.strip()
        if ocr_val:
            st.markdown("---")
            _run_match_and_display(ocr_val, accept_thresh)

    elif not st.session_state.engine:
        st.warning("Connect to database first using the sidebar.")

    # ── Add to inventory (demo only) ──────────────────────────────────────
    if st.session_state.db and st.session_state.db.mode == "demo":
        st.markdown("---")
        st.markdown("### ➕ Add Container to Demo Inventory")
        add_col1, add_col2 = st.columns([4, 1])
        with add_col1:
            new_cn = st.text_input("Container number (11 chars, ISO valid):",
                                   placeholder="e.g. MSCU9999995", label_visibility="collapsed")
        with add_col2:
            if st.button("Add", use_container_width=True):
                if new_cn and len(new_cn.strip()) == 11:
                    ok = st.session_state.db.add_demo_container(new_cn.strip().upper())
                    if ok:
                        containers = st.session_state.db.get_containers()
                        st.session_state.engine.load_inventory(containers)
                        st.success(f"Added {new_cn.upper()} to inventory!")
                        st.rerun()
                    else:
                        st.error("Failed to add container.")
                else:
                    st.warning("Container number must be exactly 11 characters.")


# ───────────────────────────────────────────────────────────────────────────
# TAB 3 — AUDIT LOG
# ───────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("### 📊 OCR Match Audit Log")
    col_refresh, col_dl = st.columns([1, 5])
    with col_refresh:
        if st.button("🔄 Refresh"):
            st.rerun()

    # Session history
    if st.session_state.match_history:
        st.markdown("**Session History (this run):**")
        import pandas as pd
        df = pd.DataFrame(st.session_state.match_history)
        st.dataframe(df, use_container_width=True)

    st.markdown("---")

    # DB audit log
    if st.session_state.db:
        st.markdown("**Database Audit Log (last 50):**")
        log_rows = st.session_state.db.get_audit_log(50)
        if log_rows:
            import pandas as pd
            df_log = pd.DataFrame(log_rows)
            # Color code
            def row_color(row):
                if row.get("best_match"):
                    return ["background-color: #0d3b26"] * len(row)
                return ["background-color: #3b0d0d"] * len(row)
            st.dataframe(df_log, use_container_width=True)
        else:
            st.info("No audit log entries yet. Run some matches first.")

    # Inventory viewer
    if st.session_state.engine and st.session_state.db:
        st.markdown("---")
        st.markdown("### 📦 Current Inventory")
        containers = st.session_state.db.get_containers()
        stats = st.session_state.db.inventory_stats()
        s1, s2, s3 = st.columns(3)
        s1.metric("Total Containers", stats["total"])
        s2.metric("Mode", stats["mode"].upper())
        s3.metric("Last Refreshed", stats["last_loaded"][:19] if stats["last_loaded"] else "—")

        search_inv = st.text_input("Search inventory:", placeholder="MSCU...")
        display_list = [c for c in containers if search_inv.upper() in c] if search_inv else containers
        st.markdown(f"Showing **{len(display_list)}** of **{len(containers)}** containers")
        # Show in grid
        chunk = [display_list[i:i+6] for i in range(0, min(len(display_list), 60), 6)]
        for row in chunk:
            rc = st.columns(len(row))
            for col, cn in zip(rc, row):
                col.code(cn)


# ───────────────────────────────────────────────────────────────────────────
# TAB 4 — HOW IT WORKS
# ───────────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown("### 📚 How the Self-Healing Algorithm Works")
    st.markdown("""
    ```
    ┌─────────────────────────────────────────────────────────┐
    │               KALMAR OCR PIPELINE                        │
    │                                                          │
    │  Camera → YOLO → OCR String (e.g. "MS8U123456")         │
    │                       │                                  │
    │            ┌──────────▼──────────┐                      │
    │            │   1. PREPROCESS     │  uppercase, strip,    │
    │            │                     │  Unicode fix          │
    │            └──────────┬──────────┘                      │
    │                       │                                  │
    │            ┌──────────▼──────────┐                      │
    │            │  2. EXACT LOOKUP    │  → 100% confidence   │
    │            └──────────┬──────────┘                      │
    │                       │                                  │
    │            ┌──────────▼──────────┐                      │
    │            │  3. CONFUSION MAP   │  8↔B 0↔O 5↔S 1↔I   │
    │            │     VARIANTS        │  max 200 combos       │
    │            └──────────┬──────────┘                      │
    │                       │                                  │
    │            ┌──────────▼──────────┐                      │
    │            │  4. WILDCARD        │  missing char ?       │
    │            │     HANDLER         │  positional filter    │
    │            └──────────┬──────────┘                      │
    │                       │                                  │
    │            ┌──────────▼──────────┐                      │
    │            │  5. BK-TREE         │  Levenshtein ≤ 2     │
    │            │     FUZZY SEARCH    │  sub-linear O(logN)   │
    │            └──────────┬──────────┘                      │
    │                       │                                  │
    │            ┌──────────▼──────────┐                      │
    │            │  6. CONFIDENCE      │  ISO +30pts           │
    │            │     SCORING         │  Distance +30pts      │
    │            └──────────┬──────────┘                      │
    │                       │                                  │
    │            ≥ threshold │           < threshold           │
    │            ┌──────────▼──┐    ┌──────────▼──────┐       │
    │            │  BEST MATCH │    │  MANUAL REVIEW  │       │
    │            └─────────────┘    └─────────────────┘       │
    └─────────────────────────────────────────────────────────┘
    ```
    """)

    st.markdown("""
    #### Confusion Map (OCR Character Errors)
    | Camera Sees | Could Be |
    |-------------|----------|
    | `8` | `B` |
    | `B` | `8` |
    | `0` | `O` |
    | `O` | `0` |
    | `5` | `S` |
    | `1` | `I`, `L` |
    | `2` | `Z` |
    | `6` | `G` |

    #### Confidence Formula
    ```
    score = 40 (base)
          + 30 (ISO 6346 valid)
          + 0–30 (edit distance bonus)
          - 5 × (confusion substitutions used)
    ```

    #### ISO 6346 Check Digit
    Each container number has a mathematically derived check digit.
    The algorithm validates this to eliminate false positives.

    #### Performance
    | Inventory Size | Median Latency | P95 Latency |
    |---------------|---------------|-------------|
    | 5,000 containers | ~18 ms | ~25 ms |
    | 20,000 containers | ~60 ms | ~75 ms |
    """)
