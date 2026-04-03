"""
app/main_app.py  —  Kalmar Container Intelligence (AUTOMATIC MODE)
==================================================================
Streamlit UI — fully automatic:
  Upload / drop image → VLM reads container number → inventory match → verdict

No manual input needed.
"""

import os, sys, time, json, logging
import numpy as np
import streamlit as st
from PIL import Image
from datetime import datetime
from typing import Optional, Dict, Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from self_heal_container import SelfHealContainer
from core.vlm_ocr import VLMContainerReader
from core.auto_pipeline import (
    AutoContainerPipeline,
    STATUS_CORRECT, STATUS_WRONG, STATUS_PARTIAL, STATUS_UNKNOWN, PipelineResult
)
from database.db_connector import InventoryDB

logging.basicConfig(level=logging.INFO)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Kalmar Auto Container ID", page_icon="🚢",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""<style>
.stApp{background:#0d1117;color:#e6edf3}
.hero{background:linear-gradient(135deg,#0f3460,#162744);border:1px solid #1f4068;
      border-radius:14px;padding:24px 32px;margin-bottom:24px;text-align:center}
.hero h1{color:#58a6ff;font-size:2.3rem;margin:0}
.hero p{color:#8b949e;margin:6px 0 0}
.vc{background:linear-gradient(135deg,#0d3b26,#1a5c3a);border:2px solid #2ea043;
    border-radius:12px;padding:20px 26px;margin:12px 0}
.vw{background:linear-gradient(135deg,#3b0d0d,#5c1a1a);border:2px solid #f85149;
    border-radius:12px;padding:20px 26px;margin:12px 0}
.vp{background:linear-gradient(135deg,#2d2000,#4a3500);border:2px solid #d29922;
    border-radius:12px;padding:20px 26px;margin:12px 0}
.vu{background:#161b22;border:2px solid #6e7681;border-radius:12px;padding:20px 26px;margin:12px 0}
.bnum{font-size:2.6rem;font-weight:900;letter-spacing:4px;font-family:'Courier New',monospace}
.cok{color:#3fb950}.cerr{color:#f85149;text-decoration:line-through}
.mbox{background:#161b22;border:1px solid #21262d;border-radius:10px;
      padding:14px 18px;text-align:center}
.mbox .val{font-size:1.7rem;font-weight:700;color:#58a6ff}
.mbox .lbl{font-size:0.75rem;color:#6e7681;margin-top:3px}
.tag{display:inline-block;background:#21262d;color:#79c0ff;border-radius:5px;
     padding:2px 9px;font-size:0.78rem;margin:2px}
.chip-ok{background:#0d3b26;color:#3fb950;border-radius:5px;padding:2px 9px;font-size:0.8rem}
.chip-w{background:#3b2d00;color:#d29922;border-radius:5px;padding:2px 9px;font-size:0.8rem}
.chip-e{background:#3b0d0d;color:#f85149;border-radius:5px;padding:2px 9px;font-size:0.8rem}
</style>""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
def _init():
    for k, v in dict(db=None, engine=None, vlm=None,
                     db_ready=False, vlm_ready=False,
                     history=[], processed=0, matched=0, wrong=0, partial=0).items():
        if k not in st.session_state:
            st.session_state[k] = v
_init()


# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource
def _load_db(mode, host, port, dbname, user, pw, branch, company, refresh):
    db = InventoryDB(
        mode=mode,
        mysql_config={"host":host,"port":port,"database":dbname,"user":user,"password":pw} if mode=="mysql" else None,
        refresh_interval=refresh, branch_id=branch, company_id=company,
    )
    eng = SelfHealContainer(max_edit_distance=2, max_substitutions=2, acceptance_threshold=75.0)
    eng.load_inventory(db.get_containers())
    return db, eng

@st.cache_resource
def _load_vlm(model_path):
    r = VLMContainerReader(model_path=model_path)
    ok = r.load()
    return r, ok

@st.cache_resource
def _load_yolo(path):
    try:
        from ultralytics import YOLO
        return YOLO(path), None
    except Exception as e:
        return None, str(e)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    st.markdown("### 🤖 VLM — Qwen3-VL-2B")
    vlm_path = st.text_input("Model path", value=r"E:\ocr\models\qwen3_vl_2b")
    if st.button("Load VLM Model", use_container_width=True):
        _load_vlm.clear()
        with st.spinner("Loading Qwen3-VL… (may take 30-60s first time)"):
            vlm, ok = _load_vlm(vlm_path)
            st.session_state.vlm = vlm
            st.session_state.vlm_ready = ok
        st.success("✅ VLM loaded!") if ok else st.warning(f"VLM not loaded: {vlm._load_error}")

    st.divider()

    st.markdown("### 🔍 YOLO (damage detection, optional)")
    yolo_path = st.text_input("YOLO .pt path", r"D:\Rushikesh\project\kalmarContainerN\kalmarcon.pt")
    yolo_conf = st.slider("Confidence", 0.1, 1.0, 0.35, 0.05)
    yolo_iou  = st.slider("IoU", 0.3, 0.9, 0.60, 0.05)

    st.divider()

    st.markdown("### 🗄️ Inventory Database")
    db_mode = st.radio("Mode", ["🧪 Demo (SQLite)", "🏭 Production (MySQL)"])
    use_mysql = "MySQL" in db_mode
    host="localhost"; port_n=3306; db_name="aigatein"; user_="root"; pw_=""
    if use_mysql:
        host   = st.text_input("Host", "localhost")
        port_n = st.number_input("Port", 3306, 65535, 3306)
        db_name= st.text_input("Database", "aigatein")
        user_  = st.text_input("Username", "root")
        pw_    = st.text_input("Password", type="password")
    branch_id  = st.text_input("Branch ID", "BRANCH01")
    company_id = st.text_input("Company ID", "COMP01")
    refresh_s  = st.number_input("Refresh (s)", 10, 300, 30)

    if st.button("🔌 Connect Database", use_container_width=True):
        _load_db.clear()
        with st.spinner("Connecting…"):
            try:
                mode_key = "mysql" if use_mysql else "demo"
                db, engine = _load_db(mode_key, host, port_n, db_name, user_, pw_,
                                      branch_id, company_id, refresh_s)
                st.session_state.db = db
                st.session_state.engine = engine
                st.session_state.db_ready = True
                st.success(f"✅ {engine.inventory_size()} containers loaded!")
            except Exception as e:
                st.error(f"Failed: {e}")

    st.divider()
    st.markdown("### 🎯 Matching")
    accept_thresh = st.slider("Acceptance threshold %", 50, 100, 75)
    partial_min   = st.number_input("Partial: min missing chars", 1, 6, 3)

    st.divider()
    st.markdown("### 📡 Status")
    st.markdown(f"**DB:** {'🟢 Ready' if st.session_state.db_ready else '🔴 Not connected'}")
    st.markdown(f"**VLM:** {'🟢 Loaded' if st.session_state.vlm_ready else '🟡 Not loaded'}")
    if st.session_state.engine:
        st.markdown(f"**Inventory:** {st.session_state.engine.inventory_size()} containers")


# ── Auto-init ─────────────────────────────────────────────────────────────────
if not st.session_state.db_ready:
    try:
        db, engine = _load_db("demo","","",3306,"","",branch_id,company_id,30)
        st.session_state.db=db; st.session_state.engine=engine; st.session_state.db_ready=True
    except Exception:
        pass

if not st.session_state.vlm_ready and st.session_state.vlm is None:
    try:
        vlm, ok = _load_vlm(vlm_path)
        st.session_state.vlm=vlm; st.session_state.vlm_ready=ok
    except Exception:
        pass


# ── Get pipeline ──────────────────────────────────────────────────────────────
def get_pipeline():
    if not (st.session_state.engine and st.session_state.vlm):
        return None
        
    # Get YOLO model from cached loader
    yolo_model, _ = _load_yolo(yolo_path) if yolo_path else (None, None)
    
    return AutoContainerPipeline(
        vlm_reader=st.session_state.vlm,
        self_heal_engine=st.session_state.engine,
        yolo_model=yolo_model,
        acceptance_threshold=float(accept_thresh),
        partial_threshold=int(partial_min),
    )


# ── Verdict renderer ──────────────────────────────────────────────────────────
def render_verdict(result: PipelineResult):
    s = result.status
    cn  = result.correct_container or "—"
    ocr = result.ocr_normalized or result.ocr_raw

    css_map   = {STATUS_CORRECT:"vc", STATUS_WRONG:"vw", STATUS_PARTIAL:"vp", STATUS_UNKNOWN:"vu"}
    icon_map  = {STATUS_CORRECT:"✅", STATUS_WRONG:"❌", STATUS_PARTIAL:"⚠️", STATUS_UNKNOWN:"❓"}
    label_map = {
        STATUS_CORRECT: "CORRECT — Container found in inventory",
        STATUS_WRONG:   "WRONG OCR — Correct number identified below",
        STATUS_PARTIAL: f"PARTIAL READ — {result.missing_chars} char(s) missing, recovered from inventory",
        STATUS_UNKNOWN: "UNKNOWN — VLM could not read container number",
    }
    css   = css_map.get(s, "vu")
    icon  = icon_map.get(s, "❓")
    label = label_map.get(s, s)

    st.markdown(f'<div class="{css}">', unsafe_allow_html=True)
    st.markdown(f'<p style="color:#8b949e;margin:0;font-size:.85rem">{icon} {label}</p>', unsafe_allow_html=True)

    if s == STATUS_WRONG and ocr and ocr != cn and ocr != "UNKNOWN":
        st.markdown(f"""
        <p style="margin:10px 0 2px;color:#8b949e;font-size:.8rem">OCR read (wrong):</p>
        <div class="bnum cerr">{ocr}</div>
        <p style="margin:12px 0 2px;color:#8b949e;font-size:.8rem">✓ Correct container — use this:</p>
        <div class="bnum cok">{cn}</div>
        """, unsafe_allow_html=True)
    elif cn != "—":
        label_cn = "Container number:" if s == STATUS_CORRECT else "Correct container — use this:"
        st.markdown(f"""
        <p style="margin:10px 0 2px;color:#8b949e;font-size:.8rem">{label_cn}</p>
        <div class="bnum cok">{cn}</div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    d1,d2,d3,d4,d5 = st.columns(5)
    d1.metric("Confidence", f"{result.match_confidence:.0f}%")
    d2.metric("Edit Distance", result.edit_distance)
    d3.metric("Missing Chars", result.missing_chars)
    d4.metric("Total Time",  f"{result.total_latency_ms:.0f}ms")
    d5.metric("ISO Valid",   "✅" if result.iso_valid else "❌")

    method_map = {
        "exact_match":       ("🎯 Exact Match",     "chip-ok"),
        "confusion_variant": ("🔀 Confusion Fixed",  "chip-w"),
        "wildcard_match":    ("🔍 Wildcard Recovery","chip-w"),
        "fuzzy_bktree":      ("〰️ Fuzzy Match",     "chip-w"),
        "no_match":          ("❌ No Match",         "chip-e"),
    }
    lbl, cls = method_map.get(result.match_reason, (result.match_reason, "tag"))
    st.markdown(
        f'<span class="{cls}">{lbl}</span>'
        f'&nbsp;&nbsp;<span style="color:#6e7681;font-size:.8rem">'
        f'VLM: {result.vlm_latency_ms:.0f}ms | Match: {result.match_latency_ms:.0f}ms</span>',
        unsafe_allow_html=True
    )

    if result.candidates:
        with st.expander("🔎 All candidates", expanded=False):
            c0,c1,c2,c3,c4 = st.columns([3,2,2,2,3])
            for h,l in zip([c0,c1,c2,c3,c4],["Container","Confidence","Distance","ISO","Method"]):
                h.markdown(f"**{l}**")
            for c in result.candidates[:6]:
                x0,x1,x2,x3,x4 = st.columns([3,2,2,2,3])
                star = " ★" if c["container_no"] == result.correct_container else ""
                x0.code(c["container_no"] + star)
                x1.markdown(f'`{c["confidence"]:.1f}%`')
                x2.markdown(f'`{c["edit_distance"]}`')
                x3.markdown("✅" if c["iso_valid"] else "❌")
                x4.markdown(f'<span class="tag">{c["reason"].replace("_"," ")}</span>', unsafe_allow_html=True)


def _track_and_log(result: PipelineResult, cam="AUTO"):
    st.session_state.processed += 1
    if result.status == STATUS_CORRECT:  st.session_state.matched += 1
    elif result.status == STATUS_PARTIAL: st.session_state.partial += 1
    else:                                 st.session_state.wrong   += 1
    st.session_state.history.append({
        "time": datetime.now().strftime("%H:%M:%S"),
        "ocr_read":  result.ocr_raw,
        "corrected": result.correct_container or "—",
        "status":    result.status,
        "conf":      f"{result.match_confidence:.0f}%",
        "latency":   f"{result.total_latency_ms:.0f}ms",
    })
    if st.session_state.db:
        st.session_state.db.log_match({
            "ocr_raw": result.ocr_raw, "ocr_normalized": result.ocr_normalized,
            "best_match": result.correct_container, "confidence": result.match_confidence,
            "edit_distance": result.edit_distance, "iso_valid": result.iso_valid,
            "reason": result.match_reason, "_latency_ms": result.total_latency_ms,
            "candidates": result.candidates,
        }, camera_id=cam)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""<div class="hero">
  <h1>🚢 Kalmar Auto Container Intelligence</h1>
  <p>Qwen3-VL-2B OCR  •  Self-Healing Match  •  Live Inventory  •  Fully Automatic</p>
</div>""", unsafe_allow_html=True)

inv_n = st.session_state.engine.inventory_size() if st.session_state.engine else 0
m1,m2,m3,m4,m5 = st.columns(5)
def _mc(v,l): return f'<div class="mbox"><div class="val">{v}</div><div class="lbl">{l}</div></div>'
m1.markdown(_mc(inv_n, "Inventory"),       unsafe_allow_html=True)
m2.markdown(_mc(st.session_state.processed, "Processed"),   unsafe_allow_html=True)
m3.markdown(_mc(st.session_state.matched,   "✅ Correct"),  unsafe_allow_html=True)
m4.markdown(_mc(st.session_state.wrong,     "❌ Fixed"),    unsafe_allow_html=True)
m5.markdown(_mc(st.session_state.partial,   "⚠️ Partial"), unsafe_allow_html=True)
st.markdown("---")


# ── Tabs ──────────────────────────────────────────────────────────────────────
t1, t2, t5, t3, t4 = st.tabs(["📸 Auto Detection", "📂 Batch", "⌨️ Manual Entry", "📊 Audit Log", "📚 How It Works"])


# ═══ TAB 1 — AUTO ════════════════════════════════════════════════════════════
with t1:
    st.markdown("### 📸 Automatic Container Identification")
    st.markdown(
        "Upload image → **Qwen3-VL reads container number automatically** "
        "→ matched against inventory → **CORRECT / WRONG / PARTIAL**"
    )

    uploaded = st.file_uploader("Drop container image", type=["jpg","jpeg","png"],
                                label_visibility="collapsed")

    if uploaded:
        image    = Image.open(uploaded).convert("RGB")
        image_np = np.array(image)

        col_img, col_res = st.columns([1,1])

        with col_img:
            st.subheader("📷 Image")
            yolo_model, yolo_err = _load_yolo(yolo_path)
            if yolo_model:
                with st.spinner("YOLO damage detection…"):
                    yr = yolo_model.predict(image_np, imgsz=1024, conf=yolo_conf,
                                            iou=yolo_iou, max_det=50, save=False, verbose=False)
                    st.image(yr[0].plot(), use_column_width=True)
                    boxes = yr[0].boxes
                    if boxes is not None and len(boxes) > 0:
                        dmg = [f"`{yolo_model.names[int(boxes.cls[i])]}` ({float(boxes.conf[i]):.0%})"
                               for i in range(len(boxes))]
                        st.markdown("**Damage detected:** " + "  ".join(dmg))
                    else:
                        st.info("No damage regions detected.")
            else:
                st.image(image, use_container_width=True)

        with col_res:
            st.subheader("🔍 Auto Container ID Result")

            if not st.session_state.vlm_ready:
                st.warning(
                    "⚠️ **VLM not loaded.**\n\n"
                    "Click **Load VLM Model** in the sidebar to enable automatic OCR.\n\n"
                    "Until then, use the manual OCR test below:"
                )
                manual_ocr = st.text_input("Manual OCR test:", placeholder="e.g. MS8U5678900")
                if manual_ocr and st.session_state.engine:
                    eng = st.session_state.engine
                    eng.acceptance_threshold = float(accept_thresh)
                    mr = eng.match(manual_ocr.strip())
                    ocr_n = mr["ocr_normalized"]; best = mr["best_match"]
                    miss  = ocr_n.count('?')
                    if best is None:
                        stat = STATUS_WRONG
                    elif mr["reason"] == "exact_match":
                        stat = STATUS_CORRECT
                    elif miss >= int(partial_min):
                        stat = STATUS_PARTIAL
                    elif mr["edit_distance"] > 0:
                        stat = STATUS_WRONG
                    else:
                        stat = STATUS_CORRECT

                    fake = PipelineResult(
                        status=stat, correct_container=best,
                        message="", ocr_raw=manual_ocr, ocr_normalized=ocr_n,
                        missing_chars=miss, match_confidence=mr["confidence"],
                        edit_distance=mr["edit_distance"], iso_valid=mr["iso_valid"],
                        match_reason=mr["reason"], vlm_latency_ms=0.0,
                        match_latency_ms=mr["_latency_ms"], total_latency_ms=mr["_latency_ms"],
                        candidates=mr["candidates"],
                    )
                    render_verdict(fake)
                    _track_and_log(fake, "MANUAL_TEST")
            else:
                pipeline = get_pipeline()
                if pipeline is None:
                    st.error("Pipeline not ready. Connect DB and load VLM.")
                else:
                    with st.spinner("🤖 Qwen3-VL reading container number…"):
                        result = pipeline.process(image, camera_id="CAM_AUTO")
                    render_verdict(result)
                    _track_and_log(result, "CAM_AUTO")


# ═══ TAB 2 — BATCH ═══════════════════════════════════════════════════════════
with t2:
    st.markdown("### 📂 Batch Processing")
    batch_files = st.file_uploader("Upload multiple images", type=["jpg","jpeg","png"],
                                   accept_multiple_files=True, label_visibility="collapsed")

    if batch_files and st.button("▶️ Run Batch"):
        pipeline = get_pipeline()
        if pipeline is None:
            st.error("Load VLM and connect DB first.")
        else:
            rows = []; prog = st.progress(0, "Processing…")
            for i, f in enumerate(batch_files):
                img = Image.open(f).convert("RGB")
                res = pipeline.process(img, camera_id=f"BATCH_{i:03d}")
                rows.append({
                    "File": f.name,
                    "OCR Read": res.ocr_normalized,
                    "Correct Container": res.correct_container or "—",
                    "Status": res.status,
                    "Confidence": f"{res.match_confidence:.0f}%",
                    "Missing Chars": res.missing_chars,
                    "Latency ms": f"{res.total_latency_ms:.0f}",
                })
                _track_and_log(res, f"BATCH_{i:03d}")
                prog.progress((i+1)/len(batch_files))
            prog.empty()
            import pandas as pd
            df = pd.DataFrame(rows)
            b1,b2,b3,b4 = st.columns(4)
            b1.metric("✅ Correct",  (df["Status"]==STATUS_CORRECT).sum())
            b2.metric("❌ Wrong",    (df["Status"]==STATUS_WRONG).sum())
            b3.metric("⚠️ Partial", (df["Status"]==STATUS_PARTIAL).sum())
            b4.metric("❓ Unknown", (df["Status"]==STATUS_UNKNOWN).sum())
            st.dataframe(df, use_container_width=True)
            st.download_button("⬇️ Download CSV", df.to_csv(index=False),
                               "batch_results.csv", "text/csv")


# ═══ TAB 5 — MANUAL ENTRY ════════════════════════════════════════════════════
with t5:
    st.markdown("### ⌨️ Manual Container Check")
    st.markdown("Type a container number manually to check if it exists in the inventory and see how the matching engine handles it.")

    manual_entry = st.text_input("Enter Container Number:", placeholder="e.g. MS8U5678900", key="manual_entry_input")
    
    if manual_entry:
        if st.session_state.engine:
            with st.spinner("🔍 Checking inventory..."):
                eng = st.session_state.engine
                eng.acceptance_threshold = float(accept_thresh)
                mr = eng.match(manual_entry.strip().upper())
                
                ocr_n = mr["ocr_normalized"]
                best = mr["best_match"]
                miss = ocr_n.count('?')
                
                # Determine status
                if best is None:
                    stat = STATUS_WRONG
                elif mr["reason"] == "exact_match":
                    stat = STATUS_CORRECT
                elif miss >= int(partial_min):
                    stat = STATUS_PARTIAL
                elif mr["edit_distance"] > 0:
                    stat = STATUS_WRONG
                else:
                    stat = STATUS_CORRECT

                fake_res = PipelineResult(
                    status=stat, 
                    correct_container=best,
                    message="", 
                    ocr_raw=manual_entry.upper(), 
                    ocr_normalized=ocr_n,
                    missing_chars=miss, 
                    match_confidence=mr["confidence"],
                    edit_distance=mr["edit_distance"], 
                    iso_valid=mr["iso_valid"],
                    match_reason=mr["reason"], 
                    vlm_latency_ms=0.0,
                    match_latency_ms=mr["_latency_ms"], 
                    total_latency_ms=mr["_latency_ms"],
                    candidates=mr["candidates"],
                )
                
                render_verdict(fake_res)
                
                if st.button("💾 Log as Manual Entry"):
                    _track_and_log(fake_res, "MANUAL_ENTRY")
                    st.success(f"Log updated for {manual_entry}")
        else:
            st.error("Database mismatch engine not ready. Connect to inventory first.")

# ═══ TAB 3 — AUDIT ═══════════════════════════════════════════════════════════
with t3:
    st.markdown("### 📊 Audit Log")
    if st.button("🔄 Refresh"): st.rerun()

    if st.session_state.history:
        import pandas as pd
        st.markdown("**Session:**")
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True)

    if st.session_state.db:
        st.markdown("---\n**Database log (last 50):**")
        rows = st.session_state.db.get_audit_log(50)
        if rows:
            import pandas as pd
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info("No entries yet.")

        st.markdown("---\n### 📦 Inventory")
        containers = st.session_state.db.get_containers()
        stats = st.session_state.db.inventory_stats()
        s1,s2,s3 = st.columns(3)
        s1.metric("Total", stats["total"])
        s2.metric("Mode",  stats["mode"].upper())
        s3.metric("Refreshed", (stats["last_loaded"] or "")[:19])
        q = st.text_input("Filter:", placeholder="Type to search…")
        lst = [c for c in containers if q.upper() in c] if q else containers
        st.caption(f"Showing {len(lst)} of {len(containers)}")
        for row in [lst[i:i+6] for i in range(0, min(len(lst),60), 6)]:
            cols = st.columns(len(row))
            for col, cn in zip(cols, row): col.code(cn)


# ═══ TAB 4 — HELP ════════════════════════════════════════════════════════════
with t4:
    st.markdown("""
### 📚 How It Works

```
Image → Qwen3-VL-2B → "MS8U123456?"
                             │
                    ┌────────▼────────┐
                    │  SELF-HEAL      │
                    │  1. Preprocess  │
                    │  2. Exact check │
                    │  3. 8↔B 0↔O … │  confusion
                    │  4. Wildcard ?  │  missing chars
                    │  5. BK-Tree     │  fuzzy ≤2
                    │  6. Score+rank  │
                    └────────┬────────┘
                             │
         ┌───────────────────┼───────────────────┐
      CORRECT             WRONG                PARTIAL
   "MSBU5678900"    "OCR: MS8U…        "OCR missed 3 chars
   in inventory      use MSBU5678900"   → use MSCU123456X"
```

### Status Guide

| Status | Meaning | What to do |
|--------|---------|------------|
| ✅ CORRECT | In inventory, high confidence | Proceed with shown container |
| ❌ WRONG | OCR read wrong number | Use the **correct number shown** |
| ⚠️ PARTIAL | OCR missed ≥3 chars | Use the **recovered number shown** |
| ❓ UNKNOWN | VLM couldn't read image | Manual verification needed |

### Confusion Characters Fixed Automatically
`8↔B` | `0↔O` | `5↔S` | `1↔I` | `1↔L` | `2↔Z` | `6↔G`

### Missing Chars Recovery
VLM output `MSCU1234???` → engine tries all wildcard patterns → finds exact
inventory match `MSCU1234563` → returns that as correct container.

Minimum 1 missing char handled. Spec says ≥3 missing chars is classified as PARTIAL.

### Performance
- 5,000 containers → median **18ms** per match
- 20,000 containers → median **60ms** per match
- Safety: **Never returns container not in inventory**
    """)
