"""
app.py — Streamlit dashboard
==============================
Upload a traffic video and watch the pipeline (detect → track → predict →
corridor analysis) run frame by frame.

    streamlit run app.py
"""

import json
import os
import tempfile
from pathlib import Path

import cv2
import streamlit as st

import config as cfg

# ─── Page ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Ambulance Clearance",
    page_icon="🚑",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Saved evaluation results (written by evaluate_yolo.py / train_bilstm.py) ──
def _load_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def _fmt(v, spec=".2f", suffix=""):
    return f"{v:{spec}}{suffix}" if isinstance(v, (int, float)) else "—"


_yolo = _load_json(cfg.YOLO_METRICS)
_lstm = _load_json(cfg.BILSTM_METRICS)
_map50 = _yolo.get("valid", {}).get("mAP50")
_amb_ap = _yolo.get("ambulance_heldout", {}).get("mAP50")
_test = (_lstm.get("cross_validation", {}).get("pooled")
         or _lstm.get("final_model", {}).get("val") or {})
_ade = _test.get("bilstm", {}).get("ade")
_ade_cv = _test.get("constant_velocity", {}).get("ade")
_fde = _test.get("bilstm", {}).get("fde")
HORIZON_S = cfg.PRED_LEN / cfg.FPS


# ─── CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; }
* { font-family: 'Inter', -apple-system, sans-serif !important; }
code, .mono { font-family: 'JetBrains Mono', monospace !important; }

.stApp { background: #09090b; }
.main .block-container { padding: 0.6rem 1.6rem 2rem; max-width: 100%; }
#MainMenu, footer { visibility: hidden; }
div[data-testid="stDecoration"] { display: none; }

/* header — visible but clean */
header[data-testid="stHeader"] {
    background: #09090b !important;
    height: 2.5rem !important;
}
/* hide ALL broken icon text in header buttons */
header[data-testid="stHeader"] button {
    overflow: hidden !important;
    width: 32px !important;
    height: 32px !important;
    min-width: 32px !important;
    max-width: 32px !important;
    background: #18181b !important;
    border: 1px solid #27272a !important;
    border-radius: 6px !important;
    margin: 4px 6px !important;
    padding: 0 !important;
    color: transparent !important;
    font-size: 0 !important;
    line-height: 0 !important;
    position: relative !important;
    text-indent: -9999px !important;
}
header[data-testid="stHeader"] button * {
    color: transparent !important;
    font-size: 0 !important;
    line-height: 0 !important;
    text-indent: -9999px !important;
}
header[data-testid="stHeader"] button:first-child::before {
    content: '≡';
    position: absolute;
    top: 50%; left: 50%;
    transform: translate(-50%, -50%);
    font-size: 1.2rem !important;
    color: #71717a !important;
    text-indent: 0 !important;
}

/* sidebar */
section[data-testid="stSidebar"] {
    background: #0d0d10;
    border-right: 1px solid #1c1c22;
}
section[data-testid="stSidebar"] > div {
    padding: 1.2rem 1.4rem;
}
/* file uploader styling */
section[data-testid="stSidebar"] div[data-testid="stFileUploader"] section {
    background: #111114 !important;
    border: 1px dashed #27272a !important;
    border-radius: 10px !important;
}

.topbar {
    display: flex; align-items: center; gap: 16px;
    padding: 16px 0 14px; margin-bottom: 4px;
    border-bottom: 1px solid #18181b;
}
.topbar-icon {
    width: 40px; height: 40px; background: #dc2626;
    border-radius: 10px; display: grid; place-items: center;
    font-size: 1.2rem;
    box-shadow: 0 0 20px rgba(220,38,38,0.25), inset 0 1px 0 rgba(255,255,255,0.1);
}
.topbar-text { flex: 1; }
.topbar-text h1 {
    font-size: 1.15rem; font-weight: 700; color: #fafafa;
    margin: 0; letter-spacing: -0.3px; line-height: 1.3;
}
.topbar-text p { font-size: 0.7rem; color: #52525b; margin: 0; }
.topbar-right { display: flex; gap: 6px; align-items: center; }
.topbar-chip {
    padding: 4px 10px; background: #18181b; border: 1px solid #27272a;
    border-radius: 6px; font-size: 0.62rem; color: #71717a;
    font-weight: 600; letter-spacing: 0.3px;
}
.topbar-live {
    display: flex; align-items: center; gap: 6px;
    padding: 4px 12px; background: rgba(220,38,38,0.08);
    border: 1px solid rgba(220,38,38,0.2); border-radius: 6px;
}
.topbar-live-dot {
    width: 6px; height: 6px; background: #dc2626;
    border-radius: 50%; animation: lp 2s infinite;
}
@keyframes lp {
    0%,100% { box-shadow: 0 0 0 0 rgba(220,38,38,0.5); }
    50% { box-shadow: 0 0 0 4px rgba(220,38,38,0); }
}
.topbar-live span {
    font-size: 0.62rem; color: #dc2626; font-weight: 700;
    text-transform: uppercase; letter-spacing: 1px;
}

.kpi-row { display: flex; gap: 8px; margin: 10px 0 14px; }
.kpi {
    flex: 1; padding: 14px 16px; background: #0a0a0c;
    border: 1px solid #18181b; border-radius: 10px;
    position: relative; overflow: hidden;
}
.kpi::after {
    content: ''; position: absolute;
    bottom: 0; left: 0; right: 0; height: 2px;
}
.kpi.r::after { background: #dc2626; }
.kpi.g::after { background: #16a34a; }
.kpi.b::after { background: #2563eb; }
.kpi.o::after { background: #d97706; }
.kpi.p::after { background: #7c3aed; }
.kpi-label {
    font-size: 0.58rem; color: #52525b; text-transform: uppercase;
    letter-spacing: 1.5px; font-weight: 600; margin-bottom: 4px;
}
.kpi-val {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.35rem; font-weight: 700; color: #fafafa; line-height: 1;
}
.kpi-sub { font-size: 0.6rem; color: #3f3f46; margin-top: 2px; }

.feed-bar {
    display: flex; align-items: center; gap: 10px;
    padding: 10px 14px; background: #0a0a0c;
    border: 1px solid #18181b; border-bottom: none;
    border-radius: 10px 10px 0 0;
}
.feed-dot {
    width: 6px; height: 6px; background: #dc2626;
    border-radius: 50%; animation: lp 2s infinite;
}
.feed-title {
    font-size: 0.62rem; color: #52525b; text-transform: uppercase;
    letter-spacing: 1.5px; font-weight: 700;
}

.panel {
    background: #0a0a0c; border: 1px solid #18181b;
    border-radius: 10px; padding: 16px; height: 100%;
}
.panel-header {
    font-size: 0.58rem; color: #52525b; text-transform: uppercase;
    letter-spacing: 2px; font-weight: 700; margin-bottom: 12px;
    padding-bottom: 8px; border-bottom: 1px solid #18181b;
}

.al {
    display: flex; align-items: center; gap: 10px;
    padding: 9px 12px; border-radius: 8px; margin-bottom: 5px;
}
.al-c { background: rgba(220,38,38,0.06); border: 1px solid rgba(220,38,38,0.15); }
.al-h { background: rgba(217,119,6,0.06); border: 1px solid rgba(217,119,6,0.15); }
.al-m { background: rgba(202,138,4,0.04); border: 1px solid rgba(202,138,4,0.12); }
.al-s { background: rgba(22,163,74,0.04); border: 1px solid rgba(22,163,74,0.12); }
.al-dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }
.al-dot.c { background: #ef4444; box-shadow: 0 0 6px rgba(239,68,68,0.5); }
.al-dot.h { background: #f59e0b; box-shadow: 0 0 6px rgba(245,158,11,0.4); }
.al-dot.m { background: #eab308; }
.al-dot.s { background: #22c55e; box-shadow: 0 0 6px rgba(34,197,94,0.4); }
.al-body { flex: 1; font-size: 0.75rem; color: #a1a1aa; }
.al-body b { color: #e4e4e7; font-weight: 600; }
.al-tag {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.62rem; color: #52525b; font-weight: 600;
    padding: 2px 8px; background: #18181b; border-radius: 4px;
}

.cor { border-radius: 8px; padding: 12px; text-align: center; margin: 10px 0; }
.cor-ok { background: rgba(22,163,74,0.05); border: 1px solid rgba(22,163,74,0.15); }
.cor-bad {
    background: rgba(220,38,38,0.06); border: 1px solid rgba(220,38,38,0.2);
    animation: cp 2.5s infinite;
}
@keyframes cp {
    0%,100% { border-color: rgba(220,38,38,0.2); }
    50% { border-color: rgba(220,38,38,0.5); }
}
.cor-lbl {
    font-size: 0.52rem; color: #52525b; text-transform: uppercase;
    letter-spacing: 2px; font-weight: 700; margin-bottom: 3px;
}
.cor-v { font-size: 0.88rem; font-weight: 800; }
.cor-ok .cor-v { color: #22c55e; }
.cor-bad .cor-v { color: #ef4444; }

.rec {
    margin-top: 10px; padding: 10px 14px;
    background: rgba(59,130,246,0.04); border: 1px solid rgba(59,130,246,0.1);
    border-radius: 8px; font-size: 0.73rem; color: #60a5fa; line-height: 1.7;
}

.land { text-align: center; padding: 80px 20px 40px; max-width: 800px; margin: 0 auto; }
.land-badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 16px; background: rgba(220,38,38,0.06);
    border: 1px solid rgba(220,38,38,0.15); border-radius: 20px; margin-bottom: 24px;
}
.land-badge-dot { width: 5px; height: 5px; background: #dc2626; border-radius: 50%; }
.land-badge span {
    font-size: 0.62rem; color: #dc2626; font-weight: 700;
    letter-spacing: 1.5px; text-transform: uppercase;
}
.land h1 {
    font-size: 3.2rem; font-weight: 900; color: #fafafa;
    margin: 0 0 16px; letter-spacing: -2px; line-height: 1.05;
}
.land h1 em {
    font-style: normal;
    background: linear-gradient(135deg, #ef4444, #f97316, #eab308);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.land > p { color: #52525b; font-size: 0.95rem; line-height: 1.8; max-width: 540px; margin: 0 auto 50px; }
.land-arrow { margin: 30px auto 10px; color: #27272a; font-size: 0.75rem; animation: bd 2s infinite; }
@keyframes bd { 0%,100% { transform: translateY(0); } 50% { transform: translateY(6px); } }

.pipe-row { display: flex; gap: 2px; margin: 0 auto 50px; max-width: 960px; }
.pipe-item {
    flex: 1; padding: 20px 12px; background: #0a0a0c;
    border: 1px solid #18181b; text-align: center;
}
.pipe-item:first-child { border-radius: 10px 0 0 10px; }
.pipe-item:last-child { border-radius: 0 10px 10px 0; }
.pipe-n {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.55rem; color: #dc2626; font-weight: 600; letter-spacing: 1px;
}
.pipe-t { font-size: 0.82rem; font-weight: 700; color: #e4e4e7; margin: 5px 0 3px; }
.pipe-s { font-size: 0.62rem; color: #3f3f46; }

.feat-grid { display: grid; grid-template-columns: repeat(3,1fr); gap: 10px; margin: 10px 0 30px; }
.feat {
    padding: 24px 20px; background: #0a0a0c;
    border: 1px solid #18181b; border-radius: 10px;
    transition: border-color 0.2s;
}
.feat:hover { border-color: #27272a; }
.feat-icon {
    width: 36px; height: 36px; background: #18181b; border-radius: 8px;
    display: grid; place-items: center; font-size: 1rem; margin-bottom: 14px;
}
.feat-name { font-size: 0.82rem; font-weight: 700; color: #e4e4e7; margin-bottom: 6px; }
.feat-desc { font-size: 0.72rem; color: #52525b; line-height: 1.65; }

.sum-row { display: flex; gap: 8px; margin: 14px 0; }
.sum-c {
    flex: 1; padding: 20px; background: #0a0a0c;
    border: 1px solid #18181b; border-radius: 10px; text-align: center;
}
.sum-c .sv {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.7rem; font-weight: 700; color: #fafafa;
}
.sum-c .sl {
    font-size: 0.55rem; color: #52525b; text-transform: uppercase;
    letter-spacing: 1.5px; margin-top: 4px;
}

div[data-testid="stMetric"] {
    background: #0a0a0c; border: 1px solid #18181b;
    border-radius: 8px; padding: 10px 12px;
}
div[data-testid="stMetric"] label {
    color: #52525b !important; font-size: 0.6rem !important;
    text-transform: uppercase; letter-spacing: 1px;
}
div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    color: #fafafa !important; font-size: 1.1rem !important;
    font-family: 'JetBrains Mono', monospace !important;
}
div[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #dc2626, #f97316) !important;
}
div[data-testid="stTabs"] button {
    background: transparent !important; color: #52525b !important;
    font-weight: 600 !important; font-size: 0.78rem !important;
    border: none !important; border-bottom: 2px solid transparent !important;
    padding: 12px 24px !important;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #fafafa !important; border-bottom-color: #dc2626 !important;
}
div[data-testid="stTabs"] button:hover { color: #a1a1aa !important; }
button[data-testid="stBaseButton-secondary"] {
    background: #18181b !important; color: #a1a1aa !important;
    border: 1px solid #27272a !important; border-radius: 8px !important;
    font-weight: 600 !important;
}
button[data-testid="stBaseButton-secondary"]:hover {
    background: #27272a !important; color: #fafafa !important;
}
</style>
""", unsafe_allow_html=True)


# ═══ SIDEBAR ═══
with st.sidebar:
    st.markdown(
        '<p style="font-size:0.85rem;font-weight:700;color:#fafafa;'
        'margin:0 0 16px;letter-spacing:-0.2px">⚙ Settings</p>',
        unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload video", type=[e.lstrip(".") for e in cfg.VIDEO_EXTS],
        label_visibility="collapsed")
    st.markdown(
        '<p style="font-size:0.6rem;color:#3f3f46;text-transform:uppercase;'
        'letter-spacing:1.5px;font-weight:600;margin:20px 0 8px">'
        'Parameters</p>', unsafe_allow_html=True)
    conf_thresh = st.slider("Detection confidence", 0.10, 0.90, cfg.YOLO_CONF, 0.05)
    prox_px = st.slider("Proximity threshold (ref. px)", 50, 200, cfg.PROXIMITY_THRESHOLD,
                        help=f"Distance to the corridor at which risk starts to rise, "
                             f"in pixels of a frame rescaled to {cfg.REF_SIZE}px.")
    forced_id = st.number_input(
        "Ambulance track ID (0 = auto-detect)", min_value=0, value=0, step=1,
        help="Overrides the detector's ambulance class, e.g. with the ID shown "
             "on the ambulance's box. In deployment this would come from the "
             "ambulance's GPS/V2X position.")
    st.caption("Changing a setting restarts the analysis from the first frame.")
    st.markdown(
        '<p style="color:#27272a;font-size:0.6rem;text-align:center;'
        'margin-top:40px">B.Tech CSE (AI & DS) — 2026</p>',
        unsafe_allow_html=True)


# ═══ TOP BAR ═══
st.markdown("""
<div class="topbar">
  <div class="topbar-icon">🚑</div>
  <div class="topbar-text">
    <h1>Ambulance Clearance System</h1>
    <p>Predictive corridor clearance · Deep Learning Pipeline</p>
  </div>
  <div class="topbar-right">
    <div class="topbar-chip">YOLOv8</div>
    <div class="topbar-chip">DeepSORT</div>
    <div class="topbar-chip">BiLSTM</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ═══ SESSION ═══
st.session_state.setdefault("pipeline", None)
st.session_state.setdefault("file_key", None)
st.session_state.setdefault("stopped", False)


@st.cache_resource(show_spinner="Loading models...")
def _load_models():
    """Loaded once per server process and shared by every browser session."""
    from main import load_detector
    from predictor import TrajectoryPredictor
    return load_detector(), TrajectoryPredictor()


def _get_pipe():
    """Per-session pipeline (its tracker state is private to the session)."""
    if st.session_state.pipeline is None:
        from main import AmbulanceClearancePipeline
        detector, predictor = _load_models()
        st.session_state.pipeline = AmbulanceClearancePipeline(
            detector=detector, predictor=predictor, verbose=False)
    return st.session_state.pipeline


def _stop():
    st.session_state.stopped = True


# ═══ TABS ═══
t_live, t_about = st.tabs(["  Live Analysis  ", "  About  "])

# ─── ABOUT TAB ────────────────────────────────────────────────
with t_about:
    st.markdown("""
    <div style="max-width:960px;margin:40px auto">
      <div class="land-badge"><div class="land-badge-dot"></div>
        <span>Computer Vision + Deep Learning</span></div>
      <h2 style="font-size:1.8rem;font-weight:800;color:#fafafa;margin:0 0 8px;
          letter-spacing:-0.5px;text-align:center">How the System Works</h2>
      <p style="color:#52525b;text-align:center;font-size:0.85rem;margin-bottom:40px;
         max-width:560px;margin-left:auto;margin-right:auto;line-height:1.7">
        Five-stage pipeline that processes traffic-camera video to anticipate
        vehicles blocking an ambulance's path.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="pipe-row">
      <div class="pipe-item"><div class="pipe-n">01</div><div class="pipe-t">Detect</div>
        <div class="pipe-s">YOLOv8n · 5 classes</div></div>
      <div class="pipe-item"><div class="pipe-n">02</div><div class="pipe-t">Track</div>
        <div class="pipe-s">DeepSORT · persistent IDs</div></div>
      <div class="pipe-item"><div class="pipe-n">03</div><div class="pipe-t">Predict</div>
        <div class="pipe-s">Attention-BiLSTM · {HORIZON_S:.1f}s</div></div>
      <div class="pipe-item"><div class="pipe-n">04</div><div class="pipe-t">Analyze</div>
        <div class="pipe-s">Corridor risk + ETA</div></div>
      <div class="pipe-item"><div class="pipe-n">05</div><div class="pipe-t">Alert</div>
        <div class="pipe-s">Overlay + dashboard</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="feat-grid">
      <div class="feat"><div class="feat-icon">🎯</div>
        <div class="feat-name">Object Detection</div>
        <div class="feat-desc">YOLOv8n fine-tuned on 9,939 UA-DETRAC + ambulance images.
          Detects buses, cars, trucks, vans and ambulances.</div></div>
      <div class="feat"><div class="feat-icon">🔗</div>
        <div class="feat-name">Vehicle Tracking</div>
        <div class="feat-desc">DeepSORT assigns persistent IDs; each track's class is a
          majority vote over recent frames, so labels do not flicker.</div></div>
      <div class="feat"><div class="feat-icon">🧠</div>
        <div class="feat-name">Trajectory Forecasting</div>
        <div class="feat-desc">Attention-BiLSTM observes {cfg.SEQ_LEN / cfg.FPS:.1f}s of motion
          and predicts the next {HORIZON_S:.1f}s, independent of resolution and frame rate.</div></div>
      <div class="feat"><div class="feat-icon">⚡</div>
        <div class="feat-name">Corridor Analysis</div>
        <div class="feat-desc">A corridor is projected along the ambulance's heading;
          every vehicle's predicted path gets a heuristic risk score (0–100) and ETA.</div></div>
      <div class="feat"><div class="feat-icon">🗺️</div>
        <div class="feat-name">Visual Overlays</div>
        <div class="feat-desc">Corridor band, danger heatmap, colour-coded boxes
          (blue = ambulance, red = blocking, green = safe) and predicted paths.</div></div>
      <div class="feat"><div class="feat-icon">📊</div>
        <div class="feat-name">Live Dashboard</div>
        <div class="feat-desc">Threat monitor, corridor status, suggested actions,
          measured FPS and a per-video summary.</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style="max-width:960px;margin:10px auto">
      <div class="panel-header">Measured performance (see README for method)</div>
      <div class="kpi-row">
        <div class="kpi r"><div class="kpi-label">mAP50 · all</div>
          <div class="kpi-val">{_fmt(_map50, ".3f")}</div><div class="kpi-sub">validation split*</div></div>
        <div class="kpi r"><div class="kpi-label">mAP50 · ambulance</div>
          <div class="kpi-val">{_fmt(_amb_ap, ".3f")}</div><div class="kpi-sub">unseen test images</div></div>
        <div class="kpi o"><div class="kpi-label">ADE</div>
          <div class="kpi-val">{_fmt(_ade, ".1f")}</div><div class="kpi-sub">px · const-vel {_fmt(_ade_cv, ".1f")}</div></div>
        <div class="kpi o"><div class="kpi-label">FDE</div>
          <div class="kpi-val">{_fmt(_fde, ".1f")}</div><div class="kpi-sub">px at {HORIZON_S:.1f}s</div></div>
        <div class="kpi p"><div class="kpi-label">Horizon</div>
          <div class="kpi-val">{HORIZON_S:.1f}s</div><div class="kpi-sub">{cfg.PRED_LEN} steps @ {cfg.FPS} fps</div></div>
      </div>
      <p style="color:#3f3f46;font-size:0.65rem">* UA-DETRAC validation frames come from the
        same sequences as training frames, so this figure is optimistic. ADE/FDE come from
        held-out video, in pixels of a frame rescaled to {cfg.REF_SIZE}px.</p>
    </div>
    """, unsafe_allow_html=True)


# ─── LIVE TAB ─────────────────────────────────────────────────
with t_live:
    if uploaded is None:
        st.markdown("""
        <div class="land">
          <div class="land-badge"><div class="land-badge-dot"></div>
            <span>Ready to Analyze</span></div>
          <h1>Upload a Traffic Video<br>to <em>Begin Analysis</em></h1>
          <p>Use the sidebar on the left to upload a video file.
             Every frame runs through detection, tracking, trajectory
             prediction and corridor analysis.</p>
          <div class="land-arrow">← upload video in sidebar</div>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    file_key = (uploaded.name, uploaded.size)
    if st.session_state.file_key != file_key:          # new upload → fresh start
        st.session_state.file_key = file_key
        st.session_state.stopped = False

    if st.session_state.stopped:
        st.info("Analysis stopped.")
        if st.button("▶  Restart analysis"):
            st.session_state.stopped = False
            st.rerun()
        st.stop()

    pipe = _get_pipe()
    pipe.forced_ambulance_id = int(forced_id) or None
    pipe.blocker.proximity = float(prox_px)
    pipe.blocker.critical = min(float(cfg.CRITICAL_THRESHOLD), prox_px / 2)

    k1, k2, k3, k4, k5 = st.columns(5)
    ph_fps, ph_veh, ph_thr, ph_trk, ph_amb = (k.empty() for k in (k1, k2, k3, k4, k5))

    col_v, col_a = st.columns([3, 1], gap="medium")
    with col_v:
        st.markdown('<div class="feed-bar"><div class="feed-dot"></div>'
                    '<span class="feed-title">Live Analysis Feed</span></div>',
                    unsafe_allow_html=True)
        frame_ph = st.empty()
    with col_a:
        st.markdown('<div class="panel-header">🚨 Threat Monitor</div>',
                    unsafe_allow_html=True)
        alert_ph, corr_ph, rec_ph = st.empty(), st.empty(), st.empty()

    prog = st.progress(0, text="Starting...")
    c_stop, _ = st.columns([1, 4])
    with c_stop:
        st.button("⏹  Stop", width="stretch", on_click=_stop)

    # Write the upload to a temp file OpenCV can read; always removed afterwards.
    fd, vpath = tempfile.mkstemp(suffix=Path(uploaded.name).suffix or ".mp4")
    with os.fdopen(fd, "wb") as fh:
        fh.write(uploaded.getbuffer())

    cap = cv2.VideoCapture(vpath)
    fi, fps_sum, amb_frames, threat_frames = 0, 0.0, 0, 0
    try:
        if not cap.isOpened():
            st.error("Could not decode this video. Try an H.264 MP4.")
            st.stop()
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        pipe.reset(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                   int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                   cap.get(cv2.CAP_PROP_FPS))

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            fi += 1
            r = pipe.process_frame(frame, conf=conf_thresh)
            fps_sum += r["fps"]
            amb_frames += r["ambulance"] is not None

            shown = r["annotated_frame"]
            h, w = shown.shape[:2]
            if max(h, w) > cfg.DISPLAY_MAX_SIDE:            # display only
                k = cfg.DISPLAY_MAX_SIDE / max(h, w)
                shown = cv2.resize(shown, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
            frame_ph.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), width="stretch")

            alerts = r["alerts"]
            ah = ""
            for a in alerts[:5]:
                c = {"CRITICAL": "c", "HIGH": "h", "MEDIUM": "m"}.get(a.risk)
                if c:
                    ah += (f'<div class="al al-{c}"><div class="al-dot {c}"></div>'
                           f'<div class="al-body"><b>#{a.track_id}</b> '
                           f'risk {a.risk_score:.0f}</div>'
                           f'<div class="al-tag">{a.eta:.1f}s</div></div>')
            heading_known = pipe.blocker.last_corridor is not None
            if not ah:
                msg = ("No ambulance in view" if r["ambulance"] is None
                       else "Corridor clear" if heading_known
                       else "Ambulance found — heading unknown")
                ah = ('<div class="al al-s"><div class="al-dot s"></div>'
                      f'<div class="al-body">{msg}</div></div>')
            alert_ph.markdown(ah, unsafe_allow_html=True)

            nt = sum(a.risk in ("CRITICAL", "HIGH") for a in alerts)
            threat_frames += nt > 0
            if r["ambulance"] is None:
                status = '<div class="cor cor-ok"><div class="cor-lbl">Status</div><div class="cor-v">IDLE</div></div>'
            elif not heading_known:
                status = '<div class="cor cor-ok"><div class="cor-lbl">Status</div><div class="cor-v">LOCATING</div></div>'
            elif nt:
                status = (f'<div class="cor cor-bad"><div class="cor-lbl">Status</div>'
                          f'<div class="cor-v">BLOCKED — {nt}</div></div>')
            else:
                status = '<div class="cor cor-ok"><div class="cor-lbl">Status</div><div class="cor-v">CLEAR</div></div>'
            corr_ph.markdown(status, unsafe_allow_html=True)
            rec_ph.markdown('<div class="rec">' + "<br>".join(r["recommendations"]) + '</div>',
                            unsafe_allow_html=True)

            ph_fps.metric("FPS", f"{r['fps']:.1f}")
            ph_veh.metric("Vehicles", len(r["tracked_objects"]))
            ph_thr.metric("Threats", nt)
            ph_trk.metric("Tracks", pipe.tracker.stats()["total_tracks"])
            ph_amb.metric("Ambulance", "Yes" if r["ambulance"] else "No")
            if total > 0:
                prog.progress(min(fi / total, 1.0), text=f"Frame {fi}/{total}")
            else:
                prog.progress(0, text=f"Frame {fi}")
    finally:
        cap.release()
        try:
            os.unlink(vpath)
        except OSError:
            pass

    prog.progress(1.0, text="Complete")
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="panel-header">📊 Summary</div>
    <div class="sum-row">
      <div class="sum-c"><div class="sv">{fi}</div><div class="sl">Frames</div></div>
      <div class="sum-c"><div class="sv">{pipe.tracker.stats()['total_tracks']}</div><div class="sl">Unique tracks</div></div>
      <div class="sum-c"><div class="sv">{fps_sum / max(fi, 1):.1f}</div><div class="sl">Avg FPS</div></div>
      <div class="sum-c"><div class="sv">{amb_frames}</div><div class="sl">Ambulance frames</div></div>
      <div class="sum-c"><div class="sv">{threat_frames}</div><div class="sl">Frames with threats</div></div>
    </div>
    """, unsafe_allow_html=True)
