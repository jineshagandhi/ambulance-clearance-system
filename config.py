"""
config.py — Single source of truth for the project.

Every path, threshold, hyper-parameter and colour constant lives here.

Coordinate convention
---------------------
Videos come in many resolutions (640x360 … 3840x2160) and frame rates
(24 … 50 fps). To make the trajectory model and the blocking thresholds
resolution- and frame-rate-independent, everything "geometric" is expressed
in *reference pixels*: a frame is rescaled so its longest side equals
``REF_SIZE``, and trajectories are sampled at ``FPS`` frames per second.
"""

import sys
from pathlib import Path

import torch

# Never crash on a non-ASCII character when output is piped on Windows (cp1252).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):     # pragma: no cover - exotic streams
        pass

# ── Paths ─────────────────────────────────────────────────────
ROOT             = Path(__file__).resolve().parent
DATASET_DIR      = ROOT / "UA-DETRAC-DATASET.yolov8"
AMBULANCE_DIR    = ROOT / "ambulance-dataset.yolov8"
DATASET_YAML     = ROOT / "dataset.yaml"
TRAIN_IMAGES     = DATASET_DIR / "train" / "images"
VALID_IMAGES     = DATASET_DIR / "valid" / "images"
MODELS_DIR       = ROOT / "models"
DATA_DIR         = ROOT / "data"
YOLO_WEIGHTS     = MODELS_DIR / "best.pt"
YOLO_BASE        = "yolov8n.pt"            # auto-downloaded by ultralytics
BILSTM_WEIGHTS   = MODELS_DIR / "bilstm.pt"
YOLO_METRICS     = MODELS_DIR / "yolo_metrics.json"
BILSTM_METRICS   = MODELS_DIR / "bilstm_metrics.json"
TRAJECTORIES_CSV = DATA_DIR / "trajectories.csv"

VIDEO_EXTS       = (".mp4", ".avi", ".mov", ".mkv")
# Files in data/ that must never be used as training input
# (e.g. annotated outputs written by main.py).
EXCLUDE_PREFIXES = ("output",)
# Hand-held / moving-camera footage with scene cuts: image-space trajectories
# are meaningless there, so these videos are excluded from BiLSTM training and
# evaluation (they can still be used to demo detection).
NON_STATIC_VIDEOS = ("ambulance_demo.mp4",)

# ── Device ────────────────────────────────────────────────────
DEVICE = "0" if torch.cuda.is_available() else "cpu"

# ── Dataset classes ───────────────────────────────────────────
CLASS_NAMES = ["bus", "car", "truck", "van", "ambulance"]
NUM_CLASSES = len(CLASS_NAMES)
AMBULANCE_CLASS_ID = 4

# ── Geometry / timing normalisation ───────────────────────────
REF_SIZE = 1280            # longest image side, in reference pixels
FPS      = 25              # trajectory sampling rate: samples are 1/FPS s apart
# Time-based settings below are in seconds and converted with each video's
# own frame rate, so 24, 30 and 50 fps footage behave the same.

# ── YOLOv8 training ──────────────────────────────────────────
YOLO_EPOCHS   = 50
YOLO_IMG_SIZE = 640
YOLO_BATCH    = 16
YOLO_CONF     = 0.40       # default detection confidence at inference

# ── BiLSTM ────────────────────────────────────────────────────
SEQ_LEN        = 20        # observed steps  (0.8 s at 25 fps)
PRED_LEN       = 25        # predicted steps (1.0 s at 25 fps)
BILSTM_HIDDEN  = 64        # chosen by leave-one-video-out CV, see experiments/
BILSTM_LAYERS  = 2
BILSTM_DROPOUT = 0.3
BILSTM_LR      = 1e-3
BILSTM_EPOCHS  = 150
BILSTM_BATCH   = 256
BILSTM_PATIENCE = 20
VAL_FRACTION   = 0.15      # fraction of *tracks* (not windows) for validation
MAX_GAP_S      = 0.2       # gaps up to this long are bridged by interpolation
SEED           = 42

# ── Tracker ───────────────────────────────────────────────────
TRACKER_MAX_AGE_S    = 1.2     # drop a track after this long without a match
TRACKER_N_INIT_S     = 0.12    # matched for this long before a track is confirmed
TRACKER_MAX_COS_DIST = 0.3
MAX_TRAJECTORY_S     = 6.0     # history kept per track for prediction/drawing
CLASS_VOTE_S         = 0.6     # per-track class majority vote window
# A track only counts as an ambulance when at least AMB_MIN_HIT_FRACTION of
# the vote window are detections of class ambulance with confidence >= AMB_CONF.
# Threshold analysis: experiments/ambulance_gate.py -> models/ambulance_gate.json
AMB_CONF             = 0.60
AMB_MIN_HIT_FRACTION = 1 / 3

# ── Blocking logic (reference pixels) ─────────────────────────
PROXIMITY_THRESHOLD = 80       # risk starts rising inside this distance
CRITICAL_THRESHOLD  = 40       # "critical" zone
CORRIDOR_WIDTH      = 120      # width of the path ahead of the ambulance
CORRIDOR_LENGTH     = 400      # how far ahead the corridor extends
HEADING_S           = 0.4      # recent motion used to estimate the heading
MIN_HEADING_MOVE    = 8        # min displacement (ref px) to trust the heading

# ── Visualisation (BGR for OpenCV) ────────────────────────────
COL_AMBULANCE   = (255, 100,  50)     # blue
COL_BLOCKING    = (  0,   0, 255)     # red
COL_SAFE        = (  0, 200,   0)     # green
COL_TRAJECTORY  = (255, 255,   0)     # cyan
COL_PREDICTED   = (  0, 165, 255)     # orange
COL_HEATMAP     = (  0,   0, 200)     # red overlay
COL_CORRIDOR    = (255, 150,  60)     # light blue


def frames(seconds: float, fps: float, minimum: int = 1) -> int:
    """Convert a duration to a frame count at the given frame rate."""
    return max(minimum, int(round(seconds * fps)))


# ── Streamlit ─────────────────────────────────────────────────
DISPLAY_MAX_SIDE = 1280        # frames are downscaled for display only
