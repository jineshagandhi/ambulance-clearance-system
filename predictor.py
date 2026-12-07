"""
predictor.py — Trajectory-prediction inference
================================================
Loads the trained Attention-BiLSTM and predicts each vehicle's next
``PRED_LEN`` positions (1 s at 25 fps by default).

Live trajectories are in *video pixels, one point per video frame*; the
model works in *reference pixels, one sample every 1/cfg.FPS seconds*.
``predict`` converts with two arguments:

    ref_per_px : REF_SIZE / longest_frame_side
    fps        : the video's frame rate (frame index -> seconds)

Predicted positions are 1/cfg.FPS seconds apart.

Falls back to constant-velocity extrapolation when the weights are missing
or the track is still shorter than ``SEQ_LEN`` samples.
"""

from __future__ import annotations

import numpy as np
import torch

import config as cfg
from bilstm_model import AttentionBiLSTM
from metrics import constant_velocity
from trajectory import recent_segment


class TrajectoryPredictor:

    def __init__(self, model_path: str | None = None, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seq_len, self.pred_len = cfg.SEQ_LEN, cfg.PRED_LEN
        self.model = None
        self.ready = self._load(model_path or str(cfg.BILSTM_WEIGHTS))

    def _load(self, path: str) -> bool:
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
        except FileNotFoundError:
            print(f"[predictor] {path} not found - constant-velocity fallback")
            return False
        except Exception as e:                       # corrupt / incompatible file
            print(f"[predictor] could not read {path} ({e}) - constant-velocity fallback")
            return False

        hp = ckpt.get("config", {})
        self.seq_len = int(hp.get("seq_len", cfg.SEQ_LEN))
        self.pred_len = int(hp.get("pred_len", cfg.PRED_LEN))
        model = AttentionBiLSTM(hidden_size=int(hp.get("hidden", cfg.BILSTM_HIDDEN)),
                                num_layers=int(hp.get("layers", cfg.BILSTM_LAYERS)),
                                pred_len=self.pred_len, dropout=0.0,
                                residual=bool(hp.get("residual", True)))
        try:
            model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        except RuntimeError as e:
            print(f"[predictor] {path} does not match the model ({e}) - "
                  "constant-velocity fallback")
            self.seq_len, self.pred_len = cfg.SEQ_LEN, cfg.PRED_LEN
            return False
        self.model = model.to(self.device).eval()
        print(f"[predictor] loaded {path} (seq={self.seq_len}, pred={self.pred_len})")
        return True

    # ── single track ────────────────────────────────────────────
    def predict(self, trajectory: list, ref_per_px: float = 1.0, fps: float = cfg.FPS):
        """
        trajectory: [(x, y, frame), …] in video pixels, one point per video frame.
        Returns (positions (pred_len, 2) in video pixels, attention or None),
        or (None, None) if the track is too short.
        """
        if len(trajectory) < 2:
            return None, None
        # newest gap-free stretch, resampled at ~cfg.FPS (same rules as training)
        pts = recent_segment(trajectory, fps=fps)
        if len(pts) < 2:
            return None, None
        obs = pts[-self.seq_len:] * ref_per_px

        if self.ready and len(obs) == self.seq_len:
            origin = obs[-1]
            x = torch.from_numpy(obs - origin).unsqueeze(0).to(self.device)
            with torch.no_grad():
                pred, attn = self.model(x)
            pos = pred.squeeze(0).cpu().numpy() + origin
            att = attn.squeeze(0).squeeze(-1).cpu().numpy()
        else:
            pos, att = constant_velocity(obs, self.pred_len), None
        return pos / ref_per_px, att

    # ── batch ───────────────────────────────────────────────────
    def predict_batch(self, trajectories: dict, ref_per_px: float = 1.0,
                      fps: float = cfg.FPS) -> dict:
        """{tid: traj} → {tid: {"current", "positions", "attention"}}"""
        out = {}
        for tid, traj in trajectories.items():
            pos, attn = self.predict(traj, ref_per_px, fps)
            if pos is not None:
                out[tid] = {"current": np.asarray(traj[-1][:2], dtype=np.float32),
                            "positions": pos, "attention": attn}
        return out
