import numpy as np
import pytest
import torch

import metrics as M
from bilstm_model import AttentionBiLSTM, TrajectoryDataset, make_windows
from predictor import TrajectoryPredictor


def test_ade_fde_known_values():
    pred = np.array([[0, 0], [0, 0]], float)
    true = np.array([[3, 4], [6, 8]], float)
    assert M.ade(pred, true) == pytest.approx(7.5)
    assert M.fde(pred, true) == pytest.approx(10.0)
    assert M.fde(pred[None], true[None]) == pytest.approx(10.0)


def test_constant_velocity_extrapolates_line():
    obs = np.stack([np.arange(10), 2 * np.arange(10)], axis=1).astype(float)
    out = M.constant_velocity(obs, 3)
    np.testing.assert_allclose(out, [[10, 20], [11, 22], [12, 24]])
    batch = M.constant_velocity(np.stack([obs, obs]), 3)
    assert batch.shape == (2, 3, 2)


def test_model_shapes_and_attention():
    m = AttentionBiLSTM(hidden_size=16, num_layers=2, pred_len=7, dropout=0.0)
    y, attn = m(torch.zeros(4, 20, 2))
    assert y.shape == (4, 7, 2) and attn.shape == (4, 20, 1)
    torch.testing.assert_close(attn.sum(dim=1), torch.ones(4, 1))


def test_windows_are_relative_to_last_observed_point():
    track = np.stack([np.arange(40), np.zeros(40)], axis=1)
    obs, fut = make_windows([track], seq_len=20, pred_len=10)
    assert obs.shape == (11, 20, 2) and fut.shape == (11, 10, 2)
    np.testing.assert_allclose(obs[:, -1], 0)
    np.testing.assert_allclose(fut[0, :, 0], np.arange(1, 11))


def test_short_tracks_give_no_windows():
    ds = TrajectoryDataset([np.zeros((5, 2))], seq_len=20, pred_len=10)
    assert len(ds) == 0


def test_predictor_fallback_and_rescaling(tmp_path):
    p = TrajectoryPredictor(model_path=str(tmp_path / "missing.pt"), device="cpu")
    assert not p.ready
    # 50 fps video, 4K → ref scale 1/3; moving 2 px per frame in x
    traj = [(1000 + 2 * i, 500, i) for i in range(60)]
    pos, attn = p.predict(traj, ref_per_px=1280 / 3840, fps=50)
    assert attn is None and pos.shape == (p.pred_len, 2)
    # 2 px/frame at 50 fps = 100 px/s -> 4 px per 1/25 s step, in video pixels
    np.testing.assert_allclose(pos[:3], [[1122, 500], [1126, 500], [1130, 500]], atol=1e-3)
