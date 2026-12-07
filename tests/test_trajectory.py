import numpy as np
import pytest

from trajectory import recent_segment, split_and_fill


def test_small_gap_is_interpolated():
    pts = [(0, 0, 0), (1, 0, 1), (4, 0, 4)]            # frames 2,3 missing
    (seg,) = split_and_fill(pts, fps=25, max_gap_s=0.2)
    np.testing.assert_allclose(seg[:, 0], [0, 1, 2, 3, 4])


def test_large_gap_splits_track():
    pts = [(0, 0, 0), (1, 0, 1), (50, 0, 20), (51, 0, 21)]
    segs = split_and_fill(pts, fps=25, max_gap_s=0.2)
    assert [len(s) for s in segs] == [2, 2]


def test_unsorted_input_is_sorted():
    (seg,) = split_and_fill([(2, 0, 2), (0, 0, 0), (1, 0, 1)], fps=25)
    np.testing.assert_allclose(seg[:, 0], [0, 1, 2])


@pytest.mark.parametrize("fps", [24, 29.97, 30, 50])
def test_any_frame_rate_is_resampled_to_25hz(fps):
    # 100 px per second in x, 2 seconds of video
    pts = [(100 * f / fps, 0, f) for f in range(int(2 * fps) + 1)]
    (seg,) = split_and_fill(pts, fps=fps)
    np.testing.assert_allclose(np.diff(seg[:, 0]), 4.0, atol=1e-3)   # 100 px/s / 25 Hz
    live = recent_segment(pts, fps=fps)
    np.testing.assert_allclose(np.diff(live[:, 0]), 4.0, atol=1e-3)
    assert live[-1, 0] == pytest.approx(pts[-1][0])                    # ends at newest point


def test_recent_segment_uses_only_latest_stretch():
    old = [(i, 0, i) for i in range(10)]
    new = [(100 + i, 0, 50 + i) for i in range(9)]        # frames 50..58 at 50 fps
    seg = recent_segment(old + new, fps=50, max_gap_s=0.2)
    np.testing.assert_allclose(seg[:, 0], [100, 102, 104, 106, 108])


def test_gap_threshold_is_in_seconds():
    pts = [(0, 0, 0), (1, 0, 10)]                         # 10-frame gap
    assert len(split_and_fill(pts, fps=50, max_gap_s=0.2)) == 1   # 0.2 s: bridged
    assert len(split_and_fill(pts, fps=25, max_gap_s=0.2)) == 2   # 0.4 s: split


def test_empty_input():
    assert split_and_fill([], fps=25) == []
    assert recent_segment([], fps=25).shape == (0, 2)
