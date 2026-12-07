"""End-to-end smoke test: needs the trained weights in models/."""

import numpy as np
import pytest

import config as cfg

pytestmark = pytest.mark.skipif(not cfg.YOLO_WEIGHTS.exists(),
                                reason="models/best.pt not available")


def test_process_frame_end_to_end():
    from main import AmbulanceClearancePipeline

    pipe = AmbulanceClearancePipeline(verbose=False)
    pipe.reset(640, 360, 25)
    frame = np.full((360, 640, 3), 90, np.uint8)
    for _ in range(3):
        r = pipe.process_frame(frame)
    assert r["annotated_frame"].shape == frame.shape
    assert r["alerts"] == [] and r["ambulance"] is None
    assert "No ambulance" in r["recommendations"][0]
