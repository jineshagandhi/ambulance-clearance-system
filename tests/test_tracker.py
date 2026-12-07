import numpy as np

import config as cfg
from tracker import VehicleTracker


def _det(cx, cy, cls=1, conf=0.9, w=40, h=30):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, conf, cls]


def test_centroid_fallback_keeps_ids_and_trajectories():
    t = VehicleTracker(use_deepsort=False, keep_history=True)
    for i in range(5):
        objs = t.update([_det(100 + 5 * i, 100), _det(400, 300 - 5 * i)], None)
    assert sorted(o["track_id"] for o in objs) == [1, 2]
    assert len(t.get_trajectory(1)) == 5 and len(t.history[2]) == 5


def test_each_detection_gets_its_own_track():
    t = VehicleTracker(use_deepsort=False)
    objs = t.update([_det(100, 100), _det(110, 100)], None)   # both near the same spot
    assert len({o["track_id"] for o in objs}) == 2


def test_class_majority_vote_resists_flicker():
    t = VehicleTracker(use_deepsort=False)
    for _ in range(5):
        t.update([_det(100, 100, cls=2)], None)
    objs = t.update([_det(101, 100, cls=1)], None)              # one misclassified frame
    assert objs[0]["class_id"] == 2


def test_ambulance_needs_repeated_confident_detections():
    amb = cfg.AMBULANCE_CLASS_ID
    t = VehicleTracker(use_deepsort=False)
    for i in range(t.amb_min_hits - 1):
        objs = t.update([_det(100 + i, 100, cls=amb, conf=0.9)], None)
        assert not objs[0]["is_ambulance"]
    objs = t.update([_det(110, 100, cls=amb, conf=0.9)], None)
    assert objs[0]["is_ambulance"]
    objs = t.update([_det(111, 100, cls=1, conf=0.9)], None)    # one car vote: still ambulance
    assert objs[0]["is_ambulance"]


def test_low_confidence_ambulance_is_not_trusted():
    amb = cfg.AMBULANCE_CLASS_ID
    t = VehicleTracker(use_deepsort=False)
    for i in range(t.vote_window):
        objs = t.update([_det(100 + i, 100, cls=amb, conf=cfg.AMB_CONF - 0.1)], None)
    assert not objs[0]["is_ambulance"] and objs[0]["class_id"] == -1


def test_history_is_not_truncated_but_live_trajectory_is():
    t = VehicleTracker(use_deepsort=False, keep_history=True)
    n = t.max_len + 20
    for i in range(n):
        t.update([_det(100 + i, 100)], None)
    assert len(t.history[1]) == n
    assert len(t.get_trajectory(1)) == t.max_len


def test_reset_and_stats():
    t = VehicleTracker(use_deepsort=False, id_offset=1000)
    objs = t.update([_det(100, 100)], None)
    assert objs[0]["track_id"] == 1001
    assert t.stats() == {"total_tracks": 1, "active_tracks": 1, "frames": 1}
    t.update([], None)
    assert t.stats()["active_tracks"] == 0
    t.reset()
    assert t.stats() == {"total_tracks": 0, "active_tracks": 0, "frames": 0}


def test_deepsort_runs_on_real_frames():
    t = VehicleTracker(use_deepsort=True)
    frame = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    for i in range(t.n_init + 2):
        objs = t.update([_det(200 + 3 * i, 180, cls=2)], frame)
    assert len(objs) == 1 and objs[0]["class_id"] == 2


def test_time_settings_scale_with_frame_rate():
    t25 = VehicleTracker(use_deepsort=False, fps=25)
    t50 = VehicleTracker(use_deepsort=False, fps=50)
    assert t50.max_age == 2 * t25.max_age
    assert t50.vote_window == 2 * t25.vote_window
    assert t50.max_len == 2 * t25.max_len


def test_coasting_frame_keeps_last_matched_confidence():
    t = VehicleTracker(use_deepsort=False)
    t.update([_det(100, 100, conf=0.83)], None)
    # simulate a coasting report (matched=False -> cls None, conf 0.0)
    t._run_centroid = lambda dets: [(1, (80, 85, 120, 115), None, 0.0)]
    objs = t.update([], None)
    assert objs[0]["confidence"] == 0.83
