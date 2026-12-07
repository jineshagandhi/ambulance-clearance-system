import numpy as np
import pytest

from blocking_logic import BlockingDetector

# ambulance box centred at (500, 500), 60 px wide, 100 px tall
AMB_BOX = (470, 450, 530, 550)
UP_TRAJ = [(500, 560 - 5 * i, i) for i in range(12)]          # moving up the frame
RIGHT_TRAJ = [(440 + 5 * i, 500, i) for i in range(12)]       # moving right


def pred(current, *future):
    return {"current": np.array(current, float),
            "positions": np.array(future or [current], float)}


@pytest.fixture
def det():
    return BlockingDetector(proximity=80, critical=40, corridor_w=120, corridor_len=400)


def test_no_ambulance_no_alerts(det):
    assert det.check({1: pred((500, 300))}, None) == []
    assert det.last_corridor is None


def test_vehicle_ahead_in_corridor_is_critical_now(det):
    alerts = det.check({7: pred((500, 300))}, AMB_BOX, UP_TRAJ)
    assert len(alerts) == 1
    a = alerts[0]
    assert a.track_id == 7 and a.risk == "CRITICAL" and a.eta == 0.0 and a.min_dist == 0.0


def test_ambulance_never_flags_itself(det):
    preds = {99: pred((500, 500), (500, 480)), 7: pred((900, 100))}
    assert det.check(preds, AMB_BOX, UP_TRAJ, exclude_ids={99}) == []


def test_vehicle_behind_is_ignored(det):
    assert det.check({3: pred((500, 700))}, AMB_BOX, UP_TRAJ) == []


def test_far_vehicle_is_ignored(det):
    assert det.check({3: pred((1000, 300))}, AMB_BOX, UP_TRAJ) == []


def test_predicted_entry_gives_future_eta(det):
    # starts 300 px to the right of the corridor, drives left into it
    future = [(800 - 30 * i, 300) for i in range(1, 11)]
    a = det.check({5: pred((800, 300), *future)}, AMB_BOX, UP_TRAJ, step_seconds=0.04)[0]
    assert a.risk == "CRITICAL"
    assert a.eta == pytest.approx(0.32)     # 8th prediction step is the first inside


def test_corridor_follows_heading(det):
    ahead_right = {1: pred((800, 500))}
    assert det.check(ahead_right, AMB_BOX, RIGHT_TRAJ)[0].risk == "CRITICAL"
    assert det.check(ahead_right, AMB_BOX, UP_TRAJ) == []          # not ahead when going up


def test_no_alerts_until_heading_is_known(det):
    still = [(500, 500, i) for i in range(10)]
    assert det.check({7: pred((500, 300))}, AMB_BOX, still) == []
    assert det.last_corridor is None
    assert "waiting" in BlockingDetector.recommendations([], True, heading_known=False)[0]


def test_vehicle_alongside_is_ignored(det):
    # level with the ambulance, just left of it: not in the path ahead
    assert det.check({4: pred((430, 500))}, AMB_BOX, UP_TRAJ) == []


def test_vehicle_just_ahead_of_bumper_counts(det):
    assert det.check({4: pred((500, 440))}, AMB_BOX, UP_TRAJ)[0].risk == "CRITICAL"


def test_resolution_invariance(det):
    """Same scene at 2x resolution must give the same score in reference px."""
    s = 2.0
    a1 = det.check({1: pred((560, 300))}, AMB_BOX, UP_TRAJ)[0]
    box2 = tuple(v * s for v in AMB_BOX)
    traj2 = [(x * s, y * s, f) for x, y, f in UP_TRAJ]
    a2 = det.check({1: pred((560 * s, 300 * s))}, box2, traj2, px_per_ref=s)[0]
    assert a1.risk_score == a2.risk_score and a1.min_dist == a2.min_dist


def test_risk_is_monotonic_and_bounded(det):
    scores = [det.risk_from_distance(d) for d in range(0, 160)]
    assert all(0 < s <= 99 for s in scores)
    assert all(a >= b for a, b in zip(scores, scores[1:]))
    assert det.risk_from_distance(161) is None


def test_recommendations():
    assert "No ambulance" in BlockingDetector.recommendations([], ambulance_present=False)[0]
    assert "clear" in BlockingDetector.recommendations([], ambulance_present=True)[0]


def test_vehicle_size_counts_not_just_its_centre(det):
    # centre 110 px right of the corridor edge (out of the 80 px proximity zone)...
    far = {9: pred((670, 300))}
    assert det.check(far, AMB_BOX, UP_TRAJ)[0].risk in ("LOW", "MEDIUM")
    # ...but a 200 px wide truck centred there reaches into the corridor
    wide = {9: dict(pred((670, 300)), radius=100.0)}
    assert det.check(wide, AMB_BOX, UP_TRAJ)[0].risk == "CRITICAL"


def test_heading_uses_seconds_not_frames(det):
    # same physical motion (100 px/s upwards) at 25 and at 50 fps
    t25 = [(500, 600 - 4 * i, i) for i in range(12)]
    t50 = [(500, 600 - 2 * i, i) for i in range(24)]
    h25 = det.heading(t25, fps=25)
    h50 = det.heading(t50, fps=50)
    np.testing.assert_allclose(h25, [0, -1], atol=1e-6)
    np.testing.assert_allclose(h50, h25, atol=1e-6)
