import numpy as np

from perceptra.track import clean_tracks, link, track_recording


def test_a_moving_object_keeps_one_identity():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, (240, 320, 3), np.uint8)
    frames = [(i * 0.1, image, [{"annotation_id": f"d{i}", "box": (20 + 6 * i, 50, 80 + 6 * i, 90),
                                 "score": 0.9}]) for i in range(8)]
    settings = {"high": 0.35, "new_track": 0.35, "lost_seconds": 1.0, "first_iou": 0.1,
                "second_iou": 0.4, "camera_motion": "sparseOptFlow"}
    ids = link(frames, settings)
    assert set(ids) == {f"d{i}" for i in range(8)}
    assert len(set(ids.values())) == 1


def dets(*names):
    return [{"annotation_id": f"a{i}", "class_name": n, "score": s}
            for i, (n, s) in enumerate(names)]


def test_short_tracks_and_untracked_boxes_are_dropped_and_counted():
    rows = dets(("car", 0.9), ("car", 0.9), ("car", 0.9))
    kept, dropped = clean_tracks(rows, {"a0": 1, "a1": 2}, min_length=2)
    assert kept == []
    assert dropped == {"untracked": 1, "short_tracks": 2}


def test_objects_of_different_classes_never_share_an_identity():
    image = np.random.default_rng(1).integers(0, 255, (240, 320, 3), np.uint8)
    frames = [{"frame_id": f"f{i}", "timestamp_ns": i * 100_000_000} for i in range(8)]
    # a bicycle appears exactly where the helmet was, in the very next frame
    found = [{"annotation_id": f"d{i}", "frame_id": f"f{i}", "recording_id": "r",
              "class_name": "helmet" if i < 4 else "bicycle", "score": 0.9, "pass_name": "full",
              "x1": 50.0, "y1": 50.0, "x2": 110.0, "y2": 110.0} for i in range(8)]
    settings = {"high": 0.35, "new_track": 0.35, "lost_seconds": 1.0, "first_iou": 0.1,
                "second_iou": 0.4, "camera_motion": "sparseOptFlow", "min_length": 3}
    rows, stats = track_recording(frames, found, lambda f: image, settings, "run")
    # BoT-SORT numbers an object that appears later from its second frame on
    assert [r["class_name"] for r in rows] == ["helmet"] * 4 + ["bicycle"] * 3
    assert {r["class_name"]: r["track_id"] for r in rows} == {"helmet": 1, "bicycle": 0}
    assert stats["tracks"] == 2
