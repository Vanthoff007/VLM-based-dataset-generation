"""Leaving out frames that look like the last one kept."""

import json

import numpy as np
import pytest
from test_pipeline import moving_clip, pipeline  # noqa: F401

from perceptra.thin import choose_frames, image_change, object_change

SETTINGS = {"image_change": 0.05, "object_change": 0.25, "image_side": 32, "class_frames": 0,
            "val_fraction": 0.0}


def frames(count):
    return [{"frame_id": f"f{i:02d}", "width": 100, "height": 100} for i in range(count)]


def label(frame, track=1, name="car", x=0.0, size=20.0):
    return {"frame_id": f"f{frame:02d}", "track_id": track, "class_name": name,
            "x1": x, "y1": 0.0, "x2": x + size, "y2": size}


def grey(level):
    return np.full((100, 100, 3), level, np.uint8)


def chosen(count, labels, read=lambda f: grey(90), **changes):
    return choose_frames(frames(count), labels, read, SETTINGS | changes)


# --- the measures

def test_image_change_is_the_mean_difference_as_a_share():
    assert image_change(np.zeros((4, 4)), np.full((4, 4), 51.0)) == pytest.approx(0.2)


def test_a_still_object_has_not_changed():
    assert object_change([label(0)], [label(1)]) == 0


def test_movement_is_measured_against_the_size_of_the_object():
    assert object_change([label(0)], [label(1, x=10.0)]) == pytest.approx(0.5)
    assert object_change([label(0)], [label(1, x=500.0)]) == 1


def test_an_object_that_appears_or_leaves_counts_fully():
    assert object_change([label(0)], []) == 1
    assert object_change([label(0)], [label(1), label(1, track=2)]) == 0.5


def test_two_frames_without_objects_are_the_same():
    assert object_change([], []) == 0


# --- the choice

def test_a_still_scene_leaves_one_frame():
    ids, stats = chosen(10, [label(i) for i in range(10)])
    assert ids == ["f00"] and stats == {"frames": 10, "kept": 1, "kept_for_class": {}}


def test_slow_movement_adds_up_against_the_last_frame_kept():
    ids, _ = chosen(10, [label(i, x=float(i)) for i in range(10)])
    assert ids == ["f00", "f05"]  # 5 pixels are a quarter of the object


def test_a_change_in_the_picture_alone_keeps_a_frame():
    ids, _ = chosen(4, [], read=lambda f: grey(90 if f["frame_id"] < "f02" else 160))
    assert ids == ["f00", "f02"]


def test_a_rare_class_gets_its_frames_back_spread_over_time():
    labels = [label(i) for i in range(10)] + [label(i, 2, "bus", 50.0) for i in range(10)]
    ids, stats = chosen(10, labels, class_frames=3)
    assert len(ids) == 3 and ids[-1] > "f05" and stats["kept_for_class"] == {"bus": 2}


def test_a_class_with_few_frames_keeps_all_of_them():
    labels = [label(i) for i in range(10)] + [label(i, 2, "bus", 0.0) for i in (4, 5)]
    ids, _ = chosen(10, labels, class_frames=3, object_change=2.0)
    assert {"f04", "f05"} <= set(ids)


def test_each_split_is_thinned_on_its_own():
    ids, _ = chosen(10, [label(i) for i in range(10)], val_fraction=0.2)
    assert ids == ["f00", "f08"]


# --- as part of an export

def test_a_thinned_export_is_a_version_of_its_own(pipeline, tmp_path):  # noqa: F811
    first = pipeline.run(moving_clip(tmp_path), view="eye-level")
    rec = first["recording_id"]
    before = pipeline.store.annotations(pipeline._track_run(rec)["run_id"])
    pipeline.cfg["export"]["thin"] |= {"use": True, "image_change": 1.0, "object_change": 0.15,
                                       "class_frames": 0}
    second = pipeline.finish(rec)

    assert second["problems"] == [] and second["dataset_version_id"] != first["dataset_version_id"]
    info = json.loads((second["dataset"] / "provenance.json").read_text())
    [run] = [r for r in info["runs"] if r["stage"] == "thin"]
    stats = pipeline.store.one("dataset_versions",
                               dataset_version_id=second["dataset_version_id"])["stats"]
    assert run["stats"]["kept"] == stats["images"] < 8 and stats["frames_left_out"] > 0
    assert stats["labels"] == stats["images"]
    assert pipeline.store.annotations(pipeline._track_run(rec)["run_id"]) == before
    pipeline.cfg["export"]["thin"]["use"] = False
    assert pipeline.finish(rec)["dataset_version_id"] == first["dataset_version_id"]
