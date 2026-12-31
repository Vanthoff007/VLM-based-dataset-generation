"""Other detection and tracking settings for one camera view."""

import pytest
from test_pipeline import FakeDetector, moving_clip, pipeline  # noqa: F401

from perceptra.config import for_view


class Other(FakeDetector):
    pass


def test_a_view_without_changes_keeps_the_settings():
    assert for_view({"a": 1, "by_view": {"top-down": None}}, "top-down") == {"a": 1}


def test_a_view_can_change_some_settings():
    group = {"a": 1, "b": 2, "by_view": {"top-down": {"b": 3}, "eye-level": None}}
    assert for_view(group, "top-down") == {"a": 1, "b": 3}
    assert for_view(group, "eye-level") == {"a": 1, "b": 2}
    assert group["b"] == 2


def test_a_misspelled_setting_or_view_is_refused():
    with pytest.raises(ValueError, match="scoer"):
        for_view({"score": 1, "by_view": {"top-down": {"scoer": 3}}}, "top-down")
    with pytest.raises(ValueError, match="topdown"):
        for_view({"score": 1, "by_view": {"topdown": {"score": 3}}}, "top-down")


def test_the_detector_and_tracker_settings_follow_the_view(pipeline, tmp_path):  # noqa: F811
    first = pipeline.run(moving_clip(tmp_path), view="eye-level")
    rec = first["recording_id"]
    pipeline._detectors |= {"owlv2": Other}
    pipeline.cfg["detect"]["by_view"]["top-down"] = {"model": "owlv2", "weights": "other"}
    assert pipeline.run(moving_clip(tmp_path), view="eye-level")["dataset_version_id"] \
        == first["dataset_version_id"]
    pipeline.cfg["detect"]["by_view"]["eye-level"] = {"model": "owlv2", "weights": "other"}
    pipeline.cfg["track"]["by_view"]["eye-level"] = {"high": 0.3}
    second = pipeline.run(moving_clip(tmp_path), view="eye-level")
    assert second["dataset_version_id"] != first["dataset_version_id"]
    track = pipeline._track_run(rec)
    detect = pipeline.store.one("runs", run_id=track["input_runs"][0])
    assert detect["model"] == "other" and track["settings"]["high"] == 0.3
    assert "by_view" not in detect["settings"] and "by_view" not in track["settings"]
