"""A small detector with public weights for the common classes, beside the general one."""

import pytest
from test_pipeline import FakeDetector, pipeline  # noqa: F401
from test_specialist import General, labels, run

from perceptra.config import load_config
from perceptra.specialist import usable_common
from perceptra.tiling import Box

SETTINGS = {"views": ["high-angle"], "model": "rfdetr", "weights": "someone/small",
            "revision": "abc", "side": 64, "classes": ["car", "person"], "half_precision": True,
            "score": 0.05, "mode": "tiled", "rest_mode": "full",
            "not_alone": [],
            "track": {"high": 0.5, "new_track": 0.5}}
ASKED = []


class Counting(General):
    def detect(self, images, prompts):
        ASKED.append(("general", tuple(prompts)))
        return [[Box(40, 40, 50, 50, 0.9, "van")] if "van" in prompts else [] for _ in images]


class Unsure(General):
    def detect(self, images, prompts):
        return [[Box(40, 40, 50, 50, 0.4, "van")] if "van" in prompts else [] for _ in images]


class Common(FakeDetector):
    def __init__(self, settings):
        self.settings = settings

    def detect(self, images, prompts):
        ASKED.append(("common", tuple(prompts), self.settings["weights"],
                      self.settings["revision"], self.settings["side"]))
        seen = [Box(10, 10, 30, 30, 0.9, "car"), Box(40, 4, 50, 24, 0.4, "person")]
        return [[box for box in seen if box.label in prompts] for _ in images]


@pytest.fixture
def both(pipeline):  # noqa: F811
    ASKED.clear()
    pipeline.cfg["detect"]["common"] = {**SETTINGS, "track": dict(SETTINGS["track"])}
    pipeline.cfg["detect"]["tile_size"] = 64
    pipeline._detectors = {"llmdet": Counting, "rfdetr": Common}
    return pipeline


def test_the_general_model_sees_only_full_frames_when_the_common_one_helps(both, tmp_path):
    found, track = labels(both, run(both, tmp_path, ["car", "van"], "high-angle"))
    assert {(a["class_name"], a["model"]) for a in found} == {
        ("car", "someone/small"), ("van", both.cfg["detect"]["weights"])}
    last = [a for a in ASKED if a[1] == ("car", "van")]
    small = [a for a in ASKED if a[:2] == ("common", ("car",))]
    frames = len(both.store.frames(track["recording_id"], sampled_only=True))
    assert len(last) == frames and len(small) > frames
    assert small[0][2:] == ("someone/small", "abc", 64)


def test_the_general_model_is_left_out_when_every_class_is_common(both, tmp_path):
    _, track = labels(both, run(both, tmp_path, ["car", "person"], "high-angle"))
    assert not [a for a in ASKED if a[:2] == ("general", ("car", "person"))]
    assert both.store.one("runs", run_id=track["input_runs"][0])["model"] == "someone/small"


def test_tracks_start_at_the_scores_that_suit_the_common_detector(both, tmp_path):
    found, track = labels(both, run(both, tmp_path, ["car", "person"], "high-angle"))
    assert {a["class_name"] for a in found} == {"car"}
    assert track["settings"]["new_track"] == 0.5


def test_each_detector_keeps_its_own_tracker_limits_in_one_clip(both, tmp_path):
    both.cfg["detect"]["common"]["classes"] = ["person"]  # found with 0.4, below its limit of 0.5
    both._detectors["llmdet"] = Unsure
    found, track = labels(both, run(both, tmp_path, ["person", "van"], "high-angle"))
    assert {a["class_name"] for a in found} == {"van"}  # 0.4 is enough for the general model
    assert track["settings"]["new_track"] == both.cfg["track"]["new_track"]
    assert track["settings"]["by_class"] == {"person": {"high": 0.5, "new_track": 0.5}}


def test_other_views_keep_the_general_model_and_its_tracker_limits(both, tmp_path):
    _, track = labels(both, run(both, tmp_path, ["car", "van"], "eye-level"))
    assert {a[0] for a in ASKED if a[1] == ("car", "van")} == {"general"}
    assert track["settings"]["new_track"] == both.cfg["track"]["new_track"]


def test_a_list_without_common_classes_leaves_it_out():
    assert usable_common(SETTINGS, "high-angle", [{"name": "van"}]) is None


SAME = [{"name": "person", "also": ["pedestrian", "cyclist"]}]


def test_a_pedestrian_on_the_list_is_a_person_for_the_detector(both, tmp_path):
    both.cfg["detect"]["common"]["track"] = {"high": 0.3, "new_track": 0.3}
    found, _ = labels(both, run(both, tmp_path, ["car", "pedestrian"], "high-angle"))
    assert {a["class_name"] for a in found} == {"car", "pedestrian"}
    assert [a for a in ASKED if a[:2] == ("common", ("car", "person"))]
    assert not [a for a in ASKED if a[:2] == ("general", ("car", "pedestrian"))]


@pytest.mark.parametrize("names", [["person", "pedestrian"], ["pedestrian", "person"]])
def test_only_one_name_on_the_list_can_stand_for_a_class(names):
    used = usable_common(SETTINGS, "high-angle", [{"name": n} for n in names], SAME)
    assert used["classes"] == ["person"] and "known_as" not in used


def test_of_two_other_names_the_first_is_used():
    names = [{"name": "cyclist"}, {"name": "pedestrian"}]
    assert usable_common(SETTINGS, "high-angle", names, SAME)["known_as"] == {"cyclist": "person"}


def test_an_unknown_view_is_an_error():
    with pytest.raises(ValueError, match="detect.common.views"):
        usable_common({**SETTINGS, "views": ["high"]}, "high-angle", [])


def test_the_defaults_name_a_fixed_version_of_the_weights():
    cfg = load_config(None)["detect"]["common"]
    assert len(cfg["revision"]) == 40 and cfg["side"] % 32 == 0


def test_the_general_model_is_not_run_for_vans_alone_and_the_log_says_so(both, tmp_path, caplog):
    both.cfg["detect"]["common"]["not_alone"] = ["van"]
    with caplog.at_level("WARNING", "perceptra"):
        found, _ = labels(both, run(both, tmp_path, ["car", "van"], "high-angle"))
    assert {a["class_name"] for a in found} == {"car"}
    assert not [a for a in ASKED if a[:2] == ("general", ("car", "van"))]
    assert "van" in caplog.text and "detect.common.not_alone" in caplog.text


def test_vans_are_looked_for_when_another_class_needs_the_general_model_anyway(both, tmp_path):
    both.cfg["detect"]["common"]["not_alone"] = ["van"]
    found, _ = labels(both, run(both, tmp_path, ["car", "van", "dog"], "high-angle"))
    assert {a["class_name"] for a in found} == {"car", "van"}
