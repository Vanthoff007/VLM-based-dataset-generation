"""A detector of our own for the classes it knows, beside the general one for the others."""

import json
import logging

import numpy as np
import pytest
from conftest import write_video
from test_pipeline import FakeDetector, bright_square, moving_clip, pipeline  # noqa: F401

from perceptra.specialist import merge_rows, usable_specialist
from perceptra.tiling import Box

SETTINGS = {"views": ["top-down"], "model": "rfdetr", "weights": "models/own",
            "half_precision": True, "score": 0.05}
LOADED = []


class General(FakeDetector):
    """Finds a car and a person."""

    def __init__(self, settings):
        LOADED.append("general")

    def detect(self, images, prompts):
        seen = [Box(10, 10, 30, 30, 0.9, "car"), Box(60, 60, 80, 90, 0.8, "person")]
        return [[box for box in seen if box.label in prompts] for _ in images]


class Own(FakeDetector):
    def __init__(self, settings):
        LOADED.append(("own", settings["weights"], settings["revision"], settings["score"]))

    def detect(self, images, prompts):
        assert prompts == ["car"]
        return [[Box(12, 10, 32, 30, 0.7, "car")] for _ in images]


def trained(outputs, key="k1", classes=("car", "truck")):
    folder = outputs / "models" / "own"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.safetensors").write_bytes(b"weights")
    (folder / "training.json").write_text(json.dumps({"key": key, "classes": list(classes)}))
    return folder


@pytest.fixture
def both(pipeline, tmp_path):  # noqa: F811
    LOADED.clear()
    pipeline.cfg["detect"]["specialist"] = dict(SETTINGS)
    pipeline._detectors = {"llmdet": General, "rfdetr": Own}
    return pipeline


def run(pipe, tmp_path, names, view="top-down"):
    clip = write_video(tmp_path / "a.mp4", [i * 50 for i in range(6)], 128, 96, bright_square)
    first = pipe.run(clip, view=view)
    first["class_file"].write_text(
        "approved: true\nclasses: [" + ", ".join(f"{{name: {n}}}" for n in names) + "]\n")
    LOADED.clear()
    return pipe.run(clip, view=view)


def labels(pipe, result):
    track = pipe._track_run(result["recording_id"])
    return pipe.store.annotations(track["run_id"]), track


def test_each_model_labels_its_own_classes_and_every_label_says_which(both, tmp_path):
    folder = trained(both.outputs)
    found, track = labels(both, run(both, tmp_path, ["car", "person"]))
    made_by = {(a["class_name"], a["model"]) for a in found}
    general = both.cfg["detect"]["weights"]
    assert made_by == {("car", str(folder)), ("person", general)}
    assert LOADED == ["general", ("own", str(folder), "k1", 0.05)]
    detect = both.store.one("runs", run_id=track["input_runs"][0])
    assert detect["settings"]["specialist"]["classes"] == ["car"]


def test_the_exported_labels_name_their_model(both, tmp_path):
    folder = trained(both.outputs)
    result = run(both, tmp_path, ["car", "person"])
    coco = json.loads((both.outputs / "datasets" / result["dataset_version_id"] / "annotations"
                       / "instances_train.json").read_text())
    assert {a["model"] for a in coco["annotations"]} == {
        str(folder), both.cfg["detect"]["weights"]}


def test_the_general_model_is_not_loaded_when_it_has_no_class_to_find(both, tmp_path):
    folder = trained(both.outputs)
    found, track = labels(both, run(both, tmp_path, ["car"]))
    assert LOADED == [("own", str(folder), "k1", 0.05)]
    assert {a["model"] for a in found} == {str(folder)}
    assert both.store.one("runs", run_id=track["input_runs"][0])["model"] == str(folder)


@pytest.mark.parametrize("change", [{"views": []}, {"views": ["high-angle"]}])
def test_the_specialist_stays_out_of_other_views(both, tmp_path, change):
    trained(both.outputs)
    both.cfg["detect"]["specialist"] |= change
    found, track = labels(both, run(both, tmp_path, ["car", "person"]))
    assert LOADED == ["general"] and {a["class_name"] for a in found} == {"car", "person"}
    assert "specialist" not in both.store.one("runs", run_id=track["input_runs"][0])["settings"]


def test_without_weights_the_general_model_finds_everything_and_the_log_says_so(
        both, tmp_path, caplog):
    with caplog.at_level(logging.WARNING, "perceptra"):
        found, _ = labels(both, run(both, tmp_path, ["car", "person"]))
    assert LOADED == ["general"] and {a["class_name"] for a in found} == {"car", "person"}
    assert "models/own" in caplog.text and "docs/detectors.md" in caplog.text


def test_training_the_specialist_again_runs_detection_again(both, tmp_path):
    trained(both.outputs)
    clip = moving_clip(tmp_path)
    first = both.run(clip, view="top-down")
    assert both.run(clip, view="top-down")["dataset_version_id"] == first["dataset_version_id"]
    trained(both.outputs, key="k2")
    assert both.run(clip, view="top-down")["dataset_version_id"] != first["dataset_version_id"]


def test_a_list_without_its_classes_leaves_the_specialist_out(tmp_path):
    trained(tmp_path)
    assert usable_specialist(SETTINGS, "top-down", [{"name": "person"}], tmp_path) is None


def test_an_unknown_view_is_refused(tmp_path):
    with pytest.raises(ValueError, match="topdown"):
        usable_specialist({**SETTINGS, "views": ["topdown"]}, "top-down", [], tmp_path)


def row(name, x, score, frame="f"):
    return {"frame_id": frame, "class_name": name, "score": score, "pass_name": "full",
            "x1": x, "y1": 0.0, "x2": x + 100.0, "y2": 50.0}


def test_two_classes_on_nearly_the_same_box_become_one():
    van, car, person = row("van", 0.0, 0.5), row("car", 2.0, 0.8), row("person", 300.0, 0.3)
    kept = merge_rows([van, person], [car])
    assert sorted(r["class_name"] for r in kept) == ["car", "person"]


def test_boxes_in_different_frames_are_not_merged():
    rows = [row("van", 0.0, 0.5, "f1")], [row("car", 0.0, 0.8, "f2")]
    assert len(merge_rows(*rows)) == 2


def test_numbers_from_numpy_are_accepted():
    assert len(merge_rows([row("van", np.float32(0), 0.5)], [])) == 1


BESIDE = {"model": "owlv2", "weights": "someone/owl", "revision": "r1", "half_precision": True,
          "score": 0.1, "track": {"high": 0.2, "new_track": 0.2}}


class Owl(General):
    def __init__(self, settings):
        LOADED.append(("owl", settings["weights"], settings["revision"], settings["score"]))

    def detect(self, images, prompts):
        seen = [Box(10, 10, 30, 30, 0.9, "car"), Box(60, 60, 80, 90, 0.25, "person")]
        return [[box for box in seen if box.label in prompts] for _ in images]


def test_another_general_model_can_take_the_classes_the_specialist_leaves(both, tmp_path):
    folder = trained(both.outputs)
    both.cfg["detect"]["specialist"]["beside"] = BESIDE
    both._detectors["owlv2"] = Owl
    found, track = labels(both, run(both, tmp_path, ["car", "person"]))
    assert LOADED == [("owl", "someone/owl", "r1", 0.1), ("own", str(folder), "k1", 0.05)]
    assert {(a["class_name"], a["model"]) for a in found} == {
        ("car", str(folder)), ("person", "someone/owl")}  # 0.25 is enough for this model
    usual = both.cfg["track"]
    assert track["settings"]["new_track"] == 0.2
    assert track["settings"]["by_class"] == {
        "car": {"high": usual["high"], "new_track": usual["new_track"]}}


def test_the_other_general_model_is_not_used_without_the_specialist(both, tmp_path):
    both.cfg["detect"]["specialist"]["beside"] = BESIDE
    _, track = labels(both, run(both, tmp_path, ["car", "person"]))
    assert LOADED == ["general"] and "by_class" not in track["settings"]


def test_the_other_general_model_is_not_loaded_when_no_class_is_left(both, tmp_path):
    folder = trained(both.outputs)
    both.cfg["detect"]["specialist"]["beside"] = BESIDE
    _, track = labels(both, run(both, tmp_path, ["car"]))
    assert LOADED == [("own", str(folder), "k1", 0.05)]
    assert track["settings"]["new_track"] == both.cfg["track"]["new_track"]
