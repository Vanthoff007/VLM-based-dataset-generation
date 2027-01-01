"""Our labels against exact ones as training material, on parts of a simulated clip."""

import json

import cv2
import numpy as np
import pytest
from conftest import write_airsim_frames
from test_pipeline import pipeline  # noqa: F401
from test_train import SETTINGS, tiny  # noqa: F401

from perceptra.cli import build_parser
from perceptra.tiling import Box
from perceptra.trial import _labels, score_held_out, training_samples


@pytest.fixture
def clip(pipeline, tmp_path):  # noqa: F811
    folder = write_airsim_frames(tmp_path / "sim", frames=5)
    for i in range(5):
        image = np.full((60, 80, 3), 90, np.uint8)
        image[10:30, 5 + 10 * i:25 + 10 * i] = 230  # where the ground truth has its car
        cv2.imwrite(str(folder / "rgb" / f"{i:06d}.png"), image)
    pipeline.cfg["train"] |= SETTINGS | {"model": "rfdetr", "gap_share": 0.2, "steps": 2}
    return pipeline.run(folder)["recording_id"]


def test_both_kinds_of_labels_give_the_same_frames_and_classes(pipeline, clip, tmp_path):  # noqa: F811
    mapping = tmp_path / "mapping.yaml"
    ours, names, frames = training_samples(pipeline, [clip], "ours", mapping)
    exact, same_names, _ = training_samples(pipeline, [clip], "exact", mapping)
    assert names == same_names and frames == {clip: 3}
    assert [s["path"] for s in ours] == [s["path"] for s in exact]
    assert [len(s["objects"]) for s in ours] == [1, 1, 1]
    assert ours[0]["objects"][0]["box"] == pytest.approx((5, 10, 25, 30))


def test_reduced_frames_and_unknown_labels(pipeline, clip, tmp_path):  # noqa: F811
    pipeline.cfg["export"]["thin"] |= {"image_change": 1.0, "object_change": 0.6,
                                       "class_frames": 0}
    _, _, frames = training_samples(pipeline, [clip], "ours", tmp_path / "m.yaml", thin=True)
    assert frames == {clip: 2}
    with pytest.raises(ValueError, match="unknown labels"):
        training_samples(pipeline, [clip], "mine", tmp_path / "m.yaml")


class Exact:
    def detect(self, images, prompts):
        ys, xs = np.where(images[0].max(axis=2) > 150)
        return [[Box(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.3, "car")]]


def test_only_the_held_out_part_is_scored(pipeline, clip):  # noqa: F811
    [report] = score_held_out(pipeline, Exact(), ["car", "person"], [clip])
    car = report["classes"]["car"]
    assert report["frames"] == 1 and car["truth"] == 1 and car["ap50"] == 1
    assert car["recall"] == 0  # its score is below the one at which recall is given


def test_the_command_trains_scores_and_writes_a_report(pipeline, clip, tiny, tmp_path, capsys):  # noqa: F811
    args = build_parser().parse_args(["train", "trial", clip, "--labels", "exact",
                                      "--mapping", str(tmp_path / "m.yaml")])
    assert args.function(pipeline, args) == 0
    assert "SIMULATED" in capsys.readouterr().out
    report = json.loads((pipeline.outputs / "models" / "trial" / "scores.json").read_text())
    assert report["labels"] == "exact" and report["scores"][0]["frames"] == 1


def test_only_labels_that_pass_the_checks_can_be_used(pipeline, clip, tmp_path):  # noqa: F811
    recording_id, mapping = clip, tmp_path / "mapping.yaml"
    checks = pipeline.store.checks(pipeline.check(recording_id)["run_id"])
    names = ["car"]
    every, _ = _labels(pipeline, recording_id, "ours", mapping, names)
    passed, _ = _labels(pipeline, recording_id, "passed", mapping, names)
    assert [a["annotation_id"] for a in passed] == [
        a["annotation_id"] for a in every if checks[a["annotation_id"]]["status"] == "passed"]
