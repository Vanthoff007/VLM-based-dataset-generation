"""Scoring the class check against simulated ground truth, on hand-made numbers."""

import json

import cv2
import numpy as np
import pytest
from conftest import write_airsim_frames
from test_classcheck import Doubter
from test_pipeline import pipeline  # noqa: F401

from perceptra.cli import build_parser
from perceptra.scorecheck import (
    MIXED,
    NOTHING,
    SMALL,
    compare_labels,
    judge_checks,
    score_class_check,
    score_duplicates,
    true_tracks,
)

SAME = {"car": "car", "truck": "truck", "bus": "bus", "person": "person"}


def truth(name, x, track=1, small=False):
    return {"class_name": name, "box": (x, 0, x + 10, 10), "track_id": track, "score": None,
            "small": small}


def label(track, frame, name="car", x=0):
    return {"annotation_id": f"{track}-{frame}", "track_id": track, "frame_id": frame,
            "class_name": name, "score": 0.9, "kind": "track",
            "x1": float(x), "y1": 0.0, "x2": float(x + 10), "y2": 10.0}


def result(track, name, verdict, suggested=None, duplicate_of=None, undecided=()):
    return {"track_id": track, "class_name": name, "labels": 1, "votes": [verdict] * 3,
            "verdict": verdict, "suggested": suggested, "duplicate_of": duplicate_of,
            "undecided_with": list(undecided)}


# --- what a track really is

def test_a_track_is_what_most_of_its_labels_cover():
    frames = {"a": [truth("bus", 0, 5)], "b": [truth("bus", 0, 5)], "c": [truth("car", 0, 6)]}
    real = true_tracks(frames, [label(1, f) for f in "abc"], 0.5)
    assert real[1] == {"class": "bus", "object": 5}


def test_a_track_over_background_is_nothing():
    assert true_tracks({"a": [truth("car", 90)]}, [label(1, "a")], 0.5)[1]["class"] == NOTHING


def test_a_track_without_a_majority_is_mixed():
    frames = {"a": [truth("bus", 0, 5)], "b": [truth("car", 0, 6)]}
    real = true_tracks(frames, [label(1, "a"), label(1, "b")], 0.5)
    assert real[1] == {"class": MIXED, "object": None}


def test_objects_too_small_to_count_do_not_decide():
    frames = {"a": [truth("bus", 0, 5, small=True)], "b": [truth("car", 0, 6)]}
    real = true_tracks(frames, [label(1, "a"), label(1, "b"), label(2, "a")], 0.5)
    assert real[1]["class"] == "car" and real[2] == {"class": SMALL, "object": None}


def test_the_best_overlapping_object_counts_whatever_its_class():
    frames = {"a": [truth("person", 4, 7), truth("motorcycle", 1, 8)]}
    assert true_tracks(frames, [label(1, "a", "person")], 0.5)[1]["class"] == "motorcycle"


# --- how the check did

def outcome(track, name, real, verdict, **more):
    counts = judge_checks([result(track, name, verdict, **more)],
                          {track: {"class": real, "object": 1}}, SAME)
    return {k for k, v in counts.items() if v and k != "tracks"}


@pytest.mark.parametrize(("name", "real", "verdict", "more", "expected"), [
    ("bus", "car", "car", {"suggested": "car"}, {"wrong", "wrong_caught", "suggested_right"}),
    ("bus", "car", "truck", {"suggested": "truck"},
     {"wrong", "wrong_caught", "suggested_wrong"}),
    ("bus", NOTHING, "not an object", {}, {"wrong", "wrong_caught"}),
    ("bus", "car", "bus", {}, {"wrong", "wrong_missed"}),
    ("bus", "car", "unclear", {}, {"wrong", "wrong_unclear"}),
    ("car", "car", "truck", {"suggested": "truck"},
     {"right", "right_doubted", "suggested_wrong"}),
    ("car", "car", "car", {}, {"right", "right_kept"}),
    ("car", "car", "unclear", {}, {"right", "right_unclear"}),
    ("car", "car", "too small to check", {}, {"not_asked"}),
    ("car", "car", "only seen cut off by the edge", {}, {"not_asked"}),
    ("car", MIXED, "truck", {}, {"no_true_class"}),
    ("car", SMALL, "truck", {}, {"no_true_class"}),
])
def test_each_track_is_counted_once(name, real, verdict, more, expected):
    assert outcome(1, name, real, verdict, **more) == expected


def test_a_person_on_a_bike_is_a_case_of_its_own():
    assert outcome(1, "person", "motorcycle", "person") == {"rider"}
    assert outcome(1, "person", "bicycle", "not an object") == {"rider"}
    assert outcome(1, "bus", "motorcycle", "bus") == {"wrong", "wrong_missed"}


def test_a_mapped_name_is_compared_by_its_ground_truth_class():
    counts = judge_checks([result(1, "pedestrian", "pedestrian")],
                          {1: {"class": "person", "object": 1}}, {"pedestrian": "person"})
    assert counts["right_kept"] == 1


# --- duplicates

def test_duplicates_are_right_if_the_tracks_share_one_object():
    tracks = [result(1, "car", "car"), result(2, "truck", "car", "car", duplicate_of=1),
              result(3, "bus", "unclear", undecided=[4]),
              result(4, "car", "unclear", undecided=[3])]
    real = {1: {"class": "car", "object": 5}, 2: {"class": "car", "object": 5},
            3: {"class": "bus", "object": 6}, 4: {"class": "car", "object": 7}}
    assert score_duplicates(tracks, real, SAME) == {
        "marked": 1, "marked_right": 1, "kept_class_right": 1, "undecided": 2,
        "undecided_right": 0}


# --- the labels before and after

def test_removing_and_renaming_labels_changes_the_scores():
    frames = {"a": [truth("car", 0, 1), truth("bus", 50, 2)]}
    labels = [label(1, "a", "car"), label(2, "a", "truck", x=50), label(3, "a", "truck", x=90)]
    status = {"1-a": "passed", "2-a": "doubtful", "3-a": "doubtful"}
    report = compare_labels(frames, labels, status, {2: "bus"}, SAME, 0.5, 0.5)
    assert report["before"]["truck"]["fp"] == 2 and report["before"]["bus"]["tp"] == 0
    assert "truck" not in report["without_doubtful"]
    assert report["without_doubtful"]["car"]["tp"] == 1
    assert report["with_suggestions"]["bus"]["tp"] == 1
    assert report["with_suggestions"]["truck"]["fp"] == 1


def test_all_labels_together_are_counted():
    frames = {"a": [truth("car", 0, 1)]}
    labels = [label(1, "a", "car"), label(2, "a", "truck", x=90)]
    status = {"1-a": "passed", "2-a": "doubtful"}
    report = compare_labels(frames, labels, status, {}, SAME, 0.5, 0.5)
    assert report["before"]["all"] == {"truth": 1, "tp": 1, "fp": 1, "precision": 0.5, "recall": 1.0}
    assert report["without_doubtful"]["all"]["precision"] == 1.0


def test_a_stored_check_is_scored_from_the_command_line(pipeline, tmp_path, capsys):  # noqa: F811
    pipeline._vlms = {"qwen": Doubter}
    pipeline.cfg["class_check"] |= {"min_side": 5}
    Doubter.calls, Doubter.stop_after = 0, None
    clip = write_airsim_frames(tmp_path / "sim", frames=5)
    for i in range(5):
        image = np.full((60, 80, 3), 90, np.uint8)
        image[10:30, 5 + 10 * i:25 + 10 * i] = 230  # where the ground truth has its car
        cv2.imwrite(str(clip / "rgb" / f"{i:06d}.png"), image)
    rec = pipeline.run(clip)["recording_id"]
    pipeline.check_classes(rec)
    asked, out = Doubter.calls, tmp_path / "report.json"

    args = build_parser().parse_args(["score-checks", rec, "--json", str(out),
                                      "--mapping", str(tmp_path / "mapping.yaml")])
    assert args.function(pipeline, args) == 0

    assert "SIMULATED" in capsys.readouterr().out and Doubter.calls == asked
    [report] = json.loads(out.read_text())
    assert report["checks"]["tracks"] == len(report["tracks"]) == 1
    assert report["tracks"][0]["true_class"] == "car" and report["checks"]["right_doubted"] == 1


def test_a_clip_without_ground_truth_is_refused(pipeline, tmp_path):  # noqa: F811
    run = {"run_id": "r", "recording_id": "nowhere", "input_runs": ["t"]}
    with pytest.raises(ValueError, match="no simulated ground truth"):
        score_class_check(pipeline.store, run, tmp_path / "mapping.yaml", 0.5)
