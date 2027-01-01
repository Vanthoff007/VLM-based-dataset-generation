import importlib.util
from pathlib import Path

import pytest
import yaml
from test_benchmark import clip, label

from perceptra.naming import (
    EMPTY,
    LEFT_OUT,
    MISSED,
    RIGHT,
    SECOND,
    WRONG,
    judge_frames,
    load_frames,
    merge_boxes,
    read_plan,
    report,
    voting,
)

GROUP = ("car", "van", "truck", "bus")
HERE, THERE = (0, 0, 100, 100), (300, 300, 400, 400)


def thing(name, box=HERE, track=None, small=False):
    return {"class_name": name, "box": box, "track_id": track, "score": None, "small": small}


def found(name, box=HERE, score=0.9, track=1):
    return {"class_name": name, "box": box, "score": score, "track_id": track}


def frame(truth, boxes, name="a"):
    return {"clip": name, "truth": truth, "boxes": boxes}


def outcomes(rows):
    return [r["outcome"] for r in rows]


def test_an_object_is_right_wrongly_named_or_missed():
    things, boxes = judge_frames([frame(
        [thing("car"), thing("van", THERE), thing("bus", (600, 0, 700, 50))],
        [found("car"), found("truck", THERE)])], GROUP, 0.5)
    assert outcomes(things) == [RIGHT, WRONG, MISSED]
    assert [t["named"] for t in things] == ["car", "truck", None]
    assert outcomes(boxes) == [RIGHT, WRONG]
    assert boxes[1]["true"] == "van"


def test_the_right_name_wins_over_a_surer_wrong_one():
    things, boxes = judge_frames([frame(
        [thing("car")], [found("truck", score=0.95), found("car", score=0.4)])], GROUP, 0.5)
    assert outcomes(things) == [RIGHT]
    assert outcomes(boxes) == [SECOND, RIGHT]


def test_a_box_with_no_vehicle_under_it_is_empty():
    _, boxes = judge_frames([frame([thing("person")], [found("car"), found("bus", THERE)])],
                            GROUP, 0.5)
    assert outcomes(boxes) == [EMPTY, EMPTY]
    assert [b["true"] for b in boxes] == ["person", None]


def test_boxes_on_ignored_objects_are_left_out_and_such_objects_not_counted():
    things, boxes = judge_frames([frame([thing("van", small=True)], [found("car")])], GROUP, 0.5)
    assert things == []
    assert outcomes(boxes) == [LEFT_OUT]


def test_a_missed_vehicle_may_have_a_box_with_a_name_outside_the_group():
    things, boxes = judge_frames([frame([thing("car")], [found("person")])], GROUP, 0.5)
    assert (things[0]["outcome"], things[0]["outside"]) == (MISSED, "person")
    assert boxes == []


def test_merging_keeps_the_surest_of_overlapping_boxes():
    kept = merge_boxes([found("car", score=0.5), found("truck", score=0.8), found("car", THERE)],
                       0.5)
    assert [(b["class_name"], b["score"]) for b in kept] == [("car", 0.9), ("truck", 0.8)]


def test_the_report_gives_before_after_and_the_most_naming_can_gain():
    frames = [frame([thing("car"), thing("van", THERE)],
                    [found("car", score=0.9), found("truck", score=0.5), found("car", THERE)])]
    r = report(frames, GROUP, 0.5, 32)
    assert r["before"] == {"truth": 2, "tp": 1, "fp": 2, "precision": pytest.approx(1 / 3),
                           "recall": 0.5, "f1": pytest.approx(0.4)}
    assert (r["merged"]["tp"], r["merged"]["fp"]) == (2, 1)
    assert (r["merged_single"]["tp"], r["merged_single"]["fp"]) == (2, 0)
    assert r["pairs"] == 1
    assert r["objects"]["all"] == {"truth": 2, RIGHT: 1, WRONG: 1, MISSED: 0}
    assert r["objects"]["van"] == {"truth": 1, RIGHT: 0, WRONG: 1, MISSED: 0}
    assert r["average"] == {RIGHT: 0.5, WRONG: 0.5, MISSED: 0.0}
    assert r["confusion"]["van"] == {"car": 1}
    assert r["boxes"]["truck"][SECOND] == 1
    # The same numbers with every name right, every object found, or every empty box gone.
    assert r["best"] == {"names": pytest.approx(0.8), "finding": pytest.approx(0.4),
                         "no_empty": pytest.approx(0.4)}


def test_two_boxes_with_the_same_name_are_not_a_pair_of_names():
    r = report([frame([thing("car")], [found("car"), found("car", score=0.5)])], GROUP, 0.5, 32)
    assert r["pairs"] == 0
    assert (r["merged"]["fp"], r["merged_single"]["fp"]) == (1, 0)


def test_wrong_names_large_enough_for_a_classifier_in_the_frame_or_on_the_track():
    small, large = (0, 0, 20, 10), (0, 0, 40, 10)
    frames = [frame([thing("van", small)], [found("car", small, track=1)]),
              frame([], [found("car", large, track=1)]),
              frame([thing("van", small)], [found("car", small, track=2)]),
              frame([thing("van", small)], [found("car", small, track=1)], "another clip")]
    assert report(frames, GROUP, 0.5, 32)["size"] == {"wrong": 3, "in_frame": 0, "on_track": 1}


def test_voting_per_object_mends_a_few_wrong_names_but_not_a_steady_one():
    van, bus = [thing("van", track=5)], [thing("bus", track=6)]
    frames = [frame(van, [found("van", track=1)]), frame(van, [found("van", track=1)]),
              frame(van, [found("car", track=2)]), frame(bus, [found("car", track=3)])]
    assert voting(judge_frames(frames, GROUP, 0.5)[0]) == {
        "boxes": 4, "wrong_boxes": 2, "wrong_boxes_after": 1,
        "objects": 2, "objects_any_wrong": 2, "objects_mostly_wrong": 1,
        "tracks": 3, "tracks_mostly_wrong": 2}


def test_without_true_identities_only_tracks_are_counted():
    frames = [frame([thing("van")], [found("car", track=3)])]
    votes = voting(judge_frames(frames, GROUP, 0.5)[0])
    assert votes["objects"] is None
    assert (votes["tracks"], votes["tracks_mostly_wrong"]) == (1, 1)


def test_an_empty_set_gives_no_shares():
    r = report([frame([], [])], GROUP, 0.5, 32)
    assert r["before"]["precision"] is None
    assert r["average"] is None


@pytest.fixture
def stored(store, tmp_path):
    from perceptra.benchmark import store_clip
    from perceptra.runs import run_stage

    recording_id = store_clip(store, tmp_path, clip(
        [{"class_name": "van", "box": (10, 10, 20, 20)}, {"class_name": None, "box": (0, 0, 5, 5)}],
        count=1))
    frame_id = store.frames(recording_id)[0]["frame_id"]
    rows = [label(frame_id, "car", track_id=1, score=0.9), label(frame_id, "bus", track_id=2),
            label(frame_id, "car", track_id=3, score=0.2)]
    run = run_stage(store, "track", recording_id,
                    lambda run_id: ([{**r, "run_id": run_id, "recording_id": recording_id}
                                     for r in rows], {}), model="test", settings={})
    return store, run["run_id"]


def test_frames_come_from_stored_runs_with_names_counted_as_others(stored):
    store, run_id = stored
    chosen = {"runs": [run_id], "labelled": ["car", "van"], "same": {"van": "car"}, "limit": 0.5}
    frames = load_frames(store, chosen)
    assert [(t["class_name"], t["small"]) for t in frames[0]["truth"] if not t["small"]] == [
        ("car", False)]
    assert sum(t["small"] for t in frames[0]["truth"]) == 1  # not once per class
    assert [(b["class_name"], b["unlabelled"]) for b in frames[0]["boxes"]] == [
        ("car", False), ("bus", True)]


def test_an_unknown_run_is_an_error(stored):
    with pytest.raises(LookupError, match="run_none"):
        load_frames(stored[0], {"runs": ["run_none"], "labelled": ["car"]})


def test_boxes_of_a_class_the_set_has_no_labels_for_count_only_after_merging():
    bus = {**found("bus"), "unlabelled": True}
    r = report([frame([thing("truck")], [bus])], GROUP, 0.5, 32)
    assert (r["before"]["tp"], r["before"]["fp"]) == (0, 0)
    assert r["objects"]["truck"][WRONG] == 1


def test_a_plan_with_unknown_or_missing_keys_is_refused(tmp_path):
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump({"sets": {"x": {"store": "s", "runs": ["r"], "lable": []}}}))
    with pytest.raises(ValueError, match="lable"):
        read_plan(path)
    path.write_text(yaml.safe_dump({"sets": {"x": {"store": "s", "labelled": ["car"]}}}))
    with pytest.raises(ValueError, match="runs"):
        read_plan(path)


@pytest.fixture
def tool():
    script = Path(__file__).parents[1] / "tools" / "naming.py"
    spec = importlib.util.spec_from_file_location("naming_tool", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_tool_stops_when_a_store_is_missing(tool, tmp_path):
    chosen = {"store": str(tmp_path / "gone"), "runs": ["r"], "labelled": ["car"]}
    with pytest.raises(FileNotFoundError, match="gone"):
        tool.score_set(chosen, 0.5, 32)


def test_the_tool_also_counts_vans_as_cars(tool, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(tool, "load_frames",
                        lambda store, chosen, leave_out: asked.append(chosen["same"]) or [])
    monkeypatch.setattr(tool, "report", lambda *args: {})
    tool.score_set({"store": str(tmp_path), "runs": ["r"], "labelled": ["car"],
                    "same": {"pickup": "truck"}}, 0.5, 32)
    assert asked == [{"pickup": "truck"}, {"pickup": "truck", "van": "car"}]
