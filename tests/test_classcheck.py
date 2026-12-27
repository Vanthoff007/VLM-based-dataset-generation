"""The class check on tracked objects, with a made-up model. No weights are loaded."""
import json
import re

import numpy as np
import pytest
from test_pipeline import FakeModel, moving_clip, pipeline  # noqa: F401

from perceptra.classcheck import (
    NOT_OBJECT,
    UNCLEAR,
    check_classes,
    pick_crops,
    read_answer,
    relabelled,
    vote,
)
from perceptra.config import load_config
from perceptra.duplicates import find_duplicates

FRAMES = [{"frame_id": f"f{i:02d}", "recording_id": "rec", "width": 400, "height": 300,
           "frame_index": i} for i in range(12)]
CLASSES = [{"name": "car"}, {"name": "truck"}, {"name": "bus"}]


def settings(**changes):
    return load_config(None)["class_check"] | {"min_side": 32} | changes


def label(track, i, name="car", x=100, size=60, kind="track"):
    return {"annotation_id": f"{track}-{i}", "track_id": track, "frame_id": f"f{i:02d}",
            "recording_id": "rec", "class_name": name, "kind": kind, "score": 0.9,
            "x1": float(x), "y1": 100.0, "x2": float(x + size), "y2": 100.0 + size}


def track(number, name="car", frames=range(12), **more):
    return [label(number, i, name, **more) for i in frames]


def read(frame):
    return np.full((frame["height"], frame["width"], 3), 90, np.uint8)


def say(name):
    return json.dumps({"answer": name})


def options(question):
    return re.findall(r"^- (.+)$", question.prompt, re.MULTILINE)


class Asker:
    def __init__(self, answer):
        self.answer, self.questions = answer, []

    def __call__(self, questions):
        self.questions += questions
        return [{"answer_id": f"ans{i}", "reply": self.answer(q, i)}
                for i, q in enumerate(questions)]


def run(labels, answer, view="eye-level", **changes):
    asker = Asker(answer)
    rows, stats = check_classes(asker, labels, FRAMES, read, CLASSES, view,
                                settings(**changes), "run")
    return ({r["annotation_id"]: r for r in rows}, {t["track_id"]: t for t in stats["tracks"]},
            stats, asker.questions)


# --- crops

def picked(labels, **changes):
    return pick_crops(labels, {f["frame_id"]: f for f in FRAMES}, lambda a: 1.0,
                      settings(**changes))


def test_crops_come_from_different_moments():
    crops, why = picked(track(1))
    assert why is None and [c["frame_id"] < "f04" for c in crops] == [True, False, False]
    assert crops[1]["frame_id"] in ("f04", "f05", "f06", "f07") and crops[2]["frame_id"] > "f07"


def test_the_largest_and_then_the_sharpest_crop_wins():
    labels = track(1, frames=range(4))
    labels[2] |= {"x2": 200.0, "y2": 200.0}
    assert picked(labels, crops=1, candidates=1)[0][0]["frame_id"] == "f02"
    found, _ = pick_crops(labels, {f["frame_id"]: f for f in FRAMES},
                          lambda a: a["frame_id"] == "f03", settings(crops=1, candidates=4))
    assert found[0]["frame_id"] == "f03"


def test_boxes_cut_off_by_the_edge_are_not_used():
    labels = track(1, frames=range(2)) + track(1, frames=range(2, 12), x=0)
    assert {c["frame_id"] for c in picked(labels)[0]} == {"f00", "f01"}
    assert picked(track(1, x=0)) == ([], "only seen cut off by the edge")


def test_tiny_objects_are_not_shown_to_the_model():
    rows, tracks, stats, asked = run(track(1, size=31), lambda q, i: say("car"))
    assert not asked and tracks[1]["verdict"] == "too small to check"
    assert {r["status"] for r in rows.values()} == {"not_checked"}
    assert rows["1-0"]["reasons"][0]["detail"] == "too small to check"
    assert stats["not_checked"] == 12


# --- questions and answers

def test_the_question_does_not_reveal_the_label_and_is_the_same_every_time():
    *_, asked = run(track(1), lambda q, i: say("car"))
    *_, again = run(track(1), lambda q, i: say("car"))
    *_, as_truck = run(track(1, "truck"), lambda q, i: say("car"))
    assert [q.prompt for q in asked] == [q.prompt for q in again] == [q.prompt for q in as_truck]
    assert all(set(options(q)) == {"car", "truck", "bus", NOT_OBJECT, UNCLEAR} for q in asked)


def test_the_order_of_the_options_changes_between_questions():
    labels = [a for n in range(6) for a in track(n, x=60 * n + 5, size=50)]
    *_, asked = run(labels, lambda q, i: say("car"))
    assert len({tuple(options(q)) for q in asked}) > 6


def test_the_crop_shows_a_little_context_inside_the_frame():
    *_, asked = run(track(1, x=340, size=50), lambda q, i: say("car"), context=0.5)
    assert asked[0].region == (315, 75, 400, 175)


@pytest.mark.parametrize("reply,answer", [
    ('{"answer": "truck"}', "truck"),
    ('It is:\n```json\n{"answer": "Truck"}\n```', "truck"),
    ('{"answer": "not an object"}', NOT_OBJECT),
    ('{"answer": "unclear"}', UNCLEAR),
    ("truck", None),
    ('{"answer": "tram"}', None),
    ('{"answer": ["car"]}', None),
    ('{"answer": "car"} or {"answer": "bus"}', None),
    ('{"answer": "car', None),
    ("", None),
])
def test_only_an_allowed_answer_in_the_fixed_format_counts(reply, answer):
    assert read_answer(reply, ["car", "truck", "bus", NOT_OBJECT, UNCLEAR]) == answer


@pytest.mark.parametrize("votes,winner", [
    (["car", "car", "bus"], "car"), (["car", "bus", "truck"], UNCLEAR), (["car", "bus"], UNCLEAR),
    (["car"], "car"), (["car", UNCLEAR, UNCLEAR], UNCLEAR), ([], UNCLEAR)])
def test_the_majority_wins_and_a_tie_is_unclear(votes, winner):
    assert vote(votes) == winner


# --- verdicts

def test_agreement_passes_and_disagreement_marks_the_whole_track_doubtful():
    labels = track(1) + track(2, "truck", x=250)
    rows, tracks, stats, _ = run(labels, lambda q, i: say("car"))
    assert rows["1-0"]["status"] == "passed" and rows["1-0"]["reasons"] == []
    assert {rows[f"2-{i}"]["status"] for i in range(12)} == {"doubtful"}
    assert tracks[2]["suggested"] == "car" and tracks[1]["suggested"] is None
    assert tracks[2]["answers"] == ["ans3", "ans4", "ans5"]
    assert "car" in rows["2-0"]["reasons"][0]["detail"]
    assert (stats["passed"], stats["doubtful"]) == (12, 12)


def test_not_an_object_is_doubtful_without_a_suggestion():
    rows, tracks, *_ = run(track(1), lambda q, i: say(NOT_OBJECT))
    assert rows["1-0"]["status"] == "doubtful" and tracks[1]["suggested"] is None


def test_bad_model_output_counts_as_unclear_and_doubts_nothing():
    rows, tracks, stats, _ = run(track(1), lambda q, i: "beep" if i else say("bus"))
    assert tracks[1]["verdict"] == UNCLEAR and tracks[1]["votes"] == ["bus", UNCLEAR, UNCLEAR]
    assert rows["1-0"]["status"] == "not_checked" and stats["unreadable"] == 2


def test_labels_a_person_corrected_are_left_alone():
    labels = track(1, frames=range(6)) + track(1, "bus", range(6, 12), kind="review_corrected")
    rows, _, _, asked = run(labels, lambda q, i: say("truck"))
    assert set(rows) == {f"1-{i}" for i in range(6)}
    assert {q.frame["frame_id"] for q in asked} <= {f"f0{i}" for i in range(6)}
    everything_reviewed = track(3, kind="review_confirmed")
    assert run(everything_reviewed, lambda q, i: say("truck"))[0] == {}


# --- duplicates

def pairs(labels, **changes):
    return find_duplicates(labels, FRAMES, settings(**changes))


def test_two_tracks_of_different_classes_on_one_object_are_duplicates():
    assert pairs(track(1) + track(2, "truck", x=105)) == [[1, 2]]
    assert pairs(track(1) + track(2, "truck", x=250)) == []
    assert pairs(track(1) + track(2, "car", x=105)) == []  # not this check's subject


def test_tracks_that_take_turns_on_one_object_are_duplicates():
    # The detector keeps one box per object in a frame, so the two tracks share no frame.
    assert pairs(track(1, frames=range(0, 12, 2))
                 + track(2, "truck", frames=range(1, 12, 2))) == [[1, 2]]


def test_tracks_at_different_times_or_only_passing_by_are_not_duplicates():
    assert pairs(track(1, frames=range(6)) + track(2, "truck", frames=range(6, 12))) == []
    passing = [label(2, i, "truck", x=60 * i - 200) for i in range(12)]
    assert pairs(track(1) + passing) == []


def test_a_rider_and_a_motorcycle_are_two_objects():
    assert pairs(track(1, "person") + track(2, "motorcycle", x=105)) == []


def test_the_check_decides_which_duplicate_fits():
    labels = track(1) + track(2, "truck", x=105)
    rows, tracks, *_ = run(labels, lambda q, i: say("car"))
    assert rows["1-0"]["status"] == "passed" and tracks[1]["duplicate_of"] is None
    assert tracks[2]["duplicate_of"] == 1
    assert [r["check"] for r in rows["2-0"]["reasons"]] == ["class_check", "duplicate"]
    assert len(rows) == 24  # nothing is deleted


def test_duplicates_the_check_cannot_decide_are_all_doubtful():
    labels = track(1) + track(2, "truck", x=105)
    rows, *_ = run(labels, lambda q, i: say(UNCLEAR))
    assert {r["status"] for r in rows.values()} == {"doubtful"}
    assert "does not show which class fits" in rows["1-0"]["reasons"][-1]["detail"]


# --- suggestions

def test_suggestions_change_the_class_but_never_add_a_second_box_of_it():
    labels = track(1, frames=range(6)) + track(2, "truck", x=102)
    changed = {a["annotation_id"]: a["class_name"]
               for a in relabelled(labels, {2: "car"}, same_iou=0.5)}
    assert changed == {f"2-{i}": "car" for i in range(6, 12)}


def test_suggestions_never_touch_labels_a_person_corrected():
    assert relabelled(track(1, kind="review_corrected"), {1: "bus"}, same_iou=0.5) == []


# --- in the pipeline

class Doubter(FakeModel):
    """Proposes a car and a bus, then calls every crop a bus."""
    calls, stop_after = 0, None

    def ask(self, image, prompt):
        if "Choose exactly one" not in prompt:
            return '[{"name": "car", "definition": ""}, {"name": "bus", "definition": ""}]'
        if Doubter.stop_after == Doubter.calls:
            raise KeyboardInterrupt
        Doubter.calls += 1
        return say("bus")


@pytest.fixture
def doubted(pipeline, tmp_path):  # noqa: F811
    pipeline._vlms = {"qwen": Doubter}
    pipeline.cfg["class_check"] |= {"min_side": 10, "save_every": 1}
    Doubter.calls, Doubter.stop_after = 0, None
    return pipeline, pipeline.run(moving_clip(tmp_path), view="eye-level")


def test_a_normal_run_does_not_ask_about_tracks(doubted):
    assert Doubter.calls == 0 and doubted[1]["labels"] == {"bus": 8}


def names_of(pipe, version):
    return {a["class_name"] for a in pipe.store.dataset_annotations(version)}


@pytest.fixture
def wrong_label(doubted):
    """The same clip with the class list in another order, so that the detector says car."""
    pipe, first = doubted
    path = first["class_file"]
    path.write_text("classes: [{name: car}, {name: bus}]\n")
    return pipe, pipe.run(pipe_clip(pipe), view="eye-level")


def pipe_clip(pipe):
    return pipe.work.parent / "a.mp4"


def test_the_check_only_adds_records_and_reaches_the_quality_check(wrong_label):
    pipe, first = wrong_label
    rec = first["recording_id"]
    assert names_of(pipe, first["dataset_version_id"]) == {"car"}
    run_row = pipe.check_classes(rec)
    assert run_row["stats"]["doubtful"] == 8 and Doubter.calls == 3
    assert pipe.finish(rec)["dataset_version_id"] == first["dataset_version_id"]
    quality = pipe.check(rec)
    assert quality["stats"]["doubtful"] == 8 and run_row["run_id"] in quality["input_runs"]
    assert quality["stats"]["not_examined"] == 0
    assert pipe.finish(rec, labels="passed")["labels"] == {}
    answers = [a for a in pipe.store.rows("answers") if a["purpose"] == "class_check"]
    assert {a["answer_id"] for a in answers} == set(run_row["stats"]["tracks"][0]["answers"])
    assert all(a["picture"]["region"] and a["annotation_id"] for a in answers)


def test_an_interrupted_check_goes_on_where_it_stopped(wrong_label):
    pipe, first = wrong_label
    Doubter.stop_after = 2
    with pytest.raises(KeyboardInterrupt):
        pipe.check_classes(first["recording_id"])
    assert pipe.store.rows("runs", stage="class_check") == []
    Doubter.stop_after = None
    pipe.check_classes(first["recording_id"])
    assert Doubter.calls == 3
    pipe.check_classes(first["recording_id"])
    assert Doubter.calls == 3


def test_changing_labels_is_off_by_default_and_makes_new_records(wrong_label):
    pipe, first = wrong_label
    rec = first["recording_id"]
    assert pipe.cfg["class_check"]["apply"] is False
    track_run = pipe._track_run(rec)["run_id"]
    before = pipe.store.annotations(track_run)
    pipe.cfg["class_check"]["apply"] = True
    changed = pipe.finish(rec)
    assert changed["labels"] == {"bus": 8} and changed["problems"] == []
    assert pipe.store.annotations(track_run) == before
    pipe.cfg["class_check"]["apply"] = False
    assert pipe.finish(rec)["dataset_version_id"] == first["dataset_version_id"]


def test_the_check_can_be_part_of_every_run(pipeline, tmp_path):  # noqa: F811
    pipeline._vlms = {"qwen": Doubter}
    pipeline.cfg["class_check"] |= {"in_run": True, "min_side": 10}
    Doubter.calls, Doubter.stop_after = 0, None
    result = pipeline.run(moving_clip(tmp_path), view="eye-level")
    assert Doubter.calls == 3 and result["quality"]["passed"] == 8


def test_the_command_exists():
    from perceptra.cli import build_parser

    assert build_parser().parse_args(["check-classes", "rec_1"]).recording == "rec_1"
