"""Class proposals from tiles and full frames, with a made-up model."""
import json

import pytest

from perceptra.config import load_config
from perceptra.propose import method_for, propose_classes, propose_together

FRAMES = [{"frame_id": f"f{i}", "recording_id": "rec", "width": 100, "height": 100}
          for i in range(10)]
ROAD = [{"scene": "road", "classes": [{"name": "person", "definition": "a human"},
                                      {"name": "car", "definition": "a vehicle"},
                                      {"name": "bus", "definition": "a big vehicle"}]}]


def settings(**changes):
    base = load_config(None)["propose"]
    view = {"full_frames": 2, "tiled_frames": 3, "tile_share": 0.6}
    return base | {"starter_lists": ROAD, "by_view": {"top-down": view, "unknown": view},
                   **changes}


class Asker:
    """Answers through a function of (question, is it the open question)."""

    def __init__(self, answer):
        self.answer, self.questions = answer, []

    def __call__(self, questions):
        self.questions += questions
        return [{"reply": self.answer(q, q.purpose == "propose")} for q in questions]


def names(*found):
    return json.dumps([{"name": n, "definition": f"a {n}"} for n in found])


def propose(answer, view="top-down", **changes):
    asker = Asker(answer)
    classes, stats = propose_classes(asker, FRAMES, view, settings(**changes))
    return {c["name"]: c for c in classes}, stats, asker.questions


def test_full_frames_and_overlapping_tiles_are_shown_one_at_a_time():
    _, stats, asked = propose(lambda q, _: names("car"))
    assert len(asked) == 2 + 3 * 4
    assert len({q.frame["frame_id"] for q in asked if q.region}) == 3
    assert {q.region for q in asked if q.region} == {
        (0, 0, 60, 60), (40, 0, 100, 60), (0, 40, 60, 100), (40, 40, 100, 100)}
    assert (stats["full_frames"], stats["tiles"]) == (2, 12)


def test_support_counts_tiles_and_distinct_frames():
    found, *_ = propose(lambda q, _: names("car") if not q.region or q.region[0] == 0 else "[]")
    assert found["car"]["support"] == {"tiles": 6, "frames": 5}
    assert found["car"]["source"] == "model"


def test_a_class_seen_only_in_tiles_is_kept():
    found, *_ = propose(lambda q, _: names("person") if q.region else names("car"))
    assert found["person"]["support"] == {"tiles": 12, "frames": 3}


def test_synonyms_and_plurals_become_one_class():
    replies = iter([names("Pedestrian"), names("people"), names("cars"), names("sedan")] * 9)
    found, *_ = propose(lambda q, _: next(replies))
    assert set(found) == {"person", "car"}


def test_a_class_seen_in_one_frame_only_is_dropped_and_recorded():
    found, stats, _ = propose(lambda q, _: names("car", "boat") if q.frame["frame_id"] == "f1"
                              else names("car"))
    assert set(found) == {"car"}
    assert stats["dropped"] == {"boat": {"tiles": 4, "frames": 1}}


def test_the_list_is_cut_to_the_best_supported_classes():
    found, stats, _ = propose(
        lambda q, _: names("tree", "car") if q.region else names("car", "bus"), max_classes=2)
    assert list(found) == ["car", "tree"] and set(stats["dropped"]) == {"bus"}


def test_starter_classes_are_only_added_when_the_model_sees_them():
    def answer(q, is_open):
        return names("car") if is_open else '```json\n["person", "car", "zebra"]\n```'
    found, _, asked = propose(answer, scene="road")
    assert {n: c["source"] for n, c in found.items()} == {"person": "starter", "car": "both"}
    assert found["person"]["definition"] == "a human"
    assert len(asked) == 2 * 14


def test_all_starter_classes_can_be_added_without_looking():
    found, _, asked = propose(lambda q, _: names("car", "dog", "cat"), scene="road",
                              starter="add_all", max_classes=4)
    assert {n: c["source"] for n, c in found.items()} == {
        "person": "starter", "car": "both", "bus": "starter", "cat": "model"}
    assert found["bus"]["support"] == {"tiles": 0, "frames": 0}
    assert all(q.purpose == "propose" for q in asked)


def test_only_keeps_seen_starter_classes_and_records_the_rest():
    def answer(q, is_open):
        return names("car", "traffic light") if is_open else '["person"]'
    found, stats, asked = propose(answer, scene="road", starter="only")
    assert {n: c["source"] for n, c in found.items()} == {"person": "starter", "car": "both"}
    assert set(stats["dropped"]) == {"traffic light"}
    assert len(asked) == 2 * 14


def test_only_does_not_fall_back_to_other_classes():
    with pytest.raises(ValueError, match="no classes"):
        propose(lambda q, is_open: names("tree") if is_open else "[]", scene="road",
                starter="only")


def test_bad_replies_are_counted_and_do_not_stop_the_round():
    found, stats, _ = propose(lambda q, _: "I see a road." if q.region else names("car"))
    assert set(found) == {"car"} and stats["unreadable"] == 12


def test_nothing_found_is_an_error():
    with pytest.raises(ValueError, match="no classes"):
        propose(lambda q, _: "[]")


def test_short_clips_do_not_need_two_frames():
    asker = Asker(lambda q, _: names("car"))
    classes, _ = propose_classes(asker, FRAMES[:1], "top-down", settings())
    assert [c["name"] for c in classes] == ["car"]


@pytest.mark.parametrize("change,problem", [
    ({"scene": "moon"}, "moon"), ({"scene": "road", "starter": "maybe"}, "maybe")])
def test_unknown_choices_are_explained(change, problem):
    with pytest.raises(ValueError, match=problem):
        propose(lambda q, _: names("car"), **change)


def test_frames_can_be_shown_together_in_one_question():
    shown = []

    def answer(frames, prompt):
        shown.append(([f["frame_id"] for f in frames], prompt))
        return names("car", "bus", "tree")
    limits = {"frames": 4, "max_classes": 2, "max_new_tokens": 900}
    classes, stats = propose_together(answer, FRAMES, settings(together=limits))
    assert [ids for ids, _ in shown] == [["f1", "f3", "f6", "f8"]]
    assert "These 4 images" in shown[0][1] and "at most 2" in shown[0][1]
    assert [c["name"] for c in classes] == ["car", "bus"]
    assert stats["classes"] == classes and stats["frames"] == ["f1", "f3", "f6", "f8"]


def test_frames_together_need_frames():
    with pytest.raises(ValueError, match="no frames"):
        propose_together(lambda *_: names("car"), [], settings())


@pytest.mark.parametrize("view,method", [
    ("eye-level", "tiles"), ("high-angle", "together"), ("top-down", "together"),
    ("unknown", "together"), (None, "together")])
def test_each_view_uses_the_method_that_scored_best(view, method):
    assert method_for(view, load_config(None)["propose"]) == method


def test_a_starter_list_needs_the_tiles():
    assert method_for("top-down", {**load_config(None)["propose"], "scene": "road"}) == "tiles"


def test_an_unknown_method_is_explained():
    with pytest.raises(ValueError, match="guess"):
        method_for("top-down", settings(by_view={"top-down": {"method": "guess"}}))
