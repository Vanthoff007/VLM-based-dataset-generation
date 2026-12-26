"""Each check on small hand-made tracks. Boxes are squares given by centre and side."""
import pytest

from perceptra.config import load_config
from perceptra.quality import CHECKS, check_labels, check_recording

FRAMES = [{"frame_id": f"f{i}", "width": 1000, "height": 1000} for i in range(20)]


def label(track, frame, cls="car", side=50.0, x=300.0, y=300.0, score=0.5):
    return {"annotation_id": f"{track}-{frame}", "frame_id": f"f{frame}", "track_id": track,
            "recording_id": "rec", "class_name": cls, "score": score, "x1": x - side / 2,
            "y1": y - side / 2, "x2": x + side / 2, "y2": y + side / 2}


def track(number, frames=range(10), **more):
    return [label(number, i, **more) for i in frames]


def found(labels, *use, detections=(), view="top-down", **changes):
    settings = {**load_config(None)["check"], "use": list(use), **changes}
    reasons = check_labels(labels, list(detections), FRAMES, view, settings)
    return {k: [r["check"] for r in v] for k, v in reasons.items() if v}


CARS = track(1, x=100) + track(2, x=200) + track(3, x=400)


def test_a_better_scored_box_of_another_class_makes_a_label_doubtful():
    bus = track(9, cls="bus", x=700, score=0.3)
    rival = [label(50, 4, cls="car", x=702, score=0.6)]
    assert found(bus, "conflict", detections=rival + bus) == {"9-4": ["conflict"]}


def test_a_weaker_or_distant_box_of_another_class_is_no_conflict():
    bus = track(9, cls="bus", x=700, score=0.5)
    others = [label(50, 4, x=702, score=0.3), label(51, 5, x=800, score=0.9)]
    assert found(bus, "conflict", detections=others) == {}


def test_a_track_often_seen_as_another_class_is_doubtful_as_a_whole():
    bus = track(9, cls="bus", x=700, score=0.3)
    rivals = [label(50, i, x=700, score=0.6) for i in range(4)]
    result = found(bus, "class_change", detections=rivals)
    assert result == {f"9-{i}": ["class_change"] for i in range(10)}
    assert found(bus, "class_change", detections=rivals[:1]) == {}


def test_a_track_whose_own_class_varies_is_doubtful():
    mixed = track(9, range(5)) + track(9, range(5, 8), cls="truck")
    assert len(found(mixed, "class_change")) == 8


def test_a_track_continued_by_another_class_is_doubtful_on_both_sides():
    pair = track(8, range(5), cls="truck") + track(9, range(6, 10), cls="car")
    assert len(found(pair, "handover")) == 9
    apart = track(8, range(5), cls="truck") + track(9, range(6, 10), cls="car", x=800)
    assert found(apart, "handover") == {}


def test_short_and_flickering_tracks():
    assert len(found(track(1, range(3)), "short", short_labels=5)) == 3
    assert found(track(1, range(5)), "short", short_labels=5) == {}
    assert len(found(track(1, range(0, 20, 3)), "flicker", flicker_share=0.5)) == 7
    assert found(track(1), "flicker", flicker_share=0.5) == {}


def test_only_the_label_with_the_sudden_size_is_doubtful():
    labels = track(1)
    labels[5] = label(1, 5, side=100)
    assert found(labels, "size_jump", jump_ratio=1.8) == {"1-5": ["size_jump"]}


def test_steady_growth_is_not_a_jump():
    labels = [label(1, i, side=40 * 1.15**i, x=500, y=500) for i in range(10)]
    assert found(labels, "size_jump", jump_ratio=1.8) == {}


def test_a_box_cut_by_the_frame_edge_is_not_a_jump():
    labels = track(1, x=40)
    labels[5] = {**label(1, 5), "x1": 0.0, "x2": 12.0}
    assert found(labels, "size_jump", jump_ratio=1.8) == {}


RULES = [{"class": "bus", "than": "car", "min": 1.5, "max": 4.0},
         {"class": "pedestrian", "than": "car", "max": 0.4}]


def test_a_bus_the_size_of_the_cars_is_doubtful():
    labels = CARS + track(9, cls="bus", x=700, side=55) + track(10, cls="bus", x=850, side=130)
    assert found(labels, "relative_size", size_rules=RULES) == {
        f"9-{i}": ["relative_size"] for i in range(10)}


def test_relative_size_is_silent_without_enough_of_the_reference_class_or_in_other_views():
    bus = track(9, cls="bus", x=700, side=55)
    assert found(track(1) + bus, "relative_size", size_rules=RULES) == {}
    assert found(CARS + bus, "relative_size", size_rules=RULES, view="eye-level") == {}
    assert found(CARS + bus, "relative_size", size_rules=RULES, view=None) == {}


def test_a_truck_that_only_moves_with_the_background_is_doubtful():
    drift = [label(t, i, cls=c, x=x + 5 * i, y=y) for t, c, x, y in
             ((1, "car", 100, 100), (2, "car", 200, 600), (9, "truck", 500, 300))
             for i in range(10)]
    moving = [label(10, i, cls="truck", x=400 + 25 * i, y=800) for i in range(10)]
    result = found(drift + moving, "static", static_classes=["truck"])
    assert result == {f"9-{i}": ["static"] for i in range(10)}


def test_every_label_gets_one_record_and_nothing_else_changes():
    labels = CARS + track(9, cls="bus", x=700, side=55)
    before = [dict(a) for a in labels]
    settings = {**load_config(None)["check"], "use": ["relative_size"], "size_rules": RULES}
    rows, stats = check_recording(labels, [], FRAMES, "top-down", settings, "run_c")
    assert labels == before
    assert {r["annotation_id"] for r in rows} == {a["annotation_id"] for a in labels}
    assert stats["passed"] == 30 and stats["doubtful"] == 10
    assert stats["doubtful_by_check"] == {"relative_size": 10}
    assert stats["per_class"]["bus"] == {"passed": 0, "doubtful": 10}
    bad = next(r for r in rows if r["status"] == "doubtful")
    assert bad["run_id"] == "run_c" and "car" in bad["reasons"][0]["detail"]


def test_unknown_check_names_are_refused():
    with pytest.raises(ValueError, match="colour"):
        found(CARS, "colour")


def test_the_defaults_name_only_known_checks():
    assert set(load_config(None)["check"]["use"]) <= set(CHECKS)


def test_labels_without_a_track_are_checked_on_their_own():
    alone = [{**label(None, i), "annotation_id": f"n{i}"} for i in range(3)]
    assert found(alone, "size_jump", "handover", "conflict", "class_change") == {}


def test_labels_that_no_active_check_can_examine_are_counted():
    frames = [{"frame_id": "f0", "width": 1000, "height": 1000}]
    car = {"annotation_id": "a", "frame_id": "f0", "recording_id": "r", "class_name": "car",
           "score": 0.9, "track_id": 1, "x1": 100.0, "y1": 100.0, "x2": 150.0, "y2": 150.0}
    cfg = {**load_config(None)["check"], "size_reference_tracks": 1}
    lamp = {**car, "annotation_id": "b", "class_name": "lamp", "track_id": 2}

    def unexamined(view, use):
        return check_recording([car, lamp], [], frames, view, {**cfg, "use": use},
                               "run")[1]["not_examined"]

    assert unexamined("top-down", ["relative_size"]) == 1  # there is no size rule for lamps
    assert unexamined("eye-level", ["relative_size"]) == 2
    assert unexamined("eye-level", ["relative_size", "short"]) == 0


def test_a_box_inside_a_larger_box_of_its_class_is_doubtful():
    part = [label(5, i, x=300, side=20) for i in range(3)]
    whole = track(6, range(3), x=300)
    assert found(part + whole, "nested") == {f"5-{i}": ["nested"] for i in range(3)}
    assert found(track(5, range(3), x=300, side=20, cls="bus") + whole, "nested") == {}
    assert found(track(5, range(3), x=330, side=20) + whole, "nested") == {}


def test_nested_boxes_are_normal_where_near_objects_hide_far_ones():
    boxes = track(5, range(3), x=300, side=20) + track(6, range(3), x=300)
    assert found(boxes, "nested", view="eye-level") == {}


def test_labels_are_not_examined_when_no_check_covers_the_view():
    settings = {**load_config(None)["check"], "use": ["relative_size", "nested"]}
    counts = {view: check_recording(CARS, [], FRAMES, view, settings, "run")[1]["not_examined"]
              for view in ("eye-level", "high-angle", "top-down")}
    assert counts == {"eye-level": 30, "high-angle": 0, "top-down": 0}
