"""Which Open Images pictures are chosen, and which classes each of them can teach."""

import json

import pytest

from perceptra.mixed import mixed_samples, replaces
from perceptra.openimages import as_coco, choose, judge_picture

CLASSES = {"Person": "person", "Man": "person", "Car": "car", "Taxi": "car", "Van": "van",
           "Bus": "bus"}
RULES = {"classes": CLASSES, "parents": {"person": "Person", "car": "Car", "van": "Van",
                                         "bus": "Bus"},
         "refuse_boxes": ["Vehicle"], "refuse_labels": ["Furniture"],
         "need_labels": ["Car", "Van", "Bus"], "same_object": 0.7}


def box(name, x1=0.1, x2=0.2, y1=0.1, y2=0.2, **flags):
    return {"name": name, "box": (x1, y1, x2, y2), "group": False, "depiction": False,
            "inside": False, **flags}


def test_only_checked_classes_can_teach():
    found = judge_picture({"Car": 1, "Van": 0}, [box("Car")], RULES)
    assert found["labelled"] == ["car", "van"]  # nobody looked for people or buses
    assert [o["name"] for o in found["objects"]] == ["car"]


def test_men_are_people_but_no_men_does_not_mean_nobody():
    assert "person" in judge_picture({"Car": 1, "Man": 1}, [box("Car"), box("Man", x2=0.9)],
                                     RULES)["labelled"]
    assert "person" not in judge_picture({"Car": 1, "Man": 0}, [box("Car")], RULES)["labelled"]
    assert "person" in judge_picture({"Car": 1, "Person": 0}, [box("Car")], RULES)["labelled"]


def test_a_class_that_is_present_without_a_box_is_left_alone():
    assert judge_picture({"Car": 1, "Bus": 1}, [box("Car")], RULES)["labelled"] == ["car"]


@pytest.mark.parametrize("labels, boxes", [
    ({"Car": 1}, [box("Car", group=True)]),
    ({"Car": 1}, [box("Car"), box("Car", depiction=True)]),
    ({"Car": 1}, [box("Car", inside=True)]),
    ({"Car": 1}, [box("Car"), box("Vehicle")]),
    ({"Car": 1, "Furniture": 1}, [box("Car")]),
    ({"Person": 1}, [box("Person")]),
    ({"Car": 1}, []),
])
def test_unsuitable_pictures_are_refused(labels, boxes):
    assert judge_picture(labels, boxes, RULES) is None


def test_one_object_with_two_classes_makes_a_picture_useless():
    labels = {"Car": 1, "Van": 1}
    assert judge_picture(labels, [box("Car"), box("Van", x2=0.21)], RULES) is None
    assert judge_picture(labels, [box("Car"), box("Van", x1=0.5, x2=0.9)], RULES)


def test_a_person_boxed_twice_counts_once():
    found = judge_picture({"Car": 1, "Man": 1, "Person": 1},
                          [box("Car", x1=0.6, x2=0.9), box("Man"), box("Person", x2=0.205)], RULES)
    assert [o["name"] for o in found["objects"]] == ["car", "person"]


def picture(*names, size=0.1):
    return {"objects": [{"name": n, "box": (0, 0, size, size)} for n in names], "labelled": []}


def test_rare_classes_come_first_then_many_and_small_objects():
    pictures = {"one": picture("car"), "many": picture("car", "car", "car"),
                "small": picture("car", "car", "car", size=0.02), "bus": picture("bus")}
    wanted = {"count": 3, "small_side": 0.05, "at_least": {"bus": 1}, "most_objects": 15}
    assert choose(pictures, wanted) == ["bus", "small", "many"]
    assert choose(pictures, {**wanted, "count": 9}) == ["bus", "small", "many", "one"]


def test_the_choice_does_not_depend_on_the_order_of_the_file():
    pictures = {name: picture("car") for name in "abcdef"}
    wanted = {"count": 3, "small_side": 0.05, "at_least": {}, "most_objects": 15}
    assert choose(pictures, wanted) == choose(dict(reversed(pictures.items())), wanted)


def test_the_checked_classes_reach_the_training_samples(tmp_path):
    pictures = {"a": {"objects": [{"name": "car", "box": (0.1, 0.2, 0.5, 0.6)}],
                      "labelled": ["car", "van"]},
                "b": {"objects": [{"name": "bus", "box": (0, 0, 1, 1)}], "labelled": ["bus"]}}
    file = tmp_path / "labels.json"
    file.write_text(json.dumps(as_coco(pictures, {"a": (100, 50), "b": (10, 10)},
                                       ["car", "van", "bus"])))
    plan = {"coco": file, "images": tmp_path, "classes": {"car": "car", "van": "van",
                                                          "bus": "bus"}}
    train, held = mixed_samples([plan])
    assert [s["labelled"] for s in train] == [["car", "van"], ["bus"]] and not held
    assert train[0]["objects"] == [{"name": "car", "box": pytest.approx((10, 10, 50, 30))}]


def test_every_so_many_pictures_can_be_held_out(tmp_path):
    pictures = {n: {"objects": [{"name": "car", "box": (0, 0, 1, 1)}], "labelled": ["car"]}
                for n in "abcde"}
    file = tmp_path / "labels.json"
    file.write_text(json.dumps(as_coco(pictures, dict.fromkeys(pictures, (10, 10)), ["car"])))
    train, held = mixed_samples([{"coco": file, "images": tmp_path, "classes": {"car": "car"},
                                  "hold_out_every": 2}])
    assert [s["path"].stem for s in held] == ["a", "c", "e"]
    assert [s["path"].stem for s in train] == ["b", "d"]


def report(tp, fp, truth=100, car=0.6, person=0.4):
    return {"all": {"tp": tp, "fp": fp, "truth": truth}, "car": {"ap50": car},
            "person": {"ap50": person}}


@pytest.mark.parametrize("new, passed", [
    (report(60, 30), True),
    (report(53, 20), False),              # has to find more than that
    (report(60, 60), False),              # too many wrong boxes
    (report(60, 30, car=0.59), False),
    (report(60, 30, person=0.39), False),
    (report(56, 44), False),              # the public weights do as well without any training
])
def test_the_rule_for_replacing_the_general_model(new, passed):
    rule = {"recall": 0.53, "precision": 0.55}
    assert replaces(rule, now=report(53, 32), public=report(62, 45), new=new)["passed"] is passed
