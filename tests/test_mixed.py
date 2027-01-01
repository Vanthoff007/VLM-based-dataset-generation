"""Training on several sets of pictures that do not label the same classes."""

import copy
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from test_train import SETTINGS, samples, thing, tiny  # noqa: F401 - fixtures

from perceptra.mixed import hold_out, mixed_samples, spread, verdict, voc_samples
from perceptra.models import rfdetr
from perceptra.train import Crops, _loss, only_labelled, train_detector

RULE = {"person_recall": 0.30, "person_precision": 0.09, "car_ap50_drop": 0.02}
VOC = """<annotation><filename>{name}</filename><size><width>96</width><height>64</height>
</size><object><name>people</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>11</xmax>
<ymax>22</ymax></bndbox></object></annotation>"""


def sample(name, **more):
    return {"path": Path(name), "objects": [], **more}


# --- reading

def write_voc(folder, name):
    (folder / "labels" / "Train").mkdir(parents=True, exist_ok=True)
    (folder / "labels" / "Train" / f"{name}.xml").write_text(VOC.format(name=f"{name}.jpg"))


def test_voc_files_are_read_as_samples(tmp_path):
    write_voc(tmp_path, "0_a_1")
    assert voc_samples(tmp_path / "labels", tmp_path / "images", {"people": "person"}) == [
        {"path": tmp_path / "images" / "Train" / "0_a_1.jpg",
         "objects": [thing(1, 2, 11, 22, "person")]}]


def test_a_class_the_table_does_not_mention_is_refused(tmp_path):
    write_voc(tmp_path, "0_a_1")
    with pytest.raises(ValueError, match="people"):
        voc_samples(tmp_path / "labels", tmp_path / "images", {"human": "person"})


def test_a_folder_without_labels_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no labels"):
        voc_samples(tmp_path, tmp_path, {"people": "person"})


# --- whole clips apart

CLIP = r"^\d+_(.+?)_\d+$"


def test_a_clip_is_either_trained_on_or_held_out():
    every = [sample(f"{i}_{clip}_{i}.jpg") for i, clip in enumerate(["a", "b", "a", "c_2"])]
    train, held = hold_out(every, CLIP, ["a"])
    assert [s["path"].name for s in train] == ["1_b_1.jpg", "3_c_2_3.jpg"]
    assert [s["path"].name for s in held] == ["0_a_0.jpg", "2_a_2.jpg"]


def test_a_clip_with_wrong_labels_can_be_left_out():
    every = [sample("0_a_1.jpg"), sample("1_b_1.jpg"), sample("2_c_1.jpg")]
    train, held = hold_out(every, CLIP, ["a"], leave_out=["c"])
    assert [s["path"].name for s in train] == ["1_b_1.jpg"]
    assert [s["path"].name for s in held] == ["0_a_1.jpg"]
    with pytest.raises(ValueError, match="nowhere"):
        hold_out(every, CLIP, [], leave_out=["nowhere"])


def test_a_clip_that_is_not_there_or_a_strange_name_is_refused():
    with pytest.raises(ValueError, match="nowhere"):
        hold_out([sample("0_a_1.jpg")], CLIP, ["nowhere"])
    with pytest.raises(ValueError, match="odd"):
        hold_out([sample("odd.jpg")], CLIP, [])


def test_pictures_are_spread_evenly_over_a_long_list():
    assert spread(list(range(10)), 5) == [0, 2, 4, 6, 8]
    assert spread([1, 2], 5) == [1, 2] and spread([1, 2], None) == [1, 2]


def test_each_picture_says_which_classes_its_set_labels(tmp_path):
    write_voc(tmp_path, "0_a_1")
    write_voc(tmp_path, "0_b_1")
    write_voc(tmp_path, "0_c_1")
    sets = [{"voc": tmp_path / "labels", "images": tmp_path, "classes": {"people": "person"},
             "clip": CLIP, "hold_out": ["b"], "leave_out": ["c"],
             "crop": 320}]
    train, held = mixed_samples(sets)
    assert [s["path"].name for s in train] == ["0_a_1.jpg"]
    assert train[0]["labelled"] == ["person"] and train[0]["crop"] == 320
    assert [s["path"].name for s in held] == ["0_b_1.jpg"]


# --- classes nobody labelled

def head_gradient(tiny_model, labelled):
    torch.manual_seed(0)
    model = copy.deepcopy(tiny_model)
    model.loss_function = only_labelled(model.loss_function)
    target = {"class_labels": torch.tensor([0]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
              "labelled": torch.tensor(labelled)}
    loss = _loss(model, torch.zeros(1, 3, 64, 64), [target], SETTINGS, "cpu")
    assert torch.isfinite(loss)
    loss.backward()
    heads = [model.class_embed, *model.model.enc_out_class_embed]
    return [sum(h.weight.grad[c].abs().sum().item() for h in heads if h.weight.grad is not None)
            for c in (0, 1)]


def test_a_class_without_labels_in_a_picture_teaches_nothing(tiny):  # noqa: F811
    model = rfdetr.with_classes(rfdetr.load_pretrained({}), ["car", "person"]).train()
    car, person = head_gradient(model, [True, False])
    assert car > 0 and person == 0
    assert min(head_gradient(model, [True, True])) > 0


def test_crops_carry_the_labelled_classes_and_their_own_size(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((64, 96, 3), np.uint8))
    one = {"path": tmp_path / "a.png", "objects": [thing(10, 10, 20, 20)]}
    plain = Crops([one], ["car", "person"], {**SETTINGS, "full_share": 0}, 0)[0][1]
    own = Crops([{**one, "labelled": ["car"], "crop": 32}], ["car", "person"],
                {**SETTINGS, "full_share": 0}, 0)[0][1]
    assert "labelled" not in plain
    assert own["labelled"].tolist() == [True, False]


def test_a_set_with_other_labelled_classes_is_another_training(tiny, samples, tmp_path):  # noqa: F811
    out = tmp_path / "model"
    some = [{**s, "labelled": ["car"]} for s in samples]
    assert train_detector(some, ["car", "person"], SETTINGS, out, stop_after=2) is None
    with pytest.raises(ValueError, match="other samples"):
        train_detector(samples, ["car", "person"], SETTINGS, out)
    assert train_detector(some, ["car", "person"], SETTINGS, out)["steps"] == 6


def test_a_class_that_is_new_to_the_model_starts_with_a_low_score(tiny):  # noqa: F811
    model = rfdetr.with_classes(rfdetr.load_pretrained({}), ["car", "person"])
    model = rfdetr.with_classes(model, ["car", "boat"])  # no spare class left to copy
    assert torch.sigmoid(model.class_embed.bias[1]).item() < 0.02
    assert model.class_embed.weight[1].abs().sum() == 0


# --- the stop rule

def scores(tp, fp, truth, ap50):
    return {"person": {"truth": truth, "tp": tp, "fp": fp}, "car": {"ap50": ap50}}


@pytest.mark.parametrize("after, passed", [
    (scores(46, 100, 151, 0.80), True),
    (scores(45, 100, 151, 0.80), False),   # 0.298: no better than before
    (scores(60, 700, 151, 0.80), False),   # too many wrong ones
    (scores(60, 100, 151, 0.775), False),  # cars got worse
    (scores(60, 100, 151, 0.78), True),    # by exactly what is allowed
    (scores(0, 0, 151, 0.80), False),
])
def test_the_stop_rule(after, passed):
    result = verdict(RULE, scores(45, 448, 151, 0.80), after)
    assert result["passed"] is passed
