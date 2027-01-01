"""Training a small detector: samples, crops, blocks of time, and picking up after a stop."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from perceptra.samples import coco_samples, crop_sample, square, time_blocks
from perceptra.train import _step, learning_rate, train_detector


def thing(x1, y1, x2, y2, name="car"):
    return {"name": name, "box": (x1, y1, x2, y2)}


# --- which frames

def test_blocks_of_time_have_a_gap_between_them():
    first, last = time_blocks(list(range(100)), 0.6, 0.1)
    assert first == list(range(60)) and last == list(range(70, 100))


def test_blocks_that_leave_nothing_to_score_are_refused():
    with pytest.raises(ValueError, match="leave"):
        time_blocks(list(range(10)), 0.9, 0.2)


# --- pictures

def test_a_crop_moves_and_scales_its_boxes():
    image = np.zeros((100, 200, 3), np.uint8)
    out, objects = crop_sample(image, [thing(60, 20, 80, 40)], (50, 0, 100), 50, 0.4)
    assert out.shape == (50, 50, 3)
    assert objects == [thing(5, 10, 15, 20)]


def test_an_object_mostly_outside_the_crop_is_left_out_and_a_cut_one_is_cut():
    image = np.zeros((100, 200, 3), np.uint8)
    objects = [thing(90, 0, 110, 10), thing(94, 0, 114, 10, "bus")]
    _, kept = crop_sample(image, objects, (0, 0, 100), 100, 0.4)
    assert kept == [thing(90, 0, 100, 10)]


def test_a_crop_past_the_edge_is_filled_up():
    image = np.full((50, 100, 3), 200, np.uint8)
    out, objects = crop_sample(image, [thing(0, 0, 10, 10)], (0, 0, 100), 100, 0.4)
    assert out[80, 50].max() == 0 and out[20, 50].min() == 200 and objects == [thing(0, 0, 10, 10)]


def test_square_keeps_the_shape_of_things():
    out, scale = square(np.zeros((50, 100, 3), np.uint8), 200)
    assert out.shape == (200, 200, 3) and scale == 2


# --- datasets

def test_coco_files_are_read_as_samples(tmp_path):
    path = tmp_path / "a.json"
    path.write_text(json.dumps({
        "images": [{"id": 4, "file_name": "x.jpg"}, {"id": 5, "file_name": "y.jpg"}],
        "categories": [{"id": 0, "name": "Car (incl. vans)"}, {"id": 9, "name": "tree"}],
        "annotations": [{"image_id": 4, "category_id": 0, "bbox": [1, 2, 3, 4]},
                        {"image_id": 4, "category_id": 9, "bbox": [1, 2, 3, 4]}]}))
    samples = coco_samples(path, tmp_path / "images", {"Car (incl. vans)": "car"})
    assert samples == [{"path": tmp_path / "images" / "x.jpg", "objects": [thing(1, 2, 4, 6)]},
                       {"path": tmp_path / "images" / "y.jpg", "objects": []}]


# --- training

SETTINGS = {"weights": "tiny", "revision": None, "side": 64, "crop": 64, "crop_scale": [0.8, 1.2],
            "full_share": 0.3, "min_visible": 0.4, "flip_vertical": False, "steps": 6,
            "batch": 2, "accumulate": 1, "learning_rate": 1e-3, "backbone_rate": 1e-4,
            "weight_decay": 1e-4, "warmup": 2, "clip": 0.1, "average": 0.9, "save_every": 2,
            "workers": 0, "seed": 7, "half_precision": False}


def test_the_learning_rate_rises_and_then_falls():
    rates = [learning_rate(s, 100, 10) for s in range(100)]
    assert rates[0] == pytest.approx(0.1) and max(rates) == rates[9] == 1
    assert rates[-1] < 0.01 and rates[50] > rates[80]


@pytest.fixture
def tiny(monkeypatch):
    from transformers import RfDetrConfig, RfDetrForObjectDetection

    def build(settings):
        cfg = RfDetrConfig(
            backbone_config={"model_type": "rf_detr_dinov2", "hidden_size": 24,
                             "num_hidden_layers": 2, "num_attention_heads": 2, "image_size": 64,
                             "patch_size": 16, "num_windows": 2, "out_indices": [1, 2],
                             "window_block_indexes": [0]},
            d_model=16, decoder_layers=1, num_queries=10, group_detr=2, decoder_ffn_dim=16,
            decoder_self_attention_heads=2, decoder_cross_attention_heads=2,
            id2label={0: "N/A", 1: "person", 2: "car"})
        return RfDetrForObjectDetection(cfg)

    monkeypatch.setattr("perceptra.models.rfdetr.load_pretrained", build)


@pytest.fixture
def samples(tmp_path):
    made = []
    for i in range(4):
        image = np.full((64, 96, 3), 30, np.uint8)
        image[10:40, 10 + i:50 + i] = 230
        cv2.imwrite(str(tmp_path / f"{i}.png"), image)
        made.append({"path": tmp_path / f"{i}.png", "objects": [thing(10 + i, 10, 50 + i, 40)]})
    return made


def test_a_stopped_training_goes_on_and_the_result_can_detect(tiny, samples, tmp_path):
    from perceptra.models.rfdetr import RfDetrDetector

    out = tmp_path / "model"
    assert train_detector(samples, ["car", "van"], SETTINGS, out, stop_after=2) is None
    report = train_detector(samples, ["car", "van"], SETTINGS, out)
    assert report["resumed_at"] == 2 and report["steps"] == 6 and report["samples"] == 4
    assert train_detector(samples, ["car", "van"], SETTINGS, out)["steps"] == 6

    detector = RfDetrDetector({"weights": str(out), "revision": None, "half_precision": False,
                               "score": 0.0, "side": 64})
    [boxes] = detector.detect([np.zeros((64, 96, 3), np.uint8)], ["car", "tree"])
    assert boxes and {b.label for b in boxes} == {"car"}
    assert all(0 <= b.x1 < b.x2 <= 96 and 0 <= b.y1 < b.y2 <= 64 for b in boxes)


def test_other_samples_do_not_continue_an_old_training(tiny, samples, tmp_path):
    out = tmp_path / "model"
    train_detector(samples, ["car"], SETTINGS, out, stop_after=2)
    with pytest.raises(ValueError, match="other samples or settings"):
        train_detector(samples[:2], ["car"], SETTINGS, out)


def test_a_detector_can_be_trained_on_files_and_then_used(tiny, samples, tmp_path, capsys):
    from types import SimpleNamespace

    from perceptra.cli import build_parser
    from perceptra.models import DETECTORS

    coco = tmp_path / "coco.json"
    coco.write_text(json.dumps({
        "images": [{"id": i, "file_name": s["path"].name} for i, s in enumerate(samples)],
        "categories": [{"id": 0, "name": "Car"}, {"id": 1, "name": "tree"}],
        "annotations": [{"image_id": 0, "category_id": 0, "bbox": [10, 10, 40, 30]}]}))
    args = build_parser().parse_args(["train-files", "real", str(coco), str(tmp_path),
                                      "--classes", "Car=car"])
    pipe = SimpleNamespace(cfg={"train": {**SETTINGS, "steps": 2}}, outputs=tmp_path / "out")
    assert args.function(pipe, args) == 0
    out = tmp_path / "out" / "models" / "real"
    report = json.loads((out / "training.json").read_text())
    assert report["classes"] == ["car"] and report["samples"] == 4
    assert report["key"] in capsys.readouterr().out  # the revision to put in the settings
    settings = {"weights": str(out), "revision": report["key"], "half_precision": False,
                "score": 0.0, "side": 64}
    detector = DETECTORS["rfdetr"](settings)
    assert detector.detect([np.zeros((64, 64, 3), np.uint8)], ["car"])[0]
    with pytest.raises(ValueError, match="revision"):
        DETECTORS["rfdetr"]({**settings, "revision": "other"})


def test_a_class_that_is_not_in_the_file_is_refused(tmp_path):
    from perceptra.cli import build_parser

    coco = tmp_path / "coco.json"
    coco.write_text(json.dumps({"images": [], "categories": [], "annotations": []}))
    args = build_parser().parse_args(["train-files", "real", str(coco), str(tmp_path),
                                      "--classes", "Car=car"])
    with pytest.raises(ValueError, match="Car"):
        args.function(None, args)


def test_pictures_go_one_by_one_when_a_batch_needs_too_much_memory():
    sizes = []

    class Hungry(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, pixel_values, labels):
            sizes.append(len(pixel_values))
            if len(pixel_values) > 1:
                raise torch.cuda.OutOfMemoryError("too much")
            return SimpleNamespace(loss=self.weight.sum() * pixel_values.mean())

    model = Hungry()
    batch = torch.stack([torch.full((3, 2, 2), 1.0), torch.full((3, 2, 2), 3.0)]), [{}, {}]
    settings = {"accumulate": 1, "half_precision": False, "clip": 100.0}
    optimiser = torch.optim.SGD(model.parameters(), lr=0.5)
    assert _step(model, optimiser, iter([batch]), settings, "cpu") == pytest.approx(2.0)
    assert sizes == [2, 1, 1] and model.weight.item() == pytest.approx(0.0)
