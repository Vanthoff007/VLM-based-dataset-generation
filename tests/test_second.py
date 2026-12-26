"""The second-model check and the masks, with made-up models. No weights are loaded."""
import numpy as np
import pytest
import torch
from test_pipeline import moving_clip, pipeline  # noqa: F401

from perceptra.airsim import rle_decode
from perceptra.models.owlv2 import Owlv2Detector
from perceptra.models.sam2 import Sam2Segmenter
from perceptra.second import compare
from perceptra.tiling import Box


def label(name, x, key="a", frame="f0"):
    return {"annotation_id": key, "frame_id": frame, "recording_id": "rec", "class_name": name,
            "x1": x, "y1": 0.0, "x2": x + 10.0, "y2": 10.0}


def test_labels_the_second_model_agrees_with_pass_and_others_are_doubtful():
    labels = [label("car", 0, "same"), label("bus", 50, "other"), label("car", 90, "alone")]
    found = [label("car", 1), label("truck", 51), label("car", 90, frame="f1")]
    rows, stats = compare(labels, found, "second", 0.5, "run")
    by_id = {r["annotation_id"]: r for r in rows}
    assert by_id["same"]["status"] == "passed" and by_id["same"]["reasons"] == []
    assert "truck" in by_id["other"]["reasons"][0]["detail"]
    assert "nothing" in by_id["alone"]["reasons"][0]["detail"]
    assert (stats["passed"], stats["doubtful"]) == (1, 2)
    assert stats["per_class"]["car"] == {"passed": 1, "doubtful": 1}


class Shifted:
    """Finds the square a little to the right, and nothing in the first frames."""
    calls = 0

    def __init__(self, settings):
        pass

    def detect(self, images, prompts):
        Shifted.calls += 1
        ys, xs = np.where(images[0].max(axis=2) > 150)
        if Shifted.calls <= 3:
            return [[]]
        return [[Box(xs.min() + 2, ys.min(), xs.max() + 3, ys.max() + 1, 0.5, prompts[0])]]

    def close(self):
        pass


def test_the_cross_check_is_stored_beside_the_labels_and_does_not_change_the_export(
        pipeline, tmp_path):  # noqa: F811
    first = pipeline.run(moving_clip(tmp_path), view="eye-level")
    rec = first["recording_id"]
    before = pipeline.store.annotations(pipeline._track_run(rec)["run_id"])
    pipeline._detectors = {"owlv2": Shifted}
    Shifted.calls = 0
    run = pipeline.cross_check(rec)
    assert (run["stats"]["passed"], run["stats"]["doubtful"]) == (5, 3)
    assert run["stats"]["independent"] is True
    assert len(pipeline.store.checks(run["run_id"])) == 8
    assert pipeline.store.annotations(pipeline._track_run(rec)["run_id"]) == before
    assert pipeline.finish(rec)["dataset_version_id"] == first["dataset_version_id"]


def test_a_related_second_model_is_marked_as_weak_evidence(pipeline, tmp_path):  # noqa: F811
    rec = pipeline.run(moving_clip(tmp_path), view="eye-level")["recording_id"]
    pipeline.cfg["cross_check"] |= {"model": "mm_grounding_dino"}
    pipeline._detectors = {"mm_grounding_dino": Shifted}
    assert pipeline.cross_check(rec)["stats"]["independent"] is False


class LeftHalf:
    def __init__(self, settings):
        pass

    def segment(self, image, boxes):
        masks = np.zeros((len(boxes), *image.shape[:2]), bool)
        for mask, (x1, y1, x2, y2) in zip(masks, boxes, strict=True):
            mask[int(y1):int(y2), int(x1):int((x1 + x2) / 2)] = True
        return masks

    def close(self):
        pass


def test_masks_are_new_records_that_name_their_label(pipeline, tmp_path):  # noqa: F811
    rec = pipeline.run(moving_clip(tmp_path), view="eye-level")["recording_id"]
    pipeline._segmenters = {"sam2": LeftHalf}
    run = pipeline.mask(rec)
    masks = pipeline.store.annotations(run["run_id"])
    labels = {a["annotation_id"]: a
              for a in pipeline.store.annotations(pipeline._track_run(rec)["run_id"])}
    assert len(masks) == 8 and {m["kind"] for m in masks} == {"mask"}
    assert {m["parent_id"] for m in masks} == set(labels)
    ys, xs = np.nonzero(rle_decode(masks[0]["mask"]))
    parent = labels[masks[0]["parent_id"]]
    assert (masks[0]["x1"], masks[0]["y2"]) == (xs.min(), ys.max() + 1)
    assert masks[0]["x2"] < parent["x2"]


class FakeOutput(dict):
    __getattr__ = dict.__getitem__

    def to(self, *_):
        return self


def fake_loaders(monkeypatch, **models):
    import transformers

    for name, model in models.items():
        monkeypatch.setattr(getattr(transformers, name), "from_pretrained",
                            lambda weights, revision, model=model: model)


class FakeModel:
    def to(self, _):
        return self

    def eval(self):
        return self


SETTINGS = {"weights": "w", "revision": "rev", "score": 0.3, "half_precision": False,
            "boxes_per_pass": 2}


def test_owlv2_boxes_are_clipped_to_the_image_and_keep_the_given_names(monkeypatch):
    class Processor:
        def __call__(self, text, images, return_tensors):
            assert text == [["a photo of a car", "a photo of a bus"]]
            assert images[0][0, 0].tolist() == [3, 2, 1]  # RGB
            return FakeOutput()

        def post_process_grounded_object_detection(self, outputs, threshold, target_sizes):
            assert threshold == 0.3 and target_sizes == [(20, 40)]
            return [{"scores": torch.tensor([0.9, 0.4]), "labels": torch.tensor([1, 0]),
                     "boxes": torch.tensor([[-5.0, 0, 10, 30], [5.0, 30, 9, 39]])}]

    class Model(FakeModel):
        def __call__(self, **_):
            return None

    fake_loaders(monkeypatch, Owlv2Processor=Processor(), Owlv2ForObjectDetection=Model())
    image = np.zeros((20, 40, 3), np.uint8)
    image[:] = (1, 2, 3)
    [boxes] = Owlv2Detector(SETTINGS).detect([image], ["car", "bus"])
    # The second box lies in the padding below the image, so it is dropped.
    assert [(b.x1, b.y1, b.x2, b.y2, b.label) for b in boxes] == [(0, 0, 10, 20, "bus")]


def test_sam2_segments_in_groups_with_one_image_embedding(monkeypatch):
    seen = {"embeddings": 0, "groups": []}

    class Processor:
        def __call__(self, images=None, input_boxes=None, original_sizes=None,
                     return_tensors=None):
            out = FakeOutput(original_sizes=torch.tensor([[20, 40]]))
            if images is not None:
                out["pixel_values"] = torch.zeros(1)
            if input_boxes is not None:
                out["input_boxes"] = torch.tensor(input_boxes)
            return out

        def post_process_masks(self, masks, sizes):
            assert sizes.tolist() == [[20, 40]]
            return [torch.ones(masks.shape[1], 1, 20, 40, dtype=torch.bool)]

    class Model(FakeModel):
        def get_image_embeddings(self, pixel_values):
            seen["embeddings"] += 1
            return "embedding"

        def __call__(self, input_boxes, image_embeddings, multimask_output):
            assert image_embeddings == "embedding" and multimask_output is False
            seen["groups"].append(input_boxes.shape[1])
            return FakeOutput(pred_masks=torch.zeros(1, input_boxes.shape[1], 1, 8, 8))

    fake_loaders(monkeypatch, Sam2Processor=Processor(), Sam2Model=Model())
    masks = Sam2Segmenter(SETTINGS).segment(np.zeros((20, 40, 3), np.uint8), [(0, 0, 5, 5)] * 5)
    assert masks.shape == (5, 20, 40) and masks.dtype == bool
    assert seen == {"embeddings": 1, "groups": [2, 2, 1]}


@pytest.mark.parametrize("command", ["cross-check", "mask"])
def test_the_commands_exist(command):
    from perceptra.cli import build_parser

    assert build_parser().parse_args([command, "rec_1"]).recording == "rec_1"
