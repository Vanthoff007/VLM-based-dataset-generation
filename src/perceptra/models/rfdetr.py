"""RF-DETR (Apache 2.0): a small detector for a fixed list of classes, trained by `train`."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from perceptra.models import release_gpu
from perceptra.samples import square
from perceptra.tiling import Box

UNUSED = "N/A"  # the public weights call several class numbers this
NEW_CLASS_BIAS = -4.6  # a score of 0.01
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_pretrained(settings):
    from transformers import RfDetrForObjectDetection

    return RfDetrForObjectDetection.from_pretrained(settings["weights"],
                                                    revision=settings["revision"])


def _with_rows(layer, rows):
    """The rows of a layer that are asked for. None gives one that scores everything low."""
    new = nn.Linear(layer.in_features, len(rows))
    with torch.no_grad():
        for i, row in enumerate(rows):
            new.weight[i] = 0 if row is None else layer.weight[row]
            new.bias[i] = NEW_CLASS_BIAS if row is None else layer.bias[row]
    return new


def with_classes(model, names):
    """Give a model other classes. Those it knows by name keep what it learned about them.

    A new class starts from the unused one of the public weights, or from scratch without that.
    """
    known = {}
    for i, name in model.config.id2label.items():
        known.setdefault(name, int(i))
    rows = [known.get(name, known.get(UNUSED)) for name in names]
    model.class_embed = _with_rows(model.class_embed, rows)
    heads = model.model.enc_out_class_embed
    for i, head in enumerate(heads):
        heads[i] = _with_rows(head, rows)
    model.config.id2label = dict(enumerate(names))
    model.config.label2id = {name: i for i, name in enumerate(names)}
    model.config.num_labels = len(names)
    return model


def to_tensor(image):
    """A BGR picture as the model expects it."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return torch.from_numpy(((rgb - MEAN) / STD).astype(np.float32)).permute(2, 0, 1)


class RfDetrDetector:
    def __init__(self, settings):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.half = settings["half_precision"] and self.device == "cuda"
        self.min_score = settings["score"]
        if "side" in settings:  # public weights: the settings say what `train` would have noted
            self.side, model = settings["side"], load_pretrained(settings)
        else:
            self.side, model = training_report(settings)["settings"]["side"], load_trained(settings)
        self.model = model.to(self.device).eval()
        self.names = {int(i): n for i, n in self.model.config.id2label.items()}

    @torch.inference_mode()
    def detect(self, images, prompts):
        """Boxes of the classes asked for. A class the model was not trained on finds nothing."""
        fitted = [square(image, self.side) for image in images]
        pixels = torch.stack([to_tensor(image) for image, _ in fitted]).to(self.device)
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.half):
            out = self.model(pixel_values=pixels)
        return [self._boxes(logits, boxes, scale, image.shape, prompts)
                for logits, boxes, (_, scale), image in zip(
                    out.logits.float().cpu(), out.pred_boxes.float().cpu(), fitted, images,
                    strict=True)]

    def _boxes(self, logits, boxes, scale, shape, prompts):
        best, which = logits.sigmoid().max(dim=1)
        found = []
        for score, c, (cx, cy, w, h) in zip(best.tolist(), which.tolist(),
                                            (boxes * self.side / scale).tolist(), strict=True):
            x1, x2 = max(0.0, cx - w / 2), min(float(shape[1]), cx + w / 2)
            y1, y2 = max(0.0, cy - h / 2), min(float(shape[0]), cy + h / 2)
            if score >= self.min_score and self.names[c] in prompts and x2 > x1 and y2 > y1:
                found.append(Box(x1, y1, x2, y2, score, self.names[c]))
        return found

    def close(self):
        self.model = None
        release_gpu()


def training_report(settings):
    """What `train` noted about a model: its key, its classes and the settings used."""
    return json.loads((Path(settings["weights"]) / "training.json").read_text())


def load_trained(settings):
    """A model written by `train`. The revision is its training key, so that a folder trained again
    is never mistaken for the old one."""
    from transformers import RfDetrForObjectDetection

    report = training_report(settings)
    if settings["revision"] not in (None, report["key"]):
        raise ValueError(f"{settings['weights']} is not the revision asked for: "
                         f"it is {report['key']}")
    return RfDetrForObjectDetection.from_pretrained(settings["weights"], local_files_only=True)
