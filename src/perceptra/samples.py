"""Pictures and boxes to train a detector on."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def time_blocks(frames, train_share, gap_share):
    """The first part of a clip to train on and the last to score on.

    The gap between them is used for neither: neighbouring frames look almost the same.
    """
    a = round(len(frames) * train_share)
    b = round(len(frames) * (train_share + gap_share))
    if not 0 < a <= b < len(frames):
        raise ValueError("these shares leave no frames to train on or to score")
    return frames[:a], frames[b:]


def stored_samples(frames, labels, work, names):
    """Samples from labels in the record store. `names` maps their classes to the ones trained."""
    objects = defaultdict(list)
    for a in labels:
        if a["class_name"] in names:
            objects[a["frame_id"]].append({"name": names[a["class_name"]],
                                           "box": (a["x1"], a["y1"], a["x2"], a["y2"])})
    return [{"path": Path(work) / f["image_path"], "objects": objects[f["frame_id"]]}
            for f in frames]


def coco_samples(path, images, names):
    """Samples from a COCO file. Classes that `names` does not mention are left out.

    A picture may say which classes were checked in it, as `labelled`.
    """
    coco = json.loads(Path(path).read_text())
    class_of = {c["id"]: names.get(c["name"]) for c in coco["categories"]}
    objects = defaultdict(list)
    for a in coco["annotations"]:
        if class_of[a["category_id"]]:
            x, y, w, h = a["bbox"]
            objects[a["image_id"]].append({"name": class_of[a["category_id"]],
                                           "box": (x, y, x + w, y + h)})
    return [{"path": Path(images) / i["file_name"], "objects": objects[i["id"]],
             **({"labelled": sorted({names[n] for n in i["labelled"] if n in names})}
                if "labelled" in i else {})} for i in coco["images"]]


def square(image, side):
    """The picture scaled to fit a square, black below or to the right; and the scale."""
    scale = side / max(image.shape[:2])
    h, w = (max(1, round(n * scale)) for n in image.shape[:2])
    out = np.zeros((side, side, 3), np.uint8)
    out[:h, :w] = cv2.resize(image, (w, h),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return out, scale


def crop_sample(image, objects, window, side, min_visible):
    """Cut a square (x, y, size) out and scale it to `side`, with the boxes that remain."""
    x, y, size = window
    part = image[y:y + size, x:x + size]
    filled = np.zeros((size, size, 3), np.uint8)
    filled[:part.shape[0], :part.shape[1]] = part
    out, scale = square(filled, side)
    kept = []
    for o in objects:
        x1, y1, x2, y2 = o["box"]
        cut = (max(x1 - x, 0), max(y1 - y, 0), min(x2 - x, size), min(y2 - y, size))
        width, height = cut[2] - cut[0], cut[3] - cut[1]
        area = (x2 - x1) * (y2 - y1)
        if width > 0 and height > 0 and area > 0 and width * height >= min_visible * area:
            kept.append({"name": o["name"], "box": tuple(v * scale for v in cut)})
    return out, kept


def random_window(width, height, objects, rng, settings):
    """A square to cut out: at times the whole frame, else a part, usually around an object."""
    if rng.random() < settings["full_share"]:
        return 0, 0, max(width, height)
    size = min(round(settings["crop"] * rng.uniform(*settings["crop_scale"])), max(width, height))
    cx, cy = rng.uniform(0, width), rng.uniform(0, height)
    if objects and rng.random() < 0.5:
        x1, y1, x2, y2 = objects[rng.integers(len(objects))]["box"]
        cx, cy = (x1 + x2) / 2 + rng.uniform(-0.4, 0.4) * size, \
                 (y1 + y2) / 2 + rng.uniform(-0.4, 0.4) * size
    x = int(np.clip(cx - size / 2, 0, max(0, width - size)))
    y = int(np.clip(cy - size / 2, 0, max(0, height - size)))
    return x, y, size


def flip(image, objects, axis):
    """Mirror a square picture and its boxes left to right (axis 1) or top to bottom (axis 0)."""
    side = image.shape[0]
    a, b = (0, 2) if axis == 1 else (1, 3)

    def mirrored(box):
        box = list(box)
        box[a], box[b] = side - box[b], side - box[a]
        return tuple(box)

    return np.flip(image, axis).copy(), [{**o, "box": mirrored(o["box"])} for o in objects]
