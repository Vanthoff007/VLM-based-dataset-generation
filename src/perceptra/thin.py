"""Choose the frames worth exporting: those that differ enough from the last one kept.

Two things count as a difference: the picture itself, and how far the tracked objects moved. Only
the export gets smaller. Every frame and label stays in the store.
"""

import math
from collections import defaultdict

import cv2
import numpy as np

# Raise this when the rules below change, so that stored results are not reused.
THIN_LOGIC = 1


def image_change(a, b):
    """Mean difference of two small grey pictures, from 0 (the same) to 1."""
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean() / 255)


def _small(image, side):
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, (side, side), interpolation=cv2.INTER_AREA)


def _moved(a, b):
    """How far a box went, as a share of its own size, at most 1."""
    distance = math.hypot((b["x1"] + b["x2"] - a["x1"] - a["x2"]) / 2,
                          (b["y1"] + b["y2"] - a["y1"] - a["y2"]) / 2)
    size = math.sqrt(max((a["x2"] - a["x1"]) * (a["y2"] - a["y1"]), 1.0))
    return min(1.0, distance / size)


def object_change(before, after):
    """Mean movement of the objects in two frames. One that appears or leaves counts as 1."""
    old, new = ({a["track_id"]: a for a in labels} for labels in (before, after))
    tracks = old.keys() | new.keys()
    if not tracks:
        return 0.0
    return sum(_moved(old[t], new[t]) if t in old and t in new else 1.0
               for t in tracks) / len(tracks)


def _differing(frames, labels_of, read, settings):
    """Ids of the frames that differ enough from the last one kept."""
    kept, last_image, last_labels = [], None, None
    for frame in frames:
        image = _small(read(frame), settings["image_side"])
        labels = labels_of[frame["frame_id"]]
        if last_image is not None \
                and image_change(last_image, image) < settings["image_change"] \
                and object_change(last_labels, labels) < settings["object_change"]:
            continue
        kept.append(frame["frame_id"])
        last_image, last_labels = image, labels
    return kept


def _for_classes(frames, labels_of, kept, needed):
    """Frames to add so that each class is in `needed` of them, spread over the time it is seen."""
    kept, added = set(kept), {}
    places = defaultdict(list)
    for frame in frames:
        for name in {a["class_name"] for a in labels_of[frame["frame_id"]]}:
            places[name].append(frame["frame_id"])
    for name, seen in sorted(places.items(), key=lambda p: (len(p[1]), p[0])):
        missing = min(needed, len(seen)) - sum(f in kept for f in seen)
        spare = [f for f in seen if f not in kept]
        if missing > 0:
            kept |= {spare[int((k + 0.5) * len(spare) / missing)] for k in range(missing)}
            added[name] = missing
    return kept, added


def choose_frames(frames, labels, read, settings):
    """Ids of the frames to export, in order, and counts. Train and val are thinned apart."""
    labels_of = defaultdict(list)
    for a in labels:
        labels_of[a["frame_id"]].append(a)
    cut = len(frames) - math.floor(len(frames) * settings["val_fraction"])
    kept = [i for part in (frames[:cut], frames[cut:])
            for i in _differing(part, labels_of, read, settings)]
    kept, added = _for_classes(frames, labels_of, kept, settings["class_frames"])
    ids = [f["frame_id"] for f in frames if f["frame_id"] in kept]
    return ids, {"frames": len(frames), "kept": len(ids), "kept_for_class": added}
