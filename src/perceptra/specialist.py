"""A second detector, trained on a few classes, that takes those classes over in some views."""

import logging
from pathlib import Path

from perceptra.ingest import VIEWS
from perceptra.tiling import Box, merge_boxes

log = logging.getLogger("perceptra")
NEEDED = ("model.safetensors", "training.json")


def usable_specialist(cfg, view, classes, outputs):
    """The settings of the specialist for this clip, or None if the general model does it all.

    `classes` in the result are the names on the clip's list that the specialist was trained on.
    """
    unknown = set(cfg["views"]) - {*VIEWS, "unknown"}
    if unknown:
        raise ValueError(f"detect.specialist.views: unknown views {sorted(map(str, unknown))}; "
                         f"known: {sorted(VIEWS)}")
    if view not in cfg["views"]:
        return None
    folder = Path(outputs) / cfg["weights"]
    if not all((folder / name).is_file() for name in NEEDED):
        log.warning("detect: no trained detector in %s, so the general model finds every class. "
                    "docs/detectors.md says how to train it; detect.specialist.views: [] in the "
                    "settings turns this message off", folder)
        return None
    from perceptra.models.rfdetr import training_report

    report = training_report({"weights": folder})
    names = [c["name"] for c in classes if c["name"] in report["classes"]]
    if not names:
        return None
    return {**{k: v for k, v in cfg.items() if k != "views"}, "weights": str(folder),
            "revision": report["key"], "classes": names}


def merge_rows(general, special):
    """The detections of both models, with one box where they found the same object."""
    by_frame = {}
    for row in (*general, *special):
        box = Box(row["x1"], row["y1"], row["x2"], row["y2"], row["score"], row["class_name"])
        by_frame.setdefault(row["frame_id"], []).append((box, row))
    kept = []
    for pairs in by_frame.values():
        row_of = {id(box): row for box, row in pairs}
        kept += [row_of[id(box)] for box in merge_boxes([box for box, _ in pairs])]
    return kept
