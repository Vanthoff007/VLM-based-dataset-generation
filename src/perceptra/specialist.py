"""A second detector that takes some classes over in some views: one you trained, or a public one."""

import logging
from pathlib import Path

from perceptra.ingest import VIEWS
from perceptra.tiling import Box, merge_boxes

log = logging.getLogger("perceptra")
NEEDED = ("model.safetensors", "training.json")


def _check_views(views, where):
    unknown = set(views) - {*VIEWS, "unknown"}
    if unknown:
        raise ValueError(f"{where}.views: unknown views {sorted(map(str, unknown))}; "
                         f"known: {sorted(VIEWS)}")


def usable_common(cfg, view, classes, synonyms=()):
    """The settings of the small detector with public weights for this clip, or None.

    `classes` in the result are the names on the clip's list that it knows, and `known_as` what it
    calls them where that differs: a clip may list "pedestrian" where the detector says "person".
    """
    _check_views(cfg["views"], "detect.common")
    if view not in cfg["views"]:
        return None
    main_name = {other: group["name"] for group in synonyms for other in group["also"]}
    names = {}
    for name in (c["name"] for c in classes):
        known = name if name in cfg["classes"] else main_name.get(name)
        if known in cfg["classes"] and (known == name or known not in names.values()):
            names[name] = known
    names = {n: known for n, known in names.items()
             if n == known or known not in names}  # the exact name wins over a synonym
    if not names:
        return None
    renamed = {n: known for n, known in names.items() if n != known}
    return {**{k: v for k, v in cfg.items() if k not in ("views", "track")},
            "classes": list(names), **({"known_as": renamed} if renamed else {})}


def asked_for(own):
    """The classes of a second detector in the form the detection stage takes."""
    return [{"name": n, "prompt": own.get("known_as", {}).get(n, n)} for n in own["classes"]]


def usable_specialist(cfg, view, classes, outputs):
    """The settings of the specialist for this clip, or None if the general model does it all.

    `classes` in the result are the names on the clip's list that the specialist was trained on.
    """
    _check_views(cfg["views"], "detect.specialist")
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


def share_classes(own, classes, mode):
    """What the detect settings become when `own` takes its classes over.

    The general model is not run when it has nothing left to find, or only names in `not_alone`.
    `own` may name another general model for what is left, in `beside`.
    """
    left = [c["name"] for c in classes if c["name"] not in own["classes"]]
    skipped = own.get("not_alone", [])
    beside = {k: v for k, v in (own.get("beside") or {}).items() if k != "track"}
    own = {k: v for k, v in own.items() if k not in ("not_alone", "beside")}
    if set(left) - set(skipped):
        rest_mode = own.pop("rest_mode", mode)
        return {**beside, "specialist": own, "mode": rest_mode}
    if left:
        log.warning("detect: not looking for %s, which alone is not worth a run of the general "
                    "model; detect.common.not_alone: [] in the settings changes that",
                    ", ".join(left))
    return {k: v for k, v in own.items() if k not in ("classes", "rest_mode")}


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
