"""A second opinion on stored labels, and masks for them. Both are new records of their own."""

from collections import Counter, defaultdict

import numpy as np

from perceptra.airsim import rle_encode
from perceptra.store import new_id
from perceptra.tiling import Box, iou


def _box(a):
    return Box(a["x1"], a["y1"], a["x2"], a["y2"], 0.0, a["class_name"])


def compare(labels, found, model, min_iou, run_id):
    """Mark each label as passed when the second model has the same class at the same place.

    Returns rows for the quality_checks table, and counts.
    """
    by_frame = defaultdict(list)
    for d in found:
        by_frame[d["frame_id"]].append(_box(d))
    rows, per_class = [], defaultdict(Counter)
    for a in labels:
        here = [b for b in by_frame[a["frame_id"]] if iou(b, _box(a)) >= min_iou]
        names = sorted({b.label for b in here})
        reasons = []
        if a["class_name"] not in names:
            reasons = [{"check": "second_model",
                        "detail": f"{model} found {' and '.join(names) or 'nothing'} here"}]
        status = "doubtful" if reasons else "passed"
        per_class[a["class_name"]][status] += 1
        rows.append({"check_id": new_id("chk"), "annotation_id": a["annotation_id"],
                     "recording_id": a["recording_id"], "run_id": run_id, "status": status,
                     "reasons": reasons})
    totals = Counter(r["status"] for r in rows)
    return rows, {
        "passed": totals["passed"], "doubtful": totals["doubtful"],
        "per_class": {n: {"passed": c["passed"], "doubtful": c["doubtful"]}
                      for n, c in per_class.items()}}


def mask_recording(segmenter, frames, read, labels, run_id):
    """One mask record per label, linked by parent_id. Its box is the box around the mask."""
    by_frame, rows, empty = defaultdict(list), [], 0
    for a in labels:
        by_frame[a["frame_id"]].append(a)
    for frame in frames:
        here = by_frame[frame["frame_id"]]
        if not here:
            continue
        masks = segmenter.segment(read(frame), [(a["x1"], a["y1"], a["x2"], a["y2"])
                                                for a in here])
        for a, mask in zip(here, masks, strict=True):
            if not mask.any():
                empty += 1
                continue
            ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
            rows.append({
                "annotation_id": new_id("msk"), "frame_id": a["frame_id"],
                "recording_id": a["recording_id"], "run_id": run_id, "kind": "mask",
                "parent_id": a["annotation_id"], "class_name": a["class_name"],
                "track_id": a["track_id"], "x1": float(xs[0]), "y1": float(ys[0]),
                "x2": float(xs[-1] + 1), "y2": float(ys[-1] + 1), "mask": rle_encode(mask)})
    return rows, {"masks": len(rows), "empty": empty}
