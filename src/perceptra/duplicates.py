"""Find tracks of different classes that cover the same object at the same time.

Tracking runs per class, so one vehicle can carry both a car track and a truck track. The detector
keeps only one of two nearly equal boxes in a frame, so such tracks often take turns. Positions
between two labels of a track are therefore filled in before tracks are compared.
"""

from collections import Counter, defaultdict
from itertools import combinations, pairwise

import numpy as np

SIDES = ("x1", "y1", "x2", "y2")


def by_track(labels):
    tracks = defaultdict(list)
    for a in labels:
        if a["track_id"] is not None:
            tracks[a["track_id"]].append(a)
    return dict(tracks)


def class_of(track):
    return Counter(a["class_name"] for a in track).most_common(1)[0][0]


def _path(track, position, max_gap):
    """One box per frame, filled in across short gaps; NaN where the object was not followed."""
    path = np.full((len(position), 4), np.nan)
    placed = sorted((position[a["frame_id"]], [a[s] for s in SIDES]) for a in track)
    for at, box in placed:
        path[at] = box
    for (start, before), (end, after) in pairwise(placed):
        if 1 < end - start <= max_gap:
            share = (np.arange(start + 1, end) - start)[:, None] / (end - start)
            path[start + 1:end] = np.array(before) * (1 - share) + np.array(after) * share
    return path


def _overlaps(a, b):
    """IoU per frame of two paths; 0 where either is missing."""
    size = np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2])
    inter = np.prod(np.clip(size, 0, None), axis=1)
    union = np.prod(a[:, 2:] - a[:, :2], axis=1) + np.prod(b[:, 2:] - b[:, :2], axis=1) - inter
    return np.nan_to_num(inter / np.where(union > 0, union, np.nan))


def _groups(pairs):
    """Tracks linked by any chain of pairs, as sorted lists."""
    group = {}
    for a, b in pairs:
        joined = group.get(a, {a}) | group.get(b, {b})
        group |= dict.fromkeys(joined, joined)
    return sorted({tuple(sorted(g)) for g in group.values()})


def find_duplicates(labels, frames, settings):
    """Groups of track ids that cover one object, for example [[3, 17]]."""
    position = {f["frame_id"]: i for i, f in enumerate(frames)}
    apart = {frozenset(pair) for pair in settings["separate_objects"]}
    tracks = by_track(labels)
    names = {t: class_of(rows) for t, rows in tracks.items()}
    paths = {t: _path(rows, position, settings["duplicate_gap"]) for t, rows in tracks.items()}
    length = {t: int((~np.isnan(p[:, 0])).sum()) for t, p in paths.items()}
    pairs = []
    for a, b in combinations(sorted(tracks), 2):
        if names[a] == names[b] or frozenset((names[a], names[b])) in apart:
            continue
        together = int((_overlaps(paths[a], paths[b]) >= settings["duplicate_iou"]).sum())
        if together >= max(settings["duplicate_frames"],
                           settings["duplicate_share"] * min(length[a], length[b])):
            pairs.append((a, b))
    return [list(g) for g in _groups(pairs)]
