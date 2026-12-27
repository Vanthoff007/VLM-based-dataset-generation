"""Quality checks on stored labels. They never change a label: each check run writes one record
per label that says "passed" or "doubtful" and why.

A check is a function that yields (label, detail) for every label it doubts. A doubtful label is
not proven wrong, and a passed one is not proven right.
"""

import math
import statistics
from collections import Counter, defaultdict
from itertools import pairwise

from perceptra.store import new_id
from perceptra.tiling import Box, iou

# Raise this when the rules below change, so that stored results are not reused.
CHECK_LOGIC = 2


def _box(a):
    return Box(a["x1"], a["y1"], a["x2"], a["y2"], a["score"] or 0.0, a["class_name"])


def _side(a):
    """Side of the square with the same area, in pixels."""
    return math.sqrt(max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"]))


def _centre(a):
    return (a["x1"] + a["x2"]) / 2, (a["y1"] + a["y2"]) / 2


class Clip:
    """The labels of one recording, arranged the way the checks need them."""

    def __init__(self, labels, detections, frames, view, settings):
        self.settings, self.view, self.labels = settings, view, labels
        self.position = {f["frame_id"]: i for i, f in enumerate(frames)}
        self.frame = {f["frame_id"]: f for f in frames}
        tracks = defaultdict(list)
        for a in labels:
            key = ("alone", a["annotation_id"]) if a["track_id"] is None else a["track_id"]
            tracks[key].append(a)
        self.tracks = [sorted(t, key=self.at) for t in tracks.values()]
        self._detections = defaultdict(list)
        for d in detections:
            self._detections[d["frame_id"]].append(_box(d))
        self._rivals = {}

    def at(self, a):
        return self.position[a["frame_id"]]

    def rival(self, a):
        """The best-scored box of another class on the same object, if it beats the label."""
        if a["annotation_id"] not in self._rivals:
            own, s = _box(a), self.settings
            better = [d for d in self._detections[a["frame_id"]]
                      if d.label != own.label and d.score >= own.score * s["rival_score"]
                      and iou(own, d) >= s["rival_iou"]]
            self._rivals[a["annotation_id"]] = max(better, key=lambda d: d.score, default=None)
        return self._rivals[a["annotation_id"]]

    def cut(self, a):
        """Whether the box touches the frame edge, where objects are only partly visible."""
        f, m = self.frame[a["frame_id"]], self.settings["edge_margin"]
        return (min(a["x1"], a["y1"]) <= m or a["x2"] >= f["width"] - m
                or a["y2"] >= f["height"] - m)


def conflict(clip):
    for a in clip.labels:
        other = clip.rival(a)
        if other:
            yield a, f"also found as {other.label} with score {other.score:.2f}"


def class_change(clip):
    for track in clip.tracks:
        names = Counter(a["class_name"] for a in track)
        if len(names) > 1:
            detail = "the track changes class: " + ", ".join(sorted(names))
        else:
            rivals = Counter(r.label for r in map(clip.rival, track) if r)
            share = rivals.total() / len(track)
            if len(track) < 2 or share < clip.settings["change_share"]:
                continue
            detail = f"{rivals.most_common(1)[0][0]} scored higher in {share:.0%} of the track"
        for a in track:
            yield a, detail


def handover(clip):
    """One track ends where a track of another class begins, so one of them has a wrong class."""
    starts = defaultdict(list)
    tracks = [t for t in clip.tracks if len(t) > 1]
    for t in tracks:
        starts[clip.at(t[0])].append(t)
    for t in tracks:
        end = clip.at(t[-1])
        for gap in range(1, clip.settings["handover_frames"] + 1):
            for u in starts[end + gap]:
                names = t[-1]["class_name"], u[0]["class_name"]
                if names[0] != names[1] and \
                        iou(_box(t[-1]), _box(u[0])) >= clip.settings["rival_iou"]:
                    for a in (*t, *u):
                        yield a, f"the object is first {names[0]}, then {names[1]}"


def short(clip):
    for track in clip.tracks:
        if len(track) < clip.settings["short_labels"]:
            for a in track:
                yield a, f"the track has only {len(track)} labels"


def flicker(clip):
    for track in clip.tracks:
        share = len(track) / (clip.at(track[-1]) - clip.at(track[0]) + 1)
        if share < clip.settings["flicker_share"]:
            for a in track:
                yield a, f"seen in only {share:.0%} of the frames between its first and last"


def size_jump(clip):
    """Compare each box with the median of its neighbours in time, in area."""
    reach, limit = clip.settings["jump_neighbours"], clip.settings["jump_ratio"]
    for track in clip.tracks:
        whole = [a for a in track if not clip.cut(a)]
        for i, a in enumerate(whole):
            near = whole[max(0, i - reach):i] + whole[i + 1:i + 1 + reach]
            if len(near) < reach or not _side(a):
                continue
            ratio = (_side(a) / max(1e-6, statistics.median(map(_side, near)))) ** 2
            if max(ratio, 1 / ratio) >= limit:
                yield a, f"{ratio:.1f} times the area of the boxes just before and after"


def _by_class(clip):
    named = defaultdict(list)
    for track in clip.tracks:
        for name in {a["class_name"] for a in track}:
            named[name].append(track)
    return named


def _usable_size_rules(clip):
    """Size rules with the typical size of their reference class, where that is known."""
    s, named = clip.settings, _by_class(clip)
    if clip.view not in s["size_views"]:
        return  # with perspective, size says more about distance than about class
    for rule in s["size_rules"]:
        tracks = named.get(rule["than"], ())
        if len(tracks) >= s["size_reference_tracks"]:
            size = statistics.median(
                _side(a) for t in tracks for a in t if a["class_name"] == rule["than"])
            if size:
                yield rule, size


def relative_size(clip):
    """Compare the typical size of a track with the typical size of a reference class."""
    named = _by_class(clip)
    for rule, reference in _usable_size_rules(clip):
        for track in named.get(rule["class"], ()):
            whole = [a for a in track if not clip.cut(a)]
            if not whole:
                continue
            ratio = statistics.median(map(_side, whole)) / reference
            if rule.get("min", 0) <= ratio <= rule.get("max", math.inf):
                continue
            allowed = " and ".join(f"{word} {rule[k]}" for k, word in
                                   (("min", "at least"), ("max", "at most")) if k in rule)
            for a in track:
                yield a, (f"{ratio:.2f} times the size of a typical {rule['than']}; "
                          f"{rule['class']} should be {allowed}")


def _background(clip):
    """Position of the background over time, taken from the median step of all tracks."""
    steps = defaultdict(list)
    for track in clip.tracks:
        for a, b in pairwise(track):
            if clip.at(b) == clip.at(a) + 1:
                (x1, y1), (x2, y2) = _centre(a), _centre(b)
                steps[clip.at(b)].append((x2 - x1, y2 - y1))
    x = y = 0.0
    path = []
    for i in range(len(clip.position)):
        if steps[i]:
            x += statistics.median(dx for dx, _ in steps[i])
            y += statistics.median(dy for _, dy in steps[i])
        path.append((x, y))
    return path


def static(clip):
    s = clip.settings
    path = None
    for track in clip.tracks:
        if track[0]["class_name"] not in s["static_classes"] or len(track) < 2:
            continue
        path = path or _background(clip)
        spots = [(cx - path[i][0], cy - path[i][1])
                 for (cx, cy), i in ((_centre(a), clip.at(a)) for a in track)]
        moved = max(math.dist(spots[0], p) for p in spots)
        if moved < s["static_move"] * statistics.median(map(_side, track)):
            for a in track:
                yield a, "never moves relative to the background"


def _inside(a, b):
    """Share of box a that lies inside box b."""
    width = min(a.x2, b.x2) - max(a.x1, b.x1)
    height = min(a.y2, b.y2) - max(a.y1, b.y1)
    area = (a.x2 - a.x1) * (a.y2 - a.y1)
    return max(0.0, width) * max(0.0, height) / area if area > 0 else 0.0


def nested(clip):
    """A box within a larger one of its class is often only a part of the object."""
    if clip.view not in clip.settings["nested_views"]:
        return  # at eye level a near object often stands in front of a far one
    groups = defaultdict(list)
    for a in clip.labels:
        groups[a["frame_id"], a["class_name"]].append(a)
    for group in groups.values():
        for a in group:
            if any(_side(b) > _side(a)
                   and _inside(_box(a), _box(b)) >= clip.settings["nested_share"] for b in group):
                yield a, f"lies inside a larger {a['class_name']} box"


CHECKS = {f.__name__: f for f in (conflict, class_change, handover, short, flicker, size_jump,
                                  relative_size, static, nested)}


def _not_examined(clip):
    """Ids of labels that no active check could say anything about: passing means nothing."""
    if set(clip.settings["use"]) - {"relative_size", "nested"}:
        return set()
    if "nested" in clip.settings["use"] and clip.view in clip.settings["nested_views"]:
        return set()
    covered = {rule["class"] for rule, _ in _usable_size_rules(clip)} \
        if "relative_size" in clip.settings["use"] else set()
    return {a["annotation_id"] for a in clip.labels if a["class_name"] not in covered}


def check_labels(labels, detections, frames, view, settings):
    """Reasons for doubt per label id; an empty list means that no check objected."""
    unknown = set(settings["use"]) - set(CHECKS)
    if unknown:
        raise ValueError(f"unknown checks {sorted(unknown)}; known: {sorted(CHECKS)}")
    clip = Clip(labels, detections, frames, view, settings)
    reasons = {a["annotation_id"]: [] for a in labels}
    for name in settings["use"]:
        for a, detail in CHECKS[name](clip):
            known = reasons[a["annotation_id"]]
            if all(r["check"] != name for r in known):
                known.append({"check": name, "detail": detail})
    return reasons


def check_recording(labels, detections, frames, view, settings, run_id, class_check=None):
    """One record per label, and the counts.

    `class_check` holds the records of the class check by label id. What it doubts is doubtful.
    """
    reasons = check_labels(labels, detections, frames, view, settings)
    looked_at = set()
    for key, record in (class_check or {}).items():
        if record["status"] != "not_checked":
            looked_at.add(key)
        if record["status"] == "doubtful":
            reasons[key] += [{k: r[k] for k in ("check", "detail")} for r in record["reasons"]]
    unseen = _not_examined(Clip(labels, detections, frames, view, settings)) - looked_at
    rows, per_class, by_check = [], defaultdict(Counter), Counter()
    for a in labels:
        why = reasons[a["annotation_id"]]
        status = "doubtful" if why else "passed"
        per_class[a["class_name"]][status] += 1
        by_check.update({r["check"] for r in why})
        rows.append({"check_id": new_id("chk"), "annotation_id": a["annotation_id"],
                     "recording_id": a["recording_id"], "run_id": run_id, "status": status,
                     "reasons": why})
    totals = Counter(r["status"] for r in rows)
    return rows, {
        "passed": totals["passed"], "doubtful": totals["doubtful"],
        "not_examined": len(unseen),
        "doubtful_by_check": dict(by_check),
        "per_class": {name: {"passed": c["passed"], "doubtful": c["doubtful"]}
                      for name, c in sorted(per_class.items())},
    }
