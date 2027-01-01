"""How much could better names gain? Scores stored vehicle boxes with and without their names.

Every true vehicle is found with the right name, found with a wrong name, or not found. Wrong names
are the most that a second naming model could mend; it cannot mend what was not found.
"""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import yaml

from perceptra.evaluate import _iou, _match_boxes, _object, _simulated_truth

RIGHT, WRONG, MISSED = "right_name", "wrong_name", "not_found"
SECOND, EMPTY, LEFT_OUT = "second_box", "no_vehicle", "left_out"
OBJECT_OUTCOMES, BOX_OUTCOMES = (RIGHT, WRONG, MISSED), (RIGHT, WRONG, SECOND, EMPTY, LEFT_OUT)
NEEDED, OPTIONAL = {"store", "runs", "labelled"}, {"same", "limit", "leave_out", "note"}


def read_plan(path):
    """Which stored runs to score for each set."""
    sets = (yaml.safe_load(Path(path).read_text()) or {}).get("sets") or {}
    if not sets:
        raise ValueError(f"{path} names no sets")
    for name, chosen in sets.items():
        unknown, missing = set(chosen) - NEEDED - OPTIONAL, NEEDED - set(chosen)
        if unknown or missing:
            raise ValueError(f"set {name}: unknown {sorted(unknown)}, missing {sorted(missing)}")
    return sets


def _truth_of(objects, labelled, same):
    """Objects with the names to score. One ignored in every class is kept once, without a name."""
    ignored = defaultdict(set)
    for o in objects:
        if o["small"]:
            ignored[o["box"]].add(o["class_name"])
    kept = [{**o, "class_name": same.get(o["class_name"], o["class_name"])} for o in objects
            if not o["small"] and o["class_name"] in labelled]
    for box, names in ignored.items():
        name = None if len(names) > 1 else same.get(*names, *names)
        kept.append({"class_name": name, "box": box, "track_id": None, "score": None,
                     "small": True})
    return kept


def load_frames(store, chosen, leave_out=()):
    """One entry per frame, with the true objects and the labels of the chosen runs."""
    same, labelled, frames = chosen.get("same") or {}, set(chosen["labelled"]), []
    labelled |= {k for k, v in same.items() if v in labelled}
    for run_id in chosen["runs"]:
        recording_id = store.one("runs", run_id=run_id)["recording_id"]
        truth = _simulated_truth(store, recording_id)
        if truth is None:
            raise LookupError(f"{recording_id} has no stored ground truth")
        boxes = defaultdict(list)
        for a in store.annotations(run_id):
            if a["score"] >= chosen.get("limit", 0) and a["annotation_id"] not in leave_out:
                name = same.get(a["class_name"], a["class_name"])
                boxes[a["frame_id"]].append(
                    {**_object(a, name), "unlabelled": a["class_name"] not in labelled})
        frames += [{"clip": recording_id, "truth": _truth_of(truth[f], labelled, same),
                    "boxes": boxes[f]} for f in sorted(truth)]
    return frames


def _pair_up(things, boxes, threshold):
    """Greedy by score, like the scoring: {number of the object: number of its box}."""
    pairs, free = {}, list(range(len(things)))
    for j in sorted(range(len(boxes)), key=lambda j: -boxes[j]["score"]):
        best = max(free, key=lambda i: _iou(things[i]["box"], boxes[j]["box"]), default=None)
        if best is not None and _iou(things[best]["box"], boxes[j]["box"]) >= threshold:
            free.remove(best)
            pairs[best] = j
    return pairs


def _pair_names_first(things, boxes, threshold):
    """First every box with the right name, as in the normal score; then whatever is left."""
    pairs = {}
    for name in {t["class_name"] for t in things}:
        mine = [i for i, t in enumerate(things) if t["class_name"] == name]
        theirs = [j for j, b in enumerate(boxes) if b["class_name"] == name]
        found = _pair_up([things[i] for i in mine], [boxes[j] for j in theirs], threshold)
        pairs |= {mine[i]: theirs[j] for i, j in found.items()}
    mine = [i for i in range(len(things)) if i not in pairs]
    theirs = [j for j in range(len(boxes)) if j not in pairs.values()]
    found = _pair_up([things[i] for i in mine], [boxes[j] for j in theirs], threshold)
    return pairs | {mine[i]: theirs[j] for i, j in found.items()}


def _covering(items, box, threshold):
    """The name of the item that fits a box best, or None."""
    best = max(items, key=lambda o: _iou(o["box"], box), default=None)
    return best["class_name"] if best and _iou(best["box"], box) >= threshold else None


def _judge_box(box, things, frame, group, threshold):
    """What a box that was not paired with an object is."""
    small = [t for t in frame["truth"] if t["small"] and t["class_name"] in (None, *group)]
    if any(_iou(t["box"], box["box"]) >= threshold for t in small):
        return LEFT_OUT, None
    if _covering(things, box["box"], threshold):
        return SECOND, _covering(things, box["box"], threshold)
    others = [t for t in frame["truth"] if not t["small"] and t["class_name"] not in group]
    return EMPTY, _covering(others, box["box"], threshold)


def _judge_frame(frame, group, threshold):
    things = [t for t in frame["truth"] if not t["small"] and t["class_name"] in group]
    boxes = [b for b in frame["boxes"] if b["class_name"] in group]
    outside = [b for b in frame["boxes"] if b["class_name"] not in group]
    pairs = _pair_names_first(things, boxes, threshold)
    of_box = {j: things[i] for i, j in pairs.items()}
    judged = []
    for j, b in enumerate(boxes):
        if j in of_box:
            true = of_box[j]["class_name"]
            outcome = RIGHT if true == b["class_name"] else WRONG
        else:
            outcome, true = _judge_box(b, things, frame, group, threshold)
        judged.append({**b, "clip": frame["clip"], "outcome": outcome, "true": true})
    found = []
    for i, t in enumerate(things):
        b = judged[pairs[i]] if i in pairs else None
        found.append({**t, "clip": frame["clip"], "outcome": b["outcome"] if b else MISSED,
                      "named": b and b["class_name"], "found_box": b and b["box"],
                      "box_track": b and b["track_id"],
                      "outside": None if b else _covering(outside, t["box"], threshold)})
    return found, judged


def judge_frames(frames, group, threshold):
    """Every true object and every box of the group, with what became of it."""
    things, boxes = [], []
    for frame in frames:
        mine, theirs = _judge_frame(frame, group, threshold)
        things += mine
        boxes += theirs
    return things, boxes


def merge_boxes(boxes, threshold):
    """Of overlapping boxes only the surest stays, whatever their names."""
    kept = []
    for b in sorted(boxes, key=lambda b: -b["score"]):
        if all(_iou(b["box"], k["box"]) < threshold for k in kept):
            kept.append(b)
    return kept


def _rates(tp, boxes, truth):
    return {"truth": truth, "tp": tp, "fp": boxes - tp,
            "precision": tp / boxes if boxes else None, "recall": tp / truth if truth else None,
            "f1": 2 * tp / (boxes + truth) if boxes + truth else None}


def _score(frames, name_groups, threshold):
    """Precision and recall in which a box fits every object of its own group of names."""
    results, total = [], 0
    for f in frames:
        for names in name_groups:
            truth = [t for t in f["truth"] if t["class_name"] in names
                     or (t["small"] and t["class_name"] is None)]
            boxes = [b for b in f["boxes"] if b["class_name"] in names]
            results += _match_boxes(truth, boxes, threshold)
            total += sum(not t["small"] for t in truth)
    return _rates(sum(hit for _, hit in results), len(results), total)


def _pairs_of_names(frames, group, threshold):
    """Overlapping boxes in one frame that say different things, such as car and truck."""
    return sum(a["class_name"] != b["class_name"] and _iou(a["box"], b["box"]) >= threshold
               for f in frames
               for a, b in combinations([b for b in f["boxes"] if b["class_name"] in group], 2))


def _sizes(things, boxes, min_side):
    """Wrongly named objects whose box, or another box of the same track, is large enough."""
    largest = defaultdict(float)

    def side(box):
        return max(box[2] - box[0], box[3] - box[1])

    for b in boxes:
        key = (b["clip"], b["track_id"])
        largest[key] = max(largest[key], side(b["box"]))
    wrong = [t for t in things if t["outcome"] == WRONG]
    here = [side(t["found_box"]) >= min_side for t in wrong]
    track = [t["box_track"] is not None and largest[t["clip"], t["box_track"]] >= min_side
             for t in wrong]
    return {"wrong": len(wrong), "in_frame": sum(here),
            "on_track": sum(a or b for a, b in zip(here, track, strict=True))}


def voting(things):
    """Wrong names per box, and after each object takes the name that most of its boxes have.

    The objects need true identities. Our own tracks are counted by what most of their boxes are.
    """
    found = [t for t in things if t["outcome"] != MISSED]
    wrong = sum(t["outcome"] == WRONG for t in found)
    result = {"boxes": len(found), "wrong_boxes": wrong, "wrong_boxes_after": None,
              "objects": None, "objects_any_wrong": None, "objects_mostly_wrong": None,
              "tracks": None, "tracks_mostly_wrong": None}
    if found and all(t["track_id"] is not None for t in found):
        objects = defaultdict(list)
        for t in found:
            objects[t["clip"], t["track_id"]].append(t)
        bad = [mine for mine in objects.values()
               if Counter(t["named"] for t in mine).most_common(1)[0][0] != mine[0]["class_name"]]
        result |= {"wrong_boxes_after": sum(map(len, bad)), "objects": len(objects),
                   "objects_any_wrong": sum(any(t["outcome"] == WRONG for t in mine)
                                            for mine in objects.values()),
                   "objects_mostly_wrong": len(bad)}
    if found and all(t["box_track"] is not None for t in found):
        tracks = defaultdict(list)
        for t in found:
            tracks[t["clip"], t["box_track"]].append(t["outcome"] == WRONG)
        result |= {"tracks": len(tracks),
                   "tracks_mostly_wrong": sum(sum(w) * 2 > len(w) for w in tracks.values())}
    return result


def _per_class(things, group):
    counts = {name: {"truth": 0, **dict.fromkeys(OBJECT_OUTCOMES, 0)} for name in ("all", *group)}
    for t in things:
        for name in ("all", t["class_name"]):
            counts[name]["truth"] += 1
            counts[name][t["outcome"]] += 1
    present = [counts[n] for n in group if counts[n]["truth"]]
    average = {k: sum(c[k] / c["truth"] for c in present) / len(present)
               for k in OBJECT_OUTCOMES} if present else None
    return counts, average


def _best(objects, boxes):
    """F1 if only one kind of mistake were gone: wrong names, missed objects, or empty boxes."""
    mine, counted = objects["all"], [b for b in boxes if b["outcome"] != LEFT_OUT]
    right, missed, truth = mine[RIGHT], mine[MISSED], mine["truth"]
    empty = sum(b["outcome"] == EMPTY for b in counted)

    def f1(tp, number):
        return _rates(tp, number, truth)["f1"]

    return {"names": f1(right + mine[WRONG], len(counted)),
            "finding": f1(right + missed, len(counted) + missed),
            "no_empty": f1(right, len(counted) - empty)}


def report(frames, group, threshold, min_side):
    """Everything for one set and one group of class names."""
    things, boxes = judge_frames(frames, group, threshold)
    labelled = [{**f, "boxes": [b for b in f["boxes"] if not b.get("unlabelled")]}
                for f in frames]
    single = [{**f, "boxes": merge_boxes([b for b in f["boxes"] if b["class_name"] in group],
                                         threshold)} for f in frames]
    objects, average = _per_class(things, group)
    by_name = {name: dict.fromkeys(BOX_OUTCOMES, 0) for name in ("all", *group)}
    for b in boxes:
        by_name["all"][b["outcome"]] += 1
        by_name[b["class_name"]][b["outcome"]] += 1
    confusion = defaultdict(Counter)
    for t in things:
        if t["named"]:
            confusion[t["class_name"]][t["named"]] += 1
    return {
        "before": _score(labelled, [(n,) for n in group], threshold),
        "before_by_class": {n: _score(labelled, [(n,)], threshold) for n in group},
        "merged": _score(frames, [group], threshold),
        "merged_single": _score(single, [group], threshold),
        "pairs": _pairs_of_names(frames, group, threshold),
        "objects": objects, "average": average, "boxes": by_name,
        "confusion": {k: dict(v) for k, v in confusion.items()},
        "best": _best(objects, boxes), "size": _sizes(things, boxes, min_side),
        "voting": voting(things),
        "missed_with_outside_name": dict(Counter(t["outside"] for t in things if t["outside"])),
        "boxes_on_other_objects": dict(Counter(b["true"] for b in boxes
                                               if b["outcome"] == EMPTY and b["true"])),
    }
