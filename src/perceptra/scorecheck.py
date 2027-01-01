"""Score the class check against simulated ground truth. Only reads what is stored."""

from collections import Counter, defaultdict

from perceptra.classcheck import CUT_OFF, NOT_OBJECT, TOO_SMALL, UNCLEAR, relabelled, suggestions
from perceptra.duplicates import by_track
from perceptra.evaluate import _iou, _object, _simulated_truth, load_mapping, score

NOTHING, MIXED, SMALL = "nothing", "no majority", "too small to count"
BIKES = ("bicycle", "motorcycle")  # the simulator counts a rider as part of these
OUTCOMES = ("tracks", "not_asked", "no_true_class", "rider", "wrong", "wrong_caught",
            "wrong_missed", "wrong_unclear", "right", "right_kept", "right_doubted",
            "right_unclear", "suggested_right", "suggested_wrong")
VARIANTS = ("before", "without_doubtful", "with_suggestions")


def _covered(objects, box, threshold):
    """The class and id of the true object a box fits best, whatever its class."""
    best = max(objects, key=lambda t: _iou(t["box"], box), default=None)
    if best is None or _iou(best["box"], box) < threshold:
        return NOTHING, None
    return (SMALL, None) if best.get("small") else (best["class_name"], best["track_id"])


def true_tracks(truth, labels, threshold):
    """What each track really covers: the object under more than half of its labels.

    Labels on objects too small to count have no say.
    """
    real = {}
    for number, track in by_track(labels).items():
        found = [_covered(truth.get(a["frame_id"], ()), _object(a)["box"], threshold)
                 for a in track]
        found = [f for f in found if f[0] != SMALL]
        name, count = Counter(n for n, _ in found).most_common(1)[0] if found else (SMALL, 0)
        if found and count * 2 <= len(found):
            name = MIXED
        ids = Counter(i for n, i in found if n == name and i is not None)
        real[number] = {"class": name, "object": ids.most_common(1)[0][0] if ids else None}
    return real


def _outcomes(track, real, mapping):
    """The counters one track belongs to."""
    if track["verdict"] in (TOO_SMALL, CUT_OFF):
        return ["not_asked"]
    if real in (MIXED, SMALL):
        return ["no_true_class"]
    name = mapping.get(track["class_name"])
    if name == "person" and real in BIKES:
        return ["rider"]
    kind = "right" if name == real else "wrong"
    if track["verdict"] == UNCLEAR:
        found = [kind, f"{kind}_unclear"]
    elif track["verdict"] == track["class_name"]:
        found = [kind, "right_kept" if kind == "right" else "wrong_missed"]
    else:
        found = [kind, "right_doubted" if kind == "right" else "wrong_caught"]
    if track["suggested"] and track["verdict"] not in (UNCLEAR, NOT_OBJECT):
        fits = mapping.get(track["suggested"]) == real
        found.append("suggested_right" if fits else "suggested_wrong")
    return found


def judge_checks(tracks, real, mapping):
    """Count tracks by what the check said and what was true."""
    counts = Counter(tracks=len(tracks))
    for t in tracks:
        counts.update(_outcomes(t, real[t["track_id"]]["class"], mapping))
    return {k: counts[k] for k in OUTCOMES}


def score_duplicates(tracks, real, mapping):
    """How many tracks marked as duplicates share their object with the track that was kept."""
    by_id, counts = {t["track_id"]: t for t in tracks}, Counter()

    def shared(a, b):
        return real[a]["object"] is not None and real[a]["object"] == real[b]["object"]

    for t in tracks:
        number, kept = t["track_id"], t["duplicate_of"]
        if kept is not None:
            counts["marked"] += 1
            counts["marked_right"] += shared(number, kept)
            counts["kept_class_right"] += (
                mapping.get(by_id[kept]["class_name"]) == real[kept]["class"])
        elif t["undecided_with"]:
            counts["undecided"] += 1
            counts["undecided_right"] += any(shared(number, o) for o in t["undecided_with"])
    return {k: counts[k] for k in ("marked", "marked_right", "kept_class_right", "undecided",
                                   "undecided_right")}


def score_labels(truth, labels, mapping, threshold):
    predicted = defaultdict(list)
    for a in labels:
        if a["class_name"] in mapping:
            predicted[a["frame_id"]].append(_object(a, mapping[a["class_name"]]))
    report = score([(truth[f], predicted[f]) for f in sorted(truth)], threshold)
    total = {k: sum(r[k] for r in report.values()) for k in ("truth", "tp", "fp")}
    boxes = total["tp"] + total["fp"]
    return {**report, "all": {
        **total, "precision": total["tp"] / boxes if boxes else None,
        "recall": total["tp"] / total["truth"] if total["truth"] else None}}


def variants(labels, status, suggested, same_iou):
    """The labels as they are, without doubtful ones, and with suggested classes."""
    changed = {a["annotation_id"]: a for a in relabelled(labels, suggested, same_iou)}
    return {
        "before": labels,
        "without_doubtful": [a for a in labels if status.get(a["annotation_id"]) != "doubtful"],
        "with_suggestions": [changed.get(a["annotation_id"], a) for a in labels],
    }


def compare_labels(truth, labels, status, suggested, mapping, threshold, same_iou):
    return {k: score_labels(truth, v, mapping, threshold)
            for k, v in variants(labels, status, suggested, same_iou).items()}


def score_class_check(store, check_run, mapping_path, threshold, min_pixels=None):
    """Everything above for one stored class check of a simulated recording."""
    recording_id = check_run["recording_id"]
    truth = _simulated_truth(store, recording_id, min_pixels)
    if not truth:
        raise ValueError(f"{recording_id} has no simulated ground truth to score against")
    labels = store.annotations(check_run["input_runs"][0])
    names = {o["class_name"] for f in truth.values() for o in f}
    tracks = check_run["stats"]["tracks"]
    used = {a["class_name"] for a in labels} | {t["suggested"] for t in tracks if t["suggested"]}
    mapping, unmapped = load_mapping(mapping_path, sorted(used), names)
    status = {r["annotation_id"]: r["status"]
              for r in store.rows("quality_checks", run_id=check_run["run_id"])}
    real = true_tracks(truth, labels, threshold)
    return {
        "recording_id": recording_id, "check_run": check_run["run_id"],
        "track_run": check_run["input_runs"][0], "iou": threshold,
        "unmapped": unmapped, "questions": check_run["stats"]["questions"],
        "unreadable": check_run["stats"]["unreadable"],
        "checks": judge_checks(tracks, real, mapping),
        "duplicates": score_duplicates(tracks, real, mapping),
        "labels": compare_labels(truth, labels, status, suggestions(check_run), mapping,
                                 threshold, check_run["settings"]["duplicate_iou"]),
        "tracks": [{**{k: t[k] for k in ("track_id", "class_name", "labels", "votes", "verdict",
                                         "suggested", "duplicate_of")},
                    "true_class": real[t["track_id"]]["class"],
                    "true_object": real[t["track_id"]]["object"]} for t in tracks],
    }


def format_check_report(report):
    def cell(value):
        return "n/a" if value is None else f"{value:.3f}"

    asked = (f"{report['recording_id']}: {report['questions']} crops asked about, "
             f"{report['unreadable']} answers unreadable")
    lines = [asked, "Tracks:"]
    lines += [f"  {k:<18}{v:>6}" for k, v in report["checks"].items()]
    lines += ["Duplicates:"] + [f"  {k:<18}{v:>6}" for k, v in report["duplicates"].items()]
    lines.append("Labels: precision / recall / AP50")
    lines.append(f"  {'class':<14}" + "".join(f"{v:>26}" for v in VARIANTS))
    for name in sorted({n for v in VARIANTS for n in report["labels"][v]}):
        cells = [report["labels"][v].get(name, {}) for v in VARIANTS]
        lines.append(f"  {name:<14}" + "".join(
            f"{' / '.join(cell(c.get(k)) for k in ('precision', 'recall', 'ap50')):>26}"
            for c in cells))
    return "\n".join(lines)
