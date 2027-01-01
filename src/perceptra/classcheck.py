"""Ask a vision-language model what each tracked object is, without telling it the label.

A few clear crops of a track are shown one at a time and the majority of the answers counts. The
result is one record per label. No label is changed here: a suggested class is only recorded.
"""

import math
import random
from collections import Counter, defaultdict
from functools import lru_cache

import cv2

from perceptra.asking import Question, filmed, picture, read_objects
from perceptra.classes import clean_name
from perceptra.duplicates import by_track, class_of, find_duplicates
from perceptra.labels import is_reviewed
from perceptra.store import new_id
from perceptra.tiling import Box, iou

# Raise this when the rules below change, so that stored results are not reused.
CLASS_CHECK_LOGIC = 1
NOT_OBJECT, UNCLEAR = "not an object", "unclear"
TOO_SMALL, CUT_OFF = "too small to check", "only seen cut off by the edge"
SHARPNESS_SIDE = 128  # crops are brought to this size first, so that large ones do not win
FRAMES_IN_MEMORY = 32

PROMPT = """This image is cut out of a frame of a video{view}. What is the object in the middle?

Choose exactly one:
{options}

"{nothing}" means that there is no single object in the middle, only background or a part of \
something. "{unclear}" means that you cannot tell, or that it is something else.
Answer only with JSON like this: {{"answer": "..."}}"""


def _inside(a, frame):
    return (max(0.0, a["x1"]), max(0.0, a["y1"]),
            min(float(frame["width"]), a["x2"]), min(float(frame["height"]), a["y2"]))


def pick_crops(track, frame_of, sharpness, settings):
    """Up to `crops` labels of a track from different moments, and why there are none."""
    edge, usable, large = settings["edge_margin"], [], False
    for a in sorted(track, key=lambda a: a["frame_id"]):
        frame = frame_of[a["frame_id"]]
        x1, y1, x2, y2 = _inside(a, frame)
        if min(x2 - x1, y2 - y1) < settings["min_side"]:
            continue
        large = True
        if min(x1, y1) > edge and x2 < frame["width"] - edge and y2 < frame["height"] - edge:
            usable.append(((x2 - x1) * (y2 - y1), a))
    if not usable:
        return [], CUT_OFF if large else TOO_SMALL
    count, picked = min(settings["crops"], len(usable)), []
    for k in range(count):
        part = usable[k * len(usable) // count:(k + 1) * len(usable) // count]
        largest = sorted(part, key=lambda p: -p[0])[:settings["candidates"]]
        picked.append(max((a for _, a in largest), key=sharpness))
    return picked, None


def _sharpness(read, frame_of):
    def measure(a):
        frame = frame_of[a["frame_id"]]
        x1, y1, x2, y2 = _inside(a, frame)
        region = math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)
        crop = picture(read(a["frame_id"]), region, SHARPNESS_SIDE, enlarge=True)
        return cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()

    return measure


def _region(a, frame, context):
    """The box with some of its surroundings, in whole pixels inside the frame."""
    dx, dy = (a["x2"] - a["x1"]) * context, (a["y2"] - a["y1"]) * context
    x1, y1, x2, y2 = _inside({"x1": a["x1"] - dx, "y1": a["y1"] - dy,
                              "x2": a["x2"] + dx, "y2": a["y2"] + dy}, frame)
    return math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)


def _question(a, frame, options, view, settings):
    shuffled = list(options)
    random.Random(f"{settings['seed']}/{a['frame_id']}/{a['track_id']}").shuffle(shuffled)
    prompt = PROMPT.format(view=filmed(view), options="\n".join(f"- {o}" for o in shuffled),
                           nothing=NOT_OBJECT, unclear=UNCLEAR)
    return Question("class_check", prompt, frame, _region(a, frame, settings["context"]),
                    settings["crop_side"], enlarge=True,
                    about={"track_id": a["track_id"], "annotation_id": a["annotation_id"]})


def questions_for(labels, frames, read, classes, view, settings):
    """Questions per track, and the reason for each track that cannot be asked about."""
    frame_of = {f["frame_id"]: f for f in frames}
    image = lru_cache(FRAMES_IN_MEMORY)(lambda frame_id: read(frame_of[frame_id]))
    options = [*(c["name"] for c in classes), NOT_OBJECT, UNCLEAR]
    asked, skipped = {}, {}
    for number, track in sorted(by_track(labels).items()):
        crops, why = pick_crops(track, frame_of, _sharpness(image, frame_of), settings)
        asked[number] = [_question(a, frame_of[a["frame_id"]], options, view, settings)
                         for a in crops]
        if why:
            skipped[number] = why
    return asked, skipped


def read_answer(reply, options):
    """The chosen option, or None if the reply is not in the asked format."""
    given = [v["answer"] for v in read_objects(reply) if isinstance(v, dict) and "answer" in v]
    names = {clean_name(g) if isinstance(g, str) else None for g in given}
    if len(names) != 1:
        return None
    [name] = names
    return name if name in options else None


def vote(answers):
    """The answer given by more than half of the crops, or unclear."""
    if answers:
        answer, count = Counter(answers).most_common(1)[0]
        if count * 2 > len(answers):
            return answer
    return UNCLEAR


def _judge_tracks(tracks, asked, skipped, answers, options):
    """What the answers say about each track, before duplicates are looked at."""
    judged, unreadable = {}, 0
    for number, track in tracks.items():
        rows = [next(answers) for _ in asked[number]]
        read = [read_answer(r["reply"], options) for r in rows]
        unreadable += read.count(None)
        votes = [r or UNCLEAR for r in read]
        verdict, name = skipped.get(number) or vote(votes), class_of(track)
        other = verdict not in (name, NOT_OBJECT, UNCLEAR, TOO_SMALL, CUT_OFF)
        judged[number] = {
            "track_id": number, "class_name": name, "labels": len(track), "votes": votes,
            "answers": [r["answer_id"] for r in rows], "verdict": verdict,
            "suggested": verdict if other else None, "duplicate_of": None, "undecided_with": []}
    return judged, unreadable


def _settle_duplicates(judged, groups):
    """Keep the tracks whose class fits the object best, by the votes on all its tracks."""
    settled = dict(judged)
    for group in groups:
        fits = vote([v for t in group for v in judged[t]["votes"]])
        keep = [t for t in group if judged[t]["class_name"] == fits]
        for t in group:
            if t in keep:
                continue
            settled[t] = {**judged[t], **(
                {"duplicate_of": keep[0], "suggested": fits} if keep
                else {"undecided_with": [o for o in group if o != t]})}
    return settled


def _reasons(t, judged):
    """Why a track is doubtful, or why nothing can be said about it."""
    reasons, name, verdict = [], t["class_name"], t["verdict"]
    if verdict != name:
        count = f"{t['votes'].count(verdict)} of {len(t['votes'])} crops"
        detail = verdict if verdict in (TOO_SMALL, CUT_OFF) else \
            "the crops give no clear answer" if verdict == UNCLEAR else \
            f"looks like {verdict}, not {name} ({count})"
        if verdict == NOT_OBJECT:
            detail = f"does not look like an object ({count})"
        reasons.append({"check": "class_check", "detail": detail, "answers": t["answers"]})
    if t["duplicate_of"] is not None:
        kept = judged[t["duplicate_of"]]
        reasons.append({"check": "duplicate", "detail": (
            f"also tracked as {kept['class_name']} (track {kept['track_id']}), which fits better")})
    elif t["undecided_with"]:
        others = ", ".join(f"{judged[o]['class_name']} (track {o})" for o in t["undecided_with"])
        reasons.append({"check": "duplicate", "detail": (
            f"also tracked as {others}, and the check does not show which class fits")})
    return reasons


def _status(t):
    if t["duplicate_of"] is not None or t["undecided_with"]:
        return "doubtful"
    if t["verdict"] == t["class_name"]:
        return "passed"
    return "not_checked" if t["verdict"] in (UNCLEAR, TOO_SMALL, CUT_OFF) else "doubtful"


def check_classes(ask, labels, frames, read, classes, view, settings, run_id):
    """One quality record per label that no person has reviewed, and the result per track.

    `ask` takes questions and gives one stored answer for each.
    """
    labels = [a for a in labels if not is_reviewed(a)]
    tracks = dict(sorted(by_track(labels).items()))
    asked, skipped = questions_for(labels, frames, read, classes, view, settings)
    questions = [q for number in tracks for q in asked[number]]
    options = {*(c["name"] for c in classes), NOT_OBJECT, UNCLEAR}
    judged, unreadable = _judge_tracks(tracks, asked, skipped, iter(ask(questions)), options)
    judged = _settle_duplicates(judged, find_duplicates(labels, frames, settings))

    rows, per_class = [], defaultdict(Counter)
    for number, track in tracks.items():
        status, reasons = _status(judged[number]), _reasons(judged[number], judged)
        per_class[judged[number]["class_name"]][status] += len(track)
        rows += [{"check_id": new_id("chk"), "annotation_id": a["annotation_id"],
                  "recording_id": a["recording_id"], "run_id": run_id, "status": status,
                  "reasons": reasons} for a in track]
    totals = Counter(r["status"] for r in rows)
    return rows, {
        **{s: totals[s] for s in ("passed", "doubtful", "not_checked")},
        "questions": len(questions), "unreadable": unreadable,
        "per_class": {n: dict(c) for n, c in sorted(per_class.items())},
        "tracks": list(judged.values())}


def suggestions(check_run):
    """The class the check suggests, for each track where it differs from the label."""
    return {t["track_id"]: t["suggested"] for t in check_run["stats"]["tracks"] if t["suggested"]}


def relabelled(labels, suggested, same_iou):
    """Copies of the labels whose class changes, leaving out what a person has reviewed.

    A label stays as it is if the object already has a box of the suggested class in that frame.
    """
    def box(a):
        return Box(a["x1"], a["y1"], a["x2"], a["y2"], 0.0, "")

    present, changed = defaultdict(list), []
    for a in labels:
        present[a["frame_id"], a["class_name"]].append(box(a))
    for a in labels:
        name = suggested.get(a["track_id"])
        if name is None or is_reviewed(a) or name == a["class_name"]:
            continue
        there = present[a["frame_id"], name]
        if all(iou(box(a), other) < same_iou for other in there):
            there.append(box(a))
            changed.append({**a, "class_name": name})
    return changed


def relabel_rows(labels, suggested, same_iou, run_id):
    """New annotation records that name the label they stand in for."""
    keep = ("frame_id", "recording_id", "class_name", "score", "track_id", "pass_name",
            "model", "x1", "y1", "x2", "y2")
    rows = [{**{k: a.get(k) for k in keep}, "annotation_id": new_id("rel"), "run_id": run_id,
             "kind": "relabelled", "parent_id": a["annotation_id"]}
            for a in relabelled(labels, suggested, same_iou)]
    return rows, {"relabelled": len(rows)}
