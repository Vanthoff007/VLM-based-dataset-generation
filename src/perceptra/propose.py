"""Class proposals, by one of two methods; the settings choose one for each view.

`tiles`: a model looks at full frames and at zoomed-in tiles, one picture at a time.
`together`: it sees a few full frames in one question and gives one, usually shorter, list.

With tiles, each class is counted by where it was seen. A list of usual classes for a kind of scene can be
put to the model as well, to confirm by looking. Its answers are combined by fixed rules here.
"""

from collections import defaultdict

from perceptra.asking import Question, filmed, read_objects
from perceptra.classes import clean_name, parse_proposal
from perceptra.tiling import make_tiles

# Raise this when the rules below change, so that stored results are not reused.
PROPOSE_LOGIC = 1
CONFIRM_MODE, ADD_ALL, ONLY = "confirm", "add_all", "only"
STARTER_MODES = (CONFIRM_MODE, ADD_ALL, ONLY)
TILES, TOGETHER = "tiles", "together"
MODEL, STARTER, BOTH = "model", "starter", "both"

OPEN = """This image is {part} a video{view}. List the kinds of physical objects in it that a \
robot's object detector should learn. Look carefully for small objects too.

Rules:
- Only include objects you can actually see and that can be counted and boxed one by one.
- Leave out surfaces and regions such as road, sky, grass, wall, building or shadow.
- Use short, common, singular English names, such as "car" or "traffic light".
- Do not list parts of an object you already list, and do not list two names for one thing.
- Give at most {max_classes}. If there is no such object, answer [].

Answer only with a JSON list like this:
[{{"name": "...", "definition": "one short sentence saying what counts"}}]"""

OPEN_TOGETHER = """These {count} images are frames from one video. List the kinds of physical \
objects that a robot's object detector should learn from this video.

Rules:
- Only include objects you can actually see and that can be counted and boxed one by one.
- Leave out surfaces and regions such as road, sky, grass, wall, building or shadow.
- Use short, common, singular English names, such as "car" or "traffic light".
- Do not list parts of an object you already list, and do not list two names for one thing.
- Start with the most frequent object. Give at most {max_classes}.

Answer only with a JSON list like this:
[{{"name": "...", "definition": "one short sentence saying what counts"}}]"""

CONFIRM = """This image is {part} a video{view}. Which of these kinds of objects can you \
actually see in it? Look carefully for small objects too.

{options}

Leave out every kind that you cannot see. If you see none of them, answer [].
Answer only with a JSON list of names from the list above, like this: ["...", "..."]"""


def _spread(frames, count):
    """`count` frames from the middle of equal parts of the clip."""
    n = min(count, len(frames))
    return [frames[int((k + 0.5) * len(frames) / n)] for k in range(n)]


def _of_view(view, settings):
    return settings["by_view"][view if view in settings["by_view"] else "unknown"]


def method_for(view, settings):
    """How to look for classes in this view. A starter list can only be used with tiles."""
    method = _of_view(view, settings)["method"]
    if method not in (TILES, TOGETHER):
        raise ValueError(f"propose.by_view: method must be {TILES} or {TOGETHER}, not {method!r}")
    return TILES if settings["scene"] is not None else method


def propose_together(ask, frames, settings):
    """Classes from one question about a few frames. `ask` takes the frames and the prompt."""
    if not frames:
        raise ValueError("the recording has no frames to look at")
    limits = settings["together"]
    shown = _spread(frames, limits["frames"])
    prompt = OPEN_TOGETHER.format(count=len(shown), max_classes=limits["max_classes"])
    reply = ask(shown, prompt)
    classes = parse_proposal(reply, limits["max_classes"])
    return classes, {"classes": classes, "reply": reply, "prompt": prompt,
                     "frames": [f["frame_id"] for f in shown]}


def pictures(frames, view, settings):
    """(frame, region) for each picture to show; the region is None for a full frame."""
    s = _of_view(view, settings)
    shown = [(f, None) for f in _spread(frames, s["full_frames"])]
    for f in _spread(frames, s["tiled_frames"]):
        size = round(s["tile_share"] * max(f["width"], f["height"]))
        shown += [(f, tile) for tile in
                  make_tiles(f["width"], f["height"], size, settings["tile_overlap"])]
    return shown


def _starter_list(settings):
    if settings["scene"] is None:
        return []
    if settings["starter"] not in STARTER_MODES:
        raise ValueError(f"propose.starter must be {' or '.join(STARTER_MODES)}, "
                         f"not {settings['starter']!r}")
    for entry in settings["starter_lists"]:
        if entry["scene"] == settings["scene"]:
            return [{**c, "name": clean_name(c["name"])} for c in entry["classes"]]
    known = sorted(entry["scene"] for entry in settings["starter_lists"])
    raise ValueError(f"no starter list for scene {settings['scene']!r}; known: {known}")


def questions_for(frames, view, settings):
    """All open questions, then those that put the starter list to the model."""
    shown, starter = pictures(frames, view, settings), _starter_list(settings)

    def ask(purpose, text, **more):
        return [Question(purpose, text.format(
            part="one part of a frame of" if region else "one frame of", view=filmed(view),
            **more), frame, region, settings["image_side"]) for frame, region in shown]

    asked = ask("propose", OPEN, max_classes=settings["max_classes"])
    if starter and settings["starter"] != ADD_ALL:
        asked += ask("confirm", CONFIRM, options="\n".join(f"- {c['name']}" for c in starter))
    return asked


class _Names:
    """One name per kind of object: synonyms from the settings, and plurals of known names."""

    def __init__(self, settings, starter):
        self.known = {clean_name(other): clean_name(group["name"])
                      for group in settings["synonyms"] for other in group["also"]}
        # A starter list may use a name that is a synonym elsewhere. Its own choice wins.
        self.known |= {c["name"]: c["name"] for c in starter}

    def __call__(self, name, seen):
        name = clean_name(name)
        single = name.removesuffix("s")
        if name not in self.known and (single in seen or single in self.known
                                       or single in self.known.values()):
            name = single
        return self.known.get(name, name)


def _read_open(reply, limit):
    """Classes in a reply, and whether it could be read; an empty list is a valid answer."""
    try:
        return parse_proposal(reply, limit), True
    except ValueError:
        return [], [] in read_objects(reply, "[")


def _read_confirmed(reply, options):
    lists = [v for v in read_objects(reply, "[") if isinstance(v, list)]
    names = {clean_name(n) for v in lists for n in v if isinstance(n, str)}
    return [{"name": n} for n in options if n in names], bool(lists)


class _Sightings:
    """Where each class was seen."""

    def __init__(self):
        self.places = defaultdict(set)

    def add(self, name, question):
        self.places[name].add((question.frame["frame_id"], question.region))

    def support(self, name):
        places = self.places.get(name, ())
        return {"tiles": sum(region is not None for _, region in places),
                "frames": len({frame for frame, _ in places})}

    def enough(self, needed):
        return {n for n in self.places if self.support(n)["frames"] >= needed}


def _tally(questions, answers, starter, settings):
    """Sightings by the open questions, by the starter questions and by both together."""
    seen = {"propose": _Sightings(), "confirm": _Sightings(), "all": _Sightings()}
    definitions, unreadable = {c["name"]: c.get("definition", "") for c in starter}, 0
    canonical, options = _Names(settings, starter), [c["name"] for c in starter]
    for q, answer in zip(questions, answers, strict=True):
        found, readable = _read_open(answer["reply"], settings["max_classes"]) \
            if q.purpose == "propose" else _read_confirmed(answer["reply"], options)
        unreadable += not readable
        for c in found:
            name = canonical(c["name"], seen["all"].places)
            seen[q.purpose].add(name, q)
            seen["all"].add(name, q)
            if name == clean_name(c["name"]) or name not in definitions:
                definitions.setdefault(name, c.get("definition", ""))
    return seen, definitions, unreadable


def _choose(seen, starter, settings, frames_shown):
    """Class names in order of support, with their source, and what was left out."""
    everything, needed = seen["all"], min(settings["min_frames"], frames_shown)
    by_model, confirmed = seen["propose"].enough(needed), seen["confirm"].enough(needed)
    added = {c["name"] for c in starter} if settings["starter"] == ADD_ALL else set()
    chosen = by_model | confirmed | added or set(everything.places)
    listed = {c["name"] for c in starter}
    if listed and settings["starter"] == ONLY:
        chosen &= listed

    def order(name):
        s = everything.support(name)
        return name not in added, -s["frames"], -s["tiles"], name

    ranked = sorted(chosen, key=order)[:max(settings["max_classes"], len(added))]
    from_starter = confirmed | added | (chosen & listed if settings["starter"] == ONLY else set())
    source = {n: BOTH if n in from_starter and n in seen["propose"].places
              else STARTER if n in from_starter else MODEL for n in ranked}
    dropped = {n: everything.support(n) for n in sorted(everything.places) if n not in source}
    return source, dropped


def propose_classes(ask, frames, view, settings):
    """The proposed classes and counts. `ask` takes questions and gives one answer for each."""
    if not frames:
        raise ValueError("the recording has no frames to look at")
    questions, starter = questions_for(frames, view, settings), _starter_list(settings)
    answers = ask(questions)
    seen, definitions, unreadable = _tally(questions, answers, starter, settings)
    shown = {(q.frame["frame_id"], q.region) for q in questions}
    source, dropped = _choose(seen, starter, settings, len({f for f, _ in shown}))
    if not source:
        raise ValueError("the model proposed no classes; "
                         f"{unreadable} of {len(questions)} replies could not be read")
    classes = [{"name": n, "definition": definitions.get(n, ""), "source": s,
                "support": seen["all"].support(n)} for n, s in source.items()]
    tiles = sum(region is not None for _, region in shown)
    return classes, {
        "classes": classes, "dropped": dropped, "questions": len(questions),
        "unreadable": unreadable, "tiles": tiles, "full_frames": len(shown) - tiles}
