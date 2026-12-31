"""Put questions about pictures to a vision-language model, one picture at a time.

Every answer is stored with its model, prompt and picture, a few at a time. A question that was
answered before is never asked again, so an interrupted round goes on where it stopped.
"""

import json
import logging
import time
from dataclasses import dataclass, field

import cv2

from perceptra.runs import key_of
from perceptra.store import new_id

log = logging.getLogger("perceptra")
# The settings that can change an answer. Others may change without asking everything again.
MODEL_SETTINGS = ("model", "weights", "revision", "quantise_4bit", "max_new_tokens",
                  "reply_start")
PROGRESS_SECONDS = 30
VIEW_WORDS = {"eye-level": "at eye level", "high-angle": "from high above, at an angle",
              "top-down": "from high above, looking straight down"}


@dataclass(frozen=True)
class Question:
    purpose: str
    prompt: str
    frame: dict
    region: tuple | None  # part of the frame as (x1, y1, x2, y2); None shows all of it
    side: int             # longer side of the picture shown to the model
    enlarge: bool = False
    about: dict = field(default_factory=dict)  # track_id and annotation_id, where it has them

    def key(self, settings):
        return key_of(model={k: settings.get(k) for k in MODEL_SETTINGS}, prompt=self.prompt,
                      frame=self.frame["frame_id"], side=self.side, enlarge=self.enlarge,
                      region=self.region and list(self.region))


def filmed(view):
    """How the camera looked at the scene, as part of a sentence."""
    return f" filmed {VIEW_WORDS[view]}" if view in VIEW_WORDS else ""


def picture(image, region, side, enlarge=False):
    """Cut out a region and bring its longer side to `side`; small ones grow only if asked to."""
    if region:
        x1, y1, x2, y2 = region
        image = image[y1:y2, x1:x2]
    h, w = image.shape[:2]
    scale = side / max(h, w)
    if scale >= 1 and not enlarge:
        return image
    size = max(1, round(w * scale)), max(1, round(h * scale))
    return cv2.resize(image, size,
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def read_objects(reply, opening="{"):
    """All complete JSON values in a reply that start with `opening`, skipping other text."""
    found, at, decoder = [], reply.find(opening), json.JSONDecoder()
    while at >= 0:
        try:
            value, end = decoder.raw_decode(reply, at)
            found.append(value)
        except json.JSONDecodeError:
            end = at + 1
        at = reply.find(opening, end)
    return found


def _row(question, key, settings, reply, seconds):
    return {
        "answer_id": new_id("ans"), "recording_id": question.frame["recording_id"],
        "question_key": key, "purpose": question.purpose, "model": settings["weights"],
        "revision": settings["revision"], "prompt": question.prompt, "reply": reply,
        "picture": {"frame_id": question.frame["frame_id"], "side": question.side,
                    "region": question.region and list(question.region)},
        "track_id": question.about.get("track_id"),
        "annotation_id": question.about.get("annotation_id"), "duration_s": seconds,
    }


def known_answers(store, recording_id):
    return {r["question_key"]: r for r in store.rows("answers", recording_id=recording_id)}


def _ask_open(store, model, questions, settings, read):
    """Ask and store. The answers so far are kept even when the round is cut short."""
    fresh, waiting, started = {}, [], time.monotonic()
    reported = started
    try:
        for done, (key, q) in enumerate(questions.items()):
            now = time.monotonic()
            if done and now - reported >= PROGRESS_SECONDS:
                reported, each = now, (now - started) / done
                log.info("%s: %d of %d questions, %.1f s each, about %.0f min left", q.purpose,
                         done, len(questions), each, each * (len(questions) - done) / 60)
            shown = picture(read(q.frame), q.region, q.side, q.enlarge)
            before = time.perf_counter()
            reply = model.ask(shown, q.prompt)
            fresh[key] = _row(q, key, settings, reply, time.perf_counter() - before)
            waiting.append(fresh[key])
            if len(waiting) >= settings["save_every"]:
                batch, waiting = waiting, []
                store.append("answers", batch)
    finally:
        store.append("answers", waiting)
    return fresh


def ask_all(store, questions, settings, read, load_model):
    """The stored answer to each question, asking the model only what is still open.

    `load_model` gives a context manager and is not called when every answer is known.
    """
    if not questions:
        return []
    keys = [q.key(settings) for q in questions]
    known = known_answers(store, questions[0].frame["recording_id"])
    still_open = {k: q for k, q in zip(keys, questions, strict=True) if k not in known}
    if still_open:
        with load_model() as model:
            known |= _ask_open(store, model, still_open, settings, read)
    return [known[k] for k in keys]
