"""Questions to the vision-language model: pictures, stored answers and resuming."""
from contextlib import contextmanager

import numpy as np
import pytest

from perceptra.asking import Question, ask_all, picture, read_objects

SETTINGS = {"model": "fake", "weights": "w", "revision": "r", "quantise_4bit": True,
            "max_new_tokens": 9, "save_every": 2, "crops": 3}
FRAME = {"frame_id": "f0", "recording_id": "rec"}
IMAGE = np.zeros((40, 80, 3), np.uint8)


class Model:
    def __init__(self, fail_at=None):
        self.asked, self.loads, self.fail_at = [], 0, fail_at

    def ask(self, image, prompt):
        if self.fail_at == len(self.asked):
            raise KeyboardInterrupt
        self.asked.append((image.shape, prompt))
        return f"reply to {prompt}"

    @contextmanager
    def load(self):
        self.loads += 1
        yield self


def questions(n):
    return [Question("test", f"q{i}", FRAME, (0, 0, 20, 20), 32) for i in range(n)]


def ask(store, model, n, settings=SETTINGS):
    return ask_all(store, questions(n), settings, lambda _: IMAGE, model.load)


def test_answers_are_stored_with_model_prompt_and_picture(store):
    [row] = ask(store, Model(), 1)
    [kept] = store.rows("answers")
    assert kept["answer_id"] == row["answer_id"] and kept["reply"] == "reply to q0"
    assert (kept["model"], kept["revision"], kept["prompt"], kept["purpose"]) == (
        "w", "r", "q0", "test")
    assert kept["picture"] == {"frame_id": "f0", "region": [0, 0, 20, 20], "side": 32}


def test_an_interrupted_round_goes_on_where_it_stopped(store):
    with pytest.raises(KeyboardInterrupt):
        ask(store, Model(fail_at=3), 5)
    assert len(store.rows("answers")) == 3
    second = Model()
    assert [r["reply"] for r in ask(store, second, 5)] == [f"reply to q{i}" for i in range(5)]
    assert [p for _, p in second.asked] == ["q3", "q4"]


def test_the_model_is_not_loaded_when_every_answer_is_known(store):
    ask(store, Model(), 2)
    model = Model()
    ask(store, model, 2, SETTINGS | {"crops": 1})  # a setting that does not change the answer
    assert model.loads == 0


def test_another_model_revision_is_asked_again(store):
    ask(store, Model(), 2)
    model = Model()
    ask(store, model, 2, SETTINGS | {"revision": "other"})
    assert len(model.asked) == 2


def test_the_same_question_is_asked_once(store):
    model = Model()
    rows = ask_all(store, questions(1) * 3, SETTINGS, lambda _: IMAGE, model.load)
    assert len(rows) == 3 and len(model.asked) == 1


def test_pictures_are_cut_out_and_only_enlarged_on_request():
    assert picture(IMAGE, None, 40).shape == (20, 40, 3)
    assert picture(IMAGE, (0, 0, 20, 10), 32).shape == (10, 20, 3)
    assert picture(IMAGE, (0, 0, 20, 10), 32, enlarge=True).shape == (16, 32, 3)


def test_json_is_found_between_other_text():
    assert read_objects('Sure: ```{"a": 1}``` and {"b": [2]} {broken') == [{"a": 1}, {"b": [2]}]
