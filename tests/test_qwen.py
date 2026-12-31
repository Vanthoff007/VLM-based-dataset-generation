"""How a question is put to the model. The model itself is not loaded."""

import numpy as np
import pytest
import torch

from perceptra.models.qwen import QwenModel


class Processor:
    def apply_chat_template(self, messages, **options):
        assert not options["tokenize"] and not options["enable_thinking"]
        return "<question>"

    def __call__(self, text, images, return_tensors):
        self.text = text[0]
        return Inputs(input_ids=torch.zeros(1, 4, dtype=torch.int64))

    def batch_decode(self, tokens, skip_special_tokens):
        assert tokens.shape[1] == 2
        return ['car"}']


class Inputs(dict):
    def to(self, device):
        return self


class Model:
    device = "cpu"

    def generate(self, input_ids, max_new_tokens, do_sample):
        return torch.zeros(1, 6, dtype=torch.int64)


@pytest.mark.parametrize(("start", "reply"), [
    ('{"answer": "', '{"answer": "car"}'), (None, 'car"}')])
def test_the_start_of_the_reply_can_be_given(start, reply):
    model = QwenModel.__new__(QwenModel)
    model.settings = {"max_new_tokens": 5, "reply_start": start}
    model.processor, model.model = Processor(), Model()
    assert model.ask(np.zeros((8, 8, 3), np.uint8), "What is it?") == reply
    assert model.processor.text == "<question>" + (start or "")
