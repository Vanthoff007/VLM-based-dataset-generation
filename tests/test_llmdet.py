import torch

from perceptra.models.llmdet import build_prompt, class_scores, token_spans


def test_prompt_and_character_spans():
    text, spans = build_prompt(["car", "traffic light"])
    assert text == "car. traffic light."
    assert [text[a:b] for a, b in spans] == ["car", "traffic light"]


def test_tokens_are_assigned_to_their_class():
    # [CLS] car . traffic light . [SEP]
    offsets = [(0, 0), (0, 3), (3, 4), (5, 12), (13, 18), (18, 19), (0, 0)]
    assert token_spans(offsets, [(0, 3), (5, 18)]) == [[1], [3, 4]]


def test_class_score_is_the_mean_over_its_tokens():
    probs = torch.tensor([[0.0, 0.9, 0.0, 0.2, 0.6, 0.0]])
    scores = class_scores(probs, [[1], [3, 4]])
    assert torch.allclose(scores, torch.tensor([[0.9, 0.4]]))
