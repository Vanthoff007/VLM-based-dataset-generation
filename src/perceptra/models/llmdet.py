"""LLMDet open-vocabulary detection through transformers."""

import cv2
import torch

from perceptra.models import release_gpu
from perceptra.tiling import Box


def build_prompt(names):
    """One prompt for all classes, and where each class name sits in it."""
    text, spans = "", []
    for name in names:
        text += " " if text else ""
        spans.append((len(text), len(text) + len(name)))
        text += name + "."
    return text, spans


def token_spans(offsets, spans):
    """Token positions belonging to each class; `offsets` are the tokens' character ranges."""
    return [
        [i for i, (a, b) in enumerate(offsets) if b > a >= start and b <= end]
        for start, end in spans
    ]


def class_scores(token_probs, tokens_of_class):
    """Score of each class for each box: the mean over the class's own tokens."""
    return torch.stack([token_probs[:, t].mean(dim=1) for t in tokens_of_class], dim=1)


class LLMDetDetector:
    def __init__(self, settings):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.half = settings["half_precision"] and self.device == "cuda"
        self.min_score = settings["score"]
        source = {"revision": settings["revision"]}
        self.processor = AutoProcessor.from_pretrained(settings["weights"], **source)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            settings["weights"], **source
        ).to(self.device).eval()

    @torch.inference_mode()
    def detect(self, images, prompts):
        text, spans = build_prompt(prompts)
        encoded = self.processor.tokenizer(text, return_offsets_mapping=True)
        limit = self.model.config.max_text_len
        if len(encoded["input_ids"]) > limit:
            raise ValueError(f"the class list needs {len(encoded['input_ids'])} tokens but the "
                             f"detector accepts {limit}; use fewer or shorter class names")
        tokens = token_spans(encoded["offset_mapping"], spans)
        rgb = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images]
        inputs = self.processor(images=rgb, text=[text] * len(rgb), return_tensors="pt")
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.half):
            out = self.model(**inputs.to(self.device))
        results = []
        for image, logits, boxes in zip(images, out.logits, out.pred_boxes, strict=True):
            best, which = class_scores(logits.float().sigmoid(), tokens).max(dim=1)
            keep = best >= self.min_score
            h, w = image.shape[:2]
            cx, cy, bw, bh = boxes[keep].float().cpu().unbind(dim=1)
            corners = torch.stack([(cx - bw / 2) * w, (cy - bh / 2) * h,
                                   (cx + bw / 2) * w, (cy + bh / 2) * h], dim=1)
            limits = torch.tensor([w, h, w, h], dtype=torch.float32)
            corners = torch.minimum(corners.clamp(min=0), limits)
            results.append([
                Box(*xyxy, score, prompts[c])
                for xyxy, score, c in zip(corners.tolist(), best[keep].tolist(),
                                          which[keep].tolist(), strict=True)
            ])
        return results

    def close(self):
        self.model = None
        release_gpu()
