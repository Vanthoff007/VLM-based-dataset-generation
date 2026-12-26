"""OWLv2 open-vocabulary detection through transformers, as a second opinion on labels."""

import cv2
import torch

from perceptra.models import release_gpu
from perceptra.tiling import Box

TEMPLATE = "a photo of a {}"  # the wording the model was trained with


class Owlv2Detector:
    def __init__(self, settings):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.half = settings["half_precision"] and self.device == "cuda"
        self.min_score = settings["score"]
        source = {"revision": settings["revision"]}
        self.processor = Owlv2Processor.from_pretrained(settings["weights"], **source)
        self.model = Owlv2ForObjectDetection.from_pretrained(
            settings["weights"], **source).to(self.device).eval()

    @torch.inference_mode()
    def detect(self, images, prompts):
        rgb = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images]
        text = [[TEMPLATE.format(p) for p in prompts]] * len(rgb)
        inputs = self.processor(text=text, images=rgb, return_tensors="pt").to(self.device)
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.half):
            out = self.model(**inputs)
        # The model pads images to a square; the processor allows for that when it scales boxes.
        found = self.processor.post_process_grounded_object_detection(
            outputs=out, threshold=self.min_score, target_sizes=[i.shape[:2] for i in images])
        return [self._boxes(result, image.shape, prompts)
                for result, image in zip(found, images, strict=True)]

    @staticmethod
    def _boxes(result, shape, prompts):
        h, w = shape[:2]
        limits = torch.tensor([w, h, w, h], dtype=torch.float32)
        corners = torch.minimum(result["boxes"].float().cpu().clamp(min=0), limits)
        return [Box(*xyxy, score, prompts[c]) for xyxy, score, c in zip(
            corners.tolist(), result["scores"].tolist(), result["labels"].tolist(), strict=True)
            if xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]]

    def close(self):
        self.model = None
        release_gpu()
