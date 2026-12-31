"""Replaceable models. A stage only relies on the small interfaces below.

To add a model, write a class with these methods and register it in the matching table.
The factories import lazily, so tests and light commands never load a deep learning library.
"""

import os
from typing import Protocol

import numpy as np

from perceptra.tiling import Box

# By default transformers downloads and runs optional speed-up code that is not pinned to a
# version. Results must be reproducible, so it stays off. Set before transformers is imported.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
# Less memory is lost to gaps, which matters on a small GPU. Set before torch is imported.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")


class VisionLanguageModel(Protocol):
    def ask(self, image: np.ndarray, prompt: str) -> str:
        """Look at one BGR image and return the raw reply to the prompt."""

    def close(self) -> None: ...


class Detector(Protocol):
    def detect(self, images: list[np.ndarray], prompts: list[str]) -> list[list[Box]]:
        """Boxes in pixels of each BGR image, labelled with the matching prompt."""

    def close(self) -> None: ...


class Segmenter(Protocol):
    def segment(self, image: np.ndarray, boxes: list[tuple]) -> np.ndarray:
        """One boolean mask of the full BGR image for each (x1, y1, x2, y2) box."""

    def close(self) -> None: ...


def _qwen(settings):
    from perceptra.models.qwen import QwenModel

    return QwenModel(settings)


def _llmdet(settings):
    from perceptra.models.llmdet import LLMDetDetector

    return LLMDetDetector(settings)


def _owlv2(settings):
    from perceptra.models.owlv2 import Owlv2Detector

    return Owlv2Detector(settings)


def _rfdetr(settings):
    from perceptra.models.rfdetr import RfDetrDetector

    return RfDetrDetector(settings)


def _sam2(settings):
    from perceptra.models.sam2 import Sam2Segmenter

    return Sam2Segmenter(settings)


VLMS = {"qwen": _qwen}
# MM Grounding DINO has the architecture LLMDet was fine-tuned from, so one class loads both.
DETECTORS = {"llmdet": _llmdet, "mm_grounding_dino": _llmdet, "owlv2": _owlv2,
             "rfdetr": _rfdetr}  # rfdetr only knows the classes it was trained on
SEGMENTERS = {"sam2": _sam2}
# Models with a common origin tend to make the same mistakes: agreement between them says little.
FAMILY = {"llmdet": "grounding_dino", "mm_grounding_dino": "grounding_dino", "owlv2": "owl",
          "rfdetr": "rfdetr"}


def release_gpu():
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
