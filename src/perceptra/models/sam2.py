"""SAM 2.1 masks from boxes through transformers."""

import cv2
import numpy as np
import torch

from perceptra.models import release_gpu


class Sam2Segmenter:
    def __init__(self, settings):
        from transformers import Sam2Model, Sam2Processor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.half = settings["half_precision"] and self.device == "cuda"
        self.group = settings["boxes_per_pass"]
        source = {"revision": settings["revision"]}
        self.processor = Sam2Processor.from_pretrained(settings["weights"], **source)
        self.model = Sam2Model.from_pretrained(
            settings["weights"], **source).to(self.device).eval()

    @torch.inference_mode()
    def segment(self, image, boxes):
        """One full-frame mask per box. The image is encoded once, boxes run in groups."""
        if not boxes:
            return np.zeros((0, *image.shape[:2]), bool)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        encoded = self.processor(images=rgb, return_tensors="pt").to(self.device)
        sizes, masks = encoded["original_sizes"], []
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.half):
            embeddings = self.model.get_image_embeddings(encoded["pixel_values"])
            for start in range(0, len(boxes), self.group):
                group = [[float(v) for v in box] for box in boxes[start:start + self.group]]
                prompt = self.processor(input_boxes=[group], original_sizes=sizes,
                                        return_tensors="pt").to(self.device)
                out = self.model(input_boxes=prompt["input_boxes"], image_embeddings=embeddings,
                                 multimask_output=False)
                full = self.processor.post_process_masks(out.pred_masks.float(), sizes)[0]
                masks.append(full[:, 0].cpu().numpy().astype(bool))
        return np.concatenate(masks)

    def close(self):
        self.model = None
        release_gpu()
