"""Class proposals from a Qwen vision-language model, optionally in 4-bit."""

import cv2
import torch
from PIL import Image

from perceptra.models import release_gpu

PROMPT = """These {count} images are frames from one video. List the kinds of physical objects \
that a robot's object detector should learn from this video.

Rules:
- Only include objects you can actually see and that can be counted and boxed one by one.
- Leave out surfaces and regions such as road, sky, grass, wall, building or shadow.
- Use short, common, singular English names, such as "car" or "traffic light".
- Do not list parts of an object you already list, and do not list two names for one thing.
- Start with the most frequent object. Give at most {max_classes}.

Answer only with a JSON list like this:
[{{"name": "...", "definition": "one short sentence saying what counts"}}]"""


class QwenProposer:
    def __init__(self, settings):
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        self.settings = settings
        source = {"revision": settings["revision"]}
        options = {"dtype": torch.bfloat16}
        if settings["quantise_4bit"]:
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )
        self.processor = AutoProcessor.from_pretrained(settings["weights"], **source)
        self.model = AutoModelForImageTextToText.from_pretrained(
            settings["weights"], device_map={"": 0 if torch.cuda.is_available() else "cpu"},
            **source, **options,
        ).eval()

    @torch.inference_mode()
    def propose(self, images, max_classes):
        prompt = PROMPT.format(count=len(images), max_classes=max_classes)
        content = [{"type": "image", "image": self._shrink(image)} for image in images]
        content.append({"type": "text", "text": prompt})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", enable_thinking=False,
        ).to(self.model.device)
        out = self.model.generate(
            **inputs, max_new_tokens=self.settings["max_new_tokens"], do_sample=False
        )
        reply = self.processor.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )[0]
        return reply, prompt

    def _shrink(self, image):
        h, w = image.shape[:2]
        scale = min(1.0, self.settings["image_side"] / max(h, w))
        small = cv2.resize(image, (round(w * scale), round(h * scale)),
                           interpolation=cv2.INTER_AREA)
        return Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

    def close(self):
        self.model = None
        release_gpu()
