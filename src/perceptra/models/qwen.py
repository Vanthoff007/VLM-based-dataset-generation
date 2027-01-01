"""Answers about pictures from a Qwen vision-language model, optionally in 4-bit."""

import cv2
import torch
from PIL import Image

from perceptra.models import release_gpu


class QwenModel:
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
    def ask(self, image, prompt):
        """The reply to one question about a picture or a list of pictures. `reply_start` puts the first words in the model's mouth,

        so that it answers in the asked format instead of explaining itself.
        """
        start = self.settings.get("reply_start") or ""
        shown = [Image.fromarray(cv2.cvtColor(i, cv2.COLOR_BGR2RGB))
                 for i in (image if isinstance(image, list) else [image])]
        content = [*({"type": "image", "image": i} for i in shown),
                   {"type": "text", "text": prompt}]
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False,
            enable_thinking=False)
        inputs = self.processor(text=[text + start], images=shown,
                                return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **inputs, max_new_tokens=self.settings["max_new_tokens"], do_sample=False
        )
        return start + self.processor.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )[0]

    def close(self):
        self.model = None
        release_gpu()
