"""Train a small detector on labelled pictures. A stopped training goes on where it was."""

import copy
import json
import logging
import math
import os
import time

import cv2
import numpy as np
import torch

from perceptra.models import rfdetr
from perceptra.runs import key_of
from perceptra.samples import crop_sample, flip, random_window

log = logging.getLogger("perceptra")
PROGRESS_SECONDS = 30
NO_SCORE = -15.0  # before the sigmoid: a score of 0.0000003, still safe to take the logarithm of


def learning_rate(step, steps, warmup):
    """Share of the full rate: a short rise, then a cosine down to almost nothing."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


class Crops(torch.utils.data.Dataset):
    """Random parts of the pictures. Item n is always the same one, whoever asks for it."""

    def __init__(self, samples, names, settings, first):
        self.samples, self.settings, self.first = samples, settings, first
        self.number = {name: i for i, name in enumerate(names)}

    def __len__(self):
        return self.settings["steps"] * self.settings["accumulate"] * self.settings["batch"] \
            - self.first

    def __getitem__(self, index):
        index += self.first
        settings, count = self.settings, len(self.samples)
        order = np.random.default_rng((settings["seed"], index // count)).permutation(count)
        rng = np.random.default_rng((settings["seed"], 1, index))
        sample = self.samples[order[index % count]]
        image = cv2.imread(str(sample["path"]))
        if image is None:
            raise ValueError(f"cannot read {sample['path']}")
        window = random_window(image.shape[1], image.shape[0], sample["objects"], rng,
                               {**settings, "crop": sample.get("crop", settings["crop"])})
        image, objects = crop_sample(image, sample["objects"], window, settings["side"],
                                     settings["min_visible"])
        for axis in (1, 0) if settings["flip_vertical"] else (1,):
            if rng.random() < 0.5:
                image, objects = flip(image, objects, axis)
        image = np.clip(image * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20), 0, 255)
        return rfdetr.to_tensor(image.astype(np.uint8)), self._target(objects, sample)

    def _target(self, objects, sample):
        side = self.settings["side"]
        boxes = [((x1 + x2) / 2 / side, (y1 + y2) / 2 / side, (x2 - x1) / side, (y2 - y1) / side)
                 for x1, y1, x2, y2 in (o["box"] for o in objects)]
        target = {"class_labels": torch.tensor([self.number[o["name"]] for o in objects],
                                               dtype=torch.int64),
                  "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)}
        if "labelled" in sample:
            target["labelled"] = torch.tensor([name in sample["labelled"] for name in self.number])
        return target


def _together(items):
    return torch.stack([image for image, _ in items]), [target for _, target in items]


def _groups(model, settings):
    """The pretrained backbone learns more slowly than the rest."""
    slow = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    fast = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    return [{"params": fast, "full": settings["learning_rate"], "lr": 0.0},
            {"params": slow, "full": settings["backbone_rate"], "lr": 0.0}]


def _save(path, **state):
    partial = path.with_suffix(".partial")
    torch.save(state, partial)
    os.replace(partial, path)


@torch.no_grad()
def _follow(average, model, share):
    for a, b in zip(average.state_dict().values(), model.state_dict().values(), strict=True):
        if a.is_floating_point():
            a.lerp_(b, 1 - share)
        else:
            a.copy_(b)


def only_labelled(loss_function):
    """A loss that leaves alone the classes a picture has no labels for.

    Someone on foot in a picture with labels for vehicles only is not background. Scores of such
    classes are replaced by a constant close to zero, so they add no loss and no gradient.
    """
    def apply(logits, labels, device, boxes, config, every_logits, every_boxes, first_logits,
              first_boxes):
        if any("labelled" in t for t in labels):
            skip = ~torch.stack([t["labelled"] for t in labels])[:, None]  # picture, box, class
            logits, every_logits, first_logits = (
                None if x is None else x.masked_fill(skip, NO_SCORE)
                for x in (logits, every_logits, first_logits))
        return loss_function(logits, labels, device, boxes, config, every_logits, every_boxes,
                             first_logits, first_boxes)
    return apply


def _loss(model, pixels, targets, settings, device):
    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
    with torch.autocast(device, dtype=torch.bfloat16, enabled=settings["half_precision"]):
        return model(pixel_values=pixels.to(device), labels=targets).loss


def _learn(loss, share):
    """Add one share of the gradients. Returns that share of the loss."""
    if not torch.isfinite(loss):
        raise ValueError("the loss is no longer a number; lower the learning rate")
    (loss * share).backward()
    return loss.item() * share


def _batch(model, pixels, targets, settings, device):
    """Learn from one batch; picture by picture if it has too many objects for the memory."""
    try:
        loss = _loss(model, pixels, targets, settings, device)
    except torch.cuda.OutOfMemoryError:
        loss = None
    if loss is not None:
        return _learn(loss, 1 / settings["accumulate"])
    if len(targets) == 1:
        raise RuntimeError("one picture alone needs too much GPU memory; lower train.side")
    log.info("train: a batch with %d objects did not fit, so its pictures go one by one",
             sum(len(t.get("class_labels", ())) for t in targets))
    torch.cuda.empty_cache()
    share = 1 / settings["accumulate"] / len(targets)
    return sum(_learn(_loss(model, pixels[i:i + 1], targets[i:i + 1], settings, device), share)
               for i in range(len(targets)))


def _step(model, optimiser, batches, settings, device):
    """One update from `accumulate` batches. Returns the mean loss."""
    total = 0.0
    for _ in range(settings["accumulate"]):
        pixels, targets = next(batches)
        total += _batch(model, pixels, targets, settings, device)
    torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip"])
    optimiser.step()
    optimiser.zero_grad(set_to_none=True)
    return total


def _identity(sample):
    more = {k: sample[k] for k in ("labelled", "crop") if k in sample}
    return [sample["path"].name, sample["objects"], *([more] if more else [])]


def train_detector(samples, names, settings, out, stop_after=None):
    """Train on `samples` and write the averaged model to `out`. Returns a report.

    `stop_after` ends the work early, as an interruption would, and returns None.
    """
    if not samples:
        raise ValueError("there is nothing to train on")
    key = key_of(samples=[_identity(s) for s in samples], names=names,
                 settings={k: v for k, v in settings.items() if k not in ("workers", "save_every")})
    out.mkdir(parents=True, exist_ok=True)
    done, state_file = out / "training.json", out / "state.pt"
    if done.exists():
        report = json.loads(done.read_text())
        _same(report["key"], key, out)
        return report
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(settings["seed"])
    model = rfdetr.with_classes(rfdetr.load_pretrained(settings), names).to(device).train()
    average = copy.deepcopy(model).eval()
    model.loss_function = only_labelled(model.loss_function)
    optimiser = torch.optim.AdamW(_groups(model, settings), weight_decay=settings["weight_decay"])
    start, seconds, losses = 0, 0.0, []
    if state_file.exists():
        state = torch.load(state_file, map_location=device, weights_only=True)
        _same(state["key"], key, out)
        model.load_state_dict(state["model"])
        average.load_state_dict(state["average"])
        optimiser.load_state_dict(state["optimiser"])
        start, seconds, losses = state["step"], state["seconds"], state["losses"]
    resumed_at = start
    per_step = settings["batch"] * settings["accumulate"]
    batches = iter(torch.utils.data.DataLoader(
        Crops(samples, names, settings, start * per_step), batch_size=settings["batch"],
        num_workers=settings["workers"], collate_fn=_together))
    began = reported = time.monotonic()
    for step in range(start, settings["steps"]):
        for group in optimiser.param_groups:
            group["lr"] = group["full"] * learning_rate(step, settings["steps"],
                                                        settings["warmup"])
        losses.append(round(_step(model, optimiser, batches, settings, device), 4))
        # Early on, the average follows closely: it should not remember the untrained model.
        _follow(average, model, min(settings["average"], (step + 1) / (step + 10)))
        now = time.monotonic()
        if now - reported >= PROGRESS_SECONDS:
            reported, each = now, (now - began) / (step + 1 - start)
            log.info("train: %d of %d steps, loss %.2f, %.2f s per step, about %.0f min left",
                     step + 1, settings["steps"], np.mean(losses[-50:]), each,
                     each * (settings["steps"] - step - 1) / 60)
        if (step + 1) % settings["save_every"] == 0 or step + 1 == stop_after:
            _save(state_file, key=key, model=model.state_dict(), average=average.state_dict(),
                  optimiser=optimiser.state_dict(), step=step + 1, losses=losses,
                  seconds=seconds + now - began)
        if step + 1 == stop_after:
            return None
    average.save_pretrained(out)
    report = {"key": key, "steps": settings["steps"], "samples": len(samples), "classes": names,
              "settings": settings, "resumed_at": resumed_at,
              "seconds": round(seconds + time.monotonic() - began, 1),
              "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20)
              if device == "cuda" else None,
              "loss_first": float(np.mean(losses[:50])), "loss_last": float(np.mean(losses[-50:]))}
    done.write_text(json.dumps(report, indent=1))
    state_file.unlink(missing_ok=True)
    return report


def _same(old, new, out):
    if old != new:
        raise ValueError(f"{out} was trained on other samples or settings; use another folder")
