"""Training pictures from several sets that do not label the same classes."""

import re
from pathlib import Path
from xml.etree import ElementTree

from perceptra.samples import coco_samples

ROUNDING = 1e-9


def voc_samples(labels, images, names):
    """Samples from a folder of VOC files, with the pictures in the same subfolders of `images`."""
    samples = []
    for file in sorted(Path(labels).rglob("*.xml")):
        objects = []
        for thing in ElementTree.parse(file).getroot().iter("object"):
            name, box = thing.findtext("name"), thing.find("bndbox")
            if name not in names:
                raise ValueError(f"{file} has the class {name!r}, which the table does not mention")
            objects.append({"name": names[name], "box": tuple(
                float(box.findtext(side)) for side in ("xmin", "ymin", "xmax", "ymax"))})
        samples.append({"path": Path(images) / file.relative_to(labels).with_suffix(".jpg"),
                        "objects": objects})
    if not samples:
        raise ValueError(f"no labels in {labels}")
    return samples


def clip_of(sample, pattern):
    found = re.match(pattern, sample["path"].stem)
    if not found:
        raise ValueError(f"{sample['path'].name} does not say which clip it is from")
    return found[1]


def hold_out(samples, pattern, clips, leave_out=()):
    """Whole clips go to one side or the other: neighbouring frames look almost the same.

    Those in `leave_out` go to neither.
    """
    sides = {True: [], False: []}
    seen = set()
    for s in samples:
        seen.add(clip := clip_of(s, pattern))
        if clip not in leave_out:
            sides[clip in clips].append(s)
    if missing := sorted({*clips, *leave_out} - seen):
        raise ValueError(f"no such clip: {', '.join(missing)}; there are {', '.join(sorted(seen))}")
    return sides[False], sides[True]


def spread(items, count):
    """At most `count` of them, at even distances."""
    if count is None or len(items) <= count:
        return list(items)
    return [items[i * len(items) // count] for i in range(count)]


def _read(one):
    if "voc" in one:
        return voc_samples(one["voc"], one["images"], one["classes"])
    return coco_samples(one["coco"], one["images"], one["classes"])


def mixed_samples(sets):
    """The pictures to train on and those held out, each with the classes that its set labels.

    A COCO file may name these classes per picture; that goes before those of the set.

    A class that is not labelled may still be in its pictures. Training then leaves it alone.
    """
    train, held = [], []
    for one in sets:
        more = {"labelled": sorted(set(one["classes"].values()))}
        if "crop" in one:
            more["crop"] = one["crop"]
        samples, apart = _read(one), []
        if "clip" in one:
            samples, apart = hold_out(samples, one["clip"], one["hold_out"],
                                      one.get("leave_out", ()))
            samples.sort(key=lambda s: (clip_of(s, one["clip"]), s["path"].stem))
        if every := one.get("hold_out_every"):
            samples, apart = [s for i, s in enumerate(samples) if i % every], samples[::every]
        train += [{**more, **s} for s in spread(samples, one.get("pictures"))]
        held += [{**more, **s} for s in apart]
    return train, held


def verdict(rule, before, after):
    """Whether the trial is worth a full training. `rule` was written down before it began."""
    person, drop = after["person"], before["car"]["ap50"] - after["car"]["ap50"]
    found = person["tp"] + person["fp"]
    recall = person["tp"] / person["truth"]
    precision = person["tp"] / found if found else 0.0
    passed = (recall > rule["person_recall"] and precision >= rule["person_precision"]
              and drop <= rule["car_ap50_drop"] + ROUNDING)
    return {"passed": passed, "person_recall": recall, "person_precision": precision,
            "car_ap50_drop": drop}


def _rates(all_classes):
    """Precision, recall and F1 over all classes."""
    tp, found, truth = (all_classes["tp"], all_classes["tp"] + all_classes["fp"],
                        all_classes["truth"])
    return {"precision": tp / found if found else 0.0, "recall": tp / truth,
            "f1": 2 * tp / (found + truth)}


def replaces(rule, now, public, new):
    """Whether a trained detector may take over from the one in use. `rule` was fixed beforehand.

    `public` is the same model before the training, which the training has to beat as well.
    """
    rates = {name: _rates(r["all"]) for name, r in (("now", now), ("public", public),
                                                    ("new", new))}
    passed = (rates["new"]["recall"] > rule["recall"]
              and rates["new"]["precision"] >= rule["precision"]
              and rates["new"]["f1"] > rates["public"]["f1"]
              and all(new[c]["ap50"] >= now[c]["ap50"] - ROUNDING for c in ("car", "person")))
    return {"passed": passed, **rates}
