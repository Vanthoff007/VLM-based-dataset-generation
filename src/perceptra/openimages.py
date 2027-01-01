"""Choosing training pictures from Open Images, whose labels say what was checked per picture.

People checked each picture for some classes only. A class that nobody checked may be in the
picture without a box, so `labelled` names the classes that training may learn from there.
"""

from collections import Counter

from perceptra.evaluate import _iou


def _labelled(labels, objects, rules):
    """Classes with boxes for all we know, and classes that were checked and are not there.

    "No man" does not mean that there are no people, so only the class itself can be absent.
    """
    names = rules["classes"]
    boxed = {o["name"] for o in objects}
    present = {names[n] for n, there in labels.items() if there and n in names}
    absent = {ours for ours, name in rules["parents"].items() if labels.get(name) == 0}
    return sorted((present & boxed) | (absent - present - boxed))


def _unsuitable(labels, boxes, rules):
    return (not any(labels.get(n) for n in rules["need_labels"])
            or any(labels.get(n) for n in rules["refuse_labels"])
            or any(b["name"] in rules["refuse_boxes"] or b["depiction"] or b["inside"]
                   or (b["group"] and b["name"] in rules["classes"]) for b in boxes))


def _once(objects, same_object):
    """Without repeated boxes of an object, or None if an object has two different classes."""
    kept = []
    for o in objects:
        twins = {k["name"] for k in kept if _iou(k["box"], o["box"]) >= same_object}
        if twins - {o["name"]}:
            return None
        if not twins:
            kept.append(o)
    return kept


def judge_picture(labels, boxes, rules):
    """The objects and checked classes of a picture, or None if it is of no use for training.

    `labels` says per class name whether people saw it (1) or not (0).
    """
    if _unsuitable(labels, boxes, rules):
        return None
    objects = _once([{"name": rules["classes"][b["name"]], "box": b["box"]}
                     for b in boxes if b["name"] in rules["classes"]], rules["same_object"])
    if not objects:
        return None
    labelled = _labelled(labels, objects, rules)
    objects = [o for o in objects if o["name"] in labelled]
    return {"objects": objects, "labelled": labelled} if objects else None


def _small(objects, side):
    return sum(max(o["box"][2] - o["box"][0], o["box"][3] - o["box"][1]) < side for o in objects)


def choose(pictures, wanted):
    """Names of at most `count` pictures: first those with rare classes, then the fullest ones."""
    def worth(name):
        objects = pictures[name]["objects"]
        return (-min(len(objects), wanted["most_objects"])
                - _small(objects, wanted["small_side"]), name)

    ranked, chosen, have = sorted(pictures, key=worth), {}, Counter()
    for rare, least in wanted["at_least"].items():
        for name in ranked:
            if have[rare] >= least or len(chosen) >= wanted["count"]:
                break
            classes = {o["name"] for o in pictures[name]["objects"]}
            if name not in chosen and rare in classes:
                chosen[name] = True
                have.update(classes)
    for name in ranked:
        if len(chosen) >= wanted["count"]:
            break
        chosen[name] = True
    return list(chosen)


def as_coco(pictures, sizes, classes):
    """A COCO file of the chosen pictures, with the checked classes of each picture beside it."""
    numbers = {name: i for i, name in enumerate(classes, 1)}
    images, annotations = [], []
    for number, (name, p) in enumerate(pictures.items(), 1):
        width, height = sizes[name]
        images.append({"id": number, "file_name": f"{name}.jpg", "width": width,
                       "height": height, "labelled": p["labelled"]})
        for o in p["objects"]:
            x1, y1, x2, y2 = o["box"]
            x, y, w, h = x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height
            annotations.append({"id": len(annotations) + 1, "image_id": number, "iscrowd": 0,
                                "category_id": numbers[o["name"]], "bbox": [x, y, w, h],
                                "area": w * h})
    return {"images": images, "annotations": annotations,
            "categories": [{"id": i, "name": n} for n, i in numbers.items()]}
