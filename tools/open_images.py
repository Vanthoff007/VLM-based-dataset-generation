"""Choose street pictures from Open Images V7 and fetch them one by one.

    python tools/open_images.py labels     # two label files, filtered while they arrive
    python tools/open_images.py choose     # which pictures, by the rules in configs/eye_level.yaml
    python tools/open_images.py pictures   # fetches them; can be repeated after an interruption
    python tools/open_images.py sources    # licence, author and address of each picture

The labels are CC BY 4.0 and the pictures are listed as CC BY 2.0. `sources` writes what that
licence asks you to keep, into the folder of the pictures, which stays out of git.
"""

import argparse
import csv
import gzip
import io
import json
import logging
import shutil
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

from perceptra.openimages import as_coco, choose, judge_picture

log = logging.getLogger("open_images")
PLAN = Path("configs/eye_level.yaml")
LISTS = "https://storage.googleapis.com/openimages/"
NAMES = LISTS + "v5/class-descriptions-boxable.csv"
LABELS = LISTS + "v5/train-annotations-human-imagelabels-boxable.csv"
BOXES = LISTS + "v6/oidv6-train-annotations-bbox.csv"
SOURCES = LISTS + "2018_04/train/train-images-boxable-with-rotation.csv"
PICTURE = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"
TIMEOUT, TRIES, AT_ONCE, SPARE_GB = 60, 4, 24, 25


def class_names(folder):
    with (folder / "classes.csv").open() as f:
        return dict(csv.reader(f))


def fetch(url):
    for again in range(TRIES):
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT) as answer:
                return answer.read()
        except OSError as e:
            if again == TRIES - 1:
                raise
            log.warning("%s: %s, trying again", url, e)


def keep_lines(url, out, wanted):
    """Store only the lines we need. The whole file never lies on the disk."""
    part = out.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=TIMEOUT) as lines, gzip.open(part, "wb") as kept:
        kept.write(next(lines))
        for line in lines:
            if wanted(line):
                kept.write(line)
    part.rename(out)


def labels(plan, folder):
    (folder / "classes.csv").write_bytes(fetch(NAMES))
    used = {*plan["classes"], *plan["refuse_boxes"], *plan["refuse_labels"],
            *plan["street_labels"]}
    codes = {code.encode() for code, name in class_names(folder).items() if name in used}
    for url, name in ((LABELS, "labels.csv.gz"), (BOXES, "boxes.csv.gz")):
        if not (folder / name).exists():
            keep_lines(url, folder / name, lambda line: line.split(b",", 3)[2] in codes)


def read(file):
    with gzip.open(file, "rt", newline="") as f:
        yield from csv.DictReader(f)


def checked(plan, folder, names):
    """What people said about each picture, for those with a vehicle and a sign of a street."""
    found = defaultdict(dict)
    for r in read(folder / "labels.csv.gz"):
        found[r["ImageID"]][names[r["LabelName"]]] = int(float(r["Confidence"]))
    return {i: said for i, said in found.items()
            if any(said.get(n) for n in plan["need_labels"])
            and any(said.get(n) for n in plan["street_labels"])}


def boxes_of(pictures, folder, names):
    found = defaultdict(list)
    for r in read(folder / "boxes.csv.gz"):
        if r["ImageID"] in pictures:
            found[r["ImageID"]].append({
                "name": names[r["LabelName"]], "group": r["IsGroupOf"] == "1",
                "depiction": r["IsDepiction"] == "1", "inside": r["IsInside"] == "1",
                "box": tuple(float(r[k]) for k in ("XMin", "YMin", "XMax", "YMax"))})
    return found


def choose_pictures(plan, folder):
    names = class_names(folder)
    said = checked(plan, folder, names)
    boxes = boxes_of(said, folder, names)
    judged = {i: judge_picture(said[i], boxes[i], plan) for i in said}
    good = {i: p for i, p in judged.items() if p}
    chosen = {i: good[i] for i in choose(good, plan)}
    (folder / "chosen.json").write_text(json.dumps(chosen))
    print(f"{len(said)} street pictures, {len(good)} usable, {len(chosen)} chosen")
    for title, count in (("objects", Counter(o["name"] for p in chosen.values()
                                             for o in p["objects"])),
                         ("pictures", Counter(n for p in chosen.values()
                                              for n in {o["name"] for o in p["objects"]})),
                         ("checked", Counter(n for p in chosen.values() for n in p["labelled"]))):
        print(title, dict(count.most_common()))


def one_picture(name, target):
    if not target.exists():
        data = fetch(PICTURE.format(name))
        if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
            raise ValueError(f"{name} is not a picture")
        part = target.with_suffix(".part")
        part.write_bytes(data)
        part.rename(target)
    return target.stat().st_size


def pictures(plan, folder):
    """In the chosen order, until the limit on the size. Then the labels of those that are here."""
    chosen = json.loads((folder / "chosen.json").read_text())
    images, size, done = folder / "pictures", 0, {}
    images.mkdir(exist_ok=True)
    names = list(chosen)
    with ThreadPoolExecutor(AT_ONCE) as pool:
        for start in range(0, len(names), 100):
            if shutil.disk_usage(folder).free < SPARE_GB * 1e9:
                raise OSError(f"less than {SPARE_GB} GB free, so I stop here")
            some = names[start:start + 100]
            size += sum(pool.map(lambda n: one_picture(n, images / f"{n}.jpg"), some))
            done |= {n: chosen[n] for n in some}
            log.info("%d pictures, %.0f MB", len(done), size / 1e6)
            if size > plan["most_mb"] * 1e6:
                break
    sizes = {n: cv2.imread(str(images / f"{n}.jpg")).shape[1::-1] for n in done}
    classes = list(dict.fromkeys(plan["classes"].values()))
    (folder / "labels.json").write_text(json.dumps(as_coco(done, sizes, classes)))


def sources(plan, folder):
    wanted = set(json.loads((folder / "chosen.json").read_text()))
    with urllib.request.urlopen(SOURCES, timeout=TIMEOUT) as answer:
        rows = csv.DictReader(io.TextIOWrapper(answer, "utf-8", newline=""))
        kept = [r for r in rows if r["ImageID"] in wanted]
    fields = ["ImageID", "License", "Author", "AuthorProfileURL", "Title", "OriginalLandingURL"]
    with (folder / "sources.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(kept)
    print(f"{len(kept)} of {len(wanted)} pictures;", dict(Counter(r["License"] for r in kept)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = {"labels": labels, "choose": choose_pictures, "pictures": pictures,
             "sources": sources}
    parser.add_argument("what", choices=steps)
    parser.add_argument("--plan", type=Path, default=PLAN)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    plan = yaml.safe_load(args.plan.read_text())["pictures"]
    folder = Path(plan["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    steps[args.what](plan, folder)


if __name__ == "__main__":
    main()
