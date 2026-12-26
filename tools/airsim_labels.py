"""Prepare AirSim ground truth. Runs in the Python environment that has the airsim package.

  python airsim_labels.py list                          names of all objects in the scene
  python airsim_labels.py assign "car=Car.*" ...        give every matching object its own colour
  python airsim_labels.py finish <recording> <shot>     add labels.json and clip.json

Run assign after every start of the simulator and before recording. The full guide is in
docs/airsim_setup.md.
"""

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
SHOTS = ("phone", "drone_high", "drone_top")
MAX_OBJECTS = 255  # AirSim has 256 segmentation colours, and 0 is the background


def read_palette():
    lines = (HERE / "airsim_seg_rgbs.txt").read_text().splitlines()
    return {int(n): json.loads(rgb) for n, rgb in (line.split("\t") for line in lines if line)}


def parse_classes(items):
    classes = []
    for item in items:
        name, _, pattern = item.partition("=")
        if not name or not pattern:
            raise ValueError(f'write classes as name=pattern, for example "car=Car.*", not {item!r}')
        classes.append((name, re.compile(pattern, re.IGNORECASE)))
    return classes


def label_scene(client, classes):
    """Colour everything as background, then give each matching object its own colour."""
    chosen, scene = {}, sorted(client.simListSceneObjects())
    for class_name, pattern in classes:
        found = [n for n in scene if n not in chosen and pattern.fullmatch(n)]
        if not found:
            raise ValueError(f"no object matches the pattern for {class_name!r}; run list")
        chosen.update(dict.fromkeys(found, class_name))
    if len(chosen) > MAX_OBJECTS:
        raise ValueError(f"{len(chosen)} objects match, but AirSim has only {MAX_OBJECTS} colours; "
                         "use narrower patterns")
    if not client.simSetSegmentationObjectID(".*", 0, True):
        raise RuntimeError("AirSim did not accept the background colour")
    palette, objects = read_palette(), []
    for name, class_name in chosen.items():
        number = len(objects) + 1
        if client.simSetSegmentationObjectID(name, number, False):
            objects.append({"id": number, "rgb": palette[number], "name": name,
                            "class": class_name})
        else:
            print(f"skipped {name}: AirSim found no mesh for it")
    return {"background_rgb": palette[0], "objects": objects}


def finish(recording, labels, shot):
    if not (recording / "airsim_rec.txt").is_file():
        raise ValueError(f"{recording} has no airsim_rec.txt, so it is not a recording folder")
    clip = {"shot": shot, "source": "AirSim", "simulated": True}
    (recording / "labels.json").write_text(json.dumps(labels, indent=1))
    (recording / "clip.json").write_text(json.dumps(clip, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=Path("airsim_labels.json"),
                        help="where assign keeps the colours for finish")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    commands.add_parser("assign").add_argument("classes", nargs="+", metavar="class=pattern")
    sub = commands.add_parser("finish")
    sub.add_argument("recording", type=Path)
    sub.add_argument("shot", choices=SHOTS)
    args = parser.parse_args()

    if args.command == "finish":
        finish(args.recording, json.loads(args.labels.read_text()), args.shot)
        print(f"wrote labels.json and clip.json in {args.recording}")
        return
    import airsim

    client = airsim.VehicleClient()
    client.confirmConnection()
    if args.command == "list":
        print("\n".join(sorted(client.simListSceneObjects())))
        return
    labels = label_scene(client, parse_classes(args.classes))
    args.labels.write_text(json.dumps(labels, indent=1))
    print(f"{len(labels['objects'])} objects have their own colour; saved in {args.labels}")


if __name__ == "__main__":
    main()
