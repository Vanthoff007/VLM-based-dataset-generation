"""The class list: proposed by a model, kept in a YAML file that a person can edit."""

import json
import re
from pathlib import Path

import yaml

from perceptra.runs import key_of

INFORMATION = ("source", "support")  # fields that do not define the class
HEADER = """\
# Classes for recording {recording_id}, proposed by a model. Please check them.
# Edit, add or remove classes, set approved to true, and run the same command again.
# Optional per class: "prompt", the words given to the detector if they differ from the name.
# "source" and "support" only inform you: whether the model named the class itself, it came from
# the starter list, or both; and in how many zoomed-in tiles and different frames it was seen.
"""


def clean_name(name):
    # The detector prompt separates classes with full stops, so names may not contain any.
    return re.sub(r"[^\w\- ]+|_", " ", str(name)).strip().lower().replace("  ", " ")


def parse_proposal(reply, max_classes):
    """Read the class objects out of a model reply, tolerating extra text and a cut-off end."""
    classes, seen = [], set()
    decoder = json.JSONDecoder()
    for start in (m.start() for m in re.finditer(r"\{", reply)):
        try:
            item, _ = decoder.raw_decode(reply, start)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        name = clean_name(item["name"])
        if name and name not in seen:
            seen.add(name)
            definition = " ".join(str(item.get("definition", "")).split())
            classes.append({"name": name, "definition": definition})
    if not classes:
        raise ValueError(f"the model proposed no classes; it replied: {reply[:200]!r}")
    return classes[:max_classes]


def write_class_file(path, recording_id, classes):
    body = yaml.safe_dump({"approved": False, "classes": classes}, sort_keys=False,
                          allow_unicode=True, width=100)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER.format(recording_id=recording_id) + "\n" + body)


def read_class_file(path):
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("classes"), list):
        raise ValueError(f"{path.name} needs a 'classes' list")  # noqa: TRY004
    if not data["classes"]:
        raise ValueError(f"{path.name} needs at least one class")
    classes, seen = [], set()
    for entry in data["classes"]:
        if not isinstance(entry, dict) or not clean_name(entry.get("name") or ""):
            raise ValueError(f"{path.name}: every class needs a name, but found {entry!r}")
        name = clean_name(entry["name"])
        if name in seen:
            raise ValueError(f"{path.name} lists {name!r} twice")
        seen.add(name)
        item = {"name": name, "definition": str(entry.get("definition") or "")}
        if entry.get("prompt"):
            item["prompt"] = clean_name(entry["prompt"])
        item |= {k: entry[k] for k in INFORMATION if entry.get(k)}
        classes.append(item)
    return {"approved": bool(data.get("approved", False)), "classes": classes}


def _version_id(recording_id, content):
    """The same classes always give the same id, however they were found."""
    plain = [{k: v for k, v in c.items() if k not in INFORMATION} for c in content["classes"]]
    return "cls_" + key_of(recording_id=recording_id, approved=content["approved"],
                           classes=plain)[:12]


def made_by_person(store, recording_id, path):
    """Whether a person approved or edited the file, so that it must not be replaced."""
    content = read_class_file(path)
    known = store.rows("class_versions", class_version_id=_version_id(recording_id, content))
    return content["approved"] or not known or known[0]["origin"] != "model"


def stored_classes(store, recording_id, path):
    """The stored version with the file's current content, or None. Stores nothing."""
    if not Path(path).is_file():
        return None
    version_id = _version_id(recording_id, read_class_file(path))
    known = store.rows("class_versions", class_version_id=version_id)
    return known[0] if known else None


def register_classes(store, recording_id, path, run_id=None):
    """Store the file's current content as a version, unless that version is known already."""
    content = read_class_file(path)
    version_id = _version_id(recording_id, content)
    known = store.rows("class_versions", class_version_id=version_id)
    if known:
        return known[0]
    store.append("class_versions", [{
        "class_version_id": version_id, "recording_id": recording_id, "run_id": run_id,
        "origin": "model" if run_id else "edited file", **content,
    }])
    return store.one("class_versions", class_version_id=version_id)
