"""Settings: packaged defaults, with an optional user file laid over them."""

from importlib.resources import files
from pathlib import Path

import yaml

from perceptra.ingest import VIEWS


def _overlay(base, changes, where=""):
    unknown = set(changes) - set(base)
    if unknown:
        raise ValueError(f"unknown settings {sorted(where + str(k) for k in unknown)}")
    merged = dict(base)
    for key, value in changes.items():
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{where}{key} must be a group of settings")  # noqa: TRY004
            merged[key] = _overlay(base[key], value, f"{where}{key}.")
        else:
            merged[key] = value
    return merged


def for_view(group, view):
    """The settings of a group with the changes for one camera view laid over them."""
    base = {k: v for k, v in group.items() if k != "by_view"}
    unknown = set(group["by_view"]) - {*VIEWS, "unknown"}
    if unknown:
        raise ValueError(f"unknown views {sorted(map(str, unknown))}; known: {sorted(VIEWS)}")
    return _overlay(base, group["by_view"].get(view) or {}, f"by_view.{view}.")


def load_config(path):
    base = yaml.safe_load(files("perceptra").joinpath("default.yaml").read_text())
    if path is None:
        return base
    return _overlay(base, yaml.safe_load(Path(path).read_text()) or {})
