import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "tools" / "airsim_labels.py"


@pytest.fixture
def tool():
    spec = importlib.util.spec_from_file_location("airsim_labels", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeAirSim:
    def __init__(self, names):
        self.names, self.ids = names, dict.fromkeys(names, 77)

    def simListSceneObjects(self):
        return self.names

    def simSetSegmentationObjectID(self, name, number, is_regex=False):
        targets = self.names if is_regex else [n for n in self.names if n == name]
        self.ids.update(dict.fromkeys(targets, number))
        return bool(targets)


def test_each_object_gets_its_own_colour_and_the_rest_is_background(tool):
    client = FakeAirSim(["Car_1", "Car_2", "Road", "Person_A"])

    labels = tool.label_scene(client, tool.parse_classes(["car=Car.*", "person=Person.*"]))

    assert client.ids == {"Car_1": 1, "Car_2": 2, "Road": 0, "Person_A": 3}
    assert labels["background_rgb"] == [0, 0, 0]
    assert [(o["id"], o["class"], o["name"]) for o in labels["objects"]] == [
        (1, "car", "Car_1"), (2, "car", "Car_2"), (3, "person", "Person_A")]
    assert labels["objects"][0]["rgb"] == [153, 108, 6]


def test_class_without_objects_is_an_error(tool):
    with pytest.raises(ValueError, match="truck"):
        tool.label_scene(FakeAirSim(["Car_1"]), tool.parse_classes(["truck=Truck.*"]))


def test_more_objects_than_colours_is_an_error(tool):
    client = FakeAirSim([f"Car_{i}" for i in range(300)])
    with pytest.raises(ValueError, match="255"):
        tool.label_scene(client, tool.parse_classes(["car=Car.*"]))


def test_finish_writes_both_files_beside_the_recording(tool, tmp_path):
    (tmp_path / "airsim_rec.txt").write_text("x")
    labels = {"background_rgb": [0, 0, 0], "objects": []}

    tool.finish(tmp_path, labels, "drone_high")

    assert json.loads((tmp_path / "labels.json").read_text()) == labels
    assert json.loads((tmp_path / "clip.json").read_text()) == {
        "shot": "drone_high", "source": "AirSim", "simulated": True}
