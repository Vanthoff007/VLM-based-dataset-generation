# Perceptra

Perceptra turns ordinary video, filmed from any angle by a phone or a drone, into a COCO and
YOLO dataset. Models that run on your own GPU propose the classes, find the objects and follow
them through the clip. Every exported label can be traced back to its frame, its original
timestamp and the exact model runs that made it.

This is an early version. **Its labels are made by models. No person has checked them unless you
review them yourself**, see [Checking and correcting labels](#checking-and-correcting-labels).
Accuracy has only been measured on simulated video, see [docs/results.md](docs/results.md). On the
real drone clip, most bus and truck labels looked wrong.

## What happens to a clip

| Stage | What it does | Default |
|---|---|---|
| Ingest | Reads real frame timestamps (also at a variable frame rate), rotation, resolution and a file hash | PyAV, 10 frames per second |
| Propose | A vision-language model suggests classes and writes them to a YAML file you can edit | Qwen3.5-4B in 4-bit |
| Detect | Finds the classes from that file, on the full frame or on overlapping tiles plus the full frame | LLMDet base |
| Track | Gives each object one identity within its class and corrects for camera motion | BoT-SORT |
| Check | Marks each label as passed or doubtful, without changing it | Size against the cars, and boxes inside boxes (views from above only) |
| Export | Writes COCO, YOLO, a provenance file and a preview video | All labels |

Stages exchange data only through an append-only store of Parquet files. A stage that has already
run with the same input, model and settings is not run again. Only one large model is on the GPU
at a time.

## Install

You need Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). The defaults were chosen for an
NVIDIA GPU with 4 GB of memory. The first run downloads about 10 GB of model weights.

```bash
uv sync
```

## Run

Put clips in `data/raw/` and give each one a view in `data/raw/clips.yaml`:

```yaml
my_clip.mp4:
  view: high-angle   # eye-level, high-angle or top-down
```

Then process the whole folder:

```bash
uv run perceptra run data/raw
```

The two sample clips are not in git. [data/raw/SOURCES.md](data/raw/SOURCES.md) says where to get
them. You find the results here:

- `classes/`: one class list per clip. Edit it and run the same command again. Only the stages
  that depend on it are repeated. An optional `prompt` per class changes the words given to the
  detector without changing the class name.
- `outputs/previews/`: the clip with its labels drawn on.
- `outputs/datasets/<version>/`: `annotations/` (COCO), `images/`, `labels/` and `data.yaml`
  (YOLO), and `provenance.json`. The validation part is the end of the clip, because a random
  split would put nearly identical frames on both sides.

To check the classes before detection starts, run `propose` first:

```bash
uv run perceptra propose data/raw
```

To also send each finished dataset to a private Hugging Face repository, sign in once with
`uv run hf auth login` and add `--upload`:

```bash
uv run perceptra run data/raw --upload
```

`uv run perceptra upload <dataset version>` does the same for a dataset you already have. See
[docs/demo.md](docs/demo.md) for showing the results to other people and for what to check before
making a dataset public.

Other commands:

```bash
uv run perceptra list
```

```bash
uv run perceptra validate <dataset version>
```

```bash
uv run perceptra trace <dataset version> <COCO annotation id>
```

## Checking and correcting labels

`run` marks every label as passed or doubtful. To see the counts again:

```bash
uv run perceptra check <recording id>
```

A dataset normally contains all labels. This writes one with only those that passed, and records
the choice in the dataset:

```bash
uv run perceptra export <recording id> --labels passed
```

**A passed label is not a proven one.** [docs/quality.md](docs/quality.md) says what the checks
look at, how well they work, and which checks are off because they did not help.

To correct labels by hand in [CVAT](https://www.cvat.ai/), write the doubtful ones, a few random
passed ones and their frames to a folder. `HOW_TO.txt` in that folder explains the steps:

```bash
uv run perceptra review-export <recording id> --max-frames 20
```

Read the corrected file back. The old labels stay in the store, the corrections are added next to
them, and you get a new dataset version. This was tested with files only, not yet in CVAT itself:

```bash
uv run perceptra review-import <folder> <corrected file>
```

### Second detector and masks (not tried on a GPU yet)

These two are written and tested only with made-up models. Each downloads its own weights the
first time. Their results are stored, but exports do not use them yet.

```bash
uv run perceptra cross-check <recording id>
```

```bash
uv run perceptra mask <recording id>
```

`cross-check` asks a second detector, OWLv2, whether it finds the same class at the same place.
MM Grounding DINO can be chosen instead, but it is closely related to LLMDet, so their agreement
is weak evidence. `mask` draws an outline for every label with SAM 2.1.

## Settings

All settings and their meaning are in [src/perceptra/default.yaml](src/perceptra/default.yaml).
Put only what you want to change in your own file:

```bash
uv run perceptra --config my_settings.yaml run data/raw
```

If the GPU runs out of memory while classes are proposed, another program is probably using some of
it. Close it, or set `propose: {image_side: 448}` in your own file.

The view decides the detection mode: full frame at eye level, tiles for high-angle and top-down
clips, where objects are small. To use a different model, write a class with the small interface
in `src/perceptra/models/__init__.py`, register it there and name it in the settings.

## Measuring quality

### Real video

Pick evenly spaced frames, draw the boxes by hand in any tool that writes COCO, and score:

```bash
uv run perceptra pick-frames <recording id> --count 20
```

```bash
uv run perceptra eval <recording id> --labels hand_labels/<recording id>/labels.json
```

Frames you have not marked as `reviewed` are not scored. Label frames without looking at the
model's output first, or the score will flatter the model.

### AirSim recordings

[docs/airsim_recording.md](docs/airsim_recording.md) describes what to record.
[docs/airsim_setup.md](docs/airsim_setup.md) has the settings, the commands and a helper that writes
the two extra files.

An AirSim recording folder goes through the same `run` command. It needs `airsim_rec.txt`,
`images/` with scene (type 0) and segmentation (type 5) images of the same size, and two files:

```
labels.json  {"background_rgb": [0,0,0], "objects": [{"id": 1, "rgb": [255,0,0], "name": "car_1", "class": "car"}]}
clip.json    {"shot": "phone" | "drone_high" | "drone_top", "source": "AirSim", "simulated": true}
```

A second layout works as well: a folder with numbered images in `rgb/` and `seg/`, `objects.json`
(name, class and colour of each object) and `camera.csv` (time and camera angle of each frame).
The view then comes from the camera angle.

The segmentation images give exact boxes, masks and identities. The models never see them.
Then:

```bash
uv run perceptra eval
```

This prints precision, recall, AP50 and identity switches per class and view. An object with fewer
visible pixels than `airsim.min_object_pixels` counts neither for nor against the models. The first run
creates `class_mapping.yaml`, which links proposed names to the names in `labels.json`. Check it
and run the command again. Classes that are not mapped are listed and not scored. Results from
AirSim are always marked as simulated. They say nothing certain about real video.

Perceptra does not start AirSim. Close it before a run, since a 4 GB GPU cannot hold both.

## Known limits

- Exported datasets contain boxes only. Masks can be stored but are not exported yet.
- Two boxes of different classes that overlap almost completely are reduced to the better one
  before anything is stored, so the checks never see the strongest disagreements.
- One camera per recording. ROS bags, depth and LiDAR are not supported yet.
- Tracks are not joined again after an object has been out of sight for more than a second.
- Class lists belong to one clip, so datasets from different clips are not merged.

## Development

```bash
uv run pytest
```

```bash
uv run ruff check
```

## Third-party licences

Dependencies and model weights are listed in
[THIRD_PARTY_LICENCES.md](THIRD_PARTY_LICENCES.md).
