# Using Perceptra

How to install Perceptra, run it, check and correct its labels, change its settings and measure its
quality. The [README](../README.md) explains what it is and how well it works, including the
[known limits](../README.md#known-limits).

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

The two sample clips are not in git. [data/raw/SOURCES.md](../data/raw/SOURCES.md) says where to get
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
[docs/demo.md](demo.md) for showing the results to other people and for what to check before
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

## Which stored run a command uses

Every run is kept, so a clip can have several sets of tracks, for example from two detectors. `check`,
`check-classes`, `export`, `cross-check`, `mask`, `review-export` and `eval` use the tracks made with the
settings and the class list in force now, and print which those are and which detectors found them. So if you
ran a clip with `--config`, give the same `--config` to these commands.

If no stored tracks fit, for example after you edited the class list, they stop and list the ones there are.
Run the clip again, or name one:

```bash
uv run perceptra export <recording id> --run <track run id>
```

`uv run perceptra list` shows all runs. `review-import` always uses the tracks the review was made from.
`upload` and `validate` work on the dataset you name. `fiftyone` and `trace` show the check that the dataset
was made with, or if it holds all labels, a check of its tracks with the settings in force now.

## Boxes that do not become labels

The tracker leaves out boxes that join no track and tracks with fewer than 3 boxes. To keep short tracks too,
put `track: {min_length: 1}` in your own settings file; expect more wrong labels. How many boxes this concerns is
in [docs/results.md](results.md#what-the-tracker-leaves-out).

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

**A passed label is not a proven one.** [docs/quality.md](quality.md) says what the checks
look at, how well they work, and which checks are off because they did not help.

To have the vision-language model look at each tracked object first, run this before the export. It
takes 2 to 3 minutes for a clip of 250 frames and marks more wrong labels as doubtful:

```bash
uv run perceptra check-classes <recording id>
```

Neighbouring video frames are often nearly the same. To leave such frames out of the dataset, put
`export: {thin: {use: true}}` in your own settings file.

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

### Second detector and masks

These two commands are tested only with made-up models. Each downloads its own weights the first time.
Their results are stored, but exports do not use them yet. OWLv2 can also replace the main detector for
one view: [docs/detectors.md](detectors.md) has its scores and the settings.

```bash
uv run perceptra cross-check <recording id>
```

```bash
uv run perceptra mask <recording id>
```

`cross-check` asks a second detector, OWLv2, whether it finds the same class at the same place.
MM Grounding DINO can be chosen instead, but it is closely related to LLMDet, so their agreement
is weak evidence. `mask` draws an outline for every label with SAM 2.1.

### Looking through a dataset in FiftyOne

[FiftyOne](https://docs.voxel51.com/) shows pictures with their boxes in the browser and filters them, for
example to all doubtful trucks with a low score. It is an optional extra of about 1.5 GB, and the rest of
Perceptra works without it.

```bash
uv run --extra fiftyone perceptra fiftyone <dataset version>
```

```bash
uv run --extra fiftyone fiftyone app launch <dataset version>
```

Each box keeps its score, track number, model, model run, and whether it passed the checks (`check`) and why
not (`reasons`). Pictures also have their split and original timestamp. Only the copy in FiftyOne changes if
you edit there: nothing comes back into Perceptra. The command never replaces a dataset that FiftyOne
already has; choose another name with `--name`.

- FiftyOne keeps its database in `~/.fiftyone`, outside this folder, and points to the pictures in
  `outputs/datasets`, so do not move them.
- It sends anonymous usage data to its makers. `export FIFTYONE_DO_NOT_TRACK=true` turns this off.
- It is Apache-2.0, but brings its own copy of MongoDB, which has
  [another licence](../THIRD_PARTY_LICENCES.md#not-purely-permissive-and-worth-knowing).

## Settings

All settings and their meaning are in [src/perceptra/default.yaml](../src/perceptra/default.yaml).
Put only what you want to change in your own file:

```bash
uv run perceptra --config my_settings.yaml run data/raw
```

If the GPU runs out of memory while classes are proposed, another program is probably using some of
it. Close it, or show smaller pictures: `propose: {image_side: 448}` at eye level and
`propose: {together: {image_side: 384}}` in the other views. `class_check` has its own size,
`crop_side`.

The view decides the detection mode: full frame at eye level, tiles for high-angle and top-down
clips, where objects are small. In top-down clips a detector that you have trained on drone photos takes
over cars, trucks, buses and motorcycles ([docs/detectors.md](detectors.md#in-the-normal-pipeline));
`detect: {specialist: {views: []}}` switches that off. In high-angle clips a small public detector finds the
common road classes, about ten times faster than LLMDet. It does not know vans and misses small people;
[docs/detectors.md](detectors.md#rf-detr-large-with-public-weights-for-angled-clips) says how to add
LLMDet for them or switch it off. To use a different model, write a class with the small interface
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

`eval` says which tracks it scored. To score others, for example to compare two detectors, name them:
`uv run perceptra eval --run <track run id>`. `score-checks` takes the number of a class check the same way.

Frames you have not marked as `reviewed` are not scored. Label frames without looking at the
model's output first, or the score will flatter the model.

### AirSim recordings

[docs/airsim_recording.md](airsim_recording.md) describes what to record.
[docs/airsim_setup.md](airsim_setup.md) has the settings, the commands and a helper that writes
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

## Development

```bash
uv run pytest
```

```bash
uv run ruff check
```
