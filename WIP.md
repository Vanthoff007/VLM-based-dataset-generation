# Work in progress

**Paused on 27 December 2026.** The code below is written and passes its tests, which use made-up
models. It has not run with the real model and is **not yet scored**.

## Two improvements

| | Finding more classes | Checking each tracked object |
|---|---|---|
| Done | The model sees 8 full-frame or tiled frames per clip at eye level and 12 from above, one picture at a time. Synonyms are merged. Each class records how many tiles and frames support it. | Up to three clear crops of a track are shown without the label. The majority of the answers counts. Disagreements and duplicates are marked doubtful, and no label is changed. |
| Used | For every new clip | Only with `check-classes` |
| Settings | `propose` in `default.yaml` | `class_check` in `default.yaml` |
| Code | `propose.py`, `asking.py` | `classcheck.py`, `duplicates.py` |

Answers are stored in small groups, so an interrupted round goes on where it stopped.

## What remains

1. Run each improvement once with the real model, and watch GPU memory and time.
2. Write the scoring command. **Nothing of it exists yet.**
3. Run the comparison below, then decide which settings become the default.
4. Describe both improvements in `docs/quality.md` and `docs/results.md`, with the numbers.

## The paused AirSim comparison

The models never see the ground truth, and settings are fixed before scoring. Report per view and
class: precision, recall, AP50, missed classes and duplicates. For the class check, also report wrong
labels caught, right labels doubted, and the result if its suggestions were applied.

| Part | What runs | GPU time |
|---|---|---|
| (a) Baseline | Nothing, the results are stored | none |
| (c) Class check on the tracks of (a). **Do this first.** | 384 crops: 153 eye level, 116 high angle, 115 top-down | about 15 to 30 minutes (guess) |
| (b) New class proposals | 264 pictures with the road starter list, then detection again | about 20 to 45 minutes for the pictures (guess), plus about 50 minutes |
| (d) Both | Class check on the tracks of (b) | about as long as (c) |
| Fixed class list, "add all" | The two drone clips; the eye-level clip is finished | about 45 minutes |

Detection and tracking times come from earlier runs, and grow with longer class lists. The guesses
assume 2 to 10 seconds for each picture, which has not been measured.

To finish the fixed-list part, first [download its data](#data-to-download-first). Then run this for `drone_angled` and then for `drone_topdown`:

```bash
uv run perceptra --config outputs/fixed_road/settings.yaml run data/airsim/clips/drone_angled
```

## Second AirSim recording

Requested, not arrived yet. It shows a **different street** from the first scene. **Use it only for
testing, never for tuning.**

| Clip | Length | Camera | What it tests |
|---|---|---|---|
| 1. Top-down climb | about 40 s | Straight down over a busy road, rising steadily from 15 m to 60 m | At what size people and motorcycles become too small |
| 2. Angled drone | about 30 s | 20 to 40 m up, tilted 35 to 45 degrees down, past buildings with flat roofs and a junction | Trucks, buses and vans |
| 3. Phone | about 30 s | Eye level, walking pace | Small and partly hidden objects |
| 4. Optional | as the first phone clip | The first phone path again, under an overcast sky | Different light |

- Clips 1 to 3 together should show about six each of trucks, buses, vans, motorcycles and bicycles.
- The format is the same as for the first recording
  ([docs/airsim_recording.md](docs/airsim_recording.md)). If possible, riders are listed as people,
  separate from their bikes.

## Data to download first

The data was moved off the laptop on 27 December 2026. It is in a **private** Hugging Face dataset
that only its owner can open:

> **HUGGING FACE LOCATION:** https://huggingface.co/datasets/Vanthoff/perceptra-data

The paths there are the same as in this folder. `manifest.json` lists the SHA-256 of all 7,767 files.
Keep the dataset private: the phone clip shows people's faces.

Still on the laptop: `classes/`, `class_mapping.yaml`, and the lists in `data/raw` (`clips.yaml`,
`clips.local.yaml`, `SOURCES.md`), but not the videos.

| To do this | Download | Size |
|---|---|---|
| Work on the code and run the tests | nothing | |
| Part (c), and scoring it | `data/work/store` and the frames of the three AirSim clips | 1.05 GB |
| Parts (b) and (d) | the same, and `data/airsim/clips` if you use the `run` command | 1.05 or 2.15 GB |
| Fixed-list part | `data/airsim/clips`, `data/airsim/work_fixed_road`, `outputs/fixed_road` | 2.1 GB |
| Run the two real clips again | `data/raw` | 50 MB |

Scoring does not need `data/airsim/clips`: the ground truth was copied into `data/work/store` when
the clips were first read.

**Never leave out `--include`.** Without it, the dataset's own `README.md` replaces the one of this
project. Files with the same name are overwritten, so save your changes to `classes/` first.

Sign in once with `uv run hf auth login`. Then, in this folder, get only what part (c) needs:

```bash
uv run hf download Vanthoff/perceptra-data --repo-type dataset --local-dir . --include "data/work/store/**" --include "data/work/frames/rec_80a51fc4b2dc/**" --include "data/work/frames/rec_c51380aba081/**" --include "data/work/frames/rec_4da9b041bd64/**"
```

Or get everything, about 6 GB:

```bash
uv run hf download Vanthoff/perceptra-data --repo-type dataset --local-dir . --include "data/**" --include "outputs/**" --include "classes/**" --include "class_mapping.yaml"
```

Downloading was tested only for `data/work/store`, `classes` and `class_mapping.yaml`. The models
download again by themselves if they were removed (about 10 GB).

## How to resume

1. Check that enough disk space is free, then download the data for part (c).
2. Check that `uv run perceptra list` shows five recordings, and run the tests with `uv run pytest`.
3. Close other programs that use the GPU.
4. Start with part (c), one recording at a time:

| Clip | Recording id |
|---|---|
| Eye level (`phone`) | `rec_80a51fc4b2dc` |
| High angle (`drone_angled`) | `rec_c51380aba081` |
| Top-down (`drone_topdown`) | `rec_4da9b041bd64` |

```bash
uv run perceptra check-classes <recording id>
```
