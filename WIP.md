# Work in progress

**Updated on 2 January 2027.** Five improvements are being tested on the three AirSim clips. They all
show one street, so results are a first indication.

| | Improvement | State |
|---|---|---|
| 1 | Class check on each tracked object | **Done.** Helps, off by default ([docs/quality.md](docs/quality.md#asking-a-model-what-each-object-is)) |
| 2 | Finding more classes, from zoomed-in tiles | **Done.** Helps at eye level and is used there. The older finder is used for views from above, where longer lists made labels worse or did not help ([docs/results.md](docs/results.md#longer-class-lists)) |
| 3 | A better detector for views from above: OWLv2, then a fine-tuned RF-DETR | **OWLv2 done:** no clear win, so LLMDet stays. **RF-DETR done:** trained on real drone photos, it is a clear win top-down and worse elsewhere. It knows four classes. The pipeline uses it for those in top-down clips once you have trained it ([docs/detectors.md](docs/detectors.md#in-the-normal-pipeline)) |
| 4 | Training a small detector on our labels and on exact ones | **Done.** Our labels work, exact ones are clearly better. Same street only ([docs/training.md](docs/training.md)) |
| 5 | Leaving out near-identical frames | **Done.** Off by default: training on fewer frames was a little worse |

Rules for the comparison: the models never see the ground truth, settings are fixed before scoring,
and anything that gets worse is reported too.

## Faster on this laptop

| | Change | State |
|---|---|---|
| 1 | RF-DETR Large with public weights in angled clips | **Done, used by default.** Detection takes under 2 minutes instead of 18 for an AirSim clip, and is no worse overall on real clips ([docs/detectors.md](docs/detectors.md#rf-detr-large-with-public-weights-for-angled-clips)) |
| 2 | The same detector at eye level, untrained | **Not used.** It finds more but adds wrong labels on real footage |
| 3 | Running the detector on every second frame | **Not used.** On real drone clips it found 32% of the cars instead of 49% |
| 4 | OWLv2 beside the drone-photo detector, for people and vans from above | **Not used.** In the simulated clip it finds 691 of 1,319 people instead of 26. In a real straight-down clip it finds 7 of 151, and LLMDet 45 ([docs/detectors.md](docs/detectors.md#people-from-above-owlv2-for-the-other-classes-not-used)) |
| 5 | Molmo3-4B instead of Qwen3.5-4B | **Not used.** It doubted 29 of 56 wrong labels instead of 43, and fits into 4 GB only with a workaround ([docs/quality.md](docs/quality.md#another-model-for-the-same-questions)) |
| 6 | Training a small detector on more views and on people from above | **Trial done, not used.** It finds 93 of 151 people in the real clip instead of 45, but with many wrong boxes, and it loses motorcycles and trucks. The clip also lacks labels for many people ([docs/training.md](docs/training.md#result-not-passed-so-the-detector-in-use-stays)) |
| 7 | Training RF-DETR Large on street pictures, for eye level | **Trial done, not used.** On real street video it is better than LLMDet overall and faster, but it just misses the condition for people, and in the simulated clip it finds fewer of them ([docs/training.md](docs/training.md#result-four-of-five-conditions-met-so-llmdet-stays)) |
| 8 | A second model that names vehicles | **Measured, not built.** At eye level it could gain little: the vehicles are missed, not misnamed. From straight above, better names for vans and buses could help ([docs/naming.md](docs/naming.md)) |

## Search for new benchmark data

**Status: done on 1 January 2027.** Three public sets with labels made by others were scored: AU-AIR (drone at
an angle), DRASHTI-HaOBB (straight down) and the Udacity driving set (eye level). Licences, class names and
scores are in [docs/benchmark.md](docs/benchmark.md). Only scores are published, never pictures or labels.

**Still open:** a set from a walking phone, one at an angle in which every object is labelled, and a
straight-down one in which every person is labelled.

## Out of reach for now: second AirSim recording

**Not expected soon (27 December 2026).** The description stays here so that it can be picked up later.
The three AirSim clips of the first scene are not affected: they are in the private Hugging Face
dataset and stay the first test for both improvements.

The recording would show a **different street** from the first scene. **Use it only for testing, never
for tuning.**

| Clip | Length | Camera | What it tests |
|---|---|---|---|
| 1. Top-down climb | about 40 s | Straight down over a busy road, rising steadily from 15 m to 60 m | At what size people and motorcycles become too small |
| 2. Angled drone | about 30 s | 20 to 40 m up, tilted 35 to 45 degrees down, past buildings with flat roofs and a junction | Trucks, buses and vans |
| 3. Phone | about 30 s | Eye level, walking pace | Small and partly hidden objects |
| 4. Optional | as the first phone clip | The first phone path again, under an overcast sky | Different light |

- Clips 1 to 3 together would show about six each of trucks, buses, vans, motorcycles and bicycles.
- The format is the same as for the first recording
  ([docs/airsim_recording.md](docs/airsim_recording.md)). If possible, riders are listed as people,
  separate from their bikes.

## Data to download first

The data was moved off the laptop on 27 December 2026. It is in a **private** Hugging Face dataset
that only its owner can open:

> **HUGGING FACE LOCATION:** https://huggingface.co/datasets/Vanthoff/perceptra-data

The paths there are the same as in this folder. `manifest.json` lists the SHA-256 of all 7,767 files.
Keep the dataset private: the phone clip shows people's faces.

On the laptop: `classes/`, `class_mapping.yaml` and the lists in `data/raw` (`clips.yaml`,
`clips.local.yaml`, `SOURCES.md`), but not the videos. The record store and the frames of the three AirSim
clips have since been downloaded again.

| To do this | Download | Size |
|---|---|---|
| Work on the code and run the tests | nothing | |
| Class check, detectors and training on the AirSim clips | `data/work/store` and the frames of the three AirSim clips | 1.05 GB |
| The `run` command on the AirSim clips | the same, and `data/airsim/clips` | 2.15 GB |
| Fixed-list part | `data/airsim/clips`, `data/airsim/work_fixed_road`, `outputs/fixed_road` | 2.1 GB |
| Run the two real clips again | `data/raw` | 50 MB |

Scoring does not need `data/airsim/clips`: the ground truth was copied into `data/work/store` when
the clips were first read.

**Never leave out `--include`.** Without it, the dataset's own `README.md` replaces the one of this
project. Files with the same name are overwritten, so save your changes to `classes/` first.

Sign in once with `uv run hf auth login`. Then, in this folder, get only what the AirSim comparisons need:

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

1. Check that enough disk space is free, then download the data for the AirSim comparisons.
2. Check that `uv run perceptra list` shows five recordings, and run the tests with `uv run pytest`.
3. Close other programs that use the GPU.
4. Work on one recording at a time:

| Clip | Recording id |
|---|---|
| Eye level (`phone`) | `rec_80a51fc4b2dc` |
| High angle (`drone_angled`) | `rec_c51380aba081` |
| Top-down (`drone_topdown`) | `rec_4da9b041bd64` |

```bash
uv run perceptra check-classes <recording id>
```
