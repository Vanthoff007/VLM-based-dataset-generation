# Getting the data back

On 2 January 2027 the data was removed from the laptop. What Perceptra made itself is in a **private** Hugging Face
dataset that only its owner can open. Public sets are not copied there: this page says where to download them and
which part was used.

> https://huggingface.co/datasets/Vanthoff/perceptra-data

Keep it private: the phone clip shows people's faces.

## What is where

| Folder there | What it holds | Size |
|---|---|---|
| `data/`, `outputs/`, `classes/`, `class_mapping.yaml` | the state of 27 December 2026: own clips, AirSim recordings, their frames and records. `manifest.json` lists the SHA-256 of these files | 5.8 GB |
| `2027-01-02/data/work/store`, `2027-01-02/outputs` | everything made since: records, scores and the trained weights | 1.05 GB |
| `2027-01-02/lists` | which pictures of the public sets were used | small |
| `2027-01-02/judged` | 200 objects judged by eye, as ids and answers | small |
| `2027-01-02/manifest.json` | size and SHA-256 of every file in `2027-01-02` | small |

The paths inside `2027-01-02` are the same as in this project.

## Download

Sign in once with `uv run hf auth login`. **Never leave out `--include`:** without it, the dataset's own `README.md`
replaces the one of this project. Files with the same name are overwritten, so save your changes to `classes/` first.

The records and frames of the three AirSim clips, 1.05 GB:

```bash
uv run hf download Vanthoff/perceptra-data --repo-type dataset --local-dir . --include "data/work/store/**" --include "data/work/frames/rec_80a51fc4b2dc/**" --include "data/work/frames/rec_c51380aba081/**" --include "data/work/frames/rec_4da9b041bd64/**"
```

What was added on 2 January 2027, 1.05 GB:

```bash
uv run hf download Vanthoff/perceptra-data --repo-type dataset --local-dir . --include "2027-01-02/**"
```

Then put it in its place. `-n` keeps files that are already here:

```bash
cp -rn 2027-01-02/data 2027-01-02/outputs . && rm -r 2027-01-02
```

Everything from 27 December, about 6 GB:

```bash
uv run hf download Vanthoff/perceptra-data --repo-type dataset --local-dir . --include "data/**" --include "outputs/**" --include "classes/**" --include "class_mapping.yaml"
```

Three experiments use the same AirSim frames as `data/work`. They are not stored again, so link them:

```bash
for d in check lists owl; do ln -s ../../../data/work/frames outputs/$d/work/frames; done
```

The trained detectors are in `outputs/models`:

| Folder | What it is |
|---|---|
| `songdo` | the drone-photo detector, used in top-down clips |
| `people_trial`, `eye-trial` | the two trials that were not good enough |
| `trial_ours`, `trial_exact`, `trial_passed`, `trial_thin` | trained on Perceptra's labels, on exact ones, on those that pass the checks, and without near-identical frames |

## Public sets

Check each licence before you use a set for anything else. For scores on these sets, our own boxes are in
`2027-01-02/outputs/bench`. The public labels and pictures were left out.

| Set | Licence | Part that was used | Where it goes |
|---|---|---|---|
| [Songdo Vision, version 2](https://doi.org/10.5281/zenodo.21728430) | CC BY 4.0 | `test.zip`, 1,084 pictures | `data/songdo/test` |
| [People from above (KIOS)](https://doi.org/10.5281/zenodo.7740081) | CC BY 4.0 | 1,021 pictures of `Images.zip`, listed in `lists/kios_people_1021.txt`, because the download stopped early. `Annotations.zip` completely | `data/bench/kios-people/pictures` and `labels` |
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) | labels CC BY 4.0, pictures listed as CC BY 2.0 | 8,000 street pictures, listed in `lists/open_images_8000.txt` | `data/openimages` |
| [DRASHTI-HaOBB](https://doi.org/10.5281/zenodo.18278989) | CC BY-NC-ND 4.0 | 60 pictures of `test.zip`, listed in `lists/drashti_60.txt`, and `test_original.zip` | `data/bench/drashti/images`, and the zip beside it |
| [AU-AIR](https://bozcani.github.io/auairdataset) | unclear, treat as non-commercial | the middle 40 labelled frames of each recording | `data/bench/auair/dl/ann.zip` and `data.zip` |
| [Udacity, dataset 2](https://github.com/udacity/self-driving-car/tree/master/annotations) | MIT | 6 stretches of 30 frames | `data/bench/udacity/data.tar.gz` |
| [VisDrone-MOT](https://github.com/VisDrone/VisDrone-Dataset), validation part | unclear, treat as non-commercial | all 7 clips at every third frame. For people from above, clip `uav0000305_00000_v` at every fourth frame | no reader in the code any more |
| [KITTI tracking, a copy](https://huggingface.co/datasets/trackbench/kitti_tracking) | CC BY-NC-SA 3.0 | clips 0013, 0015, 0016 and 0019, up to 250 frames each from the middle | no reader in the code any more |

- **Open Images** is fetched by the project itself. Run this for `labels`, `choose`, `pictures` and `sources`, in
  that order, and compare the choice with the list:

  ```bash
  uv run python tools/open_images.py labels
  ```

- **AU-AIR, Udacity and DRASHTI** are read by `tools/benchmark.py` ([benchmark.md](benchmark.md)), which picks the
  same frames again.
- **VisDrone and KITTI** scores cannot be worked out again without new code to read them. Their class lists, our boxes
  and the scores are kept.
- These steps are written from notes and file lists. They were not tried again from the start.
