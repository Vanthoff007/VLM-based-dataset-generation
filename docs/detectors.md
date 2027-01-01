# Comparing detectors

Measured on 31 December 2026 and 1 January 2027 on a laptop GPU with 4 GB of memory. **All numbers come from three
simulated clips of one street**, so they are a first indication. Nothing here says how the detectors do
on real video.

## OWLv2 against LLMDet

LLMDet is the detector in use. OWLv2 got the same clips, the same class lists and the same tiles.

A detector's scores mean different things for each model, so the score at which the tracker accepts a
box was chosen for each detector and clip on the first 60% of the clip, by the mean F1 over the classes.
The results below are for the last 30%, which that choice never saw. Classes without labels count as 0.

| View and class list | Detector | Time | GPU memory | Mean AP50 | car | truck | bus | motorcycle | person | van |
|---|---|---|---|---|---|---|---|---|---|---|
| Eye level, its own list | LLMDet | 4 min | 2.3 GB | 0.39 | 0.62 | not listed | 0.59 | 0.10 | 0.64 | 0.00 |
| | OWLv2 | 1 min | 0.7 GB | 0.24 | 0.62 | not listed | 0.31 | 0.01 | 0.27 | 0.00 |
| High angle, its own list | LLMDet | 18 min | 2.2 GB | 0.87 | 0.97 | 0.97 | 0.76 | not present | 0.77 | not present |
| | OWLv2 | 6 min | 0.7 GB | 0.87 | 0.77 | 0.97 | 0.92 | not present | 0.81 | not present |
| Top-down, its own list | LLMDet | 23 min | 2.2 GB | 0.57 | 0.60 | 0.66 | 0.68 | 0.35 | not listed | not listed |
| | OWLv2 | 6 min | 0.7 GB | 0.45 | 0.90 | 0.09 | 0.31 | 0.48 | not listed | not listed |
| Top-down, seven road classes | LLMDet | 20 min | 2.3 GB | 0.29 | 0.60 | 0.49 | 0.58 | 0.32 | 0.07 | 0.00 |
| | OWLv2 | 6 min | 0.7 GB | 0.44 | 0.92 | 0.16 | 0.45 | 0.47 | 0.44 | 0.65 |

Each mean covers only the listed classes that occur in that part of the clip. With seven road classes,
bicycle counts as well: 0.00 for LLMDet and 0.04 for OWLv2.

**LLMDet stays the default in every view.** The rule, set before scoring, was to switch only for a clear
win that does not make cars worse.

- **Eye level:** OWLv2 is worse. It finds few people (recall 0.27 against 0.67).
- **High angle:** equal on average, with cleaner labels for cars (precision 1.00 against 0.86), but it
  finds fewer of them (recall 0.77 against 0.97). At the tracker's present limit of 0.35 OWLv2 would
  have had a car recall of 0.98. That was only seen afterwards, so it does not count as a result; it
  shows how much depends on this limit.
- **Top-down:** much better for cars, much worse for trucks and buses.
- **If every road class matters from straight above,** including people and bicycles, OWLv2 with the seven road classes is worth a try.
  Counting classes that are not listed as 0, its mean over all seven true classes is 0.44. LLMDet with
  its own list of four reaches 0.33. Trucks are still far worse (0.16 against 0.66), and only 40% of
  its car labels are right.

**Why LLMDet lost its trucks with a longer list.** Mostly its scores, not the list itself. With seven
classes, truck AP50 from above is 0.00 at the present tracker limit of 0.35 and 0.49 at 0.20. OWLv2's
truck problem is another one: it gives trucks the wrong name with either list.

### OWLv2 with the class check

`check-classes` asks a vision-language model what each tracked object is. These numbers cover the whole
clip, including the part on which the limit was chosen. Precision / recall, all classes:

| View | LLMDet | LLMDet, without doubtful labels | OWLv2 | OWLv2, without doubtful labels |
|---|---|---|---|---|
| Eye level | 0.75 / 0.49 | 0.83 / 0.48 | 0.83 / 0.34 | 0.87 / 0.33 |
| High angle | 0.72 / 0.70 | 0.81 / 0.69 | 0.81 / 0.66 | 0.85 / 0.66 |
| Top-down | 0.48 / 0.31 | 0.63 / 0.31 | 0.61 / 0.36 | 0.74 / 0.36 |

The check helps both detectors. It found 31 of 48 wrong OWLv2 tracks and doubted 2 of 100 right ones.
Top-down, replacing the class with the model's suggestion raised truck AP50 from 0.22 to 0.66, but
elsewhere it made people and some cars worse, so it stays off.

### Using OWLv2 for one view

Put this in your own settings file. `high` and `new_track` are the limits that were chosen above.

```yaml
detect:
  by_view:
    top-down:
      model: owlv2
      weights: google/owlv2-base-patch16-ensemble
      revision: cfd3195ba4ea9592eec887ded089f4c08eff231d
      score: 0.05
track:
  by_view:
    top-down: {high: 0.3, new_track: 0.3}
```

With the seven road classes the chosen limit was 0.2. To run the comparison yourself:

```bash
uv run python tools/compare_detectors.py owlv2 <recording id>
```

## RF-DETR trained on real drone photos

A small detector was trained on real photos from above ([how](training.md#training-on-real-drone-photos))
and compared in the same way. It has never seen a simulated picture.

| View | Detector | Time | GPU memory | Mean AP50 | car | truck | bus | motorcycle | person |
|---|---|---|---|---|---|---|---|---|---|
| Top-down | LLMDet | 23 min | 2.2 GB | 0.57 | 0.60 | 0.66 | 0.68 | 0.35 | not listed |
| | RF-DETR | 1 min | 0.2 GB | **0.83** | 0.98 | 0.83 | 0.64 | 0.87 | not listed |
| High angle | LLMDet | 18 min | 2.2 GB | **0.87** | 0.97 | 0.97 | 0.76 | not present | 0.77 |
| | RF-DETR | 1 min | 0.2 GB | 0.47 | 0.87 | 0.53 | 0.46 | not present | 0.00 |
| Eye level | LLMDet | 4 min | 2.3 GB | **0.39** | 0.62 | not listed | 0.59 | 0.10 | 0.64 |
| | RF-DETR | 19 s | 0.2 GB | 0.05 | 0.23 | not listed | 0.00 | 0.00 | 0.00 |

The eye-level mean also counts vans, which neither detector found.

- **From straight above it is a clear win:** better for cars, trucks and motorcycles, slightly worse for
  buses. Of its truck labels, 42% are right. With LLMDet all were, but LLMDet found fewer of the trucks
  (66% against 93%).
- **It finds only cars, trucks, buses and motorcycles.** People and bicycles are never found, and vans
  are called cars. Over all seven classes of the clip, with 0 for the missing ones, the mean is 0.47.
  LLMDet with its own list reaches 0.33, and OWLv2 with seven classes 0.44.
- **For the other two views it is no use.** The training photos all look straight down.

**It is not the default,** although it wins top-down, because its weights are not part of this repository.
After training it yourself, switch it on for top-down clips with your own settings file:

```yaml
detect:
  by_view:
    top-down:
      model: rfdetr
      weights: outputs/models/songdo
      revision: null
      score: 0.05
```

The tracker's present limits suit it, so they need no change.
