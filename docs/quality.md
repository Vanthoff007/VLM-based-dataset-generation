# How good are the quality checks?

`run` marks each label as passed or doubtful and never changes it. Two checks are on by default:

- **relative_size**: in top-down clips, compares the typical size of a track with the typical car.
  A bus the size of a car is doubtful.
- **nested**: in clips seen from above, doubts a box that lies inside a larger box of its class. It
  is often only the bonnet or the rear of a car.

**When a label is doubted, it is usually wrong. When a label passes, it can still be wrong.** At eye
level neither check applies, so every label passes without having been examined. The output says how
many labels that concerns.

## Measured on simulated video

Three AirSim clips of one street: eye level, high angle and top-down, 250 frames each. The simulator
gives the right answer for every box. The objects were divided into two halves, class by class.
Limits were chosen on one half and then measured on the other. A track counts as wrong if at least
half of its labels are wrong. Here a van labelled as a car counts as right.

Results on the test half, with both checks on:

| View | Wrong tracks doubted | Right tracks doubted | Wrong labels doubted | Right labels doubted |
|---|---|---|---|---|
| Top-down | 9 of 20 | 1 of 12 | 310 of 601 | 33 of 403 |
| High angle | 2 of 22 | 0 of 18 | 21 of 507 | 0 of 1,038 |
| Eye level | 0 of 15 | 0 of 25 | 0 of 263 | 0 of 749 |
| All | 11 of 57 | 1 of 55 | 331 of 1,371 | 33 of 2,190 |

Keeping only the passed labels raises the share of right labels in this half from 61% to 67%. That
helps, but three of four wrong labels still pass. People labelled as motorcycles are the largest
group in the top-down clip: the class "person" was missing from the list. Checking the class list
prevents more errors than these checks find.

## Asking a model what each object is

`check-classes` shows Qwen3.5-4B up to three crops of each tracked object, without the label, and
marks the label as doubtful if most answers disagree. **It is off by default.** It was run on the
three simulated clips on 31 December 2026. All three show the same street, so this is a first
indication and not a general result.

What a track really shows is the object under more than half of its labels. An object under 32 pixels,
or only seen cut off by the edge of the picture, is not asked about.

| Tracks | Eye level | High angle | Top-down | All |
|---|---|---|---|---|
| All | 103 | 80 | 67 | 250 |
| Not asked, too small or cut off | 50 | 39 | 28 | 117 |
| "person" on someone riding a bike | 4 | 1 | 0 | 5 |
| **Wrong label** | 14 | 21 | 21 | 56 |
| ... and doubted | 11 | 14 | 18 | **43** |
| **Right label** | 35 | 19 | 18 | 72 |
| ... but doubted | 3 | 0 | 0 | **3** |
| Suggested class right / wrong | 3 / 11 | 3 / 10 | 15 / 3 | 21 / 24 |
| Marked as duplicates / really the same object | 3 / 3 | 5 / 4 | 8 / 8 | 16 / 15 |

Riders are counted apart because the simulator treats rider and bike as one object.

What that does to the labels, as precision / recall / AP50. A dash means that AP50 is not calculated
over all classes together:

| View | Class | Before | Without doubtful labels | With the suggested classes |
|---|---|---|---|---|
| Eye level | all | 0.75 / 0.49 / - | 0.83 / 0.48 / - | 0.74 / 0.49 / - |
| | car | 0.98 / 0.70 / 0.70 | 0.98 / 0.64 / 0.64 | 0.94 / 0.66 / 0.65 |
| | bus | 1.00 / 0.54 / 0.54 | 1.00 / 0.54 / 0.54 | 0.79 / 0.62 / 0.58 |
| | person | 0.71 / 0.66 / 0.60 | 0.72 / 0.66 / 0.60 | 0.63 / 0.66 / 0.58 |
| | motorcycle | 0.53 / 0.49 / 0.43 | 0.76 / 0.49 / 0.47 | 0.65 / 0.49 / 0.46 |
| High angle | all | 0.72 / 0.70 / - | 0.81 / 0.69 / - | 0.73 / 0.71 / - |
| | car | 0.77 / 0.96 / 0.96 | 0.83 / 0.96 / 0.96 | 0.79 / 0.96 / 0.95 |
| | truck | 0.60 / 0.86 / 0.69 | 0.81 / 0.79 / 0.73 | 0.68 / 0.86 / 0.75 |
| | bus | 0.71 / 0.59 / 0.55 | 0.98 / 0.59 / 0.58 | 0.58 / 0.76 / 0.70 |
| | person | 0.73 / 0.66 / 0.60 | 0.76 / 0.66 / 0.60 | 0.75 / 0.66 / 0.60 |
| Top-down | all | 0.48 / 0.31 / - | 0.63 / 0.31 / - | 0.60 / 0.39 / - |
| | car | 0.77 / 0.74 / 0.65 | 0.93 / 0.74 / 0.72 | 0.91 / 0.89 / 0.86 |
| | truck | 0.93 / 0.41 / 0.40 | 0.97 / 0.41 / 0.41 | 0.77 / 0.81 / 0.63 |
| | bus | 0.34 / 0.66 / 0.26 | 1.00 / 0.66 / 0.66 | 0.85 / 0.78 / 0.68 |
| | motorcycle | 0.16 / 0.41 / 0.19 | 0.19 / 0.41 / 0.24 | 0.16 / 0.41 / 0.19 |

- **Leaving out doubtful labels helps.** More of the remaining labels are right in every view. The
  price is a little recall: car at eye level and truck at high angle.
- **Using the suggested class only helps clearly from straight above.** Elsewhere more suggestions
  were wrong than right. The model can only choose from the class list of the clip, so a truck became
  a bus at eye level, where "truck" was not in the list.
- **Got worse:** three right car labels at eye level were doubted. In the crops, a person or a cyclist
  stands in front of the car, and the model named the person.
- **Looked at by eye:** a sheet of 32 crops, chosen mostly where label and truth differ. It matched the
  counted results. Some tracks counted as wrong show a real truck, but the box covers only its cab.
- **Speed and memory:** 0.8 seconds per crop, 2 to 3 minutes per clip, 3.3 GB of GPU memory.

**One fault was fixed between runs.** In the first run, on the eye-level clip only, 35 of 153 answers
could not be read, because the model explained itself instead of giving the asked format. Now its reply is
started for it (`reply_start`), and all 384 answers can be read. The first run doubted 6 of 14 wrong
labels and 1 of 35 right ones, and left 14 tracks unclear. Nothing else was changed after seeing scores.

### Another model for the same questions

[Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B) (Apache 2.0) was tried instead of Qwen3.5-4B on
1 January 2027, with the same questions, pictures and limits. **It is not used.**

| | Qwen3.5-4B | Molmo3-4B |
|---|---|---|
| Wrong labels doubted, of 56 | **43** | 29 |
| Right labels doubted, of 72 | 3 | **2** |
| Precision / recall without doubtful labels, eye level | **0.83** / 0.48 | 0.80 / 0.48 |
| ... high angle | 0.81 / **0.69** | 0.81 / 0.68 |
| ... top-down | **0.63 / 0.31** | 0.57 / 0.29 |
| Time for the three clips | **399 s** | 732 s |
| Classes proposed, of 7 (eye / high / top) | **5** / 4 / 4 | 4 / 4 / 4 |
| Classes confirmed from the road list and tiles | 7 / 7 / 7 | 7 / 7 / not run |
| Most GPU memory | **3.3 GB** | 3.7 GB |

In 4-bit it does not fit into 4 GB by itself: loading ran out of memory, because its table of words
(744 MB) is not shrunk. It ran only after a change that keeps this table in normal memory. That change is
not part of Perceptra. It was not tried on the real footage, because it was already behind here.

## Judged by eye on a real drone clip

An AI assistant, not a person, looked at 130 tracks of the top-down junction clip and called each
one right or wrong before seeing what the checks said. Nine it was unsure about are left out. **These are opinions,
not ground truth.**

| Half | Wrong tracks doubted | Right tracks doubted |
|---|---|---|
| Used for choosing limits | 32 of 42 | 0 of 19 |
| Test | 30 of 36 | 0 of 24 |

This looks better than it is. The rules were designed after looking at sizes in this clip, only one
bus and one truck in the sample were right, and the test half had been looked at before the limit for
buses was lowered from 2.0 to 1.6. The old limit doubted correct buses in the simulated clip.

The clip was then labelled again with an edited class list and judged the same way, with the limits
already fixed. It shows many of the same objects, so it is not independent evidence:

| Class | Wrong tracks doubted | Right tracks doubted |
|---|---|---|
| bus | 21 of 21 | 0 of 1 |
| truck | 8 of 11 | 0 of 1 |
| car | 16 of 22 | 0 of 25 |
| pedestrian | 6 of 8 | 0 of 20 |
| motorcycle | 1 of 7 | 0 of 9 |

Left out: 11 tracks that were unclear, and 16 pedestrian boxes that covered several people.

## Checks that are off

They can be turned on with `check.use` in the settings. Counts are for the simulated test half: 57
wrong and 55 right tracks.

| Check | Wrong doubted | Right doubted | Why it is off |
|---|---|---|---|
| conflict | 1 | 0 | Finds almost nothing, because such boxes are merged before they are stored |
| class_change | 3 | 1 | Finds little |
| handover | 6 | 4 | Doubts nearly as many right tracks |
| short (under 5 labels) | 8 | 5 | Doubts nearly as many right tracks |
| flicker (0.8) | 15 | 7 | Finds more, but a third of the tracks it doubts are right |
| size_jump | 0 | 0 | Doubts single labels: 13 wrong and 8 right |
| static | 3 | 0 | Few cases, and it found none in the tuning half |

On 80 labels of a real phone clip, conflict and class_change together did not separate wrong labels
from right ones: 3 of 40 doubted labels were wrong, against 2 of 40 passed ones.
