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
