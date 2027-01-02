# Results so far

Measured on 2026-12-26 with the default models on a laptop GPU with 4 GB of memory. **The numbers
on this page are for simulated video unless a table says otherwise.** Scores on real footage that other people
labelled are in
[benchmark.md](benchmark.md).

## Simulated video (AirSim)

Three clips of one street, 250 frames each. The simulator gives the right box for every object. The
models proposed the class list of each clip themselves. A label is right if its class matches and
it overlaps the true box by at least half (IoU 0.5).

Precision is the share of labels that are right. Recall is the share of real objects that were
found. AP50 combines both.

| View | Class | Precision | Recall | AP50 |
|---|---|---|---|---|
| Eye level | car | 0.98 | 0.70 | 0.70 |
| | bus | 1.00 | 0.54 | 0.54 |
| | person | 0.71 | 0.66 | 0.60 |
| | motorcycle | 0.53 | 0.49 | 0.43 |
| | van | 0 | 0 | 0 |
| | truck, bicycle | not proposed | 0 | 0 |
| High angle | car | 0.77 | 0.96 | 0.96 |
| | truck | 0.60 | 0.86 | 0.68 |
| | bus | 0.71 | 0.58 | 0.55 |
| | person | 0.73 | 0.66 | 0.60 |
| | motorcycle, bicycle, van | not proposed | 0 | 0 |
| Top-down | car | 0.77 | 0.74 | 0.65 |
| | truck | 0.93 | 0.41 | 0.40 |
| | bus | 0.34 | 0.66 | 0.26 |
| | motorcycle | 0.16 | 0.41 | 0.19 |
| | person, bicycle, van | not proposed | 0 | 0 |

These scores were made with LLMDet in every view. Angled and top-down clips now use other detectors for most
classes: [detectors.md](detectors.md) has their scores.

- **Missing classes are a likely cause of errors.** In the top-down clip "person" was not proposed,
  and 454 labels called a person a motorcycle. Another 160 called a car a bus.
- **Vans** were in the scene but were never labelled correctly.
- **Riders count against "person".** A label on someone riding a bicycle or motorcycle counts as
  wrong, because the simulator treats rider and vehicle as one object. Without those labels, the
  precision for person is 0.97 at eye level and 0.80 at high angle.

### Longer class lists

Measured on 31 December 2026. The table above used the first class finder, which looks at four
shrunken frames in one question. A newer one also looks at zoomed-in tiles, and can use a starter list
of seven road classes: `confirm` adds the ones the model sees, `add_all` adds all of them, and `only` does the
same as `confirm` but drops every class that is not on the list.

**Classes found.** Out of the seven true classes in each clip:

| View | Old class finder | Tiles, no starter list | `confirm` | `add_all` | `only` |
|---|---|---|---|---|---|
| Eye level | 5 | 5 | 7 | 7 | 7 |
| High angle | 4 | 4 | 5 | 7 | 7 |
| Top-down | 4 | 6 | 7 | 7 | 7 |

**Label quality** after detection and tracking with each list. The class columns show AP50.

| View | Class list | Precision / recall, all classes | Mean AP50 | car | truck | bus | van | person | motorcycle | bicycle |
|---|---|---|---|---|---|---|---|---|---|---|
| Eye level | Old proposer | 0.75 / 0.49 | 0.32 | 0.70 | 0.00 | 0.54 | 0.00 | 0.60 | 0.43 | 0.00 |
|  | Tiles, no starter list | 0.78 / 0.53 | 0.36 | 0.69 | 0.29 | 0.46 | 0.00 | 0.60 | 0.46 | 0.00 |
|  | `confirm` | 0.79 / 0.51 | 0.37 | 0.67 | 0.17 | 0.38 | 0.00 | 0.60 | 0.45 | 0.35 |
|  | `add_all` | 0.79 / 0.51 | 0.37 | 0.67 | 0.17 | 0.38 | 0.00 | 0.60 | 0.45 | 0.34 |
|  | `only` | 0.80 / 0.51 | 0.37 | 0.67 | 0.16 | 0.41 | 0.00 | 0.60 | 0.45 | 0.30 |
| High angle | Old proposer | 0.72 / 0.70 | 0.40 | 0.96 | 0.68 | 0.55 | 0.00 | 0.60 | 0.00 | 0.00 |
|  | Tiles, no starter list | 0.74 / 0.70 | 0.40 | 0.96 | 0.66 | 0.56 | 0.00 | 0.61 | 0.00 | 0.00 |
|  | `confirm` | 0.73 / 0.67 | 0.38 | 0.95 | 0.54 | 0.51 | 0.04 | 0.61 | 0.00 | 0.00 |
|  | `add_all` | 0.71 / 0.67 | 0.39 | 0.96 | 0.55 | 0.53 | 0.04 | 0.58 | 0.00 | 0.04 |
|  | `only` | 0.68 / 0.68 | 0.39 | 0.96 | 0.58 | 0.51 | 0.02 | 0.62 | 0.00 | 0.02 |
| Top-down | Old proposer | 0.48 / 0.31 | 0.22 | 0.65 | 0.40 | 0.26 | 0.00 | 0.00 | 0.19 | 0.00 |
|  | Tiles, no starter list | 0.54 / 0.16 | 0.10 | 0.47 | 0.00 | 0.17 | 0.00 | 0.00 | 0.03 | 0.00 |
|  | `confirm` | 0.49 / 0.14 | 0.09 | 0.40 | 0.00 | 0.15 | 0.00 | 0.00 | 0.09 | 0.00 |
|  | `add_all` | 0.49 / 0.14 | 0.09 | 0.41 | 0.00 | 0.15 | 0.00 | 0.00 | 0.06 | 0.00 |
|  | `only` | 0.52 / 0.24 | 0.14 | 0.65 | 0.00 | 0.22 | 0.00 | 0.00 | 0.11 | 0.00 |

- **A longer list finds more classes but does not give better labels from above.** At eye level the
  mean AP50 rises from 0.32 to 0.36 or 0.37. At the high angle it hardly changes. Top-down it falls
  from 0.22 to 0.10 without a starter list, and to 0.14 with `only`.
- **Unrelated names take boxes away.** From above, the detector gave 1,589 of 3,713 true objects a name
  such as "traffic light" or "street light". At eye level it was 53 of 4,286. `only` prevents this, and
  car returns to 0.65.
- **More names also lower the scores.** With `only`, 3 truck boxes from above reach the score that the
  tracker needs. With the old four-class list it was 90. So truck stays at 0.
- **Worse at eye level too:** bus falls from 0.54 to between 0.38 and 0.46.
- `only` was added after seeing the first results, so it was not chosen blindly. All results come from
  one street.

**What is used now.** Tiles at eye level, where they helped, and the old class finder for high-angle,
top-down and unknown views, where tiles gave no gain or did harm. This choice rests on **one simulated
street**, so check the class list of every clip. Run again, the old finder gave the same lists for both
drone clips. It is sensitive, though: with pictures of 512 instead of 448 pixels, the top-down list had
"pedestrian" in place of "motorcycle".

No starter list is used by default, because the right one depends on the footage. For road footage, set
`propose: {scene: road, starter: only}`. For views from above, keep the list as short as possible.

### Asking a model what each object is

`check-classes` doubted 43 of 56 wrong tracks and 3 of 72 right ones. Without the doubtful labels:

| All classes, precision / recall | Before | Without doubtful labels |
|---|---|---|
| Eye level | 0.75 / 0.49 | 0.83 / 0.48 |
| High angle | 0.72 / 0.70 | 0.81 / 0.69 |
| Top-down | 0.48 / 0.31 | 0.63 / 0.31 |

It is off by default. All numbers, and what got worse, are in
[quality.md](quality.md#asking-a-model-what-each-object-is).

## What the tracker leaves out

Only tracked boxes become labels. A box is left out if it joins no track, or if its track has fewer than 3
boxes (`track.min_length`). Nothing is lost for good: every box the detector stored stays in the record store.
Counted on 2 January 2027 from stored runs with the default settings:

| Clips | Score needed to start a track | Boxes stored | Kept as labels | In no track | In a track under 3 boxes |
|---|---|---|---|---|---|
| AirSim, eye level | 0.35 | 3,741 | 2,476 | 1,206 | 59 |
| AirSim, high angle | 0.5 | 18,169 | 2,944 | 15,211 | 14 |
| AirSim, top-down | 0.35 | 4,651 | 2,150 | 2,482 | 19 |
| KITTI, eye level, 4 clips | 0.35 | 24,364 | 15,326 | 8,916 | 122 |
| VisDrone, from above, 7 clips | 0.5, and 0.35 in the top-down clip | 344,199 | 43,983 | 299,580 | 636 |

Most of them have a low score: detectors store boxes from 0.05 or 0.2 up, so that the tracker can use weak ones
to continue a track. The ones that matter are those with a score high enough to start a track:

| Clips | Such boxes | Left out | Of these, on a labelled object that has no other label |
|---|---|---|---|
| AirSim, eye level | 2,566 | 267 (10%) | 196 |
| AirSim, high angle | 2,455 | 77 (3%) | 44 |
| AirSim, top-down | 1,981 | 80 (4%) | 51 |
| KITTI | 13,836 | 661 (5%) | 57 |
| VisDrone | 37,103 | 3,191 (9%) | 722 |

- "On a labelled object" means an overlap of at least half (IoU 0.5), whatever the class. KITTI and VisDrone do
  not label every object, so their last column may be too low.
- The code that read KITTI and VisDrone was deleted with a [stopped experiment](paper-exploration.md), so those two
  rows cannot be worked out again with this code.
- At eye level in AirSim, most of these boxes were on real objects. Only 59 boxes there were in short tracks, so
  the length limit is not the main cause. Why the others joined no track has not been looked into.

## Fewer near-identical frames

`export.thin` leaves out frames that hardly differ from the last exported one, by the change in the
picture and the movement of the objects. The limits were set before looking at these counts. Frames,
labels and tracks stay in the store.

| Clip | Frames | Exported |
|---|---|---|
| Eye level | 250 | 191 |
| High angle | 250 | 101 |
| Top-down | 250 | 88 |

It is **off by default**: a detector trained on the reduced frames was a little worse in all three views
([training.md](training.md)).

## Other detectors

OWLv2 was compared with LLMDet on the same clips. It is three times faster and needs a third of the
memory, but it is no clear win in any view, so LLMDet stays the default. From straight above it finds
far more cars and names trucks wrongly.

A small detector trained on real drone photos is a clear win from straight above: mean AP50 0.83 against
0.57, and 0.98 against 0.60 for cars. It knows only cars, trucks, buses and motorcycles, and is worse in
the other two views. Once you have trained it, the pipeline uses it for those four classes in top-down
clips. On the whole clip, precision and recall over all classes rise from 0.48 and 0.31 to 0.70 and 0.41.
Only 54% of its truck labels are right. All numbers are in [detectors.md](detectors.md#in-the-normal-pipeline).

## Training on the labels

A detector trained on our labels reaches a mean AP50 of 0.31 at eye level, 0.78 at the high angle and
0.40 top-down. With exact labels it is 0.44, 0.90 and 0.65. Training and test frames show the same
street, so this says nothing about new places. Details are in [training.md](training.md).

Two short trials on real photos did not meet the conditions set for them beforehand, so neither changed the
pipeline: [people from above](training.md#result-not-passed-so-the-detector-in-use-stays) and
[street pictures for eye level](training.md#result-four-of-five-conditions-met-so-llmdet-stays).

## Better names for vehicles

Measured as a ceiling, without a naming model: at eye level vehicles are mostly missed and not misnamed. From
straight above, better names for vans and buses could help. All numbers are in [naming.md](naming.md).

## Two real clips, judged by eye

These clips have no ground truth. An AI assistant, not a person, looked at samples and called each
object right or wrong. **These are opinions on samples, not measured accuracy.**

The class list of the drone clip was edited after the first run: "traffic light" was removed and
"motorcycle" was added. The definitions were rewritten too, but the detector does not read those.

| Drone clip, wrong / right objects | First list | Edited list |
|---|---|---|
| bus (all) | 22 / 1 | 21 / 1 |
| truck (all) | 10 / 1 | 11 / 1 |
| car (sample of 48) | 22 / 25 | 22 / 25 |
| pedestrian (sample of 48) | 11 / 16 | 8 / 20 |
| motorcycle (all) | not in the list | 7 / 9 |

Unclear objects and boxes around several people are left out. Editing the list removed 1,584 wrong
traffic light labels. It did not fix bus and truck: taxis and pickups are still called buses, and
roofs and vans are still called trucks.

In 40 labels from the phone clip, one was clearly wrong, one was unclear and two boxes covered two
flags each.

## Quality checks

See [quality.md](quality.md).

## Not tried yet

- MM Grounding DINO and the SAM 2.1 masks have only run with made-up models in the tests, never with
  their real weights. OWLv2 has been scored ([detectors.md](detectors.md)), but the `cross-check`
  command that uses it has not.
- The review files were exported from a real clip, changed by a script and read back. They have
  not been opened in CVAT itself.
- No model trained on Perceptra's own labels has been tried on a place it has never seen. Those trained on real
  photos have ([benchmark.md](benchmark.md), [training.md](training.md)).
