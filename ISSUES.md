# Issues

Open problems, most important first. The numbers come from the
[documents](README.md#documentation) and the stored results. AirSim numbers are for simulated video only.

## 1. Classes are missing from the proposed list

- **Evidence:** in the top-down AirSim clip "person" was not proposed. All 1,319 people were missed,
  and 454 labels called a person a motorcycle. Truck and bicycle were missing at eye level, and
  motorcycle, bicycle and van at high angle.
- **Partly solved:** a class finder that also looks at zoomed-in tiles is used at eye level, where it
  improved the labels. With `starter: only` it finds all 7 classes in every clip.
- **Still open from above:** longer lists make the labels worse there. Top-down mean AP50 falls from
  0.22 to 0.10, or to 0.14 with `only` ([numbers](docs/results.md#longer-class-lists)). So the older
  finder is used for high-angle and top-down clips, and classes stay missing.
- **The older finder is unsteady:** showing it pictures of 512 instead of 448 pixels replaced
  "motorcycle" with "pedestrian" in the top-down list.
- **Adding "person" by hand is not enough from above:** in a real straight-down clip LLMDet found 45 of 151
  people, with 448 wrong labels. OWLv2 helped in the simulated clip but not in the real one
  ([docs/detectors.md](docs/detectors.md#people-from-above-owlv2-for-the-other-classes-not-used)).
- **Training for it, tried once:** a short trial on real photos found 93 of 151 people in that clip, but with 1,483
  wrong labels, and it lost trucks and motorcycles elsewhere, so it is not used
  ([docs/training.md](docs/training.md#result-not-passed-so-the-detector-in-use-stays)).
- **Next step:** a real straight-down clip in which every person is labelled, and training with more weight on
  motorcycles and trucks. Until then, edit the list by hand and keep it short.

## 2. Wrong bus and truck labels from above

- **Evidence:** top-down AirSim precision for bus is 0.34, and 160 labels called a car a bus. In the
  real drone clip 21 of 22 buses and 11 of 12 trucks looked wrong. Editing the class list did not
  help. Vans were never labelled correctly in any AirSim clip.
- **Partly solved:** `check-classes` finds most of them. Without the labels it doubts, top-down
  precision for bus rises from 0.34 to 1.00 and for car from 0.77 to 0.93. It is off by default.
- **Tried:** OWLv2 instead of LLMDet. From above it finds far more cars, but names trucks wrongly more
  often ([docs/detectors.md](docs/detectors.md)).
- **Better top-down on AirSim, if you train the detector yourself:** the pipeline then uses a detector trained
  on real drone photos there. Bus precision rises from 0.34 to 0.98, and 89% of the trucks are found
  instead of 41%. But 240 of its 523 truck labels are wrong
  ([docs/detectors.md](docs/detectors.md#in-the-normal-pipeline)). It is worse at the high angle, where it
  is not used.
- **At an angle:** the public RF-DETR Large, now the default there, is ten times faster than LLMDet but worse
  for trucks (AP50 0.49 against 0.68) and buses (0.37 against 0.55). It does not know vans, and found
  none of the 37 people in the real set AU-AIR.
- **How much names matter:** straight down, 8% to 14% of the vehicles have the wrong name, and at an angle 2% to
  13%, mostly vans ([docs/naming.md](docs/naming.md)).
- **Next step:** training photos from a high angle that also show people and vans, or a naming step for views
  from above.

## 3. No frames of our own clips are labelled by hand

- **Evidence:** the phone clip and the drone clip were only judged by eye, by an AI assistant, on samples.
- **Partly solved:** three public sets that other people labelled were scored
  ([docs/benchmark.md](docs/benchmark.md)). Two of them leave many objects unlabelled, so their precision
  reads too low, and none was filmed with a walking phone. A fourth clip, from VisDrone, was used for
  people from straight above; it also leaves out many of them.
- **On those sets:** people and vans are found badly in every view, and LLMDet finds only 15% of the
  motorcycles from straight above.
- **Trials on real photos** are judged on these same sets, and by now several choices have been made on them.
- **Next step:** label about 20 frames per real clip with `pick-frames`, without looking at the
  model's labels first, and run `eval`.

## 4. Small objects

- **Evidence:** the old proposer saw four frames shrunk to 512 pixels or less, so small people could
  vanish. The class check cannot help either: of 250 AirSim tracks, 99 are too small for it (under
  32 pixels) and 18 are only seen cut off by the edge.
- **Tried:** with zoomed-in tiles, "person" was proposed for the top-down clip, but the detector still
  found almost none of them (recall 0.02 at best).
- **Next step:** decide whether the 32-pixel limit is right.

## 5. The tracker leaves out some right boxes

- **Evidence:** of the boxes that score high enough to start a track, 3% to 10% become no label. At eye level in
  AirSim, 196 of 267 were on a real object without another label. In the real VisDrone clips it was at least 722
  of 3,191 ([docs/results.md](docs/results.md#what-the-tracker-leaves-out)).
- **Next step:** find out why boxes with a good score join no track. The length limit explains only a few.

## 6. The class list is not held for approval

- **Evidence:** `run` shows a warning and goes straight on to detection. A bad list costs a full
  detection run: 18 to 23 minutes for each AirSim drone clip.
- **Next step:** decide whether `run` should stop until the list is approved. Until then, use
  `propose` first and edit the file.

## 7. Most wrong labels pass the quality checks

- **Evidence:** on the AirSim test half, the rules doubted 331 of 1,371 wrong labels. At eye level no
  rule applies, so every label passes unexamined.
- **Class check:** it doubted 43 of 56 wrong tracks and 3 of 72 right ones, but could not judge 117 of
  250 tracks, which are too small or cut off.
- **Next step:** decide whether `run` should include it, at 2 to 3 minutes for each clip.

## 8. One fixed class list gave a mixed result

- **Evidence:** only the eye-level clip is done. The share of right labels rose from 75% to 80%, and
  truck and bicycle were found. AP50 fell for bus (0.54 to 0.41) and car (0.70 to 0.67).
- **Next step:** finish the two drone clips as the "add all classes" comparison.

## 9. Identity switches

- **Evidence:** one object changed its track number 45 times at eye level, 10 times at high angle and
  7 times top-down. A track is not joined again after more than a second out of sight.
- **Next step:** none planned yet. Joining tracks by appearance is one option.

## 10. Correction files were never opened in CVAT

- **Evidence:** export and import were tested only with a file changed by a script.
- **Next step:** load one exported review folder in CVAT, correct a few labels and import the result.
  The folder is in the private data backup ([WIP.md](WIP.md#data-to-download-first)).

## 11. The GPU has only 4 GB

- **Evidence:** the old proposer needed 3.4 to 3.5 GB, so nothing else can use the GPU at that time.
  It is still used for views from above.
- **Next step:** none. The class check needs 3.3 GB.

## 12. Some published numbers cannot be worked out again

- **Evidence:** the KITTI and VisDrone rows in [docs/results.md](docs/results.md#what-the-tracker-leaves-out) and
  [docs/naming.md](docs/naming.md) came from a [stopped experiment](docs/paper-exploration.md). The code that read those
  two sets is deleted. Our boxes and the scores are in the private data backup.
- **Next step:** none planned. New code to read the two sets would be needed.

What these problems mean for a user is in the [README](README.md#bottlenecks). Limits that are known and accepted
for now are there too, under [known limits](README.md#known-limits).
