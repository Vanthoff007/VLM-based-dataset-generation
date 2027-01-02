# A paper idea that was tried and stopped

On 1 and 2 January 2027 a research idea was tried beside Perceptra. **It was stopped on 2 January 2027, and its code
was deleted.** Nothing in Perceptra uses it. This page says what the idea was and what was measured.

## The idea

A labelled dataset stores answers, such as "this box is a van". The rule behind the answer is in a guide that the
file does not contain. When the rule changes, or two sets with different rules are joined, people label again.

The idea was to store something else:

1. **Facts about each object that name no class:** it has four wheels, someone rides it, a third of it is hidden.
2. **A written rulebook:** "a van is a closed vehicle with one body for driver and cargo".

A language model turns each rule into a small program once, and a person approves it. Plain code then makes the
labels from the facts. When a rule changes, only the program changes, and the vision model is asked only for facts
that are missing.

## Why it was tried

Perceptra's labels often disagree with public labels. If much of that comes from different rules and not from mistakes,
labels that can be made again from rules would be useful.

## What was measured

### Do different rules explain the disagreement?

Perceptra labelled 4 KITTI clips and 7 VisDrone clips. The public labels called 214 objects wrong in KITTI and 751 in
VisDrone.

| | KITTI | VisDrone |
|---|---|---|
| Explained by different rules | 38% | 34% |
| Limit set beforehand | 20% | 20% |
| Of that, class names and things left out on purpose | 16% | 12% |
| No public label on the object at all | 48% | 48% |

- So rules matter, but the largest group is objects that nobody labelled.
- The rest of the rules' share is about how boxes are drawn. That part was sorted automatically, and when an
  AI assistant looked at 20 of them, only 11 were a real rule.
- One person judged 200 of the objects by eye without seeing the public labels. Of the 88 that the public labels called
  wrong and that could be judged, **78 were right**.

### Can a model write the rule programs?

A model of 4 billion parameters wrote the programs. It was fixed first and then given 20 rule changes that it had
never seen.
The score is the agreement with the right labels on ten changes chosen beforehand.

| Way to get the new labels | Score |
|---|---|
| True facts and hand-written programs | 98.9% |
| The vision model's facts and hand-written programs | 76.6% |
| A simple table from old names to new names | 60.4% |
| The vision model's facts and the model's programs | **58.7%** |

- **Only 10 of the 20 programs were fully right.** Renaming and single conditions worked. Joining two objects, such
  as a rider and a bike, failed every time.
- The limit set beforehand was at least 5 points above the simple table. The result was 1.7 points below it, so **the
  idea missed its limit**.
- In an earlier round on nine practice changes, the model's programs scored 66.1%, asking the vision model again
  72.1% and hand-written programs 83.4%.
- Facts are a weak spot too: with perfect programs, the vision model's mistakes still cost about 22 points.

### What was not done

- On the 20 unseen changes, the comparison with asking the vision model again stopped after 4.
- A small detector that reads the rulebook was planned and its code written, but it was never trained.
- The test clips that were set aside were never used.

These are small tests: one judge, 11 clips, one program-writing model.

## The closest earlier work

- [Rule-Faithful Schema Filling for Subject-Aware Distractor Localization](https://arxiv.org/abs/2612.43666)
- [Visual Compliance via Executable Safety Rule Entailment](https://arxiv.org/abs/2609.18328)
- [Reconfigurable Radiology Labels Without Relabeling](https://arxiv.org/abs/2607.06597)
- [Provenance Guided Incremental Learning Under Evolving Concept Definitions](https://arxiv.org/abs/2608.23893)

The search for earlier work was not complete.

## What is left

- The 200 judgements, as ids and answers without pictures, are in the private data backup ([data.md](data.md)).
- The tracker and naming numbers for KITTI and VisDrone in [results.md](results.md#what-the-tracker-leaves-out) and
  [naming.md](naming.md) came from this work. The code that read those two sets is deleted, so **they cannot be
  worked out again without writing it anew**.
