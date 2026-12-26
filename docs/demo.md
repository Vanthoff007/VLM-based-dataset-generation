# Showing Perceptra to other people

The demo takes a clip, shows the labelled dataset it became, and opens that dataset on Hugging
Face. Do the slow part, processing on the GPU, beforehand.

## Once, before the first demo

1. Sign in to Hugging Face on the laptop. Choose **Log in with your browser**, open the address it
   prints and enter the code. Nobody else needs your password or a token.

   ```bash
   uv run hf auth login
   ```

2. Process the clips and upload each finished dataset. Close AirSim first, because both need the
   GPU. Results that already exist are reused.

   ```bash
   uv run perceptra run data/raw --upload
   ```

   To upload a dataset that is already finished, without the GPU:

   ```bash
   uv run perceptra upload <dataset version>
   ```

   Add `--dry-run` to see what would be sent without sending it.

   To leave out the labels that the automatic checks doubt, write a version without them first and
   upload that one. [quality.md](quality.md) says what the checks can and cannot find.

   ```bash
   uv run perceptra export <recording id> --labels passed
   ```

Each upload prints the address of its page. Uploads are always private.

## The demo, about five minutes

1. **The problem.** Play the original clip from `data/raw/`. A robot's camera records hours of
   this, and labelling it by hand is slow.
2. **The class list.** Open the clip's file in `classes/`. A vision-language model suggested these
   classes, and a person can edit them.
3. **The result.** Play the clip's video in `outputs/previews/`. Point out one object that keeps
   its number from frame to frame, and also a mistake: many buses and trucks in the
   drone clip are really cars or roofs. The labels are not checked by a person.
4. **Where a label came from.** Pick any label number and show its frame, time and model:

   ```bash
   uv run perceptra trace <dataset version> 1
   ```

5. **The shared dataset.** Open the Hugging Face page in the browser where you are signed in. Show
   the class table, the source credit, and `annotations/` (COCO) and `labels/` (YOLO) under
   **Files and versions**.

## Who can open the page

| | Private (how Perceptra uploads) | Public |
|---|---|---|
| Who can open it | Only you, so show it on your own screen | Anyone with the link |
| Table of images on the page | Needs a paid Hugging Face plan | Free |

Before you make a dataset public, check that:

- you have looked through the labels and they are good enough to put your name on;
- the page names the source and licence of the clip, and that licence allows sharing;
- you are comfortable publishing the people in it. **The sample phone clip shows faces.** A
  copyright licence does not settle privacy.

Then open the dataset's **Settings** on Hugging Face and change its visibility. This publishes
every version you have uploaded, not only the newest one. Other people can then download it:

```bash
hf download <your name>/<dataset> --repo-type dataset --local-dir my_dataset
```

Perceptra refuses to upload to a public dataset, so an unchecked new version can't go out by
accident. To add one, make the dataset private again, upload, check it, and make it public.

## Credit and licence of your own clips

Add a `source` to the clip in `data/raw/clips.yaml`, as the sample clips do. It appears on the
page. Without it, the page says that the source and licence are not recorded.
