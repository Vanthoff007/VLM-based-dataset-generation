"""Run the stages in order. Stages exchange data only through the record store."""

import json
import logging
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import cv2

from perceptra.airsim import import_airsim, is_airsim_folder
from perceptra.asking import ask_all, picture
from perceptra.classcheck import (
    CLASS_CHECK_LOGIC,
    check_classes,
    relabel_rows,
    suggestions,
)
from perceptra.classes import (
    made_by_person,
    register_classes,
    stored_classes,
    write_class_file,
)
from perceptra.config import for_view
from perceptra.detect import detect_recording
from perceptra.evaluate import truth_run
from perceptra.export import export_dataset, exported_frames, validate_dataset
from perceptra.ingest import check_view, ingest_video
from perceptra.labels import current_labels
from perceptra.models import DETECTORS, FAMILY, SEGMENTERS, VLMS
from perceptra.preview import write_preview
from perceptra.propose import (
    PROPOSE_LOGIC,
    TOGETHER,
    method_for,
    propose_classes,
    propose_together,
)
from perceptra.quality import CHECK_LOGIC, check_recording
from perceptra.review import export_review, import_review
from perceptra.runs import key_of, run_stage, stored_run
from perceptra.second import compare, mask_recording
from perceptra.specialist import (
    asked_for,
    merge_rows,
    share_classes,
    usable_common,
    usable_specialist,
)
from perceptra.store import Store
from perceptra.thin import THIN_LOGIC, choose_frames
from perceptra.track import TRACK_LOGIC, track_recording

log = logging.getLogger("perceptra")
GPU_STAGES = ("propose", "detect", "second_detect", "mask", "class_check")


def _prompts(classes):
    return [c.get("prompt", c["name"]) for c in classes]


def _model_of(settings):
    """How a run names its model."""
    return {"model": settings.get("weights", settings["model"]),
            "revision": settings.get("revision")}


class Pipeline:
    def __init__(self, cfg, vlms=VLMS, detectors=DETECTORS, segmenters=SEGMENTERS):
        self.cfg = cfg
        self.work = Path(cfg["paths"]["work"])
        self.outputs = Path(cfg["paths"]["outputs"])
        self.store = Store(self.work / "store")
        self._vlms, self._detectors = vlms, detectors
        self._segmenters = segmenters
        self._model_loaded = False

    def read(self, frame):
        image = cv2.imread(str(self.work / frame["image_path"]))
        if image is None:
            raise OSError(f"cannot read frame image {frame['image_path']}")
        return image

    @contextmanager
    def _model(self, table, settings):
        """Load a model for the duration of a block; never two at once."""
        if self._model_loaded:
            raise RuntimeError("another model is still loaded")
        if settings["model"] not in table:
            raise ValueError(f"unknown model {settings['model']!r}; known: {sorted(table)}")
        self._model_loaded = True
        model = None
        try:
            model = table[settings["model"]](settings)
            yield model
        finally:
            if model is not None:
                model.close()
            self._model_loaded = False

    def ingest(self, path, view=None):
        path = Path(path)
        fps = self.cfg["sample_fps"]
        if is_airsim_folder(path):
            if view is not None:
                raise ValueError("an AirSim folder states its own view")
            limit = self.cfg["airsim"]["min_object_pixels"]
            recording_id = import_airsim(path, self.store, self.work, fps, limit)
            stats = truth_run(self.store, recording_id, limit)["stats"]
            log.info("ground truth: %d boxes; %d objects too small to count", stats["objects"],
                     stats["too_small"])
            for c in stats["unmatched_colours"]:
                log.warning("segmentation colour %s is not in the object list (%d pixels, %d frames)",
                            c["rgb"], c["pixels"], c["frames"])
            return recording_id
        if not path.is_file():
            raise ValueError(f"{path} is neither a video file nor an AirSim recording folder")
        return ingest_video(path, self.store, self.work, check_view(view), fps)

    def class_file(self, recording_id):
        name = Path(self.store.one("recordings", recording_id=recording_id)["file_name"]).stem
        return Path(self.cfg["paths"]["classes"]) / f"{name}_{recording_id}.yaml"

    def _ask(self, questions, settings):
        return ask_all(self.store, questions, settings, self.read,
                       lambda: self._model(self._vlms, settings))

    def _ask_together(self, frames, prompt, settings):
        """The reply to one question about several frames."""
        limits = settings["together"]
        settings = {**settings, "max_new_tokens": limits["max_new_tokens"]}
        with self._model(self._vlms, settings) as model:
            return model.ask([picture(self.read(f), None, limits["image_side"])
                              for f in frames], prompt)

    def propose(self, recording_id, again=False):
        """Make sure a class file exists, and return its current version.

        `again` replaces a list that only the model has touched, never one a person has.
        """
        path = self.class_file(recording_id)
        if path.exists() and again and made_by_person(self.store, recording_id, path):
            log.warning("kept %s: a person edited or approved it. Move it away to get a new "
                        "proposal", path)
            again = False
        if path.exists() and not again:
            return register_classes(self.store, recording_id, path)
        settings = {**self.cfg["propose"], "logic_version": PROPOSE_LOGIC}
        view = self.store.one("recordings", recording_id=recording_id)["view"]
        frames = self.store.frames(recording_id, sampled_only=True)

        def work(_):
            if method_for(view, settings) == TOGETHER:
                return [], propose_together(
                    lambda shown, prompt: self._ask_together(shown, prompt, settings), frames,
                    settings)[1]
            return [], propose_classes(lambda questions: self._ask(questions, settings), frames,
                                       view, settings)[1]

        run = self._stage("propose", recording_id, work, settings)
        if path.exists():
            path.rename(path.with_name(f"{path.name}.{run['run_id']}.bak"))
        write_class_file(path, recording_id, run["stats"]["classes"])
        return register_classes(self.store, recording_id, path, run["run_id"])

    def _view(self, recording_id):
        return self.store.one("recordings", recording_id=recording_id)["view"] or "unknown"

    def _detect_plan(self, recording_id, class_version):
        """The settings of a detection with these classes, and the classes as the model gets them."""
        view = self._view(recording_id)
        cfg = for_view(self.cfg["detect"], view)
        settings = {k: v for k, v in cfg.items() if k not in ("mode_by_view", "specialist", "common")}
        settings |= {"mode": cfg["mode_by_view"][view],
                     "class_version_id": class_version["class_version_id"]}
        classes = class_version["classes"]
        own = usable_specialist(cfg["specialist"], view, classes, self.outputs) \
            or usable_common(cfg["common"], view, classes, self.cfg["propose"]["synonyms"])
        settings |= share_classes(own, classes, settings["mode"]) if own else {}

        return settings, asked_for(own) if own and "specialist" not in settings else classes

    def detect(self, recording_id, class_version):
        settings, wanted = self._detect_plan(recording_id, class_version)
        frames = self.store.frames(recording_id, sampled_only=True)

        def find(used, wanted, run_id):
            with self._model(self._detectors, used) as model:
                return detect_recording(model, frames, self.read, wanted, used, run_id)

        def work(run_id):
            if "specialist" not in settings:
                return find(settings, wanted, run_id)
            return self._detect_with_both(find, settings, class_version["classes"], run_id)

        return self._stage("detect", recording_id, work, settings,
                           prompts=_prompts(wanted))

    @staticmethod
    def _detect_with_both(find, settings, classes, run_id):
        """The general model still looks for every class, so that a car is not called a van only
        because it was not asked for cars. Then the specialist's classes replace its own."""
        own = settings["specialist"]
        general, stats = find(settings, classes, run_id)
        special, _ = find({**settings, **own}, asked_for(own), run_id)
        kept = merge_rows([r for r in general if r["class_name"] not in own["classes"]], special)
        return kept, {**stats, "detections": len(kept),
                      "by_model": dict(Counter(r["model"] for r in kept))}

    def _limits(self, recording_id, detect_run_id, usual):
        """Changes to the tracker's score limits: each detector's scores mean something else."""
        cfg = for_view(self.cfg["detect"], self._view(recording_id))
        common, beside = cfg["common"], cfg["specialist"].get("beside") or {}
        used = self.store.one("runs", run_id=detect_run_id)["settings"]
        if used.get("weights") == common["weights"]:
            return common["track"]
        if "specialist" not in used:
            return {}
        own = used["specialist"]
        if own["weights"] == common["weights"]:
            return {"by_class": {name: common["track"] for name in own["classes"]}}
        if beside and used["weights"] == beside["weights"]:
            kept = {k: usual[k] for k in beside["track"]}
            return {**beside["track"], "by_class": {name: kept for name in own["classes"]}}
        return {}

    def _track_settings(self, recording_id, detect_run_id):
        usual = for_view(self.cfg["track"], self._view(recording_id))
        return {**usual, **self._limits(recording_id, detect_run_id, usual),
                "logic_version": TRACK_LOGIC}

    def track(self, recording_id, detect_run_id):
        frames = self.store.frames(recording_id, sampled_only=True)
        settings = self._track_settings(recording_id, detect_run_id)

        def work(run_id):
            found = self.store.annotations(detect_run_id)
            return track_recording(frames, found, self.read, settings, run_id)

        return self._stage("track", recording_id, work, settings, input_runs=[detect_run_id])

    def check(self, recording_id, track_run_id=None):
        """Mark every label as passed or doubtful, in records of their own.

        If the class check has run on these tracks, what it doubts is doubtful here too.
        """
        track_run = self._track_run(recording_id, track_run_id)
        detect_run_id = track_run["input_runs"][0]
        view = self.store.one("recordings", recording_id=recording_id)["view"]
        settings = {"model": "rules", **self.cfg["check"], "logic_version": CHECK_LOGIC}
        asked = self._class_check_run(track_run)

        def work(run_id):
            return check_recording(self.store.annotations(track_run["run_id"]),
                                   self.store.annotations(detect_run_id),
                                   self.store.frames(recording_id, sampled_only=True), view,
                                   settings, run_id,
                                   self.store.checks(asked["run_id"]) if asked else None)

        return self._stage("check", recording_id, work, settings, table="quality_checks",
                           input_runs=[track_run["run_id"], detect_run_id,
                                       *([asked["run_id"]] if asked else [])])

    def _class_check_run(self, track_run):
        """The newest class check of these tracks with the settings in force, if there is one.

        A review in between does not matter: the check still holds for the labels it saw.
        """
        of_tracks = [r for r in self.store.rows("runs", stage="class_check",
                                                recording_id=track_run["recording_id"])
                     if r["input_runs"][0] == track_run["run_id"]]
        wanted = key_of(**self._class_check_settings())
        found = [r for r in of_tracks if key_of(**r["settings"]) == wanted]
        if of_tracks and not found:
            log.warning("the class check of %s was made with other settings and is not used; "
                        "check-classes makes a new one", track_run["run_id"])
        return found[-1] if found else None

    def _class_check_settings(self):
        return {k: v for k, v in self.cfg["class_check"].items()
                if k not in ("in_run", "apply")} | {"logic_version": CLASS_CHECK_LOGIC}

    def class_check_run(self, recording_id):
        """The stored class check of the tracks in force, or an error. Asks no model."""
        track_run = self._track_run(recording_id)
        found = self._class_check_run(track_run)
        if not found:
            raise LookupError(f"no class check of {track_run['run_id']} was made with the current "
                              "settings; run check-classes first, or name a stored one with --run")
        return found

    def check_classes(self, recording_id, track_run_id=None):
        """Ask a vision-language model what each tracked object is. Labels stay as they are."""
        track_run = self._track_run(recording_id, track_run_id)
        detect_run = self.store.one("runs", run_id=track_run["input_runs"][0])
        classes = self.store.one("class_versions", class_version_id=detect_run["settings"][
            "class_version_id"])["classes"]
        settings = self._class_check_settings()
        view = self.store.one("recordings", recording_id=recording_id)["view"]
        labels, reviews = current_labels(self.store, track_run["run_id"])
        frames = self.store.frames(recording_id, sampled_only=True)

        def work(run_id):
            return check_classes(lambda questions: self._ask(questions, settings), labels, frames,
                                 self.read, classes, view, settings, run_id)

        return self._stage("class_check", recording_id, work, settings, table="quality_checks",
                           input_runs=[track_run["run_id"], *reviews])

    def relabel(self, recording_id, track_run_id):
        """Store copies of labels with the class that the class check suggests."""
        asked = self.check_classes(recording_id, track_run_id)
        labels, reviews = current_labels(self.store, track_run_id)
        same = self.cfg["class_check"]["duplicate_iou"]

        def work(run_id):
            return relabel_rows(labels, suggestions(asked), same, run_id)

        return self._stage("relabel", recording_id, work,
                           {"model": "suggestions", "same_iou": same},
                           input_runs=[track_run_id, asked["run_id"], *reviews])

    def cross_check(self, recording_id, track_run_id=None):
        """Compare the labels with a second detector. Recorded only; exports do not use it."""
        track_run = self._track_run(recording_id, track_run_id)
        detect_run = self.store.one("runs", run_id=track_run["input_runs"][0])
        cfg = self.cfg["cross_check"]
        settings = {k: v for k, v in cfg.items() if k != "iou"}
        settings |= {k: detect_run["settings"][k] for k in (
            "mode", "tile_size", "tile_overlap", "class_version_id")}
        classes = self.store.one("class_versions",
                                 class_version_id=settings["class_version_id"])["classes"]
        frames = self.store.frames(recording_id, sampled_only=True)

        def detect(run_id):
            with self._model(self._detectors, settings) as model:
                return detect_recording(model, frames, self.read, classes, settings, run_id)

        second = self._stage("second_detect", recording_id, detect, settings,
                             prompts=_prompts(classes))
        first = detect_run["settings"]
        independent = FAMILY.get(cfg["model"]) not in {
            FAMILY.get(m["model"]) for m in (first, first.get("specialist", first))}

        def work(run_id):
            rows, stats = compare(self.store.annotations(track_run["run_id"]),
                                  self.store.annotations(second["run_id"]), cfg["model"],
                                  cfg["iou"], run_id)
            return rows, {**stats, "independent": independent}

        return self._stage("cross_check", recording_id, work,
                           {"model": "agreement", "iou": cfg["iou"]}, table="quality_checks",
                           input_runs=[track_run["run_id"], second["run_id"]])

    def mask(self, recording_id, track_run_id=None):
        """Store a mask for every label in force. Exports do not contain masks yet."""
        settings = self.cfg["mask"]
        track_run_id = self._track_run(recording_id, track_run_id)["run_id"]
        labels, reviews = current_labels(self.store, track_run_id)
        frames = self.store.frames(recording_id, sampled_only=True)

        def work(run_id):
            with self._model(self._segmenters, settings) as model:
                return mask_recording(model, frames, self.read, labels, run_id)

        return self._stage("mask", recording_id, work, settings,
                           input_runs=[track_run_id, *reviews])

    def review_export(self, recording_id, max_frames=None, track_run_id=None):
        """Write the doubtful labels and a sample of the others as a folder for CVAT."""
        settings = {**self.cfg["review"], **({"max_frames": max_frames} if max_frames else {})}
        track_run_id = self._track_run(recording_id, track_run_id)["run_id"]
        check_run_id = self.check(recording_id, track_run_id)["run_id"]
        return export_review(self.store, self.work, self.outputs / "review", track_run_id,
                             check_run_id, settings)

    def review_import(self, folder, source):
        """Store what a person decided. Labels already stored are not changed."""
        return import_review(self.store, folder, source, self.cfg["review"])

    def _track_run(self, recording_id, run_id=None):
        """The named tracks, or those that the settings and the class list in force lead to.

        Never simply the newest: after a setting is switched back, those belong to the other one.
        """
        if run_id:
            return self.named_run("track", run_id, recording_id)
        detect_run = self.detect_run(recording_id)
        run = detect_run and self._stored("track", recording_id, self._track_settings(
            recording_id, detect_run["run_id"]), input_runs=[detect_run["run_id"]])
        if run:
            return run
        others = self.store.rows("runs", stage="track", recording_id=recording_id)
        if not others:
            raise LookupError(f"{recording_id} has no stored tracks yet; run the clip first")
        raise LookupError(
            f"no stored tracks of {recording_id} were made with the current settings and class "
            "list. Run the clip again, pass the --config it was run with, or name one with --run: "
            + "; ".join(f"{r['run_id']} ({self.found_by(r)})" for r in others))

    def detect_run(self, recording_id):
        """The stored detection of the settings and the class list in force, or None."""
        version = stored_classes(self.store, recording_id, self.class_file(recording_id))
        if not version:
            return None
        settings, wanted = self._detect_plan(recording_id, version)
        return self._stored("detect", recording_id, settings, prompts=_prompts(wanted))

    def named_run(self, stage, run_id, recording_id=None):
        """A run that the user named, or an error if it is not what the command needs."""
        found = self.store.rows("runs", run_id=run_id, stage=stage,
                                **({"recording_id": recording_id} if recording_id else {}))
        if not found:
            of = f" of {recording_id}" if recording_id else ""
            raise LookupError(f"{run_id} is not a stored {stage} run{of}; `perceptra list` shows "
                              "all runs")
        return found[-1]

    def found_by(self, track_run):
        """The detectors behind some tracks, in words."""
        used = self.store.one("runs", run_id=track_run["input_runs"][0])["settings"]
        both = [used, *([used["specialist"]] if "specialist" in used else [])]
        return " and ".join(str(m.get("weights", m["model"])) for m in both)

    def dataset_check(self, version_id):
        """The check a dataset was made with; if it was made with none, that of its tracks now."""
        origin = self.outputs / "datasets" / version_id / "provenance.json"
        runs = json.loads(origin.read_text())["runs"] if origin.is_file() else []
        made_with = [r["run_id"] for r in runs if r["stage"] == "check"]
        if made_with:
            return made_with[0]
        version = self.store.one("dataset_versions", dataset_version_id=version_id)
        return self.check(version["recording_id"], version["track_run_id"])["run_id"]

    def _stored(self, name, recording_id, settings, **more):
        return stored_run(self.store, name, recording_id, settings=settings, **_model_of(settings),
                          **more)

    def _stage(self, name, recording_id, work, settings, **more):
        log.info("%s: starting with %s", name, settings.get("weights", settings["model"]))
        run = run_stage(self.store, name, recording_id, work,
                        settings=settings, **_model_of(settings), uses_gpu=name in GPU_STAGES, **more)
        vram = f", peak GPU memory {run['peak_vram_mb']:.0f} MiB" if run["peak_vram_mb"] else ""
        log.info("%s: %s, %.1f s%s", name, "reused earlier result" if run["from_cache"]
                 else "done", run["duration_s"], vram)
        return run

    def export(self, recording_id, track_run_id=None, labels=None):
        settings = {k: v for k, v in self.cfg["export"].items() if k != "thin"}
        settings |= {"labels": labels} if labels else {}
        track_run_id = self._track_run(recording_id, track_run_id)["run_id"]
        check_run_id = self.check(recording_id, track_run_id)["run_id"] \
            if settings["labels"] == "passed" else None
        relabel_run_id = self.relabel(recording_id, track_run_id)["run_id"] \
            if self.cfg["class_check"]["apply"] else None
        thin_run_id = self.thin(recording_id, track_run_id)["run_id"] \
            if self.cfg["export"]["thin"]["use"] else None
        return export_dataset(recording_id, self.store, self.work, self.outputs / "datasets",
                              track_run_id=track_run_id, check_run_id=check_run_id,
                              relabel_run_id=relabel_run_id, thin_run_id=thin_run_id, **settings)

    def thin(self, recording_id, track_run_id=None):
        """Choose the frames that differ enough to be exported. Nothing is removed."""
        cfg = self.cfg["export"]
        settings = {k: v for k, v in cfg["thin"].items() if k != "use"}
        settings |= {"model": "thin", "val_fraction": cfg["val_fraction"],
                     "logic_version": THIN_LOGIC}
        track_run_id = self._track_run(recording_id, track_run_id)["run_id"]
        labels, reviews = current_labels(self.store, track_run_id)
        frames = self.store.frames(recording_id, sampled_only=True)

        def work(_):
            ids, stats = choose_frames(frames, labels, self.read, settings)
            return [], {**stats, "frame_ids": ids}

        return self._stage("thin", recording_id, work, settings,
                           input_runs=[track_run_id, *reviews])

    def finish(self, recording_id, track_run_id=None, labels=None):
        """Export a dataset version, draw its preview and check its files."""
        version_id = self.export(recording_id, track_run_id, labels)
        folder = self.outputs / "datasets" / version_id
        counts = Counter(a["class_name"] for a in self.store.dataset_annotations(version_id))
        return {
            "dataset_version_id": version_id, "dataset": folder,
            "preview": self.preview(recording_id, version_id),
            "labels": dict(counts.most_common()),
            "problems": validate_dataset(folder, self.store),
        }

    def preview(self, recording_id, version_id):
        version = self.store.one("dataset_versions", dataset_version_id=version_id)
        classes = self.store.one("class_versions", class_version_id=version["class_version_id"])
        name = Path(self.store.one("recordings", recording_id=recording_id)["file_name"]).stem
        path = self.outputs / "previews" / f"{name}_{version_id}.webm"
        if not path.exists():
            shown = exported_frames(self.outputs / "datasets" / version_id)
            frames = self.store.frames(recording_id, sampled_only=True)
            write_preview(path, [f for f in frames if f["frame_id"] in shown],
                          self.store.dataset_annotations(version_id), self.read,
                          [c["name"] for c in classes["classes"]])
        return path

    def run(self, path, view=None, propose_again=False):
        """Take one clip or AirSim folder all the way to a checked dataset and preview."""
        recording_id = self.ingest(path, view)
        class_version = self.propose(recording_id, propose_again)
        if not class_version["approved"]:
            log.warning("class list not approved yet: check %s", self.class_file(recording_id))
        detect_run = self.detect(recording_id, class_version)
        track_run = self.track(recording_id, detect_run["run_id"])
        if self.cfg["class_check"]["in_run"]:
            self.check_classes(recording_id, track_run["run_id"])
        quality = self.check(recording_id, track_run["run_id"])["stats"]
        return {
            "recording_id": recording_id, "class_file": self.class_file(recording_id),
            "tracks": track_run["stats"]["tracks"], "quality": quality,
            **self.finish(recording_id, track_run["run_id"]),
        }
