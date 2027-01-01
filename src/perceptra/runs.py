"""Run one stage: reuse an identical earlier run, or do the work and record it."""

import hashlib
import json
import time

from perceptra.store import new_id


def key_of(**parts):
    text = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _cuda():
    import torch

    return torch.cuda if torch.cuda.is_available() else None


def identity_of(stage, recording_id, *, model, settings, revision=None, prompts=None,
                input_runs=()):
    """Everything that decides a stage's result. The same identity means the same run."""
    return {"stage": stage, "recording_id": recording_id, "model": model, "revision": revision,
            "settings": settings, "prompts": prompts, "input_runs": list(input_runs)}


def stored_run(store, stage, recording_id, **parts):
    """The stored run with exactly these settings and inputs, or None. Runs nothing."""
    return store.cached_run(key_of(**identity_of(stage, recording_id, **parts)))


def run_stage(store, stage, recording_id, work, *, model, settings, revision=None,
              prompts=None, input_runs=(), uses_gpu=False,
              table="annotations"):
    """Return the run row. `work(run_id)` gives (rows for `table`, stats) and runs only if needed."""
    identity = identity_of(stage, recording_id, model=model, settings=settings,
                           revision=revision, prompts=prompts, input_runs=input_runs)
    cache_key = key_of(**identity)
    earlier = store.cached_run(cache_key)
    if earlier:
        return {**earlier, "from_cache": True}

    cuda = _cuda() if uses_gpu else None
    if cuda:
        cuda.empty_cache()
        cuda.reset_peak_memory_stats()
    run_id, started = new_id("run"), time.perf_counter()
    rows, stats = work(run_id)
    row = {
        "run_id": run_id, "cache_key": cache_key, **identity, "stats": stats,
        "duration_s": time.perf_counter() - started,
        "peak_vram_mb": cuda.max_memory_reserved() / 2**20 if cuda else None,
    }
    if cuda:
        cuda.empty_cache()
    store.append(table, rows)
    store.append("runs", [row])  # last, because this makes the results visible
    return {**row, "from_cache": False}
