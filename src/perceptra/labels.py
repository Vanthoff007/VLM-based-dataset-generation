"""The labels of a recording as they stand now: the tracked ones with every review applied."""

REVIEW = "review_"  # start of the annotation kinds that record what a person decided


def is_reviewed(annotation):
    return annotation["kind"].startswith(REVIEW)


def active_reviews(store, track_run_id):
    """Review runs of these tracks, oldest first. A task that was imported again counts once."""
    newest = {}
    for run in store.rows("runs", stage="review"):
        if run["input_runs"][0] == track_run_id:
            newest.pop(run["settings"]["export_id"], None)
            newest[run["settings"]["export_id"]] = run
    return list(newest.values())


def current_labels(store, track_run_id):
    """Labels in force, and the review runs that shaped them. Stored rows stay as they are."""
    current = {a["annotation_id"]: a for a in store.annotations(track_run_id)}
    place = {key: key for key in current}  # label id -> the entry it stands in for
    reviews = active_reviews(store, track_run_id)
    for run in reviews:
        for a in store.annotations(run["run_id"]):
            key = place.get(a["parent_id"], a["annotation_id"])
            place[a["annotation_id"]] = key
            current[key] = None if a["kind"] == REVIEW + "rejected" else a
    return [a for a in current.values() if a], [run["run_id"] for run in reviews]
