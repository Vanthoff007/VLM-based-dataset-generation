"""Overlapping tiles for small objects, and merging of what the tiles found."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    label: str
    cut: bool = False  # touches an inner tile edge, so the object may continue outside
    pass_name: str = "full"

    @property
    def area(self):
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


def _starts(length, size, overlap):
    if length <= size:
        return [0]
    step = max(1, int(size * (1 - overlap)))
    return [*range(0, length - size, step), length - size]


def make_tiles(width, height, size, overlap):
    """Tiles as (x1, y1, x2, y2). Tiles at the far edges move inwards to keep their size."""
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be at least 0 and below 1")
    return [
        (x, y, min(x + size, width), min(y + size, height))
        for y in _starts(height, size, overlap)
        for x in _starts(width, size, overlap)
    ]


def to_frame(box, tile, width, height, margin=2.0):
    """Move a box from tile to frame coordinates and note whether the tile cut it."""
    tx1, ty1, tx2, ty2 = tile
    x1, y1, x2, y2 = box.x1 + tx1, box.y1 + ty1, box.x2 + tx1, box.y2 + ty1
    cut = (
        (tx1 > 0 and x1 <= tx1 + margin)
        or (ty1 > 0 and y1 <= ty1 + margin)
        or (tx2 < width and x2 >= tx2 - margin)
        or (ty2 < height and y2 >= ty2 - margin)
    )
    return replace(box, x1=x1, y1=y1, x2=x2, y2=y2, cut=cut, pass_name="tile")


def intersection(a, b):
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    return max(0.0, w) * max(0.0, h)


def iou(a, b):
    inter = intersection(a, b)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def merge_boxes(boxes, iou_same=0.5, iou_any=0.8, cut_inside=0.6):
    """Keep one box per object.

    Whole boxes are considered before cut ones, then by score. A box is dropped if it
    repeats a kept box of the same class, nearly equals a kept box of another class, or
    is a cut fragment lying mostly inside a kept box of the same class.
    """
    kept = []
    for box in sorted(boxes, key=lambda b: (b.cut, -b.score)):
        for other in kept:
            overlap = iou(box, other)
            same = box.label == other.label
            if overlap >= iou_any or (same and overlap >= iou_same):
                break
            if same and box.cut and box.area and intersection(box, other) / box.area >= cut_inside:
                break
        else:
            kept.append(box)
    return kept
