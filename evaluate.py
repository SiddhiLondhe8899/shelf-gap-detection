"""Measure detect() on the 50 kept-aside photos:  python evaluate.py"""
import json
import time
from pathlib import Path

import numpy as np

from shelf import CLASSES, detect, restock

DATA = Path(__file__).resolve().parent / "data" / "shelves"


def iou(a, b):
    """Shared area divided by total area of two boxes."""
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    shared = width * height
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / total


def average_precision(found, truth, label):
    """Area under the precision-recall curve for one class, at IoU 0.5."""
    wanted = {name: [t["box"] for t in boxes if t["label"] == label] for name, boxes in truth.items()}
    total = sum(map(len, wanted.values()))
    ranked = sorted(((d["score"], name, d["box"]) for name, dets in found.items()
                     for d in dets if d["label"] == label), reverse=True)
    hits, used = [], set()
    for _, name, box in ranked:
        options = [(iou(box, t), i) for i, t in enumerate(wanted[name]) if (name, i) not in used]
        best, index = max(options, default=(0, None))
        hits.append(best >= 0.5)
        if best >= 0.5:
            used.add((name, index))
    if not hits:
        return 0.0
    correct = np.cumsum(hits)
    recall = np.r_[0, correct / total]
    precision = correct / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall) * precision))


def gaps_on_shelf(boxes, shelf):
    return sum(1 for d in boxes if d["label"] == "gap" and d.get("score", 1) >= 0.5
               and shelf["y1"] <= (d["box"][1] + d["box"][3]) / 2 < shelf["y2"])


def main(detector=detect):
    """Print the scores of any detector that returns the same format as detect()."""
    labels = json.loads((DATA / "labels.json").read_text())
    plan = json.loads((DATA / "planogram.json").read_text())
    names = list(labels)[-50:]
    start = time.time()
    found = {name: detector(DATA / "images" / name) for name in names}
    seconds = (time.time() - start) / len(names)
    truth = {name: labels[name] for name in names}
    scores = {label: average_precision(found, truth, label) for label in CLASSES}
    pairs = [(gaps_on_shelf(found[n], s), gaps_on_shelf(truth[n], s)) for n in names for s in plan[n]["shelves"]]
    subset = {n: plan[n] for n in names}
    ours = set(restock(found, subset))
    right = set(restock({n: [{**b, "score": 1} for b in truth[n]] for n in names}, subset))
    for label, score in scores.items():
        print(f"AP {label:9s} {score:.3f}")
    print(f"mAP@0.5              {np.mean(list(scores.values())):.3f}")
    print(f"gap count per shelf  {np.mean([a == b for a, b in pairs]):.1%}")
    print(f"restock lines right  {len(ours & right)}/{len(right)} (extra: {len(ours - right)})")
    print(f"seconds per photo    {seconds:.3f}")


if __name__ == "__main__":
    main()
