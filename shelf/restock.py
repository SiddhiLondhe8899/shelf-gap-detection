"""Part B: turn the detections into a restock list the store team can act on."""
from __future__ import annotations

MIN_SCORE = 0.5  # boxes below this are too unsure to count


def restock(detections_by_image: dict[str, list[dict]], planogram: dict[str, dict]) -> list[str]:
    """One line for every shelf section that has at least one gap.

    Lines follow planogram order: photo, then shelf from the top, then section from the left.
    A gap belongs to the shelf and section that contain the centre of its box.
    """
    lines = []
    for image_name, plan in planogram.items():
        centres = _gap_centres(detections_by_image.get(image_name, []))
        for shelf in sorted(plan["shelves"], key=lambda s: s["shelf"]):
            for section in sorted(shelf["sections"], key=lambda s: s["x1"]):
                count = _count_inside(centres, shelf, section)
                if count:
                    lines.append(_line(plan["location"], shelf["shelf"], count, section["product"]))
    return lines


def _gap_centres(detections: list[dict]) -> list[tuple[float, float]]:
    """The (x, y) centre of every gap we are sure enough about."""
    boxes = [d["box"] for d in detections if d["label"] == "gap" and d["score"] >= MIN_SCORE]
    return [((x1 + x2) / 2, (y1 + y2) / 2) for x1, y1, x2, y2 in boxes]


def _count_inside(centres: list[tuple[float, float]], shelf: dict, section: dict) -> int:
    """How many centres fall inside this section of this shelf."""
    return sum(1 for x, y in centres
               if section["x1"] <= x < section["x2"] and shelf["y1"] <= y < shelf["y2"])


def _line(location: str, shelf_number: int, count: int, product: str) -> str:
    word = "gap" if count == 1 else "gaps"
    return f"{location}, shelf {shelf_number}: {count} {word}, restock {product}"
