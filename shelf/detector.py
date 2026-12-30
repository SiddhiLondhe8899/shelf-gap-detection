"""Part A: find the packs and the gaps with classical image processing (numpy and Pillow).

Steps: even out the light, find the shelf rows, split each row into packs and empty
stretches, name each pack by its size, then work out how many packs fit in each stretch.
"""
from __future__ import annotations

from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]
SIZES = {"Biscuits": (72, 46), "Cereal": (56, 84), "Juice": (34, 78),
         "Soap": (46, 32), "Noodles": (60, 58), "Tea": (46, 66)}  # width, height in pixels
TOP_STRIP = 6          # the first rows of every photo show only shelf board
COLOUR_TOLERANCE = 28  # how far a pixel may be from a colour and still match it
BOARD_SHARE = 0.75     # a board row is mostly board colour
MIN_SHELF_HEIGHT = 60
MIN_PACK_WIDTH = 24
TAG_MARGIN = 8         # price tags reach this far up from the board
TYPICAL_SPACING = 8


def detect(image_path: str | Path) -> list[dict]:
    """Every pack and every gap in one shelf photo, as {"label", "box", "score"} dicts."""
    pixels = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    flat = _even_out_light(pixels)
    found = []
    for y1, y2 in _find_shelves(flat):
        packs = _find_packs(flat, y1, y2)
        found += packs + _find_gaps(packs, y2, flat.shape[1])
    return found


def _even_out_light(pixels: np.ndarray) -> np.ndarray:
    """Use the top strip of board as a light meter and undo left-to-right shading."""
    strip = np.median(pixels[:TOP_STRIP], axis=0)        # one colour per column
    brightness = _smooth(strip.mean(axis=1), 9)
    gain = np.median(brightness) / np.maximum(brightness, 1)
    return pixels * gain[None, :, None]


def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    """Moving average that keeps the same length."""
    padded = np.pad(values, width // 2, mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def _matches(pixels: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """True where a pixel is close to the given colour."""
    return np.abs(pixels - colour).max(axis=-1) < COLOUR_TOLERANCE


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of every unbroken stretch of True; end is not included."""
    edges = np.flatnonzero(np.diff(np.r_[0, flags.astype(np.int8), 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _find_shelves(flat: np.ndarray) -> list[tuple[int, int]]:
    """Shelves are the tall stretches between rows of board."""
    board = np.median(flat[:TOP_STRIP].reshape(-1, 3), axis=0)
    board_rows = _matches(flat, board).mean(axis=1) > BOARD_SHARE
    return [(a, b) for a, b in _runs(~board_rows) if b - a >= MIN_SHELF_HEIGHT]


def _find_packs(flat: np.ndarray, y1: int, y2: int) -> list[dict]:
    """Anything that is not the back wall of the shelf is a pack."""
    back = np.median(flat[y1 + 3:y1 + 12].reshape(-1, 3), axis=0)  # always empty up here
    solid = ~_matches(flat[y1 + 3:y2], back)
    columns = solid[:-TAG_MARGIN].mean(axis=0) > 0.15
    packs = []
    for x1, x2 in _runs(columns):
        if x2 - x1 < MIN_PACK_WIDTH:
            continue
        rows = np.flatnonzero(solid[:, x1:x2].mean(axis=1) > 0.5)
        if rows.size:
            packs.append(_name_pack(x1, y1 + 3 + int(rows[0]), x2, y2))
    return packs


def _name_pack(x1: int, y1: int, x2: int, y2: int) -> dict:
    """Pick the product whose size is closest to the box."""
    def size_error(name: str) -> int:
        width, height = SIZES[name]
        return abs(x2 - x1 - width) + abs(y2 - y1 - height)

    label = min(SIZES, key=size_error)
    score = max(0.05, 1 - size_error(label) / 30)
    return {"label": label, "box": [x1, y1, x2, y2], "score": round(score, 3)}


def _find_gaps(packs: list[dict], y2: int, image_width: int) -> list[dict]:
    """Look at every empty stretch, including the two ends of the shelf."""
    if not packs:
        return []
    spacing = _usual_spacing(packs)
    edges = [None, *packs, None]
    gaps = []
    for left, right in zip(edges, edges[1:]):
        start = left["box"][2] if left else 0
        end = right["box"][0] if right else image_width
        neighbours = sorted({p["label"] for p in (left, right) if p})
        gaps += _fill_stretch(start, end, y2, neighbours, spacing)
    return gaps


def _usual_spacing(packs: list[dict]) -> float:
    """The normal distance between two packs standing side by side."""
    distances = [b["box"][0] - a["box"][2] for a, b in zip(packs, packs[1:])]
    close = [d for d in distances if d < MIN_PACK_WIDTH]
    return float(np.median(close)) if close else TYPICAL_SPACING


def _fill_stretch(start: int, end: int, y2: int, neighbours: list[str], spacing: float) -> list[dict]:
    """Choose the set of missing packs whose total length best explains an empty stretch.

    n missing packs take: their widths + (n + 1) spacings. Missing packs are assumed
    to be the same product as a pack next to the stretch.
    """
    length = end - start
    narrowest = min(SIZES[n][0] for n in neighbours)
    choices = [c for n in range(int(length // narrowest) + 1)
               for c in combinations_with_replacement(neighbours, n)]

    def error(choice: tuple) -> float:
        return abs(length - sum(SIZES[n][0] for n in choice) - (len(choice) + 1) * spacing)

    best = min(choices, key=error)
    if not best:
        return []
    score = round(max(0.5, 1 - error(best) / 60), 3)
    free = (length - sum(SIZES[n][0] for n in best)) / (len(best) + 1)
    gaps, x = [], float(start)
    for name in best:
        width, height = SIZES[name]
        x += free
        gaps.append({"label": "gap", "box": [round(x), y2 - height, round(x + width), y2], "score": score})
        x += width
    return gaps
