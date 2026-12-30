"""detect() on tiny drawn shelves where we know the right answer."""
from PIL import Image, ImageDraw

from shelf import detect

BOARD, BACK, TEA = (150, 111, 72), (228, 224, 214), (60, 90, 160)


def draw_shelf(path, pack_lefts, shade_left_half=False):
    """One shelf with 46x66 Tea packs standing at the given x positions."""
    image = Image.new("RGB", (640, 480), BOARD)
    pen = ImageDraw.Draw(image)
    pen.rectangle([0, 20, 639, 119], fill=BACK)
    for x in pack_lefts:
        pen.rectangle([x, 54, x + 45, 119], fill=TEA)
    if shade_left_half:
        image.paste(image.crop((0, 0, 320, 480)).point(lambda v: int(v * 0.6)), (0, 0))
    image.save(path)
    return path


def labels(detections):
    return sorted(d["label"] for d in detections)


FULL_SHELF = [11 + 57 * i for i in range(11)]  # 11 packs spread evenly across the shelf
TWO_MISSING = [x for i, x in enumerate(FULL_SHELF) if i not in (4, 5)]


def test_full_shelf_has_no_gaps(tmp_path):
    assert labels(detect(draw_shelf(tmp_path / "a.png", FULL_SHELF))) == ["Tea"] * 11


def test_two_missing_packs_side_by_side_are_two_gaps(tmp_path):
    found = detect(draw_shelf(tmp_path / "b.png", TWO_MISSING))
    assert labels(found) == ["Tea"] * 9 + ["gap"] * 2


def test_shadow_on_one_side_does_not_change_the_answer(tmp_path):
    found = detect(draw_shelf(tmp_path / "c.png", TWO_MISSING, shade_left_half=True))
    assert labels(found) == ["Tea"] * 9 + ["gap"] * 2
