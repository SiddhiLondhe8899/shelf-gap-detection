"""Run the detector on a few photos, print the restock list and show one result:  python demo.py"""
import json

from PIL import Image, ImageDraw

from evaluate import DATA
from shelf import detect, restock


def draw(image_path, detections):
    """The photo with red boxes on gaps and green boxes on packs."""
    image = Image.open(image_path).convert("RGB")
    pen = ImageDraw.Draw(image)
    for found in detections:
        colour = "red" if found["label"] == "gap" else "lime"
        pen.rectangle(found["box"], outline=colour, width=2)
        pen.text((found["box"][0] + 3, found["box"][1] + 3), found["label"], fill=colour)
    return image


def main():
    plan = json.loads((DATA / "planogram.json").read_text())
    names = list(plan)[-3:]  # three of the kept-aside photos
    found = {name: detect(DATA / "images" / name) for name in names}
    print("\n".join(restock(found, {name: plan[name] for name in names})))
    picture = draw(DATA / "images" / names[0], found[names[0]])
    picture.save(DATA / "demo.png")
    picture.show()


if __name__ == "__main__":
    main()
