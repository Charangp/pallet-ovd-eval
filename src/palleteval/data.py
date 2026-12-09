"""Ground-truth labels and cached predictions.

Label file format (labels.json):

    {
      "images": [{"file": "img_001.jpg", "width": 1280, "height": 720}],
      "boxes":  [{"file": "img_001.jpg", "box": [x1, y1, x2, y2], "tags": ["wrapped"]}]
    }

Boxes are in pixels, (x1, y1) top-left and (x2, y2) bottom-right. A box without the
"wrapped" tag counts as a plain pallet. Other tags (e.g. "occluded", "stacked") are
allowed and can be evaluated as extra subsets.

Predictions are stored as JSON Lines, one detection per line:

    {"file": "img_001.jpg", "model": "owlv2", "prompt": "pallet", "box": [...], "score": 0.42}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass
class GTBox:
    file: str
    box: tuple[float, float, float, float]
    tags: frozenset[str] = field(default_factory=frozenset)

    @property
    def subset(self) -> str:
        return "wrapped" if "wrapped" in self.tags else "plain"


@dataclass
class Prediction:
    file: str
    model: str
    prompt: str
    box: tuple[float, float, float, float]
    score: float


@dataclass
class Dataset:
    images: list[dict]
    boxes: list[GTBox]

    @property
    def files(self) -> list[str]:
        return [im["file"] for im in self.images]

    def boxes_for(self, file: str) -> list[GTBox]:
        return [b for b in self.boxes if b.file == file]

    def image_has_tag(self, file: str, tag: str) -> bool:
        return any(tag in b.tags for b in self.boxes_for(file))


def load_labels(path: str | Path) -> Dataset:
    raw = json.loads(Path(path).read_text())
    boxes = [
        GTBox(file=b["file"], box=tuple(float(v) for v in b["box"]), tags=frozenset(b.get("tags", [])))
        for b in raw["boxes"]
    ]
    known = {im["file"] for im in raw["images"]}
    missing = {b.file for b in boxes} - known
    if missing:
        raise ValueError(f"Boxes refer to images not listed in 'images': {sorted(missing)[:5]}")
    for b in boxes:
        x1, y1, x2, y2 = b.box
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid box {b.box} in {b.file}: expected [x1, y1, x2, y2] with x2>x1, y2>y1")
    return Dataset(images=raw["images"], boxes=boxes)


def coco_to_labels(coco_path: str | Path, wrapped_categories: Iterable[str]) -> dict:
    """Convert a COCO export (e.g. from Label Studio or CVAT) to this project's label format.

    Every annotation becomes a pallet box. Annotations whose category name is in
    ``wrapped_categories`` get the "wrapped" tag.
    """
    coco = json.loads(Path(coco_path).read_text())
    wrapped = set(wrapped_categories)
    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    img_by_id = {im["id"]: im for im in coco["images"]}
    images = [
        {"file": Path(im["file_name"]).name, "width": im.get("width"), "height": im.get("height")}
        for im in coco["images"]
    ]
    boxes = []
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        name = cat_name[ann["category_id"]]
        boxes.append(
            {
                "file": Path(img_by_id[ann["image_id"]]["file_name"]).name,
                "box": [x, y, x + w, y + h],
                "tags": ["wrapped"] if name in wrapped else [],
            }
        )
    return {"images": images, "boxes": boxes}


def write_predictions(preds: Iterable[Prediction], path: str | Path, append: bool = False) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w") as f:
        for p in preds:
            f.write(
                json.dumps(
                    {"file": p.file, "model": p.model, "prompt": p.prompt, "box": [round(v, 2) for v in p.box], "score": round(p.score, 5)}
                )
                + "\n"
            )


def load_predictions(path: str | Path) -> list[Prediction]:
    preds = []
    with open(path) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                preds.append(Prediction(d["file"], d["model"], d["prompt"], tuple(d["box"]), float(d["score"])))
    return preds
