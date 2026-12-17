"""Turn a public COCO export (e.g. a Roboflow Universe pallet dataset) into data/images + data/labels.json.

Usage:
    python scripts/import_roboflow.py ~/Downloads/pallet-dataset.coco --max 200

The export folder usually holds train/ valid/ test/ subfolders, each with _annotations.coco.json.
Test and valid images are taken first (the dataset's own models never trained on them).
Only annotations whose category name contains "pallet" are kept (use --all-categories to keep all).
Nothing is tagged "wrapped" here: run scripts/tag_wrapped.py afterwards.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export", help="Folder of the unzipped COCO export")
    ap.add_argument("--out", default="data")
    ap.add_argument("--max", type=int, default=200, help="Maximum number of images")
    ap.add_argument("--all-categories", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    export = Path(args.export).expanduser()
    files = sorted(export.rglob("*.json"), key=lambda p: {"test": 0, "valid": 1}.get(p.parent.name, 2))
    if not files:
        raise SystemExit(f"No COCO .json found under {export}")

    out_img = Path(args.out) / "images"
    out_img.mkdir(parents=True, exist_ok=True)
    images, boxes, seen = [], [], set()
    rng = random.Random(args.seed)
    for ann_file in files:
        coco = json.loads(ann_file.read_text())
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        keep = {cid for cid, n in cats.items() if args.all_categories or "pallet" in n.lower()}
        by_img: dict[int, list] = {}
        for a in coco["annotations"]:
            if a["category_id"] in keep:
                by_img.setdefault(a["image_id"], []).append(a)
        imgs = [im for im in coco["images"] if im["id"] in by_img]
        rng.shuffle(imgs)
        for im in imgs:
            if len(images) >= args.max:
                break
            src = ann_file.parent / im["file_name"]
            name = f"{ann_file.parent.name}_{Path(im['file_name']).name}"
            if name in seen or not src.exists():
                continue
            seen.add(name)
            shutil.copy2(src, out_img / name)
            images.append({"file": name, "width": im.get("width"), "height": im.get("height")})
            for a in by_img[im["id"]]:
                x, y, w, h = a["bbox"]
                if w > 1 and h > 1:
                    boxes.append({"file": name, "box": [x, y, x + w, y + h], "tags": []})

    labels = Path(args.out) / "labels.json"
    labels.write_text(json.dumps({"images": images, "boxes": boxes}, indent=1))
    print(f"{len(images)} images, {len(boxes)} pallet boxes -> {labels}")
    print("Next: python scripts/tag_wrapped.py   (mark the wrapped pallets)")


if __name__ == "__main__":
    main()
