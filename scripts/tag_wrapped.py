"""Mark which ground-truth pallets are wrapped in film, one box at a time.

Usage:
    python scripts/tag_wrapped.py [--labels data/labels.json] [--images data/images]

Keys:  w = wrapped   space or n = not wrapped   o = toggle "occluded"   b = back   q = save and quit
Progress is saved after every key, so you can stop and continue later (already decided boxes are skipped).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels.json")
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--redo", action="store_true", help="Show boxes that were already decided too")
    args = ap.parse_args()

    path = Path(args.labels)
    lab = json.loads(path.read_text())
    boxes = lab["boxes"]
    for b in boxes:
        b.setdefault("tags", [])
    todo = [i for i, b in enumerate(boxes) if args.redo or not b.get("_checked")]
    print(f"{len(todo)} boxes to check")

    k = 0
    cache: dict[str, object] = {}
    while 0 <= k < len(todo):
        b = boxes[todo[k]]
        if b["file"] not in cache:
            cache = {b["file"]: cv2.imread(str(Path(args.images) / b["file"]))}
        img = cache[b["file"]]
        if img is None:
            print("Cannot read", b["file"]); k += 1; continue
        view = img.copy()
        for o in boxes:
            if o["file"] == b["file"] and o is not b:
                x1, y1, x2, y2 = map(int, o["box"]); cv2.rectangle(view, (x1, y1), (x2, y2), (160, 160, 160), 1)
        x1, y1, x2, y2 = map(int, b["box"])
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 0, 255), 3)
        scale = min(1.0, 1100 / max(view.shape[:2]))
        if scale < 1.0:
            view = cv2.resize(view, None, fx=scale, fy=scale)
        n_wrapped = sum("wrapped" in o["tags"] for o in boxes)
        title = f"{k + 1}/{len(todo)}  wrapped so far: {n_wrapped}   [w]rapped  [space] plain  [o]ccluded  [b]ack  [q]uit"
        cv2.imshow("tag", view)
        cv2.setWindowTitle("tag", title)
        key = cv2.waitKey(0) & 0xFF
        tags = set(b["tags"])
        if key == ord("q"):
            break
        if key == ord("b"):
            k = max(0, k - 1); continue
        if key == ord("o"):
            tags ^= {"occluded"}; b["tags"] = sorted(tags); path.write_text(json.dumps(lab, indent=1)); continue
        if key == ord("w"):
            tags |= {"wrapped"}; b["_checked"] = True
        elif key in (ord(" "), ord("n")):
            tags -= {"wrapped"}; b["_checked"] = True
        else:
            continue
        b["tags"] = sorted(tags)
        path.write_text(json.dumps(lab, indent=1))
        k += 1
    cv2.destroyAllWindows()
    n_w = sum("wrapped" in b["tags"] for b in boxes)
    n_c = sum(bool(b.get("_checked")) for b in boxes)
    print(f"Saved. {n_c}/{len(boxes)} boxes checked, {n_w} wrapped.")


if __name__ == "__main__":
    main()
