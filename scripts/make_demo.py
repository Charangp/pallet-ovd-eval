"""Create a small SYNTHETIC dataset and fake detections to try the pipeline without a GPU.

This is only a smoke test for the code. The numbers it produces say nothing about
real detectors. Real results come from running `palleteval.detect` on real images.

    python scripts/make_demo.py --out data/demo
    python -m palleteval.report --labels data/demo/labels.json --preds data/demo/preds.jsonl \
        --images data/demo/images --out results/demo
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw


def draw_pallet(d: ImageDraw.ImageDraw, box, wrapped: bool):
    x1, y1, x2, y2 = box
    h = y2 - y1
    d.rectangle([x1, y2 - h * 0.25, x2, y2], fill=(150, 110, 70))            # wooden pallet base
    for k in range(4):                                                        # gaps between blocks
        gx = x1 + (k + 0.5) * (x2 - x1) / 4
        d.rectangle([gx - 6, y2 - h * 0.15, gx + 6, y2], fill=(40, 40, 40))
    d.rectangle([x1 + 4, y1, x2 - 4, y2 - h * 0.25], fill=(190, 160, 120))     # load
    if wrapped:                                                               # shiny film over load and pallet
        d.rectangle([x1, y1, x2, y2], fill=(215, 220, 225))
        for k in range(6):
            yy = y1 + k * h / 6
            d.line([x1, yy, x2, yy + 8], fill=(245, 248, 250), width=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    images, boxes, preds = [], [], []
    for i in range(args.n):
        file = f"demo_{i:03d}.png"
        W, H = 640, 480
        im = Image.new("RGB", (W, H), (120, 120, 125))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 360, W, H], fill=(90, 90, 95))                        # floor
        for k in range(rng.randint(1, 3)):
            w, h = rng.randint(120, 200), rng.randint(110, 180)
            x1 = 20 + k * 210 + rng.randint(0, 10)
            y2 = rng.randint(380, 460)
            box = [x1, y2 - h, x1 + w, y2]
            wrapped = rng.random() < 0.3
            draw_pallet(d, box, wrapped)
            boxes.append({"file": file, "box": box, "tags": ["wrapped"] if wrapped else []})
            # Fake detector behaviour: plain pallets found easily, wrapped ones less often and with jitter.
            for model, base in (("model-A", 0.0), ("model-B", 0.1)):
                for prompt, wrap_bonus in (("pallet", 0.0), ("pallet wrapped in plastic film", 0.35)):
                    p_found = 0.95 if not wrapped else 0.45 + wrap_bonus - base
                    if rng.random() < p_found:
                        jit = [rng.uniform(-8, 8) for _ in range(4)]
                        score = rng.uniform(0.3, 0.9) if not wrapped else rng.uniform(0.15, 0.6)
                        preds.append({"file": file, "model": model, "prompt": prompt,
                                      "box": [b + j for b, j in zip(box, jit)], "score": round(score, 3)})
        if rng.random() < 0.4:                                                # a false positive
            x, y = rng.randint(0, 500), rng.randint(0, 250)
            preds.append({"file": file, "model": "model-A", "prompt": "pallet",
                          "box": [x, y, x + 100, y + 80], "score": round(rng.uniform(0.2, 0.5), 3)})
        im.save(out / "images" / file)
        images.append({"file": file, "width": W, "height": H})

    (out / "labels.json").write_text(json.dumps({"images": images, "boxes": boxes}, indent=1))
    with open(out / "preds.jsonl", "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    print(f"Synthetic demo: {len(images)} images, {len(boxes)} pallets -> {out}")


if __name__ == "__main__":
    main()
