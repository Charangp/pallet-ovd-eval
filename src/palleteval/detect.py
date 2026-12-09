"""Run one or more detectors over a folder of images and cache every detection.

Example:
    python -m palleteval.detect --images data/images --labels data/labels.json \
        --models owlv2 grounding-dino yolo-world --prompts configs/prompts.txt --out results/preds.jsonl

Detections are saved with a very low score threshold, so thresholds can be
changed later during evaluation without running the models again.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image

from .data import Prediction, load_labels, write_predictions
from .detectors import build


def read_prompts(path: str) -> list[str]:
    lines = [l.strip() for l in Path(path).read_text().splitlines()]
    return [l for l in lines if l and not l.startswith("#")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="Folder with the images")
    ap.add_argument("--labels", required=True, help="labels.json (used for the list of images)")
    ap.add_argument("--models", nargs="+", default=["owlv2", "grounding-dino", "yolo-world"])
    ap.add_argument("--prompts", required=True, help="Text file, one prompt per line")
    ap.add_argument("--out", default="results/preds.jsonl")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    args = ap.parse_args(argv)

    dataset = load_labels(args.labels)
    prompts = read_prompts(args.prompts)
    out = Path(args.out)
    if out.exists():
        out.unlink()

    for model_name in args.models:
        det = build(model_name, device=args.device)
        t0, n = time.time(), 0
        for file in dataset.files:
            image = Image.open(Path(args.images) / file)
            preds = [Prediction(file, model_name, prompt, tuple(box), score)
                     for prompt, box, score in det.detect(image, prompts)]
            write_predictions(preds, out, append=True)
            n += 1
        dt = time.time() - t0
        print(f"{model_name}: {n} images in {dt:.1f}s ({dt / max(n, 1):.2f}s per image, all prompts)")
    print(f"Saved detections to {out}")


if __name__ == "__main__":
    main()
