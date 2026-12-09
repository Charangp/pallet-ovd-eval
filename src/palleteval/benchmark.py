"""Measure detector speed on your hardware (laptop GPU, Jetson, CPU).

    python -m palleteval.benchmark --model yolo-world --images data/images --n 30
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from PIL import Image

from .detectors import build


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--prompts", nargs="+", default=["pallet", "pallet wrapped in plastic film"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[: args.n]
    if not files:
        raise SystemExit("No images found")
    det = build(args.model, device=args.device)
    images = [Image.open(f).convert("RGB") for f in files]
    for im in images[: args.warmup]:
        det.detect(im, args.prompts)
    times = []
    for im in images:
        t0 = time.perf_counter()
        det.detect(im, args.prompts)
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    p90 = sorted(times)[int(0.9 * (len(times) - 1))]
    print(f"{args.model}: median {med * 1000:.0f} ms, p90 {p90 * 1000:.0f} ms per image "
          f"({len(args.prompts)} prompts, {len(times)} images) -> about {1 / med:.1f} images/s")


if __name__ == "__main__":
    main()
