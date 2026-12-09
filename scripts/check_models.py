"""Quick check that each detector loads and runs on this machine (Mac GPU, CUDA or CPU).

    export PYTORCH_ENABLE_MPS_FALLBACK=1   # lets PyTorch use the CPU for the few ops the Mac GPU lacks
    python scripts/check_models.py [--image some_image.jpg]

The first run downloads the model weights (roughly 0.5-1 GB in total) into the Hugging Face / Ultralytics cache.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from palleteval.detectors import REGISTRY, build  # noqa: E402


def test_image() -> Image.Image:
    im = Image.new("RGB", (640, 480), (120, 120, 125))
    d = ImageDraw.Draw(im)
    d.rectangle([150, 300, 450, 380], fill=(150, 110, 70))
    for k in range(4):
        x = 150 + (k + 0.5) * 75
        d.rectangle([x - 8, 340, x + 8, 380], fill=(40, 40, 40))
    d.rectangle([160, 150, 440, 300], fill=(190, 160, 120))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="Optional real image to test on")
    ap.add_argument("--models", nargs="+", default=list(REGISTRY))
    args = ap.parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "1":
        print("Tip: export PYTORCH_ENABLE_MPS_FALLBACK=1 first, otherwise some models may stop with an 'MPS' error.\n")
    image = Image.open(args.image).convert("RGB") if args.image else test_image()
    ok = True
    for name in args.models:
        try:
            t0 = time.time()
            det = build(name)
            t1 = time.time()
            dets = det.detect(image, ["pallet", "pallet wrapped in plastic film"])
            t2 = time.time()
            dev = getattr(det, "device", "?")
            best = max((d[2] for d in dets), default=0.0)
            print(f"OK   {name:15s} device={dev}  load {t1 - t0:5.1f}s  first image {t2 - t1:5.2f}s  "
                  f"{len(dets)} boxes, best score {best:.2f}")
        except Exception as e:  # keep going so one broken model does not hide the others
            ok = False
            print(f"FAIL {name:15s} {type(e).__name__}: {e}")
            traceback.print_exc(limit=1)
            print(f"     Try:  python scripts/check_models.py --models {name}   with --device cpu in detect.py runs\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
