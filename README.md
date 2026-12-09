# pallet-ovd-eval

**Do open-vocabulary detectors find every pallet, including the ones wrapped in stretch film?**

Wrapped pallets are hard for classical detection: the film hides the wooden structure, reflects light and makes the
load look like one shiny block. This project answers the question quickly and honestly for any folder of images:

- runs **Grounding DINO**, **OWLv2** and **YOLO-World** with several text prompts,
- caches every detection, so thresholds can change without re-running models,
- reports **recall separately for wrapped and plain pallets**, with 95% confidence intervals,
- plots precision vs recall, builds a **gallery of misses and false positives**, and
- measures **speed** on the hardware you care about (laptop GPU, Jetson, CPU).

Small test sets give noisy numbers. With 30 wrapped pallets, finding 26 means the true recall is somewhere between
about 70% and 95%. The report always shows that interval next to the number.

## Results (in progress)

> To be filled in after running on real images. See "How to run" below.

| Model | Best prompt | Recall wrapped | Recall plain | Precision | ms / image (GPU) |
|---|---|---|---|---|---|
| Grounding DINO (tiny) | | | | | |
| OWLv2 (base) | | | | | |
| YOLO-World (v2-s) | | | | | |
| Best model, prompts merged | | | | | |

**What I learned:** _(fill in: where each model fails, which prompts helped, what to try next)_

## Run it on a Mac with Apple Silicon (M1–M4)

```bash
git clone https://github.com/Charangp/pallet-ovd-eval && cd pallet-ovd-eval
bash scripts/setup_mac.sh                 # venv, PyTorch with Apple GPU support, this package, tests
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1      # use the CPU for the few operations the Mac GPU does not support
python scripts/check_models.py            # downloads the 3 models once and runs each on a test image
```

All three detectors use the Mac GPU (`mps`) automatically. If one of them stops with an MPS error even with the
fallback turned on, run that model on the CPU with `--device cpu`; it is slower but gives the same results.

## How to run

```bash
git clone https://github.com/Charangp/pallet-ovd-eval
cd pallet-ovd-eval
pip install -e ".[models,dev]"
```

### 1. Label the ground truth (about 30 minutes for 200 images)

Draw a box around every pallet, for example in Label Studio, and give wrapped pallets their own category
(e.g. `pallet_wrapped`). Export as COCO and convert:

```python
import json
from palleteval.data import coco_to_labels
json.dump(coco_to_labels("export/result.json", ["pallet_wrapped"]), open("data/labels.json", "w"), indent=1)
```

Decide one rule before labelling: does the box cover the **whole wrapped load** or **only the pallet**?
Detectors disagree on this, and so will your numbers if the rule is not fixed.

### 2. Run the detectors (all prompts in `configs/prompts.txt`)

```bash
python -m palleteval.detect --images data/images --labels data/labels.json \
    --models owlv2 grounding-dino yolo-world --prompts configs/prompts.txt --out results/preds.jsonl
```

### 3. Build the report

```bash
python -m palleteval.report --labels data/labels.json --preds results/preds.jsonl \
    --images data/images --out results --score-thr 0.25 --target-recall 0.9
```

This writes `results/report.md` (table and suggested threshold), `results/pr_curves.png` and `results/failures.png`.

### 4. Check speed on the robot's computer

```bash
python -m palleteval.benchmark --model yolo-world --images data/images --n 30
```

### Try it without a GPU

A synthetic demo checks that the pipeline works end to end. **Its numbers mean nothing about real detectors.**

```bash
python scripts/make_demo.py --out data/demo
python -m palleteval.report --labels data/demo/labels.json --preds data/demo/preds.jsonl \
    --images data/demo/images --out results/demo
```

## How it works

| File | What it does |
|---|---|
| `src/palleteval/detectors.py` | One interface for the three detectors (`detect(image, prompts)`) |
| `src/palleteval/detect.py` | Runs detectors over all images and caches detections as JSON Lines |
| `src/palleteval/metrics.py` | IoU matching, recall per subset, precision, PR curves, Wilson intervals |
| `src/palleteval/report.py` | Results table, PR plot, failure gallery, suggested threshold |
| `src/palleteval/benchmark.py` | Median and p90 time per image |
| `tests/` | Unit tests for matching and metrics (`pytest`) |

Design choices:

- **Recall on wrapped pallets is the main number.** A missed pallet is worse for a robot than a box it has to check twice.
- **Each prompt is scored on its own**, and all prompts of a model are also merged with NMS, to see whether combining helps.
- **Matching is greedy per image** at IoU 0.5, highest score first, each pallet matched once.
- **Extra tags** (`occluded`, `stacked`, …) in the labels automatically become extra subsets in the report.

## Next steps

- Collect more wrapped pallets from the real station (different light, camera height, film type).
- Try SAM on the wrapped load and look for the pallet at its bottom edge.
- If recall stays below target, fine-tune the best model on a few hundred labelled images.

## License

MIT
