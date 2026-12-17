# pallet-ovd-eval

**Do open-vocabulary detectors find every pallet, including the ones wrapped in stretch film?**

Wrapped pallets are hard for classical detection: the film hides the wooden structure, reflects light and makes the
load look like one shiny block. This project answers the question quickly and honestly for any folder of images:

- runs **Grounding DINO**, **OWLv2** and **YOLO-World** with several text prompts,
- caches every detection, so thresholds can change without re-running models,
- reports **recall separately for wrapped and plain pallets**, with 95% confidence intervals,
- plots precision vs recall, builds a **gallery of misses and false positives**, and
- measures **speed** on the hardware you care about (laptop GPU, robot computer, CPU).

Small test sets give noisy numbers. With 30 wrapped pallets, finding 26 means the true recall is somewhere between
about 70% and 95%. The report always shows that interval next to the number.

## Results

**Data:** 200 warehouse images (test and validation split) from the public
[Pallet_improved_dataset](https://universe.roboflow.com/pallet-project/pallet_improved_dataset) on Roboflow Universe
(CC BY 4.0), 469 labelled pallets. I tagged every pallet myself as **wrapped** (390: the load is covered in stretch or
shrink film) or **not wrapped** (79). In this warehouse every load is wrapped, so the not-wrapped pallets are almost
all empty pallets or stacks of empty pallets. Models ran zero-shot on a Mac (Apple GPU), five prompts each.

**Two things about the labels decided how to score.** The dataset marks only the thin pallet strip under the load
(median 17 px high), while detectors box the whole load. Standard IoU 0.5 would call a correct box around the load
a miss, so a pallet counts as found when a box covers the labelled pallet and its bottom edge sits on it. I report two
levels: **single pallet** (the box is at most 1.6x the pallet's width, so it could guide a robot to that pallet) and
**pallet area** (one box may span several neighbouring pallets).

| Model, best prompt (score >= 0.25) | Single pallet: wrapped | Single pallet: not wrapped | Pallet area: wrapped | Precision (single / area) | ms per image |
|---|---|---|---|---|---|
| Grounding DINO tiny, "pallet" | **28%** [24-33%] | 57% [46-67%] | 57% [52-62%] | 22% / 37% | 1155 |
| OWLv2 base, all prompts merged | 23% [19-27%] | 28% | 48% [43-53%] | 14% / 27% | 599 |
| YOLO-World v2-s, any prompt | 0% | 0% | 0% | - | **18** |

95% Wilson intervals in brackets. Full tables: `results/report.md` (single pallet) and `results/extra/` (pallet area,
and both at score 0.05). Speed: median per image with two prompts, Apple GPU.

![Misses and false positives of the best run](results/failures.png)

**What I learned**

- **Zero-shot detection finds the pallet area, not the single pallet.** For the best run, 294 of the 469 pallets were
  covered by a box that sits on them but is a median 2.8x wider: the model draws one box over a whole stack or row
  (red = labelled pallet, orange = model boxes in the gallery). Only 25 pallets had no box at all. For a robot that has
  to drive its forks into one pallet, that is the failure that matters.
- **Wrapped pallets are about half as likely to be found as unwrapped ones** (28% vs 57% for Grounding DINO). The load
  hides the pallet and the film makes neighbouring loads look like one block. Here the unwrapped pallets are mostly
  empty, so part of this gap is "load vs no load", not only the film.
- **Lowering the threshold is not the fix.** At score 0.05 Grounding DINO finds 63% of wrapped pallets, but only 4% of
  its boxes are right. No setting reached the 90% recall target.
- **Prompts matter a lot, and differently per model.** OWLv2 finds almost nothing with "pallet" (1%) but 19% with
  "pallet wrapped in plastic film"; Grounding DINO does best with plain "pallet".
- **The fast model fails zero-shot.** YOLO-World runs at 18 ms per image (60x faster than Grounding DINO) but never
  scored a pallet above 0.15, so nothing passes a normal threshold.
- **The precision numbers are too low, because the labels are incomplete.** Many of the strongest "false positives" are
  real wrapped pallets in the foreground that the dataset never labelled. A real evaluation needs complete labels first.
  Some false positives are real: the yellow pallet-wrapping machine is detected as a pallet.

**What I would do next**

1. Label complete images from the real station, with one box per pallet *and* a box per load.
2. Use Grounding DINO as a pre-labeller to speed that up, then fine-tune the fast model (YOLO-World or a small YOLO) on a
   few hundred images; that is the only route here to both per-pallet accuracy and real-time speed.
3. Look for the pallet at the bottom edge of the detected load (e.g. with SAM), since the area is already found reliably.

**Limits:** one public dataset from one warehouse; images were resized and stretched to 640x640 by the dataset; I tagged
wrapped vs not wrapped in one pass on my own; speed was measured on a laptop GPU, not on a robot computer.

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

### 1. Get labelled images

**Public dataset (what I used):** download a Roboflow Universe dataset in COCO format, unzip it, then import it
and tag each pallet by keyboard (`w` = wrapped, `space` = not, `o` = occluded, `b` = back, `q` = save and quit):

```bash
python scripts/import_roboflow.py ~/Downloads/<unzipped-folder> --max 200
python scripts/tag_wrapped.py
```

**Your own images:** draw a box around every pallet (e.g. in Label Studio), give wrapped pallets their own category
(e.g. `pallet_wrapped`), export as COCO and convert with `palleteval.data.coco_to_labels`.

Decide one rule before labelling: does the box cover the **whole load** or **only the pallet**? The detectors box the
whole load, so if your labels mark only the pallet, score with `--match base` (see below).

### Everything at once

```bash
MATCH=base PLAIN_NAME="not wrapped" bash scripts/run_all.sh   # the settings I used
```

### 2. Run the detectors (all prompts in `configs/prompts.txt`)

```bash
python -m palleteval.detect --images data/images --labels data/labels.json \
    --models owlv2 grounding-dino yolo-world --prompts configs/prompts.txt --out results/preds.jsonl
```

### 3. Build the report

```bash
python -m palleteval.report --labels data/labels.json --preds results/preds.jsonl \
    --images data/images --out results --score-thr 0.25 --target-recall 0.9 --match base
```

`--match`: `iou` (labels and detections box the same thing), `base` (labels mark only the pallet under the load; one
box per pallet) or `area` (same, but one box may cover several pallets). Reports only read the cached detections, so
changing the threshold or matching takes seconds.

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
| `src/palleteval/metrics.py` | Matching (IoU, single pallet, pallet area), recall per subset, precision, PR curves, Wilson intervals |
| `src/palleteval/report.py` | Results table, PR plot, failure gallery (misses with the model's boxes), suggested threshold |
| `src/palleteval/benchmark.py` | Median and p90 time per image |
| `scripts/import_roboflow.py`, `scripts/tag_wrapped.py` | Import a public COCO dataset; tag wrapped pallets by keyboard |
| `tests/` | Unit tests for matching and metrics (`pytest`) |

Design choices:

- **Recall on wrapped pallets is the main number.** A missed pallet is worse for a robot than a box it has to check twice.
- **Each prompt is scored on its own**, and all prompts of a model are also merged with NMS, to see whether combining helps.
- **Matching is greedy per image**, highest score first, each pallet matched once; the matching rule is chosen to fit
  how the labels were drawn (see `--match`), because the wrong rule turns correct detections into misses.
- **Extra tags** (`occluded`, `stacked`, …) in the labels automatically become extra subsets in the report.

## License

Code: MIT. The example images in `results/failures.png` come from the Pallet_improved_dataset
(Roboflow Universe, CC BY 4.0).
