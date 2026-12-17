# Pallet detection report

200 images · 469 pallets (390 wrapped)

## Results

Score threshold: 0.25 · matching: pallet area found: box covers the labelled pallet and sits on it (may span several pallets) · 95% intervals (Wilson) in brackets

| Model | Prompt | Recall wrapped | Recall not wrapped | Precision (all) |
|---|---|---|---|---|
| grounding-dino | ALL PROMPTS (merged) | 226/390 = 58% [53%–63%] | 45/79 = 57% | 32% |
| grounding-dino | pallet | 222/390 = 57% [52%–62%] | 46/79 = 58% | 37% |
| grounding-dino | pallet wrapped in plastic film | 216/390 = 55% [50%–60%] | 11/79 = 14% | 28% |
| grounding-dino | stretch-wrapped load on a pallet | 209/390 = 54% [49%–58%] | 8/79 = 10% | 37% |
| owlv2 | ALL PROMPTS (merged) | 187/390 = 48% [43%–53%] | 22/79 = 28% | 27% |
| grounding-dino | wooden pallet | 173/390 = 44% [40%–49%] | 28/79 = 35% | 35% |
| grounding-dino | shrink-wrapped goods | 168/390 = 43% [38%–48%] | 8/79 = 10% | 40% |
| owlv2 | pallet wrapped in plastic film | 145/390 = 37% [33%–42%] | 6/79 = 8% | 33% |
| owlv2 | stretch-wrapped load on a pallet | 45/390 = 12% [9%–15%] | 19/79 = 24% | 30% |
| owlv2 | shrink-wrapped goods | 30/390 = 8% [5%–11%] | 0/79 = 0% | 28% |
| owlv2 | pallet | 4/390 = 1% [0%–3%] | 1/79 = 1% | 7% |
| owlv2 | wooden pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |
| yolo-world | ALL PROMPTS (merged) | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |
| yolo-world | pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |
| yolo-world | pallet wrapped in plastic film | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |
| yolo-world | stretch-wrapped load on a pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |
| yolo-world | wooden pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |

## Best run

**grounding-dino · ALL PROMPTS (merged)** has the highest recall on wrapped pallets at this threshold.
To reach 90% recall on wrapped pallets, use a score threshold of about **0.06**.

Note: with only 390 wrapped pallets, the interval in brackets matters more than the single number.

## Plots

- `pr_curves.png`: precision vs recall, not wrapped and wrapped pallets, top 4 runs
- `failures.png`: 24 tiles, missed pallets (red, with the model's boxes in orange) and strongest false positives (orange) for the best run
