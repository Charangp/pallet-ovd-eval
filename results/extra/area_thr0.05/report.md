# Pallet detection report

200 images · 469 pallets (390 wrapped)

## Results

Score threshold: 0.05 · matching: pallet area found: box covers the labelled pallet and sits on it (may span several pallets) · 95% intervals (Wilson) in brackets

| Model | Prompt | Recall wrapped | Recall not wrapped | Precision (all) |
|---|---|---|---|---|
| owlv2 | ALL PROMPTS (merged) | 390/390 = 100% [99%–100%] | 72/79 = 91% | 3% |
| grounding-dino | pallet | 366/390 = 94% [91%–96%] | 64/79 = 81% | 6% |
| grounding-dino | ALL PROMPTS (merged) | 360/390 = 92% [89%–95%] | 64/79 = 81% | 7% |
| owlv2 | pallet wrapped in plastic film | 360/390 = 92% [89%–95%] | 66/79 = 84% | 3% |
| grounding-dino | pallet wrapped in plastic film | 358/390 = 92% [89%–94%] | 61/79 = 77% | 7% |
| grounding-dino | wooden pallet | 358/390 = 92% [89%–94%] | 62/79 = 78% | 6% |
| grounding-dino | stretch-wrapped load on a pallet | 349/390 = 89% [86%–92%] | 50/79 = 63% | 7% |
| grounding-dino | shrink-wrapped goods | 314/390 = 81% [76%–84%] | 53/79 = 67% | 10% |
| owlv2 | stretch-wrapped load on a pallet | 175/390 = 45% [40%–50%] | 63/79 = 80% | 7% |
| owlv2 | shrink-wrapped goods | 169/390 = 43% [39%–48%] | 14/79 = 18% | 3% |
| yolo-world | ALL PROMPTS (merged) | 16/390 = 4% [3%–7%] | 0/79 = 0% | 55% |
| owlv2 | pallet | 15/390 = 4% [2%–6%] | 5/79 = 6% | 2% |
| yolo-world | pallet wrapped in plastic film | 13/390 = 3% [2%–6%] | 0/79 = 0% | 93% |
| yolo-world | stretch-wrapped load on a pallet | 3/390 = 1% [0%–2%] | 0/79 = 0% | 20% |
| owlv2 | wooden pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | 0% |
| yolo-world | pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |
| yolo-world | wooden pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |

## Best run

**owlv2 · ALL PROMPTS (merged)** has the highest recall on wrapped pallets at this threshold.
To reach 90% recall on wrapped pallets, use a score threshold of about **0.10**.

Note: with only 390 wrapped pallets, the interval in brackets matters more than the single number.

## Plots

- `pr_curves.png`: precision vs recall, not wrapped and wrapped pallets, top 4 runs
- `failures.png`: 24 tiles, missed pallets (red, with the model's boxes in orange) and strongest false positives (orange) for the best run
