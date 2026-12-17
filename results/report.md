# Pallet detection report

200 images · 469 pallets (390 wrapped)

## Results

Score threshold: 0.25 · matching: single pallet found: box covers the labelled pallet, sits on it, at most 1.6x its width · 95% intervals (Wilson) in brackets

| Model | Prompt | Recall wrapped | Recall not wrapped | Precision (all) |
|---|---|---|---|---|
| grounding-dino | pallet | 111/390 = 28% [24%–33%] | 45/79 = 57% | 22% |
| grounding-dino | ALL PROMPTS (merged) | 106/390 = 27% [23%–32%] | 44/79 = 56% | 17% |
| grounding-dino | pallet wrapped in plastic film | 99/390 = 25% [21%–30%] | 11/79 = 14% | 14% |
| grounding-dino | wooden pallet | 94/390 = 24% [20%–29%] | 28/79 = 35% | 21% |
| owlv2 | ALL PROMPTS (merged) | 89/390 = 23% [19%–27%] | 22/79 = 28% | 14% |
| grounding-dino | stretch-wrapped load on a pallet | 88/390 = 23% [19%–27%] | 8/79 = 10% | 16% |
| grounding-dino | shrink-wrapped goods | 80/390 = 21% [17%–25%] | 8/79 = 10% | 20% |
| owlv2 | pallet wrapped in plastic film | 75/390 = 19% [16%–23%] | 6/79 = 8% | 17% |
| owlv2 | stretch-wrapped load on a pallet | 24/390 = 6% [4%–9%] | 19/79 = 24% | 20% |
| owlv2 | shrink-wrapped goods | 5/390 = 1% [1%–3%] | 0/79 = 0% | 5% |
| owlv2 | pallet | 2/390 = 1% [0%–2%] | 1/79 = 1% | 4% |
| owlv2 | wooden pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |
| yolo-world | ALL PROMPTS (merged) | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |
| yolo-world | pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |
| yolo-world | pallet wrapped in plastic film | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |
| yolo-world | stretch-wrapped load on a pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |
| yolo-world | wooden pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |

## Best run

**grounding-dino · pallet** has the highest recall on wrapped pallets at this threshold.
No threshold reaches 90% recall on wrapped pallets.

Note: with only 390 wrapped pallets, the interval in brackets matters more than the single number.

## Plots

- `pr_curves.png`: precision vs recall, not wrapped and wrapped pallets, top 4 runs
- `failures.png`: 24 tiles, missed pallets (red, with the model's boxes in orange) and strongest false positives (orange) for the best run
