# Pallet detection report

200 images · 469 pallets (390 wrapped)

## Results

Score threshold: 0.05 · matching: single pallet found: box covers the labelled pallet, sits on it, at most 1.6x its width · 95% intervals (Wilson) in brackets

| Model | Prompt | Recall wrapped | Recall not wrapped | Precision (all) |
|---|---|---|---|---|
| owlv2 | ALL PROMPTS (merged) | 304/390 = 78% [74%–82%] | 72/79 = 91% | 2% |
| owlv2 | pallet wrapped in plastic film | 286/390 = 73% [69%–77%] | 65/79 = 82% | 2% |
| grounding-dino | pallet | 247/390 = 63% [58%–68%] | 61/79 = 77% | 4% |
| grounding-dino | wooden pallet | 238/390 = 61% [56%–66%] | 60/79 = 76% | 4% |
| grounding-dino | pallet wrapped in plastic film | 228/390 = 58% [54%–63%] | 58/79 = 73% | 5% |
| grounding-dino | ALL PROMPTS (merged) | 223/390 = 57% [52%–62%] | 62/79 = 78% | 4% |
| grounding-dino | stretch-wrapped load on a pallet | 215/390 = 55% [50%–60%] | 50/79 = 63% | 5% |
| grounding-dino | shrink-wrapped goods | 171/390 = 44% [39%–49%] | 52/79 = 66% | 6% |
| owlv2 | shrink-wrapped goods | 75/390 = 19% [16%–23%] | 3/79 = 4% | 1% |
| owlv2 | stretch-wrapped load on a pallet | 59/390 = 15% [12%–19%] | 58/79 = 73% | 3% |
| yolo-world | ALL PROMPTS (merged) | 16/390 = 4% [3%–7%] | 0/79 = 0% | 55% |
| yolo-world | pallet wrapped in plastic film | 13/390 = 3% [2%–6%] | 0/79 = 0% | 93% |
| owlv2 | pallet | 5/390 = 1% [1%–3%] | 5/79 = 6% | 1% |
| yolo-world | stretch-wrapped load on a pallet | 3/390 = 1% [0%–2%] | 0/79 = 0% | 20% |
| owlv2 | wooden pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | 0% |
| yolo-world | pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |
| yolo-world | wooden pallet | 0/390 = 0% [0%–1%] | 0/79 = 0% | – |

## Best run

**owlv2 · ALL PROMPTS (merged)** has the highest recall on wrapped pallets at this threshold.
To reach 90% recall on wrapped pallets, use a score threshold of about **0.02**.

Note: with only 390 wrapped pallets, the interval in brackets matters more than the single number.

## Plots

- `pr_curves.png`: precision vs recall, not wrapped and wrapped pallets, top 4 runs
- `failures.png`: 24 tiles, missed pallets (red, with the model's boxes in orange) and strongest false positives (orange) for the best run
