#!/usr/bin/env bash
# Run the full evaluation after data/images and data/labels.json exist (and wrapped pallets are tagged).
# Usage: bash scripts/run_all.sh            (all 3 models)
#        MODELS="yolo-world owlv2" bash scripts/run_all.sh
set -euo pipefail
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
MODELS=${MODELS:-"yolo-world owlv2 grounding-dino"}
MATCH=${MATCH:-iou}   # base: labels mark only the pallet under the load; area: same, but one box may cover several pallets
mkdir -p results
python -c 'import json; l=json.load(open("data/labels.json")); b=l["boxes"]; print(len(l["images"]), "images,", len(b), "pallets,", sum("wrapped" in x["tags"] for x in b), "wrapped")'
for m in $MODELS; do
  echo "== detecting with $m =="
  python -m palleteval.detect --images data/images --labels data/labels.json \
      --models "$m" --prompts configs/prompts.txt --out "results/preds_$m.jsonl"
done
cat results/preds_*.jsonl > results/preds.jsonl
python -m palleteval.report --labels data/labels.json --preds results/preds.jsonl \
    --images data/images --out results --score-thr 0.25 --target-recall 0.9 --match "$MATCH" --wrapped-name "${WRAPPED_NAME:-wrapped}" --plain-name "${PLAIN_NAME:-plain}"
for m in $MODELS; do
  echo "== speed: $m =="
  python -m palleteval.benchmark --model "$m" --images data/images --n 30 | tee "results/speed_$m.txt"
done
echo; echo "Done. Open results/report.md, results/pr_curves.png, results/failures.png"
