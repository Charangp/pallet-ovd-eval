"""Turn cached detections into the morning-after report: table, PR curves, failure gallery."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from .data import Dataset, Prediction, load_labels, load_predictions
from .metrics import best_threshold_for_recall, match, nms, pr_curve, subset_scores

MERGED = "ALL PROMPTS (merged)"


def group_runs(preds: list[Prediction]) -> dict[tuple[str, str], list[Prediction]]:
    """One run per (model, prompt), plus one merged run per model that combines all its prompts with NMS."""
    runs: dict[tuple[str, str], list[Prediction]] = defaultdict(list)
    for p in preds:
        runs[(p.model, p.prompt)].append(p)
    by_model_file: dict[tuple[str, str], list[Prediction]] = defaultdict(list)
    for p in preds:
        by_model_file[(p.model, p.file)].append(p)
    for (model, _file), ps in by_model_file.items():
        runs[(model, MERGED)].extend(nms(ps, 0.5))
    return dict(runs)


def fmt(x: float) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.0%}"


def results_table(dataset: Dataset, runs, score_thr: float) -> tuple[str, list[dict]]:
    rows = []
    for (model, prompt), ps in sorted(runs.items()):
        scores = {s.subset: s for s in subset_scores(dataset, match(dataset, ps, score_thr))}
        w, pl, a = scores.get("wrapped"), scores.get("plain"), scores["all"]
        rows.append(dict(model=model, prompt=prompt, all=a, wrapped=w, plain=pl))
    rows.sort(key=lambda r: (r["wrapped"].recall if r["wrapped"] else 0, r["all"].precision or 0), reverse=True)

    lines = [
        f"Score threshold: {score_thr:.2f} · IoU 0.5 · 95% intervals (Wilson) in brackets\n",
        "| Model | Prompt | Recall wrapped | Recall plain | Precision (all) |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        w, pl = r["wrapped"], r["plain"]
        wtxt = f"{w.found}/{w.n_gt} = {fmt(w.recall)} [{fmt(w.recall_ci[0])}–{fmt(w.recall_ci[1])}]" if w else "–"
        ptxt = f"{pl.found}/{pl.n_gt} = {fmt(pl.recall)}" if pl else "–"
        lines.append(f"| {r['model']} | {r['prompt']} | {wtxt} | {ptxt} | {fmt(r['all'].precision)} |")
    return "\n".join(lines), rows


def plot_pr(dataset: Dataset, runs, keys, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, subset in zip(axes, ["plain", "wrapped"]):
        for key in keys:
            _, r, p = pr_curve(dataset, runs[key], subset=subset)
            ax.plot(r, p, marker=".", label=f"{key[0]} · {key[1]}")
        ax.set_title(f"{subset} pallets")
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Precision")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def failure_gallery(dataset: Dataset, images_dir: Path, preds, score_thr: float, out: Path, max_tiles: int = 24):
    """Contact sheet: missed wrapped pallets (red) first, then the strongest false positives (orange)."""
    result = match(dataset, preds, score_thr)
    missed = sorted(result.missed_gt, key=lambda b: b.subset != "wrapped")
    fps = sorted(result.fp_preds, key=lambda p: p.score, reverse=True)
    items = [("MISSED " + b.subset, b.file, b.box, (220, 40, 40)) for b in missed]
    items += [(f"FALSE POS {p.score:.2f}", p.file, p.box, (240, 150, 20)) for p in fps]
    items = items[:max_tiles]
    if not items:
        return 0
    tile, cols = 256, 6
    rows = math.ceil(len(items) / cols)
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 18)), "white")
    for i, (label, file, box, colour) in enumerate(items):
        im = Image.open(images_dir / file).convert("RGB")
        x1, y1, x2, y2 = box
        pad = 0.25 * max(x2 - x1, y2 - y1)
        crop_box = (max(0, x1 - pad), max(0, y1 - pad), min(im.width, x2 + pad), min(im.height, y2 + pad))
        d = ImageDraw.Draw(im)
        d.rectangle(box, outline=colour, width=max(2, im.width // 300))
        crop = im.crop(crop_box)
        crop.thumbnail((tile, tile))
        cx, cy = (i % cols) * tile, (i // cols) * (tile + 18)
        sheet.paste(crop, (cx, cy + 18))
        ImageDraw.Draw(sheet).text((cx + 4, cy + 3), f"{label} · {file}"[:40], fill=colour)
    sheet.save(out)
    return len(items)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the evaluation report from cached detections.")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--score-thr", type=float, default=0.25)
    ap.add_argument("--target-recall", type=float, default=0.9,
                    help="Recall on wrapped pallets the robot should reach; used to suggest a threshold")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dataset = load_labels(args.labels)
    runs = group_runs(load_predictions(args.preds))

    table, rows = results_table(dataset, runs, args.score_thr)
    best = (rows[0]["model"], rows[0]["prompt"])
    top_keys = [(r["model"], r["prompt"]) for r in rows[:4]]
    plot_pr(dataset, runs, top_keys, out / "pr_curves.png")
    n_tiles = failure_gallery(dataset, Path(args.images), runs[best], args.score_thr, out / "failures.png")
    thr = best_threshold_for_recall(dataset, runs[best], args.target_recall)

    n_wrapped = sum(1 for b in dataset.boxes if b.subset == "wrapped")
    report = [
        "# Pallet detection report\n",
        f"{len(dataset.images)} images · {len(dataset.boxes)} pallets ({n_wrapped} wrapped)\n",
        "## Results\n", table, "",
        "## Best run\n",
        f"**{best[0]} · {best[1]}** has the highest recall on wrapped pallets at this threshold.",
        (f"To reach {args.target_recall:.0%} recall on wrapped pallets, use a score threshold of about **{thr:.2f}**."
         if thr is not None else f"No threshold reaches {args.target_recall:.0%} recall on wrapped pallets."),
        "",
        f"Note: with only {n_wrapped} wrapped pallets, the interval in brackets matters more than the single number.",
        "",
        "## Plots\n",
        "- `pr_curves.png`: precision vs recall, plain and wrapped pallets, top 4 runs",
        f"- `failures.png`: {n_tiles} tiles, missed pallets (red) and strongest false positives (orange) for the best run",
    ]
    (out / "report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
