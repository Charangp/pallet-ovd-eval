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


# What the two subsets are called in the report and plots (the label file always uses the tag "wrapped").
NAMES = {"wrapped": "wrapped", "plain": "plain"}


def _match_text() -> str:
    from . import metrics
    return {"base": "single pallet found: box covers the labelled pallet, sits on it, at most 1.6x its width",
            "area": "pallet area found: box covers the labelled pallet and sits on it (may span several pallets)",
            }.get(metrics.MATCH_MODE, "IoU 0.5")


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
        f"Score threshold: {score_thr:.2f} · matching: {_match_text()} · 95% intervals (Wilson) in brackets\n",
        f"| Model | Prompt | Recall {NAMES['wrapped']} | Recall {NAMES['plain']} | Precision (all) |",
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
        ax.set_title(f"{NAMES[subset]} pallets")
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
    """Contact sheet: missed loaded/wrapped pallets first (red = labelled pallet, orange = the model's boxes in view),
    then the strongest false positives."""
    result = match(dataset, preds, score_thr)
    kept = [p for p in preds if p.score >= score_thr]
    missed = sorted(result.missed_gt, key=lambda b: b.subset != "wrapped")
    fps = sorted(result.fp_preds, key=lambda p: p.score, reverse=True)
    items = [("MISSED " + NAMES[b.subset], b.file, b.box, (220, 40, 40)) for b in missed[: max_tiles * 2 // 3]]
    items += [(f"FALSE POS {p.score:.2f}", p.file, p.box, (240, 150, 20)) for p in fps]
    items = items[:max_tiles]
    if not items:
        return 0
    tile, cols, cap = 320, 4, 20
    rows = math.ceil(len(items) / cols)
    sheet = Image.new("RGB", (cols * tile, rows * (tile + cap)), "white")
    for i, (label, file, box, colour) in enumerate(items):
        im = Image.open(images_dir / file).convert("RGB")
        d = ImageDraw.Draw(im)
        lw = max(2, im.width // 250)
        if label.startswith("MISSED"):
            for p in kept:
                if p.file == file:
                    d.rectangle(p.box, outline=(240, 150, 20), width=lw)
        d.rectangle(box, outline=colour, width=lw)
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half = max(x2 - x1, y2 - y1, 160) * 0.9          # enough context to see the load and neighbours
        crop = im.crop((max(0, cx - half), max(0, cy - half), min(im.width, cx + half), min(im.height, cy + half)))
        scale = tile / max(crop.size)
        crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))))
        tx, ty = (i % cols) * tile, (i // cols) * (tile + cap)
        sheet.paste(crop, (tx, ty + cap))
        ImageDraw.Draw(sheet).text((tx + 4, ty + 4), f"{label} · {file}"[:52], fill=colour)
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
    ap.add_argument("--match", choices=["iou", "base", "area"], default="iou",
                    help="iou: labels and detections box the same thing. base: labels mark only the pallet "
                         "under the load (see metrics.base_match)")
    ap.add_argument("--wrapped-name", default="wrapped", help='What the "wrapped" tag means in this label set')
    ap.add_argument("--plain-name", default="plain")
    args = ap.parse_args(argv)
    NAMES.update(wrapped=args.wrapped_name, plain=args.plain_name)
    from . import metrics
    metrics.MATCH_MODE = args.match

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
        f"{len(dataset.images)} images · {len(dataset.boxes)} pallets ({n_wrapped} {NAMES['wrapped']})\n",
        "## Results\n", table, "",
        "## Best run\n",
        f"**{best[0]} · {best[1]}** has the highest recall on {NAMES['wrapped']} pallets at this threshold.",
        (f"To reach {args.target_recall:.0%} recall on {NAMES['wrapped']} pallets, use a score threshold of about **{thr:.2f}**."
         if thr is not None else f"No threshold reaches {args.target_recall:.0%} recall on {NAMES['wrapped']} pallets."),
        "",
        f"Note: with only {n_wrapped} {NAMES['wrapped']} pallets, the interval in brackets matters more than the single number.",
        "",
        "## Plots\n",
        f"- `pr_curves.png`: precision vs recall, {NAMES['plain']} and {NAMES['wrapped']} pallets, top 4 runs",
        f"- `failures.png`: {n_tiles} tiles, missed pallets (red, with the model's boxes in orange) and strongest false positives (orange) for the best run",
    ]
    (out / "report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
