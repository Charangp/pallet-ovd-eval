import json
import math

import pytest

from palleteval.data import Dataset, GTBox, Prediction, coco_to_labels, load_labels
from palleteval.metrics import iou, match, nms, subset_scores, wilson_interval


def ds():
    return Dataset(
        images=[{"file": "a.jpg"}, {"file": "b.jpg"}],
        boxes=[
            GTBox("a.jpg", (0, 0, 10, 10), frozenset()),
            GTBox("a.jpg", (20, 20, 30, 30), frozenset({"wrapped"})),
            GTBox("b.jpg", (0, 0, 10, 10), frozenset({"wrapped"})),
        ],
    )


def P(file, box, score, prompt="pallet", model="m"):
    return Prediction(file, model, prompt, box, score)


def test_iou_basic():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert math.isclose(iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)


def test_match_counts_each_gt_once():
    preds = [P("a.jpg", (0, 0, 10, 10), 0.9), P("a.jpg", (1, 1, 10, 10), 0.8)]
    r = match(ds(), preds, score_thr=0.5)
    assert len(r.tp_preds) == 1 and len(r.fp_preds) == 1
    assert r.matched_gt == {0}


def test_threshold_filters_predictions():
    preds = [P("a.jpg", (0, 0, 10, 10), 0.3)]
    assert match(ds(), preds, score_thr=0.5).matched_gt == set()
    assert match(ds(), preds, score_thr=0.2).matched_gt == {0}


def test_subset_recall_and_precision():
    preds = [
        P("a.jpg", (0, 0, 10, 10), 0.9),      # plain, found
        P("b.jpg", (0, 0, 10, 10), 0.9),      # wrapped, found
        P("b.jpg", (50, 50, 60, 60), 0.9),    # false positive on an image with a wrapped pallet
    ]
    s = {x.subset: x for x in subset_scores(ds(), match(ds(), preds, 0.5))}
    assert s["plain"].found == 1 and s["plain"].n_gt == 1
    assert s["wrapped"].found == 1 and s["wrapped"].n_gt == 2
    assert s["wrapped"].recall == 0.5
    assert math.isclose(s["all"].precision, 2 / 3)


def test_nms_merges_duplicate_prompts():
    preds = [P("a.jpg", (0, 0, 10, 10), 0.9, "pallet"), P("a.jpg", (0, 0, 10, 11), 0.7, "wooden pallet")]
    assert len(nms(preds)) == 1


def test_wilson_interval_matches_known_values():
    lo, hi = wilson_interval(26, 30)
    assert 0.69 < lo < 0.71 and 0.94 < hi < 0.96
    assert all(math.isnan(v) for v in wilson_interval(0, 0))


def test_load_labels_rejects_bad_boxes(tmp_path):
    p = tmp_path / "labels.json"
    p.write_text(json.dumps({"images": [{"file": "a.jpg"}], "boxes": [{"file": "a.jpg", "box": [10, 10, 5, 5]}]}))
    with pytest.raises(ValueError):
        load_labels(p)


def test_coco_conversion(tmp_path):
    coco = {
        "images": [{"id": 1, "file_name": "imgs/a.jpg", "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "pallet"}, {"id": 2, "name": "pallet_wrapped"}],
        "annotations": [
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
            {"image_id": 1, "category_id": 2, "bbox": [20, 20, 5, 5]},
        ],
    }
    p = tmp_path / "coco.json"
    p.write_text(json.dumps(coco))
    out = coco_to_labels(p, ["pallet_wrapped"])
    assert out["boxes"][1] == {"file": "a.jpg", "box": [20, 20, 25, 25], "tags": ["wrapped"]}


# --- matching for datasets that label only the pallet under the load ------------------------------

from palleteval import metrics as _m

_BASE = (100, 400, 300, 430)          # thin labelled pallet strip


def test_base_match_accepts_box_around_whole_load():
    whole_load = (95, 150, 305, 432)
    assert _m.iou(whole_load, _BASE) < 0.5          # standard IoU would call this a miss
    assert _m.base_match(whole_load, _BASE) == 1.0


def test_base_match_rejects_box_over_a_row_of_pallets_but_area_mode_accepts_it():
    row = (0, 150, 800, 432)
    assert _m.base_match(row, _BASE) == 0.0
    assert _m.base_match(row, _BASE, width_limit=False) == 1.0


def test_base_match_rejects_box_that_does_not_sit_on_the_pallet():
    floating = (100, 100, 300, 300)
    assert _m.base_match(floating, _BASE) == 0.0
