import numpy as np
import pandas as pd

from app.postprocess import masks_from_probs, pair_counts, score, tune_min_area
from training.split import make_split


def _counts(pred_area, inter, true_area):
    out = np.zeros((len(pred_area), 4, 4))
    out[:, 0, 0], out[:, 0, 1], out[:, 0, 2] = pred_area, inter, true_area
    return out


def test_empty_prediction_on_a_clean_image_scores_one():
    s = score(_counts([0], [0], [0]), [0, 0, 0, 0])
    assert s["kaggle_dice"] == 1.0
    assert s["defect_present"]["tn"] == 1


def test_dice_of_a_partial_overlap():
    s = score(_counts([100], [50], [100]), [0, 0, 0, 0])
    assert s["kaggle_dice_per_class"][0] == 0.5
    assert s["defect_dice"] == 0.5


def test_min_area_turns_a_small_false_blob_into_a_correct_empty():
    counts = _counts([200], [0], [0])
    assert score(counts, [0, 0, 0, 0])["kaggle_dice_per_class"][0] == 0.0
    assert score(counts, [500, 0, 0, 0])["kaggle_dice_per_class"][0] == 1.0


def test_tuning_drops_small_false_blobs_but_keeps_real_defects():
    counts = _counts([200, 200, 5000], [0, 0, 4000], [0, 0, 5000])
    assert tune_min_area(counts)[0] in (250, 500, 1000, 1500, 2000, 3000, 4000)


def test_masks_from_probs_applies_threshold_and_min_area():
    probs = np.zeros((4, 10, 10))
    probs[0, :2, :2] = 0.9
    probs[1, :, :] = 0.9
    masks = masks_from_probs(probs, 0.5, [5, 5, 0, 0])
    assert not masks[0].any() and masks[1].all()


def test_pair_counts():
    probs = np.zeros((4, 4, 4))
    probs[0, :2] = 0.9
    truth = np.zeros((4, 4, 4))
    truth[0, :1] = 1
    c = pair_counts(probs, truth, 0.5)
    assert c[0, :3].tolist() == [8, 4, 4]


def test_split_is_fixed_disjoint_and_keeps_the_clean_share():
    rows = pd.DataFrame({"ImageId": [f"{i}.jpg" for i in range(1000)],
                         "annotations": [[(1, "1 1")] if i % 2 else [] for i in range(1000)]})
    a, b = make_split(rows), make_split(rows)
    assert a == b
    parts = [set(a[k]) for k in ("train", "val", "test")]
    assert sum(len(p) for p in parts) == 1000
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert sum(int(n.split(".")[0]) % 2 for n in a["test"]) == 50
