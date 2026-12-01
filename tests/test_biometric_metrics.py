import math

import numpy as np
import pandas as pd
import pytest

from shared_logic.biometrics.metrics import (
    clustered_bootstrap_ci, compute_acceptance_rates, compute_cmc_curve,
    compute_det_curve, compute_eer, summarize_scores, wilson_confidence_interval,
)


@pytest.mark.parametrize('genuine,impostor', [
    ([0.8, 0.9], [0.1, 0.2]),
    ([0.3, 0.5, 0.5], [0.2, 0.5, 0.8]),
])
def test_eer_matches_existing_observed_threshold_convention(genuine, impostor):
    genuine = np.array(genuine)
    impostor = np.array(impostor)
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    errors = [(abs(np.mean(impostor >= threshold) - np.mean(genuine < threshold)), float(threshold))
              for threshold in thresholds]
    threshold = min(errors)[1]
    expected = (np.mean(impostor >= threshold) + np.mean(genuine < threshold)) / 2
    assert compute_eer(genuine, impostor) == (expected, threshold)


def test_det_grid_preserves_first_tie_and_comparison_rules():
    genuine = np.array([0.3, 0.5, 0.7])
    impostor = np.array([0.1, 0.5, 0.9])
    thresholds = np.linspace(0.1, 0.9, 21)
    fmr = np.mean(impostor[:, None] >= thresholds[None, :], axis=0)
    fnmr = np.mean(genuine[:, None] < thresholds[None, :], axis=0)
    best = np.argmin(np.abs(fnmr - fmr))
    actual_fmr, actual_fnmr, actual_thresholds = compute_det_curve(genuine, impostor, thresholds)
    np.testing.assert_array_equal(actual_fmr, fmr)
    np.testing.assert_array_equal(actual_fnmr, fnmr)
    np.testing.assert_array_equal(actual_thresholds, thresholds)
    assert compute_eer(genuine, impostor, thresholds) == ((fmr[best] + fnmr[best]) / 2, thresholds[best])


def test_cmc_uses_strict_greater_tie_handling_and_weights():
    scores = np.array([[0.5, 0.5, 0.9], [0.6, 0.8, 0.2]])
    np.testing.assert_array_equal(compute_cmc_curve(scores, [0, 1], 3, [1, 2, 0]), [1, 1, 1])
    np.testing.assert_array_equal(compute_cmc_curve(scores, [0, 1], 3), [0.5, 1, 1])


def test_wilson_edges_and_invalid_denominator():
    assert wilson_confidence_interval(0, 10)[0] == 0
    assert wilson_confidence_interval(10, 10)[1] == 1
    assert wilson_confidence_interval(5, 10) == pytest.approx((0.23658959361548731, 0.7634104063845126))
    assert all(math.isnan(value) for value in wilson_confidence_interval(0, 0))


def test_clustered_bootstrap_matches_existing_user_weighting_and_seed():
    frame = pd.DataFrame({'user_id': [3, 1, 1, 2, 2, 2], 'accepted': [1, 0, 1, 0, 0, 1]})
    rates = frame.groupby('user_id')['accepted'].mean().to_numpy(dtype=np.float64)
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(rates), size=(1000, len(rates)))
    expected = tuple(np.percentile(rates[indices].mean(axis=1), [2.5, 97.5]))
    assert clustered_bootstrap_ci(frame, 'user_id') == expected
    assert clustered_bootstrap_ci(frame['accepted'], frame['user_id']) == expected
    assert clustered_bootstrap_ci(frame, 'user_id', metric_fn=np.mean) == clustered_bootstrap_ci(frame, 'user_id', metric_fn=np.mean)
    assert clustered_bootstrap_ci([], []) == (0.0, 0.0)


def test_acceptance_distinguishes_acquisition_failures():
    result = compute_acceptance_rates(35, 39, 40, 21, 120)
    assert result == {'algorithmic_acceptance': 35 / 39, 'systemic_acceptance': 35 / 40, 'ipr': 21 / 120}
    with pytest.raises(ValueError):
        compute_acceptance_rates(4, 3, 3)


def test_summary_retains_bootstrap_seed_and_values():
    values = np.array([1.0, 4.0, 7.0])
    rng = np.random.default_rng(42)
    expected = np.percentile(np.median(rng.choice(values, size=(1000, len(values)), replace=True), axis=1), [2.5, 97.5])
    assert summarize_scores(values)['median_bootstrap_95'] == expected.tolist()


def test_weighted_model_metrics_match_previous_calculation():
    from sklearn.metrics import auc, roc_curve
    from verification_model.step2_train_model import FAR_GRID, weighted_metrics

    scores = np.array([[0.5, 0.5, 0.1], [0.2, 0.7, 0.7], [0.9, 0.4, 0.3], [0.3, 0.7, 0.2]])
    labels = np.array([0, 1, 2, 1])
    weights = np.array([2.0, 1.0, 0.0])
    rows = np.arange(len(labels))
    probe_weight = weights[labels]
    genuine = scores[rows, labels]
    ranks = (np.where(weights > 0, scores, -np.inf) > genuine[:, None]).sum(axis=1)
    cmc = np.array([np.average(ranks < rank, weights=probe_weight) for rank in range(1, 11)])
    pair_weight = probe_weight[:, None] * weights[None, :]
    pair_weight[rows, labels] = 0
    impostor_keep = pair_weight > 0
    genuine_keep = probe_weight > 0
    targets = np.concatenate([np.ones(genuine_keep.sum()), np.zeros(impostor_keep.sum())])
    pooled = np.concatenate([genuine[genuine_keep], scores[impostor_keep]])
    sample_weight = np.concatenate([probe_weight[genuine_keep], pair_weight[impostor_keep]])
    fmr, tpr, _ = roc_curve(targets, pooled, sample_weight=sample_weight)
    fnmr = 1 - tpr
    best = np.argmin(np.abs(fnmr - fmr))
    actual, det, actual_cmc = weighted_metrics(scores, labels, weights)
    assert actual['eer'] == float((fmr[best] + fnmr[best]) / 2)
    assert actual['auc'] == float(auc(fmr, tpr))
    np.testing.assert_array_equal(det, 1 - np.interp(FAR_GRID, fmr, tpr))
    np.testing.assert_array_equal(actual_cmc, cmc)