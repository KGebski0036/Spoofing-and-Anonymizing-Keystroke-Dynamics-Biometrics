"""Biometric metrics with explicit threshold and bootstrap conventions."""

import math
from collections.abc import Callable, Sequence

import numpy as np


def compute_det_curve(genuine_scores: Sequence[float], impostor_scores: Sequence[float],
					  thresholds: Sequence[float] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	genuine = np.asarray(genuine_scores, dtype=np.float64).reshape(-1)
	impostor = np.asarray(impostor_scores, dtype=np.float64).reshape(-1)
	if not genuine.size or not impostor.size:
		raise ValueError('Genuine and impostor scores must not be empty.')
	if thresholds is None:
		thresholds = np.unique(np.concatenate([genuine, impostor]))
	thresholds = np.asarray(thresholds, dtype=np.float64).reshape(-1)
	if not thresholds.size:
		raise ValueError('Thresholds must not be empty.')
	fnmr = np.array([np.mean(genuine < threshold) for threshold in thresholds])
	fmr = np.array([np.mean(impostor >= threshold) for threshold in thresholds])
	return fmr, fnmr, thresholds


def compute_eer(genuine_scores: Sequence[float], impostor_scores: Sequence[float],
				thresholds: Sequence[float] | None = None) -> tuple[float, float]:
	fmr, fnmr, candidates = compute_det_curve(genuine_scores, impostor_scores, thresholds)
	best = int(np.argmin(np.abs(fnmr - fmr)))
	return float((fmr[best] + fnmr[best]) / 2), float(candidates[best])


def eer_from_det(fmr: Sequence[float], fnmr: Sequence[float]) -> float:
	fmr = np.asarray(fmr)
	fnmr = np.asarray(fnmr)
	best = int(np.argmin(np.abs(fnmr - fmr)))
	return float((fmr[best] + fnmr[best]) / 2)


def compute_cmc_curve(scores: np.ndarray, labels: Sequence[int], max_rank: int = 10,
					  user_weights: Sequence[float] | None = None) -> np.ndarray:
	scores = np.asarray(scores)
	labels = np.asarray(labels, dtype=int)
	weights = np.ones(scores.shape[1]) if user_weights is None else np.asarray(user_weights)
	genuine = scores[np.arange(len(labels)), labels]
	gallery = np.where(weights > 0, scores, -np.inf)
	ranks = (gallery > genuine[:, None]).sum(axis=1)
	return np.array([np.average(ranks < rank, weights=weights[labels])
					 for rank in range(1, max_rank + 1)])


def wilson_confidence_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
	if total <= 0:
		return np.nan, np.nan
	proportion = successes / total
	denominator = 1 + z * z / total
	center = (proportion + z * z / (2 * total)) / denominator
	margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
	return max(0.0, center - margin), min(1.0, center + margin)


def clustered_bootstrap_ci(values, cluster_ids=None, metric_fn: Callable | None = None,
						   n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
	if hasattr(values, 'columns') and hasattr(values, 'groupby'):
		cluster_col = cluster_ids if isinstance(cluster_ids, str) else 'user_id'
		groups = [group['accepted'].to_numpy(dtype=np.float64)
				  for _, group in values.groupby(cluster_col)]
		user_rates = values.groupby(cluster_col)['accepted'].mean().to_numpy(dtype=np.float64)
	else:
		values = np.asarray(values, dtype=np.float64)
		ids = np.asarray(cluster_ids)
		if values.shape != ids.shape:
			raise ValueError('Values and cluster IDs must have the same shape.')
		groups = [values[ids == cluster] for cluster in np.unique(ids)]
		user_rates = np.array([np.mean(group) for group in groups], dtype=np.float64)
	if not groups:
		return 0.0, 0.0
	if len(groups) < 2:
		value = float(user_rates.mean() if metric_fn is None else metric_fn(groups[0]))
		return value, value
	rng = np.random.default_rng(seed)
	indices = rng.integers(0, len(groups), size=(n_boot, len(groups)))
	if metric_fn is None:
		estimates = user_rates[indices].mean(axis=1)
	else:
		estimates = np.asarray([metric_fn(np.concatenate([groups[index] for index in row])) for row in indices])
	return float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))


def compute_acceptance_rates(accepted: int, completed: int, attempted: int,
							 impostor_accepted: int = 0, impostor_attempted: int = 0) -> dict[str, float]:
	if not 0 <= accepted <= completed <= attempted or not 0 <= impostor_accepted <= impostor_attempted:
		raise ValueError('Acceptance counts must be non-negative and consistent.')
	return {
		'algorithmic_acceptance': accepted / completed if completed else np.nan,
		'systemic_acceptance': accepted / attempted if attempted else np.nan,
		'ipr': impostor_accepted / impostor_attempted if impostor_attempted else np.nan,
	}


def summarize_scores(values: Sequence[float]) -> dict:
	values = np.asarray(values, dtype=float)
	if not len(values):
		raise ValueError('Cannot summarize an empty set.')
	rng = np.random.default_rng(42)
	bootstrap_medians = np.median(rng.choice(values, size=(1000, len(values)), replace=True), axis=1)
	return {
		'count': len(values), 'min': float(np.min(values)),
		'p05': float(np.percentile(values, 5)), 'median': float(np.median(values)),
		'p95': float(np.percentile(values, 95)), 'max': float(np.max(values)),
		'median_bootstrap_95': np.percentile(bootstrap_medians, [2.5, 97.5]).tolist(),
	}