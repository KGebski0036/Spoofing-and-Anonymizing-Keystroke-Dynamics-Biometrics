"""Shared thesis plotting primitives, imported only by host analysis scripts."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def apply_thesis_plot_style(dpi: int = 300, *, model: bool = False) -> None:
	if model:
		plt.rcParams.update({
			'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10,
			'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8.5,
		})
		return
	sns.set_theme(style='whitegrid', context='paper', palette='colorblind')
	plt.rcParams.update({
		'figure.dpi': dpi, 'savefig.dpi': dpi, 'font.size': 10,
		'axes.labelsize': 10.5, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
		'legend.fontsize': 8.5, 'legend.title_fontsize': 9.5,
	})


def save_figure(fig, output_path, dpi: int = 300) -> None:
	path = Path(output_path)
	try:
		path.parent.mkdir(parents=True, exist_ok=True)
		fig.savefig(path, dpi=dpi, bbox_inches='tight')
	finally:
		plt.close(fig)


def plot_score_distribution(axis, data, sampled, order, *, hil: bool = False) -> None:
	palette = dict(zip(order, sns.color_palette('colorblind', n_colors=len(order))))
	options = {'legend': False, 'density_norm': 'width'} if hil else {}
	sns.violinplot(data=data, x='condition_label', y='score', order=order,
				   hue='condition_label', hue_order=order, dodge=False,
				   inner=None, cut=0, palette=palette, ax=axis, **options)
	if not hil and axis.get_legend() is not None:
		axis.get_legend().remove()
	sns.boxplot(data=data, x='condition_label', y='score', order=order,
				width=0.18, showfliers=False, boxprops={'facecolor': 'white', 'zorder': 3},
				whiskerprops={'linewidth': 1.1}, medianprops={'color': '#202020'}, ax=axis)
	sns.swarmplot(data=sampled, x='condition_label', y='score', order=order,
				  color='#252525', size=2.0 if hil else 1.8,
				  alpha=0.42 if hil else 0.38, ax=axis)


def plot_acceptance_intervals(axis, rows, *, total_field: str, hil: bool = False) -> None:
	for position, row in enumerate(rows):
		total = getattr(row, total_field)
		if total or not hil:
			options = {} if hil else {'zorder': 3}
			axis.errorbar(position, row.fraction,
						  yerr=[[max(0.0, row.fraction - row.low)], [max(0.0, row.high - row.fraction)]],
						  fmt='none', ecolor='#222222', capsize=4, linewidth=1.2, **options)
			text = f'{row.accepted}/{total}' if hil else f'{row.fraction * 100:.1f}%\n({row.accepted}/{total})'
			axis.text(position, min(1.03, row.high + (0.03 if hil else 0.025)), text,
					  ha='center', va='bottom', fontsize=9.0 if hil else 8.6)
		elif hil:
			axis.text(position, 0.02, 'no trials', ha='center', va='bottom', fontsize=8.5)


def plot_tradeoff_series(axis, xs, ys, lows, highs, label, color, marker,
						 linestyle='-', *, hil: bool = False) -> None:
	if hil:
		valid = [(x, y, low, high) for x, y, low, high in zip(xs, ys, lows, highs) if not np.isnan(y)]
		if not valid:
			return
		xs, ys, lows, highs = zip(*valid)
	elif not len(xs):
		return
	axis.errorbar(xs, ys,
				  yerr=[[max(0.0, value - low) for value, low in zip(ys, lows)],
						[max(0.0, high - value) for value, high in zip(ys, highs)]],
				  label=label, color=color, marker=marker, linestyle=linestyle,
				  linewidth=1.8, markersize=6 if hil else 5.5, capsize=4 if hil else 3.5)


def plot_threshold(axis, threshold: float, label: str) -> None:
	axis.axhline(threshold, color='#222222', linestyle='--', linewidth=1.5, label=label)