import argparse
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from settings import ATTACK_RESULTS_DIR


CONDITION_ORDER = ('genuine_playback', 'target_profile', 'other_user', 'dumb_bot')
CONDITION_LABELS = {
    'genuine_playback': 'Trace playback (ground truth)',
    'target_profile': 'Target profile',
    'other_user': 'Other user',
    'dumb_bot': 'Dumb bot',
}
REQUIRED_TRIAL_FIELDS = {'trial_id', 'condition', 'status'}
VALID_STATUSES = {'completed', 'failed'}
SCORE_COLUMNS = ('score', 'score_delta')


def _finite_number(value, description):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{description} must be a finite number; got {value!r}.')
    return float(value)


def _manifest_threshold(manifest, path):
    threshold = manifest.get('threshold')
    if threshold is None:
        threshold = manifest.get('config', {}).get('calibration_threshold')
    if threshold is None:
        raise ValueError(f'Missing threshold in manifest: {path}')
    return _finite_number(threshold, f'Threshold in {path}')


def _model_id(manifest):
    config = manifest.get('config', {})
    fingerprint = config.get('model_sha256')
    if fingerprint:
        return str(fingerprint)[:12]
    model_path = config.get('model_path')
    if model_path:
        return Path(model_path).stem
    return 'unknown-model'


def load_results(results_dir):
    """Load and validate all run-* trials, attaching each run's threshold."""
    root = Path(results_dir)
    if not root.is_dir():
        raise NotADirectoryError(f'Results directory does not exist: {root}')

    run_dirs = sorted(path for path in root.glob('run-*') if path.is_dir())
    if not run_dirs:
        raise FileNotFoundError(f'No run-* directories found in {root}')

    records = []
    for run_dir in run_dirs:
        manifest_path = run_dir / 'manifest.json'
        trials_path = run_dir / 'trials.jsonl'
        if not manifest_path.is_file() or not trials_path.is_file():
            raise FileNotFoundError(f'{run_dir} must contain manifest.json and trials.jsonl.')
        with manifest_path.open('r', encoding='utf-8') as file:
            manifest = json.load(file)
        threshold = _manifest_threshold(manifest, manifest_path)
        model_id = _model_id(manifest)

        with trials_path.open('r', encoding='utf-8') as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    trial = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f'Invalid JSON in {trials_path}:{line_number}: {error.msg}'
                    ) from error
                if not isinstance(trial, dict):
                    raise ValueError(f'Expected a JSON object in {trials_path}:{line_number}.')

                missing = REQUIRED_TRIAL_FIELDS.difference(trial)
                if missing:
                    raise ValueError(
                        f'Missing fields in {trials_path}:{line_number}: {", ".join(sorted(missing))}'
                    )
                condition = trial['condition']
                status = trial['status']
                if condition not in CONDITION_ORDER:
                    raise ValueError(
                        f'Unknown condition {condition!r} in {trials_path}:{line_number}.'
                    )
                if status not in VALID_STATUSES:
                    raise ValueError(f'Unknown status {status!r} in {trials_path}:{line_number}.')

                record = dict(trial)
                record.update({
                    'run_id': run_dir.name,
                    'model_id': model_id,
                    'threshold': threshold,
                })
                for column in SCORE_COLUMNS:
                    value = record.get(column)
                    if status == 'completed' and column == 'score' and value is None:
                        raise ValueError(
                            f'Completed trial has no score in {trials_path}:{line_number}.'
                        )
                    record[column] = (
                        np.nan if value is None else
                        _finite_number(value, f'{column} in {trials_path}:{line_number}')
                    )
                records.append(record)

    if not records:
        raise ValueError(f'No trial records found in {root}.')
    data = pd.DataFrame.from_records(records)
    data['accepted'] = (
        data['status'].eq('completed')
        & data['score'].ge(data['threshold'])
    )
    return data


def wilson_interval(successes, trials, z=1.959963984540054):
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if trials <= 0:
        return np.nan, np.nan
    proportion = successes / trials
    denominator = 1 + z * z / trials
    center = (proportion + z * z / (2 * trials)) / denominator
    margin = z * math.sqrt(
        proportion * (1 - proportion) / trials + z * z / (4 * trials * trials)
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def summarize_results(data):
    rows = []
    for (model_id, condition), group in data.groupby(['model_id', 'condition'], sort=False):
        completed = group[group['status'].eq('completed')]
        successes = int(completed['accepted'].sum())
        total = len(completed)
        low, high = wilson_interval(successes, total)
        rows.append({
            'model_id': model_id,
            'condition': condition,
            'attempted': len(group),
            'completed': total,
            'failed': int(group['status'].eq('failed').sum()),
            'accepted': successes,
            'acceptance_fraction': successes / total if total else np.nan,
            'acceptance_ci_low': low,
            'acceptance_ci_high': high,
            'score_median': completed['score'].median(),
            'score_delta_median': completed['score_delta'].median(),
            'threshold_min': group['threshold'].min(),
            'threshold_median': group['threshold'].median(),
            'threshold_max': group['threshold'].max(),
        })
    return pd.DataFrame(rows)


def _save_figure(fig, output_dir, stem, dpi):
    fig.savefig(output_dir / f'{stem}.png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def _threshold_annotation(axis, data):
    thresholds = data['threshold'].dropna()
    median = float(thresholds.median())
    low, high = float(thresholds.min()), float(thresholds.max())
    axis.axhline(median, color='#222222', linestyle='--', linewidth=1.5,
                 label=f'Median run threshold ({median:.3f})')
    if high > low:
        axis.axhspan(low, high, color='#555555', alpha=0.10,
                     label=f'Threshold range ({low:.3f}–{high:.3f})')
    return median


def plot_score_distributions(data, output_dir, stem, dpi, max_points=350):
    completed = data[data['status'].eq('completed')].dropna(subset=['score'])
    if completed.empty:
        return
    plot_data = completed.copy()
    plot_data['condition_label'] = plot_data['condition'].map(CONDITION_LABELS)
    order = [CONDITION_LABELS[name] for name in CONDITION_ORDER if name in set(plot_data['condition'])]

    sampled = pd.concat([
        group.sample(n=min(len(group), max_points), random_state=42)
        for _, group in plot_data.groupby('condition', sort=False)
    ])
    sampled['condition_label'] = sampled['condition'].map(CONDITION_LABELS)

    fig, axis = plt.subplots(figsize=(9, 6))
    palette = dict(zip(order, sns.color_palette('colorblind', n_colors=len(order))))
    sns.violinplot(
        data=plot_data, x='condition_label', y='score', order=order,
        hue='condition_label', hue_order=order, dodge=False, legend=False,
        inner=None, cut=0, density_norm='width', palette=palette, ax=axis,
    )
    sns.boxplot(
        data=plot_data, x='condition_label', y='score', order=order,
        width=0.18, showfliers=False,
        boxprops={'facecolor': 'white', 'zorder': 3},
        whiskerprops={'linewidth': 1.1}, medianprops={'color': '#202020'},
        ax=axis,
    )
    sns.swarmplot(
        data=sampled, x='condition_label', y='score', order=order,
        color='#252525', size=2.2, alpha=0.45, ax=axis,
    )
    _threshold_annotation(axis, plot_data)
    axis.set_xlabel('Attack condition')
    axis.set_ylabel('Cosine Similarity')
    axis.set_title('HIL verification scores by attack condition')
    axis.legend(frameon=True, fontsize=8, loc='best')
    axis.grid(axis='y', alpha=0.25)
    _save_figure(fig, output_dir, stem, dpi)


def plot_acceptance_rates(data, output_dir, stem, dpi):
    completed = data[data['status'].eq('completed')]
    rows = []
    for condition in CONDITION_ORDER:
        group = completed[completed['condition'].eq(condition)]
        count = len(group)
        accepted = int(group['accepted'].sum())
        low, high = wilson_interval(accepted, count)
        rows.append({
            'condition': condition,
            'label': CONDITION_LABELS[condition],
            'fraction': accepted / count if count else np.nan,
            'low': low,
            'high': high,
            'accepted': accepted,
            'completed': count,
        })
    summary = pd.DataFrame(rows)
    fig, axis = plt.subplots(figsize=(8, 5.5))
    palette = dict(zip(summary['label'], sns.color_palette('colorblind', n_colors=len(summary))))
    sns.barplot(
        data=summary.dropna(subset=['fraction']),
        x='label', y='fraction', order=list(summary['label']),
        hue='label', palette=palette, legend=False, errorbar=None, ax=axis,
    )
    for position, row in enumerate(summary.itertuples(index=False)):
        if row.completed:
            axis.errorbar(
                position, row.fraction,
                yerr=[[max(0.0, row.fraction - row.low)], [max(0.0, row.high - row.fraction)]],
                fmt='none', ecolor='#222222', capsize=4, linewidth=1.2,
            )
            axis.text(position, min(1.03, row.high + 0.035),
                      f'{row.accepted}/{row.completed}', ha='center', va='bottom', fontsize=9)
        else:
            axis.text(position, 0.02, 'no completed trials', ha='center', va='bottom', fontsize=8)
    axis.set_ylim(0, 1.08)
    axis.set_xlabel('Attack condition')
    axis.set_ylabel('Accepted trials / completed trials')
    axis.set_title('HIL attack acceptance rate (95% Wilson intervals)')
    axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f'{value:.0%}'))
    axis.grid(axis='y', alpha=0.25)
    _save_figure(fig, output_dir, stem, dpi)


def plot_score_delta(data, output_dir, stem, dpi):
    completed = data[data['status'].eq('completed')].dropna(subset=['score_delta'])
    if completed.empty:
        return
    plot_data = completed.copy()
    plot_data['condition_label'] = plot_data['condition'].map(CONDITION_LABELS)
    fig, axis = plt.subplots(figsize=(9, 5.5))
    sns.histplot(
        data=plot_data, x='score_delta', hue='condition_label',
        hue_order=[CONDITION_LABELS[name] for name in CONDITION_ORDER],
        bins='auto', stat='density', common_norm=False, element='step',
        fill=True, alpha=0.20, kde=len(plot_data) >= 2, palette='colorblind', ax=axis,
    )
    axis.axvline(0, color='#222222', linestyle='--', linewidth=1.3, label='No score change')
    axis.set_xlabel('Score delta (captured − intended cosine similarity)')
    axis.set_ylabel('Density')
    axis.set_title('Distribution of score changes in physical HIL trials')
    axis.grid(axis='y', alpha=0.25)
    _save_figure(fig, output_dir, stem, dpi)


def plot_delta_vs_score(data, output_dir, stem, dpi):
    completed = data[data['status'].eq('completed')].dropna(subset=['score', 'score_delta'])
    if completed.empty:
        return
    plot_data = completed.copy()
    plot_data['condition_label'] = plot_data['condition'].map(CONDITION_LABELS)
    fig, axis = plt.subplots(figsize=(8.5, 6))
    sns.scatterplot(
        data=plot_data, x='score_delta', y='score', hue='condition_label',
        hue_order=[CONDITION_LABELS[name] for name in CONDITION_ORDER],
        palette='colorblind', alpha=0.75, s=42, edgecolor='white', linewidth=0.35,
        ax=axis,
    )
    _threshold_annotation(axis, plot_data)
    correlations = []
    for condition in CONDITION_ORDER:
        group = plot_data[plot_data['condition'].eq(condition)]
        if len(group) >= 2 and group['score_delta'].nunique() > 1 and group['score'].nunique() > 1:
            rho = group['score_delta'].corr(group['score'], method='spearman')
            correlations.append(f'{CONDITION_LABELS[condition]}: ρ={rho:.2f} (n={len(group)})')
    if correlations:
        axis.text(
            0.02, 0.02, '\n'.join(correlations), transform=axis.transAxes,
            ha='left', va='bottom', fontsize=8,
            bbox={'boxstyle': 'round', 'facecolor': 'white', 'alpha': 0.85, 'edgecolor': '#cccccc'},
        )
    axis.set_xlabel('Score delta (captured − intended cosine similarity)')
    axis.set_ylabel('Cosine Similarity')
    axis.set_title('Association between physical score change and final score')
    axis.legend(title='Attack condition', fontsize=8)
    axis.grid(alpha=0.25)
    _save_figure(fig, output_dir, stem, dpi)


def analyze(results_dir, output_dir=None, dpi=300, max_points=350):
    """Create publication-ready plots and machine-readable summaries."""
    data = load_results(results_dir)
    output = Path(output_dir) if output_dir else Path(results_dir) / 'analysis'
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid', context='paper', palette='colorblind')
    plt.rcParams.update({
        'figure.dpi': dpi,
        'savefig.dpi': dpi,
        'font.family': 'serif',
        'axes.titlesize': 13,
        'axes.labelsize': 11,
        'legend.fontsize': 9,
    })

    data.to_csv(output / 'trials_aggregated.csv', index=False)
    summary = summarize_results(data)
    summary.to_csv(output / 'condition_summary.csv', index=False)

    model_ids = sorted(data['model_id'].unique())
    for model_id in model_ids:
        subset = data[data['model_id'].eq(model_id)]
        suffix = '' if len(model_ids) == 1 else f'_{re.sub(r"[^A-Za-z0-9_-]+", "_", model_id)}'
        plot_score_distributions(subset, output, f'01_score_distributions{suffix}', dpi, max_points)
        plot_acceptance_rates(subset, output, f'02_acceptance_rates{suffix}', dpi)
        plot_score_delta(subset, output, f'03_score_delta_distribution{suffix}', dpi)
        plot_delta_vs_score(subset, output, f'04_delta_vs_score{suffix}', dpi)
    return data, summary, output


def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Plot and summarize HIL attack trials from run-* folders.'
    )
    parser.add_argument(
        '--results-dir', type=Path, default=ATTACK_RESULTS_DIR,
        help='Parent directory containing run-* folders.',
    )
    parser.add_argument(
        '--output-dir', type=Path,
        help='Output directory (default: <results-dir>/analysis).',
    )
    parser.add_argument('--dpi', type=int, default=300, help='PNG resolution (default: 300).')
    parser.add_argument(
        '--max-points', type=int, default=350,
        help='Maximum deterministically sampled swarm points per condition (default: 350).',
    )
    args = parser.parse_args()
    if args.dpi <= 0 or args.max_points <= 0:
        parser.error('--dpi and --max-points must be positive.')
    return args


def main():
    args = parse_arguments()
    data, summary, output = analyze(
        args.results_dir, args.output_dir, dpi=args.dpi, max_points=args.max_points
    )
    completed = int(data['status'].eq('completed').sum())
    failed = int(data['status'].eq('failed').sum())
    print(f'Loaded {len(data)} trials ({completed} completed, {failed} failed).')
    print(f'Analyzed {data["model_id"].nunique()} model fingerprint(s).')
    print(f'Plots and summaries saved to {output}')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
