import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / 'embedding_data'
OUTPUT_DIR = Path(__file__).resolve().parent / 'analize_results'
PARAMETERS = [
    'MAX_SECTION_LEN', 'TRAIN_USERS', 'EPOCHS', 'EMBEDDING_DIM',
    'COSINE_SCALE', 'COSINE_MARGIN',
]
METRICS = {
    'eer': ('Equal error rate', False),
    'top1': ('Top-1 identification accuracy', True),
    'top5': ('Top-5 identification accuracy', True),
    'top10': ('Top-10 identification accuracy', True),
    'frr_at_far_1pct': ('FRR at FAR 1%', False),
    'frr_at_far_0_1pct': ('FRR at FAR 0.1%', False),
    'auc': ('ROC AUC', True),
}


def parse_args():
    parser = argparse.ArgumentParser(description='Compare models from the open-set sweep.')
    parser.add_argument('--csv', type=Path, default=PROJECT_ROOT / 'sweep_master_results.csv')
    parser.add_argument('--curves-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--eval-set', default='eval_val')
    parser.add_argument('--enroll', type=int, default=5, help='Enrollment sections used for ranking (default: 5).')
    parser.add_argument('--metric', choices=METRICS, default='eer', help='Ranking metric (default: eer).')
    parser.add_argument('--top', type=int, default=10, help='Number of models in detailed comparisons (default: 10).')
    args = parser.parse_args()
    if args.top < 1 or args.enroll < 1:
        parser.error('--top and --enroll must be positive')
    return args


def load_results(path):
    data = pd.read_csv(path, dtype={'config_id': str})
    required = {'config_id', 'eval_set', 'enroll_sections', 'users', *PARAMETERS}
    required.update(f'chance_top{k}' for k in (1, 5, 10))
    required.update(f'{metric}_{suffix}' for metric in METRICS for suffix in ('mean', 'ci_low', 'ci_high'))
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f'Missing columns in {path}: {", ".join(sorted(missing))}')
    if data.duplicated(['config_id', 'eval_set', 'enroll_sections']).any():
        raise ValueError('Duplicate model, evaluation set and enrollment combinations in the results CSV.')
    return data


def model_label(row):
    return (f"{row['config_id']}  L{row['MAX_SECTION_LEN']} U{row['TRAIN_USERS']} "
            f"E{row['EPOCHS']} D{row['EMBEDDING_DIM']} "
            f"S{row['COSINE_SCALE']:g} M{row['COSINE_MARGIN']:g}")


def save_figure(fig, output, name):
    fig.savefig(output / name, dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_ranking(ranked, metric, output, context):
    name = METRICS[metric][0]
    rows = ranked.iloc[::-1]
    fig, axis = plt.subplots(figsize=(11, max(4, len(rows) * 0.43 + 2)))
    positions = range(len(rows))
    axis.hlines(positions, rows[f'{metric}_ci_low'], rows[f'{metric}_ci_high'], color='#a8b8b2', linewidth=3)
    axis.scatter(rows[f'{metric}_mean'], positions, color='#146b61', zorder=3)
    axis.set_yticks(list(positions), [model_label(row) for _, row in rows.iterrows()], fontsize=8)
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.set_xlabel(f'{name} (points: mean; lines: bootstrap confidence intervals)')
    axis.set_title(f'Leading models by {name}\n{context}')
    axis.grid(axis='x', alpha=0.25)
    save_figure(fig, output, '01_model_ranking.png')


def plot_chance_baselines(ranked, output, context):
    fig, axes = plt.subplots(1, 3, figsize=(15, max(5, len(ranked) * 0.45)))
    positions = np.arange(len(ranked))
    labels = ranked['config_id'].tolist()
    for axis, k in zip(axes, (1, 5, 10)):
        metric = f'top{k}'
        axis.hlines(positions, ranked[f'{metric}_ci_low'], ranked[f'{metric}_ci_high'],
                    color='#a8b8b2', linewidth=2, label='Bootstrap confidence interval')
        axis.scatter(ranked[f'{metric}_mean'], positions, color='#146b61', zorder=3,
                     label='Mean')
        axis.axvline(ranked[f'chance_{metric}'].iloc[0], color='#dd8540', linestyle='--',
                     label='Chance baseline')
        axis.set_yticks(positions, labels, fontsize=8)
        axis.invert_yaxis()
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.set_xlabel(f'Top-{k} accuracy')
        axis.grid(axis='x', alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle(f'Identification accuracy versus chance baselines\n{context}')
    fig.tight_layout()
    save_figure(fig, output, '06_chance_baselines.png')


def plot_ranking_reliability(ranked, metric, output, context):
    best = ranked.iloc[0]
    overlaps = (
        (ranked[f'{metric}_ci_low'] <= best[f'{metric}_ci_high'])
        & (ranked[f'{metric}_ci_high'] >= best[f'{metric}_ci_low'])
    )
    fig, axis = plt.subplots(figsize=(11, max(4, len(ranked) * 0.43 + 2)))
    positions = np.arange(len(ranked))
    colors = np.where(overlaps, '#146b61', '#a8b8b2')
    for position, (_, row) in enumerate(ranked.iterrows()):
        axis.hlines(position, row[f'{metric}_ci_low'], row[f'{metric}_ci_high'],
                    color=colors[position], linewidth=3)
        axis.scatter(row[f'{metric}_mean'], position, color=colors[position], zorder=3)
    axis.axvspan(best[f'{metric}_ci_low'], best[f'{metric}_ci_high'], color='#146b61', alpha=0.08)
    axis.set_yticks(positions, ranked['config_id'], fontsize=8)
    axis.invert_yaxis()
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.set_xlabel(f'{METRICS[metric][0]} (points: mean; lines: bootstrap confidence intervals)')
    axis.set_title(f'Ranking uncertainty: intervals overlapping the top model are highlighted\n{context}')
    axis.grid(axis='x', alpha=0.25)
    fig.text(0.5, 0.01, 'CI overlap is a descriptive diagnostic, not a paired significance test.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(fig, output, '07_ranking_reliability.png')


def plot_tradeoff(data, ranked, output, context):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {60: '#007f73', 80: '#dd8540', 100: '#5b72ae'}
    for length, group in data.groupby('MAX_SECTION_LEN'):
        for axis, error in zip(axes, ['eer_mean', 'frr_at_far_1pct_mean']):
            axis.scatter(group[error], group['top1_mean'], s=28, alpha=0.65,
                         label=f'Max length {length}', color=colors.get(length))
    for _, row in ranked.head(5).iterrows():
        for axis, error in zip(axes, ['eer_mean', 'frr_at_far_1pct_mean']):
            axis.annotate(row['config_id'][:6], (row[error], row['top1_mean']), fontsize=7, xytext=(3, 3), textcoords='offset points')
    for axis, title in zip(axes, ['EER', 'FRR at FAR 1%']):
        axis.set_xlabel(title + ' (lower is better)')
        axis.set_ylabel('Top-1 accuracy (higher is better)')
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle(f'Identification and verification tradeoffs\n{context}')
    fig.tight_layout()
    save_figure(fig, output, '02_metric_tradeoffs.png')


def plot_parameters(data, metric, output, context):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis, parameter in zip(axes.flat, PARAMETERS):
        groups = list(data.groupby(parameter, sort=True))
        values = [group[f'{metric}_mean'].dropna().to_numpy() for _, group in groups]
        axis.boxplot(values, tick_labels=[str(value) for value, _ in groups], showfliers=True)
        axis.set_title(parameter)
        axis.set_xlabel('Parameter value')
        axis.set_ylabel(METRICS[metric][0])
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis='y', alpha=0.25)
    fig.suptitle(f'Model distributions by hyperparameter (other settings pooled)\n{context}')
    fig.tight_layout()
    save_figure(fig, output, '03_hyperparameter_distributions.png')


def plot_enrollment(data, ranked, metric, output, context):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    metrics = ['top1', 'eer'] if metric in ('top1', 'eer') else [metric, 'eer']
    for _, model in ranked.iterrows():
        rows = data[data['config_id'] == model['config_id']].sort_values('enroll_sections')
        for axis, current_metric in zip(axes, metrics):
            axis.plot(rows['enroll_sections'], rows[f'{current_metric}_mean'], marker='o',
                      linewidth=1.5, label=model['config_id'])
    sizes = sorted(data['enroll_sections'].unique())
    for axis, current_metric in zip(axes, metrics):
        axis.set_xticks(sizes)
        axis.set_xlabel('Enrollment sections')
        axis.set_ylabel(METRICS[current_metric][0])
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=0.25)
    axes[1].legend(title='Configuration ID', fontsize=7, bbox_to_anchor=(1.02, 1), loc='upper left')
    fig.suptitle(f'Enrollment size: models selected at the ranking enrollment size\n{context}')
    fig.tight_layout()
    save_figure(fig, output, '04_enrollment_comparison.png')


def plot_curves(ranked, args, context):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    key = f'{args.eval_set}/enroll_{args.enroll}'
    missing = []
    found = 0
    for _, row in ranked.iterrows():
        path = args.curves_dir / f"curves_{row['config_id']}.json"
        if not path.exists():
            missing.append(row['config_id'])
            continue
        with path.open(encoding='utf-8') as file:
            curves = json.load(file)
        if key not in curves:
            missing.append(row['config_id'])
            continue
        curve = curves[key]
        axes[0].plot(curve['far_grid'], curve['frr_mean'], label=row['config_id'])
        if 'frr_ci_low' in curve and 'frr_ci_high' in curve:
            axes[0].fill_between(curve['far_grid'], curve['frr_ci_low'], curve['frr_ci_high'], alpha=0.08)
        axes[1].plot(range(1, len(curve['cmc_mean']) + 1), curve['cmc_mean'], marker='o', markersize=3)
        found += 1
    if not found:
        plt.close(fig)
        return missing
    axes[0].set_xscale('log')
    axes[0].set_xlabel('False acceptance rate (log scale)')
    axes[0].set_ylabel('False rejection rate')
    axes[0].xaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    axes[1].set_xlabel('Rank')
    axes[1].set_ylabel('Identification accuracy')
    for axis in axes:
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=0.25)
    axes[0].set_title('DET-style curve')
    axes[1].set_title('CMC curve')
    axes[1].legend(handles=axes[0].get_lines(), title='Configuration ID', fontsize=7,
                   bbox_to_anchor=(1.02, 1), loc='upper left')
    fig.suptitle(f'Saved mean curves for leading models\n{context}')
    fig.tight_layout()
    save_figure(fig, args.output_dir, '05_det_and_cmc_curves.png')
    return missing


def load_saved_curve(row, args, key):
    path = args.curves_dir / f"curves_{row['config_id']}.json"
    if not path.exists():
        return None
    with path.open(encoding='utf-8') as file:
        curves = json.load(file)
    return curves.get(key)


def write_operational_summary(ranked, args):
    key = f'{args.eval_set}/enroll_{args.enroll}'
    targets = (0.001, 0.01, 0.05)
    rows = []
    for _, model in ranked.iterrows():
        curve = load_saved_curve(model, args, key)
        if curve is None:
            continue
        far_grid = np.asarray(curve['far_grid'], dtype=float)
        log_far = np.log10(far_grid)
        saved_points = curve.get('operating_points', {})
        for target in targets:
            target_key = f'{target:g}'
            point = saved_points.get(target_key, {})

            def at_far(field):
                values = np.asarray(curve[field], dtype=float)
                return float(np.interp(np.log10(target), log_far, values))

            row = {
                'rank': int(model['rank']),
                'config_id': model['config_id'],
                'target_far': target,
                'threshold_mean': point.get('threshold_mean'),
                'threshold_ci_low': point.get('threshold_ci_low'),
                'threshold_ci_high': point.get('threshold_ci_high'),
                'achieved_far_mean': point.get('achieved_far_mean'),
                'frr_mean': point.get('frr_mean', at_far('frr_mean')),
                'frr_ci_low': point.get('frr_ci_low', at_far('frr_ci_low')),
                'frr_ci_high': point.get('frr_ci_high', at_far('frr_ci_high')),
                'threshold_available': 'threshold_mean' in point,
            }
            rows.append(row)
    summary = pd.DataFrame(rows, columns=[
        'rank', 'config_id', 'target_far', 'threshold_mean', 'threshold_ci_low',
        'threshold_ci_high', 'achieved_far_mean', 'frr_mean', 'frr_ci_low',
        'frr_ci_high', 'threshold_available',
    ])
    summary.to_csv(args.output_dir / 'operational_verification.csv', index=False)
    return summary


def write_per_user_summary(ranked, args):
    key = f'{args.eval_set}/enroll_{args.enroll}'
    rows = []
    missing = []
    for _, model in ranked.iterrows():
        curve = load_saved_curve(model, args, key)
        if curve is None or 'per_user' not in curve:
            missing.append(model['config_id'])
            continue
        for user in curve['per_user']:
            rows.append({
                'rank': int(model['rank']),
                'config_id': model['config_id'],
                'user_index': user['user_index'],
                'probe_sections': user['probe_sections'],
                'top1_mean': user['top1_mean'],
                'frr_at_far_1pct_mean': user['frr_at_far_1pct_mean'],
            })
    details = pd.DataFrame(rows, columns=[
        'rank', 'config_id', 'user_index', 'probe_sections', 'top1_mean',
        'frr_at_far_1pct_mean',
    ])
    if not details.empty:
        details['failure_rank'] = details.groupby('config_id')['frr_at_far_1pct_mean'].rank(
            method='min', ascending=False,
        ).astype(int)
        details = details.sort_values(['rank', 'failure_rank', 'user_index'])
    else:
        details['failure_rank'] = pd.Series(dtype=int)
    details.to_csv(args.output_dir / 'per_user_performance.csv', index=False)
    return details, missing


def plot_per_user_failures(details, output, context):
    if details.empty:
        return
    matrix = details.pivot(index='user_index', columns='config_id', values='frr_at_far_1pct_mean')
    matrix = matrix.loc[matrix.mean(axis=1).sort_values(ascending=False).index]
    fig, axis = plt.subplots(figsize=(max(8, len(matrix.columns) * 0.65), max(5, len(matrix.index) * 0.22)))
    image = axis.imshow(matrix.to_numpy(), aspect='auto', cmap='magma', vmin=0, vmax=1)
    axis.set_xticks(np.arange(len(matrix.columns)), matrix.columns, rotation=45, ha='right', fontsize=7)
    axis.set_yticks(np.arange(len(matrix.index)), matrix.index, fontsize=7)
    axis.set_xlabel('Configuration ID')
    axis.set_ylabel('Pseudonymous evaluation user index (ordered by mean FRR)')
    fig.colorbar(image, ax=axis, label='FRR at FAR 1%')
    fig.suptitle(f'Per-user false rejection rates; higher values indicate failure cases\n{context}')
    fig.tight_layout()
    save_figure(fig, output, '09_per_user_failures.png')


def plot_operational_summary(summary, output, context):
    available = summary.dropna(subset=['frr_mean'])
    if available.empty:
        return
    fig, axis = plt.subplots(figsize=(10, 5))
    targets = sorted(available['target_far'].unique())
    positions = np.arange(len(targets))
    for config_id, group in available.groupby('config_id'):
        group = group.set_index('target_far').reindex(targets)
        axis.errorbar(
            positions,
            group['frr_mean'],
            yerr=[
                group['frr_mean'] - group['frr_ci_low'],
                group['frr_ci_high'] - group['frr_mean'],
            ],
            marker='o',
            capsize=3,
            label=config_id,
        )
    axis.set_xticks(positions, [f'{target:.1%}' for target in targets])
    axis.set_xlabel('Target false acceptance rate')
    axis.set_ylabel('False rejection rate (mean and bootstrap CI)')
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(alpha=0.25)
    axis.legend(title='Configuration ID', fontsize=7, bbox_to_anchor=(1.02, 1), loc='upper left')
    fig.suptitle(f'Operational verification points\n{context}')
    fig.tight_layout()
    save_figure(fig, output, '08_operational_verification.png')


def main():
    args = parse_args()
    data = load_results(args.csv)
    evaluation = data[data['eval_set'] == args.eval_set].copy()
    selected = evaluation[evaluation['enroll_sections'] == args.enroll].copy()
    if selected.empty:
        raise ValueError(f'No results for evaluation set {args.eval_set!r} and enrollment size {args.enroll}.')
    selected = selected.dropna(subset=[f'{args.metric}_mean'])
    if selected.empty:
        raise ValueError(f'No usable values for {args.metric}.')
    selected = selected.sort_values([f'{args.metric}_mean', 'config_id'],
                                    ascending=[not METRICS[args.metric][1], True])
    selected.insert(0, 'rank', range(1, len(selected) + 1))
    best = selected.iloc[0]
    lower_is_better = not METRICS[args.metric][1]
    selected['mean_gap_from_best'] = (
        selected[f'{args.metric}_mean'] - best[f'{args.metric}_mean']
    ) * (1 if lower_is_better else -1)
    selected['ci_overlaps_best'] = (
        (selected[f'{args.metric}_ci_low'] <= best[f'{args.metric}_ci_high'])
        & (selected[f'{args.metric}_ci_high'] >= best[f'{args.metric}_ci_low'])
    )
    for k in (1, 5, 10):
        selected[f'top{k}_above_chance'] = selected[f'top{k}_mean'] - selected[f'chance_top{k}']
    top = selected.head(args.top)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    context = f'{args.eval_set}, {args.enroll} enrollment sections, {len(selected)} models'
    selected.to_csv(args.output_dir / 'model_rankings.csv', index=False)
    plot_ranking(top, args.metric, args.output_dir, context)
    plot_chance_baselines(top, args.output_dir, context)
    plot_ranking_reliability(top, args.metric, args.output_dir, context)
    plot_tradeoff(selected, top, args.output_dir, context)
    plot_parameters(selected, args.metric, args.output_dir, context)
    plot_enrollment(evaluation, top, args.metric, args.output_dir, context)
    missing_curves = plot_curves(top, args, context)
    operational = write_operational_summary(top, args)
    plot_operational_summary(operational, args.output_dir, context)
    per_user_details, missing_user_detail = write_per_user_summary(top, args)
    plot_per_user_failures(per_user_details, args.output_dir, context)
    print(f'Compared {len(selected)} models: {context}')
    print(f"Best {args.metric}: {best['config_id']} = {best[f'{args.metric}_mean']:.4f}")
    overlap_count = int(selected['ci_overlaps_best'].sum())
    print(f'{overlap_count} models (including the top-ranked model) have confidence intervals overlapping the top model.')
    print(f'Plots and rankings saved to {args.output_dir.resolve()}')
    if missing_curves:
        print(f'Missing saved curves for: {", ".join(missing_curves)}')
    if missing_user_detail:
        print(f'Per-user details unavailable in saved curves for: {", ".join(missing_user_detail)}')
    if not operational['threshold_available'].any():
        print('Saved curves do not include decision thresholds; rerun evaluation with the updated training script to record them.')
    elif not operational['threshold_available'].all():
        print('Some saved curves lack decision thresholds; rerun evaluation to fill those rows.')
    print('CI overlap is a descriptive ranking-uncertainty check, not a paired statistical test.')
    print('Hyperparameter plots pool other settings; they do not establish causal effects.')
    print('Use a separate hold-out test set to evaluate the selected model.')


if __name__ == '__main__':
    main()