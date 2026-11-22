import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import ANALYSIS_RESULTS_DIR, EMBEDDING_DATA_DIR, MASTER_RESULTS_CSV

# Globalne ustawienia typografii pod druk pracy inżynierskiej
plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
})

PARAMETERS = [
    'MAX_SECTION_LEN', 'TRAIN_USERS', 'EPOCHS', 'EMBEDDING_DIM',
    'COSINE_SCALE', 'COSINE_MARGIN',
]
PARAM_LABELS_PL = {
    'MAX_SECTION_LEN': 'Maksymalna długość sekwencji (MAX_SECTION_LEN)',
    'TRAIN_USERS': 'Liczba użytkowników treningowych',
    'EPOCHS': 'Liczba epok',
    'EMBEDDING_DIM': 'Wymiar wektora osadzeń (EMBEDDING_DIM)',
    'COSINE_SCALE': 'Skala CosFace (s)',
    'COSINE_MARGIN': 'Margines CosFace (m)',
}
METRICS = {
    'eer': ('Wskaźnik równego błędu EER', False),
    'top1': ('Dokładność identyfikacji Top-1', True),
    'top5': ('Dokładność identyfikacji Top-5', True),
    'top10': ('Dokładność identyfikacji Top-10', True),
    'frr_at_far_1pct': ('FNMR przy FMR = 1%', False),
    'frr_at_far_0_1pct': ('FNMR przy FMR = 0,1%', False),
    'auc': ('ROC AUC', True),
}


def pl_percent_formatter(decimals=2):
    def _fmt(value, _pos):
        return f'{value * 100:.{decimals}f}%'.replace('.', ',')
    return FuncFormatter(_fmt)


def parse_args():
    parser = argparse.ArgumentParser(description='Compare models from the open-set sweep.')
    parser.add_argument('--csv', type=Path, default=MASTER_RESULTS_CSV)
    parser.add_argument('--curves-dir', type=Path, default=EMBEDDING_DATA_DIR)
    parser.add_argument('--output-dir', type=Path, default=ANALYSIS_RESULTS_DIR)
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


def short_model_label(row):
    return f"L{int(row['MAX_SECTION_LEN'])}, D{int(row['EMBEDDING_DIM'])} ({row['config_id'][:6]})"


def save_figure(fig, output, name):
    fig.savefig(output / name, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_ranking(ranked, metric, output):
    name = METRICS[metric][0]
    best = ranked.iloc[0]
    rows = ranked.iloc[::-1]
    fig, axis = plt.subplots(figsize=(9.5, max(3.8, len(rows) * 0.45 + 1.2)))
    positions = np.arange(len(rows))

    # Delikatne tło przedziału ufności najlepszego modelu
    axis.axvspan(best[f'{metric}_ci_low'], best[f'{metric}_ci_high'], color='#146b61', alpha=0.08, zorder=1)

    for pos, (_, row) in enumerate(rows.iterrows()):
        is_best = row['config_id'] == best['config_id']
        line_color = '#146b61' if is_best else '#a8b8b2'
        point_color = '#0d4f47' if is_best else '#146b61'
        lw = 3.2 if is_best else 2.5
        axis.hlines(pos, row[f'{metric}_ci_low'], row[f'{metric}_ci_high'],
                    color=line_color, linewidth=lw, zorder=2)
        axis.scatter(row[f'{metric}_mean'], pos, color=point_color, s=45 if is_best else 32, zorder=3)

    axis.set_yticks(positions, [short_model_label(row) for _, row in rows.iterrows()])
    axis.xaxis.set_major_formatter(pl_percent_formatter(2))
    axis.set_xlabel(f'{name} (punkty: średnia; odcinki: 95% przedział ufności bootstrap)')
    axis.grid(axis='x', alpha=0.25)
    fig.tight_layout()
    save_figure(fig, output, '01_model_ranking.png')


def plot_parameters(data, metric, output):
    varying_params = [p for p in PARAMETERS if data[p].nunique() > 1]
    if not varying_params:
        varying_params = PARAMETERS[:2]

    ncols = len(varying_params)
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.2), sharey=True)
    if ncols == 1:
        axes = [axes]

    for idx, (axis, parameter) in enumerate(zip(axes, varying_params)):
        groups = list(data.groupby(parameter, sort=True))
        values = [group[f'{metric}_mean'].dropna().to_numpy() for _, group in groups]
        axis.boxplot(
            values,
            tick_labels=[str(int(value)) if float(value).is_integer() else str(value) for value, _ in groups],
            showfliers=True,
            medianprops={'color': '#d95f02', 'linewidth': 1.8},
            boxprops={'color': '#2b3a3a', 'linewidth': 1.2},
            whiskerprops={'color': '#2b3a3a', 'linewidth': 1.2},
            capprops={'color': '#2b3a3a', 'linewidth': 1.2},
        )
        axis.set_xlabel(PARAM_LABELS_PL.get(parameter, parameter))
        if idx == 0:
            axis.set_ylabel(METRICS[metric][0])
        axis.yaxis.set_major_formatter(pl_percent_formatter(2))
        axis.grid(axis='y', alpha=0.25)

    fig.tight_layout()
    save_figure(fig, output, '03_hyperparameter_distributions.png')


def plot_enrollment(data, ranked, metric, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    metrics = ['top1', 'eer'] if metric in ('top1', 'eer') else [metric, 'eer']
    best_id = ranked.iloc[0]['config_id']

    for _, model in ranked.iterrows():
        cfg_id = model['config_id']
        is_best = cfg_id == best_id
        rows = data[data['config_id'] == cfg_id].sort_values('enroll_sections')
        label = short_model_label(model) + (' [najlepszy]' if is_best else '')
        style = {
            'marker': 'o',
            'markersize': 5.5 if is_best else 3.5,
            'linewidth': 2.4 if is_best else 1.2,
            'color': '#146b61' if is_best else None,
            'alpha': 1.0 if is_best else 0.55,
            'zorder': 4 if is_best else 2,
            'label': label,
        }
        for axis, current_metric in zip(axes, metrics):
            axis.plot(rows['enroll_sections'], rows[f'{current_metric}_mean'], **style)

    sizes = sorted(data['enroll_sections'].unique())
    for axis, current_metric in zip(axes, metrics):
        axis.set_xticks(sizes)
        axis.set_xlabel('Liczba sekcji rejestracyjnych')
        axis.set_ylabel(METRICS[current_metric][0])
        axis.yaxis.set_major_formatter(pl_percent_formatter(1 if current_metric == 'top1' else 2))
        axis.grid(alpha=0.25)

    axes[1].legend(title='Konfiguracja modelu', bbox_to_anchor=(1.02, 1), loc='upper left')
    fig.tight_layout()
    save_figure(fig, output, '04_enrollment_comparison.png')


def plot_curves(ranked, args):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    key = f'{args.eval_set}/enroll_{args.enroll}'
    best_id = ranked.iloc[0]['config_id']
    missing = []
    found = 0

    for _, row in ranked.iterrows():
        cfg_id = row['config_id']
        path = args.curves_dir / f'curves_{cfg_id}.json'
        if not path.exists():
            missing.append(cfg_id)
            continue
        with path.open(encoding='utf-8') as file:
            curves = json.load(file)
        if key not in curves:
            missing.append(cfg_id)
            continue
        curve = curves[key]
        is_best = cfg_id == best_id
        label = short_model_label(row) + (' [najlepszy]' if is_best else '')

        line_kwargs = {
            'linewidth': 2.3 if is_best else 1.2,
            'alpha': 1.0 if is_best else 0.5,
            'zorder': 4 if is_best else 2,
            'label': label,
        }
        if is_best:
            line_kwargs['color'] = '#146b61'

        axes[0].plot(curve['far_grid'], curve['frr_mean'], **line_kwargs)
        if is_best and 'frr_ci_low' in curve and 'frr_ci_high' in curve:
            axes[0].fill_between(curve['far_grid'], curve['frr_ci_low'], curve['frr_ci_high'],
                                 color='#146b61', alpha=0.14, zorder=3)

        axes[1].plot(range(1, len(curve['cmc_mean']) + 1), curve['cmc_mean'],
                     marker='o', markersize=4 if is_best else 2.5, **line_kwargs)
        found += 1

    if not found:
        plt.close(fig)
        return missing

    axes[0].set_xscale('log')
    axes[0].set_xlabel('Wskaźnik fałszywych dopasowań FMR (skala log.)')
    axes[0].set_ylabel('Wskaźnik fałszywych niedopasowań FNMR')
    axes[0].xaxis.set_major_formatter(pl_percent_formatter(2))
    axes[0].yaxis.set_major_formatter(pl_percent_formatter(0))
    axes[0].set_title('Krzywa DET')

    axes[1].set_xlabel('Ranga (k)')
    axes[1].set_ylabel('Dokładność identyfikacji (Top-k)')
    axes[1].set_xticks(range(1, 11))
    axes[1].yaxis.set_major_formatter(pl_percent_formatter(1))
    axes[1].set_title('Krzywa CMC')

    for axis in axes:
        axis.grid(alpha=0.25)

    axes[1].legend(handles=axes[0].get_lines(), title='Konfiguracja modelu',
                   bbox_to_anchor=(1.02, 1), loc='upper left')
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

    # 4 kluczowe wykresy do Rozdziału 4
    plot_ranking(top, args.metric, args.output_dir)
    plot_parameters(selected, args.metric, args.output_dir)
    plot_enrollment(evaluation, top, args.metric, args.output_dir)
    missing_curves = plot_curves(top, args)

    operational = write_operational_summary(top, args)
    _, missing_user_detail = write_per_user_summary(top, args)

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


if __name__ == '__main__':
    main()