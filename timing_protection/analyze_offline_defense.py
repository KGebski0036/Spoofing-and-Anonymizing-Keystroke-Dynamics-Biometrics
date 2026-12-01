#!/usr/bin/env python3
"""Visualize large-scale offline evaluation summaries and optional trial data."""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import seaborn as sns

from config import OFFLINE_RESULTS_DIR
from shared_logic.visualization.plots import (
    apply_thesis_plot_style, plot_acceptance_intervals, plot_score_distribution,
    plot_threshold, plot_tradeoff_series, save_figure,
)


BASE_CONDITION_ORDER = ('genuine_raw', 'target_profile', 'other_user_raw', 'dumb_bot')
CONDITION_LABELS_AXIS = {
    'genuine_raw': 'Recording playback\n(control trial)',
    'target_profile': 'Target profile\n(directed attack)',
    'other_user_raw': 'Other user\n(zero-effort)',
    'dumb_bot': 'Dumb bot\n(fixed delay)',
}

MODEL_PRETTY_NAMES = {
    'L100_D64': 'Reference (100/64)',
    'L60_D64': 'Short-window (60/64)',
    'L100_D256': 'Extended (100/256)',
}


def pretty_model_name(model_id: str) -> str:
    for prefix, label in MODEL_PRETTY_NAMES.items():
        if model_id.startswith(prefix):
            return label
    return model_id


def model_file_suffix(model_id: str, total_models: int) -> str:
    if total_models == 1:
        return ''
    return '_' + re.sub(r'[^A-Za-z0-9_-]+', '_', model_id)


def format_decimal(value: float, decimals: int = 3) -> str:
    return f'{value:.{decimals}f}'


def decimal_formatter(decimals: int = 1) -> FuncFormatter:
    def _fmt(value, _pos):
        if abs(value) < 1e-12:
            value = 0.0
        return f'{value:.{decimals}f}'

    return FuncFormatter(_fmt)


def percent_formatter(decimals: int = 0) -> FuncFormatter:
    def _fmt(value, _pos):
        return f'{value * 100:.{decimals}f}%'

    return FuncFormatter(_fmt)


def _save_figure(fig, output_dir: Path, stem: str, dpi: int) -> None:
    save_figure(fig, output_dir / f'{stem}.png', dpi=dpi)


def _threshold_annotation(axis, threshold_val: float) -> None:
    plot_threshold(axis, threshold_val, f'EER decision threshold ({format_decimal(threshold_val, 3)})')


def plot_acceptance_rates_base(summary_model: pd.DataFrame, output_dir: Path, stem: str, dpi: int) -> None:
    """Plot baseline attack acceptance rates with 95% cluster-bootstrap intervals."""
    rows = []
    for cond in BASE_CONDITION_ORDER:
        sub = summary_model[summary_model['condition'].eq(cond)]
        if sub.empty:
            continue
        r = sub.iloc[0]
        rows.append({
            'condition': cond,
            'label': CONDITION_LABELS_AXIS[cond],
            'fraction': float(r['acceptance_rate']),
            'low': float(r['ci95_low_cluster']),
            'high': float(r['ci95_high_cluster']),
            'accepted': int(r['accepted']),
            'n_trials': int(r['n_trials']),
        })
    if not rows:
        return

    df_plot = pd.DataFrame(rows)
    fig, axis = plt.subplots(figsize=(8.6, 5.2))
    colors = sns.color_palette('colorblind', n_colors=len(df_plot))
    positions = np.arange(len(df_plot))

    axis.bar(positions, df_plot['fraction'], color=colors, width=0.68, zorder=2)

    plot_acceptance_intervals(axis, df_plot.itertuples(index=False), total_field='n_trials')

    axis.set_xticks(positions)
    axis.set_xticklabels(df_plot['label'])
    axis.set_ylim(0, 1.15)
    axis.set_xlabel('Experiment variant')
    axis.set_ylabel('Acceptance rate (95% cluster-bootstrap interval)')
    axis.yaxis.set_major_formatter(percent_formatter(0))
    axis.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    _save_figure(fig, output_dir, stem, dpi)


def plot_hitm_defense_tradeoff(
    summary_model: pd.DataFrame,
    trials_model: pd.DataFrame | None,
    output_dir: Path,
    stem: str,
    dpi: int,
) -> None:
    """Plot the HitM-PUF defense tradeoff across mask amplitudes."""
    ordered_deltas = sorted(int(d) for d in summary_model['delta_max_ms'].unique() if int(d) > 0)
    if not ordered_deltas:
        return
    all_x = [0] + ordered_deltas
    threshold_val = float(summary_model['threshold'].iloc[0])

    def _extract_series(cond_fn):
        xs, ys, los, his, meds = [], [], [], [], []
        for d in all_x:
            cond = cond_fn(d)
            sub = summary_model[summary_model['condition'].eq(cond)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            xs.append(d)
            ys.append(float(r['acceptance_rate']))
            los.append(float(r['ci95_low_cluster']))
            his.append(float(r['ci95_high_cluster']))
            meds.append(float(r['score_median']))
        return xs, ys, los, his, meds

    s_unmasked = _extract_series(lambda d: 'genuine_raw' if d == 0 else f'genuine_hitm_unmasked_{d}ms')
    s_masked = _extract_series(lambda d: 'genuine_raw' if d == 0 else f'genuine_hitm_masked_{d}ms')
    s_atk_na = _extract_series(lambda d: 'target_profile' if d == 0 else f'target_profile_masked_{d}ms')
    s_atk_ad = _extract_series(lambda d: 'target_profile' if d == 0 else f'target_profile_adaptive_{d}ms')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))
    colors = sns.color_palette('colorblind', n_colors=4)

    def _plot_rate(ax, series, label, color, marker, linestyle='-'):
        xs, ys, los, his, _ = series
        plot_tradeoff_series(ax, xs, ys, los, his, label, color, marker, linestyle)

    _plot_rate(ax1, s_unmasked, 'Authorized user (after PUF unmasking)', colors[0], 'o', '-')
    _plot_rate(ax1, s_masked, 'Authorized user (masked stream, no PUF)', colors[2], 's', '--')
    _plot_rate(ax1, s_atk_na, 'Spoofing attack IPR (non-adaptive)', colors[1], '^', '-')
    _plot_rate(ax1, s_atk_ad, 'Spoofing attack IPR (adaptive)', colors[3], 'D', '-.')

    ax1.set_xticks(all_x)
    ax1.set_xticklabels(['0\n(baseline)'] + [str(d) for d in ordered_deltas], fontsize=8.5)
    ax1.set_ylim(-0.04, 1.08)
    ax1.set_xlabel(r'Maximum mask amplitude $\delta_{\max}$ [ms]')
    ax1.set_ylabel('Acceptance rate (95% cluster-bootstrap interval)')
    ax1.yaxis.set_major_formatter(percent_formatter(0))
    ax1.legend(frameon=True, loc='best', fontsize=8.0)
    ax1.grid(True, alpha=0.25)

    if trials_model is not None and not trials_model.empty:
        cmp_frames = []
        for d in ordered_deltas:
            u_df = trials_model[trials_model['condition'].eq(f'genuine_hitm_unmasked_{d}ms')]
            m_df = trials_model[trials_model['condition'].eq(f'genuine_hitm_masked_{d}ms')]
            if not u_df.empty:
                cmp_frames.append(pd.DataFrame({
                    'delta': f'{d}',
                    'Stream': 'After unmasking (with PUF)',
                    'score': u_df['score'].to_numpy(),
                }))
            if not m_df.empty:
                cmp_frames.append(pd.DataFrame({
                    'delta': f'{d}',
                    'Stream': 'Before unmasking (no PUF)',
                    'score': m_df['score'].to_numpy(),
                }))
        if cmp_frames:
            df_cmp = pd.concat(cmp_frames, ignore_index=True)
            sns.boxplot(
                data=df_cmp,
                x='delta',
                y='score',
                hue='Stream',
                palette=[colors[0], colors[2]],
                width=0.60,
                showfliers=False,
                ax=ax2,
            )
            _threshold_annotation(ax2, threshold_val)
            ax2.set_xlabel(r'Maximum mask amplitude $\delta_{\max}$ [ms]')
            ax2.set_ylabel('Cosine similarity')
            ax2.yaxis.set_major_formatter(decimal_formatter(2))
            ax2.legend(frameon=True, loc='best', fontsize=8.0)
            ax2.grid(axis='y', alpha=0.25)
    else:
        for series, label, color, marker, ls in (
            (s_unmasked, 'Authorized user (with PUF)', colors[0], 'o', '-'),
            (s_masked, 'Authorized user (no PUF)', colors[2], 's', '--'),
            (s_atk_na, 'Spoofing attack (non-adaptive)', colors[1], '^', '-'),
            (s_atk_ad, 'Spoofing attack (adaptive)', colors[3], 'D', '-.'),
        ):
            if series[0]:
                ax2.plot(
                    series[0],
                    series[4],
                    label=label,
                    color=color,
                    marker=marker,
                    linestyle=ls,
                    linewidth=1.8,
                    markersize=5.5,
                )
        _threshold_annotation(ax2, threshold_val)
        ax2.set_xticks(all_x)
        ax2.set_xticklabels(['0\n(baseline)'] + [str(d) for d in ordered_deltas], fontsize=8.5)
        ax2.set_xlabel(r'Maximum mask amplitude $\delta_{\max}$ [ms]')
        ax2.set_ylabel('Median cosine similarity')
        ax2.yaxis.set_major_formatter(decimal_formatter(2))
        ax2.legend(frameon=True, loc='best', fontsize=8.0)
        ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    _save_figure(fig, output_dir, stem, dpi)


def plot_score_distributions_base(
    trials_model: pd.DataFrame,
    threshold_val: float,
    output_dir: Path,
    stem: str,
    dpi: int,
    max_points: int = 350,
) -> None:
    """Plot score distributions with boxes and sampled points."""
    base = trials_model[trials_model['condition'].isin(BASE_CONDITION_ORDER)].copy()
    if base.empty:
        return
    present = [c for c in BASE_CONDITION_ORDER if c in set(base['condition'].unique())]
    base['condition_label'] = base['condition'].map(CONDITION_LABELS_AXIS)
    order = [CONDITION_LABELS_AXIS[c] for c in present]

    sampled = pd.concat([
        grp.sample(n=min(len(grp), max_points), random_state=42)
        for _, grp in base.groupby('condition', sort=False)
    ])
    sampled['condition_label'] = sampled['condition'].map(CONDITION_LABELS_AXIS)

    fig, axis = plt.subplots(figsize=(9.2, 5.6))
    plot_score_distribution(axis, base, sampled, order)
    _threshold_annotation(axis, threshold_val)
    axis.set_xlabel('Experiment variant')
    axis.set_ylabel('Cosine similarity')
    axis.yaxis.set_major_formatter(decimal_formatter(1))
    axis.legend(frameon=True, loc='upper right')
    axis.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    _save_figure(fig, output_dir, stem, dpi)


def plot_models_comparison(summary: pd.DataFrame, output_dir: Path, stem: str, dpi: int) -> None:
    """Compare all evaluated 1D-CNN architectures."""
    models = list(dict.fromkeys(summary['model'].tolist()))
    if len(models) < 2:
        return

    ordered_deltas = sorted(int(d) for d in summary['delta_max_ms'].unique() if int(d) > 0)
    all_x = [0] + ordered_deltas
    colors = sns.color_palette('colorblind', n_colors=len(models))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.1))

    for idx, m in enumerate(models):
        sub_m = summary[summary['model'].eq(m)]
        label_m = pretty_model_name(m)

        xs_na, ys_na, lo_na, hi_na = [], [], [], []
        xs_ad, ys_ad = [], []
        for d in all_x:
            c_na = 'target_profile' if d == 0 else f'target_profile_masked_{d}ms'
            r_na = sub_m[sub_m['condition'].eq(c_na)]
            if not r_na.empty:
                r = r_na.iloc[0]
                xs_na.append(d)
                ys_na.append(float(r['acceptance_rate']))
                lo_na.append(float(r['ci95_low_cluster']))
                hi_na.append(float(r['ci95_high_cluster']))
            c_ad = 'target_profile' if d == 0 else f'target_profile_adaptive_{d}ms'
            r_ad = sub_m[sub_m['condition'].eq(c_ad)]
            if not r_ad.empty:
                xs_ad.append(d)
                ys_ad.append(float(r_ad.iloc[0]['acceptance_rate']))

        ax1.errorbar(
            xs_na,
            ys_na,
            yerr=[[max(0.0, y - lo) for y, lo in zip(ys_na, lo_na)],
                  [max(0.0, hi - y) for y, hi in zip(ys_na, hi_na)]],
            color=colors[idx],
            marker='o',
            linestyle='-',
            linewidth=1.8,
            markersize=5,
            capsize=3,
            label=f'{label_m} - non-adaptive IPR',
        )
        if xs_ad:
            ax1.plot(
                xs_ad,
                ys_ad,
                color=colors[idx],
                marker='D',
                linestyle='--',
                linewidth=1.4,
                markersize=4.5,
                alpha=0.85,
                label=f'{label_m} - adaptive IPR',
            )

    ax1.set_xticks(all_x)
    ax1.set_xticklabels(['0\n(baseline)'] + [str(d) for d in ordered_deltas], fontsize=8.5)
    ax1.set_ylim(-0.02, 0.52)
    ax1.set_xlabel(r'Maximum mask amplitude $\delta_{\max}$ [ms]')
    ax1.set_ylabel('Attack success rate IPR (95% bootstrap interval)')
    ax1.yaxis.set_major_formatter(percent_formatter(0))
    ax1.legend(frameon=True, loc='best', fontsize=7.6)
    ax1.grid(True, alpha=0.25)

    for idx, m in enumerate(models):
        sub_m = summary[summary['model'].eq(m)]
        label_m = pretty_model_name(m)

        xs_u, ys_u, lo_u, hi_u = [], [], [], []
        xs_m, ys_m = [], []
        for d in all_x:
            c_u = 'genuine_raw' if d == 0 else f'genuine_hitm_unmasked_{d}ms'
            r_u = sub_m[sub_m['condition'].eq(c_u)]
            if not r_u.empty:
                r = r_u.iloc[0]
                xs_u.append(d)
                ys_u.append(float(r['acceptance_rate']))
                lo_u.append(float(r['ci95_low_cluster']))
                hi_u.append(float(r['ci95_high_cluster']))
            c_m = 'genuine_raw' if d == 0 else f'genuine_hitm_masked_{d}ms'
            r_m = sub_m[sub_m['condition'].eq(c_m)]
            if not r_m.empty:
                xs_m.append(d)
                ys_m.append(float(r_m.iloc[0]['acceptance_rate']))

        ax2.errorbar(
            xs_u,
            ys_u,
            yerr=[[max(0.0, y - lo) for y, lo in zip(ys_u, lo_u)],
                  [max(0.0, hi - y) for y, hi in zip(ys_u, hi_u)]],
            color=colors[idx],
            marker='o',
            linestyle='-',
            linewidth=1.8,
            markersize=5,
            capsize=3,
            label=f'{label_m} - with PUF (unmasked)',
        )
        if xs_m:
            ax2.plot(
                xs_m,
                ys_m,
                color=colors[idx],
                marker='s',
                linestyle=':',
                linewidth=1.4,
                markersize=4.5,
                alpha=0.85,
                label=f'{label_m} - without PUF (masked)',
            )

    ax2.set_xticks(all_x)
    ax2.set_xticklabels(['0\n(baseline)'] + [str(d) for d in ordered_deltas], fontsize=8.5)
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlabel(r'Maximum mask amplitude $\delta_{\max}$ [ms]')
    ax2.set_ylabel('Authorized-user acceptance rate (95% interval)')
    ax2.yaxis.set_major_formatter(percent_formatter(0))
    ax2.legend(frameon=True, loc='best', fontsize=7.6)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    _save_figure(fig, output_dir, stem, dpi)


def analyze_offline(
    summary_csv: Path,
    trials_csv: Path | None = None,
    output_dir: Path | None = None,
    dpi: int = 300,
    max_points: int = 350,
) -> Path:
    summary = pd.read_csv(summary_csv)
    if trials_csv is None:
        candidate = summary_csv.parent / 'offline_trials.csv'
        if candidate.is_file():
            trials_csv = candidate

    trials = pd.read_csv(trials_csv) if (trials_csv is not None and trials_csv.is_file()) else None

    out = Path(output_dir) if output_dir else summary_csv.parent / 'analysis_offline'
    out.mkdir(parents=True, exist_ok=True)

    apply_thesis_plot_style(dpi)

    models = list(dict.fromkeys(summary['model'].tolist()))
    for m in models:
        sub_summary = summary[summary['model'].eq(m)]
        sub_trials = trials[trials['model'].eq(m)] if trials is not None else None
        suffix = model_file_suffix(m, len(models))
        threshold_val = float(sub_summary['threshold'].iloc[0])

        plot_acceptance_rates_base(sub_summary, out, f'02_acceptance_rates_base{suffix}', dpi)
        plot_hitm_defense_tradeoff(sub_summary, sub_trials, out, f'04_hitm_defense_tradeoff{suffix}', dpi)
        if sub_trials is not None:
            plot_score_distributions_base(
                sub_trials, threshold_val, out, f'01_score_distributions_base{suffix}', dpi, max_points
            )

    plot_models_comparison(summary, out, '05_models_comparison', dpi)
    return out


def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Generate plots from large-scale offline evaluation results.'
    )
    parser.add_argument(
        '--summary-csv',
        type=Path,
        default=OFFLINE_RESULTS_DIR / 'offline_summary.csv',
        help='Path to offline_summary.csv.',
    )
    parser.add_argument(
        '--trials-csv',
        type=Path,
        default=None,
        help='Optional path to offline_trials.csv for distribution and box plots.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='PNG output directory (default: <csv-directory>/analysis_offline).',
    )
    parser.add_argument('--dpi', type=int, default=300, help='PNG resolution (default: 300).')
    parser.add_argument(
        '--max-points',
        type=int,
        default=350,
        help='Maximum sampled points per condition in distribution plots.',
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    out = analyze_offline(
        summary_csv=args.summary_csv,
        trials_csv=args.trials_csv,
        output_dir=args.output_dir,
        dpi=args.dpi,
        max_points=args.max_points,
    )
    print(f'Plots saved to: {out}')


if __name__ == '__main__':
    main()
