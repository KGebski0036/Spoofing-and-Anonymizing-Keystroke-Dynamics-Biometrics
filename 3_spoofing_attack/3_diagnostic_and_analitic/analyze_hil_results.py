import argparse
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from settings import ATTACK_RESULTS_DIR


CONDITION_ORDER = ('genuine_playback', 'target_profile', 'other_user', 'dumb_bot')
CONDITION_LABELS_AXIS = {
    'genuine_playback': 'Odtworzenie nagrania\n(próba kontrolna)',
    'target_profile': 'Profil ofiary\n(atak ukierunkowany)',
    'other_user': 'Inny użytkownik\n(zero-effort)',
    'dumb_bot': 'Prosty bot\n(stałe opóźnienie)',
}
CONDITION_LABELS_LEGEND = {
    'genuine_playback': 'Odtworzenie nagrania (próba kontrolna)',
    'target_profile': 'Profil ofiary (atak ukierunkowany)',
    'other_user': 'Inny użytkownik (zero-effort)',
    'dumb_bot': 'Prosty bot (stałe opóźnienie)',
}
HITM_GENUINE_RE = re.compile(r'^genuine_playback_hitm_(\d+)ms$')
HITM_MASKED_ATTACK_RE = re.compile(r'^target_profile_masked_(\d+)ms$')

REQUIRED_TRIAL_FIELDS = {'trial_id', 'condition', 'status'}
VALID_STATUSES = {'completed', 'failed'}
SCORE_COLUMNS = ('score', 'score_delta', 'masked_score')


def is_valid_condition(condition: str) -> bool:
    return (
        condition in CONDITION_ORDER
        or bool(HITM_GENUINE_RE.match(condition))
        or bool(HITM_MASKED_ATTACK_RE.match(condition))
    )


def condition_sort_key(condition: str) -> tuple[int, int, str]:
    if condition == 'genuine_playback':
        return (0, 0, condition)
    match = HITM_GENUINE_RE.match(condition)
    if match:
        return (1, int(match.group(1)), condition)
    if condition == 'target_profile':
        return (2, 0, condition)
    match = HITM_MASKED_ATTACK_RE.match(condition)
    if match:
        return (3, int(match.group(1)), condition)
    if condition == 'other_user':
        return (4, 0, condition)
    if condition == 'dumb_bot':
        return (5, 0, condition)
    return (99, 0, condition)


def ordered_conditions(present_conditions, include_base_missing: bool = False) -> list[str]:
    names = set(present_conditions)
    if include_base_missing:
        names.update(CONDITION_ORDER)
    return sorted(names, key=condition_sort_key)


def condition_axis_label(condition: str) -> str:
    if condition in CONDITION_LABELS_AXIS:
        return CONDITION_LABELS_AXIS[condition]
    match = HITM_GENUINE_RE.match(condition)
    if match:
        return f'Odtworzenie HitM\n(δ={match.group(1)} ms, odmask.)'
    match = HITM_MASKED_ATTACK_RE.match(condition)
    if match:
        return f'Profil zamask.\n(δ={match.group(1)} ms, bez PUF)'
    return condition


def condition_legend_label(condition: str) -> str:
    if condition in CONDITION_LABELS_LEGEND:
        return CONDITION_LABELS_LEGEND[condition]
    match = HITM_GENUINE_RE.match(condition)
    if match:
        return f'Odtworzenie HitM (δ={match.group(1)} ms, odmask.)'
    match = HITM_MASKED_ATTACK_RE.match(condition)
    if match:
        return f'Profil zamaskowany (δ={match.group(1)} ms, bez PUF)'
    return condition


def pl_float(value, decimals=3):
    return f'{value:.{decimals}f}'.replace('.', ',')


def pl_float_formatter(decimals=1):
    def _fmt(value, _pos):
        if abs(value) < 1e-12:
            value = 0.0
        return f'{value:.{decimals}f}'.replace('.', ',')
    return FuncFormatter(_fmt)


def pl_percent_formatter(decimals=0):
    def _fmt(value, _pos):
        return f'{value * 100:.{decimals}f}%'.replace('.', ',')
    return FuncFormatter(_fmt)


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
    """Load and validate all run-* trials (Etap 2 & Etap 3), attaching each run's threshold."""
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
                if not is_valid_condition(condition):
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

                stats = record.get('hitm_unmask_stats')
                if isinstance(stats, dict):
                    record['hitm_mean_mask_ms'] = (
                        np.nan if stats.get('mean_mask_ms') is None
                        else _finite_number(stats['mean_mask_ms'], f'mean_mask_ms in {trials_path}:{line_number}')
                    )
                    record['hitm_p95_mask_ms'] = (
                        np.nan if stats.get('p95_mask_ms') is None
                        else _finite_number(stats['p95_mask_ms'], f'p95_mask_ms in {trials_path}:{line_number}')
                    )
                    record['hitm_max_mask_ms'] = (
                        np.nan if stats.get('max_mask_ms') is None
                        else _finite_number(stats['max_mask_ms'], f'max_mask_ms in {trials_path}:{line_number}')
                    )
                    record['hitm_clamped_inversions'] = int(stats.get('clamped_inversions', 0))
                else:
                    record['hitm_mean_mask_ms'] = np.nan
                    record['hitm_p95_mask_ms'] = np.nan
                    record['hitm_max_mask_ms'] = np.nan
                    record['hitm_clamped_inversions'] = np.nan

                records.append(record)

    if not records:
        raise ValueError(f'No trial records found in {root}.')
    data = pd.DataFrame.from_records(records)
    data['accepted'] = (
        data['status'].eq('completed')
        & data['score'].ge(data['threshold'])
    )
    data['masked_accepted'] = (
        data['status'].eq('completed')
        & data['masked_score'].notna()
        & data['masked_score'].ge(data['threshold'])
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
    grouped = list(data.groupby(['model_id', 'condition'], sort=False))
    grouped.sort(key=lambda item: (item[0][0], condition_sort_key(item[0][1])))

    for (model_id, condition), group in grouped:
        completed = group[group['status'].eq('completed')]
        successes = int(completed['accepted'].sum())
        total = len(completed)
        low, high = wilson_interval(successes, total)

        masked_valid = completed.dropna(subset=['masked_score']) if 'masked_score' in completed else pd.DataFrame()
        masked_total = len(masked_valid)
        masked_successes = int(masked_valid['masked_accepted'].sum()) if masked_total else 0

        mean_mask_series = completed['hitm_mean_mask_ms'].dropna() if 'hitm_mean_mask_ms' in completed else pd.Series(dtype=float)
        inversions_series = completed['hitm_clamped_inversions'].dropna() if 'hitm_clamped_inversions' in completed else pd.Series(dtype=float)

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
            'masked_score_median': masked_valid['masked_score'].median() if masked_total else np.nan,
            'masked_acceptance_fraction': masked_successes / masked_total if masked_total else np.nan,
            'mean_mask_ms_median': mean_mask_series.median() if len(mean_mask_series) else np.nan,
            'clamped_inversions_total': int(inversions_series.sum()) if len(inversions_series) else np.nan,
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
    threshold_val = float(thresholds.median())
    low, high = float(thresholds.min()), float(thresholds.max())
    axis.axhline(
        threshold_val,
        color='#222222',
        linestyle='--',
        linewidth=1.5,
        label=f'Próg decyzyjny EER ({pl_float(threshold_val, 3)})',
    )
    if high > low:
        axis.axhspan(
            low,
            high,
            color='#555555',
            alpha=0.10,
            label=f'Zakres progów EER ({pl_float(low, 3)}–{pl_float(high, 3)})',
        )
    return threshold_val


def plot_score_distributions(data, output_dir, stem, dpi, max_points=350):
    completed = data[data['status'].eq('completed')].dropna(subset=['score'])
    if completed.empty:
        return
    plot_data = completed.copy()
    conds = ordered_conditions(plot_data['condition'].unique(), include_base_missing=False)
    plot_data['condition_label'] = plot_data['condition'].map(condition_axis_label)
    order = [condition_axis_label(name) for name in conds]

    sampled = pd.concat([
        group.sample(n=min(len(group), max_points), random_state=42)
        for _, group in plot_data.groupby('condition', sort=False)
    ])
    sampled['condition_label'] = sampled['condition'].map(condition_axis_label)

    fig_width = max(9.0, 1.55 * len(order))
    fig, axis = plt.subplots(figsize=(fig_width, 5.6))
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
        color='#252525', size=2.0, alpha=0.42, ax=axis,
    )
    _threshold_annotation(axis, plot_data)
    axis.set_xlabel('Wariant eksperymentu')
    axis.set_ylabel('Podobieństwo kosinusowe')
    axis.yaxis.set_major_formatter(pl_float_formatter(1))
    if len(order) > 5:
        axis.tick_params(axis='x', rotation=22)
    axis.legend(frameon=True, loc='upper right')
    axis.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    _save_figure(fig, output_dir, stem, dpi)


def plot_acceptance_rates(data, output_dir, stem, dpi):
    completed = data[data['status'].eq('completed')]
    conds = ordered_conditions(data['condition'].unique(), include_base_missing=True)
    rows = []
    for condition in conds:
        group = completed[completed['condition'].eq(condition)]
        count = len(group)
        accepted = int(group['accepted'].sum())
        low, high = wilson_interval(accepted, count)
        rows.append({
            'condition': condition,
            'label': condition_axis_label(condition),
            'fraction': accepted / count if count else np.nan,
            'low': low,
            'high': high,
            'accepted': accepted,
            'completed': count,
        })
    summary = pd.DataFrame(rows)
    fig_width = max(8.5, 1.5 * len(summary))
    fig, axis = plt.subplots(figsize=(fig_width, 5.2))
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
            axis.text(
                position, min(1.03, row.high + 0.03),
                f'{row.accepted}/{row.completed}', ha='center', va='bottom', fontsize=9.0,
            )
        else:
            axis.text(position, 0.02, 'brak prób', ha='center', va='bottom', fontsize=8.5)
    axis.set_ylim(0, 1.10)
    axis.set_xlabel('Wariant eksperymentu')
    axis.set_ylabel('Wskaźnik akceptacji (zaakceptowane / wszystkie próby)')
    axis.yaxis.set_major_formatter(pl_percent_formatter(0))
    if len(summary) > 5:
        axis.tick_params(axis='x', rotation=22)
    axis.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    _save_figure(fig, output_dir, stem, dpi)


def plot_score_delta(data, output_dir, stem, dpi):
    completed = data[data['status'].eq('completed')].dropna(subset=['score_delta'])
    if completed.empty:
        return
    plot_data = completed.copy()
    conds = ordered_conditions(plot_data['condition'].unique(), include_base_missing=False)
    plot_data['Wariant eksperymentu'] = plot_data['condition'].map(condition_legend_label)
    hue_order = [condition_legend_label(name) for name in conds]

    fig, axis = plt.subplots(figsize=(9.5, 5.2))
    sns.histplot(
        data=plot_data, x='score_delta', hue='Wariant eksperymentu',
        hue_order=hue_order,
        bins='auto', stat='density', common_norm=False, element='step',
        fill=True, alpha=0.20, kde=len(plot_data) >= 2, palette='colorblind', ax=axis,
    )
    axis.axvline(0, color='#222222', linestyle='--', linewidth=1.3)
    axis.set_xlabel('Zmiana wyniku score_delta (odebrane − zamierzone podobieństwo kosinusowe)')
    axis.set_ylabel('Gęstość prawdopodobieństwa')
    axis.xaxis.set_major_formatter(pl_float_formatter(3))
    axis.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    _save_figure(fig, output_dir, stem, dpi)


def plot_hitm_defense_tradeoff(data, output_dir, stem, dpi):
    """Generuje wykres kompromisu obrony Etapu 3 (FNMR vs IPR w funkcji delta_max)."""
    completed = data[data['status'].eq('completed')]
    deltas = set()
    for condition in completed['condition'].unique():
        m1 = HITM_GENUINE_RE.match(condition)
        m2 = HITM_MASKED_ATTACK_RE.match(condition)
        if m1:
            deltas.add(int(m1.group(1)))
        if m2:
            deltas.add(int(m2.group(1)))
    if not deltas:
        return

    ordered_deltas = sorted(deltas)
    all_x = [0] + ordered_deltas

    gen_unmasked = ([], [], [])
    gen_masked = ([], [], [])
    atk_ipr = ([], [], [])

    def _append_rate(bucket, group_df, col='accepted'):
        if len(group_df):
            acc = int(group_df[col].sum())
            lo, hi = wilson_interval(acc, len(group_df))
            bucket[0].append(acc / len(group_df))
            bucket[1].append(lo)
            bucket[2].append(hi)
        else:
            bucket[0].append(np.nan)
            bucket[1].append(np.nan)
            bucket[2].append(np.nan)

    for delta in all_x:
        g_cond = 'genuine_playback' if delta == 0 else f'genuine_playback_hitm_{delta}ms'
        g_df = completed[completed['condition'].eq(g_cond)]
        _append_rate(gen_unmasked, g_df, 'accepted')

        if delta == 0:
            _append_rate(gen_masked, g_df, 'accepted')
        else:
            gm_df = g_df.dropna(subset=['masked_score']) if 'masked_score' in g_df else pd.DataFrame()
            _append_rate(gen_masked, gm_df, 'masked_accepted')

        a_cond = 'target_profile' if delta == 0 else f'target_profile_masked_{delta}ms'
        a_df = completed[completed['condition'].eq(a_cond)]
        _append_rate(atk_ipr, a_df, 'accepted')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    colors = sns.color_palette('colorblind', n_colors=3)

    def _plot_series(ax, xs, bucket, label, color, marker, linestyle='-'):
        valid = [(x, y, lo, hi) for x, y, lo, hi in zip(xs, bucket[0], bucket[1], bucket[2]) if not np.isnan(y)]
        if not valid:
            return
        vx, vy, vlo, vhi = zip(*valid)
        ax.errorbar(
            vx, vy,
            yerr=[[max(0.0, y - lo) for y, lo in zip(vy, vlo)],
                  [max(0.0, hi - y) for y, hi in zip(vy, vhi)]],
            label=label, color=color, marker=marker, linestyle=linestyle,
            linewidth=1.8, markersize=6, capsize=4,
        )

    _plot_series(ax1, all_x, gen_unmasked, 'Użytkownik uprawniony (po odmaskowaniu PUF)', colors[0], 'o')
    _plot_series(ax1, all_x, gen_masked, 'Użytkownik uprawniony (strumień zamaskowany, bez PUF)', colors[2], 's', '--')
    _plot_series(ax1, all_x, atk_ipr, 'Atak spoofing IPR (profil z ruchu zamaskowanego)', colors[1], '^')

    ax1.set_xticks(all_x)
    ax1.set_xticklabels(['0\n(baza)'] + [str(d) for d in ordered_deltas])
    ax1.set_ylim(-0.04, 1.08)
    ax1.set_xlabel(r'Maksymalna amplituda maski $\delta_{\max}$ [ms]')
    ax1.set_ylabel('Wskaźnik akceptacji (95% PU Wilsona)')
    ax1.yaxis.set_major_formatter(pl_percent_formatter(0))
    ax1.legend(frameon=True, loc='best', fontsize=8.2)
    ax1.grid(True, alpha=0.25)

    # Panel 2: Porównanie rozkładu podobieństwa przed i po odmaskowaniu PUF
    cmp_rows = []
    for delta in ordered_deltas:
        g_df = completed[completed['condition'].eq(f'genuine_playback_hitm_{delta}ms')]
        for _, row in g_df.iterrows():
            if pd.notna(row.get('score')):
                cmp_rows.append({'delta': f'{delta} ms', 'Strumień': 'Po odmaskowaniu (z PUF)', 'score': row['score']})
            if pd.notna(row.get('masked_score')):
                cmp_rows.append({'delta': f'{delta} ms', 'Strumień': 'Przed odmaskowaniem (bez PUF)', 'score': row['masked_score']})

    if cmp_rows:
        df_cmp = pd.DataFrame(cmp_rows)
        sns.boxplot(
            data=df_cmp, x='delta', y='score', hue='Strumień',
            palette=[colors[0], colors[2]], width=0.55, ax=ax2,
        )
        _threshold_annotation(ax2, completed)
        ax2.set_xlabel(r'Maksymalna amplituda maski $\delta_{\max}$ [ms]')
        ax2.set_ylabel('Podobieństwo kosinusowe')
        ax2.yaxis.set_major_formatter(pl_float_formatter(2))
        ax2.legend(frameon=True, loc='best', fontsize=8.2)
        ax2.grid(axis='y', alpha=0.25)
    else:
        ax2.set_visible(False)

    fig.tight_layout()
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
        'font.size': 10,
        'axes.labelsize': 10.5,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 8.5,
        'legend.title_fontsize': 9.5,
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
        plot_hitm_defense_tradeoff(subset, output, f'04_hitm_defense_tradeoff{suffix}', dpi)

        base_subset = subset[subset['condition'].isin(CONDITION_ORDER)]
        if not base_subset.empty and len(base_subset) < len(subset):
            plot_score_distributions(base_subset, output, f'01_score_distributions_base{suffix}', dpi, max_points)
            plot_acceptance_rates(base_subset, output, f'02_acceptance_rates_base{suffix}', dpi)
            plot_score_delta(base_subset, output, f'03_score_delta_distribution_base{suffix}', dpi)
    return data, summary, output


def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Plot and summarize HIL attack & HitM defense trials from run-* folders.'
    )
    parser.add_argument(
        '--results-dir', type=Path, default=ATTACK_RESULTS_DIR,
        help='Parent directory containing run-* folders (default: 3_spoofing_attack/attack_results).',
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