"""Evaluate saved predictions and write a transformer-ready comparison table.

The estimator never sees targets. Only this evaluator loads x and s. Standard
rows require all sequences and all 60 time steps; partial runs are rejected.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.predict_benchmarks import benchmark_paths


def mean_and_se(sequence_values):
    values = np.asarray(sequence_values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def score_prediction(source, prediction, require_checked=False):
    source, prediction = Path(source), Path(prediction)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    prediction_hash = hashlib.sha256(prediction.read_bytes()).hexdigest()
    with np.load(source, allow_pickle=False) as data:
        truth = data['x'][:, 1:]
        modes = data['s']
        injection = source.name.startswith('inject_')
        amplitudes = data['a_grid'] if injection else np.array([0.0])
        t_o = int(data['t_o']) if injection else None
    J, T, D = truth.shape
    with np.load(prediction, allow_pickle=False) as saved:
        estimates = saved['x_hat']
        expected = (len(amplitudes), J, T, D) if injection else truth.shape
        if estimates.shape != expected or not np.isfinite(estimates).all():
            raise ValueError(f'{prediction}: expected finite predictions with shape {expected}')
        if 'partial_run' in saved and bool(saved['partial_run']):
            raise ValueError(f'{prediction}: partial run cannot enter the standard table')
        if 'source_sha256' in saved and str(saved['source_sha256']) != source_hash:
            raise ValueError(f'{prediction}: source hash mismatch')
        if 'source_sequence_indices' in saved and not np.array_equal(saved['source_sequence_indices'], np.arange(J)):
            raise ValueError(f'{prediction}: sequence order/subset mismatch')
        if 'start_policy' in saved and str(saved['start_policy']) != 'unknown':
            raise ValueError(f'{prediction}: standard comparison requires unknown start')
        if 'a_grid' in saved and not np.array_equal(saved['a_grid'], amplitudes):
            raise ValueError(f'{prediction}: injection amplitudes mismatch')
        if 'injection_prior_policy' in saved and str(saved['injection_prior_policy']) != 'same':
            raise ValueError(f'{prediction}: injection comparison must retain main prior')
        if require_checked:
            exact = saved['analytic_exact']
            checked = saved['convergence_checked']
            passed = saved['convergence_passed']
            if not np.all(exact | (checked & passed)):
                raise ValueError(f'{prediction}: unchecked numerical estimates')
            status = 'Exact Gaussian' if np.all(exact) else 'Checked quadrature'
            if np.any(exact) and not np.all(exact):
                status = 'Gaussian + checked quadrature'
        else:
            status = 'Submitted predictions'
        pb = saved['p_b'] if 'p_b' in saved else None
        if pb is not None and (pb.shape != expected[:-1] or not np.isfinite(pb).all()
                               or np.any((pb < -1e-12) | (pb > 1 + 1e-12))):
            raise ValueError(f'{prediction}: invalid mode probabilities')
        seconds = float(saved['seconds']) if 'seconds' in saved else None
        source_verified = 'source_sha256' in saved
        implementation_hash = str(saved['implementation_sha256']) if 'implementation_sha256' in saved else None
        if not injection:
            estimates = estimates[None]
            if pb is not None:
                pb = pb[None]
        squared = np.sum((estimates - truth[None]) ** 2, axis=-1)
        rows = []
        for index, amplitude in enumerate(amplitudes):
            mse, se = mean_and_se(squared[index].mean(axis=1))
            row = dict(dataset=source.name, amplitude=float(amplitude) if injection else None,
                       sequences=J, steps=T, mse=mse, mse_se=se,
                       rmse=float(np.sqrt(mse)), status=status)
            if pb is not None:
                row['mode_accuracy'] = float(((pb[index] >= .5) == modes).mean())
            if injection:
                row['injection_time'] = t_o
                row['injection_step_mse'], row['injection_step_mse_se'] = mean_and_se(squared[index, :, t_o-1])
                end = min(T, t_o + 10)
                row['response_window'] = [t_o, end]
                row['response_mse'], row['response_mse_se'] = mean_and_se(squared[index, :, t_o-1:end].mean(axis=1))
                row['delta_mse_vs_zero'], row['delta_mse_vs_zero_se'] = mean_and_se(
                    (squared[index] - squared[0]).mean(axis=1))
            rows.append(row)
    return dict(rows=rows, source_sha256=source_hash, prediction_sha256=prediction_hash,
                source_hash_verified=source_verified, seconds=seconds,
                implementation_sha256=implementation_hash)


def fmt(value, se=None):
    if value is None:
        return '—'
    return f'{value:.6f}' if se is None else f'{value:.6f} ± {se:.6f}'


def write_report(reports, destination):
    destination.mkdir(parents=True, exist_ok=True)
    payload = dict(metric='mean over sequences and time of sum of squared state-coordinate errors',
                   uncertainty='standard error across independent sequence-average errors',
                   starting_mode='unknown; prior P(a)=P(b)=0.5',
                   switch_prior='P(switch)=0.5, uniform time in 15..45; retained for injections',
                   benchmarks=reports)
    (destination / 'benchmark_results.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    lines = ['# Bayesian and transformer benchmark comparison', '',
             f'Completed datasets in this report: **{len(reports)}/9**. Only full datasets are included.', '',
             'MSE is the squared Euclidean state error, summed across the two coordinates, '
             'then averaged over all sequences and all 60 steps. It is twice the per-coordinate MSE. '
             'The ± value is one standard error across independent sequence means; time steps '
             'within a sequence are not treated as independent.', '',
             'Every row uses the committed dataset, unknown initial regime, known system parameters, '
             'and the same single-switch prior. Student-t values are convergence-checked numerical '
             'Bayesian references, not certified exact optima. Gaussian values use the exact history bank. '
             'These are empirical test losses, not analytic expected risks.', '',
             'Transformer cells remain blank until prediction files are supplied. '
             'Do not compare against transformer loss averaged per coordinate without multiplying it by two.', '',
             '## Main benchmarks and validation', '',
             '| Dataset | N | Bayesian MSE ± SE | Transformer MSE ± SE | Transformer − Bayesian | Method |',
             '|---|---:|---:|---:|---:|---|']
    for report in reports:
        if report['dataset'].startswith('inject_'):
            continue
        for row in report['bayesian']['rows']:
            tf = report['transformer']['rows'][0] if report['transformer'] else None
            lines.append(f"| {row['dataset']} | {row['sequences']} | {fmt(row['mse'], row['mse_se'])} | "
                         f"{fmt(tf['mse'], tf['mse_se']) if tf else '—'} | "
                         f"{fmt(tf['mse'] - row['mse']) if tf else '—'} | {row['status']} |")
    lines.extend(['', '## Injection benchmarks', '',
                  'Each amplitude adds a × sqrt(r) at t = 30. The full-horizon MSE is followed by '
                  'the response-window MSE for t = 30..40 (inclusive), which makes the localized '
                  'effect visible. The filter is not told the injection time or magnitude. '
                  'It retains the main switch prior even though these source trajectories do not switch. '
                  'These are robustness tests under an artificial intervention, not a claim of '
                  'optimality for a distribution that models that intervention.', '',
                  '| Dataset | Amplitude | N | Bayesian MSE ± SE | Transformer MSE ± SE | Bayesian t=30..40 MSE | Transformer t=30..40 MSE |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for report in reports:
        if not report['dataset'].startswith('inject_'):
            continue
        for index, row in enumerate(report['bayesian']['rows']):
            tf = report['transformer']['rows'][index] if report['transformer'] else None
            lines.append(f"| {row['dataset']} | {row['amplitude']:g} | {row['sequences']} | "
                         f"{fmt(row['mse'], row['mse_se'])} | {fmt(tf['mse'], tf['mse_se']) if tf else '—'} | "
                         f"{fmt(row['response_mse'])} | {fmt(tf['response_mse']) if tf else '—'} |")
    lines.extend(['', '## Reproduce or add transformer results', '', '```bash',
                  'python scripts/score_benchmarks.py --bayes-dir results/bayes_reference --output-dir reports',
                  '# Add --transformer-dir results/tf_L4 once that directory contains matching .npz files.',
                  '```', '',
                  'Transformer files follow the README prediction contract and must contain all rows '
                  'in original order. Optional source SHA-256 metadata is checked when present. '
                  'The evaluator rejects partial Bayesian runs, mismatched provenance and failed '
                  'numerical checks. The [JSON companion](benchmark_results.json) records hashes, numerical status, runtime, '
                  'mode accuracy, injection-step error, and paired excess MSE versus zero injection.', ''])
    (destination / 'benchmark_results.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bayes-dir', type=Path, default=ROOT / 'results/bayes_reference')
    parser.add_argument('--transformer-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reports')
    parser.add_argument('--allow-partial-suite', action='store_true',
                        help='include only completed full datasets; never partial sequences')
    args = parser.parse_args()
    reports = []
    for source in benchmark_paths(ROOT / 'data', 'all'):
        baseline = args.bayes_dir / source.name
        if not baseline.exists() and args.allow_partial_suite:
            continue
        bayesian = score_prediction(source, baseline, require_checked=True)
        transformer = None
        if args.transformer_dir is not None:
            tf_path = args.transformer_dir / source.name
            if tf_path.exists():
                transformer = score_prediction(source, tf_path)
        reports.append(dict(dataset=source.name, bayesian=bayesian, transformer=transformer))
    if not reports:
        raise ValueError('no completed datasets to score')
    write_report(reports, args.output_dir)
    print(f'Wrote {len(reports)} datasets to {args.output_dir / "benchmark_results.md"}')


if __name__ == '__main__':
    main()
