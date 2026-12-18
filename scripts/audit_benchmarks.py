"""Audit complete prediction files without computing or selecting by loss."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.predict_benchmarks import benchmark_paths


def audit(results_dir, allow_partial=False):
    implementation = hashlib.sha256()
    for name in ['src/bayes_filters.py', 'scripts/predict_benchmarks.py', 'scripts/run_bayes_suite.py']:
        implementation.update((ROOT / name).read_bytes())
    reports = []
    for source in benchmark_paths(ROOT / 'data', 'all'):
        prediction = Path(results_dir) / source.name
        if not prediction.exists() and allow_partial:
            continue
        with np.load(source, allow_pickle=False) as data:
            J, T = data['y'].shape
            injection = source.name.startswith('inject_')
            amplitudes = data['a_grid'] if injection else np.array([0.0])
            gaussian = np.isposinf(data['nu'])
            t_o = int(data['t_o']) if injection else None
        with np.load(prediction, allow_pickle=False) as saved:
            assert str(saved['implementation_sha256']) == implementation.hexdigest(), prediction
            assert str(saved['source_sha256']) == hashlib.sha256(source.read_bytes()).hexdigest(), source
            assert not bool(saved['partial_run'])
            assert str(saved['start_policy']) == 'unknown'
            assert str(saved['injection_prior_policy']) == 'same'
            assert json.loads(str(saved['prior_json'])) == dict(probability=.5, first=15, last=45, start_a=.5)
            assert np.array_equal(saved['source_sequence_indices'], np.arange(J))
            assert np.array_equal(saved['a_grid'], amplitudes)
            prefix = (len(amplitudes), J, T) if injection else (J, T)
            assert saved['x_hat'].shape == prefix + (2,)
            assert saved['P'].shape == prefix + (2, 2)
            for key in ['x_hat', 'x_pred', 'P', 'p_b', 'p_switched', 'log_predictive']:
                assert np.isfinite(saved[key]).all(), (prediction, key)
            for key in ['p_b', 'p_switched']:
                assert saved[key].shape == prefix
                assert saved[key].min() >= -1e-12 and saved[key].max() <= 1 + 1e-12
            covariance = saved['P']
            minimum_eigenvalue = float(np.linalg.eigvalsh(covariance).min())
            assert minimum_eigenvalue >= -1e-10
            assert np.allclose(covariance, np.swapaxes(covariance, -1, -2), atol=1e-12, rtol=0)
            expected_exact = np.broadcast_to(gaussian, prefix[:-1])
            assert np.array_equal(saved['analytic_exact'], expected_exact)
            assert np.all(saved['analytic_exact'] | (saved['convergence_checked'] & saved['convergence_passed']))
            assert np.max(np.abs(saved['p_switched'][..., :14])) < 1e-10
            if injection:
                assert np.allclose(saved['x_hat'][:, :, :t_o-1], saved['x_hat'][0:1, :, :t_o-1],
                                   atol=1e-10, rtol=0), 'future injection changed past estimates'
            diagnostics = json.loads(str(saved['diagnostics_json']))
            assert len(diagnostics) == len(amplitudes) * J
            largest_difference = largest_mass_defect = largest_boundary_mass = 0.0
            grid_counts = Counter()
            for index, record in enumerate(diagnostics):
                assert record['source_sequence_index'] == index // len(amplitudes)
                assert record['amplitude'] == amplitudes[index % len(amplitudes)]
                if record['analytic_exact']:
                    continue
                assert record['convergence_passed']
                for check in ['refinement', 'domain_expansion']:
                    for difference in record[check].values():
                        assert difference['scaled_error'] <= 1
                        largest_difference = max(largest_difference, difference['scaled_error'])
                for domain in [record, record['comparison_diagnostics']]:
                    assert domain['max_mass_defect'] <= record['mass_tolerance']
                    assert domain['max_boundary_mass'] <= record['boundary_tolerance']
                    largest_mass_defect = max(largest_mass_defect, domain['max_mass_defect'])
                    largest_boundary_mass = max(largest_boundary_mass, domain['max_boundary_mass'])
                grid_counts[f"{record['grid_points']} points per axis, half-width {record['grid_half_width']:g}"] += 1
            retries = Counter(len(item) for item in json.loads(str(saved['retry_history_json'])))
            reports.append(dict(dataset=source.name, source_sequences=J, steps=T,
                                amplitudes=amplitudes.tolist(), trajectories=J*len(amplitudes),
                                gaussian_trajectories=int(gaussian.sum()*len(amplitudes)),
                                numerical_trajectories=int((~gaussian).sum()*len(amplitudes)),
                                minimum_covariance_eigenvalue=minimum_eigenvalue,
                                max_scaled_grid_difference=largest_difference,
                                max_mass_defect=largest_mass_defect,
                                max_boundary_mass=largest_boundary_mass,
                                final_grid_counts=dict(grid_counts), retries_by_sequence=dict(retries),
                                prediction_sha256=hashlib.sha256(prediction.read_bytes()).hexdigest(),
                                all_checks_passed=True))
    if not allow_partial:
        assert len(reports) == 9
    return dict(implementation_sha256=implementation.hexdigest(), datasets_completed=len(reports),
                expected_datasets=9, source_sequences=sum(r['source_sequences'] for r in reports),
                trajectory_conditions=sum(r['trajectories'] for r in reports), datasets=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results/bayes_reference')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/numerical_audit.json')
    parser.add_argument('--allow-partial-suite', action='store_true')
    args = parser.parse_args()
    report = audit(args.results_dir, args.allow_partial_suite)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f"Audit passed: {report['datasets_completed']}/9 datasets; "
          f"{report['trajectory_conditions']} trajectory conditions")


if __name__ == '__main__':
    main()
