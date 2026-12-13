"""Resumable full benchmark predictions, parallelized over sequences.

Each checkpoint contains all amplitudes for one sequence. Numerical failures
are retried at finer/larger grids, using observations and diagnostics only.
No true states are loaded here; score_benchmarks.py is the separate evaluator.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.predict_benchmarks import benchmark_paths, predict_public_batch, read_inputs
from src.bayes_filters import ConvergenceError, GridConfig, SwitchPrior


def atomic_save(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.npz')
    np.savez_compressed(temporary, **values)
    temporary.replace(path)


def run_sequence(job):
    path, public, metadata, backend, fingerprint = job
    start = time.perf_counter()
    attempts = []
    for points, half_width in [(61, 5.0), (81, 6.0), (111, 6.0), (151, 8.0), (191, 10.0)]:
        try:
            result = predict_public_batch(
                public, metadata, SwitchPrior(),
                config=GridConfig(points, half_width, max_kernel_mib=4096,
                                  transition_backend=backend))
            result['seconds'] = np.float64(time.perf_counter() - start)
            result['retry_history_json'] = np.str_(json.dumps(attempts))
            result['run_fingerprint'] = np.str_(fingerprint)
            atomic_save(path, result)
            return path.name, float(result['seconds']), len(attempts)
        except ConvergenceError as error:
            attempts.append({'points': points, 'half_width': half_width, 'error': str(error)})
    raise ConvergenceError(f"{path}: all grids failed: {attempts}")


def merge_checkpoints(paths, metadata, output_path, elapsed, workers, fingerprint):
    arrays = {key: [] for key in ['x_hat', 'x_pred', 'P', 'p_b', 'p_switched',
                                'log_predictive', 'analytic_exact',
                                'convergence_checked', 'convergence_passed']}
    diagnostics, retries, compute_seconds = [], [], 0.0
    axis = 1 if metadata['injection'] else 0
    for path in paths:
        with np.load(path, allow_pickle=False) as item:
            if str(item['run_fingerprint']) != fingerprint:
                raise ValueError(f'incompatible checkpoint: {path}')
            for key in arrays:
                arrays[key].append(item[key])
            diagnostics.extend(json.loads(str(item['diagnostics_json'])))
            retries.append(json.loads(str(item['retry_history_json'])))
            compute_seconds += float(item['seconds'])
    result = {key: np.concatenate(value, axis=axis) for key, value in arrays.items()}
    result.update({key: np.asarray(value) for key, value in metadata.items()})
    result.update(seconds=np.float64(elapsed), sequence_compute_seconds=np.float64(compute_seconds),
                  device=np.str_(f'cpu; {workers} processes; sequential trajectories per worker'),
                  diagnostics_json=np.str_(json.dumps(diagnostics, allow_nan=False)),
                  retry_history_json=np.str_(json.dumps(retries)),
                  prior_json=np.str_(json.dumps(asdict(SwitchPrior()), sort_keys=True)),
                  run_fingerprint=np.str_(fingerprint), score_computed=np.bool_(False))
    atomic_save(output_path, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/bayes_reference')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--backend', choices=['sparse', 'finufft'], default='finufft')
    parser.add_argument('--suite', choices=['main', 'inject', 'validation', 'all'], default='all')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    # Constrain BLAS inside each worker to avoid oversubscribing the machine.
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS']:
        os.environ[key] = '1'
    code_hash = hashlib.sha256()
    for name in ['src/bayes_filters.py', 'scripts/predict_benchmarks.py', 'scripts/run_bayes_suite.py']:
        code_hash.update((ROOT / name).read_bytes())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for source in benchmark_paths(ROOT / 'data', args.suite):
            start = time.perf_counter()
            public, metadata = read_inputs(source)
            metadata['injection_prior_policy'] = 'same'
            fingerprint = hashlib.sha256((code_hash.hexdigest() + metadata['source_sha256']
                                           + args.backend).encode()).hexdigest()
            metadata['implementation_sha256'] = code_hash.hexdigest()
            destination = args.output_dir / source.name
            if destination.exists():
                with np.load(destination, allow_pickle=False) as previous:
                    if str(previous['run_fingerprint']) != fingerprint:
                        raise ValueError(f'incompatible existing output: {destination}')
                print(f'{source.name}: complete output already present', flush=True)
                continue
            J = len(public['y'])
            paths, futures = [], {}
            checkpoint_dir = args.output_dir / 'checkpoints' / source.stem
            for j in range(J):
                path = checkpoint_dir / f'{j:05d}.npz'
                paths.append(path)
                if path.exists():
                    with np.load(path, allow_pickle=False) as previous:
                        if str(previous['run_fingerprint']) != fingerprint:
                            raise ValueError(f'incompatible checkpoint: {path}')
                    continue
                single = {k: v[j:j+1] if k in ['y', 'A', 'c', 'nu'] else v
                          for k, v in public.items()}
                meta = dict(metadata, source_sequence_indices=np.array([j]), partial_run=True)
                future = pool.submit(run_sequence, (path, single, meta, args.backend, fingerprint))
                futures[future] = j
            completed = J - len(futures)
            print(f'{source.name}: {completed}/{J} restored; {len(futures)} pending', flush=True)
            for future in as_completed(futures):
                _, seconds, retries = future.result()
                completed += 1
                if completed % 25 == 0 or completed == J or retries:
                    print(f'{source.name}: {completed}/{J}; last={seconds:.2f}s retries={retries}', flush=True)
            merge_checkpoints(paths, metadata, destination, time.perf_counter() - start,
                              args.workers, fingerprint)
            print(f'Saved {destination}', flush=True)


if __name__ == '__main__':
    main()
