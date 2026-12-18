"""Write Bayesian predictions for committed benchmarks; never calculate losses.

Example (from repository root):
  python scripts/predict_benchmarks.py --suite all --output-dir results/bayes_reference

Gaussian files use the exact history bank. Student-t sequences use checked
deterministic quadrature. Read docs/bayesian_formulations.md before full runs.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.bayes_filters import (GridConfig, SwitchPrior, density_grid_filter,
                               gaussian_history_filter, verified_density_filter)

FORMULATION_VERSION = "single-switch-state-filter-v1"
UPSTREAM_COMMIT = "5465600cad3ab64faf1e5807f94b09e1c491b905"


def read_inputs(path, start="unknown", limit=None, steps=None):
    """Read only allowed estimator inputs, metadata, and optional subset labels.

    x, tau and lam are never read. s is accessed only for an explicitly requested
    known-start subset, outside the estimator. Only its first column is retained.
    """
    path = Path(path)
    if start not in {"unknown", "known-a", "known-b"}:
        raise ValueError("invalid starting-mode policy")
    if limit is not None and limit <= 0 or steps is not None and steps <= 0:
        raise ValueError("limit and steps must be positive")
    with np.load(path, allow_pickle=False) as data:
        required = {"y", "A", "c", "nu", "q", "r", "T", "seed", "version"}
        if not required <= set(data.files):
            raise ValueError(f"missing fields: {sorted(required - set(data.files))}")
        shape = data["y"].shape
        if len(shape) != 2 or shape[1] != int(data["T"]):
            raise ValueError("y shape disagrees with T")
        J, T = shape
        indices = np.arange(J)
        if start != "unknown":
            if "s" not in data.files:
                raise ValueError("known-start subset selection requires s[:,0]")
            initial = data["s"][:, 0]
            if initial.shape != (J,) or not np.isin(initial, [0, 1]).all():
                raise ValueError("invalid initial mode labels")
            indices = indices[initial == (0 if start == "known-a" else 1)]
        if limit is not None:
            indices = indices[:limit]
        if not len(indices):
            raise ValueError("requested subset contains no sequences")
        length = T if steps is None else min(T, steps)
        public = {key: np.array(data[key][indices], copy=True) for key in ["y", "A", "c", "nu"]}
        public["y"] = public["y"][:, :length]
        public.update(q=float(data["q"]), r=float(data["r"]))
        if (public["A"].shape != (len(indices), 2, 2, 2)
                or public["c"].shape != (len(indices), 2)
                or public["nu"].shape != (len(indices),)):
            raise ValueError("invalid parameter array shapes")
        injection = path.name.startswith("inject_")
        if injection and not {"t_o", "a_grid"} <= set(data.files):
            raise ValueError("injection file needs t_o and a_grid")
        amplitudes = np.array(data["a_grid"], dtype=float) if injection else np.array([0.0])
        t_o = int(data["t_o"]) if injection else -1
        if injection and (not 1 <= t_o <= T or amplitudes.ndim != 1
                          or not len(amplitudes) or not np.isfinite(amplitudes).all()):
            raise ValueError("invalid injection metadata")
        metadata = dict(
            source_file=path.name, source_seed=int(data["seed"]),
            generator_version=str(data["version"]), source_sequence_indices=indices,
            original_sequences=J, original_steps=T, evaluated_steps=length,
            partial_run=bool(len(indices) != J or length != T),
            start_policy=start, injection=injection, t_o=t_o, a_grid=amplitudes,
        )
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    metadata["source_sha256"] = digest.hexdigest()
    return public, metadata


def predict_public_batch(public, metadata, prior, config=None, check_grid=True,
                         atol=1e-3, rtol=1e-3, mass_tolerance=1e-5,
                         boundary_tolerance=1e-5, progress=False):
    """Predictions only. No targets, hidden paths, losses, or oracle quantities."""
    J, T = public["y"].shape
    amplitudes = metadata["a_grid"]
    F = len(amplitudes)
    shapes = {"x_hat": (F, J, T, 2), "x_pred": (F, J, T, 2),
              "P": (F, J, T, 2, 2), "p_b": (F, J, T),
              "p_switched": (F, J, T), "log_predictive": (F, J, T)}
    output = {name: np.empty(shape) for name, shape in shapes.items()}
    exact = np.empty((F, J), dtype=bool)
    checked = np.empty((F, J), dtype=bool)
    passed = np.empty((F, J), dtype=bool)
    diagnostics = []
    start_time = time.perf_counter()
    for j in range(J):
        for a_index, amplitude in enumerate(amplitudes):
            observations = public["y"][j].copy()
            if metadata["injection"] and metadata["t_o"] <= T:
                observations[metadata["t_o"] - 1] += amplitude * np.sqrt(public["r"])
            arguments = dict(y=observations, A=public["A"][j], c=public["c"][j],
                             q=public["q"], r=public["r"], prior=prior)
            nu = float(public["nu"][j])
            if np.isposinf(nu):
                result = gaussian_history_filter(**arguments)
            elif check_grid:
                result = verified_density_filter(
                    **arguments, nu=nu, config=config, atol=atol, rtol=rtol,
                    mass_tolerance=mass_tolerance, boundary_tolerance=boundary_tolerance)
            else:
                result = density_grid_filter(**arguments, nu=nu, config=config)
            for name in shapes:
                output[name][a_index, j] = getattr(result, name)
            exact[a_index, j] = result.diagnostics["analytic_exact"]
            checked[a_index, j] = result.diagnostics["convergence_checked"]
            passed[a_index, j] = result.diagnostics.get("convergence_passed", False)
            diagnostics.append({"source_sequence_index": int(metadata["source_sequence_indices"][j]),
                                "amplitude": float(amplitude), "nu": "inf" if np.isinf(nu) else nu,
                                **result.diagnostics})
        if progress:
            print(f"{metadata['source_file']}: {j + 1}/{J} sequences predicted", flush=True)
    output.update(seconds=np.float64(time.perf_counter() - start_time),
                  device=np.str_("cpu; sequential sequences; vectorized history/grid operations"),
                  analytic_exact=exact, convergence_checked=checked, convergence_passed=passed)
    if not metadata["injection"]:
        for key in [*shapes, "analytic_exact", "convergence_checked", "convergence_passed"]:
            output[key] = output[key][0]
    output.update({key: np.asarray(value) for key, value in metadata.items()})
    output.update(
        prior_json=np.str_(json.dumps(asdict(prior), sort_keys=True)),
        formulation_version=np.str_(FORMULATION_VERSION),
        upstream_commit=np.str_(UPSTREAM_COMMIT),
        diagnostics_json=np.str_(json.dumps(diagnostics, sort_keys=True, allow_nan=False)),
        noise_model=np.str_("Gaussian process; known variance-normalized Student-t/Gaussian measurement"),
        score_computed=np.bool_(False),
    )
    return output


def benchmark_paths(data_root, suite):
    data_root = Path(data_root)
    paths = []
    for label in ["inf", "3", "5", "10"]:
        if suite in {"main", "all"}:
            paths.append(data_root / "test" / f"main_nu{label}.npz")
        if suite in {"inject", "all"}:
            paths.append(data_root / "test" / f"inject_nu{label}.npz")
    if suite in {"validation", "all"}:
        paths.append(data_root / "val" / "val.npz")
    return paths


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="one committed .npz file")
    group.add_argument("--suite", choices=["main", "inject", "validation", "all"])
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start", choices=["unknown", "known-a", "known-b"], default="unknown")
    parser.add_argument("--switch-probability", type=float, default=0.5)
    parser.add_argument("--first", type=int, default=15)
    parser.add_argument("--last", type=int, default=45)
    parser.add_argument("--injection-prior", choices=["same", "no-switch"], default="same",
                        help="same retains the main prior; no-switch reveals that these sequences never switch")
    parser.add_argument("--grid-points", type=int, default=61)
    parser.add_argument("--grid-half-width", type=float, default=5.0)
    parser.add_argument("--transition-tail", type=float, default=1e-12)
    parser.add_argument("--max-kernel-mib", type=float, default=1024)
    parser.add_argument("--transition-backend", choices=["sparse", "finufft"], default="sparse")
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--mass-tolerance", type=float, default=1e-5)
    parser.add_argument("--boundary-tolerance", type=float, default=1e-5)
    parser.add_argument("--skip-grid-checks", action="store_true",
                        help="diagnostic/smoke runs only; output explicitly remains unverified")
    parser.add_argument("--limit", type=int, help="partial run: first N eligible sequences")
    parser.add_argument("--steps", type=int, help="partial run: observed prefix only")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="inspect inputs and report assumptions without filtering")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = GridConfig(args.grid_points, args.grid_half_width,
                        args.transition_tail, args.max_kernel_mib, args.transition_backend)
    paths = [args.input] if args.input else benchmark_paths(args.data_root, args.suite)
    start_a = {"unknown": 0.5, "known-a": 1.0, "known-b": 0.0}[args.start]
    # Preflight the suite before creating any output files.
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        destination = args.output_dir / path.name
        if destination.exists() and not args.overwrite and not args.dry_run:
            raise FileExistsError(f"{destination}; use a different output directory or --overwrite")
    for path in paths:
        public, metadata = read_inputs(path, args.start, args.limit, args.steps)
        probability = (0.0 if metadata["injection"] and args.injection_prior == "no-switch"
                       else args.switch_probability)
        prior = SwitchPrior(probability, args.first, args.last, start_a)
        metadata["injection_prior_policy"] = args.injection_prior
        summary = dict(file=path.name, sequences=len(public["y"]), steps=public["y"].shape[1],
                       starting_mode=args.start, assumed_switch_probability=probability,
                       amplitudes=metadata["a_grid"].tolist(), score_computed=False)
        print(json.dumps(summary), flush=True)
        if args.dry_run:
            continue
        predictions = predict_public_batch(
            public, metadata, prior, config, check_grid=not args.skip_grid_checks,
            atol=args.atol, rtol=args.rtol, mass_tolerance=args.mass_tolerance,
            boundary_tolerance=args.boundary_tolerance, progress=True)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        destination = args.output_dir / path.name
        temporary = destination.with_name(destination.name + ".partial.npz")
        np.savez_compressed(temporary, **predictions)
        temporary.replace(destination)
        print(f"Saved predictions only: {destination}", flush=True)


if __name__ == "__main__":
    main()
