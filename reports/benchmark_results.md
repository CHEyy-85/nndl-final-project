# Bayesian and transformer benchmark comparison

Completed datasets in this report: **4/9**. Only full datasets are included.

MSE is the squared Euclidean state error, summed across the two coordinates, then averaged over all sequences and all 60 steps. It is twice the per-coordinate MSE. The ± value is one standard error across independent sequence means; time steps within a sequence are not treated as independent.

Every row uses the committed dataset, unknown initial regime, known system parameters, and the same single-switch prior. Student-t values are convergence-checked numerical Bayesian references, not certified exact optima. Gaussian values use the exact history bank. These are empirical test losses, not analytic expected risks.

Transformer cells remain blank until prediction files are supplied. Do not compare against transformer loss averaged per coordinate without multiplying it by two.

## Main benchmarks and validation

| Dataset | N | Bayesian MSE ± SE | Transformer MSE ± SE | Transformer − Bayesian | Method |
|---|---:|---:|---:|---:|---|
| main_nuinf.npz | 2000 | 0.245661 ± 0.002965 | — | — | Exact Gaussian |
| main_nu3.npz | 2000 | 0.235961 ± 0.003799 | — | — | Checked quadrature |

## Injection benchmarks

Each amplitude adds a × sqrt(r) at t = 30. The full-horizon MSE is followed by the response-window MSE for t = 30..40 (inclusive), which makes the localized effect visible. The filter is not told the injection time or magnitude. It retains the main switch prior even though these source trajectories do not switch. These are robustness tests under an artificial intervention, not a claim of optimality for a distribution that models that intervention.

| Dataset | Amplitude | N | Bayesian MSE ± SE | Transformer MSE ± SE | Bayesian t=30..40 MSE | Transformer t=30..40 MSE |
|---|---:|---:|---:|---:|---:|---:|
| inject_nuinf.npz | 0 | 500 | 0.240202 ± 0.006515 | — | 0.212771 | — |
| inject_nuinf.npz | 1 | 500 | 0.241176 ± 0.006516 | — | 0.218153 | — |
| inject_nuinf.npz | 2 | 500 | 0.244154 ± 0.006520 | — | 0.234268 | — |
| inject_nuinf.npz | 3 | 500 | 0.249409 ± 0.006548 | — | 0.262570 | — |
| inject_nuinf.npz | 5 | 500 | 0.267301 ± 0.006645 | — | 0.358482 | — |
| inject_nuinf.npz | 10 | 500 | 0.365786 ± 0.007649 | — | 0.879877 | — |
| inject_nuinf.npz | 20 | 500 | 0.832752 ± 0.012860 | — | 3.322946 | — |
| inject_nu3.npz | 0 | 500 | 0.221742 ± 0.006406 | — | 0.203151 | — |
| inject_nu3.npz | 1 | 500 | 0.223116 ± 0.006410 | — | 0.210343 | — |
| inject_nu3.npz | 2 | 500 | 0.226268 ± 0.006420 | — | 0.227029 | — |
| inject_nu3.npz | 3 | 500 | 0.229389 ± 0.006435 | — | 0.243756 | — |
| inject_nu3.npz | 5 | 500 | 0.230555 ± 0.006464 | — | 0.250333 | — |
| inject_nu3.npz | 10 | 500 | 0.225412 ± 0.006432 | — | 0.222939 | — |
| inject_nu3.npz | 20 | 500 | 0.223891 ± 0.006393 | — | 0.214771 | — |

## Reproduce or add transformer results

```bash
python scripts/score_benchmarks.py --bayes-dir results/bayes_reference --output-dir reports
# Add --transformer-dir results/tf_L4 once that directory contains matching .npz files.
```

Transformer files follow the README prediction contract and must contain all rows in original order. Optional source SHA-256 metadata is checked when present. The evaluator rejects partial Bayesian runs, mismatched provenance and failed numerical checks. The JSON companion records hashes, numerical status, runtime, mode accuracy, injection-step error, and paired excess MSE versus zero injection.
