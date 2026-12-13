# Bayesian and transformer benchmark comparison

Completed datasets in this report: **9/9**. Only full datasets are included.

MSE is the squared Euclidean state error, summed across the two coordinates, then averaged over all sequences and all 60 steps. It is twice the per-coordinate MSE. The ± value is one standard error across independent sequence means; time steps within a sequence are not treated as independent.

Every row uses the committed dataset, unknown initial regime, known system parameters, and the same single-switch prior. Student-t values are convergence-checked numerical Bayesian references, not certified exact optima. Gaussian values use the exact history bank. These are empirical test losses, not analytic expected risks.

Transformer cells remain blank until prediction files are supplied. Do not compare against transformer loss averaged per coordinate without multiplying it by two.

## Main benchmarks and validation

| Dataset | N | Bayesian MSE ± SE | Transformer MSE ± SE | Transformer − Bayesian | Method |
|---|---:|---:|---:|---:|---|
| main_nuinf.npz | 2000 | 0.245661 ± 0.002965 | — | — | Exact Gaussian |
| main_nu3.npz | 2000 | 0.235961 ± 0.003799 | — | — | Checked quadrature |
| main_nu5.npz | 2000 | 0.242583 ± 0.003024 | — | — | Checked quadrature |
| main_nu10.npz | 2000 | 0.249391 ± 0.003558 | — | — | Checked quadrature |
| val.npz | 2000 | 0.250092 ± 0.003810 | — | — | Gaussian + checked quadrature |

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
| inject_nu5.npz | 0 | 500 | 0.256243 ± 0.009653 | — | 0.230421 | — |
| inject_nu5.npz | 1 | 500 | 0.257192 ± 0.009659 | — | 0.235694 | — |
| inject_nu5.npz | 2 | 500 | 0.259830 ± 0.009664 | — | 0.249947 | — |
| inject_nu5.npz | 3 | 500 | 0.263153 ± 0.009669 | — | 0.267810 | — |
| inject_nu5.npz | 5 | 500 | 0.267226 ± 0.009706 | — | 0.289739 | — |
| inject_nu5.npz | 10 | 500 | 0.262315 ± 0.009721 | — | 0.263417 | — |
| inject_nu5.npz | 20 | 500 | 0.258792 ± 0.009671 | — | 0.244270 | — |
| inject_nu10.npz | 0 | 500 | 0.243830 ± 0.006552 | — | 0.222284 | — |
| inject_nu10.npz | 1 | 500 | 0.244781 ± 0.006553 | — | 0.227192 | — |
| inject_nu10.npz | 2 | 500 | 0.247523 ± 0.006559 | — | 0.241694 | — |
| inject_nu10.npz | 3 | 500 | 0.251440 ± 0.006571 | — | 0.262599 | — |
| inject_nu10.npz | 5 | 500 | 0.259002 ± 0.006630 | — | 0.303417 | — |
| inject_nu10.npz | 10 | 500 | 0.255761 ± 0.006710 | — | 0.286665 | — |
| inject_nu10.npz | 20 | 500 | 0.247345 ± 0.006561 | — | 0.241312 | — |

## Reproduce or add transformer results

```bash
python scripts/score_benchmarks.py --bayes-dir results/bayes_reference --output-dir reports
# Add --transformer-dir results/tf_L4 once that directory contains matching .npz files.
```

Transformer files follow the README prediction contract and must contain all rows in original order. Optional source SHA-256 metadata is checked when present. The evaluator rejects partial Bayesian runs, mismatched provenance and failed numerical checks. The [JSON companion](benchmark_results.json) records hashes, numerical status, runtime, mode accuracy, injection-step error, and paired excess MSE versus zero injection.
