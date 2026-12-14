# Bayesian and transformer benchmark comparison

Completed datasets in this report: **9/9**. Only full datasets are included.

MSE is the squared Euclidean state error, summed across the two coordinates, then averaged over all sequences and all 60 steps. It is twice the per-coordinate MSE. The ± value is one standard error across independent sequence means; time steps within a sequence are not treated as independent.

Every row uses the committed dataset, unknown initial regime, known system parameters, and the same single-switch prior. Student-t values are convergence-checked numerical Bayesian references, not certified exact optima. Gaussian values use the exact history bank. These are empirical test losses, not analytic expected risks.

The [four-layer transformer](../results/tf_L4/) uses the checkpoint with the lowest validation MSE, at step 49,000 of 50,000. We used the validation set to select the checkpoint.

Across the 8,000 main test sequences, transformer MSE was **0.245279** and Bayesian reference MSE was **0.243399**, a relative gap of **+0.77%**. This average excludes validation and injection runs.

## Main benchmarks and validation

| Dataset | N | Bayesian MSE ± SE | Transformer MSE ± SE | Transformer − Bayesian | Method |
|---|---:|---:|---:|---:|---|
| main_nuinf.npz | 2000 | 0.245661 ± 0.002965 | 0.246964 ± 0.002964 | 0.001303 | Exact Gaussian |
| main_nu3.npz | 2000 | 0.235961 ± 0.003799 | 0.238867 ± 0.003899 | 0.002906 | Checked quadrature |
| main_nu5.npz | 2000 | 0.242583 ± 0.003024 | 0.244383 ± 0.003088 | 0.001800 | Checked quadrature |
| main_nu10.npz | 2000 | 0.249391 ± 0.003558 | 0.250903 ± 0.003640 | 0.001513 | Checked quadrature |
| val.npz | 2000 | 0.250092 ± 0.003810 | 0.251956 ± 0.003873 | 0.001864 | Gaussian + checked quadrature |

## Injection benchmarks

Each amplitude adds a × sqrt(r) at t = 30. The full-horizon MSE is followed by the response-window MSE for t = 30..40 (inclusive), which makes the localized effect visible. The filter is not told the injection time or magnitude. It retains the main switch prior even though these source trajectories do not switch. These are robustness tests under an artificial intervention, not a claim of optimality for a distribution that models that intervention.

| Dataset | Amplitude | N | Bayesian MSE ± SE | Transformer MSE ± SE | Bayesian t=30..40 MSE | Transformer t=30..40 MSE |
|---|---:|---:|---:|---:|---:|---:|
| inject_nuinf.npz | 0 | 500 | 0.240202 ± 0.006515 | 0.241241 ± 0.006537 | 0.212771 | 0.214254 |
| inject_nuinf.npz | 1 | 500 | 0.241176 ± 0.006516 | 0.242227 ± 0.006541 | 0.218153 | 0.219697 |
| inject_nuinf.npz | 2 | 500 | 0.244154 ± 0.006520 | 0.245128 ± 0.006549 | 0.234268 | 0.235320 |
| inject_nuinf.npz | 3 | 500 | 0.249409 ± 0.006548 | 0.249834 ± 0.006571 | 0.262570 | 0.260576 |
| inject_nuinf.npz | 5 | 500 | 0.267301 ± 0.006645 | 0.262270 ± 0.006667 | 0.358482 | 0.327712 |
| inject_nuinf.npz | 10 | 500 | 0.365786 ± 0.007649 | 0.273146 ± 0.006949 | 0.879877 | 0.386800 |
| inject_nuinf.npz | 20 | 500 | 0.832752 ± 0.012860 | 0.257841 ± 0.006750 | 3.322946 | 0.304271 |
| inject_nu3.npz | 0 | 500 | 0.221742 ± 0.006406 | 0.223907 ± 0.006605 | 0.203151 | 0.205093 |
| inject_nu3.npz | 1 | 500 | 0.223116 ± 0.006410 | 0.225152 ± 0.006616 | 0.210343 | 0.211693 |
| inject_nu3.npz | 2 | 500 | 0.226268 ± 0.006420 | 0.228157 ± 0.006639 | 0.227029 | 0.227525 |
| inject_nu3.npz | 3 | 500 | 0.229389 ± 0.006435 | 0.231478 ± 0.006664 | 0.243756 | 0.245120 |
| inject_nu3.npz | 5 | 500 | 0.230555 ± 0.006464 | 0.234248 ± 0.006696 | 0.250333 | 0.260489 |
| inject_nu3.npz | 10 | 500 | 0.225412 ± 0.006432 | 0.230108 ± 0.006697 | 0.222939 | 0.238849 |
| inject_nu3.npz | 20 | 500 | 0.223891 ± 0.006393 | 0.231179 ± 0.006686 | 0.214771 | 0.244731 |
| inject_nu5.npz | 0 | 500 | 0.256243 ± 0.009653 | 0.257173 ± 0.009774 | 0.230421 | 0.230687 |
| inject_nu5.npz | 1 | 500 | 0.257192 ± 0.009659 | 0.258183 ± 0.009785 | 0.235694 | 0.236302 |
| inject_nu5.npz | 2 | 500 | 0.259830 ± 0.009664 | 0.260903 ± 0.009798 | 0.249947 | 0.251013 |
| inject_nu5.npz | 3 | 500 | 0.263153 ± 0.009669 | 0.264483 ± 0.009805 | 0.267810 | 0.270277 |
| inject_nu5.npz | 5 | 500 | 0.267226 ± 0.009706 | 0.269872 ± 0.009812 | 0.289739 | 0.299388 |
| inject_nu5.npz | 10 | 500 | 0.262315 ± 0.009721 | 0.266133 ± 0.009850 | 0.263417 | 0.279612 |
| inject_nu5.npz | 20 | 500 | 0.258792 ± 0.009671 | 0.265703 ± 0.009802 | 0.244270 | 0.277528 |
| inject_nu10.npz | 0 | 500 | 0.243830 ± 0.006552 | 0.244175 ± 0.006544 | 0.222284 | 0.221310 |
| inject_nu10.npz | 1 | 500 | 0.244781 ± 0.006553 | 0.245125 ± 0.006548 | 0.227192 | 0.226110 |
| inject_nu10.npz | 2 | 500 | 0.247523 ± 0.006559 | 0.247916 ± 0.006552 | 0.241694 | 0.240776 |
| inject_nu10.npz | 3 | 500 | 0.251440 ± 0.006571 | 0.252081 ± 0.006562 | 0.262599 | 0.262828 |
| inject_nu10.npz | 5 | 500 | 0.259002 ± 0.006630 | 0.260601 ± 0.006639 | 0.303417 | 0.308378 |
| inject_nu10.npz | 10 | 500 | 0.255761 ± 0.006710 | 0.258143 ± 0.006702 | 0.286665 | 0.296150 |
| inject_nu10.npz | 20 | 500 | 0.247345 ± 0.006561 | 0.254198 ± 0.006587 | 0.241312 | 0.275004 |

## Reproduce the comparison tables

The [Bayesian predictions and scorer](https://github.com/CHEyy-85/nndl-final-project/tree/d108f6e1ea50e3aa5cefbc7f62328a3f781ed675) come from commit `d108f6e`. From the repository root, use Git to extract that revision under `runs/` and score the saved transformer predictions. The scorer needs NumPy and SciPy.

```bash
git fetch origin codex/bayesian-benchmarks
mkdir -p runs/bayes-d108f6e
git archive d108f6e1ea50e3aa5cefbc7f62328a3f781ed675 data scripts src results/bayes_reference | tar -x -C runs/bayes-d108f6e
python3.11 runs/bayes-d108f6e/scripts/score_benchmarks.py --transformer-dir results/tf_L4 --output-dir runs/reproduced
```

The [JSON companion](benchmark_results.json) records hashes, numerical status, runtime, mode accuracy, injection-step error and paired excess MSE versus zero injection. The transformer files lack embedded source hashes, so the scorer sets their `source_hash_verified` flags to `false`. We separately verified that all nine source files match the benchmark revision.
