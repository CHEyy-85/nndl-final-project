# Bayesian and transformer benchmark comparison

We evaluated three four-layer transformers on the same nine datasets. Across 8,000 main test sequences, **width 64 used 25.5% of the width-128 parameters with a 0.45% increase in state MSE**. Width 32 used 6.6% with a 2.05% increase. The test average excludes validation and outlier injections.

## Main test summary

| Model | Parameters | Test MSE | Gap to Bayes | Mode accuracy | Predictions | Scores |
|---|---:|---:|---:|---:|---|---|
| Bayesian reference | — | 0.243399 | — | 86.60% | [bayes_reference](https://github.com/CHEyy-85/nndl-final-project/tree/d108f6e1ea50e3aa5cefbc7f62328a3f781ed675/results/bayes_reference) | In each JSON |
| Width 128 | 803,075 | 0.245279 | +0.77% | 86.38% | [tf_L4](../results/tf_L4/) | [JSON](benchmark_results.json) |
| Width 64 | 204,931 | 0.246387 | +1.23% | 86.26% | [tf_L4_d64](../results/tf_L4_d64/) | [JSON](benchmark_results_d64.json) |
| Width 32 | 53,315 | 0.250299 | +2.83% | 85.73% | [tf_L4_d32](../results/tf_L4_d32/) | [JSON](benchmark_results_d32.json) |

The gap is the percentage increase in MSE over the Bayesian reference. Mode accuracy uses a probability threshold of 0.5 at each step. Each prediction directory contains four main files, four injection files and `val.npz`. Each JSON pairs one transformer width with the same Bayesian results.

All methods know both candidate dynamics matrices, the measurement vector and the noise parameter ν. The initial regime and any switch time are unknown. The transformers learn the single-switch prior from training. The Bayesian reference uses an exact history bank for Gaussian noise and convergence-checked numerical quadrature for Student-t noise. The latter is a numerical approximation.

Each width used one training seed and the same sequence stream for 50,000 updates. Step 49,000 had the lowest validation state MSE in all three runs. The [width study](transformer_width.md) covers paired uncertainty intervals, switch recovery, GPU timings and training commands.

[Summary CSV](width_comparison.csv) · [Outlier CSV](width_injections.csv) · [LaTeX table](transformer_width.tex) · [Figure](../figures/transformer_width.pdf)

## Main benchmarks and validation

State MSE sums squared error over both coordinates and averages over all 60 steps and all sequences. Each ± value gives one standard error across independent sequence means. Each main dataset has 2,000 sequences. The validation set uses the training mixture and serves only for checkpoint selection.

| Dataset | N | Bayesian | Width 128 | Width 64 | Width 32 |
|---|---:|---:|---:|---:|---:|
| `main_nuinf.npz` | 2000 | 0.245661 ± 0.002965 | 0.246964 ± 0.002964 | 0.247733 ± 0.002964 | 0.251236 ± 0.003006 |
| `main_nu3.npz` | 2000 | 0.235961 ± 0.003799 | 0.238867 ± 0.003899 | 0.240567 ± 0.003941 | 0.245326 ± 0.003996 |
| `main_nu5.npz` | 2000 | 0.242583 ± 0.003024 | 0.244383 ± 0.003088 | 0.245512 ± 0.003128 | 0.249045 ± 0.003175 |
| `main_nu10.npz` | 2000 | 0.249391 ± 0.003558 | 0.250903 ± 0.003640 | 0.251736 ± 0.003656 | 0.255590 ± 0.003772 |
| `val.npz` | 2000 | 0.250092 ± 0.003810 | 0.251956 ± 0.003873 | 0.253120 ± 0.003897 | 0.256912 ± 0.004002 |

### Absolute MSE gaps

Each entry is the transformer's MSE minus the Bayesian MSE, computed before rounding.

| Dataset | Bayesian method | Width 128 | Width 64 | Width 32 |
|---|---|---:|---:|---:|
| `main_nuinf.npz` | Exact Gaussian | +0.001303 | +0.002071 | +0.005574 |
| `main_nu3.npz` | Checked quadrature | +0.002906 | +0.004606 | +0.009365 |
| `main_nu5.npz` | Checked quadrature | +0.001800 | +0.002929 | +0.006461 |
| `main_nu10.npz` | Checked quadrature | +0.001513 | +0.002345 | +0.006200 |
| `val.npz` | Gaussian + checked quadrature | +0.001864 | +0.003029 | +0.006820 |

## Injection benchmarks

For each noise setting, we reused the same 500 no-switch trajectories across seven amplitudes. Amplitude $a$ adds $a\sqrt{r}$ to the measurement at step 30. Zero is the unmodified control. All methods retained the main switch prior and received no information about the injection. These experiments measure robustness to an artificial perturbation.

### Response window, steps 30–40

Each entry averages state MSE over the 11 steps starting at the injection. At ν = 3 and amplitude 20, window MSE increased by 6.63% at width 64 and 16.73% at width 32 relative to width 128.

| Dataset | Amplitude | Bayesian | Width 128 | Width 64 | Width 32 |
|---|---:|---:|---:|---:|---:|
| `inject_nuinf.npz` | 0 | 0.212771 | 0.214254 | 0.215167 | 0.218439 |
| `inject_nuinf.npz` | 1 | 0.218153 | 0.219697 | 0.220604 | 0.224269 |
| `inject_nuinf.npz` | 2 | 0.234268 | 0.235320 | 0.236333 | 0.240506 |
| `inject_nuinf.npz` | 3 | 0.262570 | 0.260576 | 0.261360 | 0.265045 |
| `inject_nuinf.npz` | 5 | 0.358482 | 0.327712 | 0.323656 | 0.321039 |
| `inject_nuinf.npz` | 10 | 0.879877 | 0.386800 | 0.342969 | 0.336458 |
| `inject_nuinf.npz` | 20 | 3.322946 | 0.304271 | 0.297991 | 0.293071 |
| `inject_nu3.npz` | 0 | 0.203151 | 0.205093 | 0.207605 | 0.213129 |
| `inject_nu3.npz` | 1 | 0.210343 | 0.211693 | 0.214086 | 0.219057 |
| `inject_nu3.npz` | 2 | 0.227029 | 0.227525 | 0.230244 | 0.234837 |
| `inject_nu3.npz` | 3 | 0.243756 | 0.245120 | 0.249428 | 0.255651 |
| `inject_nu3.npz` | 5 | 0.250333 | 0.260489 | 0.272209 | 0.289452 |
| `inject_nu3.npz` | 10 | 0.222939 | 0.238849 | 0.253639 | 0.284267 |
| `inject_nu3.npz` | 20 | 0.214771 | 0.244731 | 0.260965 | 0.285672 |
| `inject_nu5.npz` | 0 | 0.230421 | 0.230687 | 0.231704 | 0.234474 |
| `inject_nu5.npz` | 1 | 0.235694 | 0.236302 | 0.237458 | 0.240271 |
| `inject_nu5.npz` | 2 | 0.249947 | 0.251013 | 0.252804 | 0.255905 |
| `inject_nu5.npz` | 3 | 0.267810 | 0.270277 | 0.273430 | 0.277605 |
| `inject_nu5.npz` | 5 | 0.289739 | 0.299388 | 0.307922 | 0.319816 |
| `inject_nu5.npz` | 10 | 0.263417 | 0.279612 | 0.292333 | 0.320636 |
| `inject_nu5.npz` | 20 | 0.244270 | 0.277528 | 0.293892 | 0.306866 |
| `inject_nu10.npz` | 0 | 0.222284 | 0.221310 | 0.221688 | 0.224005 |
| `inject_nu10.npz` | 1 | 0.227192 | 0.226110 | 0.226704 | 0.229788 |
| `inject_nu10.npz` | 2 | 0.241694 | 0.240776 | 0.242145 | 0.246302 |
| `inject_nu10.npz` | 3 | 0.262599 | 0.262828 | 0.265107 | 0.270408 |
| `inject_nu10.npz` | 5 | 0.303417 | 0.308378 | 0.312302 | 0.318947 |
| `inject_nu10.npz` | 10 | 0.286665 | 0.296150 | 0.292870 | 0.309370 |
| `inject_nu10.npz` | 20 | 0.241312 | 0.275004 | 0.283015 | 0.286424 |

### Full sequence, steps 1–60

Each entry reports state MSE ± SE over the full trajectory, including the unaffected steps before the injection.

| Dataset | Amplitude | Bayesian | Width 128 | Width 64 | Width 32 |
|---|---:|---:|---:|---:|---:|
| `inject_nuinf.npz` | 0 | 0.240202 ± 0.006515 | 0.241241 ± 0.006537 | 0.242103 ± 0.006505 | 0.245930 ± 0.006722 |
| `inject_nuinf.npz` | 1 | 0.241176 ± 0.006516 | 0.242227 ± 0.006541 | 0.243098 ± 0.006507 | 0.246986 ± 0.006732 |
| `inject_nuinf.npz` | 2 | 0.244154 ± 0.006520 | 0.245128 ± 0.006549 | 0.245992 ± 0.006518 | 0.249973 ± 0.006750 |
| `inject_nuinf.npz` | 3 | 0.249409 ± 0.006548 | 0.249834 ± 0.006571 | 0.250605 ± 0.006543 | 0.254504 ± 0.006771 |
| `inject_nuinf.npz` | 5 | 0.267301 ± 0.006645 | 0.262270 ± 0.006667 | 0.262135 ± 0.006676 | 0.264880 ± 0.006853 |
| `inject_nuinf.npz` | 10 | 0.365786 ± 0.007649 | 0.273146 ± 0.006949 | 0.265816 ± 0.006941 | 0.267776 ± 0.007171 |
| `inject_nuinf.npz` | 20 | 0.832752 ± 0.012860 | 0.257841 ± 0.006750 | 0.257613 ± 0.006763 | 0.259838 ± 0.006916 |
| `inject_nu3.npz` | 0 | 0.221742 ± 0.006406 | 0.223907 ± 0.006605 | 0.225503 ± 0.006612 | 0.231201 ± 0.006707 |
| `inject_nu3.npz` | 1 | 0.223116 ± 0.006410 | 0.225152 ± 0.006616 | 0.226747 ± 0.006628 | 0.232301 ± 0.006719 |
| `inject_nu3.npz` | 2 | 0.226268 ± 0.006420 | 0.228157 ± 0.006639 | 0.229825 ± 0.006657 | 0.235270 ± 0.006746 |
| `inject_nu3.npz` | 3 | 0.229389 ± 0.006435 | 0.231478 ± 0.006664 | 0.233458 ± 0.006695 | 0.239186 ± 0.006785 |
| `inject_nu3.npz` | 5 | 0.230555 ± 0.006464 | 0.234248 ± 0.006696 | 0.237751 ± 0.006780 | 0.245472 ± 0.006883 |
| `inject_nu3.npz` | 10 | 0.225412 ± 0.006432 | 0.230108 ± 0.006697 | 0.234326 ± 0.006825 | 0.244398 ± 0.007034 |
| `inject_nu3.npz` | 20 | 0.223891 ± 0.006393 | 0.231179 ± 0.006686 | 0.235795 ± 0.006865 | 0.244738 ± 0.007128 |
| `inject_nu5.npz` | 0 | 0.256243 ± 0.009653 | 0.257173 ± 0.009774 | 0.258351 ± 0.009878 | 0.262021 ± 0.010021 |
| `inject_nu5.npz` | 1 | 0.257192 ± 0.009659 | 0.258183 ± 0.009785 | 0.259422 ± 0.009895 | 0.263073 ± 0.010037 |
| `inject_nu5.npz` | 2 | 0.259830 ± 0.009664 | 0.260903 ± 0.009798 | 0.262283 ± 0.009919 | 0.265958 ± 0.010050 |
| `inject_nu5.npz` | 3 | 0.263153 ± 0.009669 | 0.264483 ± 0.009805 | 0.266119 ± 0.009940 | 0.269977 ± 0.010054 |
| `inject_nu5.npz` | 5 | 0.267226 ± 0.009706 | 0.269872 ± 0.009812 | 0.272551 ± 0.009982 | 0.277802 ± 0.010053 |
| `inject_nu5.npz` | 10 | 0.262315 ± 0.009721 | 0.266133 ± 0.009850 | 0.269633 ± 0.010008 | 0.277817 ± 0.010182 |
| `inject_nu5.npz` | 20 | 0.258792 ± 0.009671 | 0.265703 ± 0.009802 | 0.269899 ± 0.009927 | 0.275160 ± 0.010136 |
| `inject_nu10.npz` | 0 | 0.243830 ± 0.006552 | 0.244175 ± 0.006544 | 0.244550 ± 0.006555 | 0.247397 ± 0.006620 |
| `inject_nu10.npz` | 1 | 0.244781 ± 0.006553 | 0.245125 ± 0.006548 | 0.245514 ± 0.006563 | 0.248479 ± 0.006631 |
| `inject_nu10.npz` | 2 | 0.247523 ± 0.006559 | 0.247916 ± 0.006552 | 0.248405 ± 0.006574 | 0.251554 ± 0.006650 |
| `inject_nu10.npz` | 3 | 0.251440 ± 0.006571 | 0.252081 ± 0.006562 | 0.252689 ± 0.006592 | 0.256040 ± 0.006677 |
| `inject_nu10.npz` | 5 | 0.259002 ± 0.006630 | 0.260601 ± 0.006639 | 0.261505 ± 0.006669 | 0.265055 ± 0.006730 |
| `inject_nu10.npz` | 10 | 0.255761 ± 0.006710 | 0.258143 ± 0.006702 | 0.258079 ± 0.006734 | 0.263266 ± 0.006854 |
| `inject_nu10.npz` | 20 | 0.247345 ± 0.006561 | 0.254198 ± 0.006587 | 0.256426 ± 0.006677 | 0.259040 ± 0.006701 |

## Reproduce the comparison tables

To recompute the width summaries from the saved predictions, run `python3.11 scripts/compare_widths.py` from the project root. The [width study](transformer_width.md#reproduction) also explains how to regenerate the figure.

To check the full scores, use the [reference scorer at d108f6e](https://github.com/CHEyy-85/nndl-final-project/blob/d108f6e1ea50e3aa5cefbc7f62328a3f781ed675/scripts/score_benchmarks.py) with NumPy and SciPy. These commands write one individual report per width under `runs/reproduced/` and leave the shared comparison intact.

```bash
git fetch origin codex/bayesian-benchmarks
mkdir -p runs/bayes-d108f6e
git archive d108f6e1ea50e3aa5cefbc7f62328a3f781ed675 data scripts src results/bayes_reference | tar -x -C runs/bayes-d108f6e
for method in tf_L4 tf_L4_d64 tf_L4_d32
do
    python3.11 runs/bayes-d108f6e/scripts/score_benchmarks.py \
        --transformer-dir "results/$method" --output-dir "runs/reproduced/$method"
done
```

Each JSON includes all 33 scored rows, file hashes, numerical checks, timing, mode accuracy, injection-step error, response-window uncertainty and excess MSE relative to zero injection. The transformer files lack embedded source hashes, so the scorer reports `source_hash_verified` as `false` for those predictions. We verified all nine source files against the pinned revision separately.
