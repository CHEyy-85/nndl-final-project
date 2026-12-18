# How much width does the filter need?

**Width 64 used 25.5% of the original parameters with a 0.45% increase in test MSE.** At width 32 the increase was 2.05%. Larger differences appeared in the response to large outliers under heavy-tailed noise.

[LaTeX table](transformer_width.tex) · [Vector figure](../figures/transformer_width.pdf) · [Main scores](width_comparison.csv) · [Injection scores](width_injections.csv) · [GPU timing](width_timing.csv)

| Width | Parameters | Share | Test MSE | Change vs. 128 (95% CI) | Gap to Bayesian MSE | Mode accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 803,075 | 100% | 0.245279 | Reference | +0.77% | 86.38% |
| 64 | 204,931 | 25.52% | 0.246387 | +0.45% (0.36–0.54%) | +1.23% | 86.26% |
| 32 | 53,315 | 6.64% | 0.250299 | +2.05% (1.88–2.22%) | +2.83% | 85.73% |

We summed squared error over the two state coordinates and averaged over all 60 steps and 8,000 test sequences. Each noise setting contributed 2,000 sequences. The [Bayesian reference](benchmark_results.md) averaged 0.243399 using exact Gaussian filtering and convergence-checked numerical integration for Student-t noise. Validation and injection data were scored separately.

![Paired increases in main test MSE and responses to outliers at three transformer widths](../figures/transformer_width.png)

## Where width mattered

| Width | Gaussian MSE | ν = 3 | ν = 5 | ν = 10 | First five steps from switch | ν = 3, 20σ outlier |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.246964 | 0.238867 | 0.244383 | 0.250903 | 0.296118 | 0.244731 |
| 64 | 0.247733 | 0.240567 | 0.245512 | 0.251736 | 0.298387 | 0.260965 |
| 32 | 0.251236 | 0.245326 | 0.249045 | 0.255590 | 0.303563 | 0.285672 |

- **Switches.** Across the 4,110 main trajectories with a switch, MSE over the switch step and the next four increased by 0.77% at width 64 and 2.51% at width 32 relative to width 128.
- **Outliers.** The last column measures MSE over steps 30–40 after adding $20\sqrt{r}$ to the observation at step 30 on 500 separate trajectories with no switch. At ν = 3, MSE in this window increased by 6.63% and 16.73% relative to width 128. The same trajectories without injection had window MSEs of 0.20509, 0.20761 and 0.21313 at widths 128, 64 and 32. This is an artificial stress test. Under Gaussian noise at the same amplitude, the ordering reversed (0.30427, 0.29799 and 0.29307).
- **Inference.** At batch size 256, median time per 60-step sequence fell from 8.64 μs to 5.05 μs and 3.66 μs. Single-sequence latency was similar at 0.646, 0.654 and 0.666 ms. We measured FP32 forward passes on the RTX 5070 Ti with inputs already on the GPU. After 20 warmup passes, we rotated model order for 21 synchronized rounds, timing one single request or ten batches per round. The two smaller models trained concurrently, so we omit training-speed comparisons.

## Controlled comparison

We trained each width from scratch. All three [models](../src/transformer.py) have four causal blocks and four attention heads. Width $d$ sets the per-head dimension to $d/4$ and the feed-forward hidden dimension to $4d$. Including the learned positions and both output heads, the trainable parameter count is $48d^2+130d+3$. Each step predicts the current state and regime from observations up to that step and the known system parameters.

We used seed 10000, the same simulated sequence stream, the full switching and noise mixture, and the same [AdamW schedule and loss](../README.md#10-training-and-resuming). Each run trained for 50,000 updates of 256 sequences (12.8 million draws) with BF16 mixed precision. We selected the lowest state MSE on the shared 2,000-sequence validation set, checked every 1,000 steps. All three minima occurred at step 49,000. Re-scoring the exported predictions gave validation MSEs of 0.251956, 0.253120 and 0.256912 in order of decreasing width.

The intervals use the 2.5th and 97.5th percentiles from 2,000 paired bootstrap samples (seed 4810). We resampled whole sequences within each noise setting, kept rows paired across models, then recomputed the percent change in mean MSE. **One training seed per width limits these intervals to test-sample variation.** This exploratory comparison reuses the existing benchmarks. Independent training seeds would test how reliably the differences reproduce.

## Reproduction

Run the following from the project root with the [saved predictions](../results/). The plot requires Matplotlib.

```sh
python3.11 scripts/compare_widths.py
python3.11 scripts/plot_widths.py
```

To retrain on Windows, run these PowerShell commands from a full checkout with fresh run directories. The trainer defaults to four layers, four heads, seed 10000, 50,000 updates of 256 and validation every 1,000 updates. The original model uses the same settings with width 128 in `runs/full_rtx`.

```powershell
py -3.11 scripts/run_rtx.py --check-only
$python = ".\.venv-rtx\Scripts\python.exe"
foreach ($width in 64, 32) {
    $run = "runs/full_L4_d$width"
    & $python scripts/train_transformer.py $run --setting full --device cuda --precision bf16 `
        --d-model $width --val-grid --save-at 5000 10000 25000 50000
}
```

To check new predictions against the published ones, use the full checkout with the selected checkpoints under `runs/`. Export to a fresh directory for each width. The example below keeps the new width-64 predictions separate from [the saved ones](../results/tf_L4_d64/). For width 32 substitute `full_L4_d32` in both paths.

```sh
python3.11 scripts/eval_transformer.py runs/full_L4_d64/best.pt --device cpu --export-dir runs/full_L4_d64/predictions --include-val
```

To time all three models with their `best.pt` files on the same GPU, run `.\.venv-rtx\Scripts\python.exe scripts/time_widths.py` on the RTX PC. To include the table in a paper that loads `booktabs`, use `\input{reports/transformer_width.tex}`.
