# nndl-final-project
In-Context Learning of Robust Filters with Transformers for Linear Dynamical Systems

[Bayesian and transformer benchmarks](reports/benchmark_results.md) · [Transformer width study](reports/transformer_width.md)

---

## Data contract

Every track reads data in this format, and every method writes its predictions in the format below. If you need to change something here, change it in this README first and tell the others, so that the generator, the filters, the transformer and the evaluation all stay in step.

### 1. The model

Each sequence has a 2-D state, a scalar observation, $T = 60$ steps, two candidate dynamics $A_a, A_b$, and at most one switch between them.

```math
\begin{aligned}
x_0 &\sim \mathcal N(0, I_2), \qquad x_t = A_{s_t}\, x_{t-1} + w_t, \qquad w_t \sim \mathcal N(0,\, q I_2), \\
y_t &= c^\top x_t + v_t, \qquad v_t = \sqrt{r_\nu}\,\frac{\varepsilon_t}{\sqrt{\lambda_t}}, \qquad \varepsilon_t \sim \mathcal N(0,1), \qquad \lambda_t \sim \mathrm{Gamma}\!\left(\tfrac{\nu}{2},\ \text{rate}\ \tfrac{\nu}{2}\right), \\
r_\nu &= r\,\frac{\nu - 2}{\nu} \quad\Longrightarrow\quad \mathrm{Var}(v_t) = r \ \text{ for every } \nu \quad (\text{fixed variance}).
\end{aligned}
```

The constants are $q = 0.05$ and $r = 0.1$, the same for every sequence. When $\nu = \infty$, $\lambda_t \equiv 1$ and $r_\infty = r$.

**Conventions that everyone must follow:**

- **Mode $s_t$ produces $x_t$.** So step $t$ predicts with $A_{s_t}$.
- **$r$ always means the noise variance.** Every Student-$t$ computation uses the squared scale $r_\nu = r(\nu-2)/\nu$. Functions take $r$ as an argument and convert it to $r_\nu$ inside. Using $r$ where $r_\nu$ belongs is the most likely bug: at $\nu = 3$ it makes the assumed core $3\times$ too wide.
- **numpy's Gamma takes a scale, not a rate.** Draw $\lambda$ with `rng.gamma(nu/2, 2/nu)`.
- **$y$ is never clipped or normalised.** The outliers are what the methods have to handle.

### 2. Sampling one sequence

| Ingredient | Distribution |
|---|---|
| $A_a$, $A_b$ | Each mode is a damped rotation $\rho R(\phi)$: damping $\rho \sim U[0.8, 0.98]$, rotation per step $\phi \sim U[0^\circ, 60^\circ]$, drawn independently for the two modes and redrawn until $\lvert\phi_a - \phi_b\rvert \ge 30^\circ$. Trajectories are smooth (no sign flips), the history matters, and the two modes differ enough that a switch is detectable within a few steps. The outline PDF gives the numbers behind this choice. |
| $c$ | A random unit vector, fixed within the sequence. |
| Starting mode $s_1$ | $a$ or $b$, with probability 1/2 each. |
| Switch | No switch with probability 1/2. Otherwise $\tau \sim U\{15, \dots, 45\}$ (31 values), with $s_t = s_1$ for $t < \tau$ and $s_t$ the other mode for $t \ge \tau$. |
| $\nu$, in training | $u = 1/\nu$ is $0$ (Gaussian) with probability 0.2, and $u \sim U[0, 1/3]$ otherwise. So $\nu \in [3, \infty)$. |
| $\nu$, in test sets | Fixed per file: $\nu \in \{3, 5, 10, \infty\}$. |

Under this prior there are four equally likely cases: stay in $a$, stay in $b$, $a \to b$ and $b \to a$. $P(\text{no switch}) = 1/2$ and $P(\text{switch at a given } \tau) = 1/62$. The hazard is $h_t = \frac{1/62}{1 - (t-15)/62}$ for $t \in \{15, \dots, 45\}$ and $0$ otherwise. Filters can encode this prior using $h_t$, or directly in full-history prior weights. Do not multiply the hazard into weights that already contain the full switch-time prior.

### 3. Arrays: names, shapes, indexing

A batch of $J$ sequences is a dict, saved as an `.npz` file with exactly these keys:

| Key | Shape | dtype | Meaning |
|---|---|---|---|
| `y` | `(J, T)` | float64 | `y[:, k]` $= y_{k+1}$ |
| `x` | `(J, T+1, 2)` | float64 | `x[:, k]` $= x_k$, **including** $x_0$ at `k = 0` |
| `s` | `(J, T)` | int8 | `s[:, k]` $= s_{k+1}$; `0` = $a$, `1` = $b$ |
| `tau` | `(J,)` | int64 | The switch time $\tau$ in 1-based time ($15..45$), or `-1` if there is no switch |
| `lam` | `(J, T)` | float64 | `lam[:, k]` $= \lambda_{k+1}$; all ones when $\nu = \infty$. A small value marks an outlier. |
| `A` | `(J, 2, 2, 2)` | float64 | `A[:, 0]` $= A_a$, `A[:, 1]` $= A_b$. This order is fixed; it does not depend on which mode the sequence starts in. |
| `c` | `(J, 2)` | float64 | Unit vector |
| `nu` | `(J,)` | float64 | $\nu$; `np.inf` for Gaussian |
| `u` | `(J,)` | float64 | $1/\nu$; `0.0` for Gaussian |
| `q`, `r`, `T` | scalars | | `0.05`, `0.1`, `60` |
| `seed` | scalar | int64 | The seed of `np.random.default_rng` that produced the file |
| `version` | scalar | str | The generator version, bumped whenever sampling changes |

**Indexing (the main off-by-one trap).** Time $t$ runs from 1 to $T$. `y`, `s`, `lam` and every prediction are stored at index `k = t - 1`. `x` has one extra entry at the front, so:

- The target for any estimate at index `k` is `x[:, k+1]`. The whole target array is `x[:, 1:]`, shape `(J, T, 2)`.
- `tau` is in 1-based time. The first array index in the new mode is `tau - 1`, so the following must hold for every sequence with `tau > 0`:
  `s[j, :tau-1] == s[j, 0]` and `s[j, tau-1:] == 1 - s[j, 0]`.

**Useful derived arrays:**

```python
A_path = A[np.arange(J)[:, None], s]          # (J, T, 2, 2): A_path[:, k] = A_{s_{k+1}}
v      = y - np.einsum('ji,jti->jt', c, x[:, 1:])   # (J, T): the measurement noise
```

**Transformer tokens:** 12 numbers per step, the same parameters repeated on every token. `vec` flattens row-major (numpy's default), $A_a$ first.

```python
params = np.concatenate([A.reshape(J, 8), c, u[:, None]], axis=1)          # (J, 11)
tokens = np.concatenate([y[:, :, None],
                         np.broadcast_to(params[:, None, :], (J, T, 11))], axis=2)  # (J, T, 12)
```

### 4. Files and seeds

The test sets are generated once and committed, so every method is scored on identical bytes. numpy does not promise the same random stream across versions, so do not regenerate them on your own machine.

| File | Sequences | $\nu$ | Switch | Seed |
|---|---|---|---|---|
| `data/test/main_nu3.npz` | 2,000 | 3 | Prior (half switch) | 1001 |
| `data/test/main_nu5.npz` | 2,000 | 5 | Prior | 1002 |
| `data/test/main_nu10.npz` | 2,000 | 10 | Prior | 1003 |
| `data/test/main_nuinf.npz` | 2,000 | $\infty$ | Prior | 1004 |
| `data/test/inject_nu{3,5,10,inf}.npz` | 500 each | as named | None (`tau = -1`) | 2001–2004 |
| `data/val/val.npz` | 2,000 | Training mix | Prior | 3000 |

- **Training** draws fresh sequences every step. It uses seeds of 10,000 or above, so it never overlaps the test or validation files.
- **Injection files** also store `t_o = 30` (1-based) and `a_grid = [0, 1, 2, 3, 5, 10, 20]`. Each method runs once per value of $a$ on
  `y_inj = y.copy(); y_inj[:, t_o - 1] += a * np.sqrt(r)`.
  Everything else is unchanged, so the difference from the $a = 0$ run isolates the outlier.

### 5. Prediction format (every method)

Each method writes one file per test file: `results/<method>/<test_file>.npz`, for example `results/rbpf_N1000/main_nu3.npz`.

| Key | Shape | Required | Meaning |
|---|---|---|---|
| `x_hat` | `(J, T, 2)` | yes | `x_hat[:, k]` estimates $\mathbb E[x_{k+1} \mid y_{1:k+1}, A_a, A_b, c, \nu]$, using `y[:, :k+1]` only (a filter, not a smoother) |
| `p_b` | `(J, T)` | if the method has one | `p_b[:, k]` $= P(s_{k+1} = b \mid y_{1:k+1})$ |
| `x_pred` | `(J, T, 2)` | optional (planned) | The predicted estimate: `x_pred[:, k]` estimates $\mathbb E[x_{k+1} \mid y_{1:k}]$, using `y[:, :k]` only. `x_pred[:, 0] = 0`, the prior mean. Same alignment as `x_hat`, so its target is also `x[:, 1:]`. |
| `P` | `(J, T, 2, 2)` | optional | The posterior covariance |
| `seconds` | scalar | yes | Total wall-clock time for the file |
| `device` | scalar str | yes | For example `"cpu"` or `"A100"`; also say whether the run was batched |

For injection files, `x_hat` and `p_b` gain a leading axis over `a_grid`: `x_hat` is `(len(a_grid), J, T, 2)`.

Method names: `kf_clair`, `bank64`, `imm_p{p}` (for example `imm_p0.01`), `rimm_p{p}`, `rbpf_N{N}`, `tf_L{layers}`.

The original four-layer transformer uses `tf_L4` for width 128. Smaller widths
append the embedding dimension, giving `tf_L4_d64` and `tf_L4_d32`.

### 6. Theory functions

Every function takes the variance `r` and computes $r_\nu$ inside.

- `pcrb(A_path, c, nu, q, r)`: `A_path` is `(T, 2, 2)` for one sequence, the true mode path. It returns `(T,)` with $\mathrm{tr}(J_t^{-1})$ at $t = 1..T$, aligned with `x_hat[:, k]`. It starts from $J_0 = I$, since $x_0 \sim \mathcal N(0, I)$.
- `vb_update(m_pred, P_pred, y, c, nu, r, iters)` in `src/kalman.py` returns `(m, P, E_lambda)` for robust IMM. The `nu` argument broadcasts over the batch. At `nu=np.inf` it gives the standard Kalman update.
- `influence_exact(e, S0, nu, r)`: the exact influence of an innovation `e` with predictive variance `S0`.

### 7. Checks the generator must pass

- Empirical $\mathrm{Var}(v) \approx r$ at every $\nu \in \{3, 5, 10, \infty\}$. At $\nu = 3$ the sample variance converges slowly, so also check that the median of $\lvert v\rvert$ matches the Student-$t$ value for scale $\sqrt{r_\nu}$.
- `lam == 1` exactly when `nu == inf`.
- `tau` is in $\{15, \dots, 45\} \cup \{-1\}$, and `s` agrees with `tau` and `s[:, 0]` as in Section 3. About half of the sequences have `tau == -1`, and about half start in each mode.
- `np.linalg.norm(c, axis=1) == 1`. Each of $A_a$, $A_b$ has the form $\rho R(\phi)$ with $\rho \in [0.8, 0.98]$, $\phi \in [0^\circ, 60^\circ]$, and $\lvert\phi_a - \phi_b\rvert \ge 30^\circ$.
- `x[:, 1:]` matches `A_path @ x[:, :-1]` up to the process noise, and `v` matches `sqrt(r_nu) * eps / sqrt(lam)`.
- At $\nu = \infty$ with no switch, the clairvoyant KF's MSE matches the trace of its steady-state posterior covariance.

### 8. Layout and usage

```
src/generator.py                the generator: generate, train_stream, make_tokens, a_path, inject, load, save
src/kalman.py                   kf_predict, kf_update, vb_update and switch_hazard
src/filters.py                  kf_clair, bank64 (exact for Gaussian noise), imm, robust IMM and rbpf
src/transformer.py              FilterTransformer, the causal state and mode estimator
src/training.py                 sampling, device selection, loss, learning rate and validation
scripts/train_transformer.py    train or resume a run
scripts/eval_transformer.py     validate a checkpoint and optionally export test predictions
scripts/compare_widths.py       score all three widths and bootstrap paired test errors
scripts/plot_widths.py          create the width comparison figure from the scores
scripts/time_widths.py          time the three selected checkpoints on CUDA
scripts/run_rtx.py              set up CUDA PyTorch on Windows and launch the full run
scripts/run_baselines.py        tune IMM on val, write results/<baseline>/, time the baselines
scripts/evaluate_all.py         score every results/ folder -> reports/results_all.json
scripts/make_results_figures.py results figures (figures/results_*) and report/results_tables.tex
tests/test_generator.py         the generator checks in Section 7
tests/test_filters.py           Kalman updates and baseline filters
tests/test_transformer.py       output shapes, causality and prediction format
tests/test_training.py          losses, validation, checkpoints and resuming
tests/test_eval_transformer.py  Gaussian reference and prediction exports
tests/test_compare_widths.py    width comparison metrics and validation export
scripts/make_test_sets.py       writes data/test/ and data/val/ with the seeds above
data/test/, data/val/           committed .npz files (made with numpy 2.4.3)
results/<method>/               prediction files in the format of Section 5
results/tf_L4/                  width 128 predictions for eight test files and validation
results/tf_L4_d64/              width 64 predictions on the same nine files
results/tf_L4_d32/              width 32 predictions on the same nine files
reports/benchmark_results.md    all three widths alongside the Bayesian reference
reports/transformer_width.md    parameter counts, error intervals and GPU timing
```

Run everything from the repo root.

```python
from src.generator import generate, train_stream, make_tokens, a_path, inject, load

# Take one transformer batch from the endless training stream.
stream = train_stream(batch_size=512, seed=10_000)
tokens, batch = next(stream)            # (B, T, 12) float32
x_target = batch["x"][:, 1:]            # (B, T, 2) target for the state head
s_target = batch["s"]                   # (B, T)    target for the mode head (1 = b)

# Evaluation: load a fixed test file
d = load("data/test/main_nu3.npz")      # dict with the keys of Section 3
A_path = a_path(d)                      # (J, T, 2, 2), for the clairvoyant KF and the bound
tokens = make_tokens(d)                 # (J, T, 12)

# Each baseline returns x_hat and p_b as in Section 5.
from src.filters import bank64, imm, rbpf
out = bank64(d["y"], d["A"], d["c"])
out = imm(d["y"], d["A"], d["c"], d["u"], p=0.01)               # imm_p0.01
out = imm(d["y"], d["A"], d["c"], d["u"], p=0.01, robust=True)  # rimm_p0.01
out = rbpf(d["y"], d["A"], d["c"], d["u"], N=1000, seed=0)

# Injection: one run per a in d["a_grid"]
d = load("data/test/inject_nu3.npz")
y_inj = inject(d["y"], a=10.0, t_o=int(d["t_o"]))
```

In `generate(J, rng, nu=None, switch="prior")`:
- `rng` is a `np.random.Generator` or an int seed. An int seed is stored under `seed`.
- `nu=None` draws $\nu$ from the training mix; a float fixes it (`np.inf` for Gaussian).
- `switch="none"` forces `tau = -1`, which is used for the injection sets.

A batch of 512 takes about 4 ms on a laptop CPU, so the generator will not slow training down.

### 9. Trying the transformer

The model was tested with Python 3.11 and PyTorch 2.8.0. From the repo root,
run `python3.11 -m pytest tests -q` to check the generator, filters and transformer.

```python
import torch
from src.generator import train_stream
from src.transformer import FilterTransformer

model = FilterTransformer()  # 4 blocks, width 128, 4 heads
tokens, batch = next(train_stream(batch_size=8))
inputs = torch.from_numpy(tokens)
x_hat, mode_logits = model(inputs)
print(x_hat.shape)        # (8, 60, 2)
print(mode_logits.shape)  # (8, 60)

# Evaluation uses the same inputs and converts the logits to probabilities.
model.eval()
predictions = model.predict(batch)  # NumPy arrays named x_hat and p_b
```

The weights start out random. Use this example to check the inputs and outputs
before training. To try a different depth, set `n_layers` in `FilterTransformer`.

### 10. Training and resuming

Run the commands from the repo root. Use a new directory for each experiment.
On Windows, use `py -3.11` in place of `python3.11` if using the Python launcher.
The scripts use NumPy and PyTorch. The tests also use pytest and SciPy.

First, check that the model can memorize 16 sequences. Watch `train_mse` fall.
The validation set stays independent, so its error may rise during this check.

```sh
python3.11 scripts/train_transformer.py runs/debug --setting gaussian-no-switch --overfit --batch-size 16 --steps 500 --val-every 100
```

Next, drop `--overfit` to generate a fresh batch every step. Each command below
starts from new weights. Use the short Gaussian pilot to check the training
curve before deciding on the length of the later runs.

```sh
python3.11 scripts/train_transformer.py runs/gaussian_fixed --setting gaussian-no-switch --steps 2000 --val-every 250
python3.11 scripts/train_transformer.py runs/gaussian_switch --setting gaussian --steps 20000
python3.11 scripts/train_transformer.py runs/full --setting full --steps 50000
```

| Setting | Training data | Fixed validation data |
|---|---|---|
| `gaussian-no-switch` | Gaussian noise, unknown constant mode | 2,000 generated sequences, seed 3001 |
| `gaussian` | Gaussian noise, standard switch prior | 2,000 generated sequences, seed 3002 |
| `full` (default) | Training mixture of noise levels and standard switch prior | Committed `data/val/val.npz` |

- Defaults are 4 layers, width 128, 4 heads, batch size 256 and 50,000 steps.
  Use `--layers`, `--d-model`, `--heads`, `--batch-size`, `--steps` and `--seed` to change them.
- The objective is the mean squared distance to the 2-D state plus 0.1 times
  binary cross-entropy on the mode. AdamW uses weight decay 0.01 and gradient
  norm clipping at 1.0. The learning rate warms up to 0.0003 over the first
  10% of steps (up to 1,000), then decays on a cosine schedule. Use `--lr` and
  `--warmup` to override these values.
- Automatic device selection tries CUDA, MPS, then CPU. Training uses bfloat16
  mixed precision on compatible CUDA devices and float32 elsewhere. Validation
  uses float32. Use `--device` and `--precision` to override the selection.
- Validation and saving happen every `--val-every` steps (default 1,000) and on
  the final step. `metrics.csv` records training averages since the previous
  validation, the current learning rate, throughput and validation metrics.
  `config.json` stores the training settings. Files under `runs/` are ignored by Git.

To continue after an interruption, use the same run directory with `--resume`.
The script restores the weights, AdamW state, step, training data stream and
metric history from `last.pt`. The original step budget and schedule stay fixed.
Device and precision are selected again on the current machine.

```sh
python3.11 scripts/train_transformer.py runs/gaussian_fixed --resume
```

### 11. Evaluating a checkpoint

`best.pt` contains the weights with the lowest validation state MSE.
`last.pt` contains the most recent saved weights. Either file works here.

```sh
python3.11 scripts/eval_transformer.py runs/gaussian_fixed/best.pt
```

By default this scores the matching validation set. For `gaussian-no-switch`
it also reports the relative MSE gap to an exact two-mode Gaussian filter.
The starting mode is hidden, so the filter averages two Kalman estimates
using their posterior mode probabilities.

The [benchmark comparison](reports/benchmark_results.md) links each model's
predictions and full scorer output. The main test average excludes validation
and the separate outlier injection experiments.

To export all nine files from a full run, use a new directory and include
`--include-val`. Omit it to export only the eight test files.

```sh
python3.11 scripts/eval_transformer.py runs/full/best.pt --export-dir runs/full/tf_L4 --include-val
```

### 12. Full training on the Windows RTX 5070 Ti

Use 64-bit Python 3.11 and an NVIDIA driver compatible with CUDA 12.8.
From PowerShell in the project folder, run

```powershell
py -3.11 scripts/run_rtx.py
```

The launcher creates `.venv-rtx`, installs NumPy 1.26.1 and the
[PyTorch 2.8.0 CUDA 12.8 build](https://pytorch.org/get-started/previous-versions/#v280),
and checks a bfloat16 matrix multiply on the GPU. The first setup requires
internet access. Add `--check-only` to stop after the GPU check.

The full run starts with new weights and draws 256 fresh sequences per step
from the switching prior and noise mixture. There is no training file to copy.
The launcher runs 50,000 steps with a 1,000-step warmup, validates every 1,000
steps and scores `best.pt` at the end. Running the same command again resumes
from `runs/full_rtx/last.pt` when present.

| Model snapshot | Sequences drawn |
|---|---:|
| `step_5000.pt` | 1,280,000 |
| `step_10000.pt` | 2,560,000 |
| `step_25000.pt` | 6,400,000 |
| `step_50000.pt` | 12,800,000 |

These snapshots share one learning rate schedule. To compare models optimized
for different step budgets, run separate schedules using `--steps`.

The trainer's `--val-grid` option adds four diagnostic groups to `metrics.csv`.
It generates 1,000 sequences each at ν = 3, 5, 10 and ∞ with seeds 3201–3204,
once at startup. Each `mse_nu*` column covers every time step in that group.
The corresponding `_switch5` column covers only the first five steps starting
at each true switch. The shared `data/val/val.npz` alone determines `best.pt`.
The launcher never reads the official test files.

Keep the entire `runs/full_rtx` directory to resume or analyze the run on
another machine. A training-only ZIP omits the official test files. Use the
full repository for the final export in Section 11.

### 13. Smaller transformers

All three models receive the two candidate dynamics matrices, the measurement
vector and the reciprocal degrees of freedom. They use four blocks and four heads.
The [width study](reports/transformer_width.md) includes training commands and
a [LaTeX table](reports/transformer_width.tex).

The saved predictions for [width 128](results/tf_L4/), [width 64](results/tf_L4_d64/)
and [width 32](results/tf_L4_d32/) are enough to reproduce the width study's
accuracy tables and figure. These commands use NumPy, PyTorch and Matplotlib.

```sh
python3.11 scripts/compare_widths.py
python3.11 scripts/plot_widths.py
```

### 14. Bayesian reference implementation

The local theory implementation is in `src/bayes_filters.py`, with a prediction-only
runner in `scripts/predict_benchmarks.py`. It supports every committed main,
injection, and validation file, plus separate known-start subsets.

- Gaussian noise: exact finite Kalman-filter history bank.
- Student-t noise: deterministic quadrature of the exact Bayesian density
  recursion, with grid-refinement and domain-expansion checks. Finite-grid
  predictions are numerical approximations, not certified optima.
- Evaluation is separate from inference: `scripts/score_benchmarks.py` computes state MSE and writes transformer-ready comparison tables.

See [the formulations and commands](docs/bayesian_formulations.md) before running
the benchmarks. Install numerical dependencies from `requirements-bayes.txt`.

```bash
python -m unittest discover -s tests -p 'test_b*.py' -v
python scripts/predict_benchmarks.py --suite all --output-dir results/bayes_reference --dry-run
```

Run the complete suite with resumable, checked numerical integration:

```bash
python -m pip install -r requirements-bayes-fast.txt
python scripts/run_bayes_suite.py --workers 8 --output-dir results/bayes_reference
python scripts/score_benchmarks.py --bayes-dir results/bayes_reference --output-dir reports
# Later: add --transformer-dir results/tf_L4 to populate the comparison columns.
```

The [benchmark comparison table](reports/benchmark_results.md) includes its completion count, with provenance and
additional metrics in `reports/benchmark_results.json`. MSE sums the two state
coordinates before averaging; per-coordinate transformer MSE must be multiplied
by two for comparison. The nine final prediction files are committed under `results/bayes_reference/`.
Temporary checkpoints, trial runs and the local environment are ignored. To
recompute predictions from scratch, choose a fresh output directory rather
than the committed results directory.

Audit the saved predictions and their numerical acceptance records:

```bash
python scripts/audit_benchmarks.py
```

The audit checks all nine datasets, source and implementation hashes, covariance
validity, numerical convergence, and that future injections do not change past
estimates. Its record is saved in `reports/numerical_audit.json`.

### 15. Results section: every method on every test file

The classical baselines write the same prediction files as the transformer. IMM's
switch probability is chosen on `data/val/val.npz` (`reports/imm_tuning.json`).
The RBPF sweep over N runs on the main files only. Timing uses one CPU thread.

```sh
python scripts/run_baselines.py tune
python scripts/run_baselines.py run --workers 8      # about 15 minutes on an M3 Pro
python scripts/run_baselines.py time
python scripts/evaluate_all.py
python scripts/make_results_figures.py
```

`report/results.tex` is the results section for the NeurIPS report. It needs
`booktabs` and `graphicx`, and reads the figures from `figures/`.
