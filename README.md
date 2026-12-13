# nndl-final-project
In-Context Learning of Robust Filters with Transformers for Linear Dynamical Systems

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

### 6. Theory functions

Every function takes the variance `r` and computes $r_\nu$ inside.

- `pcrb(A_path, c, nu, q, r)`: `A_path` is `(T, 2, 2)` for one sequence, the true mode path. It returns `(T,)` with $\mathrm{tr}(J_t^{-1})$ at $t = 1..T$, aligned with `x_hat[:, k]`. It starts from $J_0 = I$, since $x_0 \sim \mathcal N(0, I)$.
- `vb_update(m_pred, P_pred, y, c, nu, r, iters)` returns `(m, P, E_lambda)`. It is the robust measurement update used inside robust IMM.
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
src/generator.py          the generator: generate, train_stream, make_tokens, a_path, inject, load, save
tests/test_generator.py   the checks of Section 7:  python -m pytest tests -q
scripts/make_test_sets.py writes data/test/ and data/val/ with the seeds above
data/test/, data/val/     committed .npz files (made with numpy 2.4.3)
src/kalman.py             (to do) kf_predict, kf_update: the one routine every filter is built on
results/<method>/         (to do) prediction files in the format of Section 5
```

Run everything from the repo root.

```python
from src.generator import generate, train_stream, make_tokens, a_path, inject, load

# Training (transformer): endless fresh batches from the training mix of nu
for tokens, batch in train_stream(batch_size=512, seed=10_000):  # seed >= 10,000
    x_target = batch["x"][:, 1:]        # (B, T, 2) target for the state head
    s_target = batch["s"]               # (B, T)    target for the mode head (1 = b)
    ...                                 # tokens: (B, T, 12) float32; torch.from_numpy(tokens)

# Evaluation: load a fixed test file
d = load("data/test/main_nu3.npz")      # dict with the keys of Section 3
A_path = a_path(d)                      # (J, T, 2, 2), for the clairvoyant KF and the bound
tokens = make_tokens(d)                 # (J, T, 12)

# Injection: one run per a in d["a_grid"]
d = load("data/test/inject_nu3.npz")
y_inj = inject(d["y"], a=10.0, t_o=int(d["t_o"]))
```

In `generate(J, rng, nu=None, switch="prior")`:
- `rng` is a `np.random.Generator` or an int seed. An int seed is stored under `seed`.
- `nu=None` draws $\nu$ from the training mix; a float fixes it (`np.inf` for Gaussian).
- `switch="none"` forces `tau = -1`, which is used for the injection sets.

A batch of 512 takes about 4 ms on a laptop CPU, so the generator will not slow training down.

## Bayesian reference implementation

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
