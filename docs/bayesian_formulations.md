# Bayesian benchmark formulations for review

These implementations estimate the current state from observations through the current time. The Gaussian history bank is mathematically exact up to floating-point arithmetic. The Student-t implementation evaluates an exact Bayesian density recursion by deterministic numerical quadrature; its finite-grid answers are approximations, not certified theoretical optima.

The formulations were approved for evaluation. The prediction runners write estimates and numerical diagnostics; the separate `scripts/score_benchmarks.py` evaluator reads true states afterward and produces empirical losses and a transformer comparison table.

## Benchmark and information contracts

The upstream snapshot is `5465600cad3ab64faf1e5807f94b09e1c491b905` from `CHEyy-85/nndl-final-project`. The committed version 3 benchmark bytes are used directly, without regeneration.

| Files | Sequences per file | Sensor noise | Output |
|---|---:|---|---|
| `data/test/main_nuinf.npz` | 2000 | Gaussian | Exact Gaussian bank |
| `data/test/main_nu3.npz` | 2000 | Student-t, nu = 3 | Checked density quadrature |
| `data/test/main_nu5.npz` | 2000 | Student-t, nu = 5 | Checked density quadrature |
| `data/test/main_nu10.npz` | 2000 | Student-t, nu = 10 | Checked density quadrature |
| `data/test/inject_nu{inf,3,5,10}.npz` | 500 | As named, with seven perturbation levels | Same filter rerun for each perturbation |
| `data/val/val.npz` | 2000 | Gaussian and continuous Student-t mixture | Dispatch by each sequence's supplied nu |

Every original sequence has T = 60, x in R^2, scalar y, Q = qI with q = 0.05, and measurement variance r = 0.1. Dynamics and c are read from the file, so the changed version 3 rotation distribution needs no changes to the inference equations.

The estimator receives only y, A_a, A_b, c, nu, q, r, the initial-state distribution N(0,I), and its specified regime prior. It never receives x, the true switch time, latent measurement precisions, or a future regime path. The runner never reads x, tau, or lam. For a declared known-start subset only, it reads s[:,0] to select rows, then passes a fixed starting-mode prior to the estimator.

Array entry y[k] is observation y_(k+1); x_hat[k] estimates x_(k+1) using observations through that same index. Predictions would later be scored against x[:,1:], but no scoring is implemented or run in this phase. x_pred[k] uses observations strictly before y[k].

## Model and loss

$$
x_t=A_{s_t}x_{t-1}+w_t,\quad w_t\sim\mathcal N(0,qI_2),\quad
y_t=c^\top x_t+v_t,\quad x_0\sim\mathcal N(0,I_2).
$$

The initial state, the regime history, and the noise sequences are independent, and noise draws are independent across time. Only A changes at a switch. The state does not reset.

The intended loss is squared state error, whose optimum is

$$
\hat x_t^*=\mathbb E[x_t\mid y_{1:t},\text{known model}].
$$

Known model parameters are suppressed in the conditioning notation below. No estimator claims to recover the true state without residual uncertainty.

## Starting modes and switch prior

For integer window [a,b], M = b-a+1,

$$
\Pr(\tau=k)=p/M\ (k=a,\ldots,b),\qquad \Pr(\tau=\infty)=1-p.
$$

The initial mode is independent of tau. If its probability of starting in a is rho, the prior weight of a history (i,tau) is the product of these probabilities. The code's `start_a` denotes rho, not a matrix damping coefficient.

| CLI policy | Prior probability of starting in a | Selected sequences | Interpretation |
|---|---:|---|---|
| `--start unknown` | 1/2 | All | Standard repository benchmark |
| `--start known-a` | 1 | Rows with s[:,0] = 0 | Our initial simplified problem |
| `--start known-b` | 0 | Rows with s[:,0] = 1 | Symmetric known-start problem |

Known-start runs are separate information conditions and must not be ranked as if they had the same information as the standard unknown-start benchmark. Original row indices are saved in every output.

At t = tau, the new matrix produces x_t and y_t. Under the default [15,45], p = 1/2, there are 64 positive-prior histories for an unknown start, or 32 for a known start.

## Exact Gaussian history bank

For each history h, set m_0^h = 0, P_0^h = I, and alpha_0(h) to its prior weight. Before observation y_t,

$$
m_t^{-,h}=A_t(h)m_{t-1}^h,\quad
P_t^{-,h}=A_t(h)P_{t-1}^hA_t(h)^\top+qI,
$$

$$
e_t^h=y_t-c^\top m_t^{-,h},\quad
S_t^h=c^\top P_t^{-,h}c+r,\quad
\ell_t(h)=\mathcal N(e_t^h;0,S_t^h).
$$

The within-history update and history probabilities are

$$
K_t^h=P_t^{-,h}c/S_t^h,\quad m_t^h=m_t^{-,h}+K_t^he_t^h,
$$

$$
P_t^h=(I-K_t^hc^\top)P_t^{-,h}(I-K_t^hc^\top)^\top+rK_t^h(K_t^h)^\top,
$$

$$
\alpha_t(h)=\frac{\alpha_{t-1}(h)\ell_t(h)}{\sum_g\alpha_{t-1}(g)\ell_t(g)},\qquad
\hat x_t=\sum_h\alpha_t(h)m_t^h.
$$

The covariance includes both within-history and between-history uncertainty:

$$
P_t=\sum_h\alpha_t(h)\left[P_t^h+(m_t^h-\hat x_t)(m_t^h-\hat x_t)^\top\right].
$$

The bank uses the switch-time prior once, at initialization. Multiplying an additional hazard into its history weights would double-count the prior. Likelihoods use the prediction before observing y_t; weights are normalized with log-sum-exp.

Implementation: `src/bayes_filters.py::gaussian_history_filter`.

## Exact Student-t measurement likelihood

Process noise remains Gaussian. For finite nu > 2, the measurement noise has squared scale r_nu, with its marginal variance fixed at r:

$$
r_\nu=r(\nu-2)/\nu,
$$

$$
f_\nu(e)=\frac{\Gamma((\nu+1)/2)}{\Gamma(\nu/2)\sqrt{\nu\pi r_\nu}}
\left(1+\frac{e^2}{\nu r_\nu}\right)^{-(\nu+1)/2}.
$$

For nu = infinity, f is the Gaussian density with variance r. All finite-nu calculations convert the supplied variance to r_nu internally. The implementation evaluates this likelihood directly, integrating out the fresh measurement precision analytically.

## Exact density recursion with four discrete states

An exact Student-t filter need not keep every historical noise precision explicitly if it retains the entire state density. Introduce four states:

1. U_a: started in a, has not switched; current mode a.
2. U_b: started in b, has not switched; current mode b.
3. S_a: started in a, has switched; current mode b.
4. S_b: started in b, has switched; current mode a.

Let g_(t-1)^z(x) = p(x_(t-1)=x, z_(t-1)=z | y_(1:t-1)) denote joint densities, including each discrete state's probability mass. Initialize the U densities with the initial-mode prior times N(0,I) and the S densities with zero.

The conditional switch hazard is

$$
\eta_t=\frac{p/M}{1-p(t-a)/M}\quad(a\le t\le b),
\qquad \eta_t=0\text{ outside the window}.
$$

Before propagating the continuous state, form

$$
\widetilde g^{U_a}=(1-\eta_t)g^{U_a},\quad
\widetilde g^{U_b}=(1-\eta_t)g^{U_b},
$$

$$
\widetilde g^{S_a}=g^{S_a}+\eta_tg^{U_a},\quad
\widetilde g^{S_b}=g^{S_b}+\eta_tg^{U_b}.
$$

For each state z, with its corresponding current matrix A(z), predict

$$
g_t^{-,z}(x)=\int_{\mathbb R^2}\mathcal N(x;A(z)u,qI)\widetilde g^z(u)\,du.
$$

Multiply each predicted density by the same measurement likelihood and normalize jointly:

$$
Z_t=\sum_z\int f_\nu(y_t-c^\top x)g_t^{-,z}(x)\,dx,
\qquad
g_t^z(x)=f_\nu(y_t-c^\top x)g_t^{-,z}(x)/Z_t.
$$

Then

$$
\hat x_t=\sum_z\int xg_t^z(x)\,dx,\quad
P_t=\sum_z\int(x-\hat x_t)(x-\hat x_t)^\top g_t^z(x)\,dx.
$$

The probability of current mode b integrates U_b and S_a; the probability that a switch has happened integrates S_a and S_b. They are not the same when the initial mode is unknown.

This aggregation is exact: after histories reach the same discrete state, their future transitions depend only on that state and x. Summing their full densities preserves every mixture component. There is no IMM-style Gaussian moment matching and no second switch. With a known start only two of the four densities carry mass.

## Numerical evaluation and what is not exact

`density_grid_filter` uses a square domain [-L,L]^2 and an n by n midpoint grid with spacing delta = 2L/n. It stores joint probability masses at the grid points. The transition matrix is

$$
K_{ji}^{(A)}=\delta^2\mathcal N(x_j;Ax_i,qI).
$$

Prediction is a matrix-vector product for each incoming density. The matrix is stored sparsely, omitting displacements beyond a radius R chosen so that exp(-R^2/(2q)) equals `transition_tail` (default 1e-12). That is the omitted radial probability for the continuous isotropic Gaussian kernel; it is not a bound on total filtering error.

Transition columns are not individually renormalized. The implementation records the predicted total-mass defect before global normalization, along with boundary mass. Its log predictive densities are those of the normalized finite-grid approximation.

The Student-t posterior is generally neither Gaussian nor Student-t. This implementation retains its numerical density through time; it does not reuse only the mean and covariance as a new Gaussian prior.

`verified_density_filter` runs three grids:

1. Requested n and L (defaults: n = 61, L = 5).
2. Refined ceil(1.5n) points at the same L.
3. Domain 1.2L, with at least the same spatial resolution as grid 2.

It compares state means, predicted means, covariances, current-mode probabilities, and switch probabilities at every time. Defaults are absolute and relative tolerances of 1e-3, plus mass-defect and boundary-mass thresholds of 1e-5 on the two final grids. These defaults are numerical settings for review, not claims of sufficient precision for every sequence. A failure stops the file before saving predictions. Refine the grid and/or enlarge the domain, then rerun. Input files are never modified.

Passing is evidence of numerical stability, not a rigorous error certificate. The exported Student-t `analytic_exact` flag is always false, including when convergence checks pass. Large domains and fine grids can be expensive; a memory guard rejects excessive estimated kernel construction requirements.

The auxiliary `student_update_gaussian_prior` computes a single update by one-dimensional adaptive quadrature over the projected state c^T x. It is used as an independent numerical check. Repeatedly feeding its returned moments into a Gaussian prediction would be an approximation, so it is not used as the full Student-t filter.

## Injection benchmark interpretation

For every injection file, rerun the estimator independently at all supplied amplitudes, including zero:

$$
y_{t_o}^{\mathrm{inj}}=y_{t_o}+a\sqrt r,\quad
t_o=30,\quad a\in\{0,1,2,3,5,10,20\}.
$$

The estimator is not told the injection location or magnitude. Only the wrapper uses these to construct the perturbed observations. Every run starts from the original prior, with no state carried between amplitudes.

The default `--injection-prior same` retains the same assumed single-switch prior as the main benchmark, even though the injection source sequences happen not to switch. This preserves the possibility of testing false alarms. `--injection-prior no-switch` sets the estimator's switch probability to zero and explicitly gives it additional information. These are distinct experiments and should use different output directories.

Injected observations are a robustness intervention, not fresh draws from the unmodified sensor model. The Gaussian filter remains exact for its specified model; this is not a claim of Bayes optimality for a separate distribution that reveals or models the artificial injections.

## Commands

Install dependencies in your preferred environment:

```bash
python -m pip install -r requirements-bayes.txt
```

Review all nine file selections and assumptions without inference:

```bash
python scripts/predict_benchmarks.py --suite all \
  --output-dir results/bayes_reference --dry-run
```

Run the Gaussian benchmark for our known-start subset:

```bash
python scripts/predict_benchmarks.py --input data/test/main_nuinf.npz \
  --start known-a --output-dir results/bayes_gaussian_known_a
```

Run all standard unknown-start benchmarks and validation, with Student-t numerical checks:

```bash
python scripts/predict_benchmarks.py --suite all \
  --start unknown --output-dir results/bayes_reference
```

Run a small prediction-only smoke check before a large job:

```bash
python scripts/predict_benchmarks.py --input data/test/main_nu3.npz \
  --limit 1 --steps 8 --output-dir tmp/bayes_smoke
```

For a failing integration check, increase resolution and/or the domain, for example `--grid-points 81 --grid-half-width 6 --max-kernel-mib 2048`. The memory guard is an estimate of kernel construction requirements, not a total process-memory guarantee. `--skip-grid-checks` is for diagnostic runs; those outputs are marked unchecked and should not serve as an optimum reference.

The same `--start known-a` or `--start known-b` policy works on every suite. The CLI also exposes general p, a, b through `--switch-probability`, `--first`, and `--last`.

## Outputs and provenance

The required `x_hat`, `seconds`, and `device` fields follow the upstream contract. The runner also writes `x_pred`, `P`, `p_b`, `p_switched`, and predictive log densities. Injection outputs have a leading amplitude dimension, including covariance and diagnostic flags. Normal outputs have no amplitude dimension on predictions.

Metadata records the source file hash, original row indices, evaluated prefix length, generator seed and version, prior parameters, initial-mode policy, injection policy, analytic-exactness flags, integration checks, diagnostics, and formulation version. Files can be loaded with `allow_pickle=False`. Existing outputs are protected unless `--overwrite` is explicit, and successful files are written through a temporary file then renamed.

The field `score_computed` is false. There are no ground-truth losses in these files. Partial and known-start runs retain source indices and are marked as subsets; do not compare them to full benchmark results without matching the evaluation condition.

## Verification

```bash
python -m unittest discover -s tests -p 'test_bayes_filters.py' -v
```

The tests compare the Gaussian recursion to independent conditioning of a joint Gaussian over the entire observed prefix; compare the four-density recursion to explicit enumeration on the same grid; compare Student-t one-step moments to independent scalar quadrature; verify the Gaussian limit, switch indexing, endpoint priors, causality, covariance, injection alignment, output metadata, and rejection of underresolved grids. Hidden target arrays are replaced with unreadable object arrays in input-boundary tests to ensure the runner does not access them.

## References

- [Särkkä and Svensson, Bayesian Filtering and Smoothing](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf): conditional Gaussian filtering and the Bayesian filtering recursion.
- [Roth et al., Robust Bayesian Filtering and Smoothing Using Student's t Distribution](https://arxiv.org/abs/1703.02428): exact inference and approximations for Student-t state-space models.
- [SciPy sparse distance matrices](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.sparse_distance_matrix.html) and [adaptive quadrature](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad.html): numerical backend interfaces.

## Full evaluation and fast transition sums

`run_bayes_suite.py` runs all nine files with independent worker processes and
one checkpoint per sequence, retaining all seven amplitudes for each injection
sequence. Failed convergence checks retry successively at (n,L) = (61,5),
(81,6), (111,6), (151,8), (191,10). Every attempt still compares the requested
resolution, 1.5-times resolution, and a 1.2-times expanded domain. No targets
enter these choices. Exhausting the attempts raises an error rather than
silently accepting an unchecked reference. Resume uses source and implementation
hashes to reject incompatible checkpoints.

The optional FINUFFT backend evaluates the same midpoint Gaussian transition
sum using its Fourier representation. For period D and frequency omega_k =
2 pi k / D, it computes

$$
(Km)_j \approx \frac{\delta^2}{D^2}\sum_k
 e^{-q\|\omega_k\|^2/2} e^{i\omega_k^\top x_j}
 \sum_i m_i e^{-i\omega_k^\top Ax_i}.
$$

D is an integer multiple of the target grid spacing and exceeds the maximum
coordinate displacement between targets and transformed sources by
sqrt(-2q log(1e-15)), suppressing periodic images. Two real incoming densities
are packed into one complex source transform. Fourier coefficients are folded
onto the regular target grid, including its midpoint phase, and evaluated with
a standard inverse FFT. The frequency
cutoff is sqrt(-2 log(1e-15)/q); NUFFT tolerance is 1e-12. Tiny negative values
from transform roundoff are clipped to zero, while negative mass exceeding
1e-11 raises. This is an acceleration of Gaussian sums, not interpolation of
the posterior or a Gaussian approximation to it. Direct-kernel and complete
filter tests compare both backends. The same grid and boundary checks remain
mandatory. See the [FINUFFT Python interface](https://finufft.readthedocs.io/en/latest/python.html).

```bash
python -m pip install -r requirements-bayes-fast.txt
python scripts/run_bayes_suite.py --workers 8 --output-dir results/bayes_reference
python scripts/score_benchmarks.py --bayes-dir results/bayes_reference --output-dir reports
# Later, add --transformer-dir results/tf_L4 to the scoring command.
```

Main and validation rows report mean squared Euclidean state error over every
sequence and all 60 steps. Injection rows additionally report t=30..40 response
MSE. Standard errors use independent sequence averages, not individual time
steps. Gaussian filtering is analytically exact for its assumed model;
Student-t losses belong to the checked numerical reference. Empirical losses
are not identical to analytic Bayes risk and need not win on every finite test
sample. Transformer rows use the identical targets, amplitudes and metric.
