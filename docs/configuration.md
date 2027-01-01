# Configuration reference

A run is described by three sections: the **problem** (`[dataassim]` for
assimilation, `[optim]` for optimisation), the **ensemble**, and the
**simulator** (`[fwdsim]` is accepted as its name too). They can be written in
TOML, YAML or the legacy `.pipt`/`.popt` text format, or built as Python
dictionaries in a script. Whichever way they arrive, `input_output.config`
normalises them once -- canonical key names, booleans for flags, dictionaries
for sub-blocks -- and everything downstream reads that one form. `pet validate
my_config.toml` reports what is missing, by section and key, and points out
keys nothing in PET reads.

Flags accept `true`/`false`, `yes`/`no` and the Python booleans. A key marked
*presence* is on when it is present at all, whatever its value.

## `[dataassim]`

### The problem

| Key | Meaning | Default |
| --- | --- | --- |
| `scheme` | Algorithm: `esmda`, `es`, `enkf`, `lmenrml`, `gnenrml`, `lowrankgn`, `lowrankcg`, `inla`, `svgd`. `pipt.available_schemes()` lists every `(scheme, analysis)` pair. | required |
| `analysis` | Analysis flavour the scheme runs: `approx`, `full`, `subspace` (ensemble Kalman schemes); `subspace2` (ES-MDA, LM-EnRML, GN-EnRML); `margis` (GN-EnRML); `enif` (ES-MDA, see the `[dataassim.enif]` block below); `laplace` (`lowrankgn`, `lowrankcg` and `inla`); `adjoint` (`svgd` only). `subspace2` solves for the ensemble transform directly and uses the analytic data covariance, so it reads neither `energy` nor `iteration.energy`. | `approx` |
| `energy` | Truncation energy of the SVD in ES-MDA, ES and EnKF; a fraction, or a percentage when greater than 1. The iterative schemes read `iteration.energy`. | `0.98` |
| `emp_cov` | The variance file holds an ensemble of observation errors, a row of `ne` values per datum, about zero or about the data. The schemes use its covariance, which takes more members than data. With fewer, ES, EnKF and the iterative schemes with `approx` or `subspace` use the members themselves, and the others refuse the file. Flag. | off |

### Observed data

| Key | Meaning | Default |
| --- | --- | --- |
| `data` | Observations: a `.csv`, `.pkl` or `.npz` file with one row per report label and one column per data type. A cell may name a `.npz` file holding a vector (seismic). `truedata` is the older spelling. | required |
| `datavar` | Variance file on the same geometry. Each cell is `['abs', v]`, `['rel', percent]` or `['emp', ensemble]`; for correlated errors, every cell is `['cd', covariance.npz]` (see below). `var` is the older spelling. | required |
| `obsname` | Name of the report-label index (times, dates, steps). Not needed when `data` is a dict carrying `index_name`. | required |
| `datatype` | Data types to assimilate. Normally given in the simulator section and copied here. | from the data file |
| `assimindex`, `truedataindex` | Derived from the data file at load time; a value written here is replaced. | derived |
| `scale_data` | Max-min scale observations and predictions per data type before the analysis. Flag. | off |
| `scale` | `[types, factor]`: multiply the predictions of the named data types by `factor`. | none |
| `remove_outliers` | Replace members whose normalised misfit is more than four standard deviations from the mean after every forecast. *Presence.* | off |
| `actnum` | `.npz` with an `actnum` mask, used by the iterative schemes and QA/QC to map a field back to the grid. | none |

### Correlated observation errors: `['cd', covariance.npz]`

Correlated observation errors need a full data covariance. Save it in an `.npz` file and name that file in
every cell of the variance file. The first array in it is the matrix: symmetric, positive definite and in the
units of the data (`scale_data` rescales it with them).

The matrix has one row and one column per observed value, in the order of the data file: label by label and,
within a label, data type by data type in the order of the columns. An empty cell has no row, and a cell with a
vector has one row for each of its values. For the types `WOPR` and `WBHP` at the labels `10` and `20`, with no
`WBHP` at `10`, the rows are `WOPR` at `10`, `WOPR` at `20` and `WBHP` at `20`. A datum may have a variance of zero
or infinity if it goes together with no other; only `inla` takes such data.

The perturbed observations, the updates and the data misfit use the whole matrix, in every scheme; QA/QC and
`remove_outliers` use its diagonal. The `margis` analysis gives each data type its own error scale and refuses errors
that are correlated between types. A full covariance cannot be combined with `emp_cov`.

### Iteration (`lmenrml`, `gnenrml`): the `[dataassim.iteration]` block

| Key | Meaning | Default |
| --- | --- | --- |
| `max_iter` | Number of update iterations. The prior forecast is not one of them. | required |
| `data_misfit_tol` | Stop when the relative change of the mean data misfit is below this. | `0.01` |
| `energy` | Truncation energy of the SVD; a fraction, or a percentage when greater than 1. | `0.95` |
| `max_inner_iter` | Attempts one iteration may make (tightening the control after each rejected step) before giving up. | `10` |
| `lambda` | LM-EnRML: initial damping. `auto` sizes it from the prior misfit. | `10` |
| `lambda_max`, `lambda_min` | LM-EnRML: bounds on the damping; reaching `lambda_max` stops the run. | `1e10`, `0.01` |
| `lambda_factor` | LM-EnRML: factor the damping is divided (accepted step) or multiplied (rejected step) by. | `5` |
| `gamma` | GN-EnRML: step length. `auto` starts at `0.1`. | `0.2` |
| `gamma_max`, `gamma_factor` | GN-EnRML: bound and update factor for the step length. | `1.0`, `2.0` |

`lowrankgn` reads the same block: `max_iter`, `data_misfit_tol` (on the data misfit of its one point), `energy` (of
the data basis), `max_rank` (an upper bound on the size of that basis; default none), `full_jacobian` (no basis: the sensitivity of every datum, one backward sweep each; default false), `max_inner_iter`, and `lambda`, `lambda_min`, `lambda_factor` with the defaults
`10`, `0.01`, `10`. It needs a simulator with `run_vjp`. It
refuses `multilevel`, `localization`, `localanalysis`, `compress`, `scale_data`, `scale`, `emp_cov` and
`remove_outliers`, as well as `post_process_forecast`. Observation variances must be finite and
strictly positive. The prior cost, forecast and accepted MAP use the same bounded trial; final
Gaussian draws are clipped to the configured limits. If all trial forecasts fail, the result
has `success=False` and `x` contains only the last feasible centre; no posterior is forecast.
MiniRes adjoints do not support rate-controlled multi-completion wells whose rate allocation
depends on permeability.

`lowrankcg` is `lowrankgn` with another way to the step: inexact Newton-CG. It never takes a row of the
Jacobian while iterating. Conjugate gradients, preconditioned by the prior covariance, solve the same
Gauss–Newton system from Hessian actions, each one forward (tangent) sweep followed by one backward
sweep, so it needs a simulator with `run_jvp` as well as `run_vjp`. It reads `max_iter`,
`data_misfit_tol`, `max_inner_iter` and, for its final samples, `energy`, `max_rank` and
`full_jacobian`, as `lowrankgn` does, and refuses `lambda`, `lambda_min` and `lambda_factor`: a
rejected step is halved, up to `max_inner_iter` times, until the objective has fallen by `c_armijo`
(default `1e-4`) of what the gradient promises. Its own keys:

| Key | Meaning | Default |
| --- | --- | --- |
| `gradient_tol` | Stop when the gradient's norm, in the metric of the prior covariance, is this share of its first. | `1e-6` |
| `cg_coarse_tol` | The loosest relative tolerance of a CG solve; it tightens to `sqrt(|g| / |g_0|)` as the gradient falls. | `0.5` |
| `cg_max_iter` | Upper bound on the CG iterations of one Newton step, each a forward and a backward sweep. | `100` |
| `cg_reorthogonalize` | Keep the residuals of a CG solve orthogonal explicitly, at two stored state vectors per CG iteration. Without it a long solve takes more iterations, and one whose sweeps the simulator solves iteratively, so that the Hessian actions carry an error, can stall above its tolerance. | `true` |
| `c_armijo` | Share of the decrease promised by the gradient that an accepted step must achieve. | `1e-4` |

A state at one of its `limits` that the gradient pushes against is held there for the iteration; the CG
solve and the gradient's norm are those of the other states. The MiniRes wrapper implements
`run_jvp` with MiniRes's tangent linear model, `minires.tlm.tlm`,
under the same restrictions as `run_vjp`.

### Laplace: prior factor and posterior samples (`[dataassim.laplace]`, optional)

`ensemble.ne` sets the number of prior members. `posterior_samples` sets the
number of final draws and defaults to `ensemble.ne`. For example, with `ne = 8`
and `posterior_samples = 100`, PET forecasts eight prior members, one centre per
trial, and 100 posterior members. Increasing only `posterior_samples` does not
change the data basis or MAP estimate.

`lowrankgn`, `lowrankcg` and `inla` (for its fields) choose the prior in the following order:

1. **Supplied sparse precision.** `precision = "Q.npz"` factors the joint precision in PET state-row order,
   including correlations between variables. Alternatively, `precision = { permx = "Qk.npz" }` supplies a
   block in that variable's row order. Use `scipy.sparse.save_npz` (or pass a SciPy sparse matrix from
   Python). Supply both triangles of a symmetric positive-definite matrix. The solver uses sparse
   Cholesky with a fill-reducing permutation; it never forms the inverse.
   If you already have a lower triangular factor C with Q = CᵀC (e.g. from a
   Vecchia estimator), set `precision_factor = { permx = "C.npz" }` instead.
   Supply the factor in the variable's PET row order, with positive diagonal; PET does not refit it.
   Alternatively, use a `[dataassim.laplace.matern.<variable>]` block as below.
2. **Known covariance.** For a variable with at most `max_dense_size` rows (default `4096`), use a supplied
   covariance, e.g. `covariance = { permx = "K.npy" }`, or reconstruct the model covariance if PET drew
   that variable from `prior_<name>`. The `.npy` contains a square covariance or a vector of variances.
   The model route uses its specified mean and independent layers, as in PET's prior draw; the other
   routes use the ensemble mean. Set `max_dense_size = 0` to skip this step.
3. **Ensemble only or above the size limit.** Fit a sparse precision factor with graphite-maps. The
   default graph connects grid neighbours, expanded by two hops; without grid metadata the rows are
   independent. Override `parameter_graphs` (per-variable symmetric adjacency `.npz` files),
   `neighbourhood_expansion`, or `ridge_per_entry` (default `2.0`, graphite-maps' regularization per
   fitted row entry). Smaller ridge values weaken regularization; zero can fail with collinear samples.
   Every fitted row needs positive ensemble spread.

For example, with an imported ensemble:

```toml
[dataassim.laplace]
precision = { permx = "permx_precision.npz" }
covariance = { sor = "sor_variance.npy" }
neighbourhood_expansion = 2
```

These settings select the solver factor, not the generator for the initial ensemble. For large cases
where PET's variogram draw would itself be dense, supply the members via `ensemble.importstate`.
No EnIF configuration is read.

Example for a field in EGRID active-cell order, using the optional
[`matern-egrid`](https://github.com/KriFos1/Matern) Python package:

```toml
[dataassim.laplace.matern.permx]
egrid = "MODEL.EGRID"
field = { sigma = 0.8, range = 300.0 }
operator = { boundary = "robin" }
```

`field` configures `MaternField3` and `operator` supplies optional `build_operator` arguments.
The same SPDE operator defines covariance products, prior costs and draws. PET caches the
solver for K and uses transpose solves for nonsymmetric operators. For every prior the MAP
step uses the same AW solve. Storage for W is one state-length vector per Jacobian row:
`max_rank` bounds this for the projected variant; full Jacobian uses one per observation.

### Hierarchical models: `inla` and the `[dataassim.inla]` block

`scheme = "inla"`, `analysis = "laplace"` is for a state of two levels: a few *hyperparameters*, and *fields* that are
Gaussian once these are known. It integrates over the hyperparameters numerically and over the fields as a Gaussian,
so the ensemble has the uncertainty of both. A hyperparameter is a state variable, a number or a vector, that

- the prior of a field names in the place of a number, such as the angle or the range of its variogram, or
- the simulator takes, such as the position and the throw of a fault. List these in `hyper`.

```toml
[dataassim]
scheme = "inla"
analysis = "laplace"

[ensemble]
state = ["direction", "permx"]
prior_direction = { values = [0, 45, 90, 135] }
prior_permx = { vario = "exp", mean = "mean.npz", var = 1.0, range = 8, aniso = 3, angle = "direction", grid = [50, 40, 1] }
```

The simulator gets a hyperparameter only if it is no part of a prior. Hyperparameters that all have `values` are
enumerated, and each combination has the weight that its prior and the data give it. If none has, points are drawn, from
the prior and about the posterior mode, and weighted. An angle comes round again, so `values` suit it better than
`limits`, whose ends are not the same point to the search for the mode.

What the simulator needs is `run_vjp`. Then every point costs a fit of the fields (Levenberg-Marquardt), and the data are
linearised about its end, which is exact if they are linear in the fields. If they are, and the priors of the fields name
no hyperparameter, `run_moments` of the simulator replaces the fits (see `ensemble.protocols.ForwardSimulator`).
Thousands of points are then affordable, and the scheme takes **data without error** (variance `0`), which every member
meets exactly. `run_moments` may give a datum an infinite variance, as one that is not linear in the fields: that datum
weighs the states drawn from the others. With fits or without, a datum whose *error* has an infinite variance is
predicted only.

A fit starts at the mean of the fields and finds one mode. If the fields have more than one given the hyperparameters, as
an input whose square is measured, the others are lost to the evidence and to the members. `starts` gives every point
fits from other places as well, in pairs on opposite sides of the mean. Its evidence is then the sum over the modes that
they end at, and its members come from these modes by their shares of it. The modes that are summed are those that were
found: nothing tells whether the starts were enough. Where the data are flat in the fields at their mean, the fit from
there takes no step.
It cannot tell fields that say nothing of the data from a start between two modes. If its data are unmet as well, further
off than their errors allow once in a thousand times, it counts against the run, unless another fit ends at the same place.

| Key | Meaning | Default |
| --- | --- | --- |
| `hyper` | Names of the hyperparameters that the simulator takes. `[]` for a model without any; may be left out if a prior names one. | required otherwise |
| `points` | Number of points drawn. The search for the mode takes a tenth as many draws from the prior before them, which are not among the points. | `1000` |
| `draws` | States drawn for each member at the end if some data weigh them. | `4` |
| `tolerance` | A fit ends when the next Gauss-Newton step expects to lower the objective by less than this. The log evidence of its point is less exact than that, since its determinant moves with the end of the fit. | `0.001` |
| `max_iter` | Largest number of iterations of a fit. | `40` |
| `starts` | Fits of each point, an odd number: the first from the mean of the fields, the others in pairs on opposite sides of it. Their directions are drawn. The first pair is as far out as a draw of the prior of the fields, by its root mean square, and each further pair one standard deviation more. Every point costs that many times as much. | `1` |
| `step` | Finite-difference step of the search for the mode, in prior standard deviations. | `0.01` |

The result holds the points and their `weights`, the `log_evidence` of the data with its error, the `effective_size` (how
many independent draws the points are worth), and per datum the `marginals`: mean, standard deviation, and the share of
the variance that comes from the hyperparameters, without drawing a field. `success` is false, and the message says why,
if the points are worth less than the number of members, or if fits with more than 1 % of the weight ended early or
where they began with their data unmet. The
log evidence compares models that see the same data with the same errors. Its error is estimated from the weights, and
too small where few points carry most of the weight.

The prior of the fields and `posterior_samples` are options of `[dataassim.laplace]`, above. A field whose prior names a
hyperparameter is drawn by PET, not imported, and has at most `max_dense_size` cells. `limits` on a field are refused, as
are the options that `lowrankgn` refuses. The errors of the data are given and cannot be hyperparameters.

### ES-MDA: the `[dataassim.mda]` block

| Key | Meaning | Default |
| --- | --- | --- |
| `tot_assim_steps` | Number of inflated assimilation steps; one update each. | required |
| `inflation_param` | Inflation factor per step (a list) or one factor for all. The inverses must sum to 1. | `tot_assim_steps` for every step |

### SVGD: the `[dataassim.svgd]` block

Stein variational gradient descent (`scheme = "svgd"`, `analysis = "adjoint"`)
moves the members along the simulator's adjoint gradient of the data misfit,
one forward and one adjoint run per member per iteration. The simulator must
return a weighted adjoint: for the JutulDarcy wrapper, set
`weighted_adjoint = {parameters = [...]}` in `[fwdsim]` instead of `adjoints`;
the scheme hands it the weights. Parameters are matched to the state by name,
with `log_permx` also accepted for a state named `permx` **if that state
already holds log-permeability**. Name matching does not convert units or
apply a chain rule. For a state holding permeability itself, return its
permeability derivative.
Observations are not perturbed. Compressed data are not supported, nor `emp_cov` with fewer members than data.

The prior term of the gradient, `C_x⁻¹(μ − x)`, uses the mean and covariance of
a large sample of the prior, `prior_cov_samples` realisations that are never
simulated. The covariance is not formed; its inverse is applied through the
singular value decomposition of the sample. A sample describes at most
`prior_cov_samples − 1` directions of the state. In the others the prior term
is zero and the members move with the data term and the repulsion only, so use
more realisations than state variables where that is affordable.

| Key | Meaning | Default |
| --- | --- | --- |
| `maxiter` | Largest number of iterations. | `50` |
| `stein_tol` | Stop when the root-mean-square size of the Stein direction is below this fraction of its size in the first iteration. The direction is what moves the members, so it is zero where SVGD has converged. On a linear-Gaussian problem with a known posterior the spread is within 1% of the posterior's at `0.001` and within 3 to 15% at `0.01`. With a fixed step size (`adagrad`, `gd`) the direction may level off above the tolerance, and the run then takes `maxiter` iterations. `0` switches the criterion off. The run table of the log shows the size in percent of the first, in the column `Φ (%)`. | `0.001` |
| `stein_change` | A second condition for the stop on `stein_tol`. When given, the run stops only when the Stein direction is below `stein_tol` of its first size and has also changed by less than this fraction of its size since the iteration before, so a run whose direction is still falling goes on. | not used |
| `optimizer` | How the Stein direction becomes a step: `adagrad` (as in the paper), `adam`, `gd` (plain gradient descent) or `lbfgs` (limited-memory BFGS without a line search; the step is capped at `step_size`). | `adagrad` |
| `step_size` | Step size of the optimizer. With `adagrad` and `adam` a step is about this many prior standard deviations in every variable; with `gd` it multiplies the direction itself, so the right value depends on the size of the gradients; with `lbfgs` it is the largest root-mean-square step, in prior standard deviations. | `0.1` |
| `autocorr` | `adagrad` only: memory of the squared direction. | `0.9` |
| `beta1`, `beta2` | `adam` only: memory of the direction and of its square. | `0.9`, `0.999` |
| `memory` | `lbfgs` only: number of earlier steps the curvature is estimated from. | `10` |
| `prior_cov_samples` | Number of prior realisations the prior mean and covariance are estimated from. Drawn from the `prior_<name>` blocks; with `importstate`, the first `prior_cov_samples` realisations of that file (the members are its first `ne`). `0` switches the prior term off. | `1000`; with `importstate`, every realisation in the file |
| `prior_cov_energy` | Truncation of the prior sample's singular values, as `energy`: a fraction, or a percentage when greater than 1. Truncated directions get no prior term. | `1` (keep all) |
| `prior_cov_estimate` | How the prior covariance is estimated from the realisations. `sample`: their sample covariance, which has at most `prior_cov_samples − 1` directions. `graph`: a sparse factor of the inverse covariance fitted to them on the graphs of the state, as EnIF fits its prior precision (`graphite-maps`); it has every variable that varies in the realisations, also when there are fewer realisations than variables. The graphs and their reach are EnIF's: `parameter_graphs` and `neighbourhood_expansion` under `[dataassim.enif]`, or nearest neighbours from the `grid` of a `prior_<name>` block. A state without either gets independent variables. `prior_cov_energy` is not used with `graph`. | `sample` |
| `kernel` | `p-kernel` (refitted each iteration), `gaussian` (median rule), `imq`, the inverse multiquadric `(1 + d²/σ²)^(-1/2)`, which falls off slowly with distance, or `p-imq`, its p-variant `(1 + (d/σ)^p)^(-1/2)` with `p` and `σ` refitted each iteration to the two percentiles of the p-kernel. | `p-kernel` |
| `alpha` | Percentile level the p-kernel and `p-imq` are fitted to: the kernel is `1 - alpha` and `alpha` at the `alpha` and `1 - alpha` percentiles of the members' distances. | `0.05` |
| `imq_level` | `imq` only: the value of the kernel for two members at the median distance from each other, between 0 and 1; `σ` is refitted to it each iteration. It is the weight such a member's gradient gets in the other's direction: a high value keeps the members spread, a low value lets each follow its own gradient and the ensemble narrows. By default `1/√N` for `N` members (`σ² = med(d)² / (N − 1)`): the gradients of the other members then weigh as much as a member's own when they point in unrelated directions. | `1/√N` |

### EnIF: the `[dataassim.enif]` block

Settings for the `enif` analysis flavour of ES-MDA (see
[the EnIF tutorial](tutorials/enif.md)). Spatial dependence is specified by
parameter graphs rather than localization: the flavour rejects `localization`,
`localanalysis`, `multilevel` and `emp_cov`.

| Key | Meaning | Default |
| --- | --- | --- |
| `parameter_graphs` | Maps state names to NetworkX graphs, SciPy sparse adjacency arrays, or `.npz` files written with `scipy.sparse.save_npz`. Without one, a state with `grid` metadata in `prior_<name>` gets nearest-neighbour connectivity, and a state without it independent nodes. | none |
| `neighbourhood_expansion` | Graph hops used when fitting the prior precision. | `2` |
| `neighbor_propagation_order` | Graph hops the update propagates through. | `15` |

### Localization: the `[dataassim.localization]` block

`name` selects the strategy; `pipt.localization.available_localizations()`
lists them, `register_localization` adds one. All strategies take `field`
(grid dimensions as a list of integers) and an optional `actnum` (`.npz` mask).

A block that gives no `name` is still understood: the mode is inferred from the
keyword that used to select it — `autoadaloc`, `localanalysis` or `dist_loc` (as a
key or as a bare value), a `.p`/`.pkl` mask file for `distance_loc`, and none of
them for the parallel update. An explicit `name` always wins.

| `name` | Keys | Meaning |
| --- | --- | --- |
| `autoadaloc` | `threshold` (`adaptive`, `fixed`, `universal`), `cutoff`, `type` (`hard`, `soft`, `sigm`), `projection` (`rank-r`, `ensemble`), `parameters` | Auto-adaptive localization from the correlations the ensemble itself shows. `cutoff` is how many noise standard deviations a correlation must clear (default `0.3`); it is also read from `nstd`, or from the value of `autoadaloc` itself. |
| `distance_loc` | `taper_func` (`gaspari_cohn`, `furrer_bengtsson`, `region`), `entries` (list of rows or a `.csv`) | Distance-based tapering around each datum: per entry a data type, report label, parameter, radius, anisotropy and vertical range. |

`localanalysis` and the parallel update are **not supported**: both need per-subset
observation machinery the scheme rewrite replaced, and naming either raises a
`ConfigError` saying so. Use `distance_loc` or `autoadaloc` instead.

### Seismic compression: the `[dataassim.compress]` block

Observed vintages named in `compress_data` are wavelet-compressed when read,
and every prediction of that data type is reduced to the same leading
coefficients as it enters the prediction matrix.

| Key | Meaning |
| --- | --- |
| `compress_data` | Data type (or list) to compress. |
| `dim` | Grid dimensions of a vintage. |
| `mask` | One `.npz` (key `mask`) per vintage; a missing file means all cells active. |
| `level`, `wname` | Wavelet decomposition level and PyWavelets wavelet name (`db2`). |
| `threshold_rule`, `th_mult`, `use_hard_th`, `keep_ca` | `universal` or `bayesian` thresholding, its multiplier, hard vs soft thresholding, whether the approximation coefficients are kept. |
| `inactive_value`, `order`, `min_noise`, `colored_noise` | Fill value outside the mask, flatten order (`C`/`F`), noise floor per vintage, per-subband noise estimate. |
| `use_ensemble` | Not supported; refused with the reason. |

`post_process_forecast` (flag) additionally divides `sim2seis` data types by
the factor in `scale_results.pkl`, when that file is present.

### Restart

| Key | Meaning | Default |
| --- | --- | --- |
| `restartsave` | Write a checkpoint after the prior forecast and every accepted iteration. Flag. | off |
| `restart` | Resume from the checkpoint instead of starting. Flag. | off |
| `restart_file` | Path of the checkpoint. `restartfile` is the older spelling. | `<scheme>_restart.pkl` |

A resumed run continues the interrupted one exactly: the checkpoint carries the
loop's bookkeeping, the scheme's state and the ensemble's state, prior,
forecast and random stream.

### Output

| Key | Meaning | Default |
| --- | --- | --- |
| `savefolder` | Folder for results. `save_folder` is the older spelling. | `Results` |
| `nosave` | Write no result files at all. *Presence.* | off |
| `savedata` | Attribute names saved per iteration to `assimilation_result_{i}.npz` (iteration 0 is the prior); `state` expands to one array per variable. `analysisdebug` is the deprecated spelling. | none |
| `iterinfo` | Python modules (`name.py`) whose `main(scheme)` runs after the prior and every accepted iteration. | none |
| `obsvarsave` | Also save the observed data and variance frames as `obs_data.pkl` and `obs_var.pkl`. Flag. | off |
| `qa`, `qc` | Run quality-assurance plots / quality-control statistics after the prior and every iteration. *Presence.* | off |
| `logit`, `logger_name` | Whether to log, and the log file. | on, `ASSIM.log` |

`screendata` is not supported and says so.

## `[ensemble]`

| Key | Meaning | Default |
| --- | --- | --- |
| `ne` | Ensemble size. | `100` when a prior is generated |
| `state` | State variable name(s). | required (or `controls`) |
| `prior_<name>` | Prior of each state variable; see below. | required unless `importstate` |
| `importstate` | `.npz` with one `(n, ne)` array per state variable, used instead of generating a prior. `importstaticvar` is the older spelling. | none |
| `seed` | Seed for the run's private random stream: prior, perturbed observations, outlier and crash replacement, localization shuffles. Without it NumPy's global stream is used. | none |
| `save_prior` | Write the generated prior as `prior_ensemble.npz`. Flag. | on |
| `sim_limit` | Wall-time limit passed to the simulator. | none |
| `disable_tqdm` | Hide progress bars. Flag. | off |
| `multilevel` | Multilevel ES-MDA and EnOpt: `levels`, `en_size` (members per level), `ml_weights` or `cov_wgt` (weights per level, normalised). In popt a single control vector runs on the finest level unless `function(x, level=...)` says otherwise, and the gradient compares the members of each coarser level with the objective of the mean state on that same level (one extra simulation per level and gradient). `en_size = [ne, 0]` gives a coarse gradient with fine trial steps. | none |
| `savefolder` | Folder for popt's `save_prediction` output. | `Predictions` |

### `[ensemble.prior_<name>]`

| Key | Meaning |
| --- | --- |
| `mean` | A number, a list per cell, or a `.npz` holding the mean field. |
| `var` (or `variance`) | Variance per layer. |
| `range` (or `corr_length`), `aniso`, `angle`, `vario` | Variogram of a field prior: the shorter range in cells, the ratio of the longer to it, the direction of the longer in degrees clockwise from the first axis of the grid, and the type (`sph`, `exp`, `gau`). |
| `grid` | `[nx, ny, nz]`; scalars are `[1, 1, 1]`. |
| `limits` | `[lower, upper]` the realisations and every update are clipped to. A number with `limits` and no `var` is uniform between them. |
| `values`, `weights` | For a number that takes one of these `values`, with probabilities in proportion to `weights` (default: equal). |

`var`, `range`, `aniso` and `angle` may name another state variable in the place of a number (`angle = "direction"`).
Each member of the prior is then drawn with its own draw of that variable. The scheme `inla` is made for such priors.
ES, EnKF, ES-MDA and the EnRML schemes run with them if every `var` is a number, but learn next to nothing about the
named variable, since its covariance with the data is about zero. The other schemes refuse them.

### popt additions

| Key | Meaning | Default |
| --- | --- | --- |
| `controls` | `{name: {initial or mean, var/variance or std ('5%' of the range needs limits), limits}}`; values may be `.npy`, `.npz` or `.csv` files. | required |
| `natural_gradient` | Gaussian ensemble: scale the gradient by the covariance. Flag. | on |
| `num_models` | Realisations per control for robust optimisation. | `1` |
| `save_prediction` | Pickle each forecast under `savefolder` with this name. | none |
| `marginal`, `theta` | Generalized ensemble: marginal family (`BetaMC`, `Beta`, `Logistic`, `TruncGaussian`, `Gaussian`) and its parameters. | `BetaMC` |

## `[optim]`

Options every optimizer takes (`popt.optimization_methods.OptimizerBase`):

| Key | Meaning | Default |
| --- | --- | --- |
| `maxiter` | Number of update iterations. | `100` |
| `ftol`, `xtol`, `gtol` | Stop on relative objective change, on state-change norm, on projected-gradient infinity norm. | `1e-5`, `1e-8`, `1e-5` |
| `transform` | Optimise in the unit cube `[0, 1]^n` (needs bounds). Flag. | off |
| `saveit`, `savefolder` | Save the result after every iteration, and where. | off, `Iteration_Results` |
| `restart`, `restartsave`, `restart_file` | Checkpointing, as for the schemes. | off, off, `<optimizer>_restart.pkl` |
| `logit`, `logger_name` | Whether to log, and the log file. | on, `OPTIM.log` |
| `fun0`, `jac0`, `hess0` | Starting values to reuse instead of evaluating. | none |
| `epf` | Exterior penalty: `r`, `r_factor`, `tol_factor`, `conv_crit`, `max_epf_iter`, `advance_on_failure`. `conv_crit` is compared against the mean penalty with `r` divided out, so the objective must write `penalty` into the `epf` dict it is handed. A step that fails ends the run, whatever the violation; with `advance_on_failure = true` it ends only the current penalty iteration, so `r` is raised and the run goes on from the same point (default `false`). | none |

Per optimizer:

| Optimizer | Keys |
| --- | --- |
| `EnOpt` | `tol`, `alpha` (or `step_size`), `alpha_cov`, `beta`, `nesterov`, `alpha_maxiter`, `resample`, `cov_factor`, `hessian`, `normalize`, `optimizer` (`GD`, `Adam`, `AdaMax`, `Steihaug`), `natural_gradient` (whether `jac` is the ensemble gradient Cov(F, x), which under `transform` is divided by the bound range rather than multiplied like a derivative; default: the ensemble's own setting), `ftol` (relative objective-change stop of the base loop; defaults to `tol`, an explicit value wins; `ftol = 0` stops only when no improving step is found, as the old `popt.loop` did) |
| `EnSQP` | `hessian` (`bfgs`, `ensemble`), `scaling` (`sample`, `cov`), `hess_min_eig`, `ctol`, `max_step`, `alpha_maxiter`, `armijo_c1`, `resample`, `cov_factor`, `mu0`, `natural_gradient`. Constrained optimization: the objective returns `{'f': ..., 'c_eq': ..., 'c_iq': ...}` (an inequality holds when `c_iq >= 0`), and the gradient, the constraint Jacobian and the Hessian of the Lagrangian all come from one ensemble. Not combined with `epf`. |
| `GenOpt` | `tol`, `alpha` (or `step_size`), `alpha_theta`, `alpha_corr`, `beta`, `nesterov`, `alpha_maxiter`, `resample`, `cov_factor`, `normalize`, `optimizer` (`GD`, `Adam`). Takes `args = (theta, corr)`, a `jac_mut` mutation gradient, and an optional `corr_adapt` (a `CMA` instance or any callable). |
| `LineSearch` | `step_size`, `step_size_max`, `step_size_adapt`, `c1`, `c2`, `rho`, `lsmaxiter`, `lsmethod` (0 backtracking, 1 Wolfe), `normalize`, `recompute_jac`, `hess0_inv` |
| `TrustRegion` | `trust_radius`, `trust_radius_max`, `trust_radius_min`, `trust_radius_cuts`, `rho_tol`, `eta1`, `eta2`, `gam1`, `gam2`, `resample`, `convergence_criteria` |
| `SmcOpt` | `tol`, `alpha`, `alpha_maxiter`, `resample`, `cov_factor`, `inflation_factor`, `survival_factor`, `best_func` |

The constructors document each key.

## `[simulator]` (or `[fwdsim]`)

PET reads a few keys; the rest belong to the simulator wrapper.

| Key | Meaning | Default |
| --- | --- | --- |
| `datatype` | Data types the simulator reports, in order. | required |
| `reporttype`, `reportpoint` | Name and values of the report labels: a list, a `.csv`/`.txt`/`.yaml` file, or `{start, end, freq}` for a date range. | required by most wrappers |
| `parallel` | Members run at once in a local process pool; `1` runs them in sequence. | `1` |
| `hpc` | Run the members through the wrapper's HPC queue in batches of `parallel`. Flag. | off |
| `compute_adjoints` | The wrapper returns `(prediction, adjoint)` per member; the adjoints reach the analysis as an `(nd, nx, ne)` array. A wrapper in weighted-adjoint mode returns one gradient per parameter instead (a Series indexed by parameter name), and they reach the scheme as an `(nx, ne)` array. Flag. | off |
| `saveforecast` | Save each full forecast (`sim_results.pkl`) and the reconstructed compressed vintages (`rec_results.pkl`). *Presence.* | off |

## Legacy text files

`.pipt`/`.popt` files keep the ensemble's keys in the `DATAASSIM` block and
lower-case every value, so data-type names written in upper case must match
lower-case columns. `pet convert my_case.pipt` writes the same content as TOML,
and `pet migrate` updates a file from `daalg` to `scheme`.
