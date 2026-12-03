# GLEAM — Quick start

GLEAM fits Keplerian orbits using radial velocities (RV), two-dimensional absolute astrometry (AST), one-dimensional along-scan astrometry (AL), and companion-relative astrometry (IMG). The generator prepares the C model and its configuration for you.

## 1. Generate and run a model

### Before you start

GLEAM requires Python 3.9+ (standard library only for the generators), a C compiler with MPI (e.g. Open MPI or MPICH), and `make` on Linux. After extracting the package, open a terminal in the directory containing `make_gleam.py`. Keep the two Python generators and the bundled `share/` directory together.

### Step 1. Generate the model directory

Use `make_gleam.py` to select the observational data combination and the number of companions.

| Model | Observational data |
|---|---|
| `AL` | Along-scan astrometry |
| `AST` | Two-dimensional absolute astrometry |
| `RV` | Radial velocities |
| `AL_IMG` | AL + relative astrometry |
| `AL_RV` | AL + radial velocities |
| `AST_IMG` | AST + relative astrometry |
| `AST_RV` | AST + radial velocities |
| `IMG_RV` | Relative astrometry + radial velocities |

**Example 1: one companion, AST only.**

```bash
python3 make_gleam.py --model AST --n-companions 1 --outdir SIMU_AST --copy-share
```

**Example 2: two companions, AL + IMG.** We will use this example in the remaining steps.

```bash
python3 make_gleam.py --model AL_IMG --n-companions 2 --outdir SIMU_AL_IMG --copy-share
```

**Example 3: two companions, AST + RV from three independent instruments or data sources.**

```bash
python3 make_gleam.py --model AST_RV --n-companions 2 --n-rv-sources 3 --outdir SIMU_AST_RV --copy-share
```

The main options are:

| Option | Meaning |
|---|---|
| `--model` | Select one of the eight models above. |
| `--n-companions` | Number of Keplerian companions to fit. |
| `--n-rv-sources` | Number of independent RV sources (default: 1; relevant only to models with RV). |
| `--outdir` | Directory in which the fitting program is generated. |
| `--copy-share` | Copy the bundled shared C source files and Makefile into the model directory. |
| `--img-assignment` | IMG companion assignment: `id` (default) or `auto`. |

Always include `--copy-share` for a new fitting directory. Keep the bundled shared files as a matched set. The default proposal mode is 2; see Section 2 if you need to change it.

**Optional: choose the IMG assignment mode.**

For models containing IMG data (`AL_IMG`, `AST_IMG`, and `IMG_RV`), choose the assignment mode according to whether the observed companion identities are known.

| Assignment option | When to use it |
|---|---|
| `--img-assignment id` (default) | Known identities: enter companion IDs 1 to N in column 6. If only some identities are known, enter 0 for the unknown detections. |
| `--img-assignment auto` | Unknown identities: ignore column 6 and allow the likelihood to match all detections automatically. |

For two companions with known IMG identities:

```bash
python3 make_gleam.py --model AL_IMG --n-companions 2 \
    --img-assignment id --outdir SIMU_AL_IMG --copy-share
```

For two companions with unknown IMG identities:

```bash
python3 make_gleam.py --model AL_IMG --n-companions 2 \
    --img-assignment auto --outdir SIMU_AL_IMG_auto --copy-share
```

Both assignment modes automatically use the RA/Dec error correlation `rho` in column 7 of the IMG data. Enter 0 for independent coordinate errors, or the measured correlation coefficient for correlated errors. No additional command-line option is needed. To change the assignment mode, regenerate the model in a fresh directory and compile it again. See Section 3 for the detailed IMG input format.

The generated `SIMU_AL_IMG/` directory contains:

```text
SIMU_AL_IMG/
├── user_logll.c       # Model-specific likelihood
├── input.ini          # Data, prior bounds and sampling settings
├── parameters.json    # Sampled parameter names, order and periods
├── README.md          # Model-specific input format and conventions
├── Makefile
└── ...                # Shared C source and header files
```

If you need several data combinations, you can also generate all eight branches at once (optional):

```bash
python3 make_gleam.py --all --n-companions 2 --n-rv-sources 1 --outdir generated_N2 --copy-share
```

Each branch will have its own subdirectory. Complete Steps 2–5 separately for each branch you actually want to run.

### Step 2. Generate the prior file

From the package directory (the same directory used in Step 1), run:

```bash
python3 generate_prior.py --output SIMU_AL_IMG/user_prior.c
```

The prior generator automatically reads `SIMU_AL_IMG/parameters.json` to determine the number and order of sampled parameters and writes `user_prior.c` into the fitting directory. Uniform priors are used by default. You do not need to calculate the parameter count yourself or edit the Python script for an ordinary run.

If you need Beta or truncated Gaussian priors, see Section 4. The numerical prior bounds are set in `input.ini` in the next step. When selecting another model, replace `SIMU_AL_IMG` in the command with that model's output directory.

### Step 3. Prepare the input files

Open the generated `SIMU_AL_IMG/README.md` first. It describes the required row and column layout, units and parameter order for the selected branch.

**3.1 Prepare `input.dat`.** Create the file in `SIMU_AL_IMG/` using the format in the branch README. The first row (row 0) contains model-specific metadata; subsequent rows contain the observations. Use numeric values separated by whitespace, without a text header. All rows must have the same number of columns. Pad unused columns with zeros, taking care to preserve the defined metadata and optional observation columns. For RV data, source IDs start at 0; for known IMG companions, IDs start at 1 (see Section 3).

**3.2 Edit `input.ini`.** Open the generated configuration and replace every `TODO_FILL` with a suitable numerical value. In particular:

- `ndim_data`: total number of columns in `input.dat`, including padding.
- Fixed stellar quantities (where requested), such as `Mstar_Msun` in solar masses.
- `para0_min`, `para0_max`, ..., `para(N_parm-1)_min`, `para(N_parm-1)_max`: lower and upper prior bounds for each parameter. The comments and `parameters.json` identify the parameters and their order.

For example, if the AL_IMG input matrix has 13 columns, the stellar mass is 1.32 solar masses, and an eccentricity has a uniform prior over 0–0.99, the corresponding entries would be:

```ini
Data_file:              input.dat
ndim_data:              13
Mstar_Msun:             1.32
para1_min:              0.0
para1_max:              0.99
```

These values are illustrative, not recommended bounds for every system. Fill all remaining `TODO_FILL` entries with values appropriate for your target. Choose physically valid ranges (positive periods and parallax, 0 <= eccentricity < 1, -1 <= cos i <= 1, non-negative jitter). Leave `N_parm` at its generated value.

For the first run, keep the default sampling and proposal settings. No manual proposal widths are needed. If the fit is difficult, Section 2 explains which settings to try next.

Before compiling, the model directory should contain `input.dat`, the completed `input.ini`, `user_logll.c`, `user_prior.c`, and the shared source files and Makefile.

### Step 4. Compile and run

Enter the generated model directory and compile:

```bash
cd SIMU_AL_IMG
make
```

The executable is `a.out`. If the model has already been compiled and you have changed the C files or regenerated the prior, rebuild it using:

```bash
make clean
make
```

Run the fitting program with MPI:

```bash
mpirun -np 8 ./a.out
```

The default configuration uses eight temperature chains (`N_beta: 8`). The number of MPI processes after `-np` must equal `N_beta`. If you change the chain count, also provide a matching temperature ladder in `Beta_Values`.

For Open MPI on a local Linux computer, you may optionally use the following command if you want to allow hardware threads or oversubscription:

```bash
mpirun --use-hwthread-cpus --oversubscribe -np 8 ./a.out
```

On a Linux server, you may also run the program in the background and save terminal output to a log:

```bash
nohup mpirun -np 8 ./a.out > output.log 2>&1 &
```

Use a fresh model directory or an unused `results_dir` for each new run. Existing chain files are appended rather than overwritten. Do not mix chains from different runs.

### Step 5. Locate the output chains

By default, GLEAM runs 1,000,000 steps per temperature and saves its output in `chains/` within the fitting directory. The default temperature ladder places the cold chain (beta = 1) at rank 7, so the corresponding posterior samples are in `chains/chain7.dat`. If you change the ladder, verify the cold-chain index using `chains/Beta_Values_in_stack.dat` and your configuration.

Each saved row contains the `N_parm` sampled parameters in the order given by `parameters.json`, followed by three columns:

```text
tempered log-posterior (beta * log-likelihood + log-prior)
iteration number
cumulative accepted-step count
```

Only use samples after the proposal adaptation stage (`N_stoptune`) for posterior inference, and discard additional burn-in if needed. A completed run does not by itself guarantee that the posterior has been adequately explored.

## 2. Choose a proposal mode (optional)

A proposal determines how the sampler suggests the next parameter values. Small steps can move too slowly; excessively large steps are often rejected. Start with the default mode rather than tuning every parameter by hand.

Change `Proposal_Mode` in `input.ini` (no recompilation required):

| Mode | What it does | When to choose it |
|---|---|---|
| 0 | Original Nii-C automatic tuning | Baseline or compatibility with older configurations |
| 1 | User-specified step sizes | You already know suitable step sizes for every parameter |
| **2 (default)** | Automatically estimates individual step sizes from local posterior curvature | Recommended first choice for most fits |
| 3 | Automatically learns correlated steps (Mode 3 v2) | Try for strongly correlated parameters, especially when Mode 2 moves slowly despite reasonable acceptance |

Mode 3 is an experimental advanced option, not a guaranteed improvement. It combines local curvature, warm-up empirical covariance and independent moves. The v2 version retains usable local covariance information across periodic-coordinate changes. All proposal adaptation ends at `N_stoptune`.

For Mode 1 only, add a positive absolute step width for **every** sampled parameter, using the same zero-based order as `parameters.json`. For example, `para0_proposal: 8.0` means 8 in the units of parameter 0, not 8% of its prior range. Manual widths are applied at `N_stoptune` after original tuning; for all-temperature manual mode, widths are divided by sqrt(beta). Do not add these entries for modes 0, 2 or 3.

### What to try if a fit is difficult

First check data units, parameter order, reasonable prior bounds and whether the observations actually cover the orbit. A proposal cannot recover information that the data do not constrain. Then try one sampling change at a time.

The default automatic settings are:

```ini
Proposal_Mode:          2
Proposal_Cold_Only:     1
Proposal_Calib_Begin:   200000
Proposal_Calib_Interval: 100000
N_stoptune:             500000
N_iter:                 1000000
```

| Setting | Meaning | How to adjust |
|---|---|---|
| `Proposal_Cold_Only` | 1: selected proposal on the cold chain only; 0: on every temperature | Try 0 if exploration remains poor. Each temperature adapts separately in automatic modes; this costs extra work. |
| `Proposal_Calib_Begin` | Step at which automatic calibration first begins (modes 2/3) | Try 100000 instead of 200000 to start earlier; if the early orbit is still far from a plausible solution, a later start may be safer. |
| `Proposal_Calib_Interval` | Steps between calibrations (modes 2/3) | Try 50000 instead of 100000 for more frequent updates. Very short intervals can yield noisy estimates and increase overhead. |
| `N_stoptune` | Step at which adaptation stops | Default 500000. Increase only if more warm-up is needed, leaving enough production steps afterwards. |

A useful next trial for a difficult, strongly correlated orbit (not a new universal default):

```ini
Proposal_Mode:          3
Proposal_Cold_Only:     0
Proposal_Calib_Begin:   100000
Proposal_Calib_Interval: 50000
N_stoptune:             500000
N_iter:                 1000000
```

Try the all-temperature setting first with Mode 2 if you want to isolate its effect; then compare Mode 3 under the same data, priors and sampling budget. Do not tighten priors or inflate quoted uncertainties just to obtain a better-looking fit. Different random seeds are useful for independent repeats.

For modes 1–3, keep `Tune_Ladder: 0`. `N_stoptune` must be less than `N_iter` and a multiple of `n_iter_a_stack` (default 5000). For modes 2/3, begin must be non-negative and below `N_stoptune`; interval must be positive. Both must be multiples of `n_iter_a_stack`. Mode 0 ignores the new proposal controls; Mode 1 ignores begin and interval. Leave other advanced controls unchanged unless you have a specific reason to tune them.

## 3. Prepare IMG and AST uncertainties

### IMG: companion IDs and correlated coordinate errors

For `AL_IMG`, `AST_IMG` and `IMG_RV`, the default IMG row format is (one-based columns):

```text
 tJD       dRA*     dDec    sigma_RA*  sigma_Dec  companion_id  rho
2459000.0  100.0    200.0   0.10       0.15       1             -0.8
2459000.0  -30.0     20.0   0.20       0.20       2              0.0
```

Offsets and uncertainties are in mas. `companion_id = 1..N` refers to the sampled companion order; `0` means automatic matching. IDs for different detections in the same epoch must be distinct if nonzero. Row 0 lists the number of detections (`Mi`) per IMG epoch. The two illustrative rows above form one epoch with `Mi=2`.

Column 7 is the dimensionless RA/Dec error correlation `rho`, with finite `|rho| < 1`; use zero for independent errors. GLEAM uses a normalized two-coordinate Gaussian with off-diagonal covariance `rho * sigma_RA* * sigma_Dec`. No IMG jitter is sampled.

In both assignment modes, column 7 is always read when present. Use 0 if no correlation is supplied, and keep column 6 as a placeholder (0 if unused) in `auto` mode. The correlation coefficient is the last field of the seven-column IMG record, not necessarily the last column of the full padded input matrix: pad unused columns after it with zeros and keep `ndim_data` consistent. If the entire input matrix has fewer than seven columns, rho is treated as zero for legacy compatibility; otherwise each row must be padded to the declared width. Move old metadata out of the reserved columns. To ignore old companion IDs, regenerate using `--img-assignment auto` and recompile. All detections are assumed to be companion sources, not background objects. For unknown IDs, the existing likelihood sums over legal one-to-one assignments without matching-count normalization; do not use it directly for evidence comparisons across different assignments/models.

### AST: per-epoch covariance

AST column 12 (one-based) is the RA/Dec covariance in **mas²**, not rho. If given rho, enter `rho * sigma_RA* * sigma_Dec`. Set it to zero for independent errors. Use at least 12 columns and pad the entire matrix to the same width. AL and RV formats are unchanged. These are within-epoch coordinate covariances, not correlations between different epochs.

## 4. Optional prior distributions and conventions

Uniform priors require no extra options. To generate a Beta prior on selected parameters, for example eccentricities at indices 1 and 8 in a two-companion AL_IMG model:

```bash
python3 generate_prior.py --output fit/user_prior.c --beta 1,8
```

`--beta` uses Beta(0.867, 3.03) mapped to the selected parameter's bounds; `--trunc-gaussian` uses a Gaussian centered at the midpoint with standard deviation one tenth of the prior range, truncated to those bounds. Indices must match `parameters.json`. Recompile after regenerating the prior. Custom prior files must supply `proposal_bounds` and match the model's sampled parameter order.

All models use companion-relative `omega` and the phase `tau_frac = M(t_ref)/(2*pi)`. Full-period phase and angle bounds wrap periodically; restricted bounds reflect in the original independent proposal. AST and IMG use Delta alpha* = Delta alpha cos(delta). RV sources have independent offsets and jitters. AL-only integrates five linear astrometric coefficients; AL_IMG and AL_RV integrate four and sample parallax. The flat integration measure is improper and does not define an absolute Bayesian evidence normalization across different linear-prior models.
