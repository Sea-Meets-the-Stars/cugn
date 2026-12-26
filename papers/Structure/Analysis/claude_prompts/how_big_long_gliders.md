# How big/long is enough, with 10 gliders?

## Goals

We wish to examine how large a survey box and how long a record are required
to establish the sign of the energy cascade in the QG model when the
velocity field is sampled by a set of 10 gliders, not at every grid point.

This repeats the analysis of `how_big_long.md` (the "Eulerian" analysis,
where every grid point of a box was sampled) for glider sampling, and only
for box sizes of 300 km or less.

## Context

This is your primary context:

- This Repository, especially the code in the papers/Structure/Analysis/py
  and papers/Structure/Analysis/QG folders.
- The paper's Overleaf: `Projects/Overleaf/Energy_Cascade`
- `how_big_long.md` in this folder: the Eulerian analysis that this one
  extends. Its Q&A/Results and Q&A/Non-negativity (Rounds 1–4) hold the
  results and decisions summarized below.
- The other prompt docs in this folder, and `Analysis/QG/gliders_in_qg.md`
  and `Analysis/QG/glider_analysis.md` for the existing glider sampling.

### What the Eulerian analysis did (summary of `how_big_long.md`)

**Model.** `$OS_DATA/QG/QGModelOutput20years.nc`: two-layer QG, 7200 daily
snapshots, 256 × 256 grid, doubly periodic, 1000 km on a side
(dx = 3.90625 km). Upper layer only. Analysis record: time indices
1825–7199 (5375 days, 14.7 yr after spin-up). The deformation wavelength is
about 92 km.

**Quantity.** The corrected third moment of the longitudinal velocity
increment, `duL3_c` = S3 − 3 S1 S2 + 2 S1³, with S1, S2, S3 the raw moments
averaged over the survey (`qg_ensemble.centered_s3`). It is positive for an
inverse cascade. The truth (whole periodic domain, whole record) peaks at
93 km with 2.56e-5 (m/s)³ and is positive at every r below 228 km.

**Engine and products.**

- `Analysis/py/qg_box_sf.py` computes, for every box of every size and every
  day, the moments S1, S2, S3 in 5 km bins out to 250 km ("Level 0":
  `$OS_DATA/QG/BoxSF/qg_box_sf_L{L}km.nc`, on `profx` only).
- Box sizes L = 100, 150, 200, 250, 300, 400, 500, 700, 1000 km, as
  non-overlapping square tiles (100, 36, 25, 16, 9, 4, 4, 1, 1 boxes).
- Survey lengths T = 100, 182, 365, 730, 1095, 1825 d, as non-overlapping
  windows counted back from day 7199 (`qg_ensemble.make_windows`).
- One realization per (tile, window): 21 364 in all; 5300, 1908, 1325, 848,
  477 at T = 100 d for L = 100, 150, 200, 250, 300 km.
- `Analysis/py/qg_howbig.py`: per-realization curves and measurements
  ("Level 1", table `Analysis/Outputs/qg_howbig_realizations.parquet`) and
  the original three reliability criteria (peak location, peak amplitude,
  positivity to 150 km).
- `Analysis/py/qg_howbig_sign.py`: the sign test below; tables
  `Analysis/Outputs/qg_howbig_sign_{realizations,rates,batchcorr,mindesign}.*`.
- `Analysis/py/figs_howbig.py`: figures in `Analysis/Figures_new/`
  (`fig_howbig_sign.png`, `fig_howbig_ensemble.png`, and six others).

**The sign test** (designed in Q&A/Non-negativity; JXP's decisions).

- Target: the sign of the cascade over 15–70 km, not the shape of the curve.
- Statistics: `mean3`, the plain mean of `duL3_c` over the eleven 5 km bins
  with 15 ≤ r ≤ 70 km (leads in the paper), and `eps`, the fit of
  `duL3_c` = (3/2) ε r over the same bins (`qg_ensemble.fit_eflux`).
- Error: batch means. The survey is cut into K = floor(T/25 d) consecutive
  batches of equal length; the statistic is computed in each batch (centred
  on the batch's own means); the standard error is the standard deviation of
  the K values divided by √K.
- Decision: one-sided Student-t limits with K − 1 degrees of freedom, at
  95% and 99%. *Positive established* if x − t se > 0; *negative reported*
  if x + t se < 0; otherwise *indeterminate*.
- A design (L, T) is sufficient if at least `P_min` = 0.90 of surveys
  establish the sign.
- The sign test is a separate metric from the original three criteria.
- The 10-day block bootstrap used earlier is too optimistic (its "95%"
  limit covers 0.77–0.88) and is kept only for comparison.

**Eulerian results for the box sizes of interest here** (fraction of surveys
that establish the sign; ε, 25-day batches, one-sided 95%; `mean3` is within
a few percent):

| L (km) | 100 d | 182 d | 1 yr | 2 yr | 3 yr | 5 yr |
|---:|---|---|---|---|---|---|
| 100 | 0.17 | 0.27 | 0.44 | 0.68 | 0.81 | 0.94 |
| 150 | 0.29 | 0.51 | 0.76 | 0.97 | 1.00 | 1.00 |
| 200 | 0.48 | 0.81 | 0.97 | 1.00 | 1.00 | 1.00 |
| 250 | 0.73 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 |
| 300 | 0.89 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

- With full sampling, P ≥ 0.90 at 95% needs 300 km or 250 km for 6 months,
  200 km for 1 yr, 150 km for 2 yr, 100 km for 5 yr. At 99% the times
  roughly double.
- Spurious negatives are at most 1.4% (100 km × 100 d) and absent for
  L ≥ 250 km.
- The noise is set by how few independent eddies a box holds, not by the
  number of pairs: the scatter falls as L^−1.58 T^−0.50.
- The original three criteria were never met within 5 yr for L ≤ 300 km.

**Decisions carried over** unless changed here: squares only; T ≥ 100 d; the
full 14.7-yr record; 25-day batches; one-sided 95% and 99%; `P_min` = 0.90;
`mean3` leads and `eps` is shown beside it.

### Existing glider machinery

- **Tracks.** `Analysis/QG/data/100km100day10gliders3h.csv`: 10 gliders, a
  position every 3 h for 100 days (801 per glider), criss-crossing a
  100 × 100 km box at 0.25 m/s (21.6 km/day; 2160 km of path each). Columns
  `x, y` (km), `time` (s), `missid`.
- **Sampler.** Julia, `Analysis/QG/jl/qg_gliders.jl`, called from
  `Analysis/QG/py/qg_gliders.py` and `glider_analysis.run_single`: bilinear
  interpolation in space, linear in time between daily snapshots, with a
  start day and a spatial offset. Julia is not installed on the laptop.
- **Structure functions.** `glider_analysis.compute_glider_sf` uses
  `profiler.ProfilerPairs`: pairs from distinct gliders only, time
  difference ≤ 8 h, 20 logarithmic bins from 1 to 400 km. This is the
  pipeline used for the real surveys.
- **Existing runs.** Two surveys of the 100 km box at (450, 450) km, 100 d,
  start days 5001 and 6001 (`Analysis/Output/qg_glider_traj_ts*_…csv` and
  `qg_glider_SF_ts*_…json`). These are the paper's realizations A and B.
- **The paper** (Section on the QG test) shows that ten gliders in a
  100 km box for 100 days do not recover the cascade. This analysis asks
  what box and duration would.

## Code

Follow these guidelines:

- Use inline comments to explain the code.
- Use matplotlib
- Code in Python
- Place imports at the top of modules
- Reuse any code in this repository to help you
- Use functions and not classes
- Include a description of inputs/outputs in the doc string of all methods 
- Add "Generated by JXP and Claude" in the doc string of all methods you create

If you need to run Python code, please use the `ocean14` conda environment.

## Prompts

### Planning

0. (Done as Planning prompt 12 of `how_big_long.md`.) Generate this
document: context, a first plan, and an initial round of questions.

1. I have answered the first round of questions.  Please read my responses 
and discuss further with me, as needed.  Do not generate any code yet.
Use Fable. Log your work.

2. I have answered the second round of questions.  Please read my responses 
and proceed to generate the series of prompts for the coding and execution on `profx`.
Use Fable. Log your work.

### Bug fix?

1. Read my answer to Q15 in the "Q&A/Coding and execution" section of this document.
Then discuss further with me the potential bug fix.
Put your comments and any additional questions in the "Q&A/Bug fix?" section.
Use Fable. Log your work.

2. I have read your comments on this and responded to your questions.
Read my responses and act accordingly.
Use Fable. Log your work.

### Coding and execution

*Written by Claude Fable 5.2 (2026-12-16, Planning prompt 2) for execution
on `profx` by Opus 5.5. Execute one prompt at a time, in order: 1, stop for
JXP; 2 (launches the batch job); 3 after the job has finished; 4.*

**Common rules for all four prompts.**

- Read this whole document first, then `how_big_long.md` (its Coding
  prompts 5 and 6 and their logs) and the modules named below. Follow the
  Code guidelines above. Use the `ocean14` conda environment.
- Do not run git commands. Do not modify any existing module; import from
  them. New code goes in `Analysis/py/`.
- Every number you report must come from a script on disk. Scripts write a
  log to `Analysis/Outputs/`.
- Do not tune a check until it passes. If a check fails, stop, report the
  numbers, and say what you think is wrong.
- At the end of each prompt: write a dated entry under `## Logs` of this
  document (model, machine, what was run, what was learned, what was not
  checked), and put results that JXP should read under
  `## Q&A / Results` (create the section at the first use).
- Fixed design (JXP's answers 1–14; do not change):
  - Box sizes L = 100, 150, 200, 250, 300 km. The tiles (`box`, `x0`, `y0`)
    and the windows (`T`, `iwin`, `t0`, `t1`) are read from the Eulerian
    table `Analysis/Outputs/qg_howbig_sign_realizations.parquet`, for
    T = 100, 182, 365, 730 d, so that every glider survey has a fully
    sampled partner with the same keys.
  - Ten gliders at 0.25 m/s, one position every 3 h, random waypoints
    uniform in the box, all starting at the box centre.
  - Velocities: upper layer, no noise, gliders not advected. Space:
    bilinear, periodic. Time: linear between daily snapshots.
  - Pairs: distinct gliders, time difference at most 8 h, each pair once.
    `duL` = (du·dx + dv·dy)/r with plain (not periodic) separations. Pairs
    with r = 0 are dropped.
  - Bins: 5 km linear edges from 0 to 250 km (`qg_box_sf.RBINS`).
  - Statistics and test: `mean3` (leads) and `eps` over 15–70 km,
    25-day batches, one-sided Student-t at 95% and 99%, `P_min` = 0.90,
    all from `qg_howbig_sign` (`integrated_stats`, `batch_splits`,
    `sign_outcome`, `M_DEFAULT`, `LEVELS`).
  - A survey in which any of the eleven bins in 15–70 km has fewer than
    100 pairs in any batch is *under-sampled* and counts as indeterminate.

1. **Sampler, tracks, pair engine and their checks (interactive).**

   Write `Analysis/py/qg_glider_sf.py`. It is the engine for prompt 2;
   this prompt builds and tests it but does not make the full run.

   *Functions (suggested names).*

   - `load_model(t0, t1)`: upper-layer u, v for time indices t0..t1 held in
     memory, with the grid spacing and the model's x, y coordinates. Reuse
     `qg_box_sf.read_days`. Keep the file's own precision if memory allows
     (the whole record 1825–7199 is needed in prompt 2); report the memory
     used.
   - `sample(U, V, x_km, y_km, tday, origin)`: velocities at positions and
     times (days since the first snapshot held). Reuse
     `qg_glider_inventory.bilinear_periodic`. `origin='julia'` puts x = 0
     at the first grid point, as `QG/jl/qg_gliders.jl` does.
     `origin='model'` uses the model's own x, y coordinates (grid point k
     at (k + 0.5) dx, the convention of `qg_box_sf.index_range`), so a tile
     covers the same water as in the Eulerian analysis. Production uses
     `'model'`; confirm the half-cell statement from the file and report.
   - `make_tracks(L_km, ndays, seed, n_gliders=10, speed=0.25, dt_h=3.,
     start='centre')`: random-waypoint tracks in box coordinates
     [0, L]². Each glider starts at (L/2, L/2), draws a waypoint uniformly
     in the box, flies straight to it at `speed`, draws the next, and so
     on. Positions are taken every `dt_h` along the path by arc length, so
     a turn may fall between two positions and no glider leaves the box.
     Returns arrays of shape (n_gliders, ntimes) for x, y [km] and the
     times [s]. The generator is `numpy.random.default_rng` seeded with
     `numpy.random.SeedSequence([2026, L, box, T, iwin])` (helper
     `survey_seed`).
   - `pair_sums(x, y, u, v, t, rbins, max_dt)`: for arrays of shape
     (n_gliders, ntimes) on a common time grid, form every pair of
     distinct gliders i < j at time lags of 0, ±1, ±2 steps (≤ 8 h),
     and return, per day and per bin, the pair count and the sums of
     duL, duL², duL³: shape (ndays, nbins, 4). A pair belongs to the day
     of its mean time, floor(t_mean / 1 d), capped at ndays − 1. Vectorize
     over time; loop only over the 45 glider pairs and 5 lags, or better.
   - `fly_survey(U, V, L, box, x0, y0, T, iwin, t0)`: one survey. A survey
     of T days uses the T snapshots t0..t1 = t0 + T − 1. The gliders are
     deployed at the centre at the time of snapshot t0 and fly until the
     time of snapshot t1, so the flight lasts T − 1 days (8 (T − 1) + 1
     positions each) and no snapshot outside the window is needed. Returns
     the (T, nbins, 4) sums. *Each survey is its own deployment with its
     own seed* (see Round 3 in Q&A/Planning). Keep a module constant
     `DEPLOY = 'survey'` and document it.
   - `moments(sums)`: pooled moments S1, S2, S3 and N per bin from sums
     added over any set of days (every pair weighted equally).

   *Checks (all must be run; report each as PASS/FAIL with numbers).*

   - C1. *Sampler against Julia.* For both
     `Analysis/Output/qg_glider_traj_ts{5001,6001}_nd100_x450_y450_dx100.csv`:
     sample Dan's track file (`QG/data/100km100day10gliders3h.csv`,
     offset 450, 450 km, `origin='julia'`; Julia's `t_start` is 1-based)
     and compare u, v with the Julia columns. Expected: agreement to
     round-off in double precision (1e-15 m/s on the laptop), or to
     single-precision round-off if the model is held as float32. If the
     files are not on `profx`, stop and tell JXP.
   - C2. *Pair engine against the inventory.* On the same two runs,
     `pair_sums` with the 5 km bins must give the pair counts in
     `Analysis/Outputs/qg_glider_inventory.log` (179 910 pairs in all;
     145 894 in 15–70 km; first bins 1996, 5915, 8873, 11841) and, with
     `qg_howbig_sign.integrated_stats`, `mean3` = −9.606e-6 and 3.104e-6
     (m/s)³ and `eps` = −2.201e-10 and 3.714e-11 m² s⁻³ for the 100-day
     surveys starting at 5001 and 6001. Also compare, pair by pair or
     through the sums, with `qg_glider_inventory.glider_pairs`.
   - C3. *Pair engine against the paper's pipeline.* With the bin edges of
     `glider_analysis.compute_glider_sf` (20 logarithmic edges, 1 to
     400 km), compare the pair counts and S1, S2, S3 with
     `Analysis/Output/qg_glider_SF_ts*_…json` (keys `config['N']`,
     `S1_duL`, `S2_duL**2`, `S3_duLduLduL`, `r`). Expected: the same
     counts and moments to about 1e-10 relative. If `ProfilerPairs` pairs
     differently (for example in how it treats the 8 h limit or the bin
     edges), report the difference bin by bin; do not change the engine to
     hide it.
   - C4. *Generator.* For each L: every position inside [0, L]²; every
     3 h step is 2.7 km long except across a turn, where it is shorter;
     mean leg close to 0.52 L; the same seed gives the same tracks and
     different seeds give different ones.
   - C5. *Generator against Dan's file (descriptive, no pass/fail).*
     Extract the legs and turning points of Dan's ten gliders and compare
     with generated tracks for L = 100 km over 100 d: leg-length
     distribution, turning-point positions, fraction of time spent in the
     central quarter of the box, and the pair counts per 5 km bin (Dan:
     the list in C2). Say plainly whether Dan's pattern looks like random
     waypoints; if it clearly is something else, describe it and stop for
     JXP.
   - C6. *Sanity of one generated survey per L* (tile nearest the domain
     centre, latest 100-day window): the pooled S2 in 15–70 km within a
     factor of 2 of the Eulerian S2 of the same tile and window (from
     `qg_howbig.load_level0`), and S1 small against sqrt(S2).

   *Measurements to report (a table per item, in Q&A/Results).*

   - M1. Pairs per 5 km bin for each L: per 100-day survey, and the
     smallest count in any 25-day batch, each as the median and the
     minimum over 20 surveys with different seeds. Give the fraction of
     pairs that fall in 15–70 km, and the fraction of surveys that would
     be under-sampled at T = 100 d. This tests my hand estimate that a
     300 km box keeps only 15–20% of its pairs in 15–70 km.
   - M2. The effect of deploying at the centre: pairs in 15–70 km per day
     against days since deployment, for each L (mean over the 20 surveys).
   - M3. Time per survey for each (L, T), single core, and the projected
     wall time and disk size of prompt 2 with 10 processes.

   *Figure.* `Analysis/Figures_new/fig_glider_tracks.png`: one panel per
   L with the ten tracks of one survey over its first 100 days (one colour
   per glider, box outline, start marked), and a last panel with the pair
   count per 5 km bin for each L (log y axis, the 15–70 km range shaded).

   *Run.* `python qg_glider_sf.py checks` writes
   `Analysis/Outputs/qg_glider_sf_checks.log` and the figure. Then stop:
   JXP reviews the tracks and pair counts before prompt 2.

2. **Glider Level 0: the full run, as a batch job.**

   Extend `qg_glider_sf.py` with the production driver. Precondition:
   JXP has approved the results of prompt 1 in Q&A/Results.

   - *Work list.* From `qg_howbig_sign_realizations.parquet` take the
     unique (`label`, `L`, `box`, `x0`, `y0`) for the five box sizes and
     the unique (`T`, `iwin`, `t0`, `t1`) for T = 100, 182, 365, 730 d.
     Expected numbers of surveys per L (rows) and T (columns):

     | L (km) | 100 d | 182 d | 1 yr | 2 yr |
     |---:|---:|---:|---:|---:|
     | 100 | 5300 | 2900 | 1400 | 700 |
     | 150 | 1908 | 1044 | 504 | 252 |
     | 200 | 1325 | 725 | 350 | 175 |
     | 250 | 848 | 464 | 224 | 112 |
     | 300 | 477 | 261 | 126 | 63 |

     Assert these counts before starting.
   - *Output.* One file per (L, T):
     `$OS_DATA/QG/GliderSF/qg_glider_sf_L{L}km_T{T}d.nc`, dimensions
     (`box`, `win`, `day`, `mid_rbins`), variables `N` (integer) and
     `sum1`, `sum2`, `sum3` (float64), coordinates `x0`, `y0` (per box),
     `t0`, `t1` (per window), `mid_rbins` [m]; attributes: glider number,
     speed, sampling interval, pairing limit, deployment rule, base seed,
     bin edges, code version (file name and date), and the source model
     file. Use zlib compression. Write to a temporary name and rename when
     complete.
   - *Restart.* A (L, T) file that already exists is skipped. The log
     gets one line per finished (L, T): surveys, total pairs, seconds.
   - *Parallelism.* Load the model once in the parent, then a
     `multiprocessing` pool of 10 processes (fork, shared arrays, as
     `qg_box_sf` does with `_GEOM`) over surveys or tiles. The result must
     not depend on the number of processes: the seed of a survey depends
     only on (L, box, T, iwin).
   - *Command line.* `python qg_glider_sf.py run --nproc 10
     [--L 100 150 …] [--T 100 182 …]`.
   - *Before launching.* Run `--L 300 --T 730` and `--L 100 --T 100` with
     a `--max-box 2` option into a scratch directory, with 1 and with 10
     processes, and confirm identical output and the time per survey of
     prompt 1.
   - *Launch.* Write `Analysis/nohup_qg_glider_sf.sh` (in the form of
     `Analysis/at_qg_uL.sh`: `cd` to `Analysis`, activate `ocean14` the
     way it is done on `profx`, then
     `nohup python py/qg_glider_sf.py run --nproc 10 >
     Outputs/qg_glider_sf_run.log 2>&1 &`). Launch it, report the process
     id, the log path and the expected finishing time to JXP, log the
     launch in this document, and stop. Do not wait for the job.

3. **Measurements, the sign test, and the comparison with full sampling.**

   Precondition: all 20 Level-0 files exist and the run log shows 20
   finished lines with no error. Verify this first; if not, report and
   stop.

   Write `Analysis/py/qg_glider_howbig.py`.

   - *Realization table*
     (`Analysis/Outputs/qg_glider_howbig_realizations.{parquet,csv}`).
     One row per (L, box, T, iwin, m) for nominal batch lengths
     m = 15, 20, 25, 35, 50 d (`qg_howbig_sign.BATCH_LENGTHS`; skip an m
     with fewer than 2 batches). Columns: the keys of the Eulerian table
     (`label, L, box, x0, y0, T, iwin, t0, t1, m, K, m_eff`); for each
     statistic s in (`eps`, `mean3`): `s`, `s_bmean`, `s_se`; and
     `n_fit` (pairs in 15–70 km in the survey), `nmin_bin` (smallest pair
     count of a bin in 15–70 km in the survey), `nmin_batch` (smallest
     pair count of such a bin in any batch) and `under` (`nmin_batch` <
     100).
     - Survey value: moments pooled over all pairs of the survey, then
       `integrated_stats`.
     - Batches: `batch_splits(T, m)` applied to the day index; each batch
       pooled and centred on its own means; `se` = std of the K batch
       values (ddof = 1) / √K.
   - *Curves.* `$OS_DATA/QG/GliderSF/qg_glider_curves_L{L}km_T{T}d.npz`:
     `duL3_c` and N per bin for every survey (bins with fewer than 100
     pairs in the survey set to NaN), with the keys to match the table.
   - *Rates* (`qg_glider_howbig_rates.csv`). Per (statistic, L, T, m,
     level): the columns of `qg_howbig_sign._rate_row`, plus `f_under`.
     Under-sampled surveys count as indeterminate in `f_pos`, `f_neg`,
     `f_ind`. Coverage, `se_ratio`, `x_mean` and `x_std` use only the
     surveys that are not under-sampled; give that number as `N_ok`.
   - *Smallest sufficient design* (`qg_glider_howbig_mindesign.csv`): per
     L, statistic and level, the smallest T on the grid with
     `f_pos` ≥ 0.68, 0.90, 0.95, or "not reached in 2 yr". Reuse
     `qg_howbig_sign.min_designs` if its input columns allow it.
   - *Paired comparison* (`qg_glider_howbig_paired.csv`). Join the glider
     table with `qg_howbig_sign_realizations.parquet` on
     (L, box, T, iwin, m). Assert that every glider row finds its partner
     and that x0, y0, t0, t1 agree. Per (statistic, L, T) at m = 25 d:
     - the mean of the glider values over the mean of the Eulerian values
       (a bias check; expected near 1 within its standard error, which
       you must give);
     - the standard deviations of both and their ratio (the cost of ten
       gliders), and its square (the factor by which the survey must be
       lengthened if the scatter falls as T^−0.5);
     - the correlation between the paired values;
     - the median `se` of both;
     - the 3 × 3 table of outcomes at 95% (glider outcome against
       Eulerian outcome).
   - *Batch-length check* (`qg_glider_howbig_batchcorr.csv`): coverage and
     `se_ratio` against m, and the correlation between consecutive 25-day
     batch values (compare `qg_howbig_sign_batchcorr.csv`). The concern:
     batch 1 holds the deployment, and in the larger boxes a glider needs
     up to two weeks to cross, so batches may not be alike. Report also
     the mean of the batch values by batch number (1, 2, 3, …) for each L
     at T = 1 yr.
   - *Checks.*
     - K1. Recompute by an independent loop (pairs re-formed from
       regenerated tracks, not from the Level-0 file) the row of three
       surveys: (L 100, T 100), (L 200, T 365), (L 300, T 730), first box,
       `iwin` 0, m = 25. Expected: agreement to 1e-9 relative.
     - K2. Row counts equal the table of prompt 2 times the number of
       valid m.
     - K3. The outcome columns reproduce `sign_outcome` applied to the
       table.
     - K4. With the Eulerian Level-0 moments fed through your pooled
       routine (pair count 1 per day and bin, so pooling equals the daily
       average), the Eulerian `mean3` and `eps` of one (L, T) are
       recovered. This tests that the two tables measure the same thing.
   - *Report in Q&A/Results.* For each statistic and level: the grid of
     `f_pos` (L × T) for gliders beside the Eulerian grid; `f_neg`;
     `f_under`; coverage; the smallest sufficient designs; the cost
     table; and whether a best box size exists at fixed T. State
     conclusions as numbers, with Wilson 68% intervals
     (`qg_howbig.wilson`) on the fractions.
   - *Run.* `python qg_glider_howbig.py all`, log to
     `Analysis/Outputs/qg_glider_howbig.log`. If it takes more than a few
     minutes, launch it with `nohup` as in prompt 2.

4. **Figures.**

   Write `Analysis/py/figs_glider_howbig.py`; figures go to
   `Analysis/Figures_new/`. Reuse the helpers and the style of
   `figs_howbig.py` (`lt_grid`, `cell_boundary`, `pivot_LT`, `savefig`,
   `l_color`, `T_LABELS`, `STAT_LABEL`, `LEAD`); write local versions only
   where the Eulerian ones assume nine box sizes or six survey lengths.
   Each figure function reads only saved tables and files, so the figures
   can be remade without the analysis. Look at every figure after making
   it and fix what cannot be read.

   - `fig_glider_sign.png`. The glider version of `fig_howbig_sign.png`
     (`figs_howbig.fig_sign`): the fraction of surveys that establish a
     positive sign in the (L, T) plane, 5 box sizes × 4 survey lengths,
     for `mean3` and `eps` at 95% and 99%, each cell labelled with its
     value, the 0.90 boundary drawn. Same layout and colour scale as the
     Eulerian figure.
   - `fig_glider_ensemble.png`. The glider version of
     `fig_howbig_ensemble.png` (`figs_howbig.fig_ensemble`): rows
     L = 100, 200, 300 km; columns T = 100 d, 1 yr, 2 yr. Thin curves: up
     to 100 glider surveys; band: 16–84%; thick: median; a second line
     for the median of the Eulerian surveys of the same cell (from
     `qg_howbig.load_curves`) and the black truth curve as in the
     Eulerian figure; 15–70 km shaded. Common y axis within a row.
   - `fig_glider_vs_full.png`. Two panels, `mean3`, 95%. Left: `f_pos`
     against T, one colour per L, gliders solid and full sampling dashed,
     Wilson 68% bars, a line at 0.90. Right: the ratio of standard
     deviations (gliders / full) against L, one line per T.
   - `fig_glider_paircounts.png`. Smallest pair count per bin in a 25-day
     batch (median over surveys, band from the 5th to the 95th
     percentile) against r, one colour per L, log y axis, a line at 100,
     15–70 km shaded; an inset or second panel with `f_under` against L
     for each T.
   - `fig_glider_tracks.png`: remake the figure of prompt 1 here, so all
     figures come from one module.
   - *Run.* `python figs_glider_howbig.py all`. List the figures with a
     one-sentence finding each in Q&A/Results, and add a final log entry
     that says what remains before the result can go into the paper.

5. **Adding 2 more runs**  Thanks for these result.  I wish to add 2 more
runs to the analysis:  10 gliders for 3 and 5 years in a box of 100km.
Please run those and add them to the relevant Figures.
Use Opus 5.5
Log your work

6. **Adding more gliders** Ok, let us continue on the 100km box but now add
more gliders.  Let us try 20, 30 and 50 gliders.  Run those for 100d, 182d,
1yr, 2yr and 3yr.  When you are done, make a new set of figures that just
shows the results for these additional gliders.  Both the "sign" and "ensemble" figures. 
If you have any questions, put them in the "Q&A/More gliders" section.
Use Opus 5.5
Log your work

7. **More in a 200km box** Ok, let us also consider additional gliders in a 200km box.  Run 20, 30 and 50 gliders for 100d, 182d, 1yr, 2yr and 3yr.  When you are done, make a new set of figures that just shows the results for these additional gliders.  Both the "sign" and "ensemble" figures.  
Name them "fig_glider_more_200km_sign.png" and "fig_glider_more_200km_ensemble.png".
If you have any questions, put them in the "Q&A/More gliders" section.
Use Opus 5.5
Log your work

### Drifter doc

1. **Run with drifters**  We wish to perform a similar analysis but for drifters sampling the QG model instead of gliders.  Create a new prompt doc named `qg_drifters.md` where we will design and perform a series of experiments.
Have it include context based on this document and the drifter analysis performed
thus far.  Do now write the prompts yet, but do have a `Prompts/Prep` section and
an initial set of questions in `Q&A/Prep` to start the conversation.
Use Fable.  Log your work.

## Q&A

### Bug fix?

*Claude Fable 5.2 (2026-12-17), on the laptop. Code:
`Analysis/py/qg_glider_distcheck.py`; log
`Analysis/Outputs/qg_glider_distcheck.log`. It reuses Opus's
`qg_glider_sf_c3diag.py`, which I re-ran here and which gives the same
numbers as on `profx`. Nothing in `glider_analysis.py` or `profiler` was
changed. Answer below each question with `>A.`.*

**Summary.** The code does two things that I think you did not intend, and
both can be shown directly. The effect on the paper's two glider curves is
small: at most half of the quoted error in any bin. So this is a question
of correctness and tidiness, not of a changed result.

**1. The "Set distances" block in `compute_glider_sf` has no effect.**

```python
for ss, glider in enumerate(gliders):
    profiles = glider.missid == ss
    glider.distE = glider_df.x_m.values[profiles]/1e3
    glider.distN = glider_df.y_m.values[profiles]/1e3
```

- `glider.missid` is one integer (1 to 10) and `ss` runs from 0 to 9, so
  `profiles` is the single value `False`, not a mask over rows. The script
  prints the result: `distE` has shape (0, 8010), an empty array, where
  the glider has 801 samples.
- `ProfilerPairs(...)` is then called without `skip_dist=True`, so its
  `__init__` runs `calc_dist()`, which sets `distE` and `distN` again from
  lat and lon. After the call `distE` has 801 values from −41.6 to
  45.9 km, where the model x of that glider runs from 459 to 547 km.
- So the distances the pipeline uses are the ones from lat/lon. The block
  is the trace of an attempt to use x and y directly, and it never took
  effect.

**2. The lat/lon round trip does not return the model's geometry.** I
think this is where your earlier work on the distances shows:
`_M_PER_DEG = 111_120.0  # Matches calc_dist_offset()` in `gliderdata.py`.
That part works. What remains is a mismatch of two cosines:

- Encoding (`SprayData.from_QG_glider`): `lat = y/M`,
  `lon = x/M/cos(lat)`, with the latitude of *each sample*.
- Decoding (`calc_dist_offset`): `N = (lat − lat_c)·M`,
  `E = cos(lat_c)·(lon − lon_c)·M`, with the *central* latitude of the
  survey.
- Hence N = y exactly (the script finds 1e-13 km), but
  E = x·cos(lat_c)/cos(lat) − constant. The x coordinate is rescaled by a
  factor that depends on y.
- With these two formulas I reproduce the positions that ProfilerPairs
  uses to 1e-13 km, so this is the whole explanation.
- The error is in the *absolute* x (about 500 km for this box), not in the
  separation. E departs from the model x by −0.30 to +0.36 km across the
  box. To first order it is a shear: the fitted value is 0.0062 (0.35°),
  and the predicted value x_c·tan(lat_c)/R is 0.0062. The stretch along x
  is negligible (3e-5).
- The size depends on where the box sits. It would be 0.04° for a box
  centred at x = 50 km and 0.67° at x = 950 km. The paper's realizations A
  and B are both at x = 450–550 km.

**3. The effect on the paper's curves is small.** For both runs I computed
the curves as written and with the model's x, y (`skip_dist=True`, correct
rows), in the paper's logarithmic bins:

| | start day 5001 | start day 6001 |
|---|---|---|
| pairs moved between bins | up to 46 of 38 000 | the same |
| S2, fixed / as written | 0.983–1.006 | 0.989–1.016 |
| largest change of `duL3_c`, in units of the quoted `err_S3` | 0.34 | 0.47 |

- The per-bin table is in the log. No bin changes sign in a way that
  matters: the changes are well inside the error bars, and those error
  bars (std/√N) are themselves much smaller than the true survey-to-survey
  scatter.
- Opus's "moments differ by up to 1 relative" is true but refers to bins
  where S3 is close to zero.

**What I recommend.** Fix it in `compute_glider_sf` only: select each
glider's rows with `glider_df.missid == glider.missid` and pass
`skip_dist=True`. The QG test then uses the model's plane geometry
exactly, which is what the block was written to do, and ProfilerPairs
agrees with the new engine to 1e-13. `profiler` itself needs no change:
for real gliders `calc_dist()` is the right thing to do. I would not
repair the lat/lon encoding instead; with one cosine it can only be made
exact by passing a reference latitude through both ends.

**Not checked.**
- Only the two existing runs, and only the longitudinal moments. The
  transverse ones (`Sn_TT`) go through the same separations.
- `DrifterData.from_QG_trajectory` uses a different constant
  (`_M_PER_DEG = 111_000`) and no cosine. If the QG drifter analysis also
  goes through `calc_dist()`, its x would be scaled by cos(lat_c) and both
  axes by 111.12/111. I have not looked at whether it does.
- Whether `qg_observe.py` or `test_glider_analysis.py` rely on the present
  behaviour.

**Questions.**

18. **Are you convinced, and which fix?** Options: (a) the two-line fix in
    `compute_glider_sf` described above (my suggestion); (b) leave the
    code, and add a comment that the separations carry a 0.35° shear;
    (c) something else you have in mind from your earlier work.

>A.  Yes, do the two line fix (a)

19. **Recompute the paper's glider realizations A and B after a fix?** The
    change is under half an error bar in every bin, so the figure would
    look the same. I suggest recomputing whenever the figure is next
    remade, so that the paper and the new glider analysis use the same
    geometry, but not as a task of its own.

>A. Yes, recompute the paper's glider realizations A and B after the fix.
And remake the figure.  Tell me which one it is and I'll update it on the Overleaf.

20. **Should I check the QG drifter path the same way?** It is outside
    this document's goal; I mention it because the encoding there is
    cruder. A short script would settle whether it matters.

>A. Yes, check the QG drifter path the same way.

Coding 2 does not depend on any of this (answer 15a): the new engine uses
the model's x, y directly.

#### Round 2: the fix, the recomputed realizations, and the drifters (prompt 2)

*Claude Fable 5.2 (2026-12-17), on the laptop. Code:
`Analysis/py/qg_glider_distfix.py` (`gliders`, `drifters`, `all`); log
`Analysis/Outputs/qg_glider_distfix.log`.*

**1. The fix (answer 18).** `QG/py/glider_analysis.py`,
`compute_glider_sf`: each glider's rows are now selected with
`glider_df.missid == glider.missid` (sorted by time, as
`from_QG_glider` does), and `ProfilerPairs` is called with
`skip_dist=True`. Nothing else was changed, and `profiler` was not
touched.

**2. Realizations A and B recomputed (answer 19).**

- Files rewritten: `Analysis/Output/qg_glider_SF_ts5001_nd100_x450_y450_dx100.json`
  and `…ts6001….json`. The previous versions are kept beside them as
  `…_predistfix.json`.
- Check: the fixed pipeline agrees with the independent pair engine
  (`qg_glider_sf.pair_sums`) in both runs. The counts are identical in
  every bin (179 853 pairs) and the moments agree to 7.5e-13 and 3.2e-13.
  This is check C3 of Coding 1, now passing.
- Change from the old files, over the range of the figure (r ≤ 55 km):
  `duL3_c` moves by at most 0.34 (A) and 0.47 (B) of the quoted error.

**3. The figure is `fig_qg_sampling.png`** (label `fig:qg_sampling` in
`energy_cascade.tex`: "Centered third moment … ten gliders … 121
Lagrangian drifters … realization A … realization B").

- Remade with `python figs_qg_results.py 2` in
  `papers/Structure/Figures/py/`. New file:
  `papers/Structure/Figures/py/fig_qg_sampling.png`. The previous one is
  kept as `fig_qg_sampling_predistfix.png` in the same folder.
- I compared the two by eye. Only the blue glider points move, and all
  within their error bars. The largest visible change is the last glider
  point of panel A (near 52 km), which goes from 0.0 to −0.25 × 10⁻⁵.
  The caption still holds as written.
- No other paper figure reads these files. `fig_qg_tracks.png` uses the
  trajectories, which did not change.
- I did not copy the figure to the Overleaf folder; that is yours to do.

**4. The drifter path (answer 20): the same kind of error, smaller, and
no shear.** `structure_function.run_profiler_approach` also lets
`ProfilerPairs` derive the distances from lat/lon.

- `DrifterData.from_QG_trajectory` encodes `lat = y/111000`,
  `lon = x/111000`, with no cosine. `calc_dist_offset` decodes with
  111 120 m per degree and cos(central latitude). So north is scaled by
  1.00108 and east by 1.00108·cos(lat_c) = 0.9979 (A) and 0.9983 (B).
  The fitted scales match the predicted ones to five digits, and the
  positions are otherwise exact (1e-12 km).
- Separations are therefore off by −0.2% to +0.1%, and directions by at
  most 0.09°. For the gliders it was ±0.4% and 0.41°.
- Effect on the drifter curves, as written against the model's x, y:
  S2 changes by under 0.5% in the bins that matter; `duL3_c` moves by at
  most 0.09 (A) and 0.31 (B) of the quoted error at r ≤ 55 km. The
  per-bin tables are in the log.
- The saved drifter json files are current: the code as written
  reproduces them to 1e-12.
- I changed nothing for the drifters. The fix would be the same two
  steps in `run_profiler_approach`. The gain is tidiness and consistency
  with the gliders; the red points in the figure would move less than the
  blue ones did.

**Things you should know.**

- **`profx` still has the old code and the old json files.**
  `sync_from_profx.sh` copies `Output/` from `profx` to the laptop, so a
  sync now would bring back the old glider files. After you commit and
  pull on `profx`, run `python qg_glider_distfix.py gliders` there (a few
  seconds; it needs no Julia).
- After the fix, step 1 of `qg_glider_sf_c3diag.py` ("as written vs json")
  no longer agrees, as expected: the json is now the fixed version. Check
  C3 in `qg_glider_sf.py checks` should now pass; I did not rerun it here
  because it needs the model record in memory with the other checks.
- Seen in passing, not changed: in `qg_observe.run_one` the drifter box
  uses `qg_xt['x']` for `box_center_y`. It is harmless for A and B, where
  x = y = 450.
- `QG/py/test_glider_analysis.py` calls `compute_glider_sf`; I did not
  run it.

**Question.**

21. **Apply the same fix to the drifter path** and recompute the two
    drifter files and the figure? My suggestion: yes, for consistency, in
    one go with the `profx` update. The figure will not change visibly.

>A. (JXP, in chat, 2026-12-17) Yes, apply the fix for the drifters and
remake the figure.

**Done (Claude Fable 5.2, 2026-12-17, laptop).**

- `QG/py/structure_function.py`, `run_profiler_approach`: each drifter's
  `distE`, `distN` are set from its own `x_m`, `y_m` (sorted by time), and
  `ProfilerPairs` is called with `skip_dist=True`. Nothing else changed.
- `python qg_glider_distfix.py drifters_fix` rewrote
  `Analysis/Output/qg_drifter_SF_ts{5001,6001}_nd100_x450_y450_dx100.json`;
  the previous files are kept as `…_predistfix.json`. The fixed function
  gives exactly the curves of the check in item 4 above (counts and
  moments identical). `duL3_c` moves by at most 0.09 (A) and 0.31 (B) of
  the quoted error at r ≤ 55 km.
- `fig_qg_sampling.png` remade again in `papers/Structure/Figures/py/`. It
  now has both fixes. By eye the red drifter points did not move. The
  version from before any fix is still `fig_qg_sampling_predistfix.png`.
- The drifter check is not independent of `ProfilerPairs`: it compares the
  edited function with the same pairing code given the model's x, y
  directly. For the gliders the comparison was with a separate pair
  engine.
- On `profx`, after pulling: `python qg_glider_distfix.py gliders` and
  `python qg_glider_distfix.py drifters_fix`.

### Planning

*Claude (2026-12-16). Code: `Analysis/py/qg_glider_inventory.py`; log
`Analysis/Outputs/qg_glider_inventory.log`. Run on the laptop. Answer below
each question with `>A.`.*

#### What I found before planning

1. **The Julia step can be replaced.** A numpy sampler (bilinear in space,
   linear in time) reproduces the Julia output for both existing runs to
   1e-15 m/s in u and v. The whole analysis can therefore be in Python, with
   the model velocities held in memory.
2. **The track pattern.** Ten gliders, 3-hourly, 0.25 m/s, confined to the
   100 km box (they stray up to 1 km outside it). The file covers 100 days
   and one box size only. Larger boxes and longer surveys need new tracks:
   this is the main design question (questions 1 and 2).
3. **Pair counts are small but not the limit by themselves.** With the
   paper's pairing rule (distinct gliders, ≤ 8 h apart) one 100-day survey
   has 179 910 pairs, 145 894 of them in 15–70 km. Each 5 km bin in that
   range has 7 500–16 400 pairs per survey and at least 1 800 in the poorest
   25-day batch. The largest separation is 124 km, with under 2 000 pairs
   per bin beyond 85 km.
   For comparison, the fully sampled 100 km box has 676 grid points and of
   order 10⁵ pairs *per day*. The gliders have about 100 times fewer pairs,
   and their pairs are strongly correlated along the tracks.
4. **A preview of the sign test on the two existing surveys** (25-day
   batches, K = 4; one-sided 95%). Both are indeterminate:

   | survey | `mean3` (10⁻⁶ (m/s)³) | batch values | se | 95% lower limit |
   |---|---|---|---|---|
   | start day 5001 | −9.6 | −1.3, −111, 23, −43 | 29 | −79 |
   | start day 6001 | 3.1 | 10.6, 9.0, 17.1, −29.8 | 10.7 | −22 |

   For ε the two surveys give −2.2 ± 5.4 and 0.4 ± 2.0 × 10⁻¹⁰ m² s⁻³,
   against a true value near 2 × 10⁻¹⁰. The batch values swing by far more
   than in the fully sampled 100 km box. Two surveys cannot give a rate;
   they only show that the machinery runs end to end.

#### Proposed plan

**Step 1. Sampler** (`Analysis/py/qg_glider_sample.py`). Load the upper-layer
u, v of the analysis record into memory once (about 2.8 GB as float32) and
sample any set of tracks at any start day and offset. Check: the two Julia
runs, to round-off (already shown in the inventory script).

**Step 2. Tracks.** A function that returns the tracks of 10 gliders for a
box of side L over a duration D, following the answers to questions 1 and 2.
Save every track set used, so the surveys can be reproduced and plotted.

**Step 3. Glider "Level 0".** For each box size (100, 150, 200, 250, 300 km)
and each tile, fly the 10 gliders through the whole 14.7-yr record and form
all pairs (distinct gliders, ≤ 8 h). Save, per tile and per day, the pair
count and the sums of du_L, du_L², du_L³ in the same 5 km bins as the
Eulerian engine. Daily sums let any window and any batch length be formed
later without recomputing pairs.

- Using the same tiles and the same windows as the Eulerian analysis makes
  each glider survey the partner of one fully sampled survey: same eddies,
  different sampling. The comparison is then paired, which is far more
  sensitive than comparing two independent ensembles.
- Cost: 186 tiles × 5375 days × about 1 800 pairs per day ≈ 2 × 10⁹ pair
  evaluations. I expect minutes to tens of minutes on one machine; the
  first coding prompt will measure it before the full run.
- Moments are pooled over the pairs of a window (every pair weighted
  equally), as `ProfilerPairs` does for the real surveys. The Eulerian
  analysis averaged daily means instead; for gliders the two differ only
  through the day-to-day variation of the pair count, which I will report.

**Step 4. Check against the paper's pipeline.** For the two existing
surveys, compare the new pair engine with `compute_glider_sf` (pair counts
and S1, S2, S3 in the paper's logarithmic bins, from the saved json files).

**Step 5. Measurements and the sign test.** For every (tile, window):
`mean3` and `eps` over 15–70 km, their batch-means errors (25-day batches,
with the 15–50 d scan as a check), and the binned curve of `duL3_c` out to
the largest populated bin. Reuse `qg_howbig_sign.sign_outcome` and the rate
tables. Extra for gliders: the pair count per bin and per batch, and a
minimum-pairs rule for a bin or batch to count (question 6).

**Step 6. Results.** Per (L, T): the fractions positive, negative and
indeterminate at 95% and 99%; coverage; the smallest design reaching 0.90;
and, from the paired surveys, how much glider sampling inflates the scatter
over full sampling (the "cost of 10 gliders") as a function of L and T.

**Step 7. Figures.** Glider versions of `fig_howbig_sign.png` and
`fig_howbig_ensemble.png`, a figure of the tracks for each box size, and one
figure comparing gliders with full sampling (the 0.90 boundaries of both in
the (L, T) plane).

**What I expect, and what could go wrong.**

- If the Eulerian noise is set by the number of eddies in the box, ten
  gliders that cover the box evenly may lose little. If the tracks leave
  parts of a 300 km box unvisited for weeks, they will lose a lot. The
  answer depends on the track design, which is why question 1 comes first.
- At 0.25 m/s a glider needs 14 days to cross a 300 km box, more than half
  a 25-day batch. The batches may then differ in *where* the gliders were
  as well as in what the flow did. The coverage check will show whether the
  25-day batch-means error stays honest.
- A 100 km box has almost no pairs beyond 90 km, so the original peak
  criteria cannot be tested there with gliders at all.

#### Questions for JXP

1. **Tracks for boxes larger than 100 km.** The existing pattern is for
   100 km only. Options:
   - (a) *Stretch it:* multiply the positions by L/100. Simple, and the
     coverage looks the same, but the gliders then move at 0.75 m/s in a
     300 km box, which no glider does.
   - (b) *Fixed speed, generated tracks* (my suggestion): each glider flies
     straight legs at 0.25 m/s between random points on the box edge, with a
     fixed seed. Larger boxes are then crossed less often, as in reality.
   - (c) You, or a collaborator, supply patterns for each box size.

   Also: how was `100km100day10gliders3h.csv` made? If there is a generator,
   I would reuse it for (b).

>A.  I believe it was generated by Dan with a MATLAB script.  I don't have a
copy.  If you can create tracks with a Python code, that will be ideal.

2. **Surveys longer than 100 days.** The track file ends at 100 days. For
   T = 182 d to 5 yr, should the gliders keep flying the same kind of
   pattern for the whole period (default, natural under 1b), or should the
   100-day pattern repeat? And do you want all six values of T, or only
   those a glider programme could sustain (say 100 d, 182 d, 1 yr, 2 yr)?
   Default: all six, since the longer ones cost nothing extra.

>A.  Have them keep flying that kind of pattern for the whole period.
Let's use 100 d, 182 d, 1 yr, and 2 yr

3. **Which metrics?** Default: the sign test only (`mean3` leading, `eps`
   beside it), since the original peak criteria were never met below
   400 km even with full sampling. I would still save the binned curves, so
   the peak could be examined later. Agreed?

>A.  Agreed, sign test only.

4. **Ten gliders only, or a scan?** Default: 10, as you specified. A scan
   over the number of gliders (for example 5, 10, 20) would show how the
   requirement trades against fleet size, and is cheap once the engine
   exists. Do you want it now, later, or not at all?

>A.  Let's stick with 10 gliders

5. **Idealizations.** Defaults, to match the existing QG test in the paper:
   - velocities sampled without measurement noise;
   - gliders follow prescribed tracks and are not carried by the current;
   - the upper-layer velocity stands for the glider's measurement;
   - pairs from distinct gliders only, at most 8 h apart.

   Say if any of these should change, or be added as a variant (for example
   a velocity noise of a few cm/s).

>A.  Those all look good

6. **Minimum number of pairs.** The Eulerian analysis required 100 pairs per
   day in a bin. For gliders I suggest requiring at least 100 pairs per bin
   in every batch, and recording the counts so the threshold can be changed
   later. With the current pattern every bin in 15–70 km has at least 1 800
   pairs per batch, so this would only matter for sparser designs. Agreed?

>A.  Agreed, at least 100 pairs per bin per batch.

7. **Bins.** Default: the 5 km linear bins of the Eulerian analysis, so the
   two are directly comparable and `mean3` means the same thing. The paper's
   glider figures use logarithmic bins; I would use those only in the check
   of Step 4. Agreed?

>A.  Agreed

8. **Where to run.** The laptop has the model file and enough memory, but
   not the Eulerian tables that the comparison needs
   (`qg_howbig_sign_*.csv` and the Level-0 files are on `profx`). Either
   run everything on `profx` (my suggestion), or copy
   `Analysis/Outputs/qg_howbig_sign_*` to the laptop (small) and run here.
   Which do you prefer?

>A.  I will run on `profx` and in a batch job so that I can launch it remotely
and then log out.

#### Round 2: discussion of the answers (Planning prompt 1)

*Claude (2026-12-16). No code was written or run for this round. The numbers
marked "rough" below are estimates made by hand; the first coding prompt
will measure them.*

**What is now settled** (answers 1–8).

- Tracks are generated in Python, at a fixed glider speed, for the whole
  flight (no repeat of a 100-day pattern).
- Box sizes 100, 150, 200, 250, 300 km. Survey lengths 100 d, 182 d, 1 yr,
  2 yr.
- Sign test only (`mean3` leading, `eps` beside it); the binned curves are
  saved.
- Ten gliders. No noise, prescribed tracks, upper layer, pairs from distinct
  gliders at most 8 h apart.
- At least 100 pairs per 5 km bin in every batch.
- Everything runs on `profx`, the long part as a batch job.

**The answers raise five points.**

1. **What the existing pattern is.** I looked at the start of the track
   file. All ten gliders start at the box centre (50, 50) km and leave in
   different directions. Glider 1 flies straight to (81, 91), turns, flies
   straight to (14, 91), turns again. The turns are inside the box, not on
   its edge, and the first two legs are 51 and 67 km long. This is what a
   *random waypoint* pattern gives: pick a point at random in the box, fly
   to it at 0.25 m/s, pick another. For such a pattern the mean leg is
   0.52 L, so 52 km in the 100 km box.
   - This is a reading of 70 rows, not a test. The first coding prompt
     would compare the leg lengths and turning points of all ten gliders
     with the generator.
   - It replaces my suggestion 1b (legs between points on the box edge).
     Random waypoints match what the paper already uses.
   - A known property: random waypoints visit the centre of the box more
     often than the edges and almost never the corners. That is already
     true of the existing 100 km surveys.

2. **A larger box dilutes the pairs.** The fleet makes the same number of
   pairs per day whatever the box: 45 glider pairs × 8 times × 5 time lags
   = 1 800. In the 100 km box, 81% of them fall in 15–70 km. In a 300 km
   box the separations spread out to 400 km and, rough, only 15–20% would
   fall in 15–70 km: about 300 pairs per day in place of 1 460.
   - The smallest bin (15–20 km) would then get, rough, 10 pairs per day,
     so about 250 per 25-day batch. The 100-pair rule would be passed, but
     not by much, and some batches may fail it.
   - This is the main difference from the Eulerian analysis. There, a
     larger box was always better because it held more eddies. With a
     fixed fleet a larger box also means fewer useful pairs, roughly as
     1/L². The two effects compete, so there may be a best box size below
     300 km. I do not know which effect wins; this is the result I am most
     curious about.

3. **One track set, or one per tile?** The Julia runs used one track file
   and moved it with an offset. If every tile of a given size used the
   same tracks, the ensemble would not include the luck of the track
   draw. A real programme has one draw. I suggest an independent, seeded
   track set per tile, saved to disk.
   - As a cross-check I would also run Dan's file in the hundred 100 km
     tiles for every 100-day window. If its rates agree with the generated
     tracks at 100 km × 100 d, the generator stands in for his pattern.

4. **Survey lengths and counts.** The windows are counted back from day
   7199, as in the Eulerian analysis, so every glider survey has a fully
   sampled partner. The number of surveys per box size is:

   | L (km) | 100 d | 182 d | 1 yr | 2 yr |
   |---:|---:|---:|---:|---:|
   | 100 | 5300 | 2900 | 1400 | 700 |
   | 150 | 1908 | 1044 | 504 | 252 |
   | 200 | 1325 | 725 | 350 | 175 |
   | 250 | 848 | 464 | 224 | 112 |
   | 300 | 477 | 261 | 126 | 63 |

   - With full sampling the 100 km box needed 5 yr and the 150 km box
     2 yr. With gliders, some box sizes will probably not reach 0.90
     within 2 yr. The result for those is then "not reached in 2 yr".
   - The engine saves daily sums for the whole 14.7-yr flight, so 3 yr and
     5 yr can be added later without recomputing pairs.

5. **Batch job.** I would write one driver with a log file and one output
   file per box size, skipped if it already exists. A job that dies can
   then be relaunched and only redoes the unfinished box size.
   `Analysis/at_qg_uL.sh` suggests you launch with `at`; I would follow
   that form unless you say otherwise.

**Proposed coding prompts** (to be written at the next planning prompt).

- *Coding 1, interactive, minutes.* Sampler, track generator, pair engine.
  Checks: the two Julia runs to round-off; pair counts and moments against
  `compute_glider_sf`; the generator against Dan's file. It reports the
  pair counts per bin and batch for each box size, the time per tile, and
  a figure of the tracks. No full run.
- *Coding 2, batch job.* Glider Level 0 for the five box sizes, plus Dan's
  tracks in the 100 km tiles.
- *Coding 3.* Measurements, sign test, rates, coverage, and the paired
  comparison with the Eulerian tables.
- *Coding 4.* Figures.

I would stop after Coding 1 for you to look at the tracks and the pair
counts before the long run.

**Questions (round 2).**

9. **Generator.** Random waypoints, uniform in the box, 0.25 m/s, a
   position every 3 h, fixed seeds. Agreed?

>A. Agreed

10. **Starting positions.** Dan's gliders all start at the box centre. In a
    300 km box they need about a week to spread out. Options: start each
    glider at a random point (my suggestion), or start at the centre as
    Dan did. With one flight through the whole record the choice only
    affects the first days of the earliest window.

>A. Start at the center.  This is more realistic than a random point (they are deployed by ship)

11. **Tracks per tile.** An independent seeded track set for every tile (my
    suggestion), or the same tracks in every tile of a given size? And do
    you want the cross-check with Dan's file at 100 km × 100 d?

>A. Independent seeded track set for every tile.  No, we don't need to cross-check with Dan's file. 

12. **A survey that fails the 100-pair rule.** If any bin in 15–70 km has
    under 100 pairs in any batch, I suggest the survey counts as
    *indeterminate*, with the fraction of such surveys reported
    separately. The alternative is to drop the poor bins from the
    statistic, which changes what `mean3` means from survey to survey.
    Which do you prefer?

>A. Indeterminate.  This is better than dropping the poor bins.

13. **Batch mechanics on `profx`.** Do you launch with `at`, `nohup`, or a
    scheduler? How many cores may the job use? I would parallelize over
    tiles.

>A. Let's use `nohup`.  You can use 10 cores

14. **The coding prompts.** Is the split above (four prompts, a stop after
    the first) what you want? And will they be executed on `profx` by
    Opus 5.5, as for `how_big_long.md`? If so I will write them to be
    self-contained.

>A. Yes, four prompts is fine.  I will execute them on `profx` by Opus 5.5.

#### Round 3: notes on answers 9–14 (Planning prompt 2)

*Claude (2026-12-16). The coding prompts are under Prompts/Coding and
execution. Three choices in them are mine and were not asked; change them
there before running if you disagree.*

1. **Every survey is its own deployment** (answer 10). You chose the centre
   start because gliders are deployed by ship. I took that to apply to every
   survey, not only to the start of one 14.7-yr flight: each (tile, window)
   starts with the ten gliders at the box centre, with its own seed.
   - Consequence 1: the pairs must be formed separately for each survey
     length (four flights of the record per tile, not one). This costs
     four times more computing, which is still small, and 3-yr or 5-yr
     surveys can no longer be had for free; they would be a new run.
   - Consequence 2: the first days of a survey have many close pairs, since
     the gliders have not yet spread. In a 300 km box this may *help* the
     15–70 km range. It also makes the first batch unlike the others, which
     could upset the batch-means error. Coding 1 measures the first effect
     (M2) and Coding 3 the second (batch values by batch number).
   - If you meant a single continuous flight, say so before Coding 2; it is
     the constant `DEPLOY` in the engine.

2. **A "T-day" survey flies T − 1 days.** The Eulerian survey of T days is
   T daily snapshots. The gliders are deployed at the first snapshot and
   recovered at the last, so the same water and the same days are used and
   no snapshot outside the window is needed. Dan's file does the same
   (100 days of flight need 101 snapshots).

3. **Half a grid cell.** The Julia sampler puts x = 0 at the first grid
   point; the Eulerian engine puts grid point k at (k + 0.5) dx. The
   production runs use the Eulerian convention so that a tile is the same
   water in both analyses. The Julia convention is kept only to check the
   sampler against the existing runs. The difference is 2 km.

**Also noted.**

- No cross-check with Dan's file as a production run (answer 11). Coding 1
  still compares the generator with his file descriptively (leg lengths,
  turning points, pair counts), because the generator rests on my reading
  of 70 rows.
- Before Coding 1 on `profx`: pull the repository there, so that this
  document and `py/qg_glider_inventory.py` are present. The checks need
  `Analysis/Output/qg_glider_traj_ts*` and `qg_glider_SF_ts*` and
  `Analysis/Outputs/qg_howbig_sign_realizations.parquet` on `profx`.
- Order: Coding 1, then you review the tracks figure and pair counts;
  Coding 2 launches the `nohup` job and returns; Coding 3 when the job is
  done; Coding 4.

### Coding

*Questions arising in the coding prompts. Answer below each with `>A.`.*

15. **C3 failed, and the cause is in the paper's pipeline, not the new
    engine** (Coding 1; details in Q&A / Results, C3). `compute_glider_sf`
    sets `distE`, `distN` from `x_m`, `y_m`, but `ProfilerPairs.__init__`
    (default `skip_dist=False`) then calls `calc_dist()`. That overwrites
    them with offsets re-derived from the fake lat/lon that
    `SprayData.from_QG_glider` builds. Separately, its mask
    `glider.missid == ss` is a scalar `False` (missid starts at 1, `ss` at
    0), so the x_m distances it sets are empty anyway. The paper's pipeline
    therefore uses separations that are off by up to 0.4% (0.38 km) and
    directions off by up to 0.4°. With `skip_dist=True` and the right rows,
    ProfilerPairs agrees with the engine exactly (counts identical, moments
    to 3e-13). Two decisions:
    (a) May I treat C3 as passed on the `skip_dist=True` comparison and go
    on to Coding 2 with the engine unchanged? Default: yes, once you agree.
    (b) Should `glider_analysis.compute_glider_sf` be fixed (pass
    `skip_dist=True`, fix the mask) and the paper's glider realizations A
    and B recomputed? I have changed neither. The effect on the paper's
    curves should be small, but it has not been measured.

>A. (a) yes, that looks fine; (b) discuss with me this issue further before fixing.
I recall fussing with these distances previously and need to be further convinced
that the current code is incorrect.

16. **Gliders see 10–20% less S2 than full sampling** (C6). In all five
    centre tiles (latest 100-day window), the pooled glider S2 over
    15–70 km is 0.64–1.07 times the Eulerian S2, mostly 0.8–0.95. That is
    within the factor of 2 of the check, but every box is low. One possible
    cause: random waypoints over-visit the box centre (46% of the time in
    the central quarter), and the Eulerian average weights the whole box.
    This is one window only. Default: add S2 (mean over 15–70 km) to the
    paired comparison of Coding 3, so the bias is measured over the
    ensemble.

>A. Yes, include S2 in the paired comparison.

17. **The production run is small** (M3): about 9 CPU-minutes for all
    19 158 surveys, so about 1 minute with 10 processes, plus reading the
    5.6 GB model, and about 2.4 GB on disk. Default: keep the `nohup`
    launch of Coding 2 as written. It costs nothing and lets you log out.

>A. Yes, keep it

### More gliders

*Questions arising in Coding prompt 6. Answer below each with `>A.`.*

22. **Nested fleets (the default I used).**
    - Each survey keeps the 10-glider seed, SeedSequence([2026, L, box, T,
      iwin]). The generator draws waypoints glider by glider, so the first
      10 gliders of the 20-, 30- and 50-glider fleets fly exactly the
      10-glider tracks. Likewise the 20 are inside the 30, and the 30
      inside the 50.
    - Gain: every survey is a paired comparison across n, and the
      differences come only from the added gliders.
    - Alternative: an independent seed per n, by adding n to the
      SeedSequence. That gives fleets with no shared gliders; the rates
      would differ only by sampling noise.
    - Default: keep the nested fleets.
>A. Keep the nested fleets.
23. **Figures show only n = 20, 30, 50, as asked.**
    - The 10-glider values of the same cells are in the Coding 6 table, and
      the full-sampling f_pos is printed under each T in the sign figure.
    - Default: leave the 10-glider row out. Say if you want it added as a
      reference row.
>A. Agreed, keep the 10-glider row out.

## Q&A / Results

### Coding 1 (2026-12-17, Opus 5.5 on `profx`)

Code: `Analysis/py/qg_glider_sf.py` (`python qg_glider_sf.py checks`), log
`Analysis/Outputs/qg_glider_sf_checks.log`; diagnosis of C3:
`Analysis/py/qg_glider_sf_c3diag.py`, log
`Analysis/Outputs/qg_glider_sf_c3diag.log`. Figure:
`Analysis/Figures_new/fig_glider_tracks.png`.

**Checks.** C1 PASS, C2 PASS, **C3 FAIL** (cause found: question 15),
C4 PASS, C5 descriptive, C6 PASS.

- **Model file.** x[0] = 1953.125 m = 0.5 dx, and the same for y, so the
  half-cell statement is confirmed. u, v are float64 and are held as
  float64. The whole record 1825–7199 takes 5.64 GB (730 days: 0.77 GB,
  read in 0.5 s).
- **C1, sampler against Julia.** Both runs: positions agree to 1.75e-10 m.
  u and v agree to 8.7e-16 and 1.0e-15 m/s (ts6001), with the same order
  of agreement for ts5001.
- **C2, pair engine against the inventory.** Both runs give 179 910 pairs,
  145 894 of them in 15–70 km. The first bins are 1996, 5915, 8873 and
  11841, all exact. `mean3` = −9.6060e-6 and 3.1044e-6, `eps` =
  −2.2011e-10 and 3.7136e-11, matching the quoted values to their 4
  digits. Against `glider_pairs`, per day and per bin, the counts are
  identical and the sums differ by at most 1.3e-15 relative.
- **C3, against `compute_glider_sf` (json).** Totals: 179 853 for the
  engine against 179 854 in the json. Bin by bin the counts differ by
  1–46 pairs (for example bin 11, 32.1–44.0 km: 38 228 against 38 182),
  and the moments differ by 1e-3 to 1 relative (S3 worst). The full tables
  are in the checks log. The diagnosis script shows:
  1. `compute_glider_sf` as written reproduces the json to 1e-14, so the
     files are not stale.
  2. Run with `skip_dist=True` and each glider's own rows, ProfilerPairs
     equals the engine: counts identical, moments to 7e-14 (ts5001) and
     3e-13 (ts6001).
  3. Both pipelines form the same pairs, matched in time. Only the
     separations differ. Distance ratio (as written / plain): 0.9967 to
     1.0039, at most 0.38 km. Direction: up to 0.41°. The pipeline's
     `distE` runs from −51 to 50 km: it is recentred and projected
     through the lat/lon.

  The engine was not changed. ProfilerPairs bins are (lo, hi] and the
  engine's are [lo, hi). This makes no difference here (step 2 is exact).
- **C4, generator** (20 × 730-day flights per L). Every position is inside
  [0, L]², and no step is longer than 2.7 km. Shorter steps (turns) are
  5.2%, 3.4%, 2.6%, 2.1% and 1.7% of steps for L = 100 to 300 km. Mean leg
  after the first, against the expected 0.5214 L: 0.5217 ± 0.0010,
  0.5235 ± 0.0012, 0.5219 ± 0.0014, 0.5230 ± 0.0016 and 0.5196 ± 0.0018 L.
  The same seed gives identical tracks; a different seed gives different
  ones.
- **C5, against Dan's file. His pattern looks like random waypoints.**

  | | Dan | generated (20 × 100 d) |
  |---|---|---|
  | leg quantiles 10/25/50/75/90% (km) | 18.9 / 32.4 / 48.6 / 67.5 / 81.0 | 19.7 / 32.9 / 51.4 / 70.3 / 85.1 |
  | mean leg (km) | 49.4 | 52.0 (theory 52.1) |
  | first leg from centre (km) | 41.0 | 39.7 (theory 38.3) |
  | turning points in central quarter | 0.26 | 0.25 |
  | time in central quarter | 0.449 | 0.462 (0.438–0.498) |
  | pairs, all / 15–70 km | 179 910 / 145 894 | 179 910 / 145 856 |

  The pair counts per bin agree to within about 10% out to 100 km (full
  list in the log). One difference: Dan's steps are always exactly
  2.700 km, and his turning points lie up to 1 km outside the box. His
  gliders seem to keep the full step and overshoot a waypoint, where ours
  cut the corner. This is a detail; it is not a different pattern.
- **C6, one survey per L** (centre tile, T = 100 d, window 7100–7199).
  Criterion: S2 within a factor of 2 in every bin of 15–70 km, and
  |S1|/√S2 < 0.3.

  | L (km) | box | S2 glider / Eulerian | max \|S1\|/√S2 glider (Eulerian) |
  |---:|---:|---|---|
  | 100 | 44 | 0.78–0.91 | 0.117 (0.070) |
  | 150 | 21 | 0.82–0.96 | 0.100 (0.013) |
  | 200 | 12 | 0.79–0.94 | 0.056 (0.004) |
  | 250 | 5 | 0.64–1.07 | 0.098 (0.013) |
  | 300 | 4 | 0.82–0.98 | 0.059 (0.009) |

  All pass, but the gliders are low in every box (question 16).

**M1, pairs** (100-day surveys, centre tile, iwin 0–19 with their
production seeds; per-bin tables in the log).

| L (km) | pairs per survey | fraction in 15–70 km (min–max) | smallest batch count of a 15–70 km bin: median (min) | under-sampled |
|---:|---:|---|---|---|
| 100 | 178 110 | 0.81 (0.78–0.83) | 1595 (1456) | 0/20 |
| 150 | 178 110 | 0.57 (0.55–0.60) | 1268 (1039) | 0/20 |
| 200 | 178 110 | 0.39 (0.36–0.42) | 658 (373) | 0/20 |
| 250 | 177 591 | 0.28 (0.24–0.31) | 379 (224) | 0/20 |
| 300 | 173 176 | 0.21 (0.18–0.25) | 279 (191) | 0/20 |

- Your hand estimate of 15–20% in 15–70 km for the 300 km box is close.
  The measured fraction is 21% (18–25%).
- The poorest bin is always the first one, 15–20 km. At 300 km its count
  in a 25-day batch is 191–445 over the 20 surveys, so the 100-pair rule
  passes with a margin of about 2. No survey is under-sampled at
  T = 100 d.
- Pairs beyond 250 km are dropped by the bins. This affects only the
  250 km and 300 km boxes; it is about 3% of the pairs at 300 km.

**M2, the effect of the centre deployment** (pairs in 15–70 km per day,
mean of 20).

| L (km) | day 0 | 1 | 2 | 3 | 5 | 7 | 10 | 14 | mean, days 25–99 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 657 | 1507 | 1374 | 1472 | 1454 | 1431 | 1440 | 1453 | 1446 |
| 150 | 672 | 1422 | 985 | 812 | 987 | 1072 | 990 | 1123 | 1018 |
| 200 | 664 | 1401 | 818 | 623 | 522 | 660 | 708 | 691 | 689 |
| 250 | 650 | 1363 | 767 | 517 | 336 | 378 | 539 | 469 | 476 |
| 300 | 667 | 1373 | 726 | 519 | 326 | 244 | 308 | 363 | 352 |

- Day 1 has two to four times the steady rate in the larger boxes, as the
  gliders pass through 15–70 km while they spread out. In the 300 km box
  the excess lasts about 3 days, followed by a dip below the steady rate
  on days 5–10.
- The first 25-day batch of a 300 km survey therefore holds roughly 10–15%
  more 15–70 km pairs than later batches. They come from a cluster near
  the centre in the first days.
- The last day of every survey has almost no pairs (36 at 100 km). This is
  by design: the flight ends at the time of snapshot t1, so only pairs
  centred on that instant fall in day T − 1.

**M3, cost** (single core, median of 3; seconds per survey).

| L \ T | 100 d | 182 d | 1 yr | 2 yr |
|---:|---:|---:|---:|---:|
| 100–300 | 0.013–0.015 | 0.024–0.025 | 0.050–0.051 | 0.101–0.105 |

- The cost does not depend on L. Total: 0.15 CPU-hours for 19 158
  surveys, about 1 minute with 10 processes, plus reading 5.6 GB of model
  (a few seconds to a minute).
- Disk, with zlib level 4: 558 B per survey-day at 100 km and 1074 B per
  survey-day at 300 km. About 2.4 GB in all (5.4 GB uncompressed).

**Figure.** `fig_glider_tracks.png`: the ten tracks of one 100-day survey
per L, and the median pair count per 5 km bin. As L grows, the counts
flatten and move out of 15–70 km.

**Stop for JXP.** Please review the tracks, the pair counts and
questions 15–17 before Coding 2.

### Coding 2 (2026-12-17, Opus 5.5 on `profx`)

Driver added to `Analysis/py/qg_glider_sf.py` (`work_list`, `run`,
`write_cell`, `pretest`, command line `run` / `pretest`). Launch script:
`Analysis/nohup_qg_glider_sf.sh`.

- **Work list.** The survey counts per (L, T) match the table of the
  prompt exactly (asserted on every run). Every tile has every window, and
  T = t1 − t0 + 1 in every window.
- **Pretest** (`python qg_glider_sf.py pretest`, log
  `Outputs/qg_glider_sf_pretest.log`). Two cells, (L 300, T 730) and
  (L 100, T 100), with `--max-box 2`, run with 1 and with 10 processes
  into `$OS_DATA/QG/GliderSF/pretest_np{1,10}/`. The files are identical
  (every variable and coordinate). Time per survey per process: 0.117 and
  0.115 s at (300, 730), and 0.014 s at (100, 100), with 1 and 10
  processes. Prompt 1 measured 0.101 and 0.015 s.
- **Launched** at 17:14 PST with `nohup`. Process id **879763**; log
  `Analysis/Outputs/qg_glider_sf_run.log`; output
  `$OS_DATA/QG/GliderSF/qg_glider_sf_L{L}km_T{T}d.nc`. The model
  (1900–7199, 5.56 GB) was read in 3.4 s. The first two cells
  (L 100, T 100 and T 182) took 17–18 s each. **Expected finish: about
  17:20–17:25 PST**, roughly 5–10 minutes in all, set mostly by writing
  the compressed files; about 2.4 GB on disk.
- Answer 16 (S2 in the paired comparison) is for Coding 3. The Level-0
  sums already hold what it needs.

### Coding 3 (2026-12-17, Opus 5.5 on `profx`)

Code: `Analysis/py/qg_glider_howbig.py` (`python qg_glider_howbig.py all`,
40 s); log `Analysis/Outputs/qg_glider_howbig.log`. Tables in
`Analysis/Outputs/qg_glider_howbig_{realizations,rates,mindesign,paired,batchcorr,batchnum,snr}.*`,
plus `_batches.parquet` (25-day batch values, gliders and full sampling)
and `_euler_s2.parquet`. Curves: `$OS_DATA/QG/GliderSF/qg_glider_curves_L{L}km_T{T}d.npz`.

**Precondition.** All 20 Level-0 files are present. The run log has 20
`done` lines and `run finished in 153.4 s` (the job ended at 17:17), with
no error.

**Checks: all PASS.**
- K1, independent loop. Three surveys were recomputed: (100, 100),
  (200, 365) and (300, 730), each with box 0, `iwin` 0 and m = 25 d. The
  loop regenerated the tracks, sampled them with
  `qg_glider_inventory.sample_tracks`, re-formed the pairs one by one with
  `glider_pairs`, and pooled each batch with `binned_moments`. `mean3`,
  `eps`, their `se` and `bmean`, `n_fit` and `nmin_batch` all agree to
  1.5e-14 relative or better.
- K2, row counts. 95 790 rows, which is 19 158 surveys × 5 values of m;
  every (L, T) matches and no key is duplicated.
- K3, outcome columns. They equal `sign_outcome` applied to the table, with
  under-sampled surveys set to indeterminate: 0 mismatches in 383 160. The
  rates follow exactly.
- K4, Eulerian moments through the glider routines. The Eulerian Level 0
  at L 200, T 365 was fed through `survey_pooled` and `batch_pooled` with
  one "pair" per day and bin. This recovers all 1750 rows of the Eulerian
  sign table (`eps`, `mean3`, `_bmean`, `_se`) to 5e-16. The two tables
  measure the same thing.
- The join is complete: every one of the 95 790 glider rows found its
  Eulerian partner, and x0, y0, t0, t1 and K agree.

**Main result.** With ten gliders, no box of 100–300 km establishes the
sign in 2 yr. The fraction of surveys that do never exceeds 0.62, where
full sampling reaches 0.98–1.00 at 2 yr for L ≥ 150 km.

*`f_pos` (`mean3`, one-sided 95%, m = 25 d), gliders / full sampling.
Wilson 68% interval on the glider value in brackets.*

| L (km) | 100 d | 182 d | 1 yr | 2 yr |
|---:|---|---|---|---|
| 100 | 0.12 [0.12,0.13] / 0.18 | 0.19 [0.18,0.19] / 0.29 | 0.28 [0.27,0.29] / 0.47 | 0.44 [0.42,0.46] / 0.72 |
| 150 | 0.14 [0.14,0.15] / 0.31 | 0.24 [0.22,0.25] / 0.55 | 0.37 [0.35,0.39] / 0.80 | 0.57 [0.54,0.60] / 0.98 |
| 200 | 0.14 [0.13,0.15] / 0.52 | 0.25 [0.23,0.26] / 0.84 | 0.40 [0.37,0.42] / 0.97 | **0.62** [0.58,0.65] / 1.00 |
| 250 | 0.13 [0.12,0.14] / 0.77 | 0.21 [0.19,0.23] / 0.97 | 0.36 [0.33,0.39] / 1.00 | 0.50 [0.45,0.55] / 1.00 |
| 300 | 0.13 [0.12,0.15] / 0.91 | 0.18 [0.16,0.21] / 1.00 | 0.28 [0.24,0.32] / 1.00 | 0.51 [0.45,0.57] / 1.00 |

- `eps` at 95% is a little lower: 0.40, 0.55, 0.59, 0.48 and 0.46 at 2 yr
  for L = 100 to 300 km.
- At 99% the gliders reach at most 0.36 (`mean3`) and 0.34 (`eps`), both at
  200 km and 2 yr. Full sampling reaches 0.99–1.00 there.
- All four grids are in the log.

**Smallest sufficient design** (`qg_glider_howbig_mindesign.csv`). For
gliders the answer is "not reached in 2 yr" for every L, statistic, level
and target P (0.68, 0.90, 0.95). Full sampling on the same T grid reaches
0.90 at 95% (`mean3`) in 730, 365, 182 and 100 d for L = 150, 200, 250 and
300 km. At 100 km it does not reach 0.90 within 2 yr.

**Is there a best box size at fixed T? Yes, a broad one at 150–200 km.**
- At 2 yr `f_pos` rises from 0.44 (100 km) to 0.57–0.62 (150–200 km), then
  falls to 0.50–0.51 (250–300 km). The 68% intervals of 150 and 200 km
  overlap; both lie above 100 km and above 250–300 km.
- At T ≤ 182 d the curve is flat (0.12–0.14 at 100 d).
- The glider scatter of `mean3` is smallest at 200 km at every T: at 2 yr it
  is 7.2, 5.6, 4.4, 5.4 and 6.0 × 10⁻⁶ for L = 100 to 300. The Eulerian
  scatter keeps falling with L.

**Spurious negatives, under-sampling, coverage** (`mean3`, 95%, m = 25 d).
- `f_neg`, gliders: at most 0.02 (Wilson upper bound 0.03), at 100 and
  300 km and T = 100 d. It is 0.00–0.01 for T ≥ 1 yr. Full sampling: at
  most 0.014.
- `f_neg` at 99%: at most 0.01. For `eps` at 95% the largest is 0.03
  (100 km and 300 km at 100 d).
- `f_under` at m = 25 d: 0 in every cell, except 1 survey of 126 at
  (300 km, 1 yr), where the 15–20 km bin falls below 100 pairs in one batch.
  The 100-pair rule matters only for short batches at large L. At
  m = 15 d, 300 km: 0.10, 0.35, 0.62 and 0.78 for T = 100 d to 2 yr. At
  m = 15 d, 250 km: up to 0.07.
- Coverage of the one-sided 95% limit (surveys that are not under-sampled):
  gliders 0.92–0.97 against 0.94–0.97 for full sampling. The cells below
  0.93 are 300 km at 1 yr (0.92 [0.89, 0.94]), 300 km at 2 yr
  (0.92 [0.88, 0.95]) and 150 km at 2 yr (0.92 [0.91, 0.94]). At 99%: 0.97–1.00.

**Paired comparison** (`qg_glider_howbig_paired.csv`, m = 25 d).

*Bias.*
- Ratio of the glider mean to the Eulerian mean, with its standard error
  (surveys treated as independent):
  - `mean3`: 0.91–0.95 ± 0.02 at 100 km and 0.87–0.97 ± 0.03 at 150 km.
    At 200–300 km it ranges from 0.80 to 0.98 (± 0.03–0.08).
  - `eps`: the same to within 0.01.
- Every one of the 20 cells is below 1. At 100 km each cell is 2.3 to
  4.6 standard errors low.
- So the gliders underestimate the third moment by about 5–10%.
- **S2 (answer 16).** The glider S2 over 15–70 km is 0.971–0.979 of the
  Eulerian S2 in every cell (± 0.001–0.006). That is a uniform 2.5% deficit.
  The 10–20% deficit of C6 came from one window per L and does not hold in
  the ensemble. The S2 values of paired surveys correlate at 0.86–0.97.

*Cost of ten gliders* (`mean3`; `eps` within 0.1).

| L (km) | std ratio g/e (100 d – 2 yr) | its square: T multiplier | correlation g–e |
|---:|---|---|---|
| 100 | 1.46–1.50 | 2.1–2.2 | 0.60–0.63 |
| 150 | 1.78–1.91 | 3.2–3.6 | 0.40–0.53 |
| 200 | 2.29–2.57 | 5.3–6.6 | 0.30–0.39 |
| 250 | 3.64–3.90 | 13–15 | 0.19–0.29 |
| 300 | 4.49–5.43 | 20–29 | 0.17–0.24 |

- The ratio hardly changes with T but grows steeply with L.
- The glider scatter at fixed T is nearly independent of L. At 100 d it is
  1.4–1.9 × 10⁻⁵ for all five boxes. With a fixed fleet, sampling noise
  sets it, not the number of eddies in the box.
- The median batch-means `se` is larger for gliders by the same factor:
  1.4 at 100 km and 4.8 at 300 km, both at 2 yr.

*Outcomes at 95%* (`mean3`; counts, gliders × full sampling, in the log
and the csv).
- Almost every survey that is positive with full sampling but
  indeterminate with gliders is a loss of power, not an error. Examples:
  - 200 km, 1 yr: 200 of 341 positive Eulerian surveys are indeterminate
    with gliders.
  - 300 km, 2 yr: 31 of 63.
- Opposite signs:
  - glider negative where full sampling is positive: 0–8 surveys per cell,
    47 in total over all 20 cells (most at T ≤ 182 d);
  - glider positive where full sampling is negative: one survey in all
    20 cells (100 km, 182 d).

**Batch-length check** (`qg_glider_howbig_batchcorr.csv`, `_batchnum.csv`).
- *Coverage and se_ratio against m.* They behave as for full sampling.
  Glider coverage at 95% (`mean3`) is 0.90–0.98 for every m; the lowest values are at
  m = 15 d with T ≥ 1 yr. The glider `se_ratio` is 0.50–0.99 and rises with
  T and m, like the Eulerian 0.53–1.00.
- *Lag-1 correlation of batch values within a survey.* It is measured about
  the survey's own mean, which biases it by about −1/K. The same estimator
  was applied to the Eulerian surveys.
  - At m = 25 d the glider values lie within 0.07 of −1/K at every L
    and T (below it at T = 100 d, where K = 4, and above it at 2 yr). For example: 100 km, 2 yr: 0.015 against −0.034; 300 km, 2 yr:
    −0.002 against −0.034.
  - The Eulerian values are higher: up to 0.24 at (300 km, 2 yr).
  - The glider batches are therefore closer to independent than the
    Eulerian ones. Glider sampling noise, independent from batch to batch,
    dominates. The batch-means error is not more optimistic for gliders
    than for full sampling.
- *Mean batch value by batch number* (T = 1 yr, 14 batches).
  - No deployment signature. At 300 km, batch 1 has `mean3` =
    10.4 ± 2.9 × 10⁻⁶ against 0.1–11.5 (each ± 2–3) for batches 2–14.
  - At the other sizes every batch is within its scatter of the cell mean,
    and the Eulerian batches show the same pattern.
  - Batch 1 holds more 15–70 km pairs: +21% at 300 km (11 213 against about
    9 200), +7% at 200 km and +1% at 100 km. Part of this is its extra day:
    365 = 14 × 26 + 1.

**How long would it take?** An extrapolation, not a measurement
(`qg_glider_howbig_snr.csv`).
- The glider scatter falls as T^−b with b = 0.48–0.57, and the glider mean
  does not change with T.
- Target: the smallest mean/scatter ratio among the Eulerian cells that
  reach 0.90. That is 2.81 for `mean3` and 3.09 for `eps`.
- Extrapolating from 2 yr, the gliders reach the target at about these
  survey lengths:

  | L (km) | 100 | 150 | 200 | 250 | 300 |
  |---|---|---|---|---|---|
  | `mean3` (yr) | 10.4 | 6.4 | **3.6** | 6.6 | 6.3 |
  | `eps` (yr) | 14 | 8.6 | **4.8** | 8.1 | 8.4 |

- Treat these as rough: they rest on 63–700 surveys at 2 yr and on a power
  law over a factor of 7 in T.

**Conclusions.**
1. Ten gliders cut the power of the sign test sharply. The best design on
   the grid, 200 km for 2 yr, establishes the positive sign in 0.62
   [0.58, 0.65] of surveys at 95%. Full sampling of the same boxes and
   windows does so in 1.00.
2. Unlike full sampling, a bigger box does not help beyond about 200 km:
   the fleet's pairs in 15–70 km fall from 81% to 21% of all pairs.
3. Spurious negatives stay rare (≤ 0.02 at 95%, ≤ 0.01 at 1 yr or more).
   The batch-means error keeps its nominal coverage with gliders.
4. Gliders underestimate `mean3` and `eps` by about 5–10% and S2 by 2.5%.
   This is small next to their scatter. I have not identified the cause.
   One possibility is the linear-in-time and bilinear-in-space
   interpolation, which smooths the sampled velocity; it was not tested.

### Coding 4 (2026-12-17, Opus 5.5 on `profx`)

Code: `Analysis/py/figs_glider_howbig.py` (`python figs_glider_howbig.py
all`, 8 s). It reads only saved tables and files; the tracks are
regenerated from their seeds, which needs no model. Figures are in
`Analysis/Figures_new/`, and I looked at each one.

- **`fig_glider_sign.png`** (layout and colours of `fig_howbig_sign.png`;
  5 L × 4 T; `mean3` and `eps` at 95% and 99%; each cell gives `f_pos`,
  `f_neg` and N; the black dashed line is the 0.90 boundary of full
  sampling). Finding: no glider cell reaches 0.68, let alone 0.90. Every
  cell to the upper right of the dashed boundary would be sufficient with
  full sampling.
- **`fig_glider_ensemble.png`** (L = 100, 200, 300 km × T = 100 d, 1 yr,
  2 yr; up to 100 glider curves, the 16–84% band, the glider median, the
  full-sampling median dashed, the truth in black). Finding: over 15–70 km
  the glider median follows the full-sampling median and the truth,
  slightly low. Its band is several times wider than the signal at
  200–300 km, even at 2 yr.
- **`fig_glider_vs_full.png`** (`mean3`, 95%). Finding: with full
  sampling, larger boxes reach 0.90 quickly. With gliders, all five sizes
  stay between 0.44 and 0.62 at 2 yr. The scatter ratio, gliders over full,
  grows from 1.5 at 100 km to 4.5–5.4 at 300 km, nearly independent of T,
  so the survey would have to be 2–29 times longer.
- **`fig_glider_paircounts.png`**. The left panel is drawn for T = 100 d,
  where K = 4. Finding: the smallest 25-day batch count stays above 100 in
  in every 15–70 km bin. Its weakest point is the 15–20 km bin at 300 km:
  median 278, 5th percentile 185, and 105 in the poorest of the 477
  surveys (`figs_glider_howbig.min_batch_counts`). Surveys
  become under-sampled only with 15-day batches at 250–300 km (up to 0.78
  at 300 km and 2 yr).
- **`fig_glider_tracks.png`** (remade here from the seeds and the Level-0
  files; identical in content to the prompt-1 figure). Finding: the
  random-waypoint tracks fill each box. As L grows, the pair counts shift
  out of 15–70 km.

### Coding 5 (2026-12-17, Opus 5.5 on `profx`): 3 and 5 yr in a 100 km box

Code: new `Analysis/py/qg_glider_long.py` (`run`: Level 0 in 36 s with
10 processes; `analyze`: 29 s; log `Outputs/qg_glider_long.log`). The design
is unchanged from prompts 1–4: ten gliders from the centre, one deployment
and seed per survey, and the same tiles and windows as the Eulerian table.
That table already holds 3 and 5 yr, so every new survey has a fully sampled
partner: 100 tiles × 4 windows at 3 yr (400 surveys) and 100 tiles × 2
windows at 5 yr (200 surveys). The new rows are in
`Outputs/qg_glider_long_*.csv/parquet`. The prompt-3 tables are unchanged.

**Checks.** All three pass.
- K1: one survey at each length is recomputed by the independent loop. It
  agrees to 2e-15 (3 yr) and 3e-14 (5 yr).
- K2: 3000 rows, as expected.
- K3: 0 outcome mismatches in 12 000.
- The join to the Eulerian partners is complete.
- Pairs per survey-day are 1798 and 1799, in line with 1781–1797 at
  100 d–2 yr.
- No survey is under-sampled at any m.

**f_pos for L = 100 km, m = 25 d [Wilson 68%].** The 3 yr and 5 yr columns
are new.

| | 100 d | 182 d | 1 yr | 2 yr | **3 yr** | **5 yr** |
|---|---|---|---|---|---|---|
| `mean3` 95%, gliders | 0.12 | 0.19 | 0.28 | 0.44 | **0.59** [0.57, 0.62] | **0.70** [0.67, 0.74] |
| `mean3` 95%, full | 0.18 | 0.29 | 0.47 | 0.72 | 0.84 | 0.96 |
| `eps` 95%, gliders | 0.12 | 0.18 | 0.26 | 0.40 | **0.54** [0.52, 0.56] | **0.66** [0.62, 0.69] |
| `eps` 95%, full | 0.17 | 0.27 | 0.44 | 0.68 | 0.81 | 0.94 |
| `mean3` 99%, gliders | 0.02 | 0.05 | 0.10 | 0.20 | **0.30** | **0.47** |
| `mean3` 99%, full | 0.03 | 0.08 | 0.20 | 0.45 | 0.65 | 0.85 |

- f_neg = 0.000 at 3 and 5 yr, at both levels.
- Coverage at 95% is 0.93 (3 yr) and 0.92 (5 yr).

**What the two runs show.**
1. *Ten gliders in a 100 km box do not establish the sign reliably even in
   5 yr.* The positive fraction at 95% reaches 0.70 for `mean3`. That is the
   first glider cell of the whole study above 0.68, but it is far from 0.90.
   Full sampling reaches 0.90 at 5 yr (`mean3` and `eps`, 95%). Gliders reach
   0.90 nowhere on the grid
   (`qg_glider_long_mindesign.csv`).
2. *The cost of ten gliders does not change with T.*
   - The scatter ratio, gliders over full sampling, is 1.64 at 3 yr and
     1.47 at 5 yr for `mean3`. At 100 d–2 yr it is 1.46–1.50. Both new
     values rest on few independent time windows (4 at 3 yr, 2 at 5 yr;
     the 100 tiles of a window share its eddies), so 1.64 is not
     clearly different from 1.5.
   - So gliders need about 2.2 times the survey length of full sampling, as
     in prompt 3.
   - Gliders at 5 yr (0.70) are close to full sampling at 2 yr (0.72),
     which fits that factor.
3. *The prompt-3 extrapolation holds.* The prompt-3 fit predicted a
   signal-to-scatter ratio for `mean3` of 1.54 at 3 yr and 1.97 at 5 yr.
   The measured values are 1.48 and 1.94. Refitted over all six T, the
   scatter falls as T^−0.47. The survey length at which ten gliders reach
   the ratio of a full-sampling cell with f_pos ≥ 0.90 becomes about 4000 d
   (11 yr) for `mean3` and 5450 d (15 yr) for `eps`. That is an
   extrapolation, not a measurement. The prompt-3 estimate was 3790 d and
   5210 d.
4. *Bias.* The glider mean over the full-sampling mean is
   0.97 ± 0.03 (3 yr) and 0.93 ± 0.03 (5 yr) for `mean3`, and 0.974–0.975
   for S2. That is the same low bias as at shorter T, still unexplained.
5. *Paired outcomes at 5 yr (`mean3`, 95%).*
   - Of the 193 surveys that full sampling calls positive, gliders also
     call 140 positive and 53 indeterminate.
   - Gliders call one survey positive that full sampling leaves
     indeterminate.
6. *Batch errors.* The lag-1 correlation of 25-day glider batches is 0.02.
   The batch standard error is 0.76 (3 yr) and 0.83 (5 yr) of the actual
   scatter, against 0.89 and 0.85 for full sampling. Coverage stays at
   0.92–0.93.

**Figures updated** (`figs_glider_howbig.py all`, all re-checked by eye):
- `fig_glider_sign.png`: the grid now runs to 5 yr. The L = 100 km row has
  the new cells; the others say "not run". The full-sampling 0.90 boundary
  now passes between 3 and 5 yr at 100 km.
- `fig_glider_vs_full.png`: the 100 km glider curve extends to 3 and 5 yr,
  and the full-sampling curves run to 5 yr for every L. In the right panel,
  the 3 and 5 yr scatter ratios are single points at 100 km.
- `fig_glider_ensemble.png`: a fourth column (5 yr). Only the 100 km panel
  has data; 200 and 300 km say "not run".
- `fig_glider_paircounts.png`: f_under at 3 and 5 yr is shown at 100 km
  (0 at every m).
- `fig_glider_tracks.png`: unchanged.

### Coding 6 (2026-12-18, Opus 5.5 on `profx`): 20, 30 and 50 gliders in a 100 km box

**Code and runs.**
- New `Analysis/py/qg_glider_more.py`:
  - `run`: Level 0 as a `nohup` batch job, `Analysis/nohup_qg_glider_more.sh`;
    15 cells in 42 min with 10 processes.
  - `analyze`: 61 s; log `Outputs/qg_glider_more.log`.
- New `Analysis/py/figs_glider_more.py`.
- Level 0 goes to `$OS_DATA/QG/GliderSF/n{20,30,50}/`; tables are in
  `Outputs/qg_glider_more_*`.
- Design as before (L = 100 km; T = 100 d, 182 d, 1 yr, 2 yr, 3 yr), with
  *nested* fleets: the first 10 gliders of every fleet fly the 10-glider
  tracks (question 22).

**Checks.** All pass.
- N1: the fleets are nested in 18 tested fleets.
- N2: pairs per cell are exactly n(n−1)/90 times the 10-glider runs
  (4.222, 9.667, 27.222).
- K2: 160 500 rows, as expected.
- K3: 0 outcome mismatches for every n.
- N3: an independent recomputation of one survey each for (n 50, 100 d) and
  (n 20, 182 d) agrees to 4e-14.
- The join to the full-sampling partners is complete.
- No survey is under-sampled.

**f_pos, L = 100 km, m = 25 d** (the 10-glider row is from Coding 3 and 5):

| `mean3` 95% | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|
| 10 gliders | 0.12 | 0.19 | 0.28 | 0.44 | 0.59 |
| 20 | 0.14 | 0.21 | 0.33 | 0.50 | 0.70 [0.68, 0.72] |
| 30 | 0.14 | 0.22 | 0.36 | 0.55 | 0.73 [0.71, 0.75] |
| 50 | 0.14 | 0.23 | 0.37 | 0.60 | 0.75 [0.73, 0.77] |
| full sampling | 0.18 | 0.29 | 0.47 | 0.72 | 0.84 |

- `eps` 95% at 3 yr: 0.54, 0.65, 0.69, 0.71 for 10, 20, 30, 50 gliders
  (full sampling 0.81).
- `mean3` 99% at 3 yr: 0.30, 0.39, 0.46, 0.48 (full sampling 0.65).
- f_neg ≤ 0.02 everywhere. Coverage at 95% is 0.93–0.97.

**What the runs show.**
1. *More gliders help, but they do not reach full sampling.*
   - No fleet reaches 0.90 within 3 yr.
   - At 95%, `mean3` crosses 0.68 at 3 yr from 20 gliders on, and `eps`
     from 30 on (`qg_glider_more_mindesign.csv`).
   - 50 gliders at 2 yr (0.60) do about as well as 10 gliders at 3 yr
     (0.59).
2. *Diminishing returns.*
   - The scatter of survey values, as a ratio to full sampling and averaged
     over T for `mean3`, is 1.51 (10 gliders), 1.25 (20), 1.18 (30) and
     1.12 (50).
   - The survey-length multiplier (ratio²) is therefore 2.28, 1.55, 1.39
     and 1.26.
   - The excess, multiplier − 1, times n is 12.8, 11.0, 11.6 and 12.8: about
     constant. So the extra variance falls about as 1/n (the number of
     tracks), not as 1/pairs (∝ n²): **multiplier ≈ 1 + 12/n**. `eps` is
     the same: 13.2, 11.3, 12.0, 13.5.
   - The correlation with the full-sampling value of the same survey rises
     from 0.58–0.63 (10 gliders) to 0.81–0.84 (50).
   - Most of the remaining shortfall is no longer glider sampling but the
     intrinsic variability of a 100 km box: full sampling itself is at 0.84
     at 3 yr.
3. *The low bias does not depend on n.*
   - Glider mean over full-sampling mean, `mean3`: 0.92–0.97 for 20 and 30
     gliders, 0.94–0.96 for 50 (10 gliders: 0.91–0.97).
   - S2 is 0.974–0.975 for every n.
   - Fleet size does not change the bias, so it is not survey-to-survey
     noise: it is systematic. It is most likely the random-waypoint
     over-weighting of the box centre (Coding 1, C6), or the interpolation.
     This narrows item 2 of the Coding 4 "what remains" list.

**Figures** (`python figs_glider_more.py all`, 5 s; both looked at):
- **`fig_glider_more_sign.png`**: layout and colours of `fig_glider_sign`,
  rows n = 20, 30, 50, columns 100 d–3 yr, `mean3` and `eps` at 95% and 99%.
  The full-sampling f_pos is printed under each T. Finding: every row
  improves on 10 gliders, but no cell reaches 0.90. The best is 0.75
  (50 gliders, 3 yr, `mean3` 95%), against 0.84 for full sampling.
- **`fig_glider_more_ensemble.png`**: rows n = 20, 30, 50, columns 100 d,
  1 yr, 2 yr, 3 yr, one y axis for all panels, r up to 150 km. Finding:
  the glider median follows the full-sampling median over 15–70 km for
  every n. With more gliders the spread narrows only modestly; beyond 70 km
  it stays wide.

### Coding 7 (2026-12-18, Opus 5.5 on `profx`): 20, 30 and 50 gliders in a 200 km box

**Code and runs.**
- `qg_glider_more.py` (from Coding 6) now takes `--L 200`:
  - `configure`/`out_paths` set the box size and name the outputs
    `qg_glider_more_200km_*`;
  - `euler_s2` supplies the full-sampling S2 at 3 yr, which no saved file
    holds;
  - N2 compares pairs per survey-day.
- `figs_glider_more.py` takes the box size as an argument.
- With L = 100 the outputs are unchanged: the 100 km figures remade with
  the new code are pixel-identical to the Coding 6 ones.
- Level 0 ran as `Analysis/nohup_qg_glider_more_200km.sh`: 15 cells, 674 s,
  10 processes. The analysis log is `Outputs/qg_glider_more_200km.log`.
- Answers 22 and 23 applied: nested fleets, no 10-glider row in the
  figures.

**Checks.** All pass.
- N1: the fleets are nested.
- N2: pairs per survey-day are n(n−1)/90 times the 10-glider runs: exact
  where both exist, within 0.05% at 3 yr against the 2 yr rate.
- K2: 40 125 rows, as expected.
- K3: 0 outcome mismatches.
- N3: an independent recomputation agrees to 2e-14.
- `euler_s2` reproduces the saved full-sampling S2 at 2 yr exactly
  (175 surveys).
- No survey is under-sampled.

**f_pos, L = 200 km, `mean3`, 95%, m = 25 d** (no 10-glider survey was run
at 3 yr in 200 km):

| | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|
| 10 gliders | 0.14 | 0.25 | 0.40 | 0.62 | not run |
| 20 | 0.21 | 0.40 | 0.62 | 0.85 [0.82, 0.87] | **0.98** |
| 30 | 0.25 | 0.47 | 0.75 | **0.94** [0.92, 0.96] | **0.97** |
| 50 | 0.30 | 0.55 | 0.82 | **0.99** [0.98, 0.99] | **1.00** |
| full sampling | 0.52 | 0.84 | 0.97 | 1.00 | 1.00 |

- `eps` at 95% is nearly the same: 0.82, 0.94 and 0.97 at 2 yr; 0.98, 0.97
  and 1.00 at 3 yr.
- `mean3` at 99% reaches 0.90 with 50 gliders at 2 yr (0.90) and with 30 at
  3 yr (0.94). 20 gliders reach 0.88 at 3 yr.
- f_neg ≤ 0.005 for n ≥ 20. Coverage at 95% is 0.94–0.97.

**What the runs show.**
1. *In a 200 km box, more gliders do establish the sign.* Smallest T with
   f_pos ≥ 0.90 for `mean3` at 95% (`qg_glider_more_200km_mindesign.csv`):

   | Gliders | Smallest T |
   |---|---|
   | 20 | 3 yr |
   | 30 | 2 yr |
   | 50 | 2 yr |

   This is the first glider design in the study that reaches 0.90. In the
   100 km box, no fleet of up to 50 gliders does so within 3 yr (Coding 6).
2. *The box size matters more than the fleet.* 50 gliders give 0.75 at 3 yr
   in 100 km, but 0.99 at 2 yr in 200 km. The 100 km box is limited by its
   own variability: full sampling reaches only 0.84 at 3 yr. The 200 km
   box is limited by glider sampling, which more gliders reduce.
3. *Cost of gliders in 200 km.*
   - The scatter ratio to full sampling, averaged over T for `mean3`, is
     2.43, 1.80, 1.56 and 1.39 for 10, 20, 30 and 50 gliders.
   - (Multiplier − 1)·n is 49, 45, 43 and 46: again about constant, so
     **multiplier ≈ 1 + 45/n**, against 1 + 12/n in 100 km.
   - Ten gliders cover a 200 km box more sparsely. Their excess is 4 times
     larger, but the box's own scatter is smaller, so the total still
     favours 200 km.
   - The 10-glider average uses T ≤ 2 yr only. The 3 yr values of the
     larger fleets rest on 4 independent time windows and are higher
     (2.01, 1.69, 1.50).
4. *Bias unchanged.*
   - Glider mean over full-sampling mean for `mean3` is 0.90–0.97.
   - S2 is 0.974–0.978 for every n.
   - These match 100 km, so the low bias is systematic and depends on
     neither n nor L.

**Figures** (`python figs_glider_more.py all 200`; both looked at):
- **`fig_glider_more_200km_sign.png`** (rows n = 20, 30, 50; full-sampling
  f_pos under each T). Finding: the red 0.90 boundary appears. `mean3` and
  `eps` at 95% pass it at 2 yr with 30–50 gliders and at 3 yr with 20.
  `mean3` at 99% passes it with 50 gliders at 2 yr and with 30 at 3 yr.
- **`fig_glider_more_200km_ensemble.png`** (rows n = 20, 30, 50; columns
  100 d, 1 yr, 2 yr, 3 yr; one y axis; r up to 250 km). Finding: the glider
  median follows the full-sampling median and the truth over 15–70 km, and
  the band shrinks visibly with n at 2–3 yr. Beyond about 150 km the
  curves stay noisy.

## Logs

### 2026-12-16 (Document created — context, inventory, first plan and questions)

Model: Claude Fable 5.2. Machine: laptop, `ocean14`. Executed as Planning
prompt 12 of `how_big_long.md`.

**Read.** `how_big_long.md` (Round 4 of Q&A/Non-negativity, the logs of
coding prompts 5 and 6, the deferred Step 5 of the original plan);
`py/qg_observe.py`; `QG/py/glider_analysis.py`, `qg_gliders.py`;
`QG/jl/qg_gliders.jl`; `QG/gliders_in_qg.md`; the track file; the two
existing glider runs in `Analysis/Output/`.

**Code.** New `Analysis/py/qg_glider_inventory.py` (no existing module
changed); log `Analysis/Outputs/qg_glider_inventory.log`. It describes the
track file, samples the model with a numpy interpolator and compares with
the Julia output, counts pairs per 5 km bin for the survey and per 25-day
batch, and applies the batch-means sign test to the two existing surveys.

**Learned.**
- Tracks: 10 gliders, 3-hourly, 100 days, 0.25 m/s, 2160 km of path each,
  inside a 100 km box.
- The numpy sampler matches Julia to 1.2e-15 m/s (positions to 2e-10 m).
- 179 910 pairs per survey (distinct gliders, ≤ 8 h); 145 894 in 15–70 km;
  7 500–16 400 per 5 km bin there; at least 1 800 per bin in the poorest
  25-day batch; largest separation 124 km.
- Sign test on the two surveys: both indeterminate at 95%. `mean3` =
  −9.6 ± 29 and 3.1 ± 10.7 × 10⁻⁶ (m/s)³; ε = −2.2 ± 5.4 and
  0.4 ± 2.0 × 10⁻¹⁰ m² s⁻³.

**Not checked.** The new pair counts against `ProfilerPairs` (the saved json
has 179 854 pairs in its bins from 1 km; mine has 179 910 with no lower
limit: consistent, but not compared bin by bin). No tracks for other box
sizes exist yet. The Eulerian sign tables are not on the laptop, so no
paired comparison was made.

**Next.** JXP answers questions 1–8, then writes Planning prompt 1 here.

### 2026-12-16 (Planning prompt 1 — discussion of answers 1–8, round 2 questions)

Model: Claude Fable 5.2. Machine: laptop. No code written or run, as
instructed.

**Read.** JXP's answers 1–8; `Analysis/Outputs/qg_glider_inventory.log`;
the first rows of `QG/data/100km100day10gliders3h.csv`; `QG/Claude.md`;
`Analysis/at_qg_uL.sh`, `sync_from_profx.sh`; the function list of
`py/qg_howbig_sign.py`.

**Wrote.** "Round 2" in Q&A/Planning: the settled decisions, five points of
discussion, a proposed split into four coding prompts, questions 9–14.

**Learned.**
- The track file looks like a random-waypoint pattern: all gliders start at
  the box centre, fly straight legs, and turn inside the box (glider 1:
  legs of 51 and 67 km). Read from 70 rows only; not tested.
- The fleet makes 1 800 pairs per day whatever the box size, so a larger
  box dilutes the pairs in 15–70 km (rough estimate: 15–20% of pairs in a
  300 km box, against 81% in the 100 km box).

**Not checked.** The random-waypoint reading for the other nine gliders.
The diluted pair counts are hand estimates, not computed; Coding 1 is to
measure them.

**Next.** JXP answers questions 9–14; then the coding prompts are written.

### 2026-12-16 (Planning prompt 2 — the four coding prompts written)

Model: Claude Fable 5.2. Machine: laptop. No analysis code written or run.

**Read.** JXP's answers 9–14; `py/qg_howbig_sign.py` (core functions,
`_rate_row`, `rates`, `min_designs`); `py/qg_box_sf.py` (`make_boxes`,
`index_range`, `read_days`); `py/qg_howbig.py` (`load_level0`);
`py/qg_ensemble.make_windows`; `py/qg_glider_inventory.py`
(`sample_tracks`, `glider_pairs`); `QG/py/glider_analysis.compute_glider_sf`;
the keys of `Output/qg_glider_SF_ts5001_…json`; `py/figs_howbig.py`
(`fig_sign`, `fig_ensemble`).

**Wrote.** Prompts/Coding and execution, prompts 1–4, for Opus 5.5 on
`profx`: (1) engine `qg_glider_sf.py` with six checks, three measurements
and the tracks figure, then a stop; (2) the production run as a `nohup`
job with 10 processes, one restartable file per (L, T); (3)
`qg_glider_howbig.py`: realization table, rates, designs, paired
comparison with the Eulerian table, four checks; (4)
`figs_glider_howbig.py`, five figures. Also Round 3 in Q&A/Planning.

**Choices of mine, flagged in Round 3.** Each survey is its own deployment
from the box centre (my reading of answer 10); a T-day survey flies T − 1
days inside its T snapshots; production uses the model's cell-centre
coordinates, not the Julia sampler's origin.

**Not checked.** That the glider trajectory and SF files and the Eulerian
sign table are present on `profx` (prompt 1 stops if not). The run time and
disk size of prompt 2 (prompt 1 measures them). The json key `config['N']`
was seen to exist but its layout was not inspected.

**Next.** JXP pulls the repository on `profx` and has Opus 5.5 execute
Coding prompt 1.

### 2026-12-17 (Coding prompt 1 — engine, checks C1–C6, measurements M1–M3)

Model: Claude Opus 5.5. Machine: `profx`, `ocean14`.

**Read.** This document; `qg_glider_inventory.py`; `qg_box_sf.py`
(`read_days`, `index_range`, `make_boxes`); `qg_howbig_sign.py` (core
functions, `make_logger`); `qg_howbig.load_level0`, `wilson`;
`QG/py/glider_analysis.py`; `QG/jl/qg_gliders.jl`;
`profiler/profilerpairs.py` (`__init__`, `generate_pairs`, `update`,
`calc_Sn_vs_r`) and `profiler/gliderdata.SprayData.from_QG_glider`. The
coding prompts and logs of `how_big_long.md` were not re-read; the
summary at the top of this document was used instead.

**Code.** New `Analysis/py/qg_glider_sf.py`: `load_model`, `sample`,
`survey_seed`, `make_tracks`, `pair_sums`, `moments`, `survey_tracks`,
`fly_survey`, `survey_stats` (batch statistics, for Coding 3), checks
C1–C6, M1–M3, `fig_tracks`, and `DEPLOY = 'survey'`. New
`Analysis/py/qg_glider_sf_c3diag.py` for the C3 failure. No existing module
was changed.

**Ran.** `python qg_glider_sf.py checks` (8 s) writes
`Outputs/qg_glider_sf_checks.log` and `Figures_new/fig_glider_tracks.png`.
`python qg_glider_sf_c3diag.py` writes `Outputs/qg_glider_sf_c3diag.log`.

**Learned.**
- The numpy sampler and the pair engine reproduce Julia and the inventory
  to round-off.
- C3 fails because the paper's `compute_glider_sf` lets ProfilerPairs
  recompute distances from lat/lon. Its own mask bug hides this. With
  `skip_dist=True`, ProfilerPairs equals the engine (question 15).
- The generator behaves as random waypoints should, and Dan's file looks
  like random waypoints.
- With a fixed fleet, the share of pairs in 15–70 km falls from 81% at
  100 km to 21% at 300 km. All 100 surveys (20 per L) still pass the
  100-pair rule.
- Glider S2 is 10–20% below the Eulerian S2 in the sanity surveys
  (question 16).
- The production run is about 9 CPU-minutes and 2.4 GB (question 17).

**Not checked.**
- The C6 S2 bias beyond one window per L.
- M1 and M2 only at T = 100 d and only for the centre tile.
- The C3 effect on the paper's published glider curves (not recomputed).
- The time per survey with 10 concurrent processes.
- Dan's turning rule beyond the descriptive comparison.

**Next.** JXP reviews Q&A / Results (Coding 1) and answers questions
15–17. Then Coding 2.

### 2026-12-17 (Bug fix? prompt 1 — the separations in `compute_glider_sf`)

Model: Claude Fable 5.2. Machine: laptop, `ocean14`.

**Read.** Question 15 and JXP's answer; Q&A / Results (Coding 1, C3);
`QG/py/glider_analysis.py`; `profiler/gliderdata.py` (`from_QG_glider`),
`profiler/profilerpairs.py` (`__init__`, `calc_dist`, `update`),
`profiler/utils/offsets.py` (`calc_dist_offset`); `py/qg_glider_sf_c3diag.py`.

**Code.** Re-ran `qg_glider_sf_c3diag.py` on the laptop (same numbers as on
`profx`). New `Analysis/py/qg_glider_distcheck.py`, log
`Analysis/Outputs/qg_glider_distcheck.log`. No existing module changed.

**Learned.**
- The "Set distances" block sets an empty array (mask is a scalar `False`)
  and `calc_dist()` then overwrites it; the pipeline uses lat/lon
  distances.
- The round trip encodes lon with cos(lat of the sample) and decodes with
  cos(central lat). N is exact; E is x·cos(lat_c)/cos(lat), a shear of
  0.0062 (0.35°) for the box at x = 450–550 km, as predicted by
  x_c·tan(lat_c)/R. Positions reproduced to 1e-13 km.
- Effect on the paper's curves: S2 changes by under 2%, `duL3_c` by at most
  0.34 (ts5001) and 0.47 (ts6001) of the quoted `err_S3` in any bin with
  at least 100 pairs.

**Wrote.** Q&A/Bug fix?: the evidence, a recommended two-line fix
(`skip_dist=True`, correct row mask), questions 18–20.

**Not checked.** Transverse moments; other box positions (shear predicted,
not run); the drifter encoding (`_M_PER_DEG = 111_000`, no cosine); callers
`qg_observe.py` and `test_glider_analysis.py`.

**Next.** JXP answers 18–20. Coding 2 can proceed independently.

### 2026-12-17 (Bug fix? prompt 2 — fix applied, A and B recomputed, drifters checked)

Model: Claude Fable 5.2. Machine: laptop, `ocean14`.

**Read.** Answers 18–20; `py/qg_observe.py`; `Figures/py/figs_qg_results.py`
(`fig_qg_sampling`); `Figures/py/figs_structure.py`
(`fig_compare_drifters_gliders_eulerian`); `QG/py/structure_function.py`,
`calc_sf.py`, `qg_drifters.py`; `profiler/drifterdata.py`; the figure
captions in `energy_cascade.tex`.

**Changed.** `QG/py/glider_analysis.py`, `compute_glider_sf` only: correct
row selection and `skip_dist=True` (answer 18).

**Code.** New `Analysis/py/qg_glider_distfix.py`; log
`Analysis/Outputs/qg_glider_distfix.log`.

**Ran.** `python qg_glider_distfix.py all`;
`python figs_qg_results.py 2` in `Figures/py/`.

**Results.**
- Glider SF files for start days 5001 and 6001 rewritten; old ones kept as
  `*_predistfix.json`. Fixed pipeline equals the pair engine (counts
  identical, moments to 7.5e-13 and 3.2e-13).
- `fig_qg_sampling.png` remade (old kept as
  `fig_qg_sampling_predistfix.png`). Glider points move by at most 0.34
  and 0.47 of their error bars.
- Drifters: north scaled by 1.00108, east by 0.9979 (A) and 0.9983 (B), no
  shear; r off by −0.2% to +0.1%, direction by up to 0.09°; `duL3_c`
  changes by at most 0.09 and 0.31 of the quoted error at r ≤ 55 km.
  Nothing changed for the drifters (question 21).

**Not checked.** The transverse moments; `test_glider_analysis.py`; check
C3 of `qg_glider_sf.py checks` rerun in full; the Overleaf copy of the
figure (not updated); `profx` (still has the old code and files).

**Next.** JXP copies `fig_qg_sampling.png` to the Overleaf, updates `profx`
and answers question 21. Coding 2 is unaffected.

### 2026-12-17 (Drifter fix applied, figure remade — JXP's answer 21, given in chat)

Model: Claude Fable 5.2. Machine: laptop, `ocean14`.

**Changed.** `QG/py/structure_function.py`, `run_profiler_approach`:
distances from the model's x, y and `skip_dist=True`.

**Code.** `Analysis/py/qg_glider_distfix.py`: new mode `drifters_fix`.

**Ran.** `python qg_glider_distfix.py drifters_fix`;
`python figs_qg_results.py 2` in `Figures/py/`.

**Results.** Both drifter SF files rewritten (old kept as
`*_predistfix.json`); `duL3_c` changes by at most 0.09 and 0.31 of the
quoted error at r ≤ 55 km. `fig_qg_sampling.png` now has the glider and the
drifter fix; no visible change in the drifter points.

**Not checked.** `compare_approaches` and `calc_sf.py`, which also call
`run_profiler_approach`; an independent pair count for the drifters;
`profx`; the Overleaf copy of the figure.

**Note.** The Round 2 section and the previous log entry were found missing
from this file (it had been saved over) and were written back in this
step.

### 2026-12-17 (Coding prompt 2 — production driver, pretest, batch launched)

Model: Claude Opus 5.5. Machine: `profx`, `ocean14`.

**Read first.** JXP's answers 15–17: (15a) C3 is accepted on the
`skip_dist=True` comparison; (16) include S2 in the paired comparison of
Coding 3; (17) keep the `nohup` launch. Also read the Bug fix? section and
its three log entries. The fixed `compute_glider_sf` and
`run_profiler_approach`, and the `*_predistfix.json` files, are present on
`profx`. None of this touches the engine.

**Code.** `qg_glider_sf.py` extended with the production driver
(`EXPECTED`, `work_list`, `out_file`, `_tile_worker`, `write_cell`, `run`,
`compare_dirs`, `pretest`, `main`; argparse modes `checks`, `run`,
`pretest`). The parallelism is a fork pool over tiles: the model is held
in the parent as `_MODEL`, and each job flies all windows of one tile.
The functions of Coding 1 were not changed. New
`Analysis/nohup_qg_glider_sf.sh`.

**Ran.** `python qg_glider_sf.py pretest`: identical output with 1 and 10
processes, and the time per survey as in prompt 1. Then
`./nohup_qg_glider_sf.sh`, pid 879763, log
`Outputs/qg_glider_sf_run.log`. Two of the 20 cells had finished at the
45 s check, with no error.

**Not checked.**
- The completion of the job (not waited for, as instructed).
- The attributes of the files, read back by a netCDF tool. `ncdump` is not
  installed on `profx`; they were written through xarray.
- The scratch directories `GliderSF/pretest_np{1,10}/` are left in place
  (16 MB) and can be deleted.

**Next.** When the log shows 20 `done` lines and `run finished`, run
Coding 3.

### 2026-12-17 (Coding prompt 3 — measurements, the sign test, comparison with full sampling)

Model: Claude Opus 5.5. Machine: `profx`, `ocean14`.

**Read first.** No new answers or edits since Coding 2. Precondition
verified: 20 Level-0 files, 20 `done` lines, `run finished in 153.4 s`, no
errors.

**Read.** `qg_howbig_sign.py` (`integrated_stats`, `batch_splits`,
`survey_and_batches`, `sign_outcome`, `_rate_row`, `rates`, `min_designs`,
`batch_correlation_L`, `check_loop`); `qg_howbig.load_level0`, `wilson`,
`load_curves`; `qg_glider_inventory` (`sample_tracks`, `glider_pairs`,
`binned_moments`); `qg_ensemble` (`fit_eflux`, `centered_s3`,
`make_windows`); the Eulerian sign, rates and batchcorr tables.

**Code.** New `Analysis/py/qg_glider_howbig.py`: Level-0 reader, pooled
survey and batch statistics, realization table and curve files, Eulerian
S2 and batch values for the same surveys, rates with `f_under` and `N_ok`,
designs (`min_designs`, gliders and full sampling on the same T grid),
paired comparison (with S2, answer 16), batch-length check, batch-number
means, signal/scatter extrapolation, checks K1–K4, report. No existing
module changed.

**Ran.** `python qg_glider_howbig.py all` (40 s; run twice, the second time
after adding the extrapolation; identical tables). Log
`Outputs/qg_glider_howbig.log`.

**Learned.**
- K1–K4 pass to round-off. The glider and Eulerian tables measure the same
  thing.
- No box of 100–300 km reaches `f_pos` ≥ 0.68 within 2 yr with ten
  gliders. The best is 200 km at 2 yr: 0.62 (`mean3`, 95%).
- Glider scatter is 1.5× (100 km) to 5× (300 km) the full-sampling scatter,
  nearly independent of L at fixed T. There is a broad optimum at
  150–200 km.
- Spurious negatives ≤ 0.02 at 95%; coverage near nominal; under-sampling
  negligible at m = 25 d.
- Gliders are biased low: `mean3` and `eps` by 5–10%, S2 by 2.5%.
- Batch values are closer to independent than with full sampling. There is
  no deployment signature in batch 1.

**Not checked.**
- The cause of the low glider bias (the interpolation smoothing is a guess).
- Spatial correlation between tiles of the same window in the standard
  errors of the paired ratios (treated as independent).
- The extrapolated survey lengths (3.6 yr at 200 km for `mean3`) beyond the
  power-law fit.
- `eps` batch-correlation rows: they are in the csv but were only skimmed.
- The curve files were written but not read back (Coding 4 will use them).

**Next.** Coding 4 (figures), when JXP asks.

### 2026-12-17 (Coding prompt 4 — figures; the series is complete)

Model: Claude Opus 5.5. Machine: `profx`, `ocean14`.

**Read first.** No new answers or edits since Coding 3.

**Code.** New `Analysis/py/figs_glider_howbig.py`. It reuses
`figs_howbig` (`cell_boundary`, `savefig`, `T_LABELS`, `STAT_LABEL`, `LEAD`,
`PASS_CMAP`, `PASS_NORM`, `SEED`) and has local `lt_grid`, `pivot_LT` and
`l_color` for the 5 × 4 grid and the 100–300 km colour scale. No existing
module changed.

**Ran.** `python figs_glider_howbig.py all`. I looked at every figure and
fixed two that were hard to read:
- In the ensemble, the y-range is now set by the band at
  r ≤ min(150 km, 0.75 L), so the noisy tail near r = L no longer squashes
  15–70 km.
- In `vs_full`, the legend is moved below the axes, off the full-sampling
  curves.

**Not checked.** The figures were not compared pixel by pixel with the
Eulerian ones; the layout was matched by eye. The prompt-1 tracks figure
was overwritten by this module's version, which has the same content but
was not diffed.

**What remains before the result can go into the paper.**
1. JXP reviews the Coding 3 results and these figures, and decides how the
   paper states the glider result. For example: "ten gliders in a box of
   100–300 km do not establish the sign within 2 yr; 200 km is best, at
   0.62". Also whether to quote the extrapolated ~3.6 yr, which is not
   measured.
2. The 5–10% low bias in `mean3` and `eps` (2.5% in S2) is unexplained. A
   short test would settle whether the interpolation is the cause: sample
   the Eulerian grid points as "gliders" with no interpolation, or compare
   S2 at snapshot times only. If the bias is real, say so in the text.
3. Optionally, extend the run to T = 3 and 5 yr. Level 0 takes 2.5 min and
   the analysis 40 s. This would measure, rather than extrapolate, the
   survey length needed at 150–250 km. It needs JXP's approval because it
   changes the fixed design (answers 1–14).
4. Decide whether the standard errors of the paired ratios need to allow
   for correlation between tiles of the same window.
5. Copy the chosen figures to the Overleaf, write the caption and the
   text, and sync `Analysis/Outputs/` and `Figures_new/` from `profx`. The
   Level-0 and curve files (2.4 GB) stay on `profx`.
6. Delete the scratch directories `$OS_DATA/QG/GliderSF/pretest_np{1,10}/`
   (16 MB).

### 2026-12-17 (Coding prompt 5 — 10 gliders for 3 and 5 yr in a 100 km box)

Model: Claude Opus 5.5. Machine: `profx`, `ocean14`.

**Read first.** Prompt 5 is new. No other answers or edits since Coding 4.
This prompt carries out item 3 of the Coding 4 "what remains" list, for
L = 100 km only.

**Code.**
- New `Analysis/py/qg_glider_long.py`:
  - `work_list_long`, `run_long`, `check_level0_long`,
    `euler_extras_long`, `check_k2_long`, `combined_rates`,
    `designs_long`, `snr_long`, `report_long`, `analyze`.
  - It reuses the prompt-2/3 functions unchanged.
  - Two of them read a module constant tied to the old design, and those
    constants are swapped only for the duration of a call:
    - `qg_glider_sf.work_list` → `work_list_long` (it asserted the
      prompt-2 counts and T ≤ 730 d);
    - `qg_glider_howbig.EULER_S2_FILE` → `qg_glider_long_euler_s2.parquet`,
      so the prompt-3 file is not overwritten.
  - `qg_glider_sf.py` and `qg_glider_howbig.py` are not edited.
- **Edited** `figs_glider_howbig.py`, the prompt-4 module. The prompt asks
  for the runs to be added to the figures, and that module makes them.
  - The T axis is now `T_GRID` = 100 d … 5 yr.
  - `read_table` appends the prompt-5 rows; `t_colors` sets the T colours.
  - The ensemble has a 5 yr column; cells not run are marked.
  - `lt_grid` now fixes the axis limits to the grid. Without that, the
    boundary lines widened the axes and the new grey "not run" background
    showed as a strip.
  - A copy of the prompt-4 version was kept in the session scratchpad, not
    in the repository.

**Ran.**
- `python qg_glider_long.py run --nproc 10`: 600 surveys, 36 s, model
  days 2820–7199 (4.6 GB). It wrote `qg_glider_sf_L100km_T{1095,1825}d.nc`
  (209 and 174 MB) to `$OS_DATA/QG/GliderSF/`.
- `python qg_glider_long.py analyze`: 29 s.
- `python figs_glider_howbig.py all`: I looked at every figure and fixed
  the grey strip described above.
- The Level-0 file attribute `code_version` names `qg_glider_sf.py`,
  because its writer was reused. The driver was `qg_glider_long.py`.

**Learned.** See Coding 5 in Q&A / Results.
- Ten gliders in a 100 km box reach f_pos = 0.59 (3 yr) and 0.70 (5 yr)
  for `mean3` at 95%. Full sampling gives 0.84 and 0.96.
- The cost factor stays about 2.2 in T.
- The prompt-3 extrapolation is confirmed: the measured signal-to-scatter
  ratio at 5 yr is 1.94, against 1.97 predicted. Reaching 0.90 would take
  about 11 yr (extrapolated).

**Not checked.**
- Survey-to-survey scatter at 3 and 5 yr comes from only 4 and 2
  independent time windows, so the scatter ratios there are uncertain. No
  standard error that allows for this was computed (item 4 of the Coding 4
  list).
- 150–300 km boxes were not run at 3 and 5 yr. Their extrapolated T*
  (prompt 3) are still not measured.
- The nproc-independence pretest was not repeated, because the engine is
  unchanged. K1 checks one survey at each new T.

### 2026-12-18 (Coding prompt 6 — 20, 30 and 50 gliders in a 100 km box)

Model: Claude Opus 5.5. Machine: `profx`, `ocean14`.

**Read first.** Prompt 6 is new. No answers to earlier questions since
prompt 5.

**Design choice.** The fleets are nested: the same survey seed as
10 gliders, so the first 10 gliders are the 10-glider fleet. This is
recorded as question 22 in Q&A/More gliders, with its default. Question 23
is about leaving the 10-glider row out of the figures.

**Code.**
- New `qg_glider_more.py`. It flies its surveys with the `qg_glider_sf`
  functions (`make_tracks(n_gliders=n)`, `sample`, `pair_sums`,
  `write_cell`) and analyses them with the `qg_glider_howbig` functions
  (`cell_table`, `rates`, `join_eulerian`, `paired`, `check_k3`).
  - `write_cell` writes `n_gliders = 10` into the file attributes, so
    `fix_attrs` corrects `n_gliders` and `seed_rule` in place and adds
    `driver`.
- New `figs_glider_more.py`.
- New launcher `Analysis/nohup_qg_glider_more.sh`.
- No existing module was edited.

**Ran.**
- Timing test of one survey per n (scratch script). A 100-day survey took
  0.014, 0.037, 0.085 and 0.24 s for 10, 20, 30 and 50 gliders.
- Launched the `nohup` job at 15:18 (pid 900565). It finished at 16:00,
  2530 s; the model was read once (5.6 GB). The 50-glider cells took
  5–6 min each.
- `python qg_glider_more.py analyze`, run twice. The second run added the
  (multiplier − 1)·n line to the report; all other numbers are identical.
- `python figs_glider_more.py all`. Looked at both figures and fixed the
  sign legend, which implied a 0.90 boundary that no cell reaches.

**Learned.** See Coding 6 in Q&A / Results:
- more gliders raise f_pos at 3 yr from 0.59 to 0.70–0.75 but never to
  0.90;
- the survey-length multiplier is about 1 + 12/n;
- the low bias does not depend on n, so it is systematic.

**Not checked.**
- More gliders were not run in other box sizes or at 5 yr.
- No independent-seed fleets were run (question 22).
- The extrapolated T for 0.90 with 50 gliders was not computed.
- Standard errors still treat the tiles of a window as independent.

### 2026-12-18 (Coding prompt 7 — 20, 30 and 50 gliders in a 200 km box)

Model: Claude Opus 5.5. Machine: `profx`, `ocean14`.

**Read first.** Prompt 7 is new. JXP answered 22 (keep the nested fleets)
and 23 (keep the 10-glider row out). There are no new questions.

**Code.** Both prompt-6 modules were edited to take the box size; their
defaults keep the prompt-6 behaviour. Copies of the prompt-6 versions are
in the session scratchpad, not in the repository.
- `qg_glider_more.py`:
  - `EXPECTED_BY_L`, `out_paths` and `configure`; the CLI takes `--L`.
  - New `euler_s2` (full-sampling S2 for (L, T) not in the saved files).
  - `check_n2` now compares per survey-day and falls back to the longest
    10-glider T.
  - Log headings show the box size.
- `figs_glider_more.py`: `fig_name`, and `L` arguments for `fig_sign`,
  `fig_ensemble` and `main`.
- New launcher `Analysis/nohup_qg_glider_more_200km.sh`.

**Ran.**
- `nohup_qg_glider_more_200km.sh` (pid 909319): 674 s.
- `python qg_glider_more.py analyze --L 200`, run twice. The second run
  only fixed the "L = 100 km" labels in the log headings; the numbers are
  identical.
- `python figs_glider_more.py all 100`: pixel-identical to Coding 6
  (regression check).
- `python figs_glider_more.py all 200`: both figures looked at; no changes
  needed.

**Learned.** See Coding 7 in Q&A / Results:
- In 200 km, 30–50 gliders reach f_pos ≥ 0.90 in 2 yr, and 20 gliders in
  3 yr.
- The multiplier is about 1 + 45/n.
- The bias is the same as in 100 km.

**Not checked.**
- No 10-glider 3 yr survey was run in 200 km.
- 150 km and 250–300 km boxes were not run with more gliders, so the best
  box size for a given fleet is not measured.
- The 2 yr and 3 yr cells rest on 7 and 4 independent time windows. The
  Wilson intervals treat the 175 and 100 surveys as independent, so they
  are too narrow (item 4 of the Coding 4 list).

### 2026-12-25 (Drifter doc prompt 1 — `qg_drifters.md` created)

Model: Claude Fable 5.2. Machine: laptop, `ocean14`.

**Read.** This document; the drifter documents and code in `Analysis/QG/`;
`profiler/drifterdata.py`; `py/qg_observe.py`; the two drifter runs in
`Analysis/Output/`; the drifter passages of `energy_cascade.tex`.

**Wrote.** `claude_prompts/qg_drifters.md`: goals, context (the model and
the sign test, the Eulerian and glider results, the reusable glider
machinery, the drifter analysis so far), a `Prompts/Prep` section with no
prompts yet, twelve questions in `Q&A/Prep`, and its own log.

**Code.** New `Analysis/py/qg_drifter_inventory.py`; log
`Analysis/Outputs/qg_drifter_inventory.log`. No existing module changed.

**Learned.** See Q&A/Prep of `qg_drifters.md`. In short: the 121 drifters
spend about a quarter of their drifter-days inside the 100 km seeding box;
23–24% of their pairs fall in 15–70 km, half of those in the first 25
days; both existing surveys are indeterminate in the sign test, with
standard errors 2 to 5 times smaller than ten gliders; a numpy advector
matches Julia to 0.09 km (median) after one day, not to round-off.

**Not checked.** Anything beyond the two 100-day runs. The Eulerian truth
for the same windows (tables are on `profx`).

**Next.** JXP answers the questions in `qg_drifters.md`.
