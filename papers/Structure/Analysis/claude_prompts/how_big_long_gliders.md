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

## Q&A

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
