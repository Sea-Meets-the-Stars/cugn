# How big/long is enough, with drifters?

## Goals

We wish to examine what drifter deployment (how many drifters, seeded over
how large a box, followed for how long) is required to establish the sign of
the energy cascade in the QG model.

This is the drifter counterpart of `how_big_long_gliders.md` (ten or more
gliders in a box) and of `how_big_long.md` (the "Eulerian" analysis, where
every grid point of a box was sampled). The experiments are designed in this
document, through the Prep prompts and Q&A/Prep, before any production code
is written.

## Context

This is your primary context:

- This Repository, especially the code in the papers/Structure/Analysis/py
  and papers/Structure/Analysis/QG folders.
- The paper's Overleaf: `Projects/Overleaf/Energy_Cascade`
- `how_big_long_gliders.md` in this folder: the glider analysis that this
  one follows. Its Coding prompts, Q&A / Results and Logs hold the engine,
  the checks and the results summarized below.
- `how_big_long.md` in this folder: the Eulerian analysis and the design of
  the sign test (Q&A/Non-negativity, Rounds 1–4).
- The drifter documents in `Analysis/QG/`: `Claude.md`, `drift_in_qg.md`,
  `small_box_drifters.md`, `structure_function.md`.

### The model, the quantity and the sign test (from `how_big_long.md`)

**Model.** `$OS_DATA/QG/QGModelOutput20years.nc`: two-layer QG (pyqg), 7200
daily snapshots, 256 × 256 grid, doubly periodic, 1000 km on a side
(dx = 3.90625 km). Upper layer only. Analysis record: time indices
1825–7199 (5375 days, 14.7 yr after spin-up). The deformation wavelength is
about 92 km. Grid point k sits at (k + 0.5) dx in the model's own x, y.

**Quantity.** The corrected third moment of the longitudinal velocity
increment, `duL3_c` = S3 − 3 S1 S2 + 2 S1³ (`qg_ensemble.centered_s3`). It
is positive for an inverse cascade. The truth (whole domain, whole record)
peaks at 93 km with 2.56e-5 (m/s)³ and is positive at every r below 228 km.

**The sign test** (JXP's decisions, unchanged for gliders).

- Target: the sign of the cascade over 15–70 km.
- Statistics: `mean3`, the plain mean of `duL3_c` over the eleven 5 km bins
  with 15 ≤ r ≤ 70 km (leads in the paper), and `eps`, the fit of
  `duL3_c` = (3/2) ε r over the same bins.
- Error: batch means, K = floor(T/25 d) consecutive batches; standard error
  = standard deviation of the K batch values / √K.
- Decision: one-sided Student-t limits with K − 1 degrees of freedom, at 95%
  and 99%: *positive established*, *negative reported* or *indeterminate*.
- A design is sufficient if at least `P_min` = 0.90 of surveys establish the
  sign.
- Code: `Analysis/py/qg_howbig_sign.py` (`integrated_stats`, `batch_splits`,
  `sign_outcome`, `M_DEFAULT`, `LEVELS`).

**Eulerian engine and tables.** `Analysis/py/qg_box_sf.py` (moments per box
and day in 5 km bins to 250 km), `qg_howbig.py`, `qg_howbig_sign.py`. Boxes
are non-overlapping square tiles; surveys are non-overlapping windows
counted back from day 7199. The table
`Analysis/Outputs/qg_howbig_sign_realizations.parquet` holds one row per
(tile, window, batch length); the glider surveys were paired with it.

### Results so far: full sampling and gliders

Fraction of surveys that establish the positive sign (`mean3`, one-sided
95%, 25-day batches). "Full" is every grid point of the box.

| Design | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|
| Full, 100 km | 0.18 | 0.29 | 0.47 | 0.72 | 0.84 |
| Full, 200 km | 0.52 | 0.84 | 0.97 | 1.00 | 1.00 |
| Full, 300 km | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 |
| 10 gliders, 100 km | 0.12 | 0.19 | 0.28 | 0.44 | 0.59 |
| 10 gliders, 200 km | 0.14 | 0.25 | 0.40 | 0.62 | not run |
| 10 gliders, 300 km | 0.13 | 0.18 | 0.28 | 0.51 | not run |
| 50 gliders, 100 km | 0.14 | 0.23 | 0.37 | 0.60 | 0.75 |
| 30 gliders, 200 km | 0.25 | 0.47 | 0.75 | 0.94 | 0.97 |
| 50 gliders, 200 km | 0.30 | 0.55 | 0.82 | 0.99 | 1.00 |

What the glider analysis taught us:

- With full sampling the noise is set by how few independent eddies a box
  holds; a larger box is always better.
- With a fixed fleet a larger box also dilutes the pairs in 15–70 km (81%
  of pairs at 100 km, 21% at 300 km), so there is a best box size near
  150–200 km.
- The extra variance from glider sampling falls as 1/n (number of gliders),
  not as 1/pairs: the survey-length multiplier is about 1 + 12/n in a
  100 km box and 1 + 45/n in a 200 km box.
- Spurious negatives stay rare (≤ 0.02) and the batch-means error keeps its
  nominal coverage.
- Gliders are biased low by 5–10% in `mean3` and 2.5% in S2; the cause is
  not identified.

### Glider machinery that can be reused

- `Analysis/py/qg_glider_sf.py`: `load_model` (the record in memory,
  5.6 GB as float64), `sample` (bilinear in space, linear in time, periodic;
  `origin='model'`), `pair_sums` (per day and bin: pair count and sums of
  duL, duL², duL³), `moments`, the restartable (L, T) driver with a fork
  pool, and the Level-0 file layout
  (`$OS_DATA/QG/GliderSF/qg_glider_sf_L{L}km_T{T}d.nc`).
- `Analysis/py/qg_glider_howbig.py`: realization table, rates with
  `f_under`, smallest sufficient design, paired comparison with the
  Eulerian table, batch-length checks.
- `Analysis/py/qg_glider_more.py`, `figs_glider_howbig.py`,
  `figs_glider_more.py`: more platforms; the sign, ensemble and comparison
  figures.
- Fixed glider design, for reference: tiles and windows of the Eulerian
  table; pairs of distinct gliders at most 8 h apart; 5 km bins from 0 to
  250 km; a survey with any 15–70 km bin under 100 pairs in any batch is
  *under-sampled* and counts as indeterminate; each survey has its own seed,
  `SeedSequence([2026, L, box, T, iwin])`.
- Production ran on `profx` (Opus 5.5, `ocean14`, `nohup`, 10 processes).

### The drifter analysis so far

**Advection.** Julia, `Analysis/QG/jl/qg_drifters.jl` (`run_drifters`), with
Drifters.jl and MeshArrays.jl; called from `QG/py/qg_drifters.py` and
`QG/py/small_box_drifters.py` (`run_small_box`). It reads one snapshot per
day from the NetCDF file, advects for one day between two snapshots
(velocity linear in time), wraps the positions into the periodic domain and
records them once a day. Julia is not installed on the laptop.

**Seeding.** A regular grid: `box_size_km` / `drifter_spacing_km` + 1 per
side. The paper uses 11 × 11 = 121 drifters at 10 km spacing on a 100 km
box.

**Velocities.** Not sampled from the model. `DrifterData.from_QG_trajectory`
(in `profiler/drifterdata.py`) takes the centred difference of the daily
positions (one-sided at the two ends), with no periodic wrap.

**Structure functions.** `QG/py/structure_function.run_profiler_approach`,
called by `QG/py/calc_sf.calc_drifter_sf`: `ProfilerPairs` on pairs of
distinct drifters at the same daily time, 20 logarithmic bins from 1 to
400 km. Since the fix of 2026-12-17 it uses the model's x, y directly
(`skip_dist=True`); see "Bug fix?" in `how_big_long_gliders.md`. Plain
separations: the periodic domain is ignored. A second, older route
(`QG/py/analysis.py`) uses minimum-image separations.

**Existing runs.** Two, made by `py/qg_observe.run_one`: 121 drifters
seeded on the 100 km box at (450–550, 450–550) km, 100 days, start days
5001 and 6001 (1-based). Files: `Analysis/Output/qg_drifter_traj_ts*_…csv`
(+ `.meta.json`) and `qg_drifter_SF_ts*_…json`. These are the paper's
realizations A and B.

**In the paper** (`energy_cascade.tex`, Figures `fig:qg_tracks` and
`fig:qg_sampling`): 121 drifters seeded on the box "disperse across much of
the domain over the 100 days" and give "only sparse, drifting coverage of
any fixed region". In realization A they "return essentially zero" where
the in-box signal is strongly positive; in B they track a weaker signal.
The text concludes that raising the platform count from ten to 121 does not
resolve the ambiguity. This rests on two surveys.

**Seen in passing, not changed.** In `qg_observe.run_one` the drifter box
uses `qg_xt['x']` for `box_center_y`. Harmless for A and B (x = y = 450).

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

### Prep

0. (Done as Drifter-doc prompt 1 of `how_big_long_gliders.md`.) Generate
this document: context, an inventory of the existing drifter runs, and an
initial round of questions in Q&A/Prep.

1. Read my answers to your first round of questions in Q&A/Prep.  
Continue the conversation before writing any prompts.
Use Fable. Log your work.

### Execution

## Q&A

### Prep

*Claude Fable 5.2 (2026-12-25), on the laptop. Code:
`Analysis/py/qg_drifter_inventory.py`; log
`Analysis/Outputs/qg_drifter_inventory.log`. It reads the two existing
runs (A: start day 5001; B: start day 6001) and the model file. No existing
module was changed. Answer below each question with `>A.`.*

#### What I found in the two existing runs

1. **The drifters leave the box within weeks.**

   | Day | 0 | 5 | 10 | 25 | 50 | 100 |
   |---|---|---|---|---|---|---|
   | Drifters in the seeding box, A / B (of 121) | 121 / 121 | 84 / 84 | 67 / 73 | 59 / 51 | 6 / 17 | 5 / 18 |
   | rms distance from the box centre, A / B (km) | 45 / 45 | 50 / 52 | 59 / 69 | 84 / 100 | 136 / 144 | 220 / 200 |

   - Over the 100 days, only 25% (A) and 28% (B) of the drifter-days are
     inside the seeding box.
   - By day 100 the cloud spans 600–650 km of the 1000 km domain. No
     drifter has yet crossed the periodic boundary.
   - So a drifter survey does not measure a box. After a few weeks it
     measures a growing region around it.

2. **The useful pairs are front-loaded.** With 121 drifters there are
   7260 pairs at each time, 733 260 per survey.

   | Day | 0 | 5 | 10 | 25 | 50 | 100 |
   |---|---|---|---|---|---|---|
   | Pairs in 15–70 km, A / B | 4238 / 4238 | 4068 / 4102 | 3420 / 3318 | 2601 / 2284 | 1085 / 1109 | 627 / 679 |
   | Median separation, A / B (km) | 57 / 57 | 61 / 59 | 69 / 70 | 89 / 97 | 159 / 151 | 234 / 216 |

   - 24% (A) and 23% (B) of all pairs fall in 15–70 km: 172 000 and
     165 000 per survey. Ten gliders gave 146 000.
   - The four 25-day batches hold 83, 48, 24 and 18 thousand of them in A
     (82, 42, 22, 20 in B). The first batch has nearly half.
   - 19% of the pairs lie beyond 250 km, the last bin of the engine.
   - Every 5 km bin in 15–70 km has at least 1060 pairs in its poorest
     batch, so the 100-pair rule is passed easily at 100 days.
   - A rough hand estimate for much longer surveys: once 121 drifters are
     spread evenly over the whole domain, about 107 pairs per day fall in
     15–70 km and about 4 per day in the 15–20 km bin. That is about 100
     per 25-day batch, right at the 100-pair rule.

3. **Sign-test preview on the two surveys** (25-day batches, K = 4,
   one-sided 95%). Both are indeterminate, as were the two glider surveys.

   | Survey | `mean3` (10⁻⁶ (m/s)³) | Batch values | se | Outcome |
   |---|---|---|---|---|
   | A, 121 drifters | −4.2 | 4.8, 0.9, −21.4, −9.9 | 5.9 | indeterminate |
   | B, 121 drifters | 10.2 | 12.1, 9.1, 22.9, −5.4 | 5.8 | indeterminate |
   | A, 10 gliders | −9.6 | −1.3, −111, 23, −43 | 29 | indeterminate |
   | B, 10 gliders | 3.1 | 10.6, 9.0, 17.1, −29.8 | 10.7 | indeterminate |

   - ε for the drifters is −0.8 ± 1.0 (A) and 1.7 ± 1.0 (B) × 10⁻¹⁰
     m² s⁻³, against a true value near 2 × 10⁻¹⁰.
   - The drifter standard error is 2 to 5 times smaller than the glider
     one. B misses "positive at 95%" narrowly (lower limit −3.6 × 10⁻⁶).
   - Two surveys cannot give a rate. They show the machinery runs and that
     121 drifters are not obviously worse than ten gliders, which is how
     the paper's sentence could be read.
   - The survey value pools all pairs, so it is weighted towards the first
     weeks. The batch values are not: each batch counts once.

4. **The finite-difference velocity is close to the model velocity.**
   - rms speed along the tracks: 0.073 m/s by both methods.
   - rms difference between the centred difference of daily positions and
     the model velocity at the drifter position: 0.0026 m/s (3.5%).
   - The sign-test numbers change by about 10% of a standard error or less when the
     model velocity replaces the finite difference.
   - This comparison also fixes the coordinates: the drifter x, y are the
     model's own (grid point k at (k + 0.5) dx). With the other convention,
     the one of the Julia *glider* sampler, the rms difference is 0.0094 m/s.

5. **A numpy advector is close to Julia but not identical.** I advected
   each Julia position for one day with RK4 (24 steps, bilinear in space,
   linear in time) and compared with Julia's next position.
   - Error after one day: median 0.09 km, 95th percentile 0.43–0.46 km,
     largest 1.7–2.0 km. The median daily displacement is 4.9–5.0 km.
   - For the gliders the numpy sampler matched Julia to round-off. Here it
     does not: Drifters.jl interpolates the velocity on a staggered grid,
     which is a different scheme.
   - Trajectories in this flow are chaotic, so two advectors that differ
     by 2% per day will not give the same tracks after a few weeks. They
     should give the same statistics. That has to be shown, not assumed
     (question 6).

**Not checked.**
- The pair counts and moments against the saved `qg_drifter_SF_*.json`
  (logarithmic bins); the inventory uses its own pair loop in 5 km bins.
- The Eulerian truth of the same box and windows in 15–70 km. The Eulerian
  tables are on `profx`, not on the laptop.
- Anything beyond 100 days or beyond the one box. The estimate of 107
  pairs per day is by hand.
- The numpy advector over more than one day.

#### Questions for JXP

1. **The question to answer.** My reading: "What drifter deployment
   establishes the sign of the cascade, by the same sign test, and how does
   it compare with gliders and with full sampling?" Default: keep the sign
   test exactly as for gliders (`mean3` leading, `eps` beside it, 15–70 km,
   25-day batches, one-sided 95% and 99%, `P_min` = 0.90). Agreed?

>A. Agreed

2. **What does "a box of size L" mean for drifters?** They do not stay in
   it. Options:
   - (a) L is only the seeding box. All pairs count, wherever the drifters
     go (as in the paper). The survey then samples a region that grows
     with time. My suggestion for the main result, since it is what a real
     deployment gives.
   - (b) Only pairs with both drifters inside the box count. This is the
     same water as the Eulerian tile, but only a quarter of the
     drifter-days qualify in a 100 km box over 100 days.
   - (c) Both: (a) as the result and (b) as a diagnostic.

>A.  We will go with (a), but we will not seed a region larger than 100km.  We wish to be realistic to what a deployment with one (or two) ships can do.  Even 100km is a stretch.

3. **How many drifters, and seeded how?** The paper uses a regular grid at
   10 km spacing. At that spacing a 300 km box needs 961 drifters.
   Options:
   - (a) Fix the number and let the spacing grow with L.
   - (b) Fix the spacing and let the number grow with L.
   - (c) Seed in close groups (pairs or triplets a few km apart), as real
     dispersion experiments do.

   And which numbers? Default: (a), a regular grid, with n = 9 or 16
   (comparable to ten gliders), 49, 121 and 441. A real experiment that you
   have in mind would be a better guide than my list.

>A. Let us seed with grids of 10km, 50km and 100km.  Let us use 30, 50, 100, and 200 drifters

4. **Which seeding-box sizes and survey lengths?** Default: L = 100, 200,
   300 km and T = 100 d, 182 d, 1 yr, 2 yr, on the tiles and windows of the
   Eulerian table, so that each drifter survey has a fully sampled partner
   and a glider partner. Under option 2(a) the partner is only the starting
   region, so the pairing is weaker than it was for gliders.

>A. See Item 3 for seeding-box sizes.  Let us use 100 d, 182 d, 1 yr, 2 yr, and 3 yr.

5. **One release, or re-seeding?** After 100 days the pairs in 15–70 km
   per day have fallen by a factor of 6 to 7. In a 1 or 2 yr survey with a
   single release, most of the time is spent with the drifters spread over
   the periodic domain, which no ocean deployment resembles. Options:
   - (a) A single release, followed for T.
   - (b) Re-seed the same pattern every D days (D = 25, 50 or 100 d?), and
     follow each release for a fixed lifetime. My suggestion, with the
     lifetime and D to be set by you.
   - (c) Short surveys only (T ≤ 182 d) with a single release.

>A. (a)

6. **Julia or a numpy advector?** Thousands of surveys through the Julia
   script, which reads the NetCDF file one day at a time, would be slow;
   the model in memory with a vectorized RK4 would take minutes. Default:
   write the numpy advector, and accept it if it reproduces Julia's runs A
   and B *statistically* (dispersion against time, pair counts per bin and
   batch, S2 and `duL3_c` within the scatter of nearby seeds), since
   track-by-track agreement is not possible. Is that enough for you, or do
   you want Julia kept for production? Is Julia still working on `profx`?

>A. Let us try to keep Julia unless it will require many days to run.  I do not recall if it is still working on `profx`; let us find out.

7. **Which velocity?** Options:
   - (a) The model velocity at the drifter position and time, with no
     noise, as for the gliders. My suggestion.
   - (b) The finite difference of recorded positions, as in the paper and
     as a real drifter gives.

   The two differ by 3.5% rms with daily positions and give the same sign
   test in A and B. Related: positions once a day (as now), or more often?
   More samples add pairs, but those pairs are strongly correlated.
   Default: daily, same-time pairs only.

>A. daily, same-time pairs only and use (a) for the velocity.

8. **Periodic domain.** In long surveys drifters will cross the boundary.
   Default: keep unwrapped positions and use plain separations, as the
   paper's pipeline does, and drop pairs beyond 250 km. The alternative is
   the shortest periodic separation, which brings in pairs that have
   wrapped around the domain. With re-seeding and a finite lifetime
   (question 5b) the question mostly disappears.

>A. Go with the Default

9. **Weighting.** Pooling all pairs of a survey weights the first weeks
   (finding 2). Options: pool the pairs, as for gliders (default); or
   average the daily moments, as the Eulerian analysis did. With pooling,
   the survey value and the mean of the batch values can differ noticeably
   because the batches hold very different numbers of pairs. I would record
   both, lead with the pooled value, and report the difference.

>A.  Yes, record both and report the difference and lead with the pooled value.

10. **Lagrangian bias.** Drifter pairs are not a random sample of the
    flow at a given separation: a pair now at r has a history, and S1 is
    not zero. `duL3_c` removes the mean, but a bias in the third moment may
    remain. Default: measure it as for gliders (drifter mean over
    full-sampling mean of `mean3`, `eps` and S2) and report it as a result.
    Do you want more than that, for example a comparison with pairs of
    random points at the same separations?

>A. Use the Default.  That is sufficient

11. **Where and who.** Default as for gliders: I write the coding prompts
    here; Opus 5.6 executes them on `profx` in `ocean14`, the long part
    with `nohup` and 10 processes. Agreed?

>A. Agreed

12. **The paper's sentence.** "Increasing the platform count from ten to
    121 does not resolve the ambiguity" rests on realizations A and B. The
    preview (finding 3) suggests that 121 drifters have a smaller error
    than ten gliders. Should this analysis aim to replace that sentence
    with a measured rate, or is it for the follow-up only?

>A. Do not worry about the text yet

## Logs

### 2026-12-25 (Document created — context, drifter inventory, first questions)

Model: Claude Fable 5.2. Machine: laptop, `ocean14`. Executed as Drifter-doc
prompt 1 of `how_big_long_gliders.md`.

**Read.** `how_big_long_gliders.md` (all of it); `QG/Claude.md`,
`drift_in_qg.md`, `small_box_drifters.md`, `structure_function.md`;
`QG/jl/qg_drifters.jl`, `qg_grid.jl` (part); `QG/py/qg_drifters.py`,
`small_box_drifters.py`, `structure_function.py`, `calc_sf.py`,
`analysis.py` (velocities and separations); `profiler/drifterdata.py`;
`py/qg_observe.py`, `py/qg_glider_inventory.py`; the two drifter runs in
`Analysis/Output/`; the drifter passages of `energy_cascade.tex`.

**Code.** New `Analysis/py/qg_drifter_inventory.py` (no existing module
changed); log `Analysis/Outputs/qg_drifter_inventory.log`. It describes the
two runs, measures the dispersion out of the seeding box, compares the
finite-difference velocity with the model velocity, tests a numpy RK4
advector against one day of Julia, counts pairs per 5 km bin, day and
batch, and applies the batch-means sign test.

**Learned.**
- 121 drifters seeded on a 100 km box: 25–28% of drifter-days are inside
  the box over 100 days; rms distance from the centre grows from 45 to
  200–220 km; no periodic wraps yet.
- 733 260 pairs per survey, 23–24% of them in 15–70 km; the first 25-day
  batch holds nearly half of those.
- Sign test on A and B: both indeterminate at 95%. `mean3` = −4.2 ± 5.9
  and 10.2 ± 5.8 × 10⁻⁶ (m/s)³; the standard errors are 2 to 5 times
  smaller than for ten gliders in the same windows.
- Finite-difference velocity against model velocity: 0.0026 m/s rms. The
  drifter coordinates are the model's own (not the Julia glider sampler's).
- numpy RK4 against Julia after one day: median 0.09 km, largest 2 km. Not
  round-off; the interpolation schemes differ.

**Not checked.** See "Not checked" in Q&A/Prep. No prompts were written, as
instructed.

**Next.** JXP answers questions 1–12 and writes the next Prep prompt.
