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

### Coding

(To be written after the planning questions are answered.)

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

>A. 

2. **Surveys longer than 100 days.** The track file ends at 100 days. For
   T = 182 d to 5 yr, should the gliders keep flying the same kind of
   pattern for the whole period (default, natural under 1b), or should the
   100-day pattern repeat? And do you want all six values of T, or only
   those a glider programme could sustain (say 100 d, 182 d, 1 yr, 2 yr)?
   Default: all six, since the longer ones cost nothing extra.

>A. 

3. **Which metrics?** Default: the sign test only (`mean3` leading, `eps`
   beside it), since the original peak criteria were never met below
   400 km even with full sampling. I would still save the binned curves, so
   the peak could be examined later. Agreed?

>A. 

4. **Ten gliders only, or a scan?** Default: 10, as you specified. A scan
   over the number of gliders (for example 5, 10, 20) would show how the
   requirement trades against fleet size, and is cheap once the engine
   exists. Do you want it now, later, or not at all?

>A. 

5. **Idealizations.** Defaults, to match the existing QG test in the paper:
   - velocities sampled without measurement noise;
   - gliders follow prescribed tracks and are not carried by the current;
   - the upper-layer velocity stands for the glider's measurement;
   - pairs from distinct gliders only, at most 8 h apart.

   Say if any of these should change, or be added as a variant (for example
   a velocity noise of a few cm/s).

>A. 

6. **Minimum number of pairs.** The Eulerian analysis required 100 pairs per
   day in a bin. For gliders I suggest requiring at least 100 pairs per bin
   in every batch, and recording the counts so the threshold can be changed
   later. With the current pattern every bin in 15–70 km has at least 1 800
   pairs per batch, so this would only matter for sparser designs. Agreed?

>A. 

7. **Bins.** Default: the 5 km linear bins of the Eulerian analysis, so the
   two are directly comparable and `mean3` means the same thing. The paper's
   glider figures use logarithmic bins; I would use those only in the check
   of Step 4. Agreed?

>A. 

8. **Where to run.** The laptop has the model file and enough memory, but
   not the Eulerian tables that the comparison needs
   (`qg_howbig_sign_*.csv` and the Level-0 files are on `profx`). Either
   run everything on `profx` (my suggestion), or copy
   `Analysis/Outputs/qg_howbig_sign_*` to the laptop (small) and run here.
   Which do you prefer?

>A. 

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
