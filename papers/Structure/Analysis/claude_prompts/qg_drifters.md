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

### Results: drifters

*Written 2026-12-27 (Execution prompt 6) from Executions 1–5 in Q&A /
Results; no new analysis. Tables: `Outputs/qg_drifter_howbig_*.csv`.
Figures: `Figures_new/fig_drifter_*.png`.*

Fraction of surveys that establish the positive sign / report the wrong
(negative) one (`mean3`, one-sided 95%, 25-day batches). The box is the
seeding box; the drifters then leave it. 4300–5300 surveys per drifter cell.
*Lead*: all pairs of the survey pooled, with the 100-pair rule. *`bmean`*:
the mean of the batch values, without the rule.

| Design | Estimate | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|---|
| Full, 100 km | | 0.18 / 0.01 | 0.29 / 0.01 | 0.47 / 0.00 | 0.72 / 0.00 | 0.84 / 0.00 |
| 10 gliders, 100 km | | 0.12 / 0.02 | 0.19 / 0.02 | 0.28 / 0.01 | 0.44 / 0.00 | 0.59 / 0.00 |
| 50 gliders, 100 km | | 0.14 / 0.02 | 0.23 / 0.01 | 0.37 / 0.01 | 0.60 / 0.00 | 0.75 / 0.00 |
| 30 drifters, 10 km | lead | 0.01 / 0.03 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| | `bmean` | 0.01 / 0.04 | 0.01 / 0.06 | 0.01 / 0.03 | 0.00 / 0.00 | 0.00 / 0.00 |
| 49 drifters, 10 km | lead | 0.02 / 0.10 | 0.04 / 0.10 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| | `bmean` | 0.00 / 0.04 | 0.01 / 0.06 | 0.02 / 0.03 | 0.05 / 0.00 | 0.02 / 0.00 |
| 100 drifters, 10 km | lead | 0.03 / 0.14 | 0.05 / 0.19 | 0.07 / 0.18 | 0.00 / 0.00 | 0.00 / 0.00 |
| | `bmean` | 0.00 / 0.04 | 0.01 / 0.05 | 0.03 / 0.02 | 0.14 / 0.00 | 0.26 / 0.00 |
| 196 drifters, 10 km | lead | 0.03 / 0.15 | 0.06 / 0.20 | 0.10 / 0.28 | 0.14 / 0.30 | 0.02 / 0.02 |
| | `bmean` | 0.00 / 0.04 | 0.01 / 0.05 | 0.04 / 0.01 | 0.20 / 0.00 | 0.37 / 0.00 |
| 30 drifters, 50 km | lead | 0.03 / 0.04 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| | `bmean` | 0.03 / 0.06 | 0.03 / 0.05 | 0.04 / 0.02 | 0.01 / 0.00 | 0.00 / 0.00 |
| 49 drifters, 50 km | lead | 0.07 / 0.19 | 0.05 / 0.09 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| | `bmean` | 0.03 / 0.06 | 0.04 / 0.04 | 0.09 / 0.02 | 0.12 / 0.00 | 0.03 / 0.00 |
| 100 drifters, 50 km | lead | 0.07 / 0.22 | 0.11 / 0.36 | 0.09 / 0.20 | 0.00 / 0.00 | 0.00 / 0.00 |
| | `bmean` | 0.03 / 0.06 | 0.04 / 0.04 | 0.14 / 0.00 | 0.45 / 0.00 | 0.65 / 0.00 |
| 196 drifters, 50 km | lead | 0.07 / 0.23 | 0.11 / 0.38 | 0.18 / 0.51 | 0.21 / 0.51 | 0.01 / 0.03 |
| | `bmean` | 0.02 / 0.06 | 0.04 / 0.03 | 0.17 / 0.00 | 0.63 / 0.00 | 0.86 / 0.00 |
| 30 drifters, 100 km | lead | 0.01 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| | `bmean` | 0.06 / 0.03 | 0.08 / 0.02 | 0.07 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 |
| 49 drifters, 100 km | lead | 0.11 / 0.04 | 0.03 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| | `bmean` | 0.08 / 0.03 | 0.11 / 0.02 | 0.19 / 0.01 | 0.17 / 0.00 | 0.04 / 0.00 |
| 100 drifters, 100 km | lead | 0.12 / 0.06 | 0.20 / 0.09 | 0.09 / 0.03 | 0.00 / 0.00 | 0.00 / 0.00 |
| | `bmean` | 0.08 / 0.03 | 0.14 / 0.01 | 0.37 / 0.00 | 0.72 / 0.00 | 0.83 / 0.00 |
| 196 drifters, 100 km | lead | 0.13 / 0.07 | 0.22 / 0.12 | 0.32 / 0.20 | 0.35 / 0.20 | 0.01 / 0.01 |
| | `bmean` | 0.09 / 0.03 | 0.16 / 0.01 | 0.51 / 0.00 | 0.94 / 0.00 | 0.99 / 0.00 |

What the drifter analysis taught us:

- **With the lead choices no drifter design establishes the sign.** The best
  is 0.35 (196 drifters, 100 km box, 2 yr), against a target of 0.90; full
  sampling of the box gives 0.72.
- **Drifters report the wrong sign; gliders almost never do.** 196 drifters
  from a 50 km box report a negative cascade in 0.51 of 1 yr surveys, and
  from a 100 km box in 0.20. Ten gliders: 0.01.
- **The cause is a bias in the first months after release.** The pairs
  separate on average (S1 at 40–45 km peaks at 0.27 of √S2 for the 100 km
  box, 0.97 for the 10 km box). At 10–25 days `mean3` is −0.1, −0.9 and −3.1
  times the truth for the 100, 50 and 10 km boxes; even at 200–300 days it is
  only 0.75, 0.67 and 0.49.
- **More drifters do not remove the bias; they add confidence in it.** From
  a 50 km box at 182 d, without the rule, the wrong-sign rate rises from
  0.31 with 49 drifters to 0.38 with 196. The batch error is 0.11–0.31 of
  the true scatter for 196 drifters at 1 yr or longer.
- **The drifters disperse and the pairs run out.** From a 100 km box, 196
  drifters have 12 408 pairs a day in 15–70 km at release, 331 after a year
  and 98 after three. At 3 yr 0.95–1.00 of all surveys fail the 100-pair
  rule, in every design.
- **A large box is better than a small one.** At 1 yr with 196 drifters the
  positive rate is 0.10, 0.18 and 0.32 for 10, 50 and 100 km (lead). Boxes
  above 100 km were not tried.
- **How the batches are combined decides the answer.** `bmean` without the
  rule gives the crowded early days less weight and reaches 0.94 at 2 yr and
  0.99 at 3 yr (196 drifters, 100 km box; 0.82 and 0.96 at the 99% level). It
  is the only design of the 60 that passes 0.90.
- **That is a measurement of the domain, not of the box.** After 2 yr the
  drifters are about 570 km (rms) from their release. Over 100 days `mean3`
  of a drifter survey has a correlation of only 0.12 with full sampling of
  its own tile (100 km box, 196 drifters).

**Not checked.**

- Why `mean3` levels off at 0.89 ± 0.01 of the truth after 800 days. About 5%
  comes from interpolation and the lattice (E2, day 0); the rest is
  unexplained. Gliders are also 5–10% low.
- How many independent surveys there are at 2 and 3 yr. The `bmean` rates
  there rest on 46 and 43 releases, 100 days apart and so overlapping, of one
  model run in one 1000 km domain. The quoted 68% intervals (half-width at
  most 0.008) are too narrow.
- Checks E2 and E3 failed their stated limits. The causes are understood
  (few distinct separations in a lattice; day-0 pairs on a bin edge) and JXP
  accepted them.
- Ways to avoid the bias were not tried: leaving out the first months, other
  weights, repeated releases, boxes above 100 km. Nor was the cause of the
  negative median `duL3_c` beyond 200 km.
- Real drifters: no position or velocity noise, no drogue loss, model
  velocities instead of differenced positions, upper layer of one model.

**What remains before this can go into the paper.**

1. JXP decides which estimate the paper quotes. `pooled` with the rule was
   fixed beforehand as the lead. `bmean` was fixed beforehand as the second
   estimate; quoting only its 0.94 would be choosing by the outcome. I
   suggest quoting both.
2. An error on the 2 and 3 yr rates that allows for overlapping releases, or
   a sentence saying that they come from one model run.
3. The paper uses 121 drifters at 10 km spacing on a 100 km box; the nearest
   designs here have 100 and 196. Either quote those, or run 121. At 100 d
   the two agree within 0.01 in both rates.
4. A decision on which figure goes in. I suggest `fig_drifter_vs_full.png`,
   with `fig_drifter_bias.png` for the cause.
5. The sentences below. Nothing in the paper was edited (R1-Q12).

**Sentences of `energy_cascade.tex` that the results bear on.** The `.tex`
file is not on `profx`. I quote from the compiled PDF of 2026-11-13
(`~/Downloads/energy_cascade.pdf`); **check the wording against the current
source.** Measured values are for `mean3`, 95%, 100 d, 100 km box, lead
result, unless stated; "100 / 196" are the numbers of drifters.

| Where | Sentence | Measured | Holds? |
|---|---|---|---|
| §4c | The drifters "disperse across much of the domain over the 100 days" | rms distance from the release centre 44 km on day 0, 205 km on day 99 | Yes; it is about a fifth of the domain's side |
| §4c; also Fig. 10 caption | "though far more numerous — they provide only sparse, drifting coverage of any fixed region" | Pairs per day in 15–70 km fall from 3024 to 446 (100) and from 12 408 to 1761 (196) by day 99; for 121 drifters, 25–28% of drifter-days are inside the box (runs A and B) | Yes |
| §4c | In realization A "the drifters return essentially zero" | Mean over 5300 surveys: 0.12 / 0.08 of the truth. Over 100 days, close to zero is what a drifter survey gives on average | Yes, but it is not particular to A: it is the bias |
| §4c | "the cascade is present but missed" | Indeterminate in 0.82 / 0.80 of surveys, positive in 0.12 / 0.13, **negative in 0.06 / 0.07** | Incomplete: some surveys report the opposite sign |
| §4c; also Fig. 11 caption | In realization B "both platforms track it" | Correlation with full sampling of the same tile and days: 0.12 (196) | Not in general: agreement as in B is mostly chance |
| §4c | "whether a 100-day survey returns the right answer depends on the particular eddies it happens to sample" | Full sampling establishes the sign in only 0.18; for drifters there is a bias as well | Incomplete for drifters |
| §4c; also Fig. 11 caption ("is not improved by the larger platform count") | "increasing the platform count from ten to 121 does not resolve the ambiguity" | Positive: 0.12 with ten gliders, 0.12 / 0.13 with drifters. Wrong sign: 0.02 with ten gliders, 0.06 / 0.07 with drifters | Yes, now with 5300 surveys instead of two; the wrong sign is 2.5 to 3 times as common |
| §4c | "A single realistic survey … cannot reliably recover even the sign of the cascade" | At most 0.13 for any of the 12 drifter designs, 0.12 for ten gliders, 0.18 for full sampling | Yes. At 100 days this is mostly the box and the duration, not the platform |
| §5 (Discussion, a heading only in this PDF) | "We take up what this implies for the design of future experiments in Section 5" | Drifters: 0.35 at best in 3 yr (lead); 0.94 with 196 drifters, 100 km box, 2 yr, `bmean` without the rule. Gliders: 30 in a 200 km box reach 0.94 at 2 yr | To be written |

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

2. Read my answers to your second round of questions in Q&A/Prep.  
Continue the conversation before writing any prompts.
I expect I will ask for the prompts after this pass.
Use Fable. Log your work.

3. Read my answers to your third round of questions in Q&A/Prep.  
Then generate the prompts in the "Prompts/Execution" section below.
Use Fable. Log your work.

### Execution

*Written by Claude Fable 5.2 (2026-12-25, Prep prompt 3) for execution on
`profx` by Opus 5.6. Execute one prompt at a time, in order: 1, stop for
JXP; 2, stop for JXP; 3 (launches the batch job); 4 after the job has
finished; 5; 6.*

**Common rules for all six prompts.**

- Read this whole document first, then the Coding prompts and logs of
  `how_big_long_gliders.md`, and the modules named below. Follow the Code
  guidelines above. Use the `ocean14` conda environment.
- Do not run git commands. Do not modify any existing Python module; import
  from them. New Python code goes in `Analysis/py/`. The one existing file
  you may add to is `QG/jl/qg_drifters.jl` (prompt 1), and only by adding:
  its present functions must behave as before.
- Every number you report must come from a script on disk. Scripts write a
  log to `Analysis/Outputs/`.
- Do not tune a check until it passes. If a check fails, stop, report the
  numbers, and say what you think is wrong.
- The results are to be reported as they come (JXP, R2-Q2). The pilot found
  a strong bias and a failing sign test; do not design around either.
- At the end of each prompt: write a dated entry under `## Logs` (model,
  machine, what was run, what was learned, what was not checked), and put
  results that JXP should read under `## Q&A / Results` (create the section
  before `## Logs` at the first use).
- Needed from the laptop (JXP commits and pulls): `py/qg_drifter_inventory.py`,
  `py/qg_drifter_pilot.py`, and in `Analysis/Outputs/` the files
  `qg_drifter_inventory.log`, `qg_drifter_pilot_lattice.log` and
  `qg_drifter_pilot_lattice_{realizations,daily,ages}.csv`. If any is
  missing on `profx`, stop and tell JXP.
- Fixed design (the table "The design, as now decided" in Q&A/Prep, round 3,
  with JXP's round-3 answers; do not change):
  - *Tiles.* The 100 tiles of the Eulerian 100 km table (`label` '100' of
    `Analysis/Outputs/qg_howbig_sign_realizations.parquet`: `box`, `x0`,
    `y0`). A release is centred on the tile centre, (x0 + 50, y0 + 50) km,
    in the model's own x, y (grid point k at (k + 0.5) dx).
  - *Seeding boxes.* Side L = 10, 50, 100 km, all three on every tile.
  - *Lattices.* (nx, ny) = (6, 5), (7, 7), (10, 10), (14, 14): n = 30, 49,
    100, 196 drifters. A lattice spans the whole side of its box, the outer
    drifters on the edge: offsets `linspace(-L/2, L/2, nx)` in x and
    `linspace(-L/2, L/2, ny)` in y (as `qg_drifter_pilot.seed` with
    `SEEDING = 'lattice'`). Designs are labelled by L and the true n. The
    four lattices of a box are four separate sets of drifters: 375 per box,
    1125 per tile, 112 500 per release.
  - *Releases.* Model day r = 7200 − 100 k (0-based index), k = 1 … 53. A
    release is followed for D = min(1095, 7200 − r) days: positions and
    velocities at the times of snapshots r, r + 1, …, r + D − 1 (day
    0 … D − 1 since release).
  - *Surveys.* A survey of length T (100, 182, 365, 730, 1095 d) is days
    0 … T − 1 of a release with D ≥ T. Releases per T: 53, 52, 50, 46, 43;
    times 100 tiles: 5300, 5200, 5000, 4600, 4300 surveys per design; 60
    designs (3 boxes × 4 lattices × 5 lengths).
  - *Velocity.* Upper layer; the model velocity at the daily position
    (bilinear, periodic; `qg_glider_sf.sample`, `origin='model'`). No
    noise.
  - *Pairs.* Distinct drifters of the same lattice, box, tile and release,
    at the same day. `duL` = (du·dx + dv·dy)/r with unwrapped positions and
    plain (not periodic) separations. Pairs with r = 0 or beyond 250 km
    are dropped.
  - *Bins.* 5 km edges from 0 to 250 km (`qg_box_sf.RBINS`), bins [lo, hi).
  - *Statistics and test.* `mean3` (leads) and `eps` over 15–70 km,
    25-day batches from `batch_splits(T, 25)`, one-sided Student-t at 95%
    and 99%, `P_min` = 0.90; all from `qg_howbig_sign`
    (`integrated_stats`, `batch_splits`, `sign_outcome`, `M_DEFAULT`,
    `LEVELS`).
  - *Two estimates.* `pooled`: all pairs of the survey pooled (leads).
    `bmean`: the mean of the K batch values. Both use the same standard
    error, std of the K batch values (ddof = 1) / √K. Their difference is
    recorded.
  - *Under-sampling.* A survey in which any of the eleven bins in 15–70 km
    has fewer than 100 pairs in any batch is *under-sampled* and counts as
    indeterminate (the lead result). Every rate is also given without this
    rule; then a survey is indeterminate only if a batch has an empty bin
    (no standard error).
  - *Reference.* Full sampling of the whole domain: the mean of `mean3`
    and of `eps` over the rows L = 1000, T = 1825, m = 25 of the Eulerian
    table (9.888e-6 (m/s)³ and 1.705e-10 m² s⁻³ on the laptop).

1. **Julia on `profx`: does it run, how fast, and does it agree with
   numpy? (interactive; stop at the end)**

   Write `Analysis/py/qg_drifter_julia.py`; add to `QG/jl/qg_drifters.jl`
   and write a new `QG/jl/run_drifters_list_cli.jl`.

   *J0. Does Julia run?* Find Julia (`QG/py/qg_drifters._find_julia`),
   report its version and whether `Drifters`, `MeshArrays` and `NCDatasets`
   load. Do not install or update packages without asking JXP. If Julia
   does not run: say why, skip J1–J4, do N1 below, and stop.

   *Julia addition.* A function `run_drifters_list` in `qg_drifters.jl`,
   beside `run_drifters`, with the same advection (one day at a time
   between two snapshots, `FlowFields`, `∫!`, `to_C_grid!`), but:
   - start positions read from a NetCDF file (x, y in km, model
     coordinates; grid coordinate = x_km / dx_km), any number of drifters;
   - positions written as arrays (day, drifter) of float64 to a NetCDF
     file (in km, wrapped into the domain as now), not pushed row by row
     into a DataFrame;
   - `t_start` 1-based as now (`t_start` = r + 1).

   `qg_drifter_julia.py` gets: `lattice_positions(tiles, Ls, lattices)`
   (the fixed design), `write_positions`, `run_julia_list` (subprocess, as
   `QG/py/qg_drifters.run_drifters`), `unwrap` (remove the periodic wraps
   from the daily positions by the minimum-image daily step, as
   `qg_drifter_inventory.load_run`), and the checks below.

   *Checks and measurements (report each with numbers).*

   - J1. *The new function reproduces run A.* The 121 start positions of
     `Analysis/Output/qg_drifter_traj_ts5001_nd100_x450_y450_dx100.csv`
     (day 0 of the file), `t_start` 5001, 100 days. Expected: the saved
     positions to round-off (state the largest difference in km). If not,
     stop.
   - J2. *Timing.* Wall time, excluding Julia start-up and compilation
     (time a second call, or subtract a 1-day run), for 30 days with
     1125, 11 250 and 112 500 drifters at release r = 5100. Report seconds
     per drifter-day, whether it scales linearly, memory, and whether
     Julia uses more than one core. Project the whole job (5.9 × 10⁹
     drifter-days; 53 releases, 10 at a time) in hours.
   - J3. *The test release.* r = 5100 (k = 21), 1095 days, with Julia. All
     100 tiles (112 500 drifters) if J2 projects this run at 6 hours or
     less; otherwise the 25 tiles with `x0` and `y0` both in
     (0, 200, 400, 600, 800). Run it with `nohup` if it takes more than a
     few minutes. Keep the trajectories:
     `$OS_DATA/QG/DrifterSF/qg_drifter_traj_r5100_julia.nc`.
   - N1. *The same release with numpy.* Same start positions, advected
     with `qg_drifter_pilot.advect_one_day` (RK4, 8 steps a day) on the
     model held by `qg_glider_sf.load_model`. Keep
     `…/qg_drifter_traj_r5100_numpy.nc`. Report the wall time and the
     projected time of the whole job on 10 processes.
   - J4. *Julia against numpy on the test release.* Trajectories diverge
     (the flow is chaotic), so compare statistics. For both, sample the
     model velocity at the positions and form the pair sums
     (`qg_drifter_pilot.pair_sums`, extended to 250 km). Tables, Julia
     beside numpy:
     - position difference after 1, 2, 5, 10, 25 days (median, 95%);
       expected 0.09 km (median) after one day, from the inventory;
     - rms distance from the release centre at days 0, 5, 10, 25, 50,
       100, 182, 365, 730, 1094, per seeding box;
     - pairs per day in 15–70 km at the same days, per design;
     - by time since release (the classes of `qg_drifter_pilot.AGES`),
       all tiles pooled, n = 196: `mean3` over the reference, S1 and S2
       in the 40–45 km bin, per seeding box;
     - per (L, n = 196 and 30, T): the mean and the standard deviation
       over tiles of the pooled `mean3`, and the difference of the two
       means in units of its standard error,
       sqrt(sd_J² + sd_N²) / √(tiles).
     Mark each difference of means and each age-class entry as within 2,
     within 3 or beyond 3 standard errors (for the age classes take the
     standard error from the tile-to-tile scatter). Do not decide on one
     number: state plainly whether the two advectors give the same
     statistics.

   *Decision rule (JXP, R3-Q4), to apply and report.* Julia if (i) it
   runs, (ii) J2 projects the whole job at two days or less on 10
   processes, and (iii) J4 shows agreement within the scatter between
   tiles. Otherwise numpy. Write your recommendation and the three
   answers in Q&A/Results.

   *Run.* `python qg_drifter_julia.py all`, log
   `Analysis/Outputs/qg_drifter_julia.log`. Then stop: JXP chooses the
   advector before prompt 2.

2. **The engine and its checks (interactive; stop at the end).**

   Precondition: JXP has written the chosen advector (`julia` or `numpy`)
   under Q&A/Results. Write `Analysis/py/qg_drifter_sf.py`. This prompt
   builds and tests the engine; it does not make the full run.

   *Functions (suggested names).* Reuse `qg_glider_sf.load_model` and
   `sample`, `qg_drifter_julia.lattice_positions`, `run_julia_list` and
   `unwrap`, and the pilot's `advect_one_day`; do not copy them.

   - `releases()`: the table of k, r, D and the survey lengths each
     release serves. Assert the counts 53, 52, 50, 46, 43.
   - `advect(release, positions, advector)`: unwrapped positions [km],
     shape (D, n_drifters), by the chosen advector. Keep the other
     advector available behind the same argument.
   - `pair_sums_day(x, y, u, v, rbins)`: for arrays of shape
     (n_sets, n) at one day, the count and the sums of duL, duL², duL³
     per set and bin, shape (n_sets, 50, 4), float64; and the number of
     pairs beyond 250 km. Vectorized over sets (tiles), as
     `qg_drifter_pilot.pair_sums`.
   - `run_release(k)`: seeds, advects, samples, and returns for one
     release the sums of shape (tile, L, n, day, bin, 4), the pairs
     beyond 250 km (tile, L, n, day), and the rms distance of the
     14 × 14 lattice from its release centre (tile, L, day).
   - `survey_stats(sums, T)`: pooled and batch values of `mean3` and
     `eps`, the standard errors, the pair counts and the under-sampled
     and empty-bin flags of the first T days (one survey).

   *Checks (all must be run; report each as PASS/FAIL with numbers).*

   - E1. *Pair engine against the inventory.* On the Julia runs A and B
     (`Analysis/Output/qg_drifter_traj_ts{5001,6001}_…csv`, wraps removed,
     model velocity at the positions, days 0–100 as in the inventory):
     733 260 pairs each; 138 808 and 135 683 beyond 250 km; 172 496 and
     165 328 in 15–70 km; first bins 1989, 5967, 9813, 10763 (A). With
     the inventory's four batches (`qg_drifter_inventory.sign_preview`):
     `mean3` = −4.663e-6 and 1.062e-5 (m/s)³, `eps` = −9.180e-11 and
     1.844e-10 m² s⁻³. Agreement to the digits given.
   - E2. *Day 0 against full sampling.* On day 0 the lattice is unrelated
     to the flow, so the 14 × 14 lattice on the 100 km box must measure
     what full sampling of the same tile and day measures
     (`qg_howbig.load_level0('100')`, day r). No advection is needed, so
     use all 53 release days and 100 tiles. Report, over the 5300
     tile-days: the mean drifter S2 over the mean Eulerian S2 per bin in
     15–70 km (expected 0.95–1.0; bilinear interpolation lowers S2 by a
     few per cent); the mean of S1 over sqrt(S2) (expected zero within its
     standard error); the mean drifter `duL3_c` (15–70 km, moments pooled
     per tile-day) over the mean Eulerian one, with its standard error
     (expected 0.85–1.0); and the correlation of the two over tile-days.
   - E3. *The pilot, reproduced.* For release day 5110 and the pilot's 25
     centres (`qg_drifter_pilot.CENTRES`; they are not tile centres, so
     the engine functions must accept any centres), with the numpy
     advector: the positions after 25 days agree with
     `qg_drifter_pilot` to 1 m, and for T = 100 d the pooled `mean3` of
     the 25 × 12 surveys agrees with the rows `start` = 5110 of
     `qg_drifter_pilot_lattice_realizations.csv` to 1e-3 relative
     (round-off grows in a chaotic flow; if the agreement is worse, show
     how the difference grows with day before concluding anything).
   - E4. *Determinism and restart.* `run_release` for k = 53 (100 days)
     twice gives identical sums (numpy), or identical within Julia's own
     repeatability (state it).
   - E5. *One release by hand.* For release k = 21 (r = 5100), three
     surveys (tile nearest the domain centre; L = 100, n = 196, T = 100;
     L = 50, n = 49, T = 365; L = 10, n = 30, T = 1095): re-form the
     pairs from the saved trajectories of prompt 1 with a plain double
     loop over drifters and compare the survey sums. Expected: 1e-10
     relative for the chosen advector.

   *Measurements (tables in Q&A/Results).*

   - M1. Time and memory of `run_release` for k = 53 and k = 21, and the
     projected wall time of prompt 3 on 10 processes.
   - M2. From release k = 21: the tables of findings 1, 2 and 4 of
     Q&A/Prep, round 2 (bias against time since release; pairs per day;
     fraction of surveys failing the 100-pair rule), now with 100 tiles
     and the chosen advector, beside the pilot's numbers
     (`qg_drifter_pilot_lattice.log`).

   *Run.* `python qg_drifter_sf.py checks`, log
   `Analysis/Outputs/qg_drifter_sf_checks.log`. Then stop: JXP reviews
   before the production run.

3. **Drifter Level 0: the full run, as a batch job.**

   Precondition: JXP has approved prompt 2 in Q&A/Results. Extend
   `qg_drifter_sf.py` with the production driver.

   - *Output.* One file per release,
     `$OS_DATA/QG/DrifterSF/qg_drifter_sf_r{r:04d}.nc`. Dimensions
     (`box` 100, `L` 3, `n` 4, `day` D, `mid_rbins` 50). Variables: `N`
     (int32); `sum1`, `sum2`, `sum3` (float32, cast from float64 sums);
     `n_far` (pairs beyond 250 km; box, L, n, day); `rms_km` (box, L,
     day). Coordinates: `x0`, `y0` per box, `L` [km], `n` (30, 49, 100,
     196), `day`, `mid_rbins` [m]. Attributes: r, k, D, the lattices,
     the advector and its settings, velocity rule, bin edges, code
     version (file name and date), source model file. zlib compression.
     Write to a temporary name and rename when complete.
   - *Size.* About 1 GB per 3 yr release before compression, 50 GB in
     all (JXP, R3-Q3). Check the free space first; if under 80 GB, stop.
   - *Trajectories* are not kept, except for release k = 21 (already
     saved in prompt 1). With Julia, each release's trajectory file is a
     scratch file, deleted once its Level-0 file is complete.
   - *Restart.* A release whose file exists is skipped. The log gets one
     line per finished release: k, r, D, total pairs, seconds.
   - *Parallelism.* 10 processes, one release each. With numpy: load the
     model once in the parent (`load_model(1900, 7199)`), then a fork
     pool, as `qg_glider_sf.run`. With Julia: at most 10 Julia processes
     at a time. The result must not depend on the number of processes.
   - *Command line.* `python qg_drifter_sf.py run --nproc 10
     [--k 1 2 …] [--outdir DIR]`.
   - *Before launching.* Run `--k 52 53` into a scratch directory with 1
     and with 10 processes; confirm identical files and the timing of
     M1.
   - *Launch.* Write `Analysis/nohup_qg_drifter_sf.sh` (in the form of
     `Analysis/nohup_qg_glider_sf.sh`), launch it, report the process
     id, the log path (`Outputs/qg_drifter_sf_run.log`) and the expected
     finishing time, log the launch in this document, and stop. Do not
     wait for the job.

4. **Tables: realizations, rates, bias.**

   Precondition: all 53 Level-0 files exist and the run log shows 53
   finished lines with no error. Verify this first; if not, report and
   stop. Write `Analysis/py/qg_drifter_howbig.py`, on the model of
   `qg_glider_howbig.py`. Add sums over days in float64.

   - *Realization table*
     (`Analysis/Outputs/qg_drifter_howbig_realizations.{parquet,csv}`).
     One row per (L, n, box, k, T); m = 25 d only. Columns: `L, n, box,
     x0, y0, k, t0` (= r)`, t1, T, K`; for each statistic s in (`eps`,
     `mean3`): `s` (pooled), `s_bmean`, `s_se`, `s_diff` (pooled −
     bmean); `n_fit` (pairs in 15–70 km), `nmin_bin`, `nmin_batch`,
     `under` (`nmin_batch` < 100), `empty` (`nmin_batch` = 0). Expected
     rows: 24 400 per design (L, n), 292 800 in all.
   - *Curves.* `$OS_DATA/QG/DrifterSF/qg_drifter_curves_L{L}_n{n}_T{T}.npz`:
     pooled `duL3_c` and N per bin for every survey (bins with fewer than
     100 pairs in the survey set to NaN), with the keys of the table.
   - *Rates* (`qg_drifter_howbig_rates.csv`). Per (statistic, estimate
     [`pooled`, `bmean`], rule [`with`, `without`], L, n, T, level): N,
     `f_pos`, `f_neg`, `f_ind`, `f_under`, `f_empty`, Wilson 68%
     intervals on the fractions (`qg_howbig.wilson`), `x_mean`, `x_std`
     (over surveys), the median `se`, `se_ratio` (median `se` / `x_std`),
     and `x_mean` over the reference. The lead result is `mean3`,
     `pooled`, rule `with`, 95%.
   - *Rates per release day* (`qg_drifter_howbig_rates_byrelease.csv`):
     `f_pos` and `f_neg` of the 100 tiles of each release, for the lead
     result and for `bmean` without the rule. Report, per (L, n, T), the
     standard deviation of `f_pos` across releases beside the binomial
     value. Long surveys overlap in time and share the domain, so their
     releases are not independent; say so where the numbers are given.
   - *Smallest sufficient design* (`qg_drifter_howbig_mindesign.csv`):
     per L, n, statistic, estimate, rule and level, the smallest T with
     `f_pos` ≥ 0.68, 0.90, 0.95, or "not reached in 3 yr".
   - *Bias against time since release* (`qg_drifter_howbig_ages.csv`).
     Per (L, n) and class of time since release (edges 0, 1, 5, 10, 25,
     50, 75, 100, 150, 200, 300, 400, 600, 800, 1095 d), all tiles and
     releases pooled: pairs in 15–70 km; `mean3` and `eps` and their
     ratios to the reference; S1, S2 and `duL3_c` per bin in 15–70 km.
     Give each `mean3` ratio a standard error from the scatter of the
     per-release values.
   - *Pairs against time since release* (`qg_drifter_howbig_pairs.csv`):
     per (L, n, day): pairs per day in 15–70 km and in the 15–20 km bin
     (mean, 5th and 95th percentile over tiles and releases), the
     fraction of pairs beyond 250 km, and `rms_km`.
   - *Against full sampling of the same tile* (T = 100 d only, where the
     survey is an Eulerian window): join with the Eulerian table on
     (`box`, `t0`, T = 100, m = 25, `label` '100'); assert that every row
     finds its partner and that x0, y0, t1 agree. Per (L, n): mean
     drifter value over mean Eulerian value, both standard deviations,
     the correlation, and the 3 × 3 table of outcomes at 95%
     (`qg_drifter_howbig_paired.csv`).
   - *Beside gliders and full sampling.* One table, `mean3`, 95%, `f_pos`
     and `f_neg` against T: full sampling of 100 km (Eulerian rates), 10
     and 50 gliders in 100 km (the rates files of `qg_glider_howbig.py`,
     `qg_glider_long.py` and `qg_glider_more.py`), and the drifter
     designs.
   - *Checks.*
     - K1. Row counts as above.
     - K2. The outcome columns reproduce `sign_outcome` applied to the
       table.
     - K3. Release k = 21: the rows of the three surveys of E5 agree
       with E5 to 1e-5 relative (float32 storage).
     - K4. The 100-day rates of (L = 100, n = 196) lie within sampling
       error of the pilot's (0.13 positive, 0.08 negative, pooled,
       without the rule). Descriptive; say if they do not.
   - *Report in Q&A/Results.* For `mean3` at 95% and 99%: the grids of
     `f_pos` and `f_neg` (n × T, one per L) for the lead result, for
     `pooled` without the rule and for `bmean` without the rule;
     `f_under`; `se_ratio`; the bias table; the smallest sufficient
     designs; the comparison with gliders and full sampling. Then the
     same for `eps`, briefly. State conclusions as numbers with their
     intervals. Say plainly what the lead result is, even if it is "no
     design establishes the sign".
   - *Run.* `python qg_drifter_howbig.py all`, log
     `Analysis/Outputs/qg_drifter_howbig.log`. If it takes more than a
     few minutes, launch it with `nohup`.

5. **Figures.**

   Write `Analysis/py/figs_drifter_howbig.py`; figures go to
   `Analysis/Figures_new/`. Reuse the helpers and the style of
   `figs_howbig.py`, `figs_glider_howbig.py` and `figs_glider_more.py`
   (`nt_grid`, `n_color`, `cell_boundary`, `savefig`, `T_LABELS`,
   `STAT_LABEL`, `LEAD`); write local versions only where those assume
   other axes. Each figure function reads only saved tables and files.
   Look at every figure after making it and fix what cannot be read.

   - `fig_drifter_sign.png`. `mean3`, 95%. Columns: L = 10, 50, 100 km.
     Rows: `f_pos` for the lead result; `f_neg` for `pooled` without the
     rule; `f_pos` for `bmean` without the rule. Each panel a grid of n
     (30, 49, 100, 196) against T (five lengths), each cell labelled with
     its value, the 0.90 boundary drawn where it exists. Colour scale of
     `fig_glider_more_sign.png`. Also `fig_drifter_sign_99.png`, the same
     at 99%.
   - `fig_drifter_ensemble.png`. Rows L = 10, 50, 100 km; columns
     T = 100 d, 1 yr, 3 yr; n = 196. Thin curves: `duL3_c`(r) of up to
     100 surveys; band 16–84%; thick: median; dashed: the median of the
     Eulerian 100 km surveys of the same T (`qg_howbig.load_curves`);
     black: the truth; 15–70 km shaded; r to 250 km. Common y axis within
     a row. Also `fig_drifter_ensemble_n30.png` for n = 30.
   - `fig_drifter_vs_full.png`. `mean3`, 95%, against T. Left: `f_pos`
     for the four drifter designs with L = 100 km (lead result solid,
     `bmean` without the rule dashed), full sampling of 100 km (black)
     and 10 and 50 gliders in 100 km (grey); a line at 0.90; Wilson 68%
     bars. Right: `f_neg` (`pooled`, without the rule) for the three
     seeding boxes at n = 196 and n = 30, with the glider and
     full-sampling values.
   - `fig_drifter_paircounts.png`. Left: pairs per day in 15–70 km
     against days since release (both axes logarithmic), colour by n,
     line style by L. Middle: the smallest pair count per bin in a 25-day
     batch against r for T = 1 yr and L = 100 km (median and 5–95% band
     per n), a line at 100, 15–70 km shaded. Right: `f_under` against T
     per n, for L = 100 km.
   - `fig_drifter_tracks.png`. Release k = 21, the tile nearest the
     domain centre, the 14 × 14 lattice: positions (unwrapped) at days 0,
     10, 25, 50, 100 and 365, one panel per day, for L = 100 km (top row)
     and L = 10 km (bottom row), with the seeding box and the outline of
     the 1000 km domain.
   - `fig_drifter_bias.png` (new). Top: `mean3` over the reference
     against time since release (logarithmic x, the class midpoints), one
     colour per L, n = 196 solid and n = 30 dotted, error bars from the
     release scatter, lines at 1 and 0. Bottom: S1 over sqrt(S2) in the
     40–45 km bin on the same axis.
   - *Run.* `python figs_drifter_howbig.py all`. List the figures with a
     one-sentence finding each in Q&A/Results.

6. **Summary.**

   No new analysis. In this document:
   - Add a section `### Results: drifters` at the end of `## Context`,
     in the form of "Results so far: full sampling and gliders": the
     rates table with the drifter designs added (lead result, and
     `bmean` without the rule beside it), and five to eight bullets on
     what the drifter analysis taught us, each with its number.
   - State what was not checked, and what remains before the result can
     go into the paper. Do not edit the paper (JXP, R1-Q12); list instead
     the sentences of `energy_cascade.tex` on drifters that the results
     bear on, with the measured number beside each.
   - Add the final log entry.

7. **Report doc**  Please convert your summary into a report document.  It should be a single document with the following sections:
    - Introduction
    - Methods
    - Data
    - Results
    - Discussion
    - Conclusion
    - References
    
    Include figures.
    Call it `qg_drifters_report.md`
    Use Fable.  Log your work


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

### Prep, round 2

*Claude Fable 5.2 (2026-12-25), on the laptop, executing Prep prompt 1.
Code: `Analysis/py/qg_drifter_pilot.py`; log
`Analysis/Outputs/qg_drifter_pilot.log`; tables
`qg_drifter_pilot_{realizations,daily,ages}.csv` in `Analysis/Outputs/`.
No existing module was changed. No prompts are written yet. Answer below
each question with `>A.`.*

#### Your answers, as I read them

- Sign test unchanged (Q1). L is the seeding box only and all pairs count
  (Q2). Seeding boxes of 10, 50 and 100 km; 30, 50, 100 and 200 drifters
  (Q3). Surveys of 100 d, 182 d, 1, 2 and 3 yr (Q4), one release each (Q5).
- Julia if it does not take many days (Q6). Model velocity at the daily
  positions; same-time pairs (Q7). Unwrapped positions, plain separations,
  pairs beyond 250 km dropped (Q8).
- Pooled value leads; the mean of the batch values is recorded beside it
  (Q9). Bias measured as for gliders (Q10). Opus 5.6 on `profx` (Q11). The
  paper's text is left alone (Q12).

That is 3 × 4 × 5 = 60 designs. Before asking more I ran them as a pilot.

#### The pilot

- 4 release days (model days 1825, 2920, 4015, 5110) × 25 box centres
  (200 km apart) = 100 surveys per design. Each release is followed for
  3 yr; the shorter surveys are its first T days.
- Your choices from round 1, with two stand-ins: a numpy RK4 advector
  (not Julia) and uniform random positions in the box (not a grid). The
  n-drifter design is the first n of the 200 positions.
- Run time: 68 s for everything. RK4 with 8 steps a day agrees with 24
  steps to 7 m after one day.
- Reference: full sampling of the whole domain gives `mean3` =
  9.9 × 10⁻⁶ (m/s)³ (and 9.8 × 10⁻⁶ averaged over the 100 km tiles).

#### What the pilot shows

1. **Drifters released in a small box measure the wrong third moment for
   months.** All 100 surveys pooled, by time since release (n = 200):

   | Days since release | `mean3` / reference, L = 10 km | L = 50 km | L = 100 km | S1 at 40–45 km, L = 100 km (cm/s) |
   |---|---|---|---|---|
   | 0 | no pairs | 0.85 | 0.61 | −0.05 |
   | 1–5 | no pairs in some bins | 0.44 | 1.16 | 0.9 |
   | 5–10 | −7.8 | −1.65 | 0.97 | 1.5 |
   | 10–25 | −7.1 | −1.02 | −0.32 | 1.0 |
   | 25–50 | −2.4 | −0.59 | 0.02 | 0.7 |
   | 50–100 | −0.5 | 0.25 | 0.42 | 0.5 |
   | 100–200 | 0.3 | 0.55 | 0.62 | 0.35 |
   | 200–400 | 1.1 | 0.81 | 0.83 | 0.17 |
   | 400–1095 | 0.83 | 0.88 | 0.90 | 0.05 |

   - On day 0 the positions are random and unrelated to the flow: S1 is
     zero and the value is near the reference (one day; noisy). So the
     machinery is right.
   - Then the pairs separate. S1 rises to 1–3.6 cm/s (rms duL is about
     5 cm/s) and `duL3_c` turns negative, even though it removes S1.
   - The value returns to 0.85–0.9 of the reference only after 200–400
     days. The last 10–15% may be the same low bias as for the gliders.
   - n = 30 gives the same curve, with more noise. More drifters do not
     help.
   - I have not identified why the sign is negative. The raw S3 would err
     the other way: 3 S1 S2 is about ten times the true signal at 10–25 d.
   - This is the "Lagrangian bias" of question 10, and it is the main
     effect, not a correction.

2. **The pairs in 15–70 km are concentrated in the biased period.**
   Pairs per day in 15–70 km, mean over surveys:

   | Design | Day 0 | 25 | 50 | 100 | 182 | 365 | 730 | 1094 |
   |---|---|---|---|---|---|---|---|---|
   | L = 10 km, n = 200 | 0 | 7764 | 7757 | 5227 | 2182 | 489 | 180 | 112 |
   | L = 50 km, n = 200 | 15 609 | 8352 | 5447 | 2966 | 1316 | 403 | 162 | 108 |
   | L = 100 km, n = 200 | 13 612 | 5737 | 3661 | 1983 | 937 | 355 | 157 | 103 |
   | L = 100 km, n = 30 | 300 | 127 | 82 | 45 | 22 | 7.5 | 3.6 | 2.2 |

   - The rms distance from the release point is 100 km at day 25, 200 km
     at day 100, 400 km at 1 yr and 700 km at 3 yr, for every box size.
     With unwrapped positions the cloud keeps growing past the size of the
     domain, so the pair counts never level off (my round-1 estimate of
     107 per day for 121 drifters was wrong for that reason).
   - After 100 days the seeding box no longer matters.

3. **The sign test, as specified, does not work for these surveys.**
   `mean3`, one-sided 95%, 25-day batches, no pair rule. Each cell:
   positive established / negative reported with the pooled value, then
   positive established with the mean of the batch values.

   | Design | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
   |---|---|---|---|---|---|
   | L = 100, n = 30 | 0.05 / 0.03, 0.05 | 0.10 / 0.06, 0.09 | 0.10 / 0.02, 0.08 | no error bar | no error bar |
   | L = 100, n = 50 | 0.09 / 0.04, 0.05 | 0.12 / 0.06, 0.05 | 0.24 / 0.08, 0.23 | 0.16 / 0.07, 0.18 | 0.04 / 0.00, 0.08 |
   | L = 100, n = 100 | 0.10 / 0.06, 0.05 | 0.20 / 0.08, 0.11 | 0.31 / 0.15, 0.32 | 0.40 / 0.16, 0.66 | 0.37 / 0.17, 0.90 |
   | L = 100, n = 200 | 0.10 / 0.07, 0.06 | 0.22 / 0.12, 0.12 | 0.31 / 0.22, 0.43 | 0.41 / 0.26, 0.88 | 0.49 / 0.28, 0.97 |
   | L = 50, n = 200 | 0.09 / 0.21, 0.00 | 0.14 / 0.29, 0.03 | 0.18 / 0.43, 0.17 | 0.24 / 0.46, 0.60 | 0.26 / 0.48, 0.85 |
   | L = 10, n = 200 | 0.02 / 0.11, 0.00 | 0.03 / 0.21, 0.01 | 0.08 / 0.28, 0.04 | 0.11 / 0.35, 0.24 | 0.16 / 0.36, 0.37 |

   - *Pooled value.* No design reaches 0.90. The wrong sign is reported
     at "95%" in up to 28% of surveys from a 100 km box and up to 48% from
     a 50 km box. For gliders this rate was ≤ 0.02.
   - Two causes. The pooled mean is biased (finding 1): 0.23 of the
     reference after 3 yr for L = 100 km, and negative for L = 10 and
     50 km at every length. And the error bar is too small: for L = 100,
     n = 200 the batch-means standard error is 7.1 (100 d) and 1.7 (3 yr)
     × 10⁻⁶, while the pooled values scatter by 17 and 9.0 × 10⁻⁶ from
     survey to survey. The pooled value is set by the first weeks; the
     error bar is set by all K batches equally.
   - That scatter barely depends on n (22 → 17 × 10⁻⁶ from 30 to 200
     drifters at 100 d): it is the flow in the release region, not the
     number of pairs.
   - *Mean of the batch values.* Each batch counts once, so the late,
     unbiased batches dominate long surveys. It reaches 0.90 only at 3 yr
     with n ≥ 100 from a 100 km box. Its error bar matches its scatter at
     2–3 yr but is too small at 100 d (7.1 against 11.5 × 10⁻⁶).
   - The batches are not alike (the value drifts with time since
     release), so the batch-means error rests on an assumption that fails
     here.

4. **The 100-pair rule fails for almost every long survey.** Fraction of
   surveys with a 15–70 km bin under 100 pairs in some batch:

   | Design | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
   |---|---|---|---|---|---|
   | L = 100, n = 30 | 0.79 | 0.99 | 1.00 | 1.00 | 1.00 |
   | L = 100, n = 50 | 0.01 | 0.67 | 1.00 | 1.00 | 1.00 |
   | L = 100, n = 100 | 0.00 | 0.00 | 0.66 | 1.00 | 1.00 |
   | L = 100, n = 200 | 0.00 | 0.00 | 0.00 | 0.12 | 0.93 |
   | L = 10, n = 200 | 0.45 | 0.43 | 0.41 | 0.46 | 0.85 |

   - With n = 30 some batch has an *empty* bin in 98–100% of the 2 and
     3 yr surveys, so there is no error bar at all.
   - In a 10 km box no pair is in 15–70 km on day 0, and 36–39% of the
     n = 200 surveys have an empty bin in the first batch.

5. **Julia.** I could not find out whether it works: `profx` does not
   resolve from the laptop, and Julia is not installed here.
   - Drifters do not interact, so one Julia run per release day can carry
     every box and every drifter count at once. The job is a handful of
     long runs, not thousands of surveys. I expect hours at most, but I
     have no timing.
   - `deploy_drifters` only makes a square lattice in one box. Many boxes
     in one run, or 30 or 50 drifters, need a small addition to
     `qg_drifters.jl` (a list of start positions).
   - The model velocity at the positions (your Q7) is sampled in Python in
     either case.

**Not checked.**
- Julia against numpy over more than one day, and Julia itself on `profx`.
- A regular grid instead of random positions.
- Whether the bias of finding 1 depends on the release day or place
  beyond the 100 surveys, and its cause.
- `eps` (in the log; it behaves as `mean3`) and the 99% level.
- The surveys of one release day share the domain after a few months, so
  the 100 surveys are fewer than 100 independent ones at 2–3 yr.

#### Questions for JXP, round 2

1. **Seeding pattern.** I read "grids of 10 km, 50 km and 100 km" as the
   side of the seeding box. Correct? And 30, 50 and 200 are not squares.
   Options:
   - (a) Uniform random positions in the box, as in the pilot. Simple, and
     any n works. My suggestion.
   - (b) The nearest lattice: 5 × 6, 7 × 7, 10 × 10, 14 × 14 (30, 49, 100,
     196).
   - (c) Something closer to a ship track that you have in mind.

   Note that 200 drifters in a 10 km box are 0.7 km apart, under the model
   grid (3.9 km). Their first days are set by the interpolation.

>A. Let use do (b).  This is about what a ship would provide

2. **The bias (finding 1) changes the question.** Under your choices the
   pooled value answers "no deployment of ≤ 200 drifters in ≤ 100 km
   establishes the sign, and many report the wrong one". Is that the
   result to produce, or do you want a design that tries to get around
   the bias? Options:
   - (a) Produce exactly this, with the bias against time since release as
     a main product. My suggestion for a first pass: it is cheap and it is
     what a real release would give.
   - (b) Also test "discard the first D days" (D = 100, 200 d?). The
     pilot says this leaves few pairs: 2000 a day at D = 100 for n = 200,
     45 a day for n = 30.
   - (c) Reconsider re-seeding (round-1 Q5b). It adds pairs, but each new
     release brings its own biased period, so I do not expect it to help.
    
>A. (a).  The results will come as may

3. **Which value leads?** You chose the pooled value. The pilot shows its
   error bar is 2 to 5 times too small and that it reports the wrong sign
   in up to half the surveys. Options:
   - (a) Keep the pooled value as the lead and report the failure.
   - (b) Lead with the mean of the batch values, which is at least
     consistent with its error bar at long T, and show the pooled value
     beside it. My suggestion.
   - (c) Batches of equal pair count instead of equal time. Then pooled
     and batch-mean nearly agree, but the batches cover very unequal time
     spans and the late ones may be too few. Not tested.

>A. (a), but be sure to report both

4. **The 100-pair rule.** Kept as it is, every survey of 2 yr or more is
   under-sampled (finding 4). Options:
   - (a) Keep it, and report long surveys as indeterminate.
   - (b) Drop it. A survey is indeterminate only if a batch has an empty
     bin. Record `f_under` anyway. My suggestion.
   - (c) Lengthen the batches for long surveys (for example 100 d).

>A. (a).  I expect we will have sufficient statistics for bins with <70km 

5. **Do you still want 2 and 3 yr?** By 1 yr the cloud is 400 km in rms
   radius and by 3 yr 700 km, in a 1000 km periodic domain. Those late
   pairs are what carries the batch-mean result to 0.9, and no ocean
   deployment looks like that. Default: run all five lengths as you
   asked, and flag T ≥ 1 yr as a property of the model domain.

>A. Let's do them all.  We can choose to ignore the longer duration runs

6. **Releases and boxes.** Default:
   - Box centres on the centres of the 100 Eulerian 100 km tiles, for all
     three seeding sizes.
   - Releases every 100 days through the record, each followed for as long
     as the record allows up to 3 yr; a survey of length T is the first T
     days of a release. That gives 53 releases for 100 d and 43 for 3 yr,
     but the long surveys overlap in time, so they are not independent.
   - Alternative: non-overlapping releases only (4 for 3 yr, as in the
     pilot). Fewer surveys, cleaner counting.

   Which do you prefer? And is the pairing with the Eulerian table still
   wanted, given that the drifters leave the tile within weeks?

>A. Yes on box centers and let's try release every 100 days 

7. **Julia, next step.** Proposal: the first coding prompt, on `profx`,
   (i) checks that Julia and Drifters.jl run, (ii) adds start positions
   from a list to `qg_drifters.jl`, (iii) times one 3 yr release with all
   boxes, and (iv) compares its statistics with the numpy advector on the
   same release (dispersion, pairs per day, the table of finding 1). Then
   you choose. If Julia does not run, numpy is the fallback. Agreed?

>A. I agree

8. **Anything to add to the products?** Default: the rates table (both
   estimates, 95% and 99%), the bias against time since release
   (finding 1) for `mean3`, `eps`, S1 and S2, pairs per day (finding 2),
   and the ratio to full sampling per design. No figures until you ask.

>A. This is good.  But do include a prompt that generates figures similar to those for the glider analysis.

### Prep, round 3

*Claude Fable 5.2 (2026-12-25), on the laptop, executing Prep prompt 2.
Code: `Analysis/py/qg_drifter_pilot.py`, now with a `lattice` option; log
`Analysis/Outputs/qg_drifter_pilot_lattice.log` and tables
`qg_drifter_pilot_lattice_*.csv`. No prompts are written yet. Answer below
each question with `>A.`; a bare "ok" accepts the default.*

#### The design, as now decided

| Item | Decision | Source |
|---|---|---|
| Sign test | `mean3` leading, `eps` beside it; 15–70 km; 25-day batches; one-sided 95% and 99%; `P_min` = 0.90 | R1-Q1 |
| Seeding boxes | 10, 50, 100 km, centred on the 100 Eulerian 100 km tiles | R1-Q3, R2-Q6 |
| Drifters | Lattices 5 × 6, 7 × 7, 10 × 10, 14 × 14 (30, 49, 100, 196) | R2-Q1 |
| Survey lengths | 100 d, 182 d, 1, 2, 3 yr; the first T days of one release | R1-Q4, R1-Q5 |
| Releases | Every 100 days | R2-Q6 |
| Pairs | Same day, distinct drifters, all pairs wherever the drifters go; unwrapped positions, plain separations; 5 km bins to 250 km | R1-Q2, Q7, Q8 |
| Velocity | Model velocity at the daily position | R1-Q7 |
| Lead value | Pooled over the survey; the mean of the batch values beside it, and their difference | R1-Q9, R2-Q3 |
| Under-sampling | The 100-pair rule is kept: a survey with a 15–70 km bin under 100 pairs in any batch is indeterminate | R2-Q4 |
| Bias | Whatever it is, it is reported; no design tries to avoid it | R2-Q2 |
| Advector | Julia if it runs and is not too slow, decided after a test on `profx`; numpy otherwise | R1-Q6, R2-Q7 |
| Who | Opus 5.6 on `profx`, `ocean14`, `nohup`, 10 processes | R1-Q11 |

#### The pilot again, with lattices

Same 100 surveys per design as in round 2, lattice seeding instead of
random positions. 96 s.

- The picture is unchanged. `mean3` over the reference, all surveys
  pooled, n = 196: −7 (10 km), −1.1 (50 km) and −0.1 (100 km) at 10–25
  days; 0.87–0.91 beyond 400 days for all three.
- Positive established / negative reported with the pooled value (95%, no
  pair rule), then positive established with the mean of batch values:

  | Design | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
  |---|---|---|---|---|---|
  | L = 100, n = 196 | 0.13 / 0.08, 0.10 | 0.25 / 0.08, 0.18 | 0.34 / 0.12, 0.59 | 0.41 / 0.17, 0.92 | 0.44 / 0.16, 0.99 |
  | L = 50, n = 196 | 0.07 / 0.18, 0.01 | 0.12 / 0.29, 0.03 | 0.17 / 0.40, 0.18 | 0.24 / 0.47, 0.64 | 0.25 / 0.48, 0.83 |
  | L = 10, n = 196 | 0.03 / 0.12, 0.01 | 0.06 / 0.20, 0.00 | 0.09 / 0.26, 0.03 | 0.12 / 0.36, 0.20 | 0.14 / 0.37, 0.38 |

- *Your answer to R2-Q4* ("sufficient statistics below 70 km"). The pilot
  does not bear this out for long surveys. The bin that fails is
  15–20 km, late in the survey: with 196 drifters it receives 4 pairs a
  day at 3 yr, with 30 drifters 0.1–0.2. Fraction of surveys that fail
  the rule, L = 100 km:

  | n | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
  |---|---|---|---|---|---|
  | 30 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 |
  | 49 | 0.06 | 0.85 | 1.00 | 1.00 | 1.00 |
  | 100 | 0.00 | 0.00 | 0.58 | 1.00 | 1.00 |
  | 196 | 0.00 | 0.00 | 0.00 | 0.15 | 0.95 |

  With the rule the best cell of the lead result is 0.34 (L = 100 km,
  n = 196, 1 yr). I keep the rule, as you decided, and tabulate every
  rate with and without it, as the glider tables did.
- A lattice effect: the 5 × 6 lattice on a 100 km box has spacings of 20
  and 25 km, so the 15–20 km bin starts empty and fills only as the
  drifters move.

#### Size of the production (estimates by hand)

- Drifters per release: 100 tiles × 3 boxes × 375 = 112 500.
- Releases: 53, each followed for up to 3 yr: 5.9 × 10⁹ drifter-days.
- numpy: the pilot costs 3 μs per drifter-day and process, pair sums
  included. That is about 5 core-hours, or under an hour on 10 processes.
- Julia: unknown until timed.
- Level-0 (pair sums per release, tile, design, day and bin): 1.3 × 10¹⁰
  numbers. 100 GB as float64, 50 GB as float32.
- Trajectories would be 47 GB as float32. I would not keep them, except
  for the one release used to compare Julia with numpy and for the track
  figure.

#### Questions for JXP, round 3

1. **Lattice details.** Default: the lattice spans the whole side of the
   box, with the outer drifters on its edge (as the paper's 11 × 11 on
   100 km); 5 × 6 has 6 along x; designs are labelled by their true
   counts, 30, 49, 100 and 196. Ok?

>A.  Yes, that is fine

2. **Release days.** Default: day 7200 − 100 k (k = 1 … 53), not
   1825 + 100 k. Then each 100-day survey coincides with a window of the
   Eulerian table, and its tile's fully sampled value is at hand. Numbers
   of releases: 53 (100 d), 52 (182 d), 50 (1 yr), 46 (2 yr), 43 (3 yr),
   each times 100 tiles. The long surveys overlap in time and share the
   domain, so I will also give every rate per release day, to show its
   real scatter. Ok?

>A. Yes

3. **Level-0 size.** Default: daily pair sums in all fifty 5 km bins,
   float32, about 50 GB in `$OS_DATA/QG/DrifterSF/` on `profx`.
   Alternative: bins to 100 km only, about 20 GB; the figures then stop at
   100 km. Which?

>A. 50Gb is fine; do that

4. **Rule for choosing the advector.** Default: Julia if (i) it runs on
   `profx`, (ii) the timing test projects the whole job at two days or
   less on 10 processes, and (iii) its statistics agree with numpy on the
   test release within the scatter between tiles. Otherwise numpy. In
   both cases the coding stops after the test and reports to you before
   the production run. Ok?

>A. Yes, that is ok

5. **Figures.** Default, following the glider set:
   - `fig_drifter_sign`: rate of positive (and of negative) against n and
     T, one panel per seeding box, both estimates.
   - `fig_drifter_ensemble`: `duL3_c`(r) of the surveys against the truth,
     seeding box × T.
   - `fig_drifter_vs_full`: drifter rates beside full sampling and
     gliders.
   - `fig_drifter_paircounts`: pairs in 15–70 km against time since
     release.
   - `fig_drifter_tracks`: one release, positions at a few times.
   - New, `fig_drifter_bias`: `mean3` over the reference, and S1, against
     time since release.

   Anything to add or drop?

>A.  These look good

6. **Outline of the prompts** (to be written when you ask):
   - C1. Julia on `profx`: check, start positions from a list, time one
     3 yr release, compare with numpy. Stop and report.
   - C2. The engine, `qg_drifter_sf.py`: seeding, advection (as chosen),
     velocity sampling, pair sums, Level-0 files, restartable driver.
     Checks: day 0 against full sampling of the same tile and day; runs A
     and B of the inventory; the pilot's numbers.
   - C3. The production run.
   - C4. Tables, `qg_drifter_howbig.py`: realizations, rates (both
     estimates, with and without the pair rule, 95% and 99%, per release
     day), bias and pairs against time since release, ratio to full
     sampling.
   - C5. Figures, `figs_drifter_howbig.py`.
   - C6. Summary of results in this document.

   Ok, or a different split?

>A. That is a good line up

## Q&A / Results

### Execution 1 (2026-12-25, Opus 5.6 on `profx`): Julia against numpy

*Code: `Analysis/py/qg_drifter_julia.py`, `run_drifters_list` in
`QG/jl/qg_drifters.jl`, `QG/jl/run_drifters_list_cli.jl`. Log:
`Analysis/Outputs/qg_drifter_julia.log`; tables
`qg_drifter_julia_{ages,surveys}.csv`.*

**Recommendation: Julia.** All three conditions of the decision rule
(R3-Q4) are met:

| Condition | Answer | Measured |
|---|---|---|
| (i) It runs | Yes | Julia 1.12.5; Drifters 0.6.14, MeshArrays 0.5.5, NCDatasets 0.14.14 load |
| (ii) Whole job in two days or less on 10 processes | Yes | 13 h (12–18 h over all timings) |
| (iii) Agrees with numpy within the scatter between tiles | Yes | No unpaired difference beyond 3 standard errors |

numpy would give the same statistics in about 1 h (advection only). The
rule prefers Julia, and the choice is yours (question 1 below).

**J1. The new function reproduces run A exactly.** All 121 drifters are
identical to the last bit on all 101 days.

**J2. Timing** (30 days from r = 5100; compilation excluded).

| Drifters | Run as | μs per drifter-day | Peak memory |
|---|---|---|---|
| 1 125 | 1 process, 1 thread | 50 | 1.4 GB |
| 11 250 | 1 process, 1 thread | 68 | 1.9 GB |
| 112 500 | 1 process, 1 thread | 68 | 7.5 GB |
| 112 500 | 1 process, 10 threads | 18 (wall) | 7.5 GB |
| 112 500 | 10 processes at once, 1 thread each | 77 per process | not reported |

- The cost is linear from 11 250 drifters up; the smallest run is cheaper.
- Julia uses one core unless started with `-t`. Ten threads are 3.8 times
  faster than one, so one single-threaded process per release is the
  better use of ten cores.
- Whole job: 5.91 × 10⁹ drifter-days, 13.1 h with ten at once. An earlier
  run of the same test, on a busier machine and partly beside N1, gave
  17.7 h; J3 gives 14.7 h. `profx` is shared, so expect 12–18 h.

**J3. Test release, Julia.** All 100 tiles (112 500 drifters), 1095 days.
The drifters were shared over 10 processes: 18 min for the slowest, 2.9 h
summed. Sharing them does not change the result (1125 drifters, 30 days:
identical to the last bit).

**N1. Test release, numpy.** 617 s on one core, 5.0 μs per drifter-day.
Whole job: 0.9 h on 10 processes, if ten at once run as fast as one (not
measured).

**J4. The two advectors give the same statistics.**

- *Tracks.* Position difference (km):

  | Day | 1 | 2 | 5 | 10 | 25 |
  |---|---|---|---|---|---|
  | median | 0.091 | 0.126 | 0.24 | 0.44 | 1.1 |
  | 95% | 0.50 | 0.74 | 1.3 | 2.5 | 9.1 |

  The 0.09 km after one day is the expected value. It comes from the
  interpolation: Drifters.jl takes u linear in x but constant in y within
  a grid cell (v the other way round); numpy is bilinear in both.
- *Pooled `mean3` of the surveys*, 10⁻⁶ (m/s)³, mean (sd) over the 100
  tiles, n = 196 (n = 30 is in the log):

  | Box | T | Julia | numpy | Difference / its standard error |
  |---|---|---|---|---|
  | 10 km | 100 d (97 tiles) | −8.82 (43.5) | −8.59 (43.6) | −0.04 |
  | 10 km | 3 yr | 0.98 (27.4) | 0.77 (27.8) | 0.05 |
  | 50 km | 100 d | −4.65 (30.8) | −4.12 (30.6) | −0.12 |
  | 50 km | 3 yr | 1.99 (23.1) | 1.86 (23.0) | 0.04 |
  | 100 km | 100 d | 4.37 (15.3) | 4.60 (15.3) | −0.11 |
  | 100 km | 3 yr | 5.43 (10.4) | 5.24 (10.6) | 0.13 |

  Tile by tile the two correlate at 0.97–1.00 for n = 196 and 0.84–0.97
  for n = 30.
- *`mean3` over the reference, by time since release* (n = 196; Julia /
  numpy):

  | Days | 10 km | 50 km | 100 km |
  |---|---|---|---|
  | 5–10 | −0.94 / −1.03 | 0.60 / 0.64 | 1.54 / 1.53 |
  | 10–25 | −3.07 / −3.01 | −0.89 / −0.91 | 0.11 / 0.16 |
  | 25–50 | −0.62 / −0.58 | 0.32 / 0.33 | 0.18 / 0.22 |
  | 100–150 | 0.28 / 0.22 | 0.28 / 0.22 | 0.31 / 0.33 |
  | 400–600 | 0.75 / 0.78 | 0.80 / 0.82 | 0.82 / 0.82 |
  | 800–1095 | 0.95 / 0.93 | 0.95 / 1.02 | 1.01 / 0.95 |

- *All comparisons, by size of the difference in standard errors:*

  | Quantity | Entries | Within 2 | 2–3 | Beyond 3 |
  |---|---|---|---|---|
  | rms distance from release centre | 27 | 27 | 0 | 0 |
  | Pairs per day in 15–70 km | 108 | 107 | 1 | 0 |
  | Age classes, `mean3` | 38 | 38 | 0 | 0 |
  | Age classes, S1 at 40–45 km | 39 | 39 | 0 | 0 |
  | Age classes, S2 at 40–45 km | 39 | 38 | 1 | 0 |
  | Survey `mean3` | 30 | 30 | 0 | 0 |

- *This test is lenient.* Both advectors start from the same points in the
  same flow, so their tile values move together and the prescribed
  (unpaired) standard error is too large for their difference. I added the
  test with tiles paired: of 146 entries (age classes and surveys), 138
  are within 2, 7 at 2–3 and 1 beyond 3. The one beyond 3 is S2 at
  400–600 d, 100 km box: Julia 3% lower (2.63 against 2.71 × 10⁻³
  (m/s)²). The 50 km box differs the same way there (2%), the 10 km box
  does not. I read it as chance, but one release cannot settle it.

**Two things to know for prompt 2.**
- Tiles at the domain edge have lattice points at exactly 1000 km, which
  Julia saves as 0. `unwrap` therefore takes the true start positions;
  without them those drifters would sit 1000 km from their own lattice.
- This release is not the pilot's average: for the 100 km box and 100 d it
  gives 4.4 × 10⁻⁶, the four pilot releases 0.8 × 10⁻⁶. The release day
  matters much more than the advector.

**Question for JXP**

1. Which advector for prompt 2 and the production run: `julia` (my
   recommendation by your rule; about 13 h) or `numpy` (about 1 h, same
   statistics)?

>A. Use the `julia` advector.

### Execution 2 (2026-12-25, Opus 5.6 on `profx`): the engine and its checks

*Code: `Analysis/py/qg_drifter_sf.py`, `qg_drifter_sf_m1_note.py`. Log:
`Analysis/Outputs/qg_drifter_sf_checks.log`; tables
`qg_drifter_sf_{ages,pairs,under}.csv`. Advector: `julia`, as you chose.*

**Three checks pass; E2 and E3 fail against their stated limits.** I
changed neither the limits nor the engine. I think both failures come from
the limits and not from errors in the engine. Please judge (questions 1
and 2).

| Check | Result | Main numbers |
|---|---|---|
| E1. Pair engine against the inventory | **PASS** | All counts, `mean3` and `eps` as given in the prompt, runs A and B; 1.2e-13 relative to the inventory's own loop |
| E2. Day 0 against full sampling | **FAIL** | S2 ratio 0.838–1.020 per bin (expected 0.95–1.0 in every bin); the other parts are as expected |
| E3. The pilot, reproduced | **FAIL** | Positions agree (6.7e-11 km after 25 days; limit 1e-3 km); `mean3` differs by up to 4.9e-3 relative (limit 1e-3) |
| E4. Determinism | **PASS** | k = 53 advected by one and by eight Julia processes: sums identical to the last bit |
| E5. Three surveys by a double loop | **PASS** | Counts identical in all bins; sums to 8.4e-13 relative (limit 1e-10) |

**E2: what fails and why.** Lattice over full sampling, 5300 tile-days.
"Mean r alone" is the ratio expected only because the pairs of the lattice
have another mean separation within the bin.

| Bin (km) | S2 ratio | Mean r, lattice / full (km) | Mean r alone |
|---|---|---|---|
| 15–20 | **0.838** | 16.56 / 17.98 | 0.873 |
| 20–25 | 0.993 | 23.36 / 23.01 | 1.022 |
| 25–30 | 0.983 | 27.74 / 27.53 | 1.010 |
| 30–35 | 0.980 | 32.53 / 32.48 | 1.002 |
| 35–40 | **1.020** | 38.77 / 37.56 | 1.042 |
| 40–45 | 0.992 | 43.15 / 42.73 | 1.012 |
| 45–50 | 0.990 | 47.84 / 47.52 | 1.007 |
| 50–55 | **1.002** | 53.38 / 52.40 | 1.019 |
| 55–60 | 0.969 | 56.65 / 57.62 | 0.984 |
| 60–65 | 0.975 | 61.84 / 62.67 | 0.989 |
| 65–70 | 0.986 | 67.52 / 67.47 | 1.000 |

- On day 0 a regular lattice has only a few distinct separations per bin.
  With that effect divided out, all bins lie at 0.959–0.986 (mean 0.978),
  inside the expected range.
- The other parts are as expected: S1/√S2 = −0.00001 ± 0.00004; `duL3_c`
  ratio 0.952 ± 0.010 (expected 0.85–1.0); correlation 0.977.

**E3: what fails and why.**
- 9 of the 300 surveys differ by more than 1e-3 (five with n = 30, four
  with n = 49).
- On day 0, 190 lattice pairs lie exactly on a 5 km bin edge, and round-off
  in the start positions decides their bin. On the later days compared, no
  pair changes bin.
- Without day 0 all 300 surveys agree to 6.7e-11.
- It is not chaotic growth: the tracks still agree to 2.4e-8 km on day 99.
- Neither bin is more correct than the other. It affects only n = 30 and
  49, on one day.

**M1. Time and memory.**

| Release | Days | Julia | Sampling and pair sums | Peak memory |
|---|---|---|---|---|
| k = 53, one process | 1095 | 7330 s | 426 s | Julia 9.5 GB, Python 6.2 GB |
| k = 21 | 1095 | 10 611 s (prompt 1, summed over ten processes) | 673 s (summed over eight) | Python 6.2 GB (parent) |

- Production on 10 processes: **11 h** at this run's Julia speed
  (59.6 μs per drifter-day), **14 h** at the speed with ten at once
  (76.8 μs, prompt 1). Pair sums are 0.9 h of that. File writing is not
  included.
- *k = 53 is not a 100-day release.* Prompt 2 says "k = 53 (100 days)", but
  by the design (r = 7200 − 100 k) k = 53 starts on day 1900 and runs 1095
  days; the 100-day release is k = 1. I copied the label, so the M1 line
  first printed in the log is wrong ("100 days", "4.26 s per day"); the
  correction (0.39 s per day) is at the end of the log and in the code.
  E4 is therefore a longer test than planned.

**M2. Release k = 21 (100 tiles) beside the pilot (4 releases × 25 boxes).**
Findings 1, 2 and 4 of the pilot hold: the bias, the pair counts and
the failing 100-pair rule. The full tables are in the log.

*a) `mean3` over the reference by time since release* (n = 196; k = 21 with
jackknife standard error | pilot):

| Days | 10 km | 50 km | 100 km |
|---|---|---|---|
| 5–10 | −0.94 (3.08) \| −7.14 | 0.60 (0.90) \| −1.33 | 1.54 (0.41) \| 1.10 |
| 10–25 | −3.07 (1.72) \| −6.85 | −0.89 (0.56) \| −1.14 | 0.11 (0.29) \| −0.10 |
| 25–50 | −0.62 (1.03) \| −2.27 | 0.32 (0.41) \| −0.44 | 0.18 (0.23) \| −0.00 |
| 50–75 | −0.07 (0.59) \| −0.72 | 0.25 (0.26) \| 0.29 | 0.86 (0.15) \| 0.49 |
| 100–150 | 0.28 (0.30) \| 0.72 | 0.28 (0.14) \| 0.57 | 0.31 (0.10) \| 0.67 |
| 200–300 | 0.68 (0.27) \| 1.27 | 0.63 (0.07) \| 0.76 | 0.68 (0.05) \| 0.79 |
| 400–600 | 0.75 (0.03) \| 0.83 | 0.80 (0.03) \| 0.87 | 0.82 (0.03) \| 0.91 |
| 800–1095 | 0.95 (0.03) \| 0.91 | 0.95 (0.04) \| 0.88 | 1.01 (0.03) \| 0.87 |

S1 at 40–45 km (100 km box) falls from 1.36 cm/s at 5–10 d to 0.37 at
100–150 d and 0.07 at 400–600 d (pilot 1.36, 0.36, 0.06). The ratios agree
with those of prompt 1 (same trajectories, the pilot's pair code) to
1.6e-14.

*b) Pairs per day in 15–70 km*, n = 196 (k = 21 | pilot):

| Day | 10 km | 50 km | 100 km |
|---|---|---|---|
| 0 | 0 \| 0 | 15 750 \| 15 750 | 12 408 \| 12 408 |
| 10 | 5399 \| 5519 | 11 343 \| 11 306 | 8082 \| 8061 |
| 25 | 6643 \| 7738 | 7913 \| 7796 | 5200 \| 5260 |
| 100 | 4616 \| 4847 | 2476 \| 2680 | 1714 \| 1799 |
| 365 | 501 \| 478 | 365 \| 376 | 332 \| 336 |
| 1094 | 105 \| 105 | 100 \| 100 | 99 \| 97 |

*c) Fraction of surveys failing the 100-pair rule* (k = 21 | pilot):

| Box | n | 100 d | 182 d | 365 d | 730 d | 1095 d |
|---|---|---|---|---|---|---|
| 10 km | 30 | 0.87 \| 0.85 | 0.99 \| 0.97 | 1 \| 1 | 1 \| 1 | 1 \| 1 |
| 10 km | 49 | 0.63 \| 0.54 | 0.66 \| 0.64 | 1.00 \| 0.99 | 1 \| 1 | 1 \| 1 |
| 10 km | 100 | 0.55 \| 0.46 | 0.53 \| 0.42 | 0.70 \| 0.60 | 1 \| 1 | 1 \| 1 |
| 10 km | 196 | 0.51 \| 0.42 | 0.48 \| 0.38 | 0.47 \| 0.37 | 0.49 \| 0.44 | 0.97 \| 0.95 |
| 50 km | 30 | 0.74 \| 0.61 | 0.99 \| 0.99 | 1 \| 1 | 1 \| 1 | 1 \| 1 |
| 50 km | 49 | 0.02 \| 0.01 | 0.60 \| 0.54 | 1 \| 1 | 1 \| 1 | 1 \| 1 |
| 50 km | 100 | 0 \| 0 | 0 \| 0 | 0.55 \| 0.45 | 1 \| 1 | 1 \| 1 |
| 50 km | 196 | 0 \| 0 | 0 \| 0 | 0 \| 0 | 0.10 \| 0.09 | 0.94 \| 0.94 |
| 100 km | 30 | 0.92 \| 0.94 | 1 \| 1 | 1 \| 1 | 1 \| 1 | 1 \| 1 |
| 100 km | 49 | 0.09 \| 0.06 | 0.87 \| 0.85 | 1 \| 1 | 1 \| 1 | 1 \| 1 |
| 100 km | 100 | 0 \| 0 | 0 \| 0 | 0.64 \| 0.58 | 1 \| 1 | 1 \| 1 |
| 100 km | 196 | 0 \| 0 | 0 \| 0 | 0 \| 0 | 0.08 \| 0.15 | 0.97 \| 0.95 |

So most designs will count as indeterminate at 2 and 3 yr in the
production, as the pilot warned.

**Questions for JXP**

1. Do you accept E2 and E3 as explained and approve the production run
   (prompt 3)? I recommend yes.

>A.  Yes

2. Day-0 pairs exactly on a bin edge: leave them to round-off (my
   recommendation; the pooled `mean3` moved by at most 0.5%, for n = 30
   and 49 only), or fix the bin with a small tolerance, which changes the
   engine?

>A. Leave them to round-off.

3. Prompt 3 tests `--k 52 53` with 1 and with 10 processes before the
   launch. Both are 1095-day releases, about 2.2 h each on one process.
   May I use k = 1 and 2 (100 and 200 days) instead? I recommend yes; it
   tests the same code in far less time.

>A.  Use your Recommendation.

### Execution 3 (2026-12-26, Opus 5.6 on `profx`): the production run, launched

*Code: the production driver in `Analysis/py/qg_drifter_sf.py` (`run`,
`write_release`, `pretest`); `Analysis/nohup_qg_drifter_sf.sh`.*

**Finished 2026-12-27 05:51: 53 releases done, 0 failed, 12.5 h.** 53 files,
31 GB in all. The pair counts of k = 1, 2, 21 and 53 equal those of the
earlier tests. The contents of the other files have not been checked yet
(prompt 4 does that first). The launch note below is kept as written.

**The job is running.** Launched 2026-12-26 17:21, process id 1162488, log
`Analysis/Outputs/qg_drifter_sf_run.log`. Expected end: 04:30–08:00 on
2026-12-27 (11–14 h from M1, plus file writing). To check it: the log should
end with `53 releases done, 0 failed`. If it stops early, run
`nohup_qg_drifter_sf.sh` again; finished releases are skipped (this starts
a new log, so copy the old one first).

**Tests before the launch: all pass**
(`Outputs/qg_drifter_sf_pretest.log`).

| Test | Result |
|---|---|
| k = 1 and 2 with 1 and with 10 processes | Files identical (all variables, coordinates and attributes but the creation time) |
| k = 21 from its file against the 30 survey values of prompt 1 | Mean and scatter agree to 7.7e-9 of the scatter (limit 1e-5) |
| Second call | Skips the finished release |

- *One stop on the way.* The first pretest stopped in the k = 21
  comparison, before any number was compared. The fault was in my test: it
  counted the tiles valid for Julia (98 for 10 km, n = 196, 100 d), while
  the table of prompt 1 uses the tiles valid for both Julia and numpy (97).
  I corrected the choice of tiles; the limit and the production code are
  unchanged.
- *Timing.* k = 1: 865 s and 834 s (1 and 10 processes); k = 2: 1622 s and
  1639 s. That is somewhat slower per day than k = 53 in M1. Only two
  releases ran in the 10-process test, so ten at once was not timed.
- *Size.* 0.67 GB for a 1095-day release, 0.06 GB for 100 days; about
  30–35 GB in all, by my estimate.

### Execution 4 (2026-12-27, Opus 5.6 on `profx`): rates, bias, comparisons

*Code: `Analysis/py/qg_drifter_howbig.py`. Log:
`Analysis/Outputs/qg_drifter_howbig.log`; tables
`qg_drifter_howbig_{realizations,rates,rates_byrelease,rates_releasescatter,mindesign,ages,pairs,paired,beside}.csv`.*

**Lead result (`mean3`, pooled, 100-pair rule, 95%): no drifter design
establishes the sign.** The best is 0.347 (68% interval 0.340–0.354): 196
drifters, 100 km box, 2 yr. The same design reports the wrong sign in 0.203
(0.197–0.209) of surveys.

- *The wrong sign is common.* From a 50 km box, 196 drifters report a
  negative cascade in 0.51 of 1 yr surveys, against 0.18 positive. More
  drifters make this worse, not better (at 182 d: 0.09 with 49, 0.38 with
  196; without the rule 0.31 and 0.38).
- *The cause is the first months after release.* `mean3` is negative or
  near zero until 50–200 days, depending on the box, and those days hold
  most of the pairs. The batch-means error does not see it: it is 0.11–0.31
  of the true scatter for n = 196 at 1 yr or longer.
- *The mean of the batches behaves much better.* `bmean` without the rule
  passes 0.90 with 196 drifters from a 100 km box: 0.942 (0.938–0.945) at
  2 yr and 0.992 (0.991–0.993) at 3 yr, with no wrong sign in either. It is
  the only design in the grid that does.
- *That is not a measurement of the box.* After 2 yr the drifters are about
  570 km (rms) from their release, so late batches sample the whole domain.
  I think this is why it exceeds full sampling of the 100 km box (0.72, 0.84).
- *With the rule, 3 yr is not usable:* 0.95–1.00 of all surveys are
  under-sampled, in every design.

**Checks.**

| Check | Result |
|---|---|
| Level 0: 53 files, 53 finished lines, no errors; pairs in every file equal the run log | **PASS** |
| K1. Rows: 292 800, 24 400 per design, no duplicates | **PASS** |
| K2. Outcome columns against `sign_outcome` | **PASS**, no difference |
| K3. The three E5 surveys by the double loop, batches included | **PASS**, 3.1e-8 relative or better (limit 1e-5) |
| K4. 100 km, n = 196, 100 d, no rule, against the pilot | 0.131 positive (pilot 0.13), 0.070 negative (0.08): within the pilot's 68% interval |

**Rates for `mean3`: positive / negative.** 4300–5300 surveys per cell; the
Wilson 68% half-width is 0.008 or less.

*Lead: `pooled`, with the rule, 95%*

| Box (km) | n | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|---|
| 10 | 30 | 0.01 / 0.03 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 10 | 49 | 0.02 / 0.10 | 0.04 / 0.10 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 10 | 100 | 0.03 / 0.14 | 0.05 / 0.19 | 0.07 / 0.18 | 0.00 / 0.00 | 0.00 / 0.00 |
| 10 | 196 | 0.03 / 0.15 | 0.06 / 0.20 | 0.10 / 0.28 | 0.14 / 0.30 | 0.02 / 0.02 |
| 50 | 30 | 0.03 / 0.04 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 50 | 49 | 0.07 / 0.19 | 0.05 / 0.09 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 50 | 100 | 0.07 / 0.22 | 0.11 / 0.36 | 0.09 / 0.20 | 0.00 / 0.00 | 0.00 / 0.00 |
| 50 | 196 | 0.07 / 0.23 | 0.11 / 0.38 | 0.18 / 0.51 | 0.21 / 0.51 | 0.01 / 0.03 |
| 100 | 30 | 0.01 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 100 | 49 | 0.11 / 0.04 | 0.03 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 100 | 100 | 0.12 / 0.06 | 0.20 / 0.09 | 0.09 / 0.03 | 0.00 / 0.00 | 0.00 / 0.00 |
| 100 | 196 | 0.13 / 0.07 | 0.22 / 0.12 | 0.32 / 0.20 | 0.35 / 0.20 | 0.01 / 0.01 |

*`pooled`, without the rule, 95%*

| Box (km) | n | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|---|
| 10 | 30 | 0.03 / 0.15 | 0.05 / 0.20 | 0.07 / 0.20 | 0.01 / 0.01 | 0.00 / 0.00 |
| 10 | 49 | 0.04 / 0.15 | 0.06 / 0.21 | 0.10 / 0.28 | 0.08 / 0.19 | 0.02 / 0.04 |
| 10 | 100 | 0.04 / 0.16 | 0.06 / 0.22 | 0.11 / 0.30 | 0.15 / 0.34 | 0.17 / 0.34 |
| 10 | 196 | 0.03 / 0.16 | 0.06 / 0.22 | 0.11 / 0.31 | 0.16 / 0.35 | 0.18 / 0.36 |
| 50 | 30 | 0.06 / 0.17 | 0.08 / 0.25 | 0.08 / 0.22 | 0.00 / 0.01 | 0.00 / 0.00 |
| 50 | 49 | 0.07 / 0.20 | 0.11 / 0.31 | 0.15 / 0.40 | 0.10 / 0.24 | 0.02 / 0.05 |
| 50 | 100 | 0.07 / 0.22 | 0.11 / 0.36 | 0.17 / 0.49 | 0.21 / 0.53 | 0.23 / 0.53 |
| 50 | 196 | 0.07 / 0.23 | 0.11 / 0.38 | 0.18 / 0.51 | 0.23 / 0.57 | 0.26 / 0.59 |
| 100 | 30 | 0.09 / 0.04 | 0.10 / 0.03 | 0.09 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 |
| 100 | 49 | 0.12 / 0.05 | 0.16 / 0.05 | 0.20 / 0.05 | 0.12 / 0.02 | 0.02 / 0.00 |
| 100 | 100 | 0.12 / 0.06 | 0.20 / 0.09 | 0.28 / 0.12 | 0.34 / 0.14 | 0.35 / 0.13 |
| 100 | 196 | 0.13 / 0.07 | 0.22 / 0.12 | 0.32 / 0.20 | 0.40 / 0.24 | 0.43 / 0.24 |

*`bmean`, without the rule, 95%*

| Box (km) | n | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|---|
| 10 | 30 | 0.01 / 0.04 | 0.01 / 0.06 | 0.01 / 0.03 | 0.00 / 0.00 | 0.00 / 0.00 |
| 10 | 49 | 0.00 / 0.04 | 0.01 / 0.06 | 0.02 / 0.03 | 0.05 / 0.00 | 0.02 / 0.00 |
| 10 | 100 | 0.00 / 0.04 | 0.01 / 0.05 | 0.03 / 0.02 | 0.14 / 0.00 | 0.26 / 0.00 |
| 10 | 196 | 0.00 / 0.04 | 0.01 / 0.05 | 0.04 / 0.01 | 0.20 / 0.00 | 0.37 / 0.00 |
| 50 | 30 | 0.03 / 0.06 | 0.03 / 0.05 | 0.04 / 0.02 | 0.01 / 0.00 | 0.00 / 0.00 |
| 50 | 49 | 0.03 / 0.06 | 0.04 / 0.04 | 0.09 / 0.02 | 0.12 / 0.00 | 0.03 / 0.00 |
| 50 | 100 | 0.03 / 0.06 | 0.04 / 0.04 | 0.14 / 0.00 | 0.45 / 0.00 | 0.65 / 0.00 |
| 50 | 196 | 0.02 / 0.06 | 0.04 / 0.03 | 0.17 / 0.00 | 0.63 / 0.00 | 0.86 / 0.00 |
| 100 | 30 | 0.06 / 0.03 | 0.08 / 0.02 | 0.07 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 |
| 100 | 49 | 0.08 / 0.03 | 0.11 / 0.02 | 0.19 / 0.01 | 0.17 / 0.00 | 0.04 / 0.00 |
| 100 | 100 | 0.08 / 0.03 | 0.14 / 0.01 | 0.37 / 0.00 | 0.72 / 0.00 | 0.83 / 0.00 |
| 100 | 196 | 0.09 / 0.03 | 0.16 / 0.01 | 0.51 / 0.00 | 0.94 / 0.00 | 0.99 / 0.00 |

*Lead, 99%*

| Box (km) | n | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|---|
| 10 | 30 | 0.00 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 10 | 49 | 0.01 / 0.03 | 0.02 / 0.05 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 10 | 100 | 0.01 / 0.04 | 0.03 / 0.11 | 0.05 / 0.14 | 0.00 / 0.00 | 0.00 / 0.00 |
| 10 | 196 | 0.01 / 0.05 | 0.02 / 0.11 | 0.07 / 0.22 | 0.12 / 0.27 | 0.02 / 0.02 |
| 50 | 30 | 0.01 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 50 | 49 | 0.02 / 0.05 | 0.02 / 0.03 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 50 | 100 | 0.02 / 0.06 | 0.06 / 0.18 | 0.07 / 0.15 | 0.00 / 0.00 | 0.00 / 0.00 |
| 50 | 196 | 0.02 / 0.06 | 0.06 / 0.20 | 0.14 / 0.41 | 0.18 / 0.46 | 0.01 / 0.03 |
| 100 | 30 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 100 | 49 | 0.03 / 0.01 | 0.01 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 100 | 100 | 0.03 / 0.01 | 0.09 / 0.02 | 0.06 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 |
| 100 | 196 | 0.03 / 0.01 | 0.10 / 0.03 | 0.23 / 0.10 | 0.29 / 0.14 | 0.01 / 0.01 |

*`pooled`, without the rule, 99%*

| Box (km) | n | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|---|
| 10 | 30 | 0.01 / 0.05 | 0.03 / 0.10 | 0.04 / 0.12 | 0.00 / 0.01 | 0.00 / 0.00 |
| 10 | 49 | 0.01 / 0.05 | 0.03 / 0.10 | 0.06 / 0.19 | 0.06 / 0.16 | 0.01 / 0.03 |
| 10 | 100 | 0.01 / 0.05 | 0.03 / 0.12 | 0.07 / 0.23 | 0.12 / 0.29 | 0.14 / 0.31 |
| 10 | 196 | 0.01 / 0.05 | 0.03 / 0.12 | 0.07 / 0.23 | 0.13 / 0.31 | 0.16 / 0.34 |
| 50 | 30 | 0.02 / 0.04 | 0.04 / 0.09 | 0.05 / 0.10 | 0.00 / 0.00 | 0.00 / 0.00 |
| 50 | 49 | 0.02 / 0.05 | 0.05 / 0.14 | 0.10 / 0.26 | 0.08 / 0.17 | 0.01 / 0.03 |
| 50 | 100 | 0.02 / 0.06 | 0.06 / 0.18 | 0.12 / 0.37 | 0.17 / 0.46 | 0.19 / 0.47 |
| 50 | 196 | 0.02 / 0.06 | 0.06 / 0.20 | 0.14 / 0.41 | 0.20 / 0.52 | 0.23 / 0.54 |
| 100 | 30 | 0.02 / 0.01 | 0.03 / 0.01 | 0.04 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 100 | 49 | 0.03 / 0.01 | 0.06 / 0.01 | 0.10 / 0.01 | 0.07 / 0.01 | 0.01 / 0.00 |
| 100 | 100 | 0.03 / 0.01 | 0.09 / 0.02 | 0.19 / 0.05 | 0.25 / 0.07 | 0.26 / 0.07 |
| 100 | 196 | 0.03 / 0.01 | 0.10 / 0.03 | 0.23 / 0.10 | 0.34 / 0.16 | 0.37 / 0.18 |

*`bmean`, without the rule, 99%*

| Box (km) | n | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|---|
| 10 | 30 | 0.00 / 0.01 | 0.00 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 10 | 49 | 0.00 / 0.01 | 0.00 / 0.01 | 0.00 / 0.00 | 0.01 / 0.00 | 0.00 / 0.00 |
| 10 | 100 | 0.00 / 0.01 | 0.00 / 0.01 | 0.01 / 0.00 | 0.05 / 0.00 | 0.12 / 0.00 |
| 10 | 196 | 0.00 / 0.01 | 0.00 / 0.01 | 0.01 / 0.00 | 0.10 / 0.00 | 0.25 / 0.00 |
| 50 | 30 | 0.00 / 0.01 | 0.00 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 50 | 49 | 0.00 / 0.01 | 0.01 / 0.01 | 0.02 / 0.00 | 0.04 / 0.00 | 0.01 / 0.00 |
| 50 | 100 | 0.00 / 0.01 | 0.01 / 0.00 | 0.04 / 0.00 | 0.21 / 0.00 | 0.39 / 0.00 |
| 50 | 196 | 0.00 / 0.01 | 0.01 / 0.00 | 0.06 / 0.00 | 0.42 / 0.00 | 0.71 / 0.00 |
| 100 | 30 | 0.01 / 0.01 | 0.01 / 0.00 | 0.02 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 100 | 49 | 0.01 / 0.01 | 0.02 / 0.00 | 0.05 / 0.00 | 0.05 / 0.00 | 0.01 / 0.00 |
| 100 | 100 | 0.01 / 0.00 | 0.03 / 0.00 | 0.13 / 0.00 | 0.42 / 0.00 | 0.57 / 0.00 |
| 100 | 196 | 0.02 / 0.00 | 0.04 / 0.00 | 0.24 / 0.00 | 0.82 / 0.00 | 0.96 / 0.00 |

**Fraction of surveys failing the 100-pair rule**

| Box (km) | n | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|---|
| 10 | 30 | 0.86 | 0.98 | 1.00 | 1.00 | 1.00 |
| 10 | 49 | 0.55 | 0.64 | 1.00 | 1.00 | 1.00 |
| 10 | 100 | 0.45 | 0.43 | 0.56 | 1.00 | 1.00 |
| 10 | 196 | 0.42 | 0.39 | 0.37 | 0.43 | 0.95 |
| 50 | 30 | 0.67 | 0.98 | 1.00 | 1.00 | 1.00 |
| 50 | 49 | 0.01 | 0.60 | 1.00 | 1.00 | 1.00 |
| 50 | 100 | 0.00 | 0.00 | 0.52 | 1.00 | 1.00 |
| 50 | 196 | 0.00 | 0.00 | 0.00 | 0.10 | 0.95 |
| 100 | 30 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 |
| 100 | 49 | 0.09 | 0.86 | 1.00 | 1.00 | 1.00 |
| 100 | 100 | 0.00 | 0.00 | 0.68 | 1.00 | 1.00 |
| 100 | 196 | 0.00 | 0.00 | 0.00 | 0.13 | 0.97 |

Without the rule a survey still needs a pair in every bin of every batch.
That fails for 0.32–0.38 of the 10 km surveys even with 196 drifters (the
cloud has not yet spread to 70 km in the first batch), and for nearly all
n = 30 surveys of 2 yr or more.

**Error estimate over true scatter** (`se_ratio`, 95%; `pooled` / `bmean`;
1 is right, below 1 is overconfident; – where at most two surveys have an
error)

| Box (km) | n | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|---|
| 10 | 30 | 0.38 / 0.56 | 0.39 / 0.68 | 0.33 / 0.82 | 0.29 / 1.01 | – / – |
| 10 | 49 | 0.37 / 0.56 | 0.36 / 0.67 | 0.28 / 0.77 | 0.23 / 0.93 | 0.21 / 0.99 |
| 10 | 100 | 0.36 / 0.55 | 0.35 / 0.64 | 0.25 / 0.71 | 0.16 / 0.80 | 0.14 / 0.89 |
| 10 | 196 | 0.36 / 0.55 | 0.35 / 0.63 | 0.24 / 0.69 | 0.14 / 0.74 | 0.11 / 0.78 |
| 50 | 30 | 0.46 / 0.67 | 0.45 / 0.81 | 0.44 / 0.95 | 0.43 / 0.98 | – / – |
| 50 | 49 | 0.42 / 0.64 | 0.39 / 0.77 | 0.33 / 0.91 | 0.31 / 1.01 | 0.30 / 1.08 |
| 50 | 100 | 0.40 / 0.62 | 0.33 / 0.72 | 0.24 / 0.83 | 0.19 / 0.95 | 0.17 / 1.01 |
| 50 | 196 | 0.39 / 0.62 | 0.32 / 0.70 | 0.21 / 0.78 | 0.14 / 0.84 | 0.11 / 0.92 |
| 100 | 30 | 0.70 / 0.77 | 0.77 / 0.88 | 0.84 / 0.95 | 0.88 / 1.03 | – / – |
| 100 | 49 | 0.61 / 0.76 | 0.61 / 0.87 | 0.60 / 0.96 | 0.62 / 1.01 | 0.63 / 1.04 |
| 100 | 100 | 0.53 / 0.74 | 0.48 / 0.84 | 0.40 / 0.96 | 0.36 / 1.05 | 0.35 / 1.05 |
| 100 | 196 | 0.50 / 0.71 | 0.42 / 0.80 | 0.31 / 0.88 | 0.23 / 0.96 | 0.21 / 1.01 |

**Bias: `mean3` over the reference by time since release**, n = 196, all
tiles and releases pooled (standard error from the scatter between releases)

| Days | 10 km | 50 km | 100 km | S1 at 40–45 km, 100 km box (cm/s) |
|---|---|---|---|---|
| 0–1 | no pairs | 0.76 (0.10) | 0.96 (0.03) | 0.00 |
| 1–5 | 0.30 (0.22) | 1.93 (0.12) | 1.36 (0.05) | 0.82 |
| 5–10 | −2.44 (0.51) | 0.15 (0.10) | 1.13 (0.04) | 1.34 |
| 10–25 | −3.14 (0.27) | −0.94 (0.07) | −0.10 (0.04) | 1.01 |
| 25–50 | −1.36 (0.14) | −0.23 (0.06) | 0.10 (0.03) | 0.66 |
| 50–75 | −0.71 (0.10) | 0.03 (0.05) | 0.31 (0.03) | 0.54 |
| 75–100 | −0.39 (0.09) | 0.17 (0.04) | 0.42 (0.03) | 0.46 |
| 100–150 | −0.18 (0.06) | 0.30 (0.02) | 0.50 (0.02) | 0.38 |
| 150–200 | 0.21 (0.04) | 0.56 (0.03) | 0.65 (0.02) | 0.29 |
| 200–300 | 0.49 (0.02) | 0.67 (0.02) | 0.75 (0.01) | 0.19 |
| 300–400 | 0.73 (0.02) | 0.80 (0.01) | 0.81 (0.01) | 0.11 |
| 400–600 | 0.85 (0.01) | 0.85 (0.01) | 0.85 (0.01) | 0.07 |
| 600–800 | 0.88 (0.01) | 0.87 (0.01) | 0.87 (0.01) | 0.04 |
| 800–1095 | 0.89 (0.01) | 0.89 (0.01) | 0.89 (0.01) | 0.03 |

- The bias reaches further than the pilot suggested: at 200–300 days the
  ratio is 0.49, 0.67 and 0.75.
- It levels off near 0.89, not 1 (0.89 ± 0.01 for all three boxes at
  800–1095 d). E2 found 0.952 ± 0.010 on day 0, from interpolation and the
  lattice; the rest is not explained. Gliders are also 5–10% low.
- In the 10 km box at 1–5 days few drifters are 15 km apart yet; that
  entry is unreliable (jackknife error 2.0, not 0.22).
- n = 30 gives the same curve in the 10 and 50 km boxes, within about 2
  combined errors after day 5. In the 100 km box it differs over the first
  75 days (0.76 against 1.36 at 1–5 d, 0.24 against 0.10 at 25–50 d) and
  agrees after that. More drifters do not remove the bias.

**Smallest sufficient designs** (`mean3`; all others: not reached in 3 yr)

| Estimate, rule | Level | Box, n | 0.68 | 0.90 | 0.95 |
|---|---|---|---|---|---|
| `pooled`, with or without (lead: with) | 95%, 99% | all | – | – | – |
| `bmean`, with | 95%, 99% | 100 km, 196 | 2 yr | – | – |
| `bmean`, without | 95% | 100 km, 196 | 2 yr | 2 yr | 3 yr |
| `bmean`, without | 95% | 100 km, 100 | 2 yr | – | – |
| `bmean`, without | 95% | 50 km, 196 | 3 yr | – | – |
| `bmean`, without | 99% | 100 km, 196 | 2 yr | 3 yr | 3 yr |
| `bmean`, without | 99% | 50 km, 196 | 3 yr | – | – |

**Beside gliders and full sampling** (`mean3`, 95%, positive / negative)

| Design | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|
| Full sampling, 100 km | 0.18 / 0.01 | 0.29 / 0.01 | 0.47 / 0.00 | 0.72 / 0.00 | 0.84 / 0.00 |
| 10 gliders, 100 km | 0.12 / 0.02 | 0.19 / 0.02 | 0.28 / 0.01 | 0.44 / 0.00 | 0.59 / 0.00 |
| 50 gliders, 100 km | 0.14 / 0.02 | 0.23 / 0.01 | 0.37 / 0.01 | 0.60 / 0.00 | 0.75 / 0.00 |
| 196 drifters, 100 km: **lead** | 0.13 / 0.07 | 0.22 / 0.12 | 0.32 / 0.20 | 0.35 / 0.20 | 0.01 / 0.01 |
| 196 drifters, 100 km: `pooled`, no rule | 0.13 / 0.07 | 0.22 / 0.12 | 0.32 / 0.20 | 0.40 / 0.24 | 0.43 / 0.24 |
| 196 drifters, 100 km: `bmean`, no rule | 0.09 / 0.03 | 0.16 / 0.01 | 0.51 / 0.00 | 0.94 / 0.00 | 0.99 / 0.00 |
| 30 drifters, 100 km: **lead** | 0.01 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 30 drifters, 100 km: `pooled`, no rule | 0.09 / 0.04 | 0.10 / 0.03 | 0.09 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 |
| 30 drifters, 100 km: `bmean`, no rule | 0.06 / 0.03 | 0.08 / 0.02 | 0.07 / 0.01 | 0.00 / 0.00 | 0.00 / 0.00 |

**Against full sampling of the same tile and days** (100 d). Every one of
the 5300 surveys found its partner, with the same x0, y0 and last day.

| Box, n = 196 | Drifter mean over full mean | Scatter, drifter / full (in units of the reference) | Correlation |
|---|---|---|---|
| 10 km | −1.97 ± 0.08 | 5.05 / 1.31 | 0.03 |
| 50 km | −1.22 ± 0.04 | 2.86 / 1.31 | 0.08 |
| 100 km | 0.08 ± 0.02 | 1.28 / 1.31 | 0.12 |

Over 100 days a drifter survey says almost nothing about its own tile, even
from the 100 km box. The outcome tables are in the log.

**Scatter between release days.** For designs with `f_pos` between 0.05 and
0.95, the standard deviation of `f_pos` across releases is 0.83–1.42 times
the binomial value (median near 1.0–1.1). Releases 100 days apart overlap
in time for T > 100 d, and all tiles share one domain, so neither the
surveys nor the releases are independent. The intervals above are therefore
too narrow, most of all for long surveys.

**`eps`** gives the same picture: best lead value 0.346 (0.339–0.353), same
design; the same smallest sufficient designs (95%, positive / negative).

| Box (km) | n | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|---|
| 50, lead | 196 | 0.07 / 0.23 | 0.12 / 0.38 | 0.18 / 0.51 | 0.21 / 0.50 | 0.01 / 0.03 |
| 100, lead | 196 | 0.13 / 0.07 | 0.22 / 0.13 | 0.32 / 0.21 | 0.35 / 0.21 | 0.01 / 0.01 |
| 50, `bmean`, no rule | 196 | 0.03 / 0.06 | 0.04 / 0.03 | 0.18 / 0.00 | 0.64 / 0.00 | 0.87 / 0.00 |
| 100, `bmean`, no rule | 196 | 0.09 / 0.03 | 0.16 / 0.01 | 0.52 / 0.00 | 0.94 / 0.00 | 0.99 / 0.00 |


### Execution 5 (2026-12-27, Opus 5.6 on `profx`): figures

`py/figs_drifter_howbig.py all` (10 s) makes eight files in `Figures_new/`.
Log, with the numbers quoted below that are not in the tables of
Execution 4: `Outputs/figs_drifter_howbig.log`.

- `fig_drifter_sign.png`. With the lead choices no design comes near 0.90
  (best 0.35: 196 drifters, 100 km, 2 yr); pooled without the rule, up to 0.59
  of surveys report the wrong sign (50 km, 3 yr); only `bmean` without the
  rule crosses 0.90, for 196 drifters from a 100 km box at 2 and 3 yr.
- `fig_drifter_sign_99.png`. The same picture at 99%; the one cell above 0.90
  is `bmean` without the rule, 196 drifters, 100 km, 3 yr (0.96).
- `fig_drifter_ensemble.png`. The median survey of 196 drifters does not
  follow the truth: in 15–70 km it is negative at every T for the 10 and
  50 km boxes, and at most 0.26e-5 m³ s⁻³ for the 100 km box (truth: rising
  to about 2e-5); beyond 200 km it is −1 to −2e-5 for every box, where the
  truth is near zero.
- `fig_drifter_ensemble_n30.png`. With 30 drifters the medians are similar and
  the scatter is larger: more drifters reduce the noise, not the bias.
- `fig_drifter_vs_full.png`. With the lead choices drifters stay below full
  sampling at every T and drop to zero as the 100-pair rule fails; they report
  the wrong sign in up to 0.59 of surveys, against at most a few per cent for
  gliders and full sampling.
- `fig_drifter_paircounts.png`. The drifters disperse: for the 100 km box the
  pairs per day in 15–70 km fall from 12408 to 1739, 331 and 98 at days 0,
  100, 365 and 1094 (n = 196), and the 15–20 km bin is the first to fail the
  100-pair rule.
- `fig_drifter_tracks.png`. In this release the 100 km lattice has left its
  box in filaments by day 10, and the 10 km cluster is still one filament at
  day 25; after a year both are spread over the scale of the domain.
- `fig_drifter_bias.png`. `mean3` falls to −0.1 (100 km), −0.9 (50 km) and
  −3.1 (10 km) times the reference at 10–25 days, while pairs separate on
  average (S1 > 0), and climbs back to about 0.9 only after a year or more.

**Differences from the prompt, for legibility.**
- `fig_drifter_paircounts`, left: the axis is days since release + 1, so that
  day 0 shows on a logarithmic axis. Middle: linear below 1 pair, to show 0.
- `fig_drifter_bias`: the 10 km box at 1–5 days has very few pairs, and the
  release scatter (0.22) understates its error (jackknife 1.98). Those points
  are open and carry the jackknife error. Do not read a value from them.
- `fig_drifter_ensemble*`: median and band are drawn only where at least half
  of the surveys have 100 pairs (this removes one bin, in two panels of
  n = 30). The y range is set by the band below 75 km, so wide bands beyond
  it are cut.
- `fig_drifter_sign*`: the 0.90 boundary is drawn only on the rows of `f_pos`.

**How to read the `bmean` curves.** They pass full sampling at 2–3 yr because
the drifters by then sample far more of the domain than one 100 km box, and
because `bmean` gives the biased early batches less weight than `pooled` does.
They hold only without the 100-pair rule, and rest on 46 and 43 overlapping
releases of one model run.

No questions for JXP.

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

### 2026-12-25 (Prep prompt 1 — answers read, pilot, second round of questions)

Model: Claude Fable 5.2. Machine: laptop, `ocean14`.

**Read.** JXP's answers to questions 1–12; `qg_howbig_sign.py`
(`integrated_stats`, `batch_splits`, `sign_outcome`), `qg_glider_inventory.py`,
`QG/jl/qg_drifters.jl`; `Outputs/qg_howbig_sign_realizations.parquet`
(present on the laptop, contrary to the round-1 note).

**Code.** New `Analysis/py/qg_drifter_pilot.py` (no existing module
changed). Outputs in `Analysis/Outputs/`: `qg_drifter_pilot.log`,
`qg_drifter_pilot_realizations.csv`, `_daily.csv`, `_ages.csv`. It runs
JXP's 60 designs (seeding boxes 10, 50, 100 km; 30, 50, 100, 200 drifters;
100 d to 3 yr; one release) on 100 surveys each, with a numpy RK4 advector
and random seeding as stand-ins. 68 s on 4 processes.

**Learned.**
- Pairs of drifters released in a box of ≤ 100 km give a strongly biased
  `duL3_c` for months: negative at 5–50 d (10 and 50 km boxes) or near zero
  (100 km), back to 0.85–0.9 of the full-sampling value only after 200–400
  days. S1 is 1–3.6 cm/s meanwhile. Day 0 (random positions) is unbiased.
  Independent of n.
- With the pooled value no design reaches 0.90, and the wrong sign is
  reported at 95% in up to 28% (100 km box) and 48% (50 km box) of
  surveys. The batch-means error is 2–5 times smaller than the scatter of
  the pooled value.
- With the mean of the batch values, 0.90 is reached only at 3 yr with
  n ≥ 100 from a 100 km box.
- The 100-pair rule fails for nearly all surveys of 2 yr or more; with
  n = 30 some batch has an empty bin.
- The cloud's rms radius is 200 km at 100 d and 700 km at 3 yr (unwrapped),
  so the pair counts never level off.
- All boxes and drifter counts can share one Julia run per release day.

**Not done.** Julia on `profx` could not be checked (`profx` does not
resolve from the laptop). See "Not checked" in Q&A/Prep, round 2. No
prompts were written, as instructed.

**Next.** JXP answers the eight round-2 questions and writes the next Prep
prompt.

### 2026-12-25 (Prep prompt 2 — round-2 answers read, lattice pilot, third round)

Model: Claude Fable 5.2. Machine: laptop, `ocean14`.

**Read.** JXP's answers to the eight round-2 questions; the figure
functions of `figs_glider_howbig.py` and `figs_glider_more.py`.

**Code.** `Analysis/py/qg_drifter_pilot.py` gained a seeding option
(`python qg_drifter_pilot.py lattice`): lattices 6 × 5, 7 × 7, 10 × 10,
14 × 14 spanning the box. Outputs `Analysis/Outputs/qg_drifter_pilot_lattice.log`
and `qg_drifter_pilot_lattice_{realizations,daily,ages}.csv`. The random
run and its outputs are unchanged. No other module changed.

**Learned.**
- Lattice seeding gives the same results as random seeding: the same bias
  against time since release, the same rates within a few hundredths.
- With JXP's choices (pooled value, 100-pair rule) the best cell of the
  pilot is 0.34 (100 km box, 196 drifters, 1 yr). The rule fails for
  nearly all surveys of 2 yr or more; the failing bin is 15–20 km.
- Production size: 112 500 drifters per release, 53 releases, 5.9 × 10⁹
  drifter-days; under an hour with numpy on 10 processes; Level-0 about
  50 GB as float32.

**Written.** "Prep, round 3": the table of decisions, the lattice pilot,
the production size, six short questions with defaults, and the outline of
six coding prompts (C1–C6). No prompts were written, as instructed.

**Not checked.** Julia (still no access to `profx` from the laptop). The
size and time estimates are by hand from the pilot's timing.

**Next.** JXP answers round 3 and asks for the prompts.

### 2026-12-25 (Prep prompt 3 — round-3 answers read, the six Execution prompts written)

Model: Claude Fable 5.2. Machine: laptop. No code was run or changed.

**Read.** JXP's answers to the six round-3 questions (all defaults
accepted); the Coding prompts 1–4 of `how_big_long_gliders.md`; the
function lists of `qg_glider_sf.py`, `qg_glider_howbig.py`,
`figs_howbig.py`, `figs_glider_howbig.py`, `figs_glider_more.py`;
`QG/jl/run_drifters_cli.jl`; `qg_drifter_inventory.log` (the reference
numbers of check E1).

**Written.** `## Prompts / Execution`: common rules with the fixed design,
and six prompts for Opus 5.6 on `profx`.
1. Julia: does it run, timing, a 3 yr test release, comparison with
   numpy. Stop for JXP's choice of advector.
2. The engine `qg_drifter_sf.py` and checks E1–E5. Stop for JXP.
3. The production run (53 releases, one Level-0 file each, about 50 GB).
4. Tables, `qg_drifter_howbig.py`.
5. Figures, `figs_drifter_howbig.py` (six figures).
6. Summary in this document.

**Choices I made in the prompts that JXP did not decide explicitly.**
- The test release is k = 21 (day 5100); its trajectories are kept, all
  others are not.
- Julia gets a new function (`run_drifters_list`) rather than a change to
  `run_drifters`; it writes NetCDF arrays instead of a row-by-row table.
- Only the 25-day batch length is tabulated (the glider tables had five).
- The comparison with full sampling of the same tile is made at T = 100 d
  only, where a survey coincides with an Eulerian window.
- The reference for the bias is full sampling of the whole domain.
- Free disk space under 80 GB stops prompt 3.

**Not checked.** Julia on `profx`, and whether the Eulerian Level-0 files
and the glider rates files named in the prompts are all on `profx`. The
prompts tell the executor to stop if something is missing.

**Next.** JXP commits the pilot and inventory scripts and their outputs,
pulls on `profx`, and runs Execution prompt 1 with Opus 5.6.

### 2026-12-25 (Execution prompt 1 — Julia runs, timed, and compared with numpy)

Model: Claude Opus 5.6. Machine: `profx`, `ocean14`, Julia 1.12.5.

**Read.** This document; the Coding prompts (1–4 in full) and logs of
`how_big_long_gliders.md`; `qg_drifter_pilot.py`, `qg_drifter_inventory.py`;
`qg_glider_sf.py` (`load_model`, `sample`); `QG/jl/qg_drifters.jl`,
`qg_grid.jl`, `run_drifters_cli.jl`; `QG/py/qg_drifters.py`; the
Drifters.jl source (2-D interpolation, `∫!`, solver).

**Code.**
- `QG/jl/qg_drifters.jl`: `run_drifters_list` added at the end; the
  existing lines are untouched (diff: 108 insertions, no deletions).
- New `QG/jl/run_drifters_list_cli.jl`; new `py/qg_drifter_julia.py`
  (`lattice_positions`, `write_positions`, `run_julia_list`,
  `run_julia_split`, `unwrap`, the checks).
- No existing Python module changed. The pilot's bins are extended to
  250 km by setting its module constants while J4 runs.

**Ran.** Each part once on its own, then `python qg_drifter_julia.py all`
(20:55–21:10), which repeated J0, J1, J2 and J4 and reused the saved
trajectories of J3 and N1. The J4 tables of the two runs are identical.
Trajectories: `$OS_DATA/QG/DrifterSF/qg_drifter_traj_r5100_{julia,numpy}.nc`
(3.7 GB). The logs `Outputs/qg_drifter_julia_{j0_j1,j2,split,j3,n1,j4}.log`
are from the single runs and can be deleted; `_j2.log` holds the slower
timing (17.7 h).

**Learned.** See Execution 1 in Q&A / Results. Julia reproduces run A to
the last bit, would do the whole job in about 13 h on 10 processes, and
gives the same statistics as numpy.

**Choices of mine.** J3 shared over 10 processes (prompt 1 did not ask for
it); the J1 pass limit of 1e-6 km (the difference is 0); jackknife over
tiles for the standard errors of the pooled age classes; the paired test.

**Not checked.**
- Only one release was compared.
- Standard errors treat the 100 tiles as independent. After some months the
  drifters of all tiles share the domain, so late errors are too small.
- `eps`, and n = 49 and 100 beyond pairs per day.
- numpy with ten processes at once; Julia's memory with ten at once (7.5 GB
  each when run alone for 30 days, so about 75 GB or more).
- I ran one read-only `git diff --stat` on the Julia folder, against the
  no-git rule. It changed nothing.

**Next.** JXP answers question 1 in Q&A / Results; then prompt 2.

### 2026-12-25 (Execution prompt 2 — the engine, checks E1–E5, M1 and M2)

Model: Claude Opus 5.6. Machine: `profx`, `ocean14`, Julia 1.12.5.

**Read.** This document again, with JXP's answer (advector `julia`).

**Code.** New `py/qg_drifter_sf.py` (`releases`, `advect`, `pair_sums_day`,
`run_release`, `survey_stats`, the checks) and `py/qg_drifter_sf_m1_note.py`
(corrects one line of the log). No existing module changed.

**Ran.** `python qg_drifter_sf.py checks`, 21:29–23:39 (130 min, nearly all
of it k = 53 on one Julia process); then `qg_drifter_sf_m1_note.py`.

**Learned.** See Execution 2 in Q&A / Results.
- E1, E4, E5 pass. E2 and E3 fail against their stated limits: the few
  distinct separations of a lattice on day 0 (E2), and day-0 pairs exactly
  on a bin edge (E3). Limits and engine were not changed.
- Production: 11–14 h on 10 processes, without file writing.
- Release k = 21 confirms the pilot's bias, pair counts and failing
  100-pair rule.
- k = 53 is a 1095-day release, not 100 days as prompt 2 says.

**Not checked.**
- E4 compares one Julia process with eight, not two runs of the same
  configuration; and only k = 53.
- After the label correction in `qg_drifter_sf.py` (`finish_e4_m1`) the
  checks were not run again. Only two printed values are affected.
- Writing the Level-0 files (time, size): prompt 3.
- Memory with ten releases at once. From the single run, at most about
  16 GB each (Julia 9.5, Python 6.2), 160 GB in all, of 755 GB.
- The jackknife errors treat the 100 tiles as independent; at late times
  they are too small.

**Next.** JXP answers questions 1–3 of Execution 2; then prompt 3.

### 2026-12-26 (Execution prompt 3 — production driver tested, full run launched)

Model: Claude Opus 5.6. Machine: `profx`, `ocean14`, Julia 1.12.5.

**Read.** JXP's three answers in Execution 2: production approved; day-0
pairs on a bin edge left to round-off; pre-launch test with k = 1 and 2.

**Code.** `py/qg_drifter_sf.py`: production driver added (`out_file`,
`write_release`, `run`, `pretest`, `pretest_k21`, command line `run`); the
engine functions of prompt 2 are unchanged. New `nohup_qg_drifter_sf.sh`.

**Ran.** `pretest` (16:31–17:12; stopped by a fault in its own comparison),
`run --k 21` into a scratch directory and `pretest_k21` (17:12–17:21). Then
the launch: 17:21, process id 1162488, 53 releases, 10 processes, 7979 GB
free.

**Learned.** See Execution 3 in Q&A / Results.

**Choices of mine.**
- k = 21 is not advected again: its Level-0 file comes from the
  trajectories saved in prompt 1.
- A failed release is written to the log as `ERROR` and the others go on.
- Releases are done longest first.

**Not checked.**
- The driver with ten Julia processes at once before the launch (time and
  memory).
- `pretest` as a whole was not run again after its correction; the parts
  after the stop were run by `pretest_k21`.
- The production files themselves: prompt 4 verifies them first.

**Finished.** 2026-12-27 05:51, 12.5 h, 53 releases, no errors; 31 GB. Ten
releases at once took about 2.5 h; peak memory about 10 GB for each Julia
and 10 GB for each Python process.

**Next.** Prompt 4.

### 2026-12-27 (Execution prompt 4 — tables: realizations, rates, bias)

Model: Claude Opus 5.6. Machine: `profx`, `ocean14`.

**Read.** This document (no open questions, no new answers);
`qg_glider_howbig.py`, `qg_howbig_sign.py`, `qg_howbig.wilson`; the glider
and Eulerian tables.

**Code.** New `py/qg_drifter_howbig.py`; no existing module changed.

**Ran.** `python qg_drifter_howbig.py all`, twice, 1.2 min each on 10
processes (the second time after I improved the printed report; all CSV
tables came out identical). Curves (60 files, 206 MB) and
`qg_drifter_howbig_sums.npz` are in `$OS_DATA/QG/DrifterSF/`.

**Learned.** See Execution 4 in Q&A / Results. No design establishes the
sign with the lead choices (best 0.35); the wrong sign is reported in up to
0.51 of surveys (0.59 without the rule); `bmean` without the 100-pair rule reaches 0.94 at 2 yr for
196 drifters from a 100 km box.

**Choices of mine.**
- The outcome columns of the realization table are +1, 0, −1 without the
  100-pair rule; the rule is applied through the column `under`.
- `x_mean`, `x_std` and the median `se` use every survey with a finite
  value, also under-sampled ones, for both rules.
- The bias error uses only releases that cover the whole age class; a
  jackknife over releases is given beside it.
- The curve files also hold the smallest pair count per bin in any batch,
  which prompt 5 needs for `fig_drifter_paircounts`.

**Not checked.**
- Why the late `mean3` stays 11% below the reference.
- How many independent surveys there are at 2 and 3 yr; the `bmean` rates
  there rest on 46 and 43 overlapping releases of one model run.
- K3 covers one release and one tile. For the other files only the totals,
  finite values and pair limits were checked.

**Next.** Prompt 5 (figures).

### 2026-12-27 (Execution prompt 5 — figures)

Model: Claude Opus 5.6. Machine: `profx`, `ocean14`.

**Read.** This document (no open questions, no new answers);
`figs_howbig.py`, `figs_glider_howbig.py`, `figs_glider_more.py`.

**Code.** New `py/figs_drifter_howbig.py`; no existing module changed.
`cell_boundary`, `savefig`, `T_LABELS`, `STAT_LABEL`, `LEAD` and the colour
scale are imported; `n_color` and `nt_grid` are local versions, because the
glider ones assume 20, 30 and 50 gliders.

**Ran.** `python figs_drifter_howbig.py all`, three times, 10 s each. I looked
at all eight figures after the first run, and changed two:
`fig_drifter_paircounts` (legends covered curves) and
`fig_drifter_ensemble_n30` (thin curves hid the band). I looked at those two
again. The third run only added the printed numbers.

**Learned.** See Execution 5 in Q&A / Results. The bias is nearly the same for 30 and
196 drifters, and the median survey is also negative beyond 200 km.

**Not checked.**
- `fig_drifter_tracks` shows one tile of one release; it is an illustration.
- The cause of the negative `duL3_c` beyond 200 km in the pooled surveys was
  not studied. The early, dispersing pairs are the likely one.

**Next.** Prompt 6 (summary).

### 2026-12-27 (Execution prompt 6 — summary; the six prompts are done)

Model: Claude Opus 5.6. Machine: `profx`.

**Read.** This document (no open questions, no new answers);
`Outputs/qg_drifter_howbig_*.csv`; `Outputs/qg_drifter_inventory.log`; the
drifter passages of the paper, from `~/Downloads/energy_cascade.pdf`
(compiled 2026-11-13), because the Overleaf folder `Energy_Cascade` is not
on `profx`.

**Written.** `### Results: drifters` at the end of `## Context`: rates,
eight findings, what was not checked, what remains, and the sentences of the
paper with the measured numbers. No new analysis, no new code, no change to
the paper. All numbers come from the existing tables and logs.

**Learned.** The paper's conclusion on drifters holds at 100 days, now from
5300 surveys per design instead of two. Its explanation is incomplete:
drifters are also biased towards a negative third moment in the first months,
and report the wrong sign 2.5 to 3 times as often as ten gliders (0.06–0.07
against 0.024, 100 km box).

**Not checked.** The quoted sentences against the current `.tex`.

**Next.** JXP: the five points under "What remains before this can go into
the paper".

### 2026-12-27 (Execution prompt 7 — report document)

Models: Claude Fable 5.2 wrote the report, as asked, as a subagent of the
Opus 5.6 session. Opus 5.6 briefed it, checked it and edited it. Machine:
`profx`.

**Read.** This document (no open questions, no new answers); the tables and
logs of Executions 4 and 5; the paper draft (PDF of 2026-11-13).

**Written.** `claude_reports/qg_drifters_report.md`, beside the earlier
reports: Introduction, Methods, Data, Results, Discussion, Conclusion,
References; three tables of results, all eight `fig_drifter_*` figures
(linked from `Figures_new/`). No new analysis; no code; no other file changed.

**Checked (Opus).** All 75 drifter cells of Table 1 against
`qg_drifter_howbig_rates.csv` (no mismatch); the eight figure links; the
other quoted numbers I compared against the tables and Executions 1–5; the
references taken from the paper against its list. I corrected six passages:
the timing of the bias against S1, the source of the statement on raw S3 (the
pilot), "about three times" (2.5 to 3), the spin-up, the effect of n, and the
status of the two failed checks.

**New in the report, from existing columns.** The mean survey value over the
reference (`x_ratio`), and `bmean` *with* the 100-pair rule: 0.82 at 2 yr and
0.03 at 3 yr (196 drifters, 100 km box).

**Not checked.**
- Numbers of the validation section come from this document, not from a
  second look at the logs.
- Forget (2021), the Drifters.jl reference, was looked up by the subagent
  only. MeshArrays.jl has no formal citation. Gutierrez-Villanueva et al.
  (2025) has no volume or pages in the paper's list.
- Quotations from the paper against the current `.tex`.

**Next.** JXP reads the report. The five points under "What remains before
this can go into the paper" are still open.
