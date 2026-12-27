# How many drifters, over how large a box, for how long? The sign of the energy cascade from drifter pairs in a QG model

**Date:** 2026-12-27
**Author:** JXP & Claude (analysis run by Claude Opus 5.6; report written by Claude Fable 5.2, checked and lightly edited by Opus 5.6)
**Code:** `papers/Structure/Analysis/py/` (`qg_drifter_sf.py`, `qg_drifter_howbig.py`, `figs_drifter_howbig.py`, `qg_drifter_julia.py`) and `papers/Structure/Analysis/QG/jl/` (`qg_drifters.jl`, `run_drifters_list_cli.jl`)
**Figures:** `papers/Structure/Analysis/Figures_new/fig_drifter_*.png`
**Tables and logs:** `papers/Structure/Analysis/Outputs/qg_drifter_howbig_*.csv`, `qg_drifter_howbig.log`, `figs_drifter_howbig.log`
**Working notes:** `papers/Structure/Analysis/claude_prompts/qg_drifters.md`

**Finding.** With the estimate and the sampling rule that were fixed before the
run, no drifter deployment that we tried establishes the positive sign of the
third-order structure function in 90% of surveys. The best is 0.35 (196
drifters seeded over a 100 km box and followed for 2 yr), and the same design
reports the wrong sign in 0.20 of surveys. The cause is a bias in the first
months after release, while the drifter pairs separate; adding drifters does
not remove it.

## Introduction

The paper in preparation (`energy_cascade.pdf`, draft of 2026-11-13) asks
whether the sign of the oceanic energy cascade can be read from the
third-order longitudinal structure function measured by gliders. In
two-dimensional turbulence an inverse (upscale) energy cascade gives
$\langle\delta u_L^3\rangle = +\tfrac{3}{2}\,\epsilon\,r$, with $\delta u_L$
the velocity increment along the separation vector, $r$ the separation and
$\epsilon$ the energy flux (Lindborg 1999; Bernard 1999). A forward cascade in
three dimensions gives a negative third moment (Kolmogorov 1941; Frisch 1995).
The sign is therefore the measurement.

The paper tests the measurement in a two-layer quasi-geostrophic (QG) model
in which the cascade is known to be inverse. It shows two 100-day surveys
("realizations A and B") of one 100 km box, each with ten gliders and with 121
drifters. In A the drifters return a third moment near zero where the true
in-box signal is strongly positive. In B they follow a weaker signal. The text
concludes that raising the number of platforms from ten to 121 does not
resolve the ambiguity. That conclusion rests on two surveys.

This report asks the question properly: **how many drifters, seeded over how
large a box and followed for how long, establish the sign of the cascade in
this model?** It is the third of three studies with the same sign test:

- *Full sampling:* every grid point of a square tile of the model is used.
  This is the best any instrument confined to the tile could do.
- *Gliders:* ten or more simulated gliders that stay in the tile.
- *Drifters* (this report): they are seeded in a box and then go where the
  flow takes them.

The design was fixed before the production run, after a small pilot (100
surveys per design). The pilot had already shown a strong bias and a failing
sign test. JXP decided that the results were to be reported as they came, and
that no design should try to avoid the bias.

## Methods

### Quantity

For pairs of drifters at the same time, $\delta u_L$ is the velocity
difference projected on the line between them. $S_n(r) =
\langle\delta u_L^n\rangle$ is its $n$-th moment over the pairs in a
separation bin. A finite, uneven sample has $S_1 \neq 0$, which biases the raw
$S_3$. We use the corrected (centred) third moment of the paper,

$$S_{3,c} = S_3 - 3\,S_1 S_2 + 2\,S_1^3 ,$$

which is positive for an inverse cascade. Bins are 5 km wide from 0 to 250 km.

### The sign test

The test is the one designed for the full-sampling study and used unchanged
for gliders.

- *Target.* The sign of the cascade over 15–70 km.
- *Statistics.* The **band mean** $M_3$ is the plain mean of $S_{3,c}$ over
  the eleven bins between 15 and 70 km. It is the leading statistic. Beside it,
  $\epsilon_{\rm fit}$ is the fit of $S_{3,c} = \tfrac{3}{2}\epsilon r$ over the
  same bins.
- *Error.* Batch means. A survey of length $T$ is cut into
  $K = \lfloor T/25\,{\rm d}\rfloor$ consecutive 25-day batches ($K$ = 4, 7,
  14, 29, 43 for the five survey lengths). The standard error is the standard
  deviation of the $K$ batch values divided by $\sqrt{K}$.
- *Decision.* One-sided Student-$t$ limits with $K-1$ degrees of freedom, at
  the 95% and 99% levels. A survey either *establishes the positive sign*,
  *reports the negative (wrong) sign*, or is *indeterminate*.
- *Sufficient design.* At least 0.90 of surveys establish the positive sign.

### Two estimates of the survey value

Both were fixed before the run, and both use the same batch-means standard
error.

- **Pooled** (the lead estimate). All pairs of the survey are pooled, and
  $M_3$ is computed once. Days with many pairs weigh more.
- **Mean of the batches.** $M_3$ is computed for each 25-day batch, and the
  $K$ values are averaged with equal weight.

### Under-sampling: the 100-pair rule

A survey in which any of the eleven bins has fewer than 100 pairs in any batch
is *under-sampled* and counts as indeterminate. The glider study used the same
rule. Every rate was also computed without the rule; then a survey is
indeterminate only if a bin is empty in some batch, so that no error exists.

The **lead result** is the pooled estimate, with the rule, for $M_3$ at the
95% level.

### Designs

Sixty designs: three seeding boxes, four numbers of drifters and five survey
lengths.

- *Seeding box.* Side $L$ = 10, 50 or 100 km. The box is only where the
  drifters start; they leave it.
- *Number of drifters.* $n$ = 30, 49, 100 or 196, on regular lattices of
  6 × 5, 7 × 7, 10 × 10 and 14 × 14 that span the whole side of the box.
- *Survey length.* $T$ = 100 d, 182 d, 1 yr, 2 yr or 3 yr. A survey is the
  first $T$ days after a release.

### Advection, velocities and pairs

The drifters are advected in Julia (version 1.12.5) with Drifters.jl 0.6.14
(Forget 2021) and MeshArrays.jl 0.5.5, by a function added to the code that
made the paper's drifter runs. It steps one day at a time between two daily
model fields, with the velocity linear in time, and records positions once a
day. The velocity of a drifter is the upper-layer model velocity at its daily
position (bilinear in space, periodic). No noise is added.

Pairs are distinct drifters of the same lattice, box, tile and release on the
same day. Positions are unwrapped, so separations are plain distances and the
periodic domain is not used to shorten them. Pairs beyond 250 km are dropped.

### Reference

"The truth" is $S_{3,c}(r)$ from full sampling of the whole 1000 km domain
over the whole record. It peaks at 93 km with $2.56\times10^{-5}$ (m/s)$^3$
and is positive at every $r$ below 228 km. The **reference** value of the band
mean is $M_3 = 9.888\times10^{-6}$ (m/s)$^3$ (and $\epsilon_{\rm fit} =
1.705\times10^{-10}$ m$^2$ s$^{-3}$): the mean over 5-year windows of the
whole domain. Biases below are quoted as fractions of this reference.

### Validation

*Advector.* The new Julia function reproduces the paper's realization A to the
last bit for all 121 drifters. A second advector written in numpy was run on
one release (112 500 drifters, 1095 days). After one day the two differ by a
median of 0.09 km, as expected from their different interpolation. No
statistic differs by more than 3 standard errors when the tiles are treated as
independent. When the tiles are paired, 1 of 146 entries differs by more than
3: $S_2$ at 40–45 km and 400–600 days for the 100 km box is 3% lower in
Julia. We read this as chance; one release cannot settle it.

*Pair engine.* Five checks had limits stated beforehand. Three passed:

- The engine reproduces the pair counts and statistics of realizations A and
  B (to $1.2\times10^{-13}$ relative).
- The result does not depend on the number of processes (identical to the
  last bit).
- Three surveys recomputed by a plain double loop agree (counts identical;
  sums to $8.4\times10^{-13}$).

**Two checks failed their stated limits.**

- *Day 0 against full sampling.* On the day of release the positions are
  unrelated to the flow, so the lattice should agree with full sampling of
  the tile. The limit was a ratio of $S_2$ between 0.95 and 1.0 in every bin.
  The measured ratios are 0.838 to 1.020. A regular lattice has only a few
  distinct separations in a 5 km bin, so its mean separation in the bin
  differs from that of full sampling (16.56 against 17.98 km in the 15–20 km
  bin). With that effect divided out the ratios are 0.959–0.986. The other
  parts of the check were as expected: $S_1/\sqrt{S_2}$ is zero within
  $4\times10^{-5}$, and the ratio of $S_{3,c}$ is $0.952 \pm 0.010$.
- *The pilot, reproduced.* Positions agree to $6.7\times10^{-11}$ km. But
  $M_3$ differs by up to $4.9\times10^{-3}$ relative (limit $10^{-3}$) in 9 of
  300 surveys, all with 30 or 49 drifters. On day 0, 190 lattice pairs lie
  exactly on a bin edge, and round-off decides their bin. Without day 0 all
  300 surveys agree to $6.7\times10^{-11}$.

Neither the limits nor the engine were changed. JXP accepted both
explanations, and decided to leave the pairs on a bin edge to round-off.

*Tables.* The survey table has the expected 292 800 rows without duplicates,
its outcomes equal a recomputation, and the rates without the rule for 196
drifters from a 100 km box over 100 days (0.131 positive, 0.070 negative) lie
within the pilot's 68% interval. For most of the 53 files only totals, finite
values and pair limits were checked.

## Data

**Model.** A two-layer QG simulation made with pyqg (Abernathey and Coauthors
2022) in the configuration of Ross et al. (2023), as used by
Gutierrez-Villanueva et al. (2025): doubly periodic, 1000 km on a side,
256 × 256 grid points (3.9 km), forced by baroclinic instability near the
deformation scale (wavelength about 92 km). We use the upper layer, one field
per day, and days 1825–7199 of the file (14.7 yr, after a 5 yr spin-up).

**Tiles and releases.** The domain is cut into 100 non-overlapping 100 km
tiles, the same as in the full-sampling study. Every release puts all three
boxes and all four lattices at the centre of every tile: 112 500 drifters.
There are 53 releases, 100 days apart, each followed for up to 1095 days. This
gives 5300, 5200, 5000, 4600 and 4300 surveys per design for the five survey
lengths, from 53, 52, 50, 46 and 43 releases.

**Size.** $5.9\times10^{9}$ drifter-days; 12.5 h on ten processes; all 53
releases finished without error.

**Compared with.** For the same 100 km tiles: full sampling, and 10 and 50
gliders (pairs of distinct gliders at most 8 h apart). These tables hold 5300,
2900, 1400, 700 and 400 non-overlapping surveys for the five lengths. The
paper's realizations A and B (121 drifters at 10 km spacing on a 100 km box,
100 days) were used only for validation.

**Products.**

| Product | Where |
|---|---|
| Pair sums per release, tile, design, day and bin (53 files, 31 GB) | `$OS_DATA/QG/DrifterSF/qg_drifter_sf_r*.nc` |
| One row per survey (292 800 rows) | `Outputs/qg_drifter_howbig_realizations.parquet` |
| Rates per design, estimate, rule and level | `Outputs/qg_drifter_howbig_rates.csv` |
| Bias by time since release | `Outputs/qg_drifter_howbig_ages.csv` |
| Pair counts and spread by day | `Outputs/qg_drifter_howbig_pairs.csv` |
| Drifters beside gliders and full sampling | `Outputs/qg_drifter_howbig_beside.csv` |
| Drifter survey against full sampling of its own tile | `Outputs/qg_drifter_howbig_paired.csv` |
| Smallest sufficient designs | `Outputs/qg_drifter_howbig_mindesign.csv` |

## Results

All rates are for the band mean $M_3$ at the 95% level unless stated.
$\epsilon_{\rm fit}$ gives the same picture (best lead value 0.346, same
design).

### The drifters disperse and the pairs run out

![Drifter positions after release](../Figures_new/fig_drifter_tracks.png)

**Figure 1.** One release of 196 drifters (model day 5100, one tile), from a
100 km box (top) and a 10 km box (bottom), on days 0, 10, 25, 50, 100 and 365.
The red square is the seeding box; the dashed line is the 1000 km periodic
domain, with positions unwrapped. The axis range grows from left to right. The
100 km lattice has left its box in filaments by day 10. The 10 km cluster is
still one filament on day 25. After a year both are spread over the scale of
the domain. This is an illustration: one tile of one release.

Averaged over all tiles and releases, the rms distance from the release
centre for the 100 km box grows from 44 km on day 0 to 206 km on day 100,
400 km after a year and 568 km after two. After 100 days the size of the
seeding box hardly matters (193 and 200 km for the 10 and 50 km boxes).

The number of pairs in 15–70 km falls accordingly. With 196 drifters from a
100 km box there are 12 408 pairs a day at release, 1739 on day 100, 331 after
a year and 98 after three. With 30 drifters there are 252, 36, 7 and 2.

![Pair counts](../Figures_new/fig_drifter_paircounts.png)

**Figure 2.** Left: mean number of pairs per day in 15–70 km against time
since release (plus one day, so that day 0 shows), for 30 to 196 drifters
(colours) and the three seeding boxes (line styles). The 10 km box has no
pairs in the band at release. Middle: pairs per 5 km bin in the poorest
25-day batch of a 1 yr survey from a 100 km box (median and 5–95% range); the
red line is the 100-pair rule and the grey band is 15–70 km. The 15–20 km bin
is the first to fail. Right: fraction of surveys from a 100 km box that fail
the rule.

The 100-pair rule therefore removes long surveys. With 196 drifters from a
100 km box, 0.00 of 1 yr surveys fail it, 0.13 of 2 yr surveys and 0.97 of
3 yr surveys. With 100 drifters 0.68 already fail at 1 yr. At 3 yr, 0.95–1.00
of all surveys fail, in every design.

### No design establishes the sign with the lead choices

**Table 1.** Fraction of surveys that establish the positive sign / report the
negative sign. The box is the seeding box. "Lead" is the pooled estimate with
the 100-pair rule. Wilson 68% half-widths are 0.008 or less if the surveys
were independent, which they are not (see Discussion).

| Design | Estimate | 100 d | 182 d | 1 yr | 2 yr | 3 yr |
|---|---|---|---|---|---|---|
| Full sampling, 100 km tile | | 0.18 / 0.01 | 0.29 / 0.01 | 0.47 / 0.00 | 0.72 / 0.00 | 0.84 / 0.00 |
| 10 gliders, 100 km | | 0.12 / 0.02 | 0.19 / 0.02 | 0.28 / 0.01 | 0.44 / 0.00 | 0.59 / 0.00 |
| 50 gliders, 100 km | | 0.14 / 0.02 | 0.23 / 0.01 | 0.37 / 0.01 | 0.60 / 0.00 | 0.75 / 0.00 |
| 100 drifters, 10 km | lead | 0.03 / 0.14 | 0.05 / 0.19 | 0.07 / 0.18 | 0.00 / 0.00 | 0.00 / 0.00 |
| | mean of batches, no rule | 0.00 / 0.04 | 0.01 / 0.05 | 0.03 / 0.02 | 0.14 / 0.00 | 0.26 / 0.00 |
| 196 drifters, 10 km | lead | 0.03 / 0.15 | 0.06 / 0.20 | 0.10 / 0.28 | 0.14 / 0.30 | 0.02 / 0.02 |
| | pooled, no rule | 0.03 / 0.16 | 0.06 / 0.22 | 0.11 / 0.31 | 0.16 / 0.35 | 0.18 / 0.36 |
| | mean of batches, no rule | 0.00 / 0.04 | 0.01 / 0.05 | 0.04 / 0.01 | 0.20 / 0.00 | 0.37 / 0.00 |
| 100 drifters, 50 km | lead | 0.07 / 0.22 | 0.11 / 0.36 | 0.09 / 0.20 | 0.00 / 0.00 | 0.00 / 0.00 |
| | mean of batches, no rule | 0.03 / 0.06 | 0.04 / 0.04 | 0.14 / 0.00 | 0.45 / 0.00 | 0.65 / 0.00 |
| 196 drifters, 50 km | lead | 0.07 / 0.23 | 0.11 / 0.38 | 0.18 / 0.51 | 0.21 / 0.51 | 0.01 / 0.03 |
| | pooled, no rule | 0.07 / 0.23 | 0.11 / 0.38 | 0.18 / 0.51 | 0.23 / 0.57 | 0.26 / 0.59 |
| | mean of batches, no rule | 0.02 / 0.06 | 0.04 / 0.03 | 0.17 / 0.00 | 0.63 / 0.00 | 0.86 / 0.00 |
| 100 drifters, 100 km | lead | 0.12 / 0.06 | 0.20 / 0.09 | 0.09 / 0.03 | 0.00 / 0.00 | 0.00 / 0.00 |
| | mean of batches, no rule | 0.08 / 0.03 | 0.14 / 0.01 | 0.37 / 0.00 | 0.72 / 0.00 | 0.83 / 0.00 |
| 196 drifters, 100 km | lead | 0.13 / 0.07 | 0.22 / 0.12 | 0.32 / 0.20 | 0.35 / 0.20 | 0.01 / 0.01 |
| | pooled, no rule | 0.13 / 0.07 | 0.22 / 0.12 | 0.32 / 0.20 | 0.40 / 0.24 | 0.43 / 0.24 |
| | mean of batches, no rule | 0.09 / 0.03 | 0.16 / 0.01 | 0.51 / 0.00 | 0.94 / 0.00 | 0.99 / 0.00 |

Designs with 30 or 49 drifters never exceed 0.11 (lead) or 0.19 (mean of the
batches); the full table is in `qg_drifter_howbig_rates.csv` and in Figure 3.

- **The best lead result is 0.35** (0.347, 68% interval 0.340–0.354): 196
  drifters, 100 km box, 2 yr. The target is 0.90. Full sampling of the 100 km
  tile gives 0.72 at 2 yr.
- **Drifters report the wrong sign.** The same best design reports a negative
  cascade in 0.20 of surveys. From a 50 km box, 196 drifters report it in 0.51
  of 1 yr surveys, against 0.18 positive. Ten gliders report it in 0.01 of
  1 yr surveys, full sampling in 0.00.
- **More drifters raise the wrong-sign rate.** From a 50 km box at 182 d,
  without the rule, it is 0.25, 0.31, 0.36 and 0.38 for 30, 49, 100 and 196
  drifters.
- **A larger seeding box is better.** At 1 yr with 196 drifters the lead
  positive rate is 0.10, 0.18 and 0.32 for 10, 50 and 100 km. Boxes above
  100 km were not run.
- **Dropping the rule does not rescue the pooled estimate.** It then reaches
  0.43 at best (196 drifters, 100 km, 3 yr), with 0.24 wrong.

![Sign rates for all designs](../Figures_new/fig_drifter_sign.png)

**Figure 3.** Fraction of surveys for all 60 designs, 95% level. Columns:
seeding box. In each panel, number of drifters against survey length. Top row:
positive sign established with the lead choices (pooled, 100-pair rule).
Middle row: negative (wrong) sign reported by the pooled estimate without the
rule. Bottom row: positive sign established by the mean of the batches without
the rule. The red line encloses cells at or above 0.90; there are two, both in
the bottom row.

![Drifters beside gliders and full sampling](../Figures_new/fig_drifter_vs_full.png)

**Figure 4.** Left: fraction establishing the positive sign for a 100 km box,
against survey length. Black: full sampling of the tile. Grey: 10 and 50
gliders. Colours: drifters, with the lead choices (solid) and with the mean of
the batches without the rule (dashed). The solid drifter curves stay below
full sampling and fall to zero as the 100-pair rule fails. Right: fraction
reporting the wrong sign; drifters use the pooled estimate without the rule,
for 196 (solid) and 30 (dashed) drifters and the three boxes. Bars are 68%
Wilson intervals that treat the surveys as independent.

### The mean of the batches passes for one design

The mean of the batches, without the 100-pair rule, behaves differently. For
196 drifters from a 100 km box it establishes the positive sign in 0.942
(0.938–0.945) of 2 yr surveys and 0.992 of 3 yr surveys, with no wrong sign in
either. At the 99% level the values are 0.82 and 0.96 (Figure 5). No other
design of the 60 reaches 0.90: the next are 0.86 (196 drifters, 50 km, 3 yr)
and 0.83 (100 drifters, 100 km, 3 yr).

Three qualifications belong with this number.

1. It holds only without the 100-pair rule. With the rule the same design
   gives 0.82 at 2 yr and 0.03 at 3 yr.
2. It exceeds full sampling of the 100 km tile (0.72 and 0.84). It is not a
   measurement of the box (see Discussion).
3. It was the second estimate, not the lead. Choosing it now for its outcome
   would be post hoc.

![Sign rates at the 99% level](../Figures_new/fig_drifter_sign_99.png)

**Figure 5.** As Figure 3, at the 99% level. The picture is the same. One
cell is at or above 0.90: the mean of the batches without the rule, 196
drifters, 100 km box, 3 yr (0.96).

### The bias after release

Table 2 pools all tiles and releases and sorts the pairs by time since
release.

**Table 2.** Band mean $M_3$ over the reference, by time since release, for
196 drifters (standard error from the scatter between releases), and the mean
increment $S_1$ at 40–45 km for the 100 km box.

| Days since release | 10 km box | 50 km box | 100 km box | $S_1$, 100 km box (cm/s) |
|---|---|---|---|---|
| 0–1 | no pairs | 0.76 (0.10) | 0.96 (0.03) | 0.00 |
| 1–5 | 0.30 (see note) | 1.93 (0.12) | 1.36 (0.05) | 0.82 |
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

Note: the 10 km box has very few pairs beyond 15 km at 1–5 days. The
jackknife error of that entry is 2.0; do not read a value from it.

- On day 0 the 100 km lattice gives 0.96 of the reference. The estimator is
  sound when the positions are unrelated to the flow.
- Then the pairs separate on average: $S_1 > 0$. At 40–45 km,
  $S_1/\sqrt{S_2}$ peaks at 0.27 for the 100 km box, 0.57 for the 50 km box
  and 0.97 for the 10 km box.
- Over the same days $M_3$ falls. At 10–25 days it is −0.10, −0.94 and −3.14
  times the reference for the 100, 50 and 10 km boxes. This is the corrected
  moment: the $S_1$ terms have already been removed.
- Recovery is slow. At 200–300 days the ratio is still 0.75, 0.67 and 0.49.
- It levels off at $0.89 \pm 0.01$, not at 1, for all three boxes.
- With 30 drifters the curve is the same in the 10 and 50 km boxes within
  about two combined errors after day 5. In the 100 km box it differs over the
  first 75 days (for example 0.76 against 1.36 at 1–5 days) and agrees after.

![Bias after release](../Figures_new/fig_drifter_bias.png)

**Figure 6.** Top: $M_3$ over the full-sampling reference against time since
release (midpoint of each age class), for the three seeding boxes, with 196
(solid) and 30 (dotted) drifters. Open symbols mark the 10 km box at 1–5 days,
which has few pairs and carries the jackknife error. Bottom: $S_1/\sqrt{S_2}$
at 40–45 km, a measure of how strongly the pairs separate on average.

The whole curve $S_{3,c}(r)$ shows the same thing (Figure 7). For 196
drifters the median survey does not follow the truth. In 15–70 km it is
negative at every survey length for the 10 and 50 km boxes. For the 100 km
box it is at most $0.26\times10^{-5}$ m$^3$ s$^{-3}$, where the truth rises
to about $2\times10^{-5}$. Beyond 200 km the median is $-1$ to
$-2\times10^{-5}$ for every box, where the truth is near zero.

![Ensemble of surveys, 196 drifters](../Figures_new/fig_drifter_ensemble.png)

**Figure 7.** $S_{3,c}(r)$ for 196 drifters. Rows: seeding box. Columns:
survey length (100 d, 1 yr, 3 yr). Thin lines: up to 100 surveys. Shaded:
16–84% of all surveys. Thick line: drifter median. Red dashed: median of full
sampling of a 100 km tile for the same survey length (a tile holds no pairs
beyond about 140 km). Black: the truth. Grey band: 15–70 km. Bins with fewer
than 100 pairs are omitted. The y range differs between rows and is set by the
band below 75 km, so wide bands at large $r$ are cut.

![Ensemble of surveys, 30 drifters](../Figures_new/fig_drifter_ensemble_n30.png)

**Figure 8.** As Figure 7, for 30 drifters. The medians are similar and the
scatter is larger: the number of drifters changes the noise far more than the
bias. The
median for the 100 km box is jagged; one bin is omitted in two of its panels
for lack of pairs.

### A drifter survey against its own tile

Each 100-day drifter survey was paired with full sampling of the same tile
over the same days (5300 pairs of surveys, 196 drifters).

**Table 3.** Drifter survey against full sampling of its own tile, 100 d,
pooled estimate.

| Seeding box | Drifter mean over full-sampling mean | Scatter, drifters / full (units of the reference) | Correlation |
|---|---|---|---|
| 10 km | −1.97 ± 0.08 | 5.05 / 1.31 | 0.03 |
| 50 km | −1.22 ± 0.04 | 2.86 / 1.31 | 0.08 |
| 100 km | 0.08 ± 0.02 | 1.28 / 1.31 | 0.12 |

Over 100 days a drifter survey says almost nothing about its own tile, even
when seeded over the whole tile.

### The batch-means error with drifters

For gliders and full sampling the batch-means error has its nominal coverage.
For the pooled drifter estimate it does not. The ratio of the median error
estimate to the true scatter between surveys is 0.50 at 100 d for 196 drifters
from a 100 km box, and 0.11–0.31 for 196 drifters at 1 yr or longer in all
three boxes. For the mean of the batches the same ratio is 0.69–1.01 at 1 yr
or longer.

## Discussion

### The cause

*Measured.* The bias follows the separation of the pairs. It is largest for
the small boxes, where $S_1/\sqrt{S_2}$ is largest; it is deepest at 10–25
days, somewhat after $S_1/\sqrt{S_2}$ peaks; and it decays as $S_1$ decays
(Table 2, Figure 6). In the first days the ratio is above 1 for the 50 and
100 km boxes. On day 0, before the flow has arranged the
drifters, the 100 km lattice shows almost none (0.96). The pilot found the
same pattern with random seeding instead of lattices.

*Inferred.* Drifters released close together sample the flow conditionally:
at a given time after release, the pairs found at separation $r$ are those
that the flow has carried apart to $r$. That is not the unconditional
ensemble behind $\langle\delta u_L^3\rangle = \tfrac{3}{2}\epsilon r$. The
centring removes the mean separation velocity $S_1$ but not the change in the
shape of the distribution.

*Not identified.* Why the corrected moment turns negative rather than
positive. In the pilot the term removed by the centring, $3 S_1 S_2$, was about
ten times the true signal at 10–25 days, so the uncorrected $S_3$ would err
the other way. We did not study the mechanism.

### Why adding drifters does not help

The bias is a property of the pairs, not of their number: 30 and 196 drifters
give nearly the same curve (Figure 6). More drifters reduce the noise around
a biased value. A test that sees a small error around a negative value
reports a negative cascade, so the wrong-sign rate rises with $n$.

The pooled estimate makes this worse in two ways. First, pooling weights by
pairs, and most pairs occur in the biased early days (12 408 a day at release
against 331 after a year). The mean pooled survey from a 100 km box is only
0.08 of the reference at 100 d and 0.28 at 3 yr; from a 50 km box it is
negative at every length (−1.20 to −0.44). Second, the error estimate is too
small, by a factor of three to nine for 196 drifters at 1 yr or longer. We
think this is because the pooled value is set by the first batches while the
error comes from the scatter of all batches, but we did not test that.

### Why the mean of the batches does better, and what it measures

Equal weight per batch gives the crowded early days less influence. The mean
survey of 196 drifters from a 100 km box is then 0.53 of the reference at
1 yr and 0.69 at 2 yr, against 0.20 and 0.26 pooled, and its error estimate is
close to honest (0.96 of the scatter at 2 yr).

But by then the drifters are no longer in the box. After 2 yr they are 568 km
(rms) from their release in a 1000 km periodic domain. The late batches sample
the whole domain, which holds far more independent eddies than one 100 km
tile. We think that is why this estimate passes full sampling of the tile
(0.94 against 0.72 at 2 yr); it was not tested separately. In the ocean the
equivalent statement is that a long drifter experiment measures a regional
average along the drift, not the patch where the drifters were released.

### Compared with gliders

- Gliders stay in the box. They are biased low by 5–10% but almost never
  report the wrong sign (0.02 or less).
- At 100 days and a 100 km box, drifters are no better than ten gliders at
  establishing the sign (0.12–0.13 against 0.12) and report the wrong sign
  2.5 to 3 times as often (0.060–0.070 against 0.024).
- The glider study found a sufficient design within the lead choices: 30
  gliders in a 200 km box reach 0.94 at 2 yr. The drifter study did not.

### Implications for the paper

The paper's conclusions for 100-day surveys hold, now from 5300 surveys per
design instead of two:

- The drifters disperse and give sparse coverage of the box.
- More platforms do not resolve the ambiguity: no drifter design exceeds 0.13
  at 100 d; ten gliders give 0.12 and full sampling 0.18.
- A single 100-day survey cannot reliably recover the sign. At that length
  this is mostly the box and the duration, not the platform.

Two statements are incomplete:

- That the cascade is "present but missed" by drifters. Some drifter surveys
  report the opposite sign (0.06–0.07 at 100 d; up to 0.51 for longer surveys
  from a 50 km box).
- That realization A is a matter of which eddies were sampled. A drifter
  value near zero is the average outcome at 100 days (0.08 of the reference
  for 196 drifters, 0.12 for 100), because of the bias. And with a
  correlation of 0.12 between a drifter survey and its own tile, agreement as
  in realization B is, we infer, mostly chance.

The paper's runs used 121 drifters and velocities from differenced positions.
The nearest designs here have 100 and 196 drifters and use model velocities.
The current `.tex` source was not checked; the quotations are from the PDF.

### Implications for experiment design

These follow from the results but none was tested as a design.

- Do not pool drifter pairs over a deployment with pair weighting. The early
  days dominate and are biased.
- Seed widely. The 100 km box gives higher positive rates than 50 or 10 km
  for 196 drifters at every survey length up to 2 yr (at 3 yr the 100-pair
  rule removes nearly all surveys), and its early bias is the smallest.
- Even with equal weight per batch and no 100-pair rule, only 196 drifters
  for 2 yr sufficed here. Expect the 15–20 km bin to run out of pairs first.
- Treat the result as a regional statistic.

### Limitations and what was not checked

- **The 0.89 plateau is unexplained.** About 5% comes from interpolation and
  the lattice (0.952 on day 0). The rest is not accounted for. Gliders are
  also 5–10% low.
- **The number of independent surveys is unknown.** Releases are 100 days
  apart and overlap for longer surveys; all tiles share one domain and one
  model run. The 2 and 3 yr rates rest on 46 and 43 releases. Across releases
  the rates scatter 0.83–1.42 times the binomial value (median about 1.1), so
  the quoted 68% intervals are too narrow, most of all for long surveys.
- **Remedies were not tried:** leaving out the first months, other weights,
  repeated releases, seeding boxes above 100 km.
- **The negative median beyond 200 km** (Figure 7) was not studied. The early
  dispersing pairs are the likely cause.
- **Two validation checks failed their stated limits** (Methods). We traced
  the causes and JXP accepted them; the checks were not redesigned and
  passed.
- **One model.** Upper layer of one two-layer QG run, statistically
  homogeneous and doubly periodic. Drifters that leave the box still sample
  the same turbulence; in the ocean they would not.
- **Ideal drifters.** No position or velocity noise, no drogue loss, and
  model velocities instead of differenced positions.

## Conclusion

In this QG model, drifter pairs give a biased third-order structure function
for months after release. The bias coincides with the mean separation of the
pairs, is strongest for small seeding boxes, and hardly depends on the number of
drifters. With the estimate and the sampling rule fixed beforehand, no
deployment of up to 196 drifters, from boxes of up to 100 km and for up to
3 yr, establishes the sign of the inverse cascade in more than 0.35 of
surveys, and up to half of the surveys report the wrong sign. Averaging
25-day batches with equal weight, and dropping the 100-pair rule, gives 0.94
for 196 drifters from a 100 km box after 2 yr; that value was not the lead
estimate, depends on one model run, and measures the domain rather than the
box. Both numbers should be quoted together. For 100-day surveys the paper's
conclusion stands: more platforms do not resolve the sign. Its explanation
should add that drifters are biased, not only noisy.

## References

Abernathey, R., and Coauthors, 2022: pyqg/pyqg: A python solver for
quasigeostrophic systems. Zenodo, https://doi.org/10.5281/zenodo.6563667.

Bernard, D., 1999: Three-point velocity correlation functions in
two-dimensional forced turbulence. *Physical Review E*, **60** (5), 6184–6187,
https://doi.org/10.1103/PhysRevE.60.6184.

Forget, G., 2021: IndividualDisplacements.jl: a Julia package to simulate and
study particle displacements within the climate system. *Journal of Open
Source Software*, **6** (60), 2813, https://doi.org/10.21105/joss.02813.
(The paper cited by the Drifters.jl repository,
https://github.com/JuliaClimate/Drifters.jl.)

Frisch, U., 1995: *Turbulence: The Legacy of A. N. Kolmogorov*. Cambridge
University Press, Cambridge.

Gutierrez-Villanueva, M. O., B. D. Cornuelle, S. T. Gille, M. R. Mazloff, and
D. Balwada, 2025: An improved methodology to estimate cross-scale kinetic
energy transfers from third-order structure functions using regularized
least-squares. *Journal of Atmospheric and Oceanic Technology*.

Kolmogorov, A. N., 1941: Dissipation of energy in the locally isotropic
turbulence. *Doklady Akademii Nauk SSSR*, **32**, 16–18.

Lindborg, E., 1999: Can the atmospheric kinetic energy spectrum be explained
by two-dimensional turbulence? *Journal of Fluid Mechanics*, **388**, 259–288,
https://doi.org/10.1017/S0022112099004851.

MeshArrays.jl: software, https://github.com/JuliaClimate/MeshArrays.jl
(version 0.5.5 used). No formal citation is given here; see the repository.

Ross, A., Z. Li, P. Perezhogin, C. Fernandez-Granda, and L. Zanna, 2023:
Benchmarking of machine learning ocean subgrid parameterizations in an
idealized model. *Journal of Advances in Modeling Earth Systems*, **15** (1),
e2022MS003258, https://doi.org/10.1029/2022MS003258.
