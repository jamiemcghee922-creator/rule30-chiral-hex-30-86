# Chiral Freezing, Sector Valves, Furnace Caging, and Period-4 Seam Breathers in Alternating Rule 30 / Rule 86 Hexagonal Networks

**Author:** Jamie McGhee  
**Date:** 25 December 2026 (ACST)  
**Scope:** A discrete cellular-automaton study of rings and a periodic torus built from Rule 30 and its mirror rule, Rule 86. It makes no physical claim, and it is not a solution of any Wolfram Rule 30 Prize problem.

---

## 1. Setup and chiral mirror freezing

Rule 30 updates a cell by

`x(t+1, i) = x(t, i-1) XOR (x(t, i) OR x(t, i+1))`.

Its left-right mirror is Rule 86:

`x(t+1, i) = x(t, i+1) XOR (x(t, i) OR x(t, i-1))`.

A **6-sector hexagonal ring** is a periodic ring of `6W` cells, split into six contiguous sectors of width `W`. Each sector is assigned one elementary rule. Two assignments are compared throughout:

- **Same chirality**, written `30^6`: every sector runs Rule 30.
- **Alternating mirror chirality**, written `(30/86)^3`: the sectors run `30, 86, 30, 86, 30, 86`.

A **seam** is the boundary between two neighbouring sectors. On the alternating ring the six seams split into three of each kind:

- an **LL seam**, where a Rule 86 sector meets a Rule 30 sector, so the two ordered left-hand sides face each other;
- an **RR seam**, where a Rule 30 sector meets a Rule 86 sector, so the two chaotic right-hand sides face each other.

Unless a seam rule is named, neighbouring sectors are **glued**: each boundary cell reads the neighbouring sector's cell as its missing neighbour. An **OR-seam** instead takes the ordinary glued step and then overwrites the spoke cell at index `s×W` with `x(t, s×W - 1) OR x(t, s×W + 1)`, ignoring the spoke cell's own current value `x(t, s×W)`. An **XOR-seam** does the same overwrite with `x(t, s×W - 1) XOR x(t, s×W + 1)`. Periodic lock-in is the fraction of cells whose late-time column is periodic with period at most 32 in the single-ring and valve experiments. Some later census, torus, and breather-control scripts count a column as locked when its period is at most 16, and the nucleation census tests only the periods 1, 2, 4, and 8. That difference is harmless for the period-1, period-2, and period-4 attractors reported here.

From random initial conditions at `W = 64`, `T = 512`, and 30 trials, same-chirality `30^6` stays chaotic: periodic lock-in is **0.0000**, and the zlib ratio of the late spacetime diagram is **1.0009**. Alternating `(30/86)^3` freezes: lock-in is **0.9914**, and the zlib ratio falls to **0.0180**. Replacing the spokes by OR-seams melts that crystal back to **0.0593** lock-in (zlib **0.9836**).

| Assignment | Seam coupling | Density | Periodic lock-in | zlib ratio |
|---|---|---:|---:|---:|
| `30^6` | glued | 0.5003 | **0.0000** | 1.0009 |
| `(30/86)^3` | glued | 0.5020 | **0.9914** | 0.0180 |
| `(30/86)^3` | XOR-seam | 0.5006 | 1.0000 | 0.0051 |
| `(30/86)^3` | OR-seam | 0.5035 | **0.0593** | 0.9836 |

*Table 1. Single hexagonal ring, random initial conditions, `W = 64`, `T = 512`, 30 trials. Source: `data/exp1_single_hex_ring.json`.*

Width scaling of the alternating glued ring, 15 random trials per width, counts a trial as frozen when the whole ring first repeats with period 2 or period 4:

| `W` | `T` | Full-ring freeze | Median freeze time |
|---:|---:|---:|---:|
| 32 | 256 | 13/15 | 101 (`3.16 W`) |
| 64 | 512 | 14/15 | 196 (`3.06 W`) |
| 128 | 1024 | **15/15** | 366 (`2.86 W`) |

*Table 2. Source: `data/diag_freeze_width_scaling.json`, recorded from `src/diag_freeze.py`.*

**Theorem 1 (one-way LL-seam firewall).** Consider an LL seam in the stripe state `...1, 0 | 1, 0...`, so the rightmost cell of the Rule 86 sector is `b = 0` and the leftmost cell of the Rule 30 sector is `c = 1`. The next state of `c` is

`c' = b XOR (c OR R) = 0 XOR (1 OR R) = 1`

for every `R` in `{0, 1}`. No change inside the Rule 30 sector can alter `c`, so no such change can cross the LL seam into the Rule 86 sector. The opposite stripe phase blocks the other direction by the mirror identity. In the random damage ensemble, **0 of 75** single-bit flips cross the LL seam `5|0` on the alternating glued ring. Those 75 flips were placed in sector 0 at offsets `off` in `{2, 32, 61}`, each at least 2 cells from the seam. In the stripe phase `...1, 0 | 1, 0...`, the seam cell `c = 1` blocks a flip from the Rule 30 side at every offset `off >= 1`. In the opposite stripe phase the blocking cell sits one step further in, so a flip at `off = 0` or `off = 1` can cross; the tested offsets avoid that case. On the same-chirality ring the corresponding leak fraction is 1.00. Inside a frozen Rule 30 stripe, the measured left damage speed flips from `v_L = -0.187` in the chaotic same-chirality ring to `v_L = +0.312` in the frozen alternating ring, while `v_R = +1.000` in both.

The stripes nucleate at the three LL seams and travel toward the three RR seams, where they meet and the ring locks.

**Odd versus even rings.** Six sectors is even, so `30/86` alternation closes with no frustrated seam: the 6-arm ring locks at **0.9891**, and the 4-arm ring at **0.9825**. Three sectors is odd. The frustrated ring `30-86-30` still partly freezes, at **0.8575**, because one seam is neither LL nor RR. The rotated triplet `30-86-54` does not freeze: lock-in **0.0000**. Same-chirality `30-30-30` also has lock-in **0.0000**.

**Single-flip mirror-balance quarantine.** Start an alternating ring from a left-right symmetric state, so paired sectors are mirror images. Flip one cell in sector 0. None of 40 trials returns to zero imbalance. On the already frozen stripe, at `t = 256`, **85%** of trials (**34/40**) keep the disturbance inside pair 0, with no leak into pairs 1 and 2 across the LL firewalls. From the random transient at `t = 0`, **65%** stay quarantined in pair 0.

**Negative results from this setup.**

- An OR-seam on the alternating ring melts the crystal to **5.93%** lock-in.
- Expanding equilateral rings, whose perimeter grows as `6t`, do **not** freeze under alternating chirality. With the checkerboard seed `[1,0,1,0,1,0]`, the outer alternating-stripe fraction is **0.5375** for alternating chirality and **0.5000** for same chirality, close to an unstructured half.
- Same-chirality `30^6` does not freeze on the glued ring.

![Figure 1. Same-chirality chaos, alternating-chirality freezing, OR-seam melting, and the one-way LL-seam firewall.](figures/fig1_chiral_freezing_transition.png)

---

## 2. Independent one-third valves and a smooth pinhole crossover

The three LL seams act as three separate valves. At `W = 64`, `T = 1024`, and 40 trials, replacing `k = 0, 1, 2, 3` of the LL spokes by OR-seams drops lock-in in steps of about one third:

| LL spokes replaced by OR-seams | Lock-in | Full-freeze fraction |
|---|---:|---:|
| 0 | **0.9863** | 0.95 |
| 1 | **0.6899** | 0.00 |
| 2 | **0.3834** | 0.00 |
| 3 | **0.1205** | 0.00 |
| all 6 spokes OR | 0.1134 | 0.00 |
| all 3 LL spokes pinned to 1 | **1.0000** | 1.00 |

*Table 3. Source: `data/exp1_valve_threshold.json`.*

Disabling one LL seam melts only the two sectors that touch it. Disabling two melts four sectors. Pinning all three LL spokes to the constant bit 1 enforces the `c = 1` hypothesis of Theorem 1 and gives **100.00%** lock-in, including the rare unfrozen tail.

Random one-bit pinholes on the LL seams, at rate `p` per step, do **not** produce a zero-threshold cliff. They produce a smooth crossover near `p ~ 1/W`. At `W = 64`, `n = 30`:

| `p` | Lock-in |
|---:|---:|
| 0.000 | 0.9909 |
| 0.002 | 0.5820 |
| 0.005 | 0.2037 |
| 0.010 | 0.0543 |
| 0.020 | 0.0020 |
| 0.030 | 0.0000 |

A single impulse explains the smoothness. On a frozen crystal, one pinhole at an LL seam launches a finite bubble of mean peak width **92.25** cells. The single trial (**1/40**, **2.5%**) that returns to the identical phase heals after **176** steps: **97.5%** leave a permanent phase flip of the touched sector pair. The same impulse at an RR seam has mean peak width **3.00** cells, and **47.5%** heal at once.

![Figure 2. Three independent LL valves, the smooth pinhole crossover, and periodic injections.](figures/fig2_valve_melting_threshold.png)

---

## 3. A 2D periodic hexagonal torus and permanent furnace caging

The two-dimensional lattice is a **6×6 periodic hexagonal torus**: 36 hexagons, 108 shared edges, and 72 degree-3 junctions where three hexagons meet at 120 degrees. Each hexagon is itself a 6-sector ring of width `W = 24`. Under uniform alternating chirality, those 72 junctions split exactly into 36 pure-LL junctions and 36 pure-RR junctions.

Coupling at the junctions is a three-way XOR applied with probability `p_couple`, or a three-way majority. A hexagon is counted as hit when late damage from a flipped seed reaches it.

| `p_couple` | `30^6` lock-in | `30^6` hexagons hit / 36 | `(30/86)^3` lock-in | `(30/86)^3` hexagons hit / 36 |
|---:|---:|---:|---:|---:|
| 0.00 | 0.0000 | 1.00 | 0.9959 | 0.58 |
| 0.02 | 0.0000 | 11.25 | 0.9521 | 0.75 |
| 0.05 | 0.0000 | 21.25 | 0.9742 | 0.83 |
| 0.10 | 0.0000 | 27.58 | 0.9806 | 1.17 |
| 0.20 | 0.0000 | 32.42 | 0.9808 | 1.67 |
| 0.50 | 0.0000 | 34.17 | 0.9649 | 1.67 |
| 1.00 | **0.0000** | **34.42** | **0.9343** | **1.83** |

*Table 4. Torus percolation sweep, `W = 24`, `T = 320`, 12 trials per point, corner XOR coupling. Source: `data/exp2_2d_torus_lattice.json`.*

Same chirality percolates immediately: the threshold is `p_c = 0`, and at `p_couple = 0.02` already 31.2% of the hexagons are hit. Alternating chirality does **not** percolate at any tested `p_couple` in `[0, 1]`. Even at `p_couple = 1.00`, global lock-in remains **0.9343**, and only **1.83 / 36** hexagons are hit.

**Furnace caging.** Embed one chaotic `30^6` hexagon at graph distance `d = 0` among 35 alternating crystal hexagons, with corner XOR coupling, `T = 512`, 15 trials. Lock-in by distance is:

| Distance | Hexagons | Lock-in |
|---|---:|---:|
| `d = 0` (the furnace) | 1 | **0.0000** |
| `d = 1` | 6 | **0.6569** |
| `d = 2` | 12 | **0.9907** |
| `d = 3` | 15 | **0.9979** |
| `d = 4` | 2 | **0.9998** |

The furnace stays chaotic. Its six neighbours sit near **two thirds** frozen (**0.6569**), matching the one-third valve of Section 2: each neighbour shares one pure-LL junction with the furnace, so about one third of that neighbour melts, and the damage does not pass on. From `d = 2` outward the torus stays between **0.9907** and **0.9998**. Under majority coupling at the corners, the crystal instead quenches the furnace itself: lock-in is **1.0000** at every distance, including `d = 0`.

![Figure 3. Percolation on the 2D 6×6 periodic hexagonal torus, and caging of one chaotic furnace.](figures/fig3_2d_torus_and_furnace_caging.png)

---

## 4. Linear wedge freezing and the census of period-4 LL-seam breathers

On the alternating glued ring, the median freeze time divided by width settles near **2.82** as `W` grows. At `W = 256`, 40 trials, the median is **2.8203 W**, with 10th and 90th percentiles **2.6984 W** and **2.9445 W**. The measured stripe-wedge speed at `W = 256` is **`v_wedge = 0.3802 ± 0.0327` cells per step** (median 0.3708), so `1 / v_wedge = 2.6302 W`. The remaining gap to 2.82 W is the maximum over six sectors running in parallel, plus settling where the wedges meet at the RR seams.

| `W` | Trials | Frozen by `10 W` | Median `t_freeze / W` |
|---:|---:|---:|---:|
| 16 | 60 | 58/60 | 3.375 |
| 32 | 60 | 59/60 | 3.000 |
| 64 | 60 | 59/60 | 2.984 |
| 128 | 60 | 58/60 | 2.875 |
| 256 | 40 | 37/40 | **2.820** |

*Table 5. Source: `data/exp3_asymptotic_scaling.json`.*

Chaotic pockets placed on purpose at RR seams are not sustained. **40/40** are crushed at `W = 64` (median crush time `0.7344 W`, maximum `0.8438 W`) and **40/40** at `W = 128` (median `0.7344 W`, maximum `0.8750 W`).

The rare unfrozen tail is not an RR pocket. It is a self-sustaining **period-4 breather sitting on an LL seam**, which keeps its two flanking sectors boiling while the other four sectors stay crystal.

**Kleene shielding.** Use three-valued logic `{0, 1, ?}`, where `?` means an unknown exterior bit. On an LL seam, a boundary cell ignores the exterior bit exactly when its own centre bit is 1, because `1 OR ? = 1`. On an RR seam, the left boundary is updated by Rule 30 as `L_ext XOR (...)` and the right boundary by Rule 86 as `R_ext XOR (...)`. Neither side can ignore the exterior. Consequently no RR-seam core is Kleene-autonomous, for any width or period. The exhaustive search finds **0** Kleene orbits on RR seams for `1 <= L <= 5`, `1 <= R <= 5` (so `K = L + R <= 10`) and period at most 12, and **0 / 1,024** RR boilers in the crystal-embedded census.

On LL seams, the same search, again with `1 <= L <= 5`, `1 <= R <= 5` and period `<= 12`, finds **12** Kleene-autonomous orbits, all period-1 alternating stripes, and **0** boilers. The period-4 breather is wider, and a finite Kleene check has to be read carefully. At window `(6, 4)`, total width `K = 10`, unknown symbols enter the 8-bit core `[-5..+2]` of species `A_L` by `t+2`. At window `(7, 5)`, total width `K = 12`, written `1011000|01101`, that 8-bit core returns identically at `t+4` and at `t+8` with **zero** unknown symbols. The same run does **not** stay clean: unknown symbols enter the 8-bit core at `t+10`. So the `K = 12` return is a two-period check against arbitrary exterior bits, not a proof that the core is autonomous for all later times. Permanent survival of the breather is the crystal-embedded observation, where the exterior is an alternating stripe rather than an arbitrary bit.

**Exhaustive 10-bit crystal census.** All `2^10 = 1,024` cores on offsets `[-5..+4]` were embedded in the phase-0 crystal background (`i % 2`) of a `W = 48` hexagon and run for `T = 320`. Exactly **8 / 1,024 (0.781%)** survive as permanent two-sided boilers. All eight are period 4, and they are only two species:

- **Species S**, a mirror-symmetric palindrome on `[-4..+3]`, 4 of the 8 hits: `1000|0001 -> 1100|0011 -> 0110|0110 -> 1011|1101`.
- **Species A_L / A_R**, a chiral mirror pair on `[-5..+2]` and `[-3..+4]`, 3 + 1 of the 8 hits: `11000|011 -> 01100|110 -> 10111|101 -> 10000|001`, and its left-right mirror. The unequal 3 + 1 split comes from the phase-0 background; the opposite background phase gives the mirror split, 1 `A_L` and 3 `A_R`, and still 8 / 1,024 boilers on LL seams and 0 / 1,024 on RR seams.

**Wild census.** Across `W = 32, 64, 128, 256`, 300 random hexagons per width, there are **3,600** LL seams. Exactly **25 / 3,600 (0.694%)** nucleate a breather, with 95% Wilson interval `[0.00471, 0.01023]`. Every wild breather is one of the two census species: **16** species S, **5** `A_L`, **4** `A_R`, **0** others, and **0** on RR seams.

| `W` | LL seams | Breathers | Rate per seam |
|---:|---:|---:|---:|
| 32 | 900 | 8 | 0.00889 |
| 64 | 900 | 8 | 0.00889 |
| 128 | 900 | 5 | 0.00556 |
| 256 | 900 | 4 | 0.00444 |
| pooled | 3,600 | 25 | **0.00694** |

The rate is consistent with being constant in `W` (homogeneity chi-squared **2.054**, `p = 0.5612`). Growth proportional to `W` is rejected (chi-squared **37.55**, `p = 3.52e-8`). Decay proportional to `1/W` is only marginally disfavoured (`p = 0.0897`). Across the 1,200 hexagons, the counts of hexagons with 0, 1, 2, or 3 breathers are **[1175, 25, 0, 0]**, against **[1175.17, 24.65, 0.17, 0.00]** from independent `Binomial(3, 0.00694)` (chi-squared **0.178**, `p = 0.6734`). The pooled bin for two or more breathers has expected count **0.173**, below 5, so this asymptotic chi-squared test has weak validity and little power against repulsion. An exact count is consistent with the same conclusion: the probability of 0 coincidences, given 25 breathers placed in 3,600 seams, is **0.8452**.

![Figure 4. Freeze-time scaling, stripe-wedge speed, and a permanent period-4 LL breather.](figures/fig4_asymptotic_scaling_and_breather.png)

![Figure 5. Species S, species A_L, and the wild census of 25 breathers in 3,600 LL seams.](figures/fig5_breather_census_and_cores.png)

---

## 5. Kill-switch, multi-breather additivity, and Y-junction quenching

A period-4 breather is easy to disturb from inside and hard to disturb from outside.

At `W = 64`, single-bit flips were tried at offsets `dx = -8..+8` and at all 4 phases, **68** tests per species. Those core flips kill the breather and refreeze the hexagon in **61 / 68 (89.7%)** of `A_L` tests, with 6 survivors and 1 mutation, at `dx = 0`, phase 2, from `A_L` to species S. For species S the kill count is **63 / 68 (92.6%)**, with 5 survivors and no mutation. Bulk waves launched from `dx = ±16` and `dx = ±24` kill **0 / 16** of species S and **1 / 16** of `A_L`.

| Species | Core flips that kill | Survived | Mutated | Bulk-wave kills |
|---|---:|---:|---:|---:|
| `A_L` | **61 / 68 (89.7%)** | 6 / 68 | 1 / 68 | 1 / 16 |
| S | **63 / 68 (92.6%)** | 5 / 68 | 0 / 68 | **0 / 16** |

*Table 6. Source: `data/exp2_breather_control_and_torus.json`.*

On one hexagon, `W = 64`, `T = 512`, seeding 1, 2, or 3 live breathers on the three LL spokes gives **100%** survival and exact linear additivity with zero variance. The 36 phase combinations are 4 for one breather, 16 for two, and 16 for three: the three-breather runs fix the first breather at phase 0 and vary the other two, rather than testing all 64 absolute phase triples.

| Live breathers | Phase combinations | Lock-in |
|---:|---:|---:|
| 1 | 4 | **0.7448 ± 0.0000** |
| 2 | 16 | **0.4922 ± 0.0000** |
| 3 | 16 | **0.2422 ± 0.0000** |

The three breathers do not annihilate one another and do not lock phase. Each one keeps its own pair of flanking sectors active. One breather gives lock-in **0.7448**, about 25.5% of cells unlocked rather than one third, because the period-4 core and nearby cells still count as periodic: 18 locked cells in sector 0 and 13 in sector 5, while 1 cell in sector 1 is unlocked.

On the 2D 6×6 torus, `W = 24`, `T = 1024`, one live `A_L` or S breather was seeded on one LL spoke of an otherwise frozen 36-hexagon crystal. Under corner XOR, corner majority, and edge-midpoint XOR, the torus returns to **1.0000** lock-in, with **0 / 36** hexagons boiling. The two frozen neighbours that share that pure-LL 120-degree junction inject a killing bit at `dx = 0`, the core of the breather. With no inter-hexagon coupling, the seeded breather is not quenched in the same way. For species S, 1 hexagon remains boiling: the host hexagon at `d = 0` has lock-in **0.8264**, and the torus-wide lock-in over all 36 hexagons is **0.9952**. For `A_L`, the host hexagon at `d = 0` has lock-in **0.9236**, and the torus-wide lock-in is **0.9979**. A hexagon is counted as boiling only when its lock-in is below 0.90, so `A_L` is recorded as 0 boiling hexagons even without coupling, although 11 of the host's 144 cells are unlocked.

![Figure 6. Single-bit kill maps, linear multi-breather additivity, and quenching on the 2D torus.](figures/fig6_kill_switch_and_multi_breather.png)

---

## Epistemic scope

**Proved, by direct Boolean identities.**

- Theorem 1: on the stripe, `0 XOR (1 OR R) = 1`, so an LL seam is a one-way firewall.
- On an RR seam, both boundary cells read an exterior bit through an unshielded XOR, so an RR-seam core cannot be independent of its exterior.

**Checked by exhaustive finite computation.**

- Kleene search: 0 RR orbits for `1 <= L <= 5`, `1 <= R <= 5` (`K = L + R <= 10`) and period at most 12; 12 period-1 LL stripe orbits and 0 LL boilers in that range; for the `A_L` core, `K = 12` gives a clean return at `t+4` and `t+8`, but unknown symbols enter at `t+10`. That limited return is rechecked in `verify/check_results.py`.
- Crystal census of all 1,024 ten-bit cores: 8 two-sided LL boilers, all period 4, in the two species above; 0 RR boilers.

**Measured, not proved for every width.**

- The lock-in fractions, valve staircase, pinhole crossover, torus caging, wedge speed, nucleation rates, kill-switch counts, and torus quenching are deterministic simulation results for the stated widths, times, and trial counts.

**Negative results, stated plainly.**

- Same-chirality `30^6` stays chaotic on the glued hexagonal ring (lock-in 0.0000).
- OR-seams melt the alternating crystal (lock-in 0.0593).
- RR seams host no breather in the searches above.
- Expanding rings of perimeter `6t` do not freeze.
- The pinhole response is a smooth crossover, not a sharp cliff at zero pinhole rate.

**Novelty.** A targeted literature search on 26 December 2026 is summarised in Related Work below. Not finding a prior statement is not a proof of novelty.

**No physical claim.** Every statement above is about discrete cellular-automaton dynamics on rings and on one periodic hexagonal torus.


## Related Work

Rule 30 and its left-right mirror, Rule 86, are standard elementary cellular automata. Wolfram's 1983 review set out the numbering of the elementary rules, and *A New Kind of Science* (2002) returned to Rule 30 at length. The later notes below study these rules one at a time, or study hybrid automata that assign different rules to different cells. None of them joins alternating Rule 30 and Rule 86 sectors on one ring.

- mishmesh (2026), "Rule 30's crystal front", records the one-step Boolean sensitivity of Rule 30: for `f(l, c, r) = l XOR (c OR r)`, a difference at the right input `r` gets through only when `c = 0`, and is blocked when `c = 1`. That is the same one-step shielding used in Theorem 1 for the LL-seam firewall, and in the Kleene shielding of the period-4 breathers.
- E. Chan-López and A. Martín-Ruiz (2026), "Symmetric Nonlinear Cellular Automata as Algebraic References for Rule 30", compare left-permutive Rule 30 and its mirror, right-permutive Rule 86, each on its own, against the symmetric rules 22, 126, and 150.
- T. Nersissian (2026), "Diagonal Periods and Newton Supports of Rules 30, 86 and 135", studies the diagonal periods of Rules 30, 86, and 135 separately, without spatial coupling between different rules.
- Puente Labs (2026), "Can Rule 30 Carry a Bit? Gliders, Domain Walls and Affine Factors", proves that certain domain walls inside uniform Rule 30 do not merge.
- J. Spencer (2013), "Cellular Automata in Cryptographic Random Generators", studies hybrid cellular automata, including linear hybrids such as rules 90 and 150, and notes Rules 30 and 86 individually as nonlinear left-toggle or right-toggle rules. It does not couple alternating Rule 30 and Rule 86 sectors in space.

A targeted search on 26 December 2026 found no prior published work on spatially alternating Rule 30 / Rule 86 chiral rings, LL-seam firewalls, furnace caging, or period-4 LL-seam breathers. Absence of a hit is not a proof of novelty.

## References

- 1. S. Wolfram, "Statistical mechanics of cellular automata", *Reviews of Modern Physics* 55 (1983), 601–644.
- 2. S. Wolfram, *A New Kind of Science*, Wolfram Media, 2002.
- 3. mishmesh, "Rule 30's crystal front", 16 October 2026, `https://mishmesh.net/notes/rule30-crystal-front/`.
- 4. E. Chan-López and A. Martín-Ruiz, "Symmetric Nonlinear Cellular Automata as Algebraic References for Rule 30", arXiv:2604.00165, 2026, `https://arxiv.org/abs/2604.00165`.
- 5. T. Nersissian, "Diagonal Periods and Newton Supports of Rules 30, 86 and 135", arXiv:2609.25077, 18 September 2026, `https://arxiv.org/abs/2609.25077`.
- 6. Puente Labs, "Can Rule 30 Carry a Bit? Gliders, Domain Walls and Affine Factors", 19 December 2026, `https://puentelabs.org/notes/rule-30/`.
- 7. J. Spencer, "Cellular Automata in Cryptographic Random Generators", arXiv:1306.3546, 15 June 2013, `https://arxiv.org/abs/1306.3546`.

---

## Reproducibility

From the package root:

```bash
bash verify_all.sh
```

That command checks every number quoted above against `data/`, reruns the short algebraic, Kleene, and dynamical checks, and verifies `MANIFEST.sha256`. It does not repeat the long random ensembles.

To regenerate the data, run the scripts in `src/`. They write into `data/` using paths relative to the script location. The figure scripts are `src/make_figures_phase1.py`, `src/make_figures_phase2.py`, and `src/make_figures_phase3.py`.

Requirements: Python 3, NumPy, and, for the nucleation statistics and the symmetry tests, SciPy. Matplotlib is needed only to redraw the figures.
