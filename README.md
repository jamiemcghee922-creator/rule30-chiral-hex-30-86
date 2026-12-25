# Chiral Freezing, Sector Valves, Furnace Caging, and Period-4 Seam Breathers in Alternating Rule 30 / Rule 86 Hexagonal Networks

**Author:** Jamie McGhee  
**Date:** 25 December 2026 (ACST, UTC+9:30)

This repository is a private, GitHub-ready package of one research note. It has not been published from this folder.

## Scope

The note studies rings of six sectors, and a 6×6 periodic hexagonal torus, in which each sector runs Rule 30 or its mirror, Rule 86. It reports:

1. Same-chirality `30^6` stays chaotic (lock-in 0.0000). Alternating `(30/86)^3` freezes (lock-in 0.9914). The LL seam is a one-way firewall because `0 XOR (1 OR R) = 1`. OR-seams melt the crystal to 0.0593. Expanding rings of perimeter `6t` do not freeze.
2. The three LL seams are independent one-third valves. Random pinholes give a smooth crossover, not a cliff at zero.
3. On the 2D 6×6 periodic hexagonal torus, alternating chirality does not percolate, and one chaotic `30^6` furnace stays caged inside a one-hexagon halo.
4. Freeze time grows linearly, about `2.82 W`. RR pockets are crushed. The permanent breathers found on LL seams are two period-4 species. A `K = 12` Kleene return at `t+4` and `t+8` is recorded, together with the later entry of unknown symbols at `t+10`.
5. A single core-bit flip usually kills a breather, several breathers on one hexagon add linearly, and the coupled 2D torus quenches a seeded breather.

These are discrete cellular-automaton results. They are not a physical claim, and they are not a solution of any Wolfram Rule 30 Prize problem. A targeted literature search on 26 December 2026 found no prior published work on this spatially alternating setup; that search is summarised in the Related Work section of the note. Absence of a hit is not a proof of novelty.

## Files

| Path | Contents |
|---|---|
| `PAPER.md` | The note |
| `PAPER.pdf` | The same note, rendered |
| `src/` | Reproduction scripts, using paths relative to the script location |
| `data/` | JSON output of those scripts |
| `figures/` | The six figures used in the note |
| `verify/check_results.py` | Checks of the quoted numbers, plus short algebraic and Kleene checks |
| `verify_all.sh` | One-command check |
| `LICENSE` | MIT for the code; CC BY 4.0 for the note |
| `CITATION.cff` | How to cite this note |
| `MANIFEST.sha256` | SHA-256 checksums of the packaged files |

## Quick start

Requirements: Python 3, NumPy, and SciPy. Matplotlib is needed only to redraw the figures. No network access is used.

```bash
bash verify_all.sh
```

The command exits with status 0 only if every check passes. It runs `python3 verify/check_results.py data` and then checks `MANIFEST.sha256`. It does not rerun the long random ensembles.

To regenerate the data:

```bash
python3 src/exp1_single_hex_ring.py
python3 src/diag_freeze.py
python3 src/exp2_apex_and_edge_hex.py
python3 src/exp3_multi_hex_flower.py
python3 src/exp4_symmetry_and_frustration.py
python3 src/exp1_valve_threshold.py
python3 src/exp2_2d_torus_lattice.py
python3 src/exp3_asymptotic_scaling.py
python3 src/exp1_breather_census.py
python3 src/exp1_crystal_census.py
python3 src/exp2_breather_control_and_torus.py
python3 src/exp3_nucleation_scaling.py
```

`src/diag_freeze.py` prints the width-scaling counts that are recorded in `data/diag_freeze_width_scaling.json`.

To redraw the figures:

```bash
python3 src/make_figures_phase1.py
python3 src/make_figures_phase2.py
python3 src/make_figures_phase3.py
```

## Licence

The source code (`src/`, `verify/` and `verify_all.sh`) is under the MIT License.
The note (`PAPER.md` and `PAPER.pdf`) is under the Creative Commons Attribution 4.0 International License (CC BY 4.0).
See `LICENSE`.
