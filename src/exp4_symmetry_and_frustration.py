#!/usr/bin/env python3
"""Single-flip mirror-balance quarantine and odd/even ring frustration.

T1: one-bit flips on a D3-symmetric alternating Rule 30 / Rule 86 hexagon.
T4: odd 3-arm rings versus even 4-arm and 6-arm rings.
"""
import json, os, zlib, math
import numpy as np
from scipy import stats
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp1_single_hex_ring import run_ring, step_ring, build_rule_array, LUT30, LUT86, LUT54, period_lock_fraction

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

def test_t1_symmetry_breaking():
    """Start with exact mirror-symmetric IC on alt (30/86)^3 hexagon (W=64, T=512),
    so net mirror imbalance I(t) = mean(sec0 XOR mirror(sec1)) == 0 identically (-n + n = 0).
    Flip 1 single cell in Sector 0 at t0 = 0 (and also at t0 = 256, after freezing!).
    Measure whether the symmetry-breaking imbalance heals (returns to 0), freezes to a localized
    defect, or cascades globally!"""
    rng = np.random.default_rng(20261225)
    W = 64
    T = 512
    n_trials = 40
    res = {}

    for flip_time_label, t_flip in [("t0_random_transient", 0), ("t256_frozen_stripe", 256)]:
        healed = 0
        final_imbal = []
        final_total_diff = []
        other_pairs_broken = 0  # did imbalance leak across LL seams into pairs (2,3) or (4,5)?
        for _ in range(n_trials):
            # Build exact D3-symmetric random IC: sec0 random, sec1 = mirror(sec0), repeat x3
            s0 = rng.integers(0, 2, size=W, dtype=np.uint8)
            s1 = s0[::-1].copy()
            pair = np.concatenate([s0, s1])
            init = np.concatenate([pair, pair, pair])

            g_sym = run_ring(init, W, T, "alt", "glued")
            # Verify exact mirror balance before flip: sec0 == mirror(sec1)
            assert np.array_equal(g_sym[:, :W], g_sym[:, W:2*W][:, ::-1])

            # Perturb 1 random cell in Sector 0 at t_flip
            pos = int(rng.integers(0, W))
            _, cell_luts = build_rule_array(W, "alt")
            g_brk = g_sym.copy()
            row = g_sym[t_flip].copy()
            row[pos] ^= 1
            g_brk[t_flip] = row
            for t in range(t_flip, T - 1):
                g_brk[t + 1] = step_ring(g_brk[t], W, cell_luts, "glued")

            # Measure final mirror imbalance in Pair 0 (sec0 vs mirror(sec1))
            imbal0 = float((g_brk[-1, :W] ^ g_brk[-1, W:2*W][::-1]).mean())
            imbal1 = float((g_brk[-1, 2*W:3*W] ^ g_brk[-1, 3*W:4*W][::-1]).mean())
            imbal2 = float((g_brk[-1, 4*W:5*W] ^ g_brk[-1, 5*W:6*W][::-1]).mean())
            tot_diff = float((g_brk[-1] ^ g_sym[-1]).mean())

            if imbal0 == 0.0 and imbal1 == 0.0 and imbal2 == 0.0:
                healed += 1
            if imbal1 > 0.0 or imbal2 > 0.0:
                other_pairs_broken += 1
            final_imbal.append(imbal0)
            final_total_diff.append(tot_diff)

        res[flip_time_label] = {
            "n_trials": n_trials,
            "self_healed_to_zero_frac": round(healed / n_trials, 4),
            "other_pairs_broken_frac": round(other_pairs_broken / n_trials, 4),
            "pair0_final_imbalance_mean": round(float(np.mean(final_imbal)), 4),
            "pair0_final_imbalance_max": round(float(np.max(final_imbal)), 4),
            "total_ring_diff_vs_sym_mean": round(float(np.mean(final_total_diff)), 4),
        }
    return res

def test_t4_three_arm_y_ring():
    """Compare 3-arm ring (3 sectors of width W=64, T=512, n=25 random trials):
      - (30, 30, 30)   [same chirality, odd count]
      - (30, 86, 54)   [120-deg cyclic rotation triplet]
      - (30, 86, 30)   [frustrated! 2 Rule-30 + 1 Rule-86: odd number of mirror flips around ring!]
    WAIT: Notice the topological frustration of 3 arms vs 6 arms!
    On 6 sectors (even), you can alternate 30/86 around the ring with ZERO frustration (3 LL + 3 RR seams).
    On 3 sectors (odd, a Y-junction!), you CANNOT alternate 30/86 without frustration:
      (30, 86, 30) has 1 RR seam, 1 LL seam, and 1 RL seam!
    Let's test whether topological frustration on 3 arms destroys the freezing transition!
    """
    rng = np.random.default_rng(20261225)
    W = 64
    T = 512
    n_tr = 25
    lut_map = {30: LUT30, 86: LUT86, 54: LUT54}
    out = {}
    for name, rules in [("3arm_30_30_30", [30, 30, 30]),
                        ("3arm_30_86_54", [30, 86, 54]),
                        ("3arm_30_86_30_frustrated", [30, 86, 30]),
                        ("4arm_30_86_30_86_even", [30, 86, 30, 86]),
                        ("6arm_30_86_even", [30, 86, 30, 86, 30, 86])]:
        M = len(rules)
        N = M * W
        cell_luts = np.zeros((N, 8), dtype=np.uint8)
        for s, r in enumerate(rules):
            cell_luts[s*W:(s+1)*W] = lut_map[r]
        idx_ar = np.arange(N)
        locks, zrats = [], []
        for _ in range(n_tr):
            grid = np.zeros((T, N), dtype=np.uint8)
            grid[0] = rng.integers(0, 2, size=N, dtype=np.uint8)
            for t in range(T - 1):
                row = grid[t]
                L = np.roll(row, 1)
                R = np.roll(row, -1)
                grid[t + 1] = cell_luts[idx_ar, (L << 2) | (row << 1) | R]
            lf, _ = period_lock_fraction(grid, max_p=32)
            raw = np.packbits(grid[T // 2:].ravel()).tobytes()
            zr = len(zlib.compress(raw, level=9)) / max(1, len(raw))
            locks.append(lf); zrats.append(zr)
        out[name] = {
            "n_sectors": M,
            "lock_frac_mean": round(float(np.mean(locks)), 4),
            "lock_frac_std": round(float(np.std(locks)), 4),
            "zlib_mean": round(float(np.mean(zrats)), 4),
        }
    return out

def main():
    print("=== T1: single-flip mirror-balance quarantine on an alternating 30/86 hexagon ===")
    t1 = test_t1_symmetry_breaking()
    for k, v in t1.items():
        print(f"  {k}: {v}")

    print("=== T4: odd 3-arm rings versus even 4-arm and 6-arm rings ===")
    t4 = test_t4_three_arm_y_ring()
    for k, v in t4.items():
        print(f"  {k:26s} | M={v['n_sectors']} lock={v['lock_frac_mean']:.4f} (+/-{v['lock_frac_std']:.4f}) zlib={v['zlib_mean']:.4f}")

    out_all = {"T1_symmetry_breaking": t1, "T4_topological_frustration": t4}
    out_path = os.path.join(OUT_DIR, "exp4_symmetry_and_frustration.json")
    with open(out_path, "w") as f:
        json.dump(out_all, f, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
