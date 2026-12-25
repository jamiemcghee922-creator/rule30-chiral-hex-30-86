#!/usr/bin/env python3
"""Experiment 2B (non-uniform seeds for apex-outward & equilateral rings) +
Experiment 3: Multi-Hexagon 7-Hex Flower (intra-hex seams + inter-hex 120-deg Y-junctions).
"""
import json, os, zlib
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp1_single_hex_ring import make_lut, LUT30, LUT86, LUT54, period_lock_fraction
from exp2_apex_and_edge_hex import run_apex_outward_cone, run_equilateral_ring_outward

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

def exp2b_nonuniform_seeds():
    """Re-run Geometry II-A and II-B with non-uniform seeds:
      - checkerboard [1,0,1,0,1,0] (matches hexagonal +/- alternating sectors!)
      - single_sector [1,0,0,0,0,0]
    """
    R = 80
    out = {}
    for seed_name, seed in [("checkerboard_101010", [1,0,1,0,1,0]), ("single_100000", [1,0,0,0,0,0])]:
        out[seed_name] = {"cone_glued": {}, "eq_ring": {}}
        for chir in ["same", "alt", "triplet"]:
            # Cone glued
            hist = run_apex_outward_cone(R, chir, "glued", init_seeds=seed)
            ones, tot = 0, 0
            for s in range(6):
                for t in range(R // 2, R + 1):
                    seg = hist[s][t, R - t:R + t + 1]
                    ones += int(seg.sum()); tot += len(seg)
            outer_alt = np.mean([np.mean(hist[s][R][1:] != hist[s][R][:-1]) for s in range(6)])
            out[seed_name]["cone_glued"][chir] = {
                "density_outer_half": round(ones / tot, 4),
                "outer_alt_stripe_frac": round(float(outer_alt), 4),
            }
            # Equilateral ring
            rings = run_equilateral_ring_outward(R, chir, init_ring1=seed)
            rho_eq = float(np.mean([r.mean() for r in rings[R // 2:]]))
            outer_eq = rings[-1]
            alt_eq = float(np.mean(outer_eq != np.roll(outer_eq, -1)))
            # Sector-by-sector density on outer half
            sec_rhos = [round(float(np.mean([r[s*len(r)//6:(s+1)*len(r)//6].mean() for r in rings[R//2:]])), 3) for s in range(6)]
            out[seed_name]["eq_ring"][chir] = {
                "density_outer_half": round(rho_eq, 4),
                "outer_alt_stripe_frac": round(alt_eq, 4),
                "sector_densities": sec_rhos,
            }
    return out

# ------------------------------------------------------------------
# Experiment 3: 7-Hexagon Flower
# ------------------------------------------------------------------
# Hexagon 0 is centre. Hexagons 1..6 surround it at directions s = 0..5.
# Shared outer edges (h1, s1) <-> (h2, s2):
#   - Centre hex 0 edge s meets outer hex (s+1) edge (s+3)%6
#   - Outer hex (s+1) edge (s+2)%6 meets outer hex ((s+1)%6 + 1) edge (s+5)%6
SHARED_EDGES = []
for s in range(6):
    SHARED_EDGES.append((0, s, s + 1, (s + 3) % 6))
    SHARED_EDGES.append((s + 1, (s + 2) % 6, ((s + 1) % 6) + 1, (s + 5) % 6))

# 6 inner 120-degree Y-junction corners where 3 hexagons meet!
# Corner s sits between sector s and sector (s+1)%6 of centre hex 0:
#   - hex 0 at seam s | (s+1)%6  (cell index (s+1)*W - 1 and ((s+1)%6)*W)
#   - hex (s+1) at seam (s+2)%6 | (s+3)%6
#   - hex ((s+1)%6 + 1) at seam (s+4)%6 | (s+5)%6
Y_CORNERS = []
for s in range(6):
    hA = 0;                 seamA = (s + 1) % 6
    hB = s + 1;             seamB = (s + 3) % 6
    hC = ((s + 1) % 6) + 1; seamC = (s + 5) % 6
    Y_CORNERS.append(((hA, seamA), (hB, seamB), (hC, seamC)))

def build_hex_luts(W, chirality):
    lut_map = {30: LUT30, 86: LUT86, 54: LUT54}
    if chirality == "same":
        sr = [30]*6
    elif chirality == "alt":
        sr = [30, 86, 30, 86, 30, 86]
    elif chirality == "triplet":
        sr = [30, 54, 86, 30, 54, 86]
    N = 6 * W
    luts = np.zeros((N, 8), dtype=np.uint8)
    for s, r in enumerate(sr):
        luts[s*W:(s+1)*W] = lut_map[r]
    return luts

def run_flower(init_state, W, T, chirality, inter_mode):
    """init_state shape (7, 6*W). Returns history (T, 7, 6*W)."""
    luts = build_hex_luts(W, chirality)
    N = 6 * W
    idx_ar = np.arange(N)
    hist = np.zeros((T, 7, N), dtype=np.uint8)
    hist[0] = init_state.copy()

    for t in range(T - 1):
        cur = hist[t]
        nxt = np.zeros_like(cur)
        # 1. Intra-hex glued ring step for each of the 7 hexagons
        for h in range(7):
            row = cur[h]
            L = np.roll(row, 1)
            R = np.roll(row, -1)
            nxt[h] = luts[idx_ar, (L << 2) | (row << 1) | R]

        # 2. Inter-hex coupling
        if inter_mode == "none":
            pass
        elif inter_mode == "y_corner_xor":
            # At each of the 6 120-deg Y-junctions, the 3 meeting seam cells couple via 3-way XOR
            # (preserving Z_3 symmetry and mirror symmetry!)
            for (hA, sA), (hB, sB), (hC, sC) in Y_CORNERS:
                iA = sA * W
                iB = sB * W
                iC = sC * W
                v = cur[hA, iA] ^ cur[hB, iB] ^ cur[hC, iC]
                nxt[hA, iA] ^= v
                nxt[hB, iB] ^= v
                nxt[hC, iC] ^= v
        elif inter_mode == "y_corner_maj":
            # 3-way majority at the 6 120-deg Y-junctions
            for (hA, sA), (hB, sB), (hC, sC) in Y_CORNERS:
                iA = sA * W
                iB = sB * W
                iC = sC * W
                maj = 1 if (int(cur[hA, iA]) + int(cur[hB, iB]) + int(cur[hC, iC])) >= 2 else 0
                nxt[hA, iA] = maj
                nxt[hB, iB] = maj
                nxt[hC, iC] = maj
        elif inter_mode == "edge_mid_xor":
            # Across every shared outer edge, sector midpoint cells exchange 1 bit via XOR
            mid = W // 2
            for h1, s1, h2, s2 in SHARED_EDGES:
                i1 = s1 * W + mid
                i2 = s2 * W + (W - 1 - mid)
                v = cur[h1, i1] ^ cur[h2, i2]
                nxt[h1, i1] = v
                nxt[h2, i2] = v
        else:
            raise ValueError(inter_mode)

        hist[t + 1] = nxt
    return hist

def flower_metrics(hist):
    T, H, N = hist.shape
    tail = hist[T // 2:]  # (T/2, 7, N)
    # Lock fraction across all 7*N cells
    flat = tail.reshape(tail.shape[0], H * N)
    locked = np.zeros(H * N, dtype=bool)
    for p in range(1, 17):
        locked |= np.all(flat[p:] == flat[:-p], axis=0)
    raw = np.packbits(flat.ravel()).tobytes()
    zrat = len(zlib.compress(raw, level=9)) / max(1, len(raw))
    return float(flat.mean()), float(locked.mean()), float(zrat)

def main():
    print("=== EXP 2B: NON-UNIFORM SEEDS (R=80) ===")
    e2b = exp2b_nonuniform_seeds()
    for sname, d in e2b.items():
        print(f"Seed: {sname}")
        for mode in ["cone_glued", "eq_ring"]:
            for chir, vals in d[mode].items():
                print(f"  {mode:10s} {chir:7s} | {vals}")

    print("\n=== EXP 3: 7-HEXAGON FLOWER (W=32, T=320, n=15 random trials) ===")
    rng = np.random.default_rng(20261225)
    W = 32
    T = 320
    n_tr = 15
    t0 = T // 4
    e3 = {"W": W, "T": T, "n_trials": n_tr, "runs": {}}

    for chir in ["same", "alt"]:
        e3["runs"][chir] = {}
        for inter in ["none", "y_corner_xor", "y_corner_maj", "edge_mid_xor"]:
            rhos, locks, zrats = [], [], []
            # Damage test: flip 1 cell in centre hex (h=0, sector 0 midpoint) vs at 120-deg Y-corner (h=0, seam 0)
            hex_hit_from_centre = np.zeros(7, dtype=np.float64)
            hex_hit_from_ycorner = np.zeros(7, dtype=np.float64)
            n_hex_reached_centre = []
            n_hex_reached_ycorner = []

            for _ in range(n_tr):
                init = rng.integers(0, 2, size=(7, 6 * W), dtype=np.uint8)
                base = run_flower(init, W, T, chir, inter)
                r, lk, zr = flower_metrics(base)
                rhos.append(r); locks.append(lk); zrats.append(zr)

                # Flip 1: centre hex, sector 0 midpoint at t0
                init_c = base[t0].copy()
                init_c[0, W // 2] ^= 1
                pert_c = run_flower(init_c, W, T - t0, chir, inter)
                diff_c = base[t0:] ^ pert_c
                hit_c = np.any(diff_c, axis=(0, 2))  # length 7
                hex_hit_from_centre += hit_c
                n_hex_reached_centre.append(int(hit_c.sum()))

                # Flip 2: 120-deg Y-corner cell (h=0, seam 1 = idx W) at t0
                init_y = base[t0].copy()
                init_y[0, W] ^= 1
                pert_y = run_flower(init_y, W, T - t0, chir, inter)
                diff_y = base[t0:] ^ pert_y
                hit_y = np.any(diff_y, axis=(0, 2))
                hex_hit_from_ycorner += hit_y
                n_hex_reached_ycorner.append(int(hit_y.sum()))

            rec = {
                "density_mean": round(float(np.mean(rhos)), 4),
                "lock_frac_mean": round(float(np.mean(locks)), 4),
                "zlib_mean": round(float(np.mean(zrats)), 4),
                "centre_flip_hexes_reached_mean": round(float(np.mean(n_hex_reached_centre)), 2),
                "ycorner_flip_hexes_reached_mean": round(float(np.mean(n_hex_reached_ycorner)), 2),
                "centre_flip_per_hex_prob": [round(x, 2) for x in (hex_hit_from_centre / n_tr).tolist()],
                "ycorner_flip_per_hex_prob": [round(x, 2) for x in (hex_hit_from_ycorner / n_tr).tolist()],
            }
            e3["runs"][chir][inter] = rec
            print(f"{chir:4s} {inter:13s} | lock={rec['lock_frac_mean']:.4f} zlib={rec['zlib_mean']:.4f} | hexes_reached: centre={rec['centre_flip_hexes_reached_mean']:.2f}/7 y_corner={rec['ycorner_flip_hexes_reached_mean']:.2f}/7")

    out_all = {"exp2b": e2b, "exp3": e3}
    out_path = os.path.join(OUT_DIR, "exp3_multi_hex_flower.json")
    with open(out_path, "w") as f:
        json.dump(out_all, f, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
