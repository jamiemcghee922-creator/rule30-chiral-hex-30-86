#!/usr/bin/env python3
"""Experiment 1: Fixed-Width 6-Sector Hexagonal Ring (Rule 30 / Rule 86 / Rule 54).
Tests chirality (same vs alternating vs 120-deg triplet), seam couplings
(free, glued, neutral_wall, xor_seam, or_seam), single-seed and random ensembles,
periodicity/lock-in, damage spreading, seam transmission, and compressibility.
"""
import json, os, zlib, math
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

# Lookup tables for elementary cellular automata: index = (L<<2) | (C<<1) | R
def make_lut(rule_num):
    return np.array([(rule_num >> i) & 1 for i in range(8)], dtype=np.uint8)

LUT30 = make_lut(30)   # L XOR (C OR R)
LUT86 = make_lut(86)   # R XOR (C OR L)  [exact mirror of Rule 30]
LUT54 = make_lut(54)   # 120-deg cyclic rotation of Rule 30

def verify_engine():
    """Verify Rule 30 against known single-seed centre bits and Rule 86 mirror identity."""
    T = 64
    W = 2 * T + 1
    g30 = np.zeros((T, W), dtype=np.uint8)
    g86 = np.zeros((T, W), dtype=np.uint8)
    g30[0, T] = 1
    g86[0, T] = 1
    for t in range(T - 1):
        L = np.roll(g30[t], 1); L[0] = 0
        C = g30[t]
        R = np.roll(g30[t], -1); R[-1] = 0
        g30[t + 1] = LUT30[(L << 2) | (C << 1) | R]

        L8 = np.roll(g86[t], 1); L8[0] = 0
        C8 = g86[t]
        R8 = np.roll(g86[t], -1); R8[-1] = 0
        g86[t + 1] = LUT86[(L8 << 2) | (C8 << 1) | R8]

    expected_c20 = [1,1,0,1,1,1,0,0,1,1,0,0,0,1,0,1,1,0,0,1]
    actual_c20 = g30[:20, T].tolist()
    assert actual_c20 == expected_c20, f"Rule 30 mismatch: {actual_c20} != {expected_c20}"
    assert np.array_equal(g86, g30[:, ::-1]), "Rule 86 is not exact mirror of Rule 30!"
    return {"rule30_c20_match": True, "rule86_mirror_exact": True}

def build_rule_array(W, chirality):
    """Return length-6W array of LUTs or rule IDs per cell."""
    if chirality == "same":
        sec_rules = [30, 30, 30, 30, 30, 30]
    elif chirality == "alt":
        sec_rules = [30, 86, 30, 86, 30, 86]
    elif chirality == "triplet":
        sec_rules = [30, 54, 86, 30, 54, 86]
    else:
        raise ValueError(chirality)
    lut_map = {30: LUT30, 86: LUT86, 54: LUT54}
    # cell_luts[i, pattern] -> bit
    N = 6 * W
    cell_luts = np.zeros((N, 8), dtype=np.uint8)
    for s, r in enumerate(sec_rules):
        cell_luts[s*W:(s+1)*W, :] = lut_map[r]
    return sec_rules, cell_luts

def step_ring(row, W, cell_luts, coupling):
    N = len(row)
    L = np.roll(row, 1)
    C = row
    R = np.roll(row, -1)

    if coupling == "free":
        # Zero ghost cells across all 6 sector boundaries
        for s in range(6):
            L[s * W] = 0
            R[(s + 1) * W - 1] = 0
        nxt = cell_luts[np.arange(N), (L << 2) | (C << 1) | R]
    elif coupling == "glued":
        # Direct periodic neighbour across every radial seam
        nxt = cell_luts[np.arange(N), (L << 2) | (C << 1) | R]
    elif coupling == "neutral_wall":
        # Spoke cell at s*W is pinned to 0 (pinned-zero neutral wall)
        nxt = cell_luts[np.arange(N), (L << 2) | (C << 1) | R]
        for s in range(6):
            nxt[s * W] = 0
    elif coupling == "xor_seam":
        # Standard glued update, then spoke cells s*W are overwritten by L XOR R
        nxt = cell_luts[np.arange(N), (L << 2) | (C << 1) | R]
        for s in range(6):
            idx = s * W
            nxt[idx] = L[idx] ^ R[idx]
    elif coupling == "or_seam":
        nxt = cell_luts[np.arange(N), (L << 2) | (C << 1) | R]
        for s in range(6):
            idx = s * W
            nxt[idx] = L[idx] | R[idx]
    else:
        raise ValueError(coupling)
    return nxt

def run_ring(init_row, W, T, chirality, coupling):
    _, cell_luts = build_rule_array(W, chirality)
    N = 6 * W
    grid = np.zeros((T, N), dtype=np.uint8)
    grid[0] = init_row.copy()
    if coupling == "neutral_wall":
        for s in range(6):
            grid[0, s * W] = 0
    for t in range(T - 1):
        grid[t + 1] = step_ring(grid[t], W, cell_luts, coupling)
    return grid

def check_d3_symmetry(grid, W):
    """For alt chirality with symmetric IC:
    - 3-fold rotational symmetry: shift by 2W leaves grid invariant.
    - Mirror symmetry across seam 0|1 (between idx W-1 and idx W):
      sector 0 mirrored == sector 1, sector 2 mirrored == sector 3, etc.
    """
    rot3 = bool(np.array_equal(grid, np.roll(grid, 2 * W, axis=1)))
    # Mirror across seam 0|1: index i maps to (2W - 1 - i) mod 6W
    N = 6 * W
    mirror_idx = np.array([(2 * W - 1 - i) % N for i in range(N)])
    mirror = bool(np.array_equal(grid, grid[:, mirror_idx]))
    return {"rot3_exact": rot3, "mirror_exact": mirror}

def period_lock_fraction(grid, max_p=16):
    """Fraction of spatial columns that are strictly periodic with some p <= max_p
    over the last half of the simulation."""
    T, N = grid.shape
    tail = grid[T // 2:, :]
    L = tail.shape[0]
    locked = np.zeros(N, dtype=bool)
    min_p = np.zeros(N, dtype=np.int32)
    for p in range(1, max_p + 1):
        eq = np.all(tail[p:, :] == tail[:-p, :], axis=0)
        newly = eq & (~locked)
        locked |= eq
        min_p[newly] = p
    return float(locked.mean()), min_p

def zlib_ratio(arr):
    raw = np.packbits(arr.ravel()).tobytes()
    comp = zlib.compress(raw, level=9)
    return len(comp) / max(1, len(raw))

def run_damage_experiment(W, T, chirality, coupling, init_mode, rng, n_trials=20):
    """Flip 1 cell at t0 = T//4 inside sector 0 at several positions (near left seam,
    centre, near right seam) and measure damage spreading & seam leakage."""
    N = 6 * W
    t0 = T // 4
    dt_measure = min(W, T - 1 - t0)
    # Test positions inside sector 0
    pos_offsets = {"left_near": 2, "centre": W // 2, "right_near": W - 3}
    res = {}
    for pname, off in pos_offsets.items():
        leaked_left_seam = 0   # damage reached sector 5 (across seam 5|0)
        leaked_right_seam = 0  # damage reached sector 1 (across seam 0|1)
        total_damage_end = []
        vL_list = []
        vR_list = []
        sector_damage_end = np.zeros(6, dtype=np.float64)
        for tr in range(n_trials):
            if init_mode == "single_seed":
                init = np.zeros(N, dtype=np.uint8)
                for s in range(6):
                    init[s * W + W // 2] = 1
                if tr > 0:
                    break  # deterministic
            else:
                init = rng.integers(0, 2, size=N, dtype=np.uint8)

            g_base = run_ring(init, W, T, chirality, coupling)
            # Flip at t0
            g_pert = g_base.copy()
            _, cell_luts = build_rule_array(W, chirality)
            row = g_base[t0].copy()
            row[off] ^= 1
            g_pert[t0] = row
            for t in range(t0, T - 1):
                g_pert[t + 1] = step_ring(g_pert[t], W, cell_luts, coupling)

            diff = g_base[t0:] ^ g_pert[t0:]
            # Check sector leakage over full post-flip window
            sec5_hit = bool(np.any(diff[:, 5*W:6*W]))
            sec1_hit = bool(np.any(diff[:, 1*W:2*W]))
            leaked_left_seam += int(sec5_hit)
            leaked_right_seam += int(sec1_hit)

            # Measure front speeds before wrap-around (up to dt = W//2 - 2 from centre)
            if pname == "centre":
                dt_v = min(W // 2 - 2, diff.shape[0] - 1)
                # signed distance from off on ring
                d_row = diff[dt_v]
                nz = np.where(d_row > 0)[0]
                if len(nz) > 0:
                    # signed circular offset from off
                    rel = ((nz - off + N // 2) % N) - N // 2
                    vL_list.append(float(rel.min()) / dt_v)
                    vR_list.append(float(rel.max()) / dt_v)
                else:
                    vL_list.append(0.0)
                    vR_list.append(0.0)

            total_damage_end.append(float(diff[-1].mean()))
            for s in range(6):
                sector_damage_end[s] += float(diff[-1, s*W:(s+1)*W].mean())

        denom = 1 if init_mode == "single_seed" else n_trials
        res[pname] = {
            "n_trials": denom,
            "leak_left_seam_5_0": leaked_left_seam / denom,
            "leak_right_seam_0_1": leaked_right_seam / denom,
            "mean_final_damage": float(np.mean(total_damage_end)),
            "sector_final_damage": (sector_damage_end / denom).tolist(),
            "vL_mean": float(np.mean(vL_list)) if vL_list else None,
            "vR_mean": float(np.mean(vR_list)) if vR_list else None,
        }
    return res

def main():
    ver = verify_engine()
    print("Engine verification:", ver)

    rng = np.random.default_rng(20261225)
    W = 64
    T = 512
    results = {"verification": ver, "W": W, "T": T, "single_seed": {}, "random_ensemble": {}, "damage": {}}

    # 1. Single-seed symmetric IC (one black cell at each sector centre)
    init_ss = np.zeros(6 * W, dtype=np.uint8)
    for s in range(6):
        init_ss[s * W + W // 2] = 1

    for chir in ["same", "alt", "triplet"]:
        results["single_seed"][chir] = {}
        for coup in ["free", "glued", "neutral_wall", "xor_seam", "or_seam"]:
            g = run_ring(init_ss, W, T, chir, coup)
            lock_frac, min_p = period_lock_fraction(g, max_p=32)
            # Density in second half
            rho = float(g[T // 2:].mean())
            z_rat = zlib_ratio(g[T // 2:])
            # Symmetry check for alt
            sym = check_d3_symmetry(g, W) if chir == "alt" else None
            # Spatial lock profile per sector (left half vs right half of sector 0 and sector 1)
            sec0_L_lock = float((min_p[0:W//2] > 0).mean())
            sec0_R_lock = float((min_p[W//2:W] > 0).mean())
            sec1_L_lock = float((min_p[W:W+W//2] > 0).mean())
            sec1_R_lock = float((min_p[W+W//2:2*W] > 0).mean())
            results["single_seed"][chir][coup] = {
                "density": round(rho, 4),
                "lock_frac_p32": round(lock_frac, 4),
                "zlib_ratio": round(z_rat, 4),
                "sec0_L_lock": round(sec0_L_lock, 4),
                "sec0_R_lock": round(sec0_R_lock, 4),
                "sec1_L_lock": round(sec1_L_lock, 4),
                "sec1_R_lock": round(sec1_R_lock, 4),
                "d3_sym": sym,
            }

    # 2. Random i.i.d. ensemble (n = 30 trials)
    n_ens = 30
    for chir in ["same", "alt", "triplet"]:
        results["random_ensemble"][chir] = {}
        for coup in ["free", "glued", "neutral_wall", "xor_seam", "or_seam"]:
            rhos, locks, zrats = [], [], []
            col_lock_acc = np.zeros(6 * W, dtype=np.float64)
            col_rho_acc = np.zeros(6 * W, dtype=np.float64)
            for _ in range(n_ens):
                init_r = rng.integers(0, 2, size=6 * W, dtype=np.uint8)
                g = run_ring(init_r, W, T, chir, coup)
                lf, mp = period_lock_fraction(g, max_p=32)
                rhos.append(float(g[T // 2:].mean()))
                locks.append(lf)
                zrats.append(zlib_ratio(g[T // 2:]))
                col_lock_acc += (mp > 0).astype(np.float64)
                col_rho_acc += g[T // 2:].mean(axis=0)
            col_lock_mean = col_lock_acc / n_ens
            col_rho_mean = col_rho_acc / n_ens
            results["random_ensemble"][chir][coup] = {
                "n_trials": n_ens,
                "density_mean": round(float(np.mean(rhos)), 4),
                "density_std": round(float(np.std(rhos)), 4),
                "lock_frac_mean": round(float(np.mean(locks)), 4),
                "lock_frac_std": round(float(np.std(locks)), 4),
                "zlib_mean": round(float(np.mean(zrats)), 4),
                "near_seam_0_1_lock": round(float(col_lock_mean[W-4:W+4].mean()), 4),
                "near_seam_1_2_lock": round(float(col_lock_mean[2*W-4:2*W+4].mean()), 4),
                "near_seam_0_1_rho": round(float(col_rho_mean[W-4:W+4].mean()), 4),
                "near_seam_1_2_rho": round(float(col_rho_mean[2*W-4:2*W+4].mean()), 4),
            }

    # 3. Damage spreading on glued & neutral_wall & xor_seam & or_seam
    for chir in ["same", "alt", "triplet"]:
        results["damage"][chir] = {}
        for coup in ["glued", "neutral_wall", "xor_seam", "or_seam"]:
            results["damage"][chir][coup] = {
                "single_seed": run_damage_experiment(W, T, chir, coup, "single_seed", rng, n_trials=1),
                "random": run_damage_experiment(W, T, chir, coup, "random", rng, n_trials=25),
            }

    # Print concise summary table
    print("\n=== SINGLE-SEED (W=64, T=512) ===")
    for chir in ["same", "alt", "triplet"]:
        for coup, d in results["single_seed"][chir].items():
            print(f"{chir:7s} {coup:12s} | rho={d['density']:.4f} lock={d['lock_frac_p32']:.4f} zlib={d['zlib_ratio']:.4f} | s0(L/R)={d['sec0_L_lock']:.2f}/{d['sec0_R_lock']:.2f} s1(L/R)={d['sec1_L_lock']:.2f}/{d['sec1_R_lock']:.2f} sym={d['d3_sym']}")

    print("\n=== RANDOM ENSEMBLE (n=30, W=64, T=512) ===")
    for chir in ["same", "alt", "triplet"]:
        for coup, d in results["random_ensemble"][chir].items():
            print(f"{chir:7s} {coup:12s} | rho={d['density_mean']:.4f} lock={d['lock_frac_mean']:.4f} zlib={d['zlib_mean']:.4f} | seam0|1_lock={d['near_seam_0_1_lock']:.3f} seam1|2_lock={d['near_seam_1_2_lock']:.3f}")

    print("\n=== DAMAGE LEAKAGE (random n=25, glued) ===")
    for chir in ["same", "alt", "triplet"]:
        d = results["damage"][chir]["glued"]["random"]
        print(f"{chir:7s} glued | left_near: leak5|0={d['left_near']['leak_left_seam_5_0']:.2f} leak0|1={d['left_near']['leak_right_seam_0_1']:.2f} | centre: vL={d['centre']['vL_mean']:.3f} vR={d['centre']['vR_mean']:.3f} leak5|0={d['centre']['leak_left_seam_5_0']:.2f} leak0|1={d['centre']['leak_right_seam_0_1']:.2f} | right_near: leak5|0={d['right_near']['leak_left_seam_5_0']:.2f} leak0|1={d['right_near']['leak_right_seam_0_1']:.2f}")

    out_path = os.path.join(OUT_DIR, "exp1_single_hex_ring.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
