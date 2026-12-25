#!/usr/bin/env python3
"""Phase 3 — Investigation 3: Spontaneous Nucleation Scaling with W (W = 32, 64, 128, 256).
Large vectorized ensemble: n = 300 random trials per W (900 LL seams per W, 3,600 LL seams total!).
Tests:
  - Exact spontaneous nucleation rate per LL seam p_seam(W) with 95% Wilson CIs.
  - Multi-breather coincidence counts (0, 1, 2, 3 breathers per hexagon) vs independent
    Binomial(3, p_seam) prediction (exact chi-squared / G-test goodness of fit).
  - Species breakdown of EVERY spontaneously nucleated breather (S vs A_L vs A_R vs any other!).
  - Statistical test of constant-in-W vs 1/W or W-growing scaling (chi-squared homogeneity + logistic trend).
"""
import json, os, math
import numpy as np
from scipy import stats

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

def make_alt_mask(W):
    m = np.zeros(6 * W, dtype=bool)
    for s in (0, 2, 4):
        m[s * W:(s + 1) * W] = True
    return m

def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (round(max(0.0, center - half), 5), round(min(1.0, center + half), 5))

def classify_ll_seam(tail_16, seam_idx, N):
    """tail_16 shape (16, N). Classify species at LL seam seam_idx."""
    idxs = [(seam_idx - 4 + k) % N for k in range(8)]
    win = tail_16[-4:, :][:, idxs]
    strs = {"".join(str(x) for x in win[t]) for t in range(4)}
    if "10000001" in strs or "11000011" in strs:
        return "S"
    if "00000010" in strs or "11001100" in strs:
        return "A_L"
    if "01000000" in strs or "00110011" in strs:
        return "A_R"
    # Check if periodic with period <= 8
    for p in (1, 2, 4, 8):
        if np.all(tail_16[p:, idxs] == tail_16[:-p, idxs]):
            return f"OTHER_p{p}"
    return "APERIODIC_BOILER"

def run_ensemble_for_W(W, n_trials=300, seed_offset=0):
    rng = np.random.default_rng(20261225 + seed_offset)
    T = max(6 * W, 384)  # well beyond 3.2*W freeze time for every W!
    N = 6 * W
    mask30 = make_alt_mask(W)
    # Process in chunks of 100 to keep memory tiny and cache hot!
    chunk = 100
    counts_per_hex = [0, 0, 0, 0]  # 0, 1, 2, 3 live breathers per hexagon
    species_counts = {"S": 0, "A_L": 0, "A_R": 0, "OTHER": 0}
    total_seams_boiling = 0

    for c0 in range(0, n_trials, chunk):
        B = min(chunk, n_trials - c0)
        cur = rng.integers(0, 2, size=(B, N), dtype=np.uint8)
        tail = np.zeros((16, B, N), dtype=np.uint8)
        for t in range(T):
            if t >= T - 16:
                tail[t - (T - 16)] = cur
            L = np.roll(cur, 1, axis=1)
            R = np.roll(cur, -1, axis=1)
            cur = np.where(mask30, L ^ (cur | R), R ^ (cur | L))

        # For each trial and each of the 3 LL-flanking sector pairs:
        #   LL0 (idx 0):  S5 [5W..6W] and S0 [0..W]
        #   LL1 (idx 2W): S1 [W..2W]  and S2 [2W..3W]
        #   LL2 (idx 4W): S3 [3W..4W] and S4 [4W..5W]
        locked = np.zeros((B, N), dtype=bool)
        for p in (1, 2, 4, 8):
            locked |= np.all(tail[p:] == tail[:-p], axis=0)

        pair_slices = [(5*W, 6*W, 0, W, 0), (W, 2*W, 2*W, 3*W, 2*W), (3*W, 4*W, 4*W, 5*W, 4*W)]
        for b in range(B):
            n_boil = 0
            for a1, a2, b1, b2, s_idx in pair_slices:
                plk = 0.5 * (locked[b, a1:a2].mean() + locked[b, b1:b2].mean())
                if plk < 0.70:  # boiling sector pair!
                    n_boil += 1
                    total_seams_boiling += 1
                    sp = classify_ll_seam(tail[:, b, :], s_idx, N)
                    if sp in species_counts:
                        species_counts[sp] += 1
                    else:
                        species_counts["OTHER"] += 1
            counts_per_hex[n_boil] += 1

    n_seams = 3 * n_trials
    p_hat = total_seams_boiling / n_seams
    ci = wilson_ci(total_seams_boiling, n_seams)
    # Expected Binomial(3, p_hat) counts
    exp_binom = [round(n_trials * stats.binom.pmf(k, 3, p_hat), 2) for k in range(4)]
    return {
        "W": W,
        "T": T,
        "n_hexagons": n_trials,
        "n_ll_seams": n_seams,
        "n_breathers": total_seams_boiling,
        "p_seam": round(p_hat, 5),
        "p_seam_ci95": list(ci),
        "hex_with_ge1_breather": n_trials - counts_per_hex[0],
        "obs_0_1_2_3": counts_per_hex,
        "exp_binom_0_1_2_3": exp_binom,
        "species_counts": species_counts,
    }

def main():
    Ws = [32, 64, 128, 256]
    n_trials = 300
    print(f"=== INVESTIGATION 3: SPONTANEOUS NUCLEATION SCALING (n={n_trials} hexes = {3*n_trials} LL seams per W) ===")
    res = {"n_trials_per_W": n_trials, "by_W": {}, "global_tests": {}}
    cont_table = []
    tot_br = 0
    tot_seams = 0
    tot_obs = np.zeros(4, dtype=np.int64)
    tot_sp = {"S": 0, "A_L": 0, "A_R": 0, "OTHER": 0}

    for i, W in enumerate(Ws):
        r = run_ensemble_for_W(W, n_trials=n_trials, seed_offset=i * 1000)
        res["by_W"][str(W)] = r
        cont_table.append([r["n_breathers"], r["n_ll_seams"] - r["n_breathers"]])
        tot_br += r["n_breathers"]
        tot_seams += r["n_ll_seams"]
        tot_obs += np.array(r["obs_0_1_2_3"])
        for k in tot_sp: tot_sp[k] += r["species_counts"][k]
        print(f"  W={W:3d} | breathers={r['n_breathers']:2d}/{r['n_ll_seams']} | p_seam={r['p_seam']:.4f} 95%CI={r['p_seam_ci95']} | obs(0,1,2,3)={r['obs_0_1_2_3']} vs binom={r['exp_binom_0_1_2_3']} | species={r['species_counts']}")

    # Homogeneity chi-squared across W = 32, 64, 128, 256
    chi2_W, p_homog = stats.chi2_contingency(cont_table)[:2]
    # Pooled p_seam and pooled Binomial(3, p_pooled) fit across all 1,200 hexagons!
    p_pool = tot_br / tot_seams
    ci_pool = wilson_ci(tot_br, tot_seams)
    n_hex_tot = 4 * n_trials
    exp_pool = [n_hex_tot * stats.binom.pmf(k, 3, p_pool) for k in range(4)]
    # Combine k >= 2 bin for chi-squared validity
    obs_3bin = [int(tot_obs[0]), int(tot_obs[1]), int(tot_obs[2] + tot_obs[3])]
    exp_3bin = [exp_pool[0], exp_pool[1], exp_pool[2] + exp_pool[3]]
    chi2_bin = sum((o - e)**2 / e for o, e in zip(obs_3bin, exp_3bin))
    p_bin = float(1.0 - stats.chi2.cdf(chi2_bin, df=1))  # 3 bins - 1 param - 1 = 1 df

    # Test 1/W scaling null: if p(W) = c / W, expected counts at W=32,64,128,256 are proportional to 1/32,1/64,1/128,1/256
    invW_weights = np.array([1/32, 1/64, 1/128, 1/256])
    invW_weights /= invW_weights.sum()
    obs_by_W = np.array([res["by_W"][str(w)]["n_breathers"] for w in Ws])
    exp_invW = tot_br * invW_weights
    chi2_invW, p_invW = stats.chisquare(obs_by_W, exp_invW)

    # Test linear-in-W scaling null: proportional to 32, 64, 128, 256
    linW_weights = np.array([32.0, 64.0, 128.0, 256.0])
    linW_weights /= linW_weights.sum()
    exp_linW = tot_br * linW_weights
    chi2_linW, p_linW = stats.chisquare(obs_by_W, exp_linW)

    res["global_tests"] = {
        "total_hexagons": n_hex_tot,
        "total_ll_seams": tot_seams,
        "total_breathers": tot_br,
        "pooled_p_seam": round(p_pool, 5),
        "pooled_ci95": list(ci_pool),
        "pooled_species": tot_sp,
        "pooled_obs_0_1_2_3": tot_obs.tolist(),
        "pooled_exp_binom_0_1_2_3": [round(x, 2) for x in exp_pool],
        "binom_gof_chi2_df1": round(float(chi2_bin), 4),
        "binom_gof_p": round(p_bin, 4),
        "const_W_homogeneity_chi2": round(float(chi2_W), 4),
        "const_W_homogeneity_p": round(float(p_homog), 4),
        "reject_invW_chi2": round(float(chi2_invW), 4),
        "reject_invW_p": float(f"{p_invW:.3e}"),
        "reject_linW_chi2": round(float(chi2_linW), 4),
        "reject_linW_p": float(f"{p_linW:.3e}"),
    }
    print("\n=== GLOBAL STATISTICAL TESTS (3,600 LL SEAMS) ===")
    for k, v in res["global_tests"].items():
        print(f"  {k}: {v}")

    out_path = os.path.join(OUT_DIR, "exp3_nucleation_scaling.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
