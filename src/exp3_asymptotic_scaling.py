#!/usr/bin/env python3
"""Phase 2 — Investigation 3: Asymptotic Freeze-Time Scaling (W=16..256),
Exact LL->RR Wedge-Front Propagation Speed v_wedge, Tail Survival Decay,
and Adversarial RR-Seam Chaotic Pocket Test.
"""
import json, os, math
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

def make_alt_mask(W):
    m = np.zeros(6 * W, dtype=bool)
    for s in (0, 2, 4):
        m[s * W:(s + 1) * W] = True
    return m

def test_3a_scaling():
    rng = np.random.default_rng(20261225)
    configs = [(16, 60), (32, 60), (64, 60), (128, 60), (256, 40)]
    out = {}
    BUF_K = 17  # strictly > max period 8 (and 16) so (t - p) % BUF_K != t % BUF_K!
    for W, B in configs:
        T_max = 10 * W
        mask30 = make_alt_mask(W)
        cur = rng.integers(0, 2, size=(B, 6 * W), dtype=np.uint8)
        buf = np.zeros((BUF_K, B, 6 * W), dtype=np.uint8)
        t_freeze = np.full(B, -1, dtype=np.int32)
        frozen_per = np.zeros(B, dtype=np.int32)
        active = np.ones(B, dtype=bool)

        for t in range(T_max):
            # Check against strictly earlier rows BEFORE storing cur into buf[t % BUF_K]!
            if t >= 16:
                for p in (1, 2, 4, 8, 16):
                    eq = np.all(cur == buf[(t - p) % BUF_K], axis=1)
                    newly = eq & active
                    if np.any(newly):
                        t_freeze[newly] = t - p  # exact entry time into the periodic cycle!
                        frozen_per[newly] = p
                        active[newly] = False
                if not np.any(active):
                    break
            buf[t % BUF_K] = cur
            L = np.roll(cur, 1, axis=1)
            R = np.roll(cur, -1, axis=1)
            cur = np.where(mask30, L ^ (cur | R), R ^ (cur | L))

        frozen_mask = (t_freeze >= 0)
        n_fr = int(frozen_mask.sum())
        ratios = t_freeze[frozen_mask] / float(W)
        u_grid = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
        eff_ratios = np.where(frozen_mask, t_freeze / float(W), 999.0)
        surv = {f"u{u:.0f}": round(float(np.mean(eff_ratios > u)), 4) for u in u_grid}
        per_counts = {str(p): int(np.sum(frozen_per == p)) for p in (1, 2, 4, 8, 16)}

        out[str(W)] = {
            "W": W,
            "T_max": T_max,
            "n_trials": B,
            "n_frozen": n_fr,
            "freeze_prob": round(n_fr / B, 4),
            "t_freeze_median": round(float(np.median(t_freeze[frozen_mask])), 1) if n_fr else None,
            "ratio_median": round(float(np.median(ratios)), 4) if n_fr else None,
            "ratio_mean": round(float(np.mean(ratios)), 4) if n_fr else None,
            "ratio_std": round(float(np.std(ratios)), 4) if n_fr else None,
            "ratio_p10": round(float(np.percentile(ratios, 10)), 4) if n_fr else None,
            "ratio_p90": round(float(np.percentile(ratios, 90)), 4) if n_fr else None,
            "survival_gt_uW": surv,
            "period_counts": per_counts,
        }
        r = out[str(W)]
        print(f"  W={W:3d} (n={B:2d}, T={T_max:4d}) | frozen={n_fr:2d}/{B} ({r['freeze_prob']*100:5.1f}%) | t/W med={r['ratio_median']:.3f} mean={r['ratio_mean']:.3f} [p10={r['ratio_p10']:.2f}, p90={r['ratio_p90']:.2f}] | P(>4W)={surv['u4']:.3f} P(>6W)={surv['u6']:.3f} P(>10W)={surv['u10']:.3f} | per={per_counts}")
    return out

def test_3b_wedge_speed(W=256, B=40):
    rng = np.random.default_rng(777)
    mask30 = make_alt_mask(W)
    cur = rng.integers(0, 2, size=(B, 6 * W), dtype=np.uint8)
    T = int(3.5 * W)
    alt0 = np.arange(W, dtype=np.uint8) % 2
    alt1 = 1 - alt0

    fronts = np.zeros((T, B), dtype=np.int32)
    for t in range(T):
        s0 = cur[:, :W]
        m0 = (s0 == alt0)
        m1 = (s0 == alt1)
        l0 = np.where(np.all(m0, axis=1), W, np.argmin(m0, axis=1))
        l1 = np.where(np.all(m1, axis=1), W, np.argmin(m1, axis=1))
        fronts[t] = np.maximum(l0, l1)

        L = np.roll(cur, 1, axis=1)
        R = np.roll(cur, -1, axis=1)
        cur = np.where(mask30, L ^ (cur | R), R ^ (cur | L))

    x1, x2 = 32, 192
    speeds = []
    t_nucleate = []
    for b in range(B):
        idx1 = np.where(fronts[:, b] >= x1)[0]
        idx2 = np.where(fronts[:, b] >= x2)[0]
        if len(idx1) > 0 and len(idx2) > 0 and idx2[0] > idx1[0]:
            dt = idx2[0] - idx1[0]
            speeds.append((x2 - x1) / float(dt))
            t_nucleate.append(idx1[0] - x1 / speeds[-1])

    v_mean = float(np.mean(speeds))
    v_std = float(np.std(speeds))
    v_med = float(np.median(speeds))
    inv_v = 1.0 / v_mean
    mean_front_curve = [round(float(fronts[t].mean()), 2) for t in range(0, T, 8)]
    return {
        "W": W,
        "n_trials": B,
        "n_valid_fits": len(speeds),
        "v_wedge_mean": round(v_mean, 4),
        "v_wedge_std": round(v_std, 4),
        "v_wedge_median": round(v_med, 4),
        "predicted_t_over_W_from_1_over_v": round(inv_v, 4),
        "mean_nucleation_delay": round(float(np.mean(t_nucleate)), 2),
        "mean_front_every_8_steps": mean_front_curve,
    }

def test_3c_adversarial_rr_pockets():
    rng = np.random.default_rng(999)
    out = {}
    BUF_K = 33  # strictly > max period 32!
    for W in (64, 128):
        B = 40
        T_max = 20 * W
        mask30 = make_alt_mask(W)
        base = np.tile(np.array([1, 0], dtype=np.uint8), 3 * W)
        cur = np.tile(base, (B, 1))
        q = W // 4
        for s_rr in (1, 3, 5):
            center = s_rr * W
            cur[:, center - q:center + q] = rng.integers(0, 2, size=(B, 2 * q), dtype=np.uint8)

        buf = np.zeros((BUF_K, B, 6 * W), dtype=np.uint8)
        t_crush = np.full(B, -1, dtype=np.int32)
        crush_per = np.zeros(B, dtype=np.int32)
        active = np.ones(B, dtype=bool)
        for t in range(T_max):
            if t >= 32:
                for p in (1, 2, 4, 8, 16, 32):
                    eq = np.all(cur == buf[(t - p) % BUF_K], axis=1)
                    newly = eq & active
                    if np.any(newly):
                        t_crush[newly] = t - p
                        crush_per[newly] = p
                        active[newly] = False
                if not np.any(active):
                    break
            buf[t % BUF_K] = cur
            L = np.roll(cur, 1, axis=1)
            R = np.roll(cur, -1, axis=1)
            cur = np.where(mask30, L ^ (cur | R), R ^ (cur | L))

        crushed = (t_crush >= 0)
        n_cr = int(crushed.sum())
        out[str(W)] = {
            "W": W,
            "T_max": T_max,
            "n_trials": B,
            "n_crushed": n_cr,
            "crushed_frac": round(n_cr / B, 4),
            "median_crush_t_over_W": round(float(np.median(t_crush[crushed]) / W), 4) if n_cr else None,
            "max_crush_t_over_W": round(float(np.max(t_crush[crushed]) / W), 4) if n_cr else None,
            "period_counts": {str(p): int(np.sum(crush_per == p)) for p in (1, 2, 4, 8, 16, 32)},
        }
        print(f"  Adversarial RR pocket W={W:3d} (T={T_max:4d}): crushed={n_cr}/{B} ({out[str(W)]['crushed_frac']*100:.1f}%) med={out[str(W)]['median_crush_t_over_W']}W max={out[str(W)]['max_crush_t_over_W']}W per={out[str(W)]['period_counts']}")
    return out

def main():
    print("=== TEST 3a: ASYMPTOTIC FREEZE-TIME SCALING (W=16..256, T_max=10W) ===")
    t3a = test_3a_scaling()
    print("\n=== TEST 3b: EXACT LL->RR STRIPE-WEDGE VELOCITY (W=256, n=40) ===")
    t3b = test_3b_wedge_speed(W=256, B=40)
    print(f"  v_wedge = {t3b['v_wedge_mean']:.4f} (+/-{t3b['v_wedge_std']:.4f}) cells/step (median {t3b['v_wedge_median']:.4f})")
    print(f"  1 / v_wedge = {t3b['predicted_t_over_W_from_1_over_v']:.4f} W  |  mean nucleation delay = {t3b['mean_nucleation_delay']:.2f} steps")
    print("\n=== TEST 3c: ADVERSARIAL RR-SEAM CHAOTIC POCKET TEST (T_max=20W) ===")
    t3c = test_3c_adversarial_rr_pockets()

    res = {"test_3a_scaling": t3a, "test_3b_wedge_speed": t3b, "test_3c_adversarial_rr": t3c}
    out_path = os.path.join(OUT_DIR, "exp3_asymptotic_scaling.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
