#!/usr/bin/env python3
"""Phase 2 — Investigation 1: The 'Chaos-Cage Valve' Melting Threshold.
Vectorized NumPy implementation for fast, high-sample-size sweeps.
Tests:
  1a. Disabling 0, 1, 2, or 3 of the 3 LL firewalls (via OR-seam and via bit-flip/pin-1)
      on a 6-sector (30/86)^3 hexagon (W=64, T=1024, n=40).
  1b. Random pinhole rate p in [0..1] (both XOR-flip pinhole and stochastic OR-seam)
      and periodic 1-every-k injections (k=2..64) along the 3 LL seams.
  1c. Single-pinhole impulse response on a frozen (30/86)^3 hexagon (self-healing vs avalanche).
"""
import json, os, zlib
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

def verify_engine():
    T = 64; W = 2 * T + 1
    g30 = np.zeros((T, W), dtype=np.uint8)
    g86 = np.zeros((T, W), dtype=np.uint8)
    g30[0, T] = 1; g86[0, T] = 1
    for t in range(T - 1):
        L = np.roll(g30[t], 1); L[0] = 0; R = np.roll(g30[t], -1); R[-1] = 0
        g30[t + 1] = L ^ (g30[t] | R)
        L8 = np.roll(g86[t], 1); L8[0] = 0; R8 = np.roll(g86[t], -1); R8[-1] = 0
        g86[t + 1] = R8 ^ (g86[t] | L8)
    expected = [1,1,0,1,1,1,0,0,1,1,0,0,0,1,0,1,1,0,0,1]
    assert g30[:20, T].tolist() == expected
    assert np.array_equal(g86, g30[:, ::-1])
    return {"rule30_c20_exact": True, "rule86_mirror_exact": True}

def make_alt_mask(W):
    """True for Rule 30 sectors (0,2,4), False for Rule 86 sectors (1,3,5)."""
    m = np.zeros(6 * W, dtype=bool)
    for s in (0, 2, 4):
        m[s * W:(s + 1) * W] = True
    return m

def run_batch_alt(init_batch, W, T, mode="glued", disabled_ll=(), p_rate=0.0, period_k=0, rng=None):
    """Run B trials in parallel: init_batch shape (B, 6W).
    LL seams are at indices 0, 2W, 4W (leftmost cell of Rule 30 sectors 0, 2, 4).
    Note: to be exact with Phase 1's 'or_seam', Phase 1 applied OR at ALL 6 spokes s*W (s=0..5),
    so we test BOTH:
      - 'or_ll': OR applied ONLY to the specified LL spokes (0, 2W, 4W)
      - 'or_all6': OR applied to all 6 spokes (exact Phase 1 baseline)
      - 'pin1_ll': pin specified LL spokes to 1
      - 'flip_ll_prob': with prob p_rate per step per LL spoke, flip nxt[:, idx] ^= 1
      - 'or_ll_prob': with prob p_rate per step per LL spoke, overwrite nxt[:, idx] = L | R
      - 'flip_ll_periodic': every period_k steps, flip all 3 LL spokes
      - 'or_ll_periodic': every period_k steps, apply OR at all 3 LL spokes
    Returns last 256 rows (shape (256, B, 6W)) for fast lock-in & zlib calculation.
    """
    B, N = init_batch.shape
    mask30 = make_alt_mask(W)
    cur = init_batch.copy()
    tail_len = min(256, T // 2)
    tail = np.zeros((tail_len, B, N), dtype=np.uint8)
    ll_indices = [0, 2 * W, 4 * W]
    all_spokes = [s * W for s in range(6)]
    active_ll = [ll_indices[i] for i in disabled_ll]

    for t in range(T):
        if t >= T - tail_len:
            tail[t - (T - tail_len)] = cur
        if t == T - 1:
            break
        L = np.roll(cur, 1, axis=1)
        R = np.roll(cur, -1, axis=1)
        nxt = np.where(mask30, L ^ (cur | R), R ^ (cur | L))

        if mode == "glued":
            pass
        elif mode == "or_ll":
            for idx in active_ll:
                nxt[:, idx] = L[:, idx] | R[:, idx]
        elif mode == "or_all6":
            for idx in all_spokes:
                nxt[:, idx] = L[:, idx] | R[:, idx]
        elif mode == "pin1_ll":
            for idx in active_ll:
                nxt[:, idx] = 1
        elif mode == "flip_ll_prob":
            if p_rate > 0.0:
                hits = rng.random((B, 3)) < p_rate
                for j, idx in enumerate(ll_indices):
                    nxt[:, idx] ^= hits[:, j].astype(np.uint8)
        elif mode == "or_ll_prob":
            if p_rate > 0.0:
                hits = rng.random((B, 3)) < p_rate
                for j, idx in enumerate(ll_indices):
                    nxt[:, idx] = np.where(hits[:, j], L[:, idx] | R[:, idx], nxt[:, idx])
        elif mode == "flip_ll_periodic":
            if period_k > 0 and ((t + 1) % period_k == 0):
                for idx in ll_indices:
                    nxt[:, idx] ^= 1
        elif mode == "or_ll_periodic":
            if period_k > 0 and ((t + 1) % period_k == 0):
                for idx in ll_indices:
                    nxt[:, idx] = L[:, idx] | R[:, idx]
        else:
            raise ValueError(mode)
        cur = nxt
    return tail

def batch_metrics(tail, W, max_p=32):
    """tail shape (L, B, 6W). Returns lock_frac_mean, lock_frac_std, full_freeze_frac, zlib_mean, sector_lock_means."""
    L, B, N = tail.shape
    locked = np.zeros((B, N), dtype=bool)
    for p in range(1, max_p + 1):
        eq = np.all(tail[p:] == tail[:-p], axis=0)
        locked |= eq
    trial_locks = locked.mean(axis=1)
    full_freeze = float(np.mean(trial_locks >= 0.999))
    # zlib per trial
    zrats = []
    for b in range(B):
        raw = np.packbits(tail[:, b, :].ravel()).tobytes()
        zrats.append(len(zlib.compress(raw, 6)) / max(1, len(raw)))
    sec_locks = [round(float(locked[:, s*W:(s+1)*W].mean()), 4) for s in range(6)]
    return {
        "lock_mean": round(float(trial_locks.mean()), 4),
        "lock_std": round(float(trial_locks.std()), 4),
        "full_freeze_frac": round(full_freeze, 4),
        "zlib_mean": round(float(np.mean(zrats)), 4),
        "sector_locks": sec_locks,
    }

def test_1c_impulse_response(W=64, n_trials=40):
    """Freeze a (30/86)^3 hexagon first (T_pre=512), then inject 1 single bit-flip at LL seam 0
    (and separately at RR seam 1) and track the exact bubble lifetime, peak width, and final diff."""
    rng = np.random.default_rng(101)
    init = rng.integers(0, 2, size=(n_trials, 6 * W), dtype=np.uint8)
    mask30 = make_alt_mask(W)
    cur = init.copy()
    for _ in range(512):
        L = np.roll(cur, 1, axis=1); R = np.roll(cur, -1, axis=1)
        cur = np.where(mask30, L ^ (cur | R), R ^ (cur | L))

    out = {}
    for label, idx in [("LL_seam_0", 0), ("RR_seam_1", W)]:
        base = cur.copy()
        pert = cur.copy()
        pert[:, idx] ^= 1
        max_width = np.zeros(n_trials, dtype=np.int32)
        alive_steps = np.zeros(n_trials, dtype=np.int32)
        ever_died = np.zeros(n_trials, dtype=bool)
        for dt in range(1, 513):
            Lb = np.roll(base, 1, axis=1); Rb = np.roll(base, -1, axis=1)
            base = np.where(mask30, Lb ^ (base | Rb), Rb ^ (base | Lb))
            Lp = np.roll(pert, 1, axis=1); Rp = np.roll(pert, -1, axis=1)
            pert = np.where(mask30, Lp ^ (pert | Rp), Rp ^ (pert | Lp))
            diff = base ^ pert
            w_now = diff.sum(axis=1)
            max_width = np.maximum(max_width, w_now)
            still_alive = (w_now > 0) & (~ever_died)
            alive_steps[still_alive] = dt
            ever_died |= (w_now == 0)
        final_diff = (base ^ pert).mean(axis=1)
        out[label] = {
            "n_trials": n_trials,
            "self_healed_frac": round(float(ever_died.mean()), 4),
            "median_lifetime_if_healed": round(float(np.median(alive_steps[ever_died])), 1) if ever_died.any() else None,
            "mean_max_hamming_width": round(float(max_width.mean()), 2),
            "mean_final_ring_diff": round(float(final_diff.mean()), 4),
        }
    return out

def main():
    ver = verify_engine()
    print("Engine verification:", ver)
    rng = np.random.default_rng(20261225)
    W = 64
    T = 1024
    B_1a = 40
    init_1a = rng.integers(0, 2, size=(B_1a, 6 * W), dtype=np.uint8)

    res = {"verification": ver, "W": W, "T": T, "test_1a_disable_k_of_3": {}, "test_1b_random_pinholes": {}, "test_1b_periodic_pinholes": {}, "test_1c_impulse": {}}

    # Test 1a: disable 0, 1, 2, 3 of the 3 LL firewalls
    print("\n=== TEST 1a: DISABLE 0, 1, 2, 3 OF THE 3 LL FIREWALLS (W=64, T=1024, n=40) ===")
    configs_1a = [
        ("0_disabled_glued", "glued", ()),
        ("1_LL_or", "or_ll", (0,)),
        ("2_LL_or", "or_ll", (0, 1)),
        ("3_LL_or", "or_ll", (0, 1, 2)),
        ("all6_spokes_or", "or_all6", ()),
        ("1_LL_pin1", "pin1_ll", (0,)),
        ("2_LL_pin1", "pin1_ll", (0, 1)),
        ("3_LL_pin1", "pin1_ll", (0, 1, 2)),
    ]
    for name, mode, dis in configs_1a:
        tail = run_batch_alt(init_1a, W, T, mode=mode, disabled_ll=dis)
        m = batch_metrics(tail, W)
        res["test_1a_disable_k_of_3"][name] = m
        print(f"  {name:18s} | lock={m['lock_mean']:.4f} (+/-{m['lock_std']:.4f}) full={m['full_freeze_frac']:.2f} zlib={m['zlib_mean']:.4f} | secs={m['sector_locks']}")

    # Test 1b-i: Random pinholes at rate p along all 3 LL seams (W=64, T=1024, n=30)
    B_1b = 30
    init_1b = rng.integers(0, 2, size=(B_1b, 6 * W), dtype=np.uint8)
    p_grid = [0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
    print("\n=== TEST 1b-i: RANDOM PINHOLE SWEEP ALONG 3 LL SEAMS (W=64, T=1024, n=30) ===")
    for mode in ["flip_ll_prob", "or_ll_prob"]:
        res["test_1b_random_pinholes"][mode] = {}
        print(f"  -- Mode: {mode} --")
        for p in p_grid:
            tail = run_batch_alt(init_1b, W, T, mode=mode, p_rate=p, rng=np.random.default_rng(int(p * 100000) + 7))
            m = batch_metrics(tail, W)
            res["test_1b_random_pinholes"][mode][str(p)] = m
            print(f"    p={p:5.3f} | lock={m['lock_mean']:.4f} (+/-{m['lock_std']:.4f}) zlib={m['zlib_mean']:.4f}")

    # Test 1b-ii: Periodic 1-every-k pinholes along all 3 LL seams
    k_grid = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64]
    print("\n=== TEST 1b-ii: PERIODIC 1-EVERY-k INJECTIONS ALONG 3 LL SEAMS (W=64, T=1024, n=30) ===")
    for mode in ["flip_ll_periodic", "or_ll_periodic"]:
        res["test_1b_periodic_pinholes"][mode] = {}
        print(f"  -- Mode: {mode} --")
        for k in k_grid:
            tail = run_batch_alt(init_1b, W, T, mode=mode, period_k=k)
            # Use max_p = max(32, k) so k-periodic forced stripes are detected cleanly!
            m = batch_metrics(tail, W, max_p=max(32, k))
            res["test_1b_periodic_pinholes"][mode][str(k)] = m
            print(f"    k={k:2d} (rate={1/k:.3f}) | lock={m['lock_mean']:.4f} (+/-{m['lock_std']:.4f}) zlib={m['zlib_mean']:.4f}")

    # Test 1c: Single-pinhole impulse response
    print("\n=== TEST 1c: SINGLE-PINHOLE IMPULSE RESPONSE ON FROZEN (30/86)^3 ===")
    res["test_1c_impulse"] = test_1c_impulse_response(W=64, n_trials=40)
    for k, v in res["test_1c_impulse"].items():
        print(f"  {k}: {v}")

    out_path = os.path.join(OUT_DIR, "exp1_valve_threshold.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
