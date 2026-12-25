#!/usr/bin/env python3
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp1_single_hex_ring import run_ring, check_d3_symmetry, period_lock_fraction

# 1. Exact D3 mirror symmetry with symmetric IC (odd W=65, seed at 32)
W = 65
init_sym = np.zeros(6 * W, dtype=np.uint8)
for s in range(6):
    init_sym[s * W + W // 2] = 1
g_sym = run_ring(init_sym, W, 256, "alt", "glued")
print("Odd W=65 symmetric IC D3 check:", check_d3_symmetry(g_sym, W))

# 2. Inspect what alt+glued freezes into from RANDOM IC at W=32, 64, 128!
rng = np.random.default_rng(42)
for W_test in [32, 64, 128]:
    T_test = 8 * W_test
    locks = []
    periods_seen = set()
    sample_tail = None
    freeze_times = []
    for tr in range(15):
        init_r = rng.integers(0, 2, size=6 * W_test, dtype=np.uint8)
        g = run_ring(init_r, W_test, T_test, "alt", "glued")
        lf, mp = period_lock_fraction(g, max_p=32)
        locks.append(lf)
        for p in np.unique(mp):
            periods_seen.add(int(p))
        # Find earliest time t where row t == row t-2 or row t == row t-4 for the whole ring
        ft = None
        for t in range(4, T_test):
            if np.array_equal(g[t], g[t-2]) or np.array_equal(g[t], g[t-4]):
                ft = t
                break
        freeze_times.append(ft)
        if tr == 0:
            sample_tail = g[-6:, :]
    n_frozen = sum(1 for x in freeze_times if x is not None)
    valid_ft = [x for x in freeze_times if x is not None]
    print(f"W={W_test:3d} T={T_test:4d} | mean_lock={np.mean(locks):.4f} min={np.min(locks):.4f} | full_ring_p2_or_p4={n_frozen}/15 median_t={np.median(valid_ft) if valid_ft else None} | periods={sorted(periods_seen)}")
    if W_test == 32:
        print("Sample tail (last 4 rows, sectors 0 [Rule 30] and 1 [Rule 86], width 32 each):")
        for r in range(4):
            s0 = "".join(str(x) for x in sample_tail[r, :32])
            s1 = "".join(str(x) for x in sample_tail[r, 32:64])
            print(f"  t-{4-r}: [{s0}]|[{s1}]")
