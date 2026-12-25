#!/usr/bin/env python3
"""Inspect the exact unfrozen trials from Test 3a (W=64, 128, 256):
Are they genuine chaotic pockets, or periodic cycles with period not in {1,2,4,8,16}?"""
import numpy as np

def make_alt_mask(W):
    m = np.zeros(6 * W, dtype=bool)
    for s in (0, 2, 4):
        m[s * W:(s + 1) * W] = True
    return m

rng = np.random.default_rng(20261225)
for W, B in [(16, 60), (32, 60), (64, 60), (128, 60), (256, 40)]:
    cur = rng.integers(0, 2, size=(B, 6 * W), dtype=np.uint8)
    if W not in (64, 128, 256):
        continue
    mask30 = make_alt_mask(W)
    T_max = 10 * W
    # Evolve to T_max
    for t in range(T_max):
        L = np.roll(cur, 1, axis=1)
        R = np.roll(cur, -1, axis=1)
        cur = np.where(mask30, L ^ (cur | R), R ^ (cur | L))
    # Now check periods up to 256 AND check spatial lock fraction!
    hist = np.zeros((257, B, 6 * W), dtype=np.uint8)
    for dt in range(257):
        hist[dt] = cur
        L = np.roll(cur, 1, axis=1)
        R = np.roll(cur, -1, axis=1)
        cur = np.where(mask30, L ^ (cur | R), R ^ (cur | L))
    print(f"=== W={W} (after T={T_max}) ===")
    for b in range(B):
        per = None
        for p in range(1, 257):
            if np.array_equal(hist[p, b], hist[0, b]):
                per = p
                break
        if per is None or per not in (1, 2, 4, 8, 16):
            # Check how many cells are NOT period-2 (active defect width!)
            not_p2 = np.any(hist[2:, b] != hist[:-2, b], axis=0)
            active_cols = np.where(not_p2)[0]
            # Find which sector / seam they sit on
            secs = sorted(set(int(c // W) for c in active_cols))
            print(f"  trial {b:2d}: exact_period={per} | active_non_p2_cells={len(active_cols)}/{6*W} | sectors={secs} | range={active_cols.min() if len(active_cols) else None}..{active_cols.max() if len(active_cols) else None}")
