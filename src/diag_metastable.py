#!/usr/bin/env python3
"""Check whether W=64 trial 16 (and W=128 trial 12) ever freezes over T=20,000 steps,
and inspect the exact state at LL seam 1|2!"""
import numpy as np

def make_alt_mask(W):
    m = np.zeros(6 * W, dtype=bool)
    for s in (0, 2, 4):
        m[s * W:(s + 1) * W] = True
    return m

rng = np.random.default_rng(20261225)
for W, B, target in [(16, 60, None), (32, 60, None), (64, 60, 16)]:
    init = rng.integers(0, 2, size=(B, 6 * W), dtype=np.uint8)
    if target is None:
        continue
    cur = init[target].copy()
    mask30 = make_alt_mask(W)
    froze_at = None
    ll_hist = []
    for t in range(20000):
        if t >= 640 and t < 660:
            ll_hist.append("".join(str(x) for x in cur[2*W-4:2*W]) + "|" + "".join(str(x) for x in cur[2*W:2*W+4]))
        L = np.roll(cur, 1); R = np.roll(cur, -1)
        nxt = np.where(mask30, L ^ (cur | R), R ^ (cur | L))
        if t > 640 and t % 500 == 0:
            # check if sectors 1,2 have frozen to period 2
            L2 = np.roll(nxt, 1); R2 = np.roll(nxt, -1)
            nxt2 = np.where(mask30, L2 ^ (nxt | R2), R2 ^ (nxt | L2))
            if np.array_equal(cur, nxt2):
                froze_at = t
                break
        cur = nxt
    print(f"W=64 trial 16 after 20,000 steps: froze_at={froze_at}")
    print("LL seam 1|2 (t=640..659):")
    for i, s in enumerate(ll_hist[:12]):
        print(f"  t={640+i}: {s}")
