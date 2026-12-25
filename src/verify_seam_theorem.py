#!/usr/bin/env python3
"""Verify exact LL-seam and RR-seam attractors and measure freeze-front velocity."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp1_single_hex_ring import run_ring, LUT30, LUT86

# Check all 2x2x2x2 = 16 local patterns straddling an LL seam: (a, b | c, d)
# where (a, b) are rightmost 2 cells of Rule 86, (c, d) are leftmost 2 cells of Rule 30.
# Under alternating stripe in bulk:
#   Rule 86 bulk fixed point: ...0101 (period-1) or ...1010 (period-1)
#   Rule 30 bulk fixed point: 1010... (period-1) or 0101... (period-1)
# Let's check exact 4-bit boundary states of (Rule 86 | Rule 30) and (Rule 30 | Rule 86)
# when bulk is fixed-point alternating stripes.

def check_bulk_stripe_seams(W=16):
    # Test all 4 phase combinations of alternating stripes in Sector 0 (Rule 30) and Sector 1 (Rule 86)
    print("=== Checking exact period-1 / period-2 seam states (W=16) ===")
    for p0 in [0, 1]:  # Sector 0 (Rule 30): (j + p0) % 2
        for p1 in [0, 1]:  # Sector 1 (Rule 86): (j + p1) % 2
            row = np.zeros(6 * W, dtype=np.uint8)
            for s in range(6):
                p = p0 if s % 2 == 0 else p1
                for j in range(W):
                    row[s * W + j] = (j + p) % 2
            g = run_ring(row, W, 64, "alt", "glued")
            # Check period of tail
            per = None
            for k in range(1, 17):
                if np.array_equal(g[-1], g[-1 - k]):
                    per = k
                    break
            s5_end = "".join(str(x) for x in g[-2, 6*W-4:6*W])
            s0_beg = "".join(str(x) for x in g[-2, 0:4])
            s0_end = "".join(str(x) for x in g[-2, W-4:W])
            s1_beg = "".join(str(x) for x in g[-2, W:W+4])
            s5_end2 = "".join(str(x) for x in g[-1, 6*W-4:6*W])
            s0_beg2 = "".join(str(x) for x in g[-1, 0:4])
            s0_end2 = "".join(str(x) for x in g[-1, W-4:W])
            s1_beg2 = "".join(str(x) for x in g[-1, W:W+4])
            print(f"p0={p0} p1={p1} -> period={per} | LL(5|0): {s5_end}|{s0_beg} -> {s5_end2}|{s0_beg2} | RR(0|1): {s0_end}|{s1_beg} -> {s0_end2}|{s1_beg2}")

check_bulk_stripe_seams(16)

# Also check WHY a single 0|0 pair at an LL seam is an exact absorbing barrier for Rule 86 | Rule 30!
# Suppose at the LL seam (idx 6W-1 in Rule 86, idx 0 in Rule 30), the state is (0 | 0).
# Can ANY activity in the bulk of Rule 86 (to the left) or Rule 30 (to the right) cross a (0|0) LL seam?
# Let's check:
#   Rule 86 at idx 6W-1 has (L, C=0, R=0): R XOR (C OR L) = 0 XOR (0 OR L) = L!
#   Rule 30 at idx 0    has (L=0, C=0, R): L XOR (C OR R) = 0 XOR (0 OR R) = R!
# Wait: that means (0|0) does NOT block on its own — what DOES block damage at LL seam?!
# Let's inspect the actual frozen LL seam from random IC!
rng = np.random.default_rng(42)
W = 32
init_r = rng.integers(0, 2, size=6 * W, dtype=np.uint8)
g = run_ring(init_r, W, 256, "alt", "glued")
print("\n=== Actual frozen LL seam (5|0) and RR seam (0|1) from random IC ===")
for t in [252, 253, 254, 255]:
    ll = "".join(str(x) for x in g[t, 6*W-6:6*W]) + "|" + "".join(str(x) for x in g[t, 0:6])
    rr = "".join(str(x) for x in g[t, W-6:W]) + "|" + "".join(str(x) for x in g[t, W:W+6])
    print(f"t={t}: LL(5|0)={ll}   RR(0|1)={rr}")

# Check exact 1-step damage barrier at LL seam on the frozen stripe!
# In the frozen stripe: LL(5|0) = ...101010 | 010101...  OR  ...010101 | 101010...
# Wait! Look at ...101010 | 101010... vs ...010100 | 001010...
# Let's check ALL 4 exact Rule 30 / Rule 86 damage propagation rules at an LL seam!
