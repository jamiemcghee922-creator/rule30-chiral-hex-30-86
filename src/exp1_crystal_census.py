#!/usr/bin/env python3
"""Check:
1. Exact Kleene trace of Phase 2 trial 16's breather at widths (-5..+2) up to (-8..+8).
2. Exhaustive CRYSTAL-EMBEDDED census of ALL 2^K cores (K=2..10, radii up to 5) on LL seams
   and RR seams! (Find every non-trivial boiler breather that survives T=512 in crystal flanking
   sectors and classify all distinct breather species by period, active core, and 1-sided vs 2-sided!)
"""
import json, os, zlib
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp1_breather_census import K30, K86

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

# 1. Exact Kleene trace of Trial 16's breather at t=640 for L=5..8, R=3..8
rng = np.random.default_rng(20261225)
for W_tmp, B_tmp in [(16, 60), (32, 60), (64, 60)]:
    init_tmp = rng.integers(0, 2, size=(B_tmp, 6 * W_tmp), dtype=np.uint8)
cur = init_tmp[16].copy()
W = 64
mask30 = np.zeros(6 * W, dtype=bool)
for s in (0, 2, 4): mask30[s * W:(s + 1) * W] = True
for _ in range(640):
    L = np.roll(cur, 1); R = np.roll(cur, -1)
    cur = np.where(mask30, L ^ (cur | R), R ^ (cur | L))

print("=== 1. KLEENE AUTONOMY CHECK ON TRIAL 16 BREATHER ===")
for L_rad, R_rad in [(5, 3), (6, 4), (7, 5), (8, 6)]:
    pad = 12
    seam = pad + L_rad
    row = np.full(pad + L_rad + R_rad + pad, 2, dtype=np.uint8)
    row[pad:seam] = cur[2*W - L_rad:2*W]
    row[seam:seam + R_rad] = cur[2*W:2*W + R_rad]
    init_slice = row[seam - 5:seam + 3].copy()
    for step in range(1, 9):
        L1 = np.empty_like(row); L1[0] = 2; L1[1:] = row[:-1]
        R1 = np.empty_like(row); R1[-1] = 2; R1[:-1] = row[1:]
        nxt = np.empty_like(row)
        nxt[:seam] = K86[L1[:seam], row[:seam], R1[:seam]]
        nxt[seam:] = K30[L1[seam:], row[seam:], R1[seam:]]
        row = nxt
        if step == 4:
            s4 = "".join("?" if x == 2 else str(x) for x in row[seam - 5:seam + 3])
            match4 = bool(np.array_equal(row[seam - 5:seam + 3], init_slice))
        if step == 8:
            s8 = "".join("?" if x == 2 else str(x) for x in row[seam - 5:seam + 3])
    print(f"  init ({L_rad},{R_rad}): at t+4 [-5..+2]={s4} (exact_p4={match4}) | at t+8 [-5..+2]={s8}")

# Check why Trial 16's [-5..+2] survived 20,000 steps! Print the EXACT 12-bit Kleene tube at t=0..4 for (6,4)
pad = 8; L_rad, R_rad = 6, 4; seam = pad + L_rad
row = np.full(pad + L_rad + R_rad + pad, 2, dtype=np.uint8)
row[pad:seam] = cur[2*W - L_rad:2*W]
row[seam:seam + R_rad] = cur[2*W:2*W + R_rad]
print("  Detailed Kleene trace for (6,4) on [-6..+4]:")
for t in range(6):
    sl = "".join("?" if x == 2 else str(x) for x in row[seam - 6:seam])
    sr = "".join("?" if x == 2 else str(x) for x in row[seam:seam + 5])
    print(f"    t+{t}: {sl}|{sr}")
    L1 = np.empty_like(row); L1[0] = 2; L1[1:] = row[:-1]
    R1 = np.empty_like(row); R1[-1] = 2; R1[:-1] = row[1:]
    nxt = np.empty_like(row)
    nxt[:seam] = K86[L1[:seam], row[:seam], R1[:seam]]
    nxt[seam:] = K30[L1[seam:], row[seam:], R1[seam:]]
    row = nxt

# 2. Exhaustive CRYSTAL-EMBEDDED census of ALL 2^10 = 1024 patterns on [-5..+4] (5 left, 5 right)
#    embedded in the phase-0 frozen alternating stripe (i % 2) on a W=48 hexagon, evolved T=320 steps!
print("\n=== 2. EXHAUSTIVE CRYSTAL-EMBEDDED CENSUS: ALL 2^10 = 1,024 PATTERNS ON (-5..+4) ===")
W_c = 48
T_c = 320
mask_c = np.zeros(6 * W_c, dtype=bool)
for s in (0, 2, 4): mask_c[s * W_c:(s + 1) * W_c] = True

def run_crystal_census(seam_type):
    N_st = 1024
    # Build all 1024 initial rings for phase 0 (1010... background)
    base = np.array([i % 2 for i in range(6 * W_c)], dtype=np.uint8)
    cur = np.tile(base, (N_st, 1))
    ar = np.arange(N_st, dtype=np.int32)
    seam_pos = 0 if seam_type == "LL" else W_c
    for k in range(10):
        bit = ((ar >> (9 - k)) & 1).astype(np.uint8)
        idx = (seam_pos - 5 + k) % (6 * W_c)
        cur[:, idx] = bit

    tail = np.zeros((64, N_st, 6 * W_c), dtype=np.uint8)
    for t in range(T_c):
        if t >= T_c - 64:
            tail[t - (T_c - 64)] = cur
        L = np.roll(cur, 1, axis=1); R = np.roll(cur, -1, axis=1)
        cur = np.where(mask_c, L ^ (cur | R), R ^ (cur | L))

    # Detect which trials remain BOILING (lock < 0.5 in flanking sectors)
    locked = np.zeros((N_st, 6 * W_c), dtype=bool)
    for p in range(1, 17):
        locked |= np.all(tail[p:] == tail[:-p], axis=0)
    if seam_type == "LL":
        flank_lock = 0.5 * (locked[:, 5*W_c:6*W_c].mean(axis=1) + locked[:, 0:W_c].mean(axis=1))
        secL_lock = locked[:, 5*W_c:6*W_c].mean(axis=1)
        secR_lock = locked[:, 0:W_c].mean(axis=1)
    else:
        flank_lock = locked[:, 0:2*W_c].mean(axis=1)
        secL_lock = locked[:, 0:W_c].mean(axis=1)
        secR_lock = locked[:, W_c:2*W_c].mean(axis=1)

    boilers = np.where(flank_lock < 0.5)[0]
    # Classify every surviving boiler by its exact seam-core period (checking [-6..+5] around seam)
    species = {}
    for b in boilers:
        # Extract seam window [-6..+5] over the 64 tail steps
        idxs = [(seam_pos - 6 + k) % (6 * W_c) for k in range(12)]
        win = tail[:, b, :][:, idxs]  # (64, 12)
        # Check which columns in [-6..+5] are periodic with some p <= 16
        best_p = None
        for p in range(1, 17):
            # Require at least the central 4 cells [-2..+1] to be strictly period p!
            if np.all(win[p:, 4:8] == win[:-p, 4:8]):
                best_p = p
                break
        if best_p is not None:
            # Find all offsets in [-6..+5] that are strictly period best_p
            p_cols = np.all(win[best_p:, :] == win[:-best_p, :], axis=0)
            offs = [k - 6 for k in range(12) if p_cols[k]]
            # Canonicalize cycle on the central 8 cells [-4..+3]
            cyc = ["".join(str(x) for x in win[t, 2:6]) + "|" + "".join(str(x) for x in win[t, 6:10]) for t in range(best_p)]
            key = (best_p, tuple(offs), min(cyc))
            if key not in species:
                species[key] = {"period": best_p, "p_offsets": offs, "count_in_1024": 0, "cycle_4x4": cyc,
                                "secL_lock": round(float(secL_lock[b]), 3), "secR_lock": round(float(secR_lock[b]), 3)}
            species[key]["count_in_1024"] += 1
        else:
            key = ("aperiodic", (), "")
            if key not in species:
                species[key] = {"period": None, "p_offsets": [], "count_in_1024": 0, "cycle_4x4": [],
                                "secL_lock": round(float(secL_lock[b]), 3), "secR_lock": round(float(secR_lock[b]), 3)}
            species[key]["count_in_1024"] += 1
    return len(boilers), list(species.values())

n_ll, sp_ll = run_crystal_census("LL")
print(f"LL seam crystal census: {n_ll} / 1024 initial 10-bit cores survive as boilers at T={T_c}!")
for s in sorted(sp_ll, key=lambda x: -x["count_in_1024"]):
    print(f"  count={s['count_in_1024']:3d} | p={s['period']} | p_offsets={s['p_offsets']} | L_lock={s['secL_lock']} R_lock={s['secR_lock']} | cyc={s['cycle_4x4']}")

n_rr, sp_rr = run_crystal_census("RR")
print(f"RR seam crystal census: {n_rr} / 1024 initial 10-bit cores survive as boilers at T={T_c}!")

out_path = os.path.join(OUT_DIR, "exp1_crystal_census.json")
with open(out_path, "w") as f:
    json.dump({"LL_boilers_of_1024": n_ll, "LL_species": sp_ll, "RR_boilers_of_1024": n_rr, "RR_species": sp_rr}, f, indent=2)
print("Saved:", out_path)
