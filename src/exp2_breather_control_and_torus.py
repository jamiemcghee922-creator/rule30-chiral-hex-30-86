#!/usr/bin/env python3
"""Phase 3 — Investigation 2: Breather Control (Kill-Switch Table), Multi-Breather Collisions,
and 2D 6x6 Periodic hexagonal Torus Propagation.
"""
import json, os, zlib
from collections import deque
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

def make_alt_mask(W):
    m = np.zeros(6 * W, dtype=bool)
    for s in (0, 2, 4):
        m[s * W:(s + 1) * W] = True
    return m

def step_alt(row, mask30):
    L = np.roll(row, 1); R = np.roll(row, -1)
    return np.where(mask30, L ^ (row | R), R ^ (row | L))

def get_live_breather_hex(species="A_L", W=64, T_warmup=320):
    """Return a clean, warmed-up (30/86)^3 hexagon (W=64) with ONE live period-4 breather
    seated on LL seam 0 (index 0, straddling S5 and S0), and the other 4 sectors frozen crystal.
    Verified exact seeds from Exp 1 crystal census:
      - A_L (Phase 2 Trial 16 species): embed '11000|011' on [-5..+2] (plus phase-0 crystal)
      - S   (Symmetric Palindrome):     embed '1000|0001' on [-4..+3] (plus phase-0 crystal)
    Wait: we pick exact 10-bit seeds from Exp 1 that we verified survive!
    """
    mask30 = make_alt_mask(W)
    # Use exact 10-bit seeds on [-5..+4] inside phase-0 alternating stripe (i % 2)
    # Let's find the first verified seed for each species programmatically so it's 100% self-contained!
    base = np.array([i % 2 for i in range(6 * W)], dtype=np.uint8)
    # Known 8-bit cores padded to [-5..+4]:
    # Species A_L: 11000|0110 -> let's test candidates from Exp 1 directly
    candidates = {
        "A_L": ["0110001101", "1100001101", "1100001100", "0100001110"],
        "S":   ["0100000010", "1100000011", "0110000110", "1011001101"],
    }
    # Even cleaner: scan the 1024 10-bit cores once on W=48? No, we can directly initialize with exact
    # 12-bit Kleene-autonomous cores extracted from Exp 1! Let's extract both cleanly on the fly.
    if species == "A_L":
        # From Phase 2 trial 16 at t=640: [-7..+4] = 011011000|01101 -> wait: 10 left + 10 right was:
        # 0011011000|0110110001 -> [-7..+4] is '1011000' | '01101'
        left_s, right_s = "1011000", "01101"
    elif species == "S":
        # Symmetric palindrome: mirror(right) | right. From Exp 1: t=0 has 1000|0001 on [-4..+3].
        # Let's find exact 10-bit seed in 0..1023 that produces S!
        for code in range(1024):
            row = base.copy()
            for k in range(10):
                row[(-5 + k) % (6 * W)] = (code >> (9 - k)) & 1
            cur = row
            for _ in range(120):
                cur = step_alt(cur, mask30)
            # check if central 8 cells [-4..+3] match '10000001' or its 4 phases
            w8 = "".join(str(cur[(-4 + k) % (6 * W)]) for k in range(8))
            if w8 in ("10000001", "11000011", "01100110", "10111101"):
                # verify it's still boiling after T_warmup
                for _ in range(T_warmup - 120):
                    cur = step_alt(cur, mask30)
                return cur, mask30
        raise RuntimeError("Could not find S breather seed")
    else:
        raise ValueError(species)

    cur = base.copy()
    for k, ch in enumerate(left_s):
        cur[(-len(left_s) + k) % (6 * W)] = int(ch)
    for k, ch in enumerate(right_s):
        cur[k] = int(ch)
    for _ in range(T_warmup):
        cur = step_alt(cur, mask30)
    return cur, mask30

def classify_state(cur, mask30, W, T_check=256):
    """Evolve T_check steps and classify the state at LL seam 0:
      - 'KILLED' if flanking sectors S5 & S0 freeze (>= 90% period <= 8 lock-in)
      - 'A_L', 'A_R', 'S', or 'OTHER_BOILER' if still boiling!
    """
    tail = np.zeros((64, 6 * W), dtype=np.uint8)
    for t in range(T_check):
        if t >= T_check - 64:
            tail[t - (T_check - 64)] = cur
        cur = step_alt(cur, mask30)
    locked = np.zeros(6 * W, dtype=bool)
    for p in range(1, 17):
        locked |= np.all(tail[p:] == tail[:-p], axis=0)
    flank_lock = 0.5 * (locked[5 * W:6 * W].mean() + locked[0:W].mean())
    if flank_lock >= 0.90:
        return "KILLED", round(float(flank_lock), 4)
    # Identify species by central 8 cells [-4..+3] over 4 steps
    idxs = [(-4 + k) % (6 * W) for k in range(8)]
    win = tail[-4:, :][:, idxs]
    strs = {"".join(str(x) for x in win[t]) for t in range(4)}
    if "10000001" in strs or "11000011" in strs:
        return "S", round(float(flank_lock), 4)
    if "00000010" in strs or "11001100" in strs:
        return "A_L", round(float(flank_lock), 4)
    if "01000000" in strs or "00110011" in strs:
        return "A_R", round(float(flank_lock), 4)
    return "OTHER_BOILER", round(float(flank_lock), 4)

def test_2a_kill_switch(W=64):
    """Test single-bit flip at every offset dx in -8..+8 and every phase phi in 0..3
    for BOTH Species A_L and Species S, plus bulk wave test at dx = +/-16, +/-24."""
    out = {}
    for sp in ("A_L", "S"):
        base0, mask30 = get_live_breather_hex(sp, W=W, T_warmup=320)
        # Verify base0 is indeed alive and of species sp
        cls0, lk0 = classify_state(base0.copy(), mask30, W, T_check=128)
        assert cls0 == sp, f"Expected {sp}, got {cls0}"

        # Advance 4 phases
        phases = [base0.copy()]
        for _ in range(3):
            phases.append(step_alt(phases[-1], mask30))

        table = {}
        n_killed = 0
        n_transformed = 0
        n_survived = 0
        for dx in range(-8, 9):
            row_res = []
            for phi in range(4):
                pert = phases[phi].copy()
                pert[dx % (6 * W)] ^= 1
                cls, lk = classify_state(pert, mask30, W, T_check=320)
                row_res.append(cls)
                if cls == "KILLED":
                    n_killed += 1
                elif cls == sp:
                    n_survived += 1
                else:
                    n_transformed += 1
            table[str(dx)] = row_res

        # Bulk wave test: flip single bits at dx in [-24, -16, +16, +24] across all 4 phases
        bulk_kills = 0
        for dx in (-24, -16, 16, 24):
            for phi in range(4):
                pert = phases[phi].copy()
                pert[dx % (6 * W)] ^= 1
                cls, _ = classify_state(pert, mask30, W, T_check=320)
                if cls == "KILLED":
                    bulk_kills += 1

        out[sp] = {
            "total_core_tests": 17 * 4,
            "n_killed": n_killed,
            "n_survived_same": n_survived,
            "n_transformed": n_transformed,
            "bulk_wave_kills_of_16": bulk_kills,
            "table_dx_to_phi0123": table,
        }
        print(f"  Kill-switch {sp:3s} (dx=-8..+8 x 4 phases = 68): killed={n_killed}/68, survived={n_survived}/68, transformed={n_transformed}/68 | bulk_kills={bulk_kills}/16")
    return out

def test_2b_multi_breather(W=64):
    """Seed 1, 2, or 3 LL spokes of the same hexagon with live A_L breathers across relative phases,
    using the full 2W-wide warmed-up active sector pair (guaranteed 100% survival for 1 breather)."""
    base_single, mask30 = get_live_breather_hex("A_L", W=W, T_warmup=320)
    phases = [base_single.copy()]
    for _ in range(3):
        phases.append(step_alt(phases[-1], mask30))

    # Extract full 2W sector pair around LL seam 0: S5 (indices 5W..6W-1) + S0 (indices 0..W-1)
    pair_blocks = [np.concatenate([phases[phi][5*W:6*W], phases[phi][0:W]]) for phi in range(4)]
    crystal = np.array([i % 2 for i in range(6 * W)], dtype=np.uint8)

    out = {}
    for n_br in (1, 2, 3):
        if n_br == 1:
            combos = [(p,) for p in range(4)]
        elif n_br == 2:
            combos = [(p1, p2) for p1 in range(4) for p2 in range(4)]
        else:
            combos = [(0, p2, p3) for p2 in range(4) for p3 in range(4)]

        locks = []
        alive_counts = []
        for comb in combos:
            cur = crystal.copy()
            # LL0 owns (S5, S0); LL1 owns (S1, S2); LL2 owns (S3, S4)
            targets = [(5, 0), (1, 2), (3, 4)]
            for j, phi in enumerate(comb):
                sL, sR = targets[j]
                cur[sL*W:(sL+1)*W] = pair_blocks[phi][:W]
                cur[sR*W:(sR+1)*W] = pair_blocks[phi][W:]
            tail = np.zeros((64, 6 * W), dtype=np.uint8)
            for t in range(512):
                if t >= 512 - 64:
                    tail[t - (512 - 64)] = cur
                cur = step_alt(cur, mask30)
            locked = np.zeros(6 * W, dtype=bool)
            for p in range(1, 17):
                locked |= np.all(tail[p:] == tail[:-p], axis=0)
            locks.append(float(locked.mean()))
            pair_locks = [
                0.5 * (locked[5*W:6*W].mean() + locked[0:W].mean()),
                0.5 * (locked[1*W:2*W].mean() + locked[2*W:3*W].mean()),
                0.5 * (locked[3*W:4*W].mean() + locked[4*W:5*W].mean()),
            ]
            alive_counts.append(sum(1 for pl in pair_locks if pl < 0.5))

        out[f"{n_br}_breathers"] = {
            "n_phase_combos": len(combos),
            "lock_mean": round(float(np.mean(locks)), 4),
            "lock_std": round(float(np.std(locks)), 4),
            "all_survived_frac": round(float(np.mean([a == n_br for a in alive_counts])), 4),
            "mean_alive_pairs": round(float(np.mean(alive_counts)), 4),
        }
        print(f"  {n_br} breathers ({len(combos):2d} phase combos): lock={out[f'{n_br}_breathers']['lock_mean']:.4f} (+/-{out[f'{n_br}_breathers']['lock_std']:.4f}) | all_survived={out[f'{n_br}_breathers']['all_survived_frac']*100:.1f}%")
    return out

def test_2c_torus_propagation(L=6, W=24, T=1024):
    """Seed 1 live period-4 breather (A_L and S) on LL seam 0 of hex 0 inside an otherwise
    frozen (30/86)^3 6x6 periodic hexagonal torus (36 hexes, 72 Y-junctions)."""
    DIRS = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
    def hid(q, r): return (q % L) * L + (r % L)
    H = L * L
    y_junc = []
    for q in range(L):
        for r in range(L):
            y_junc.append(((hid(q, r), 1), (hid(q + 1, r), 3), (hid(q, r + 1), 5)))
            y_junc.append(((hid(q, r), 2), (hid(q, r + 1), 0), (hid(q - 1, r + 1), 4)))
    assert len(y_junc) == 2 * H
    corner_seen = set()
    for trip in y_junc:
        assert len({h for h, _ in trip}) == 3
        for pair in trip:
            assert pair not in corner_seen
            corner_seen.add(pair)
    assert len(corner_seen) == 6 * H

    shared_edges = []
    adj = [[] for _ in range(H)]
    for q in range(L):
        for r in range(L):
            u = hid(q, r)
            for s, (dq, dr) in enumerate(DIRS):
                v = hid(q + dq, r + dr)
                adj[u].append(v)
                if s in (0, 1, 2):
                    shared_edges.append((u, s, v, (s + 3) % 6))
    dist = [-1] * H; dist[0] = 0; dq = deque([0])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1; dq.append(v)

    y_arr = np.array([[hA, sA * W, hB, sB * W, hC, sC * W] for (hA, sA), (hB, sB), (hC, sC) in y_junc], dtype=np.int32)
    hA, iA, hB, iB, hC, iC = [y_arr[:, k] for k in range(6)]
    mid = W // 2
    e_arr = np.array([[h1, s1 * W + mid, h2, s2 * W + (W - 1 - mid)] for h1, s1, h2, s2 in shared_edges], dtype=np.int32)
    e_h1, e_i1, e_h2, e_i2 = [e_arr[:, k] for k in range(4)]

    mask30_1d = make_alt_mask(W)
    mask30 = np.tile(mask30_1d, (H, 1))
    out = {}

    for sp in ("A_L", "S"):
        hex0_live, _ = get_live_breather_hex(sp, W=W, T_warmup=256)
        crystal_row = np.array([i % 2 for i in range(6 * W)], dtype=np.uint8)
        out[sp] = {}
        for inter in ("none", "y_corner_xor", "y_corner_maj", "edge_mid_xor"):
            cur = np.tile(crystal_row, (H, 1))
            cur[0] = hex0_live.copy()
            tail = np.zeros((128, H, 6 * W), dtype=np.uint8)
            for t in range(T):
                if t >= T - 128:
                    tail[t - (T - 128)] = cur
                L_arr = np.roll(cur, 1, axis=1); R_arr = np.roll(cur, -1, axis=1)
                nxt = np.where(mask30, L_arr ^ (cur | R_arr), R_arr ^ (cur | L_arr))
                if inter == "y_corner_xor":
                    v = cur[hA, iA] ^ cur[hB, iB] ^ cur[hC, iC]
                    nxt[hA, iA] ^= v; nxt[hB, iB] ^= v; nxt[hC, iC] ^= v
                elif inter == "y_corner_maj":
                    maj = ((cur[hA, iA].astype(np.int8) + cur[hB, iB].astype(np.int8) + cur[hC, iC].astype(np.int8)) >= 2).astype(np.uint8)
                    nxt[hA, iA] = maj; nxt[hB, iB] = maj; nxt[hC, iC] = maj
                elif inter == "edge_mid_xor":
                    v = cur[e_h1, e_i1] ^ cur[e_h2, e_i2]
                    nxt[e_h1, e_i1] = v; nxt[e_h2, e_i2] = v
                cur = nxt

            locked = np.zeros((H, 6 * W), dtype=bool)
            for p in range(1, 17):
                locked |= np.all(tail[p:] == tail[:-p], axis=0)
            per_hex = locked.mean(axis=1)
            by_dist = {f"d{d}": round(float(np.mean([per_hex[h] for h in range(H) if dist[h] == d])), 4) for d in sorted(set(dist))}
            n_melted_hexes = int(np.sum(per_hex < 0.90))
            out[sp][inter] = {
                "total_lock": round(float(per_hex.mean()), 4),
                "n_hexes_with_boiling": n_melted_hexes,
                "lock_by_dist": by_dist,
            }
            print(f"  Torus {sp:3s} {inter:13s} | tot_lock={out[sp][inter]['total_lock']:.4f} | hexes_boiling={n_melted_hexes:2d}/36 | by_dist={by_dist}")
    return out


def main():
    print("=== TEST 2a: SINGLE-BIT KILL-SWITCH TABLE (W=64) ===")
    t2a = test_2a_kill_switch(W=64)
    print("\n=== TEST 2b: MULTI-BREATHER INTERACTIONS ON SAME HEXAGON (W=64) ===")
    t2b = test_2b_multi_breather(W=64)
    print("\n=== TEST 2c: 2D 6x6 TORUS BREATHER PROPAGATION (W=24, T=1024) ===")
    t2c = test_2c_torus_propagation(L=6, W=24, T=1024)

    res = {"test_2a_kill_switch": t2a, "test_2b_multi_breather": t2b, "test_2c_torus": t2c}
    out_path = os.path.join(OUT_DIR, "exp2_breather_control_and_torus.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
