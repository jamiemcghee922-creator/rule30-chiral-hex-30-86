#!/usr/bin/env python3
"""Phase 2 — Investigation 2: 2D Periodic hexagonal Lattice (6x6 = 36 hexagons on a torus)
& Chaotic Furnace Defect Caging.
Exact degree-3 Y-junction topology verified by assertions.
"""
import json, os, zlib
from collections import deque
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

DIRS = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]

def build_torus_topology(L=6):
    """Build exact L x L periodic hexagonal torus:
      - H = L*L hexagons indexed 0..H-1 by hid(q,r) = q*L + r.
      - 2*L*L distinct 120-deg Y-junctions (L^2 pure-RR Y+ and L^2 pure-LL Y-).
      - 3*L*L distinct shared outer edges.
      - Exact shortest-path graph distance from hex (0,0) to every hex.
    """
    def hid(q, r):
        return (q % L) * L + (r % L)

    H = L * L
    y_junctions = []  # list of ((hA, seamA), (hB, seamB), (hC, seamC), kind)
    for q in range(L):
        for r in range(L):
            # Up-triangle Y+ (meets seams 1, 3, 5 -> all RR seams in uniform alt lattice!)
            y_junctions.append(((hid(q, r), 1), (hid(q + 1, r), 3), (hid(q, r + 1), 5), "RR"))
            # Down-triangle Y- (meets seams 2, 0, 4 -> all LL seams in uniform alt lattice!)
            y_junctions.append(((hid(q, r), 2), (hid(q, r + 1), 0), (hid(q - 1, r + 1), 4), "LL"))

    # Strict topological verification!
    assert len(y_junctions) == 2 * H
    corner_seen = set()
    for (hA, sA), (hB, sB), (hC, sC), kind in y_junctions:
        assert len({hA, hB, hC}) == 3, "Y-junction must join 3 distinct hexagons"
        for pair in ((hA, sA), (hB, sB), (hC, sC)):
            assert pair not in corner_seen, f"Duplicate hex corner {pair}"
            corner_seen.add(pair)
    assert len(corner_seen) == 6 * H, "Every hex must have all 6 corners accounted for"

    # Shared edges (each undirected edge once: directions s=0,1,2)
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
    assert len(shared_edges) == 3 * H

    # BFS graph distance from hex 0 = (0, 0)
    dist = [-1] * H
    dist[0] = 0
    dq = deque([0])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                dq.append(v)
    assert all(d >= 0 for d in dist)
    return H, y_junctions, shared_edges, dist

def build_lattice_mask30(H, W, hex_types):
    """hex_types: list of length H, each 'alt' or 'same'."""
    mask = np.zeros((H, 6 * W), dtype=bool)
    for h, ht in enumerate(hex_types):
        if ht == "same":
            mask[h, :] = True
        elif ht == "alt":
            for s in (0, 2, 4):
                mask[h, s * W:(s + 1) * W] = True
        else:
            raise ValueError(ht)
    return mask

def run_torus(init_state, W, T, mask30, y_arr, edge_arr, inter_mode="y_corner_xor",
              p_couple=1.0, or_defect_hex=None, rng=None):
    """init_state shape (H, 6*W). Fast vectorized torus evolution.
    y_arr: int32 array shape (2H, 6) = [hA, idxA, hB, idxB, hC, idxC].
    edge_arr: int32 array shape (3H, 4) = [h1, idx1, h2, idx2].
    Returns last tail_len=128 rows (shape (128, H, 6*W)) and final row.
    """
    H, N = init_state.shape
    cur = init_state.copy()
    tail_len = min(128, T // 2)
    tail = np.zeros((tail_len, H, N), dtype=np.uint8)

    hA, iA = y_arr[:, 0], y_arr[:, 1]
    hB, iB = y_arr[:, 2], y_arr[:, 3]
    hC, iC = y_arr[:, 4], y_arr[:, 5]
    e_h1, e_i1 = edge_arr[:, 0], edge_arr[:, 1]
    e_h2, e_i2 = edge_arr[:, 2], edge_arr[:, 3]
    nY = len(hA)

    for t in range(T):
        if t >= T - tail_len:
            tail[t - (T - tail_len)] = cur
        if t == T - 1:
            break
        L = np.roll(cur, 1, axis=1)
        R = np.roll(cur, -1, axis=1)
        nxt = np.where(mask30, L ^ (cur | R), R ^ (cur | L))

        # Optional OR-valve defect on hex 0 (disables all 3 LL seams of hex 0)
        if or_defect_hex is not None:
            for s in (0, 2, 4):
                idx = s * W
                nxt[or_defect_hex, idx] = L[or_defect_hex, idx] | R[or_defect_hex, idx]

        # Inter-hex coupling
        if inter_mode == "none" or p_couple <= 0.0:
            pass
        elif inter_mode == "y_corner_xor":
            v = cur[hA, iA] ^ cur[hB, iB] ^ cur[hC, iC]
            if p_couple < 1.0:
                active = (rng.random(nY) < p_couple).astype(np.uint8)
                v = v & active
            nxt[hA, iA] ^= v
            nxt[hB, iB] ^= v
            nxt[hC, iC] ^= v
        elif inter_mode == "y_corner_maj":
            maj = ((cur[hA, iA].astype(np.int8) + cur[hB, iB].astype(np.int8) + cur[hC, iC].astype(np.int8)) >= 2).astype(np.uint8)
            if p_couple < 1.0:
                active = rng.random(nY) < p_couple
                nxt[hA, iA] = np.where(active, maj, nxt[hA, iA])
                nxt[hB, iB] = np.where(active, maj, nxt[hB, iB])
                nxt[hC, iC] = np.where(active, maj, nxt[hC, iC])
            else:
                nxt[hA, iA] = maj
                nxt[hB, iB] = maj
                nxt[hC, iC] = maj
        elif inter_mode == "edge_mid_xor":
            v = cur[e_h1, e_i1] ^ cur[e_h2, e_i2]
            nxt[e_h1, e_i1] = v
            nxt[e_h2, e_i2] = v
        else:
            raise ValueError(inter_mode)
        cur = nxt
    return tail

def lattice_lock_by_hex(tail, max_p=16):
    """tail shape (L, H, N). Returns per-hex lock fraction (length H) and zlib ratio."""
    L, H, N = tail.shape
    locked = np.zeros((H, N), dtype=bool)
    for p in range(1, max_p + 1):
        locked |= np.all(tail[p:] == tail[:-p], axis=0)
    per_hex = locked.mean(axis=1)
    raw = np.packbits(tail.ravel()).tobytes()
    zrat = len(zlib.compress(raw, 6)) / max(1, len(raw))
    return per_hex, float(zrat)

def run_damage_reach(init_state, W, T_pre, T_post, mask30, y_arr, edge_arr, inter_mode, p_couple, rng_seed):
    """Run T_pre steps, then flip 1 cell at hex 0 sector 0 midpoint, run T_post steps with IDENTICAL
    stochastic coupling RNG stream, and return number of hexagons with any bit difference!"""
    H, N = init_state.shape
    # Pre-evolve
    tail_pre = run_torus(init_state, W, T_pre, mask30, y_arr, edge_arr, inter_mode, p_couple,
                         rng=np.random.default_rng(rng_seed))
    state0 = tail_pre[-1].copy()
    state_p = state0.copy()
    state_p[0, W // 2] ^= 1

    # Evolve base and perturbed with IDENTICAL coupling noise stream
    t_b = run_torus(state0, W, T_post, mask30, y_arr, edge_arr, inter_mode, p_couple,
                    rng=np.random.default_rng(rng_seed + 9999))
    t_p = run_torus(state_p, W, T_post, mask30, y_arr, edge_arr, inter_mode, p_couple,
                    rng=np.random.default_rng(rng_seed + 9999))
    diff = t_b ^ t_p
    hex_hit = np.any(diff, axis=(0, 2))
    return int(hex_hit.sum()), float(diff[-1].mean())

def main():
    L = 6
    W = 24
    H, y_junc, s_edges, dist = build_torus_topology(L)
    print(f"Torus verified: {L}x{L} = {H} hexagons, {len(y_junc)} Y-junctions (36 RR + 36 LL), {len(s_edges)} shared edges")
    dist_counts = {d: dist.count(d) for d in sorted(set(dist))}
    print("Hex counts by graph distance from (0,0):", dist_counts)

    y_arr = np.array([[hA, sA * W, hB, sB * W, hC, sC * W] for (hA, sA), (hB, sB), (hC, sC), _ in y_junc], dtype=np.int32)
    mid = W // 2
    edge_arr = np.array([[h1, s1 * W + mid, h2, s2 * W + (W - 1 - mid)] for h1, s1, h2, s2 in s_edges], dtype=np.int32)

    rng = np.random.default_rng(20261225)
    res = {"L": L, "H": H, "W": W, "dist_counts": dist_counts, "test_2a_percolation": {}, "test_2b_defect_caging": {}}

    # Test 2a: Percolation sweep of p_couple under y_corner_xor (and y_corner_maj at p=1)
    p_grid = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    n_tr = 12
    T_run = 320
    print(f"\n=== TEST 2a: 2D TORUS PERCOLATION SWEEP (6x6={H} hexes, W={W}, T={T_run}, n={n_tr}) ===")
    for chir in ["same", "alt"]:
        mask30 = build_lattice_mask30(H, W, [chir] * H)
        res["test_2a_percolation"][chir] = {"y_corner_xor": {}, "y_corner_maj_p1": {}}
        print(f"  -- Chirality: {chir} (y_corner_xor) --")
        for p in p_grid:
            locks, zrats, reaches, final_dmgs = [], [], [], []
            for tr in range(n_tr):
                init = rng.integers(0, 2, size=(H, 6 * W), dtype=np.uint8)
                seed_tr = int(p * 10000) * 100 + tr
                tail = run_torus(init, W, T_run, mask30, y_arr, edge_arr, "y_corner_xor", p, rng=np.random.default_rng(seed_tr))
                per_hex, zr = lattice_lock_by_hex(tail)
                locks.append(float(per_hex.mean()))
                zrats.append(zr)
                rch, fdmg = run_damage_reach(init, W, 160, 160, mask30, y_arr, edge_arr, "y_corner_xor", p, seed_tr)
                reaches.append(rch)
                final_dmgs.append(fdmg)
            rec = {
                "n_trials": n_tr,
                "lock_mean": round(float(np.mean(locks)), 4),
                "lock_std": round(float(np.std(locks)), 4),
                "zlib_mean": round(float(np.mean(zrats)), 4),
                "hexes_hit_mean": round(float(np.mean(reaches)), 2),
                "hexes_hit_std": round(float(np.std(reaches)), 2),
                "hexes_hit_frac": round(float(np.mean(reaches)) / H, 4),
                "final_damage_mean": round(float(np.mean(final_dmgs)), 4),
            }
            res["test_2a_percolation"][chir]["y_corner_xor"][str(p)] = rec
            print(f"    p={p:4.2f} | lock={rec['lock_mean']:.4f} zlib={rec['zlib_mean']:.4f} | hexes_hit={rec['hexes_hit_mean']:5.2f}/{H} ({rec['hexes_hit_frac']*100:5.1f}%)")

        # Also y_corner_maj at p=1.0
        locks, zrats, reaches = [], [], []
        for tr in range(n_tr):
            init = rng.integers(0, 2, size=(H, 6 * W), dtype=np.uint8)
            tail = run_torus(init, W, T_run, mask30, y_arr, edge_arr, "y_corner_maj", 1.0)
            per_hex, zr = lattice_lock_by_hex(tail)
            locks.append(float(per_hex.mean())); zrats.append(zr)
            rch, _ = run_damage_reach(init, W, 160, 160, mask30, y_arr, edge_arr, "y_corner_maj", 1.0, 500 + tr)
            reaches.append(rch)
        rec_m = {
            "n_trials": n_tr,
            "lock_mean": round(float(np.mean(locks)), 4),
            "zlib_mean": round(float(np.mean(zrats)), 4),
            "hexes_hit_mean": round(float(np.mean(reaches)), 2),
        }
        res["test_2a_percolation"][chir]["y_corner_maj_p1"] = rec_m
        print(f"    maj p=1 | lock={rec_m['lock_mean']:.4f} zlib={rec_m['zlib_mean']:.4f} | hexes_hit={rec_m['hexes_hit_mean']:5.2f}/{H}")

    # Test 2b: Defect Caging — embed 1 chaotic furnace at hex 0 inside 35-hex alt crystal!
    print(f"\n=== TEST 2b: DEFECT CAGING ON 6x6={H} TORUS (W={W}, T=512, n=15 random trials) ===")
    n_def = 15
    T_def = 512
    defect_cases = [
        ("furnace_30_6", "same", None),
        ("valve_3_LL_or", "alt", 0),
    ]
    for dname, h0_type, or_h in defect_cases:
        htypes = [h0_type] + ["alt"] * (H - 1)
        mask30 = build_lattice_mask30(H, W, htypes)
        res["test_2b_defect_caging"][dname] = {}
        for inter in ["y_corner_xor", "y_corner_maj", "edge_mid_xor"]:
            dist_locks = {d: [] for d in sorted(set(dist))}
            tot_locks, zrats = [], []
            for _ in range(n_def):
                init = rng.integers(0, 2, size=(H, 6 * W), dtype=np.uint8)
                tail = run_torus(init, W, T_def, mask30, y_arr, edge_arr, inter, 1.0, or_defect_hex=or_h)
                per_hex, zr = lattice_lock_by_hex(tail)
                tot_locks.append(float(per_hex.mean()))
                zrats.append(zr)
                for d in dist_locks:
                    idxs = [h for h in range(H) if dist[h] == d]
                    dist_locks[d].append(float(per_hex[idxs].mean()))
            rec = {
                "n_trials": n_def,
                "total_lock_mean": round(float(np.mean(tot_locks)), 4),
                "zlib_mean": round(float(np.mean(zrats)), 4),
                "lock_by_distance": {f"d{d}": round(float(np.mean(v)), 4) for d, v in dist_locks.items()},
                "lock_std_by_distance": {f"d{d}": round(float(np.std(v)), 4) for d, v in dist_locks.items()},
            }
            res["test_2b_defect_caging"][dname][inter] = rec
            print(f"  {dname:14s} {inter:13s} | tot_lock={rec['total_lock_mean']:.4f} zlib={rec['zlib_mean']:.4f} | by_dist={rec['lock_by_distance']}")

    out_path = os.path.join(OUT_DIR, "exp2_2d_torus_lattice.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
