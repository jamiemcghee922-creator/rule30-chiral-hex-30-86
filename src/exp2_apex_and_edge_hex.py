#!/usr/bin/env python3
"""Experiment 2: Apex-Outward Expanding Hexagon (Geometry II) and
Edge-Inward Shrinking Hexagon (Geometry III).
Tests both exact light-cone sectors W(t)=2t+1 and true equilateral-grid concentric
rings W(t)=t+1 (perimeter 6t) under same (30^6), alternating (30/86)^3, and triplet (30/54/86)^2.
"""
import json, os, zlib
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

def make_lut(rule_num):
    return np.array([(rule_num >> i) & 1 for i in range(8)], dtype=np.uint8)

LUT_MAP = {30: make_lut(30), 86: make_lut(86), 54: make_lut(54)}

def get_sec_rules(chirality):
    if chirality == "same":
        return [30, 30, 30, 30, 30, 30]
    elif chirality == "alt":
        return [30, 86, 30, 86, 30, 86]
    elif chirality == "triplet":
        return [30, 54, 86, 30, 54, 86]
    raise ValueError(chirality)

def run_apex_outward_cone(R, chirality, coupling, init_seeds=None):
    """Geometry II-A: Apex-outward expanding cone.
    At shell t=0..R, each sector s in 0..5 has width W(t) = 2t+1 (indices 0..2t).
    When stepping t -> t+1, each sector expands by 1 cell on left and 1 cell on right.
    Coupling across radial seam between sector s (right edge) and sector s+1 (left edge):
      - free: ghost cells outside [0..2t] are 0 (exact isolated 1D Rule 30/86)
      - glued: ghost cell to the right of sector s is sector (s+1)'s leftmost cell (and vice versa),
               using a 2-cell overlap so the newly created outer cells (s, 2t+2) and (s+1, 0)
               read directly across the seam!
      - neutral_wall: spoke ghost = 0, and new outer cell reads (edge_s, 0, edge_{s+1})
      - xor_seam: newly created seam-adjacent cells get edge_s XOR edge_{s+1}
      - or_seam:  newly created seam-adjacent cells get edge_s OR edge_{s+1}
    Returns list of 6 arrays (each padded to (R+1, 2R+1) centred at col R).
    """
    sec_rules = get_sec_rules(chirality)
    luts = [LUT_MAP[r] for r in sec_rules]
    if init_seeds is None:
        init_seeds = [1, 1, 1, 1, 1, 1]

    # Maintain current row per sector as list of 6 1D arrays of length 2t+1
    rows = [np.array([init_seeds[s]], dtype=np.uint8) for s in range(6)]
    history = [np.zeros((R + 1, 2 * R + 1), dtype=np.uint8) for _ in range(6)]
    for s in range(6):
        history[s][0, R] = rows[s][0]

    for t in range(R):
        new_rows = []
        w_old = 2 * t + 1
        w_new = 2 * t + 3
        for s in range(6):
            cur = rows[s]
            left_nb = rows[(s - 1) % 6]
            right_nb = rows[(s + 1) % 6]
            # Pad cur by 2 cells on each side to compute w_new = w_old + 2 cells
            # Indices in padded array: 0, 1 are left ghosts; 2..w_old+1 are cur; w_old+2, w_old+3 are right ghosts.
            # New cell k in 0..w_new-1 has centre at padded index k+1, L=k, R=k+2.
            pad = np.zeros(w_old + 4, dtype=np.uint8)
            pad[2:w_old + 2] = cur
            if coupling == "free":
                pass  # ghosts remain 0
            elif coupling == "glued":
                # Direct periodic ring: left ghosts come from right end of left_nb; right ghosts from left end of right_nb
                pad[1] = left_nb[-1]
                pad[0] = left_nb[-2] if w_old >= 2 else left_nb[-1]
                pad[w_old + 2] = right_nb[0]
                pad[w_old + 3] = right_nb[1] if w_old >= 2 else right_nb[0]
            elif coupling == "neutral_wall":
                # 1 neutral (0) wall cell at the spoke, neighbour beyond it
                pad[1] = 0
                pad[0] = left_nb[-1]
                pad[w_old + 2] = 0
                pad[w_old + 3] = right_nb[0]
            elif coupling in ("xor_seam", "or_seam"):
                pad[1] = left_nb[-1]
                pad[0] = left_nb[-2] if w_old >= 2 else left_nb[-1]
                pad[w_old + 2] = right_nb[0]
                pad[w_old + 3] = right_nb[1] if w_old >= 2 else right_nb[0]

            L = pad[0:w_new]
            C = pad[1:w_new + 1]
            R_arr = pad[2:w_new + 2]
            nxt = luts[s][(L << 2) | (C << 1) | R_arr]
            if coupling == "xor_seam":
                nxt[0] = left_nb[-1] ^ cur[0]
                nxt[-1] = cur[-1] ^ right_nb[0]
            elif coupling == "or_seam":
                nxt[0] = left_nb[-1] | cur[0]
                nxt[-1] = cur[-1] | right_nb[0]
            new_rows.append(nxt)
            # Store centred in history
            start = R - (t + 1)
            history[s][t + 1, start:start + w_new] = nxt
        rows = new_rows
    return history

def run_equilateral_ring_outward(R, chirality, init_ring1=None):
    """Geometry II-B: True equilateral triangular lattice concentric rings!
    On a regular triangular lattice inside a hexagon, ring t >= 1 has 6*t vertices
    (t vertices per sector, sharing the 6 radial spoke vertices).
    As t -> t+1, each sector grows by 1 vertex (not 2!), so the 3-cell Rule 30/86
    light cones from adjacent sectors overlap continuously at every radial step!
    Specifically, each vertex k in sector s on ring t+1 (k = 0..t, where k=0 is the
    spoke vertex) projects radially to ring t (length 6t) via the equilateral-grid
    parent mapping:
      - spoke vertex (k=0) on ring t+1 sits directly outside spoke vertex (k=0) on ring t,
        with 3 parents on ring t: (s-1, t-1), (s, 0), (s, 1)  [exact ring neighbours!]
      - interior vertex k in 1..t on ring t+1 sits between vertices k-1 and k on ring t,
        taking 3 ring-t neighbours: (k-1, k, k+1) on the periodic 6t ring (wrapping into
        sector s+1 at k=t).
    Notice: for alt chirality, to keep exact D3 mirror symmetry at spokes, spoke vertices
    use symmetric Rule 22/94 or mirror-consistent rule; here we test both direct sector
    assignment (sector s owns k=0..t-1) and symmetric-spoke assignment.
    """
    sec_rules = get_sec_rules(chirality)
    luts = [LUT_MAP[r] for r in sec_rules]
    if init_ring1 is None:
        ring = np.ones(6, dtype=np.uint8)
    else:
        ring = np.array(init_ring1, dtype=np.uint8)

    rings = [ring.copy()]
    for t in range(1, R):
        # Current ring has 6*t vertices; next ring has 6*(t+1) vertices
        N_old = 6 * t
        N_new = 6 * (t + 1)
        nxt = np.zeros(N_new, dtype=np.uint8)
        for s in range(6):
            lut = luts[s]
            base_old = s * t
            base_new = s * (t + 1)
            for k in range(t + 1):
                # Map k in [0..t] symmetrically onto old ring index around base_old + k*(t-1)/t
                # Cleaner exact triangular-lattice parents:
                # For k=0 (spoke): centre = base_old, L = base_old - 1, R = base_old + 1
                # For k=1..t: centre = base_old + k - 1 (or rounded), keeping 3 consecutive ring-t cells
                if k == 0:
                    c_idx = base_old % N_old
                elif k == t:
                    c_idx = (base_old + t - 1) % N_old
                else:
                    # Symmetric parent index inside sector
                    c_idx = (base_old + k) % N_old
                L = ring[(c_idx - 1) % N_old]
                C = ring[c_idx]
                Rv = ring[(c_idx + 1) % N_old]
                nxt[base_new + k] = lut[(L << 2) | (C << 1) | Rv]
        ring = nxt
        rings.append(ring.copy())
    return rings

def run_edge_inward(R, chirality, coupling, init_outer):
    """Geometry III: Edge-inward shrinking hexagon.
    Starts at outer shell t=0 with 6 sectors of width W0 = 2R+1 each (total 6*(2R+1)).
    At each inward step t -> t+1, each sector shrinks by 2 cells (1 from each side),
    reaching width 1 at t=R (the 6 apex cells around centre O!).
    Coupling:
      - free: interior shrinking uses only the sector's own cells (exact 1D light-cone contraction!)
      - glued: before shrinking, the outer edge cells of sector s interact with sector s-1 and s+1
               (we compute full periodic step on current ring 6*W(t), then drop the 2 seam-most cells
               OR keep shrinking by 2 cells per sector after periodic step).
    Wait: for exact comparison with free, in 'free' each sector's 2R+1 outer cells uniquely
    determine its apex cell at t=R with ZERO influence from neighbours!
    In 'glued', we shrink by 1 cell per step (total 6*(R+1-t) cells, matching equilateral rings!)
    so adjacent sectors DO interact as waves converge on centre O!
    """
    sec_rules = get_sec_rules(chirality)
    luts = [LUT_MAP[r] for r in sec_rules]
    # Use width W(t) = R + 1 - t per sector (so t=0 has W=R+1, t=R has W=1: 6 centre apex cells)
    ring = init_outer.copy()  # length 6*(R+1)
    rings = [ring.copy()]
    for t in range(R):
        w_cur = R + 1 - t
        w_nxt = R - t
        N_cur = 6 * w_cur
        # First compute 1 step on current ring
        L = np.roll(ring, 1)
        C = ring
        Rv = np.roll(ring, -1)
        if coupling == "free":
            for s in range(6):
                L[s * w_cur] = 0
                Rv[(s + 1) * w_cur - 1] = 0
        stepped = np.zeros(N_cur, dtype=np.uint8)
        for s in range(6):
            sl = slice(s * w_cur, (s + 1) * w_cur)
            stepped[sl] = luts[s][(L[sl] << 2) | (C[sl] << 1) | Rv[sl]]
        # Now contract each sector from w_cur -> w_nxt by dropping 1 cell symmetrically:
        # drop leftmost on even t, rightmost on odd t (preserves exact mirror symmetry between pairs!)
        nxt = np.zeros(6 * w_nxt, dtype=np.uint8)
        for s in range(6):
            seg = stepped[s * w_cur:(s + 1) * w_cur]
            # Symmetric contraction: average/drop Alternating ends in mirror-consistent way
            if s % 2 == 0:
                sub = seg[1:] if (t % 2 == 0) else seg[:-1]
            else:
                sub = seg[:-1] if (t % 2 == 0) else seg[1:]
            nxt[s * w_nxt:(s + 1) * w_nxt] = sub
        ring = nxt
        rings.append(ring.copy())
    return rings

def count_all_white_left_diags(sec_hist, R):
    """In an apex-outward cone (R+1, 2R+1), left diagonal d >= 0 is cell (t, R - t + d) for t >= d//2.
    Check which diagonals d in 0..40 are eventually all-white (0 for all t >= max(10, d))."""
    white_ds = []
    for d in range(min(45, R // 2)):
        # Cells on diagonal d: col = R - t + d, valid for t from (d+1)//2 to R
        t_start = max(d + 2, 12)
        if t_start >= R:
            continue
        vals = [sec_hist[t, R - t + d] for t in range(t_start, R + 1) if 0 <= R - t + d < 2 * R + 1]
        if vals and all(v == 0 for v in vals):
            white_ds.append(d)
    return white_ds

def main():
    R = 80
    res = {"R": R, "apex_outward_cone": {}, "equilateral_ring": {}, "edge_inward": {}}

    # 1. Apex-outward cone (R=80)
    print("=== GEOMETRY II-A: APEX-OUTWARD CONE (R=80) ===")
    for chir in ["same", "alt", "triplet"]:
        res["apex_outward_cone"][chir] = {}
        for coup in ["free", "glued", "neutral_wall", "xor_seam", "or_seam"]:
            hist = run_apex_outward_cone(R, chir, coup)
            # Check white left diagonals in Sector 0 (Rule 30)
            wds0 = count_all_white_left_diags(hist[0], R)
            # Check density in outer half (t >= R//2) inside the cone
            ones, tot = 0, 0
            for s in range(6):
                for t in range(R // 2, R + 1):
                    seg = hist[s][t, R - t:R + t + 1]
                    ones += int(seg.sum())
                    tot += len(seg)
            rho = ones / tot
            # Check exact sector0-sector1 mirror symmetry for alt
            mir01 = bool(np.array_equal(hist[0], hist[1][:, ::-1]))
            # Check how much of Sector 0 matches isolated Rule 30 (free)
            if coup == "free" and chir == "same":
                base_r30 = hist[0]
            diff_vs_free = float((hist[0] ^ base_r30).mean()) if chir in ("same", "alt", "triplet") else None
            # Check alternating stripe fraction on outer shell t=R in Sector 0
            outer0 = hist[0][R]
            alt_matches = float(np.mean(outer0[1:] != outer0[:-1]))
            res["apex_outward_cone"][chir][coup] = {
                "density_outer_half": round(rho, 4),
                "sec0_white_left_diags": wds0,
                "sec0_diff_vs_isolated_r30": round(diff_vs_free, 4),
                "sec0_outer_alt_stripe_frac": round(alt_matches, 4),
                "sec0_sec1_mirror_exact": mir01,
            }
            print(f"{chir:7s} {coup:12s} | rho={rho:.4f} diff_vs_r30={diff_vs_free:.4f} alt_stripe={alt_matches:.3f} mir01={mir01} white_d={wds0}")

    # 2. Equilateral ring outward (R=80, single seed vs random ring-1)
    print("\n=== GEOMETRY II-B: EQUILATERAL CONCENTRIC RING (R=80) ===")
    for chir in ["same", "alt", "triplet"]:
        rings = run_equilateral_ring_outward(R, chir, init_ring1=[1,1,1,1,1,1])
        # Compute outer-half density and alternating-stripe fraction on final ring
        outer = rings[-1]
        rho = float(np.mean([r.mean() for r in rings[R // 2:]]))
        alt_frac = float(np.mean(outer != np.roll(outer, -1)))
        # Also test 6-bit asymmetry: flip 1 bit in ring 1 -> how much of ring R changes?
        rings_p = run_equilateral_ring_outward(R, chir, init_ring1=[0,1,1,1,1,1])
        diff_outer = float((rings[-1] ^ rings_p[-1]).mean())
        sec_diffs = [round(float((rings[-1][s*R:(s+1)*R] ^ rings_p[-1][s*R:(s+1)*R]).mean()), 3) for s in range(6)]
        res["equilateral_ring"][chir] = {
            "density_outer_half": round(rho, 4),
            "outer_alt_stripe_frac": round(alt_frac, 4),
            "single_apex_flip_outer_damage": round(diff_outer, 4),
            "sector_outer_damage": sec_diffs,
        }
        print(f"{chir:7s} | rho={rho:.4f} outer_alt_frac={alt_frac:.4f} apex_flip_dmg={diff_outer:.4f} sec_dmg={sec_diffs}")

    # 3. Edge-inward shrinking hexagon (R=64, n=40 random outer boundaries)
    print("\n=== GEOMETRY III: EDGE-INWARD SHRINKING HEXAGON (R=64, n=40 random) ===")
    rng = np.random.default_rng(20261225)
    R_in = 64
    n_tr = 40
    for chir in ["same", "alt", "triplet"]:
        res["edge_inward"][chir] = {}
        for coup in ["free", "glued"]:
            centre_sum = []
            centre_parity = []
            flip_reaches_centre = 0
            flip_sector_hits = np.zeros(6, dtype=np.float64)
            inner_alt_fracs = []
            for _ in range(n_tr):
                outer = rng.integers(0, 2, size=6 * (R_in + 1), dtype=np.uint8)
                rings = run_edge_inward(R_in, chir, coup, outer)
                c6 = rings[-1]  # 6 centre apex bits
                centre_sum.append(int(c6.sum()))
                centre_parity.append(int(c6.sum() % 2))
                # Alternating fraction at ring t = R_in - 8 (width 9 per sector)
                r_mid = rings[R_in - 8]
                inner_alt_fracs.append(float(np.mean(r_mid != np.roll(r_mid, -1))))
                # Flip 1 outer bit at midpoint of Sector 0
                outer_p = outer.copy()
                outer_p[(R_in + 1) // 2] ^= 1
                rings_p = run_edge_inward(R_in, chir, coup, outer_p)
                cdiff = rings[-1] ^ rings_p[-1]
                if cdiff.any():
                    flip_reaches_centre += 1
                flip_sector_hits += cdiff
            res["edge_inward"][chir][coup] = {
                "n_trials": n_tr,
                "centre_density": round(float(np.mean(centre_sum)) / 6.0, 4),
                "centre_odd_parity_frac": round(float(np.mean(centre_parity)), 4),
                "inner_alt_stripe_frac": round(float(np.mean(inner_alt_fracs)), 4),
                "outer_flip_reaches_centre_prob": round(flip_reaches_centre / n_tr, 4),
                "centre_sector_flip_probs": [round(x, 3) for x in (flip_sector_hits / n_tr).tolist()],
            }
            d = res["edge_inward"][chir][coup]
            print(f"{chir:7s} {coup:6s} | c_rho={d['centre_density']:.4f} inner_alt={d['inner_alt_stripe_frac']:.4f} flip->centre={d['outer_flip_reaches_centre_prob']:.3f} sec_hits={d['centre_sector_flip_probs']}")

    out_path = os.path.join(OUT_DIR, "exp2_apex_and_edge_hex.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
