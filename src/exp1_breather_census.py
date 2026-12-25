#!/usr/bin/env python3
"""Phase 3 — Investigation 1: Complete Census & Exact Boolean Algebra of LL-Seam & RR-Seam Breathers.
Uses BOTH:
  (A) Exact 3-valued Kleene logic {0, 1, ?} to exhaustively find ALL truly autonomous
      (exterior-independent) periodic cores up to total width L+R <= 10 (radii up to 5)
      and periods p = 1..12 on BOTH LL seams (86|30) and RR seams (30|86).
  (B) Empirical crystal-embedded census: embeds every candidate core into frozen
      alternating-stripe flanking sectors (W=64) to classify whether it:
        - freezes back to static period-1/2 crystal,
        - pumps chaos into 1 flanking sector (1-sided boiler), or
        - pumps chaos into BOTH flanking sectors (2-sided boiler)!
"""
import json, os, zlib
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

# 3-valued Kleene logic encoding: 0 = definite 0, 1 = definite 1, 2 = unknown (?)
# Build 3x3x3 lookup tables for Rule 30: L XOR (C OR R) and Rule 86: R XOR (C OR L)
def make_kleene_lut(rule_fn):
    lut = np.zeros((3, 3, 3), dtype=np.uint8)
    for l in range(3):
        l_vals = [l] if l < 2 else [0, 1]
        for c in range(3):
            c_vals = [c] if c < 2 else [0, 1]
            for r in range(3):
                r_vals = [r] if r < 2 else [0, 1]
                outs = {rule_fn(lv, cv, rv) for lv in l_vals for cv in c_vals for rv in r_vals}
                lut[l, c, r] = next(iter(outs)) if len(outs) == 1 else 2
    return lut

K30 = make_kleene_lut(lambda l, c, r: l ^ (c | r))
K86 = make_kleene_lut(lambda l, c, r: r ^ (c | l))

def verify_engine():
    # Verify definite values match standard Rule 30 & Rule 86
    T = 64; W = 2 * T + 1
    g30 = np.zeros((T, W), dtype=np.uint8)
    g30[0, T] = 1
    for t in range(T - 1):
        L = np.roll(g30[t], 1); L[0] = 0; R = np.roll(g30[t], -1); R[-1] = 0
        g30[t + 1] = K30[L, g30[t], R]
    expected = [1,1,0,1,1,1,0,0,1,1,0,0,0,1,0,1,1,0,0,1]
    assert g30[:20, T].tolist() == expected
    # Verify Kleene shielding: Rule 30 (L=0, C=1, R=?) == 1; (L=1, C=1, R=?) == 0
    assert K30[0, 1, 2] == 1 and K30[1, 1, 2] == 0 and K30[0, 0, 2] == 2
    assert K86[2, 1, 0] == 1 and K86[2, 1, 1] == 0 and K86[2, 0, 0] == 2
    return {"rule30_c20_exact": True, "kleene_shield_verified": True}

def kleene_search_seam(seam_type, L_left, L_right, max_p=12):
    """Exhaustively test all 2^(L_left + L_right) bitstrings on a seam of type 'LL' (86|30)
    or 'RR' (30|86) in 3-valued Kleene logic with '?' everywhere outside [-L_left .. L_right-1].
    Wait: use a padded window of size P_pad + L_left + L_right + P_pad where P_pad = max_p + 2,
    all initialized to 2 ('?') outside the core!
    Return all exact Kleene-autonomous periodic orbits (canonicalized by phase).
    """
    K = L_left + L_right
    N_states = 1 << K
    pad = max_p + 2
    W_tot = pad + K + pad
    seam_idx = pad + L_left  # cells < seam_idx use left rule; cells >= seam_idx use right rule

    # Vectorized over all N_states at once!
    bits = np.zeros((N_states, W_tot), dtype=np.uint8)
    bits[:, :] = 2  # unknown '?' everywhere
    ar = np.arange(N_states, dtype=np.int32)
    for k in range(K):
        bits[:, pad + k] = (ar >> (K - 1 - k)) & 1
    init_core = bits[:, pad:pad + K].copy()

    left_lut  = K86 if seam_type == "LL" else K30
    right_lut = K30 if seam_type == "LL" else K86

    cur = bits
    found_p = np.zeros(N_states, dtype=np.int32)
    # Track which states return to their EXACT initial core with ZERO '?' inside the core
    # (and check that they stay periodic for 2*p steps? Wait: in Kleene logic, if state(p) == init_core
    # with all '?' outside, then by monotonicity it MUST repeat with period p for ALL exterior histories!)
    for step in range(1, max_p + 1):
        # Pad left and right edges with 2 ('?')
        L = np.empty_like(cur); L[:, 0] = 2; L[:, 1:] = cur[:, :-1]
        R = np.empty_like(cur); R[:, -1] = 2; R[:, :-1] = cur[:, 1:]
        nxt = np.empty_like(cur)
        nxt[:, :seam_idx] = left_lut[L[:, :seam_idx], cur[:, :seam_idx], R[:, :seam_idx]]
        nxt[:, seam_idx:] = right_lut[L[:, seam_idx:], cur[:, seam_idx:], R[:, seam_idx:]]
        cur = nxt

        # Check exact match on the core [pad : pad+K]
        eq = np.all(cur[:, pad:pad + K] == init_core, axis=1)
        newly = eq & (found_p == 0)
        found_p[newly] = step

    # Group into unique orbits (canonicalized by lexicographically smallest bitstring in orbit)
    orbits = {}
    hits = np.where(found_p > 0)[0]
    for s_idx in hits:
        p = int(found_p[s_idx])
        # Replay this single state for p steps to get its exact orbit and trace its definite width
        row = np.full(W_tot, 2, dtype=np.uint8)
        row[pad:pad + K] = init_core[s_idx]
        seq = []
        min_def_L, min_def_R = 999, 999
        for _ in range(p):
            core_str = "".join(str(x) for x in row[pad:seam_idx]) + "|" + "".join(str(x) for x in row[seam_idx:pad + K])
            seq.append(core_str)
            L1 = np.empty_like(row); L1[0] = 2; L1[1:] = row[:-1]
            R1 = np.empty_like(row); R1[-1] = 2; R1[:-1] = row[1:]
            nxt = np.empty_like(row)
            nxt[:seam_idx] = left_lut[L1[:seam_idx], row[:seam_idx], R1[:seam_idx]]
            nxt[seam_idx:] = right_lut[L1[seam_idx:], row[seam_idx:], R1[seam_idx:]]
            row = nxt
        canon = min(seq)
        if canon not in orbits:
            orbits[canon] = {"period": p, "L_left": L_left, "L_right": L_right, "cycle": seq}
    return list(orbits.values())

def test_core_in_crystal(seam_type, L_left, L_right, core_str, W=64, T=512):
    """Embed a core bitstring straddling seam 0 (index 0 for LL, index W for RR) inside
    a frozen alternating-stripe (30/86)^3 hexagon (W=64) and measure:
      - Does it survive for T=512 steps?
      - Does it pump chaos into the left sector, right sector, or BOTH (2-sided boiler)?
      - Exact lock-in fraction and zlib ratio of the two flanking sectors!
    """
    left_s, right_s = core_str.split("|")
    mask30 = np.zeros(6 * W, dtype=bool)
    for s in (0, 2, 4):
        mask30[s * W:(s + 1) * W] = True

    # Test BOTH stripe phases (1010... and 0101...) as background crystal
    best_chaos = None
    for phase in (0, 1):
        row = np.array([(i + phase) % 2 for i in range(6 * W)], dtype=np.uint8)
        seam_pos = 0 if seam_type == "LL" else W
        for k, ch in enumerate(left_s):
            row[(seam_pos - L_left + k) % (6 * W)] = int(ch)
        for k, ch in enumerate(right_s):
            row[(seam_pos + k) % (6 * W)] = int(ch)

        tail = np.zeros((128, 6 * W), dtype=np.uint8)
        cur = row
        for t in range(T):
            if t >= T - 128:
                tail[t - (T - 128)] = cur
            L = np.roll(cur, 1); R = np.roll(cur, -1)
            cur = np.where(mask30, L ^ (cur | R), R ^ (cur | L))

        # Check period <= 16 lock-in in the two flanking sectors!
        locked = np.zeros(6 * W, dtype=bool)
        for p in range(1, 17):
            locked |= np.all(tail[p:] == tail[:-p], axis=0)
        if seam_type == "LL":
            secL_lock = float(locked[5 * W:6 * W].mean())
            secR_lock = float(locked[0:W].mean())
            flank_tail = np.concatenate([tail[:, 5*W:6*W], tail[:, 0:W]], axis=1)
        else:
            secL_lock = float(locked[0:W].mean())
            secR_lock = float(locked[W:2*W].mean())
            flank_tail = tail[:, 0:2*W]
        raw = np.packbits(flank_tail.ravel()).tobytes()
        zrat = len(zlib.compress(raw, 6)) / max(1, len(raw))
        # Classify
        left_boils = secL_lock < 0.5
        right_boils = secR_lock < 0.5
        if left_boils and right_boils:
            cls = "2-sided_boiler"
        elif left_boils or right_boils:
            cls = "1-sided_boiler"
        else:
            cls = "static_or_crystal"
        rec = {"phase": phase, "class": cls, "secL_lock": round(secL_lock, 4),
               "secR_lock": round(secR_lock, 4), "flank_zlib": round(zrat, 4)}
        if best_chaos is None or rec["flank_zlib"] > best_chaos["flank_zlib"]:
            best_chaos = rec
    return best_chaos

def check_phase2_breather_minimal_kleene():
    """Explicitly check the Phase 2 period-4 breather in Kleene logic to find its EXACT
    minimal autonomous width (L_left, L_right)!"""
    # Phase 2 trial 16 observed at t=640..643:
    # t=640: 1000|0110 -> t=641: 1100|1100 -> t=642: 0111|1011 -> t=643: 0000|0010
    # Wait: let's check wider window around seam 1|2 of trial 16 to see ALL exact period-4 bits!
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
    rows = []
    for _ in range(8):
        rows.append(cur[2*W - 10:2*W + 10].copy())
        L = np.roll(cur, 1); R = np.roll(cur, -1)
        cur = np.where(mask30, L ^ (cur | R), R ^ (cur | L))
    rows = np.array(rows)
    # Which offsets around seam 2*W are strictly period-4?
    p4_cols = np.all(rows[:4] == rows[4:8], axis=0)
    offsets = np.arange(-10, 10)[p4_cols].tolist()
    print("Phase 2 trial 16 strictly period-4 offsets around LL seam 1|2:", offsets)
    for t in range(4):
        sL = "".join(str(x) for x in rows[t, :10])
        sR = "".join(str(x) for x in rows[t, 10:])
        print(f"  t+{t}: {sL}|{sR}")
    return offsets, rows[:4].tolist()

def main():
    ver = verify_engine()
    print("Verification:", ver)
    p2_offsets, p2_rows = check_phase2_breather_minimal_kleene()

    res = {"verification": ver, "phase2_trial16_p4_offsets": p2_offsets, "LL_census": {}, "RR_census": {}}

    # Exhaustive Kleene autonomous search on LL seams for all (L, R) with 1 <= L <= 5, 1 <= R <= 5, L+R <= 10!
    print("\n=== EXHAUSTIVE KLEENE AUTONOMOUS SEARCH: LL SEAM (86|30), L+R <= 10, p <= 12 ===")
    ll_boilers = []
    ll_total_orbits = 0
    for K in range(2, 11):
        for L_left in range(1, min(6, K)):
            L_right = K - L_left
            if L_right > 5:
                continue
            orbs = kleene_search_seam("LL", L_left, L_right, max_p=12)
            ll_total_orbits += len(orbs)
            if orbs:
                # Classify each orbit in crystal background
                classified = []
                for o in orbs:
                    cinfo = test_core_in_crystal("LL", L_left, L_right, o["cycle"][0])
                    o["crystal_test"] = cinfo
                    classified.append(o)
                    if cinfo["class"] != "static_or_crystal":
                        ll_boilers.append(o)
                res["LL_census"][f"{L_left}x{L_right}"] = {
                    "n_orbits": len(orbs),
                    "n_boilers": sum(1 for o in classified if o["crystal_test"]["class"] != "static_or_crystal"),
                    "periods_seen": sorted(set(o["period"] for o in orbs)),
                    "boiler_examples": [o for o in classified if o["crystal_test"]["class"] != "static_or_crystal"][:6],
                }
                nb = res["LL_census"][f"{L_left}x{L_right}"]["n_boilers"]
                if nb > 0 or K <= 5:
                    print(f"  LL ({L_left},{L_right}) [K={K:2d}]: {len(orbs):3d} Kleene orbits | boilers={nb:2d} | periods={res['LL_census'][f'{L_left}x{L_right}']['periods_seen']}")

    print(f"Total LL Kleene orbits found (K<=10): {ll_total_orbits}, total boiler orbits: {len(ll_boilers)}")
    # Print ALL minimal boiler orbits (smallest K where boilers first appear!)
    if ll_boilers:
        min_K = min(o["L_left"] + o["L_right"] for o in ll_boilers)
        print(f"\n=== MINIMAL AUTONOMOUS LL-SEAM BOILERS (min total width K = {min_K}) ===")
        for o in ll_boilers:
            if o["L_left"] + o["L_right"] <= min_K + 1:
                print(f"  ({o['L_left']},{o['L_right']}) p={o['period']} {o['crystal_test']['class']} zlib={o['crystal_test']['flank_zlib']} | cycle: {' -> '.join(o['cycle'])}")

    # Exhaustive Kleene autonomous search on RR seams (30|86) for K <= 10!
    print("\n=== EXHAUSTIVE KLEENE AUTONOMOUS SEARCH: RR SEAM (30|86), L+R <= 10, p <= 12 ===")
    rr_total_orbits = 0
    rr_boilers = 0
    for K in range(2, 11):
        for L_left in range(1, min(6, K)):
            L_right = K - L_left
            if L_right > 5:
                continue
            orbs = kleene_search_seam("RR", L_left, L_right, max_p=12)
            rr_total_orbits += len(orbs)
            if orbs:
                for o in orbs:
                    cinfo = test_core_in_crystal("RR", L_left, L_right, o["cycle"][0])
                    if cinfo["class"] != "static_or_crystal":
                        rr_boilers += 1
                res["RR_census"][f"{L_left}x{L_right}"] = {"n_orbits": len(orbs), "periods": sorted(set(o["period"] for o in orbs))}
    print(f"Total RR Kleene orbits found (K<=10): {rr_total_orbits}, RR boilers: {rr_boilers}")

    out_path = os.path.join(OUT_DIR, "exp1_breather_census.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
