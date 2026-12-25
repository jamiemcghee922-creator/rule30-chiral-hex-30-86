#!/usr/bin/env python3
"""Check the numbers quoted in PAPER.md against data/, plus short exact checks."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data")
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

checks = 0
failures = []


def ok(cond, msg):
    global checks
    checks += 1
    if not cond:
        failures.append(msg)
        print("[FAIL]", msg)
    else:
        print("[OK]", msg)


def load(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


def close(a, b, tol=5e-5):
    return abs(float(a) - float(b)) <= tol


def main():
    e1 = load("exp1_single_hex_ring.json")
    rnd = e1["random_ensemble"]
    ok(close(rnd["same"]["glued"]["lock_frac_mean"], 0.0), "same glued lock-in 0.0000")
    ok(close(rnd["same"]["glued"]["zlib_mean"], 1.0009), "same glued zlib 1.0009")
    ok(close(rnd["alt"]["glued"]["lock_frac_mean"], 0.9914), "alt glued lock-in 0.9914")
    ok(close(rnd["alt"]["glued"]["zlib_mean"], 0.0180), "alt glued zlib 0.0180")
    ok(close(rnd["alt"]["or_seam"]["lock_frac_mean"], 0.0593), "alt OR-seam lock-in 0.0593")
    ok(close(rnd["alt"]["or_seam"]["zlib_mean"], 0.9836), "alt OR-seam zlib 0.9836")
    ok(close(rnd["alt"]["xor_seam"]["lock_frac_mean"], 1.0), "alt XOR-seam lock-in 1.0000")

    dmg = e1["damage"]
    leaks = []
    for pos in ("left_near", "centre", "right_near"):
        rec = dmg["alt"]["glued"]["random"][pos]
        leaks.append((rec["n_trials"], rec["leak_left_seam_5_0"]))
    ok(all(n == 25 and leak == 0.0 for n, leak in leaks), "0/75 flips cross the alternating LL seam")
    ok(close(dmg["same"]["glued"]["random"]["centre"]["vL_mean"], -0.18666666666666665), "same vL = -0.187")
    ok(close(dmg["alt"]["glued"]["random"]["centre"]["vL_mean"], 0.312), "alt vL = +0.312")
    ok(close(dmg["alt"]["glued"]["random"]["centre"]["vR_mean"], 1.0), "alt vR = +1.000")

    fr = load("diag_freeze_width_scaling.json")["by_W"]
    ok(fr["32"]["full_ring_period_2_or_4"] == 13 and fr["32"]["median_freeze_time"] == 101, "W=32 freeze 13/15, median 101")
    ok(fr["64"]["full_ring_period_2_or_4"] == 14 and fr["64"]["median_freeze_time"] == 196, "W=64 freeze 14/15, median 196")
    ok(fr["128"]["full_ring_period_2_or_4"] == 15 and fr["128"]["median_freeze_time"] == 366, "W=128 freeze 15/15, median 366")

    e3 = load("exp3_multi_hex_flower.json")
    eq = e3["exp2b"]["checkerboard_101010"]["eq_ring"]
    ok(close(eq["alt"]["outer_alt_stripe_frac"], 0.5375), "expanding 6t ring alt stripe 0.5375")
    ok(close(eq["same"]["outer_alt_stripe_frac"], 0.5), "expanding 6t ring same stripe 0.5000")

    e4 = load("exp4_symmetry_and_frustration.json")
    t4 = e4["T4_topological_frustration"]
    ok(close(t4["6arm_30_86_even"]["lock_frac_mean"], 0.9891), "6-arm lock-in 0.9891")
    ok(close(t4["4arm_30_86_30_86_even"]["lock_frac_mean"], 0.9825), "4-arm lock-in 0.9825")
    ok(close(t4["3arm_30_86_30_frustrated"]["lock_frac_mean"], 0.8575), "frustrated 30-86-30 lock-in 0.8575")
    ok(close(t4["3arm_30_86_54"]["lock_frac_mean"], 0.0), "30-86-54 lock-in 0.0000")
    ok(close(t4["3arm_30_30_30"]["lock_frac_mean"], 0.0), "30-30-30 lock-in 0.0000")
    t1 = e4["T1_symmetry_breaking"]
    ok(close(t1["t256_frozen_stripe"]["other_pairs_broken_frac"], 0.15), "frozen-stripe quarantine 85%")
    ok(close(t1["t0_random_transient"]["other_pairs_broken_frac"], 0.35), "transient quarantine 65%")
    ok(close(t1["t256_frozen_stripe"]["self_healed_to_zero_frac"], 0.0), "single flip never self-heals")

    v = load("exp1_valve_threshold.json")["test_1a_disable_k_of_3"]
    ok(close(v["0_disabled_glued"]["lock_mean"], 0.9863), "valve k=0 lock 0.9863")
    ok(close(v["1_LL_or"]["lock_mean"], 0.6899), "valve k=1 lock 0.6899")
    ok(close(v["2_LL_or"]["lock_mean"], 0.3834), "valve k=2 lock 0.3834")
    ok(close(v["3_LL_or"]["lock_mean"], 0.1205), "valve k=3 lock 0.1205")
    ok(close(v["3_LL_pin1"]["lock_mean"], 1.0), "pin-1 lock 1.0000")
    pin = load("exp1_valve_threshold.json")["test_1b_random_pinholes"]["flip_ll_prob"]
    for p, val in (("0.0", 0.9909), ("0.002", 0.5820), ("0.005", 0.2037), ("0.01", 0.0543), ("0.02", 0.0020), ("0.03", 0.0)):
        ok(close(pin[p]["lock_mean"], val), f"pinhole p={p} lock {val}")
    imp = load("exp1_valve_threshold.json")["test_1c_impulse"]
    ok(close(imp["LL_seam_0"]["mean_max_hamming_width"], 92.25), "LL impulse width 92.25")
    ok(close(imp["LL_seam_0"]["median_lifetime_if_healed"], 176.0), "LL impulse heal median 176")
    ok(close(imp["LL_seam_0"]["self_healed_frac"], 0.025), "LL impulse identical-phase return 2.5%")
    ok(close(imp["RR_seam_1"]["mean_max_hamming_width"], 3.0), "RR impulse width 3.00")
    ok(close(imp["RR_seam_1"]["self_healed_frac"], 0.475), "RR impulse heal 47.5%")

    lat = load("exp2_2d_torus_lattice.json")
    ok(lat["L"] == 6 and lat["H"] == 36, "torus is 6x6 = 36 hexagons")
    same = lat["test_2a_percolation"]["same"]["y_corner_xor"]
    alt = lat["test_2a_percolation"]["alt"]["y_corner_xor"]
    ok(close(same["0.02"]["hexes_hit_frac"], 0.3125), "same p=0.02 hits 31.25%")
    ok(close(same["1.0"]["lock_mean"], 0.0), "same p=1 lock-in 0")
    ok(close(same["1.0"]["hexes_hit_mean"], 34.42), "same p=1 hexes hit 34.42")
    ok(close(alt["1.0"]["lock_mean"], 0.9343), "alt p=1 lock-in 0.9343")
    ok(close(alt["1.0"]["hexes_hit_mean"], 1.83), "alt p=1 hexes hit 1.83")
    cage = lat["test_2b_defect_caging"]["furnace_30_6"]
    by = cage["y_corner_xor"]["lock_by_distance"]
    ok(close(by["d0"], 0.0) and close(by["d1"], 0.6569), "furnace d0=0, d1=0.6569")
    ok(close(by["d2"], 0.9907) and close(by["d3"], 0.9979) and close(by["d4"], 0.9998), "furnace d>=2 stays >= 0.9907")
    ok(all(close(x, 1.0) for x in cage["y_corner_maj"]["lock_by_distance"].values()), "majority quenches furnace to 1")

    sc = load("exp3_asymptotic_scaling.json")
    ok(close(sc["test_3a_scaling"]["256"]["ratio_median"], 2.8203), "W=256 median freeze ratio 2.8203")
    ok(close(sc["test_3b_wedge_speed"]["v_wedge_mean"], 0.3802), "wedge speed 0.3802")
    ok(close(sc["test_3b_wedge_speed"]["v_wedge_std"], 0.0327), "wedge speed std 0.0327")
    rr = sc["test_3c_adversarial_rr"]
    ok(rr["64"]["n_crushed"] == 40 and rr["128"]["n_crushed"] == 40, "40/40 RR pockets crushed at W=64 and W=128")

    kc = load("exp1_breather_census.json")
    ll_orbits = sum(v["n_orbits"] for v in kc["LL_census"].values())
    ll_boil = sum(v["n_boilers"] for v in kc["LL_census"].values())
    ok(ll_orbits == 12 and ll_boil == 0, "12 LL Kleene orbits for K<=10, 0 boilers")
    ok(kc["RR_census"] == {}, "0 RR Kleene orbits for K<=10")
    cc = load("exp1_crystal_census.json")
    ok(cc["LL_boilers_of_1024"] == 8, "8/1024 crystal LL boilers")
    ok(cc["RR_boilers_of_1024"] == 0, "0/1024 crystal RR boilers")
    ok(all(s["period"] == 4 for s in cc["LL_species"]), "all crystal LL boilers are period 4")
    ok(sum(s["count_in_1024"] for s in cc["LL_species"]) == 8, "crystal species counts sum to 8")

    ctl = load("exp2_breather_control_and_torus.json")
    al = ctl["test_2a_kill_switch"]["A_L"]
    ss = ctl["test_2a_kill_switch"]["S"]
    ok(al["n_killed"] == 61 and al["total_core_tests"] == 68, "A_L kill 61/68")
    ok(ss["n_killed"] == 63 and ss["total_core_tests"] == 68, "S kill 63/68")
    ok(al["bulk_wave_kills_of_16"] == 1 and ss["bulk_wave_kills_of_16"] == 0, "bulk kills 1/16 and 0/16")
    ok(al["table_dx_to_phi0123"]["0"][2] == "S", "A_L mutation at dx=0, phase 2")
    mb = ctl["test_2b_multi_breather"]
    ok(close(mb["1_breathers"]["lock_mean"], 0.7448) and close(mb["1_breathers"]["lock_std"], 0.0), "1 breather lock 0.7448")
    ok(close(mb["2_breathers"]["lock_mean"], 0.4922) and close(mb["2_breathers"]["lock_std"], 0.0), "2 breathers lock 0.4922")
    ok(close(mb["3_breathers"]["lock_mean"], 0.2422) and close(mb["3_breathers"]["lock_std"], 0.0), "3 breathers lock 0.2422")
    ok(all(close(mb[k]["all_survived_frac"], 1.0) for k in mb), "multi-breather survival 100%")
    tor = ctl["test_2c_torus"]
    for sp in ("A_L", "S"):
        for rule in ("y_corner_xor", "y_corner_maj", "edge_mid_xor"):
            rec = tor[sp][rule]
            ok(close(rec["total_lock"], 1.0) and rec["n_hexes_with_boiling"] == 0, f"torus quench {sp} {rule}")
    ok(close(tor["S"]["none"]["total_lock"], 0.9952) and close(tor["S"]["none"]["lock_by_dist"]["d0"], 0.8264)
       and tor["S"]["none"]["n_hexes_with_boiling"] == 1, "uncoupled S: torus-wide 0.9952, host 0.8264, 1 boiling")
    ok(close(tor["A_L"]["none"]["total_lock"], 0.9979) and close(tor["A_L"]["none"]["lock_by_dist"]["d0"], 0.9236)
       and tor["A_L"]["none"]["n_hexes_with_boiling"] == 0, "uncoupled A_L: torus-wide 0.9979, host 0.9236, 0 boiling")
    ok(mb["1_breathers"]["n_phase_combos"] == 4 and mb["2_breathers"]["n_phase_combos"] == 16
       and mb["3_breathers"]["n_phase_combos"] == 16, "multi-breather phase combinations 4, 16, 16")

    nuc = load("exp3_nucleation_scaling.json")
    g = nuc["global_tests"]
    ok(g["total_breathers"] == 25 and g["total_ll_seams"] == 3600, "25/3600 wild breathers")
    ok(close(g["pooled_p_seam"], 0.00694), "pooled rate 0.00694")
    ok(g["pooled_species"] == {"S": 16, "A_L": 5, "A_R": 4, "OTHER": 0}, "wild species 16/5/4/0")
    ok(close(g["const_W_homogeneity_p"], 0.5612), "constant-in-W p=0.5612")
    ok(close(g["binom_gof_p"], 0.6734), "binomial independence p=0.6734")
    ok(g["pooled_obs_0_1_2_3"] == [1175, 25, 0, 0], "observed breather counts per hexagon")
    from math import comb
    hyper = comb(1200, 25) * (3 ** 25) / comb(3600, 25)
    ok(close(hyper, 0.8452, tol=5e-5), "exact P(0 coincidences | 25 in 3600) = 0.8452")

    paper = open(os.path.join(ROOT, "PAPER.md")).read()
    for token in ("0.9914", "0.0593", "15/15", "0.8575", "0.9863", "0.6899", "0.3834", "0.1205",
                  "92.25", "0.9343", "0.6569", "0.3802", "2.820", "8 / 1,024", "25 / 3,600",
                  "61 / 68", "63 / 68", "0.7448", "0.4922", "0.2422", "not a proof of novelty",
                  "0.8264", "0.9236", "0.9952", "0.9979", "0.8452", "1 <= L <= 5"):
        ok(token in paper, f"PAPER.md quotes {token}")

    # Theorem 1, exhaustive over the one free neighbour bit.
    for R in (0, 1):
        ok((0 ^ (1 | R)) == 1, f"Theorem 1: 0 XOR (1 OR {R}) = 1")
    # RR boundary always depends on the exterior bit.
    for C in (0, 1):
        for other in (0, 1):
            left0 = 0 ^ (C | other)
            left1 = 1 ^ (C | other)
            ok(left0 != left1, f"RR left boundary depends on exterior bit, C={C}, other={other}")

    from exp1_breather_census import K30, K86, kleene_search_seam
    rr_orbits = 0
    for K in range(2, 11):
        for L_left in range(1, min(6, K)):
            L_right = K - L_left
            if L_right > 5:
                continue
            rr_orbits += len(kleene_search_seam("RR", L_left, L_right, max_p=12))
    ok(rr_orbits == 0, "recomputed RR Kleene orbits for K<=10: 0")

    # Reconstruct the phase-2 A_L window and run Kleene dynamics.
    rng = np.random.default_rng(20261225)
    for W_tmp, B_tmp in [(16, 60), (32, 60), (64, 60)]:
        init_tmp = rng.integers(0, 2, size=(B_tmp, 6 * W_tmp), dtype=np.uint8)
    cur = init_tmp[16].copy()
    Whex = 64
    mask30 = np.zeros(6 * Whex, dtype=bool)
    for s in (0, 2, 4):
        mask30[s * Whex:(s + 1) * Whex] = True
    for _ in range(640):
        L = np.roll(cur, 1)
        R = np.roll(cur, -1)
        cur = np.where(mask30, L ^ (cur | R), R ^ (cur | L))

    def kleene_trace(L_left, L_right, steps):
        pad = 24
        width = pad + L_left + L_right + pad
        seam = pad + L_left
        row = np.full(width, 2, dtype=np.uint8)
        src = 2 * Whex
        for off in range(-L_left, L_right):
            row[seam + off] = cur[(src + off) % (6 * Whex)]
        init8 = row[seam - 5:seam + 3].copy()
        out = []
        for t in range(1, steps + 1):
            left = np.empty_like(row)
            left[0] = 2
            left[1:] = row[:-1]
            right = np.empty_like(row)
            right[-1] = 2
            right[:-1] = row[1:]
            nxt = np.empty_like(row)
            nxt[:seam] = K86[left[:seam], row[:seam], right[:seam]]
            nxt[seam:] = K30[left[seam:], row[seam:], right[seam:]]
            row = nxt
            core = row[seam - 5:seam + 3]
            q = int(np.sum(core == 2))
            same = bool(q == 0 and np.array_equal(core, init8))
            out.append((t, q, same))
        return out

    tr10 = kleene_trace(6, 4, 4)
    ok(any(q > 0 for t, q, same in tr10 if t <= 4), "K=10: unknown symbols enter the A_L core by t+4")
    tr12 = {t: (q, same) for t, q, same in kleene_trace(7, 5, 10)}
    ok(tr12[4] == (0, True) and tr12[8] == (0, True), "K=12: A_L core returns cleanly at t+4 and t+8")
    ok(tr12[10][0] > 0, "K=12: unknown symbols enter the A_L core at t+10")

    # Species cycles, simulated on the alternating ring with a crystal background is heavier;
    # check the recorded crystal cycles contain the reported species strings up to phase.
    cycles = [" -> ".join(s["cycle_4x4"]) for s in cc["LL_species"]]
    ok(any("1000|0001" in c and "0110|0110" in c for c in cycles), "species S cycle recorded")

    print()
    print(f"{checks} checks, {len(failures)} failures")
    if failures:
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
