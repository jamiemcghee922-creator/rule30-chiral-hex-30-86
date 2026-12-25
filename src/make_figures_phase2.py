#!/usr/bin/env python3
"""Generate 3 compact, publication-grade PNG figures (total size < 1.5 MB) for Phase 2."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(IMG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "figure.dpi": 130,
})

def make_fig1():
    with open(os.path.join(DATA_DIR, "exp1_valve_threshold.json")) as f:
        d = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8))
    fig.suptitle("Fig. 2: Chaos-Cage Valve Control — Independent 1/3-Hex Valves & Smooth Pinhole Melting Crossover", fontweight="bold", y=1.02)

    # Panel A: Disable 0, 1, 2, 3 LL firewalls
    ax = axes[0]
    t1a = d["test_1a_disable_k_of_3"]
    ks = [0, 1, 2, 3]
    or_lk = [t1a["0_disabled_glued"]["lock_mean"], t1a["1_LL_or"]["lock_mean"],
             t1a["2_LL_or"]["lock_mean"], t1a["3_LL_or"]["lock_mean"]]
    or_sd = [t1a["0_disabled_glued"]["lock_std"], t1a["1_LL_or"]["lock_std"],
             t1a["2_LL_or"]["lock_std"], t1a["3_LL_or"]["lock_std"]]
    p1_lk = [t1a["0_disabled_glued"]["lock_mean"], t1a["1_LL_pin1"]["lock_mean"],
             t1a["2_LL_pin1"]["lock_mean"], t1a["3_LL_pin1"]["lock_mean"]]
    ax.errorbar(ks, or_lk, yerr=or_sd, fmt="o-", color="#d62728", lw=2, capsize=3, label="OR-valve on k LL seams")
    ax.plot(ks, p1_lk, "s--", color="#1f77b4", lw=2, label="Pin-1 on k LL seams (reinforces)")
    ax.plot(ks, [1 - k/3 for k in ks], ":", color="#666666", lw=1.2, label="Exact 1 − k/3 step")
    ax.set_xticks(ks); ax.set_xticklabels(["0/3", "1/3", "2/3", "3/3"])
    ax.set_ylim(-0.02, 1.10); ax.set_xlabel("LL firewalls modified (W=64, n=40)")
    ax.set_ylabel("Periodic lock-in fraction")
    ax.set_title("A. 3 Independent Sector-Pair Valves")
    ax.legend(loc="lower left"); ax.grid(alpha=0.3)

    # Panel B: Random pinhole sweep (log x)
    ax = axes[1]
    rp = d["test_1b_random_pinholes"]
    ps = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
    fl_lk = [rp["flip_ll_prob"][str(p)]["lock_mean"] for p in ps]
    or_lk2 = [rp["or_ll_prob"][str(p)]["lock_mean"] for p in ps]
    fl_zl = [rp["flip_ll_prob"][str(p)]["zlib_mean"] for p in ps]
    ax.semilogx(ps, fl_lk, "o-", color="#1f77b4", lw=2, ms=4, label="Flip pinhole: lock-in")
    ax.semilogx(ps, or_lk2, "x--", color="#2ca02c", lw=1.6, ms=5, label="OR pinhole: lock-in")
    ax.semilogx(ps, fl_zl, "s:", color="#ff7f0e", lw=1.8, ms=4, label="Flip pinhole: zlib ratio")
    ax.axvline(1/64, color="#888888", ls="-.", lw=1.1, label="p = 1/W (1/64)")
    ax.set_ylim(-0.04, 1.08); ax.set_xlabel("Pinhole probability p per step per LL seam")
    ax.set_ylabel("Lock-in / zlib ratio")
    ax.set_title("B. Smooth Melting Crossover (n=30)")
    ax.legend(loc="center right", fontsize=7.2); ax.grid(alpha=0.3, which="both")

    # Panel C: Periodic 1-every-k injection
    ax = axes[2]
    pp = d["test_1b_periodic_pinholes"]["flip_ll_periodic"]
    k_list = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64]
    rates = [1.0 / k for k in k_list]
    lk_p = [pp[str(k)]["lock_mean"] for k in k_list]
    zl_p = [pp[str(k)]["zlib_mean"] for k in k_list]
    ax.plot(k_list, lk_p, "o-", color="#1f77b4", lw=2, ms=4, label="Periodic lock-in")
    ax.plot(k_list, zl_p, "s--", color="#ff7f0e", lw=1.8, ms=4, label="zlib ratio")
    ax.set_ylim(-0.04, 1.08); ax.set_xlabel("Injection period k (1 flip every k steps)")
    ax.set_ylabel("Lock-in / zlib ratio")
    ax.set_title("C. Periodic 1-Every-k LL Injections")
    ax.legend(loc="center right"); ax.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(IMG_DIR, "fig2_valve_melting_threshold.png")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out

def make_fig2():
    with open(os.path.join(DATA_DIR, "exp2_2d_torus_lattice.json")) as f:
        d = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    fig.suptitle("Fig. 3: 2D 6×6 Periodic Hexagonal Torus (36 Hexagons, 72 Y-Junctions) — Zero Percolation & Furnace Caging", fontweight="bold", y=1.02)

    # Panel A: Percolation sweep
    ax = axes[0]
    p_grid = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    s_hit = [d["test_2a_percolation"]["same"]["y_corner_xor"][str(p)]["hexes_hit_frac"] for p in p_grid]
    a_hit = [d["test_2a_percolation"]["alt"]["y_corner_xor"][str(p)]["hexes_hit_frac"] for p in p_grid]
    a_lk  = [d["test_2a_percolation"]["alt"]["y_corner_xor"][str(p)]["lock_mean"] for p in p_grid]
    ax.plot(p_grid, s_hit, "o-", color="#d62728", lw=2.2, label="Same (30⁶): frac. hexes hit (p_c = 0)")
    ax.plot(p_grid, a_hit, "s-", color="#1f77b4", lw=2.2, label="Alt (30/86)³: frac. hexes hit (no perc.)")
    ax.plot(p_grid, a_lk,  "^--", color="#2ca02c", lw=1.8, label="Alt (30/86)³: global lock-in")
    ax.set_ylim(-0.04, 1.08); ax.set_xlabel("120° Y-junction XOR coupling probability p_couple")
    ax.set_ylabel("Fraction of 36 hexagons / lock-in")
    ax.set_title("A. Torus Damage Percolation (W=24, n=12)")
    ax.legend(loc="center right"); ax.grid(alpha=0.3)

    # Panel B: Furnace Defect Caging by distance d = 0..4
    ax = axes[1]
    ds = [0, 1, 2, 3, 4]
    def get_curve(dname, inter):
        return [d["test_2b_defect_caging"][dname][inter]["lock_by_distance"][f"d{x}"] for x in ds]
    ax.plot(ds, get_curve("furnace_30_6", "y_corner_xor"), "o-", color="#d62728", lw=2.2, label="30⁶ furnace + Y-XOR (caged!)")
    ax.plot(ds, get_curve("valve_3_LL_or", "y_corner_xor"), "s--", color="#ff7f0e", lw=1.8, label="3-LL OR-valve + Y-XOR (caged!)")
    ax.plot(ds, get_curve("furnace_30_6", "y_corner_maj"), "^-", color="#1f77b4", lw=2.0, label="30⁶ furnace + Y-Maj (quenched!)")
    ax.axhline(2.0 / 3.0, color="#666666", ls=":", lw=1.3, label="Exact 2/3 halo prediction (1 LL seam)")
    ax.set_xticks(ds); ax.set_xticklabels(["d=0\n(furnace)", "d=1\n(6 hex)", "d=2\n(12 hex)", "d=3\n(15 hex)", "d=4\n(2 hex)"])
    ax.set_ylim(-0.05, 1.08); ax.set_xlabel("Torus graph distance from chaotic furnace")
    ax.set_ylabel("Periodic lock-in fraction")
    ax.set_title("B. Chaotic Furnace Defect Caging (n=15)")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(IMG_DIR, "fig3_2d_torus_and_furnace_caging.png")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out

def make_fig3():
    with open(os.path.join(DATA_DIR, "exp3_asymptotic_scaling.json")) as f:
        d = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8))
    fig.suptitle("Fig. 4: Asymptotic Freeze-Time Scaling (W=16..256), Wedge Velocity, & Permanent Period-4 LL Breather", fontweight="bold", y=1.02)

    # Panel A: t_freeze / W vs W
    ax = axes[0]
    Ws = [16, 32, 64, 128, 256]
    t3a = d["test_3a_scaling"]
    meds = [t3a[str(w)]["ratio_median"] for w in Ws]
    p10s = [t3a[str(w)]["ratio_p10"] for w in Ws]
    p90s = [t3a[str(w)]["ratio_p90"] for w in Ws]
    yerr = [np.array(meds) - np.array(p10s), np.array(p90s) - np.array(meds)]
    ax.errorbar(Ws, meds, yerr=yerr, fmt="o-", color="#1f77b4", lw=2, capsize=4, label="Median t_freeze / W [p10, p90]")
    inv_v = d["test_3b_wedge_speed"]["predicted_t_over_W_from_1_over_v"]
    ax.axhline(inv_v, color="#d62728", ls="--", lw=1.6, label=f"1 / v_wedge = {inv_v:.2f} W")
    ax.set_xscale("log", base=2); ax.set_xticks(Ws); ax.set_xticklabels([str(w) for w in Ws])
    ax.set_ylim(2.0, 6.3); ax.set_xlabel("Sector width W")
    ax.set_ylabel("Freeze time / W")
    ax.set_title("A. Asymptotic Scaling -> 2.82 W")
    ax.legend(loc="upper right"); ax.grid(alpha=0.3)

    # Panel B: Mean wedge front curve at W=256
    ax = axes[1]
    curve = d["test_3b_wedge_speed"]["mean_front_every_8_steps"]
    ts = np.arange(len(curve)) * 8
    v = d["test_3b_wedge_speed"]["v_wedge_mean"]
    ax.plot(ts, curve, color="#1f77b4", lw=2.2, label="Measured ⟨x_front(t)⟩ (n=40)")
    t_lin = np.linspace(0, 680, 50)
    ax.plot(t_lin, np.minimum(256, v * np.maximum(0, t_lin - 3.3)), "--", color="#d62728", lw=1.6,
            label=f"Linear v = {v:.4f} cells/step")
    ax.axhline(256, color="#666666", ls=":", lw=1.1, label="RR seam (x = W = 256)")
    ax.set_xlim(0, 820); ax.set_ylim(0, 275)
    ax.set_xlabel("Time step t")
    ax.set_ylabel("Stripe wedge depth x_front (cells)")
    ax.set_title("B. LL -> RR Stripe Wedge Velocity")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)

    # Panel C: Space-time snapshot of the permanent period-4 LL-seam breather (W=64, trial 16)
    ax = axes[2]
    rng = np.random.default_rng(20261225)
    for W_tmp, B_tmp in [(16, 60), (32, 60), (64, 60)]:
        init_tmp = rng.integers(0, 2, size=(B_tmp, 6 * W_tmp), dtype=np.uint8)
    cur = init_tmp[16].copy()
    W = 64
    mask30 = np.zeros(6 * W, dtype=bool)
    for s in (0, 2, 4): mask30[s*W:(s+1)*W] = True
    for _ in range(520):
        L = np.roll(cur, 1); R = np.roll(cur, -1)
        cur = np.where(mask30, L ^ (cur | R), R ^ (cur | L))
    snap = np.zeros((160, 6 * W), dtype=np.uint8)
    for t in range(160):
        snap[t] = cur
        L = np.roll(cur, 1); R = np.roll(cur, -1)
        cur = np.where(mask30, L ^ (cur | R), R ^ (cur | L))
    ax.imshow(snap, cmap="binary", aspect="auto", interpolation="nearest")
    ax.axvline(2 * W - 0.5, color="#d62728", lw=1.5, ls="--", label="Period-4 breather (LL 1|2)")
    ax.axvline(W - 0.5, color="#1f77b4", lw=1.1, ls=":")
    ax.axvline(3 * W - 0.5, color="#1f77b4", lw=1.1, ls=":")
    ax.set_xlabel("Ring index (S1 & S2 boiling; S0,S3,S4,S5 crystal)")
    ax.set_ylabel("Δt (t = 520..680)")
    ax.set_title("C. Permanent Period-4 LL Breather")
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.88)

    plt.tight_layout()
    out = os.path.join(IMG_DIR, "fig4_asymptotic_scaling_and_breather.png")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out

if __name__ == "__main__":
    ps = [make_fig1(), make_fig2(), make_fig3()]
    tot = 0
    for p in ps:
        sz = os.path.getsize(p)
        tot += sz
        print(f"{p}: {sz/1024:.1f} KB")
    print(f"Total PNG size: {tot/1024:.1f} KB ({tot/1048576:.3f} MB)")
