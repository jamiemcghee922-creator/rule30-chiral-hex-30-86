#!/usr/bin/env python3
"""Generate 3 compact, high-signal PNG figures (total size < 1.5 MB) for the
Figures for alternating Rule 30 / Rule 86 hexagonal rings."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp1_single_hex_ring import run_ring, step_ring, build_rule_array

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(IMG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 130,
})

def make_fig1():
    rng = np.random.default_rng(7)
    W = 48
    T = 220
    N = 6 * W
    init = rng.integers(0, 2, size=N, dtype=np.uint8)

    g_same = run_ring(init, W, T, "same", "glued")
    g_alt  = run_ring(init, W, T, "alt",  "glued")
    g_or   = run_ring(init, W, T, "alt",  "or_seam")

    # Damage comparison: flip 1 cell at sector 0 centre at t0 = 110
    t0 = 110
    pos = W // 2
    def get_diff(g_base, chir):
        _, luts = build_rule_array(W, chir)
        gp = g_base.copy()
        row = g_base[t0].copy()
        row[pos] ^= 1
        gp[t0] = row
        for t in range(t0, T - 1):
            gp[t + 1] = step_ring(gp[t], W, luts, "glued")
        return g_base[t0:] ^ gp[t0:]

    diff_same = get_diff(g_same, "same")
    diff_alt  = get_diff(g_alt,  "alt")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    fig.suptitle("Fig. 1: Chiral Freezing Phase Transition & One-Way LL-Seam Firewalls on a 6-Sector Hexagon Ring", fontweight="bold", y=0.98)

    # Panel A: Same chirality
    ax = axes[0, 0]
    ax.imshow(g_same, cmap="binary", aspect="auto", interpolation="nearest")
    for s in range(1, 6):
        ax.axvline(s * W - 0.5, color="#888888", lw=0.8, ls="--")
    ax.set_title("A. Same Chirality (30-30-30-30-30-30, Glued) — 0% Lock-In")
    ax.set_ylabel("Time step t")
    ax.set_xlabel("Ring cell index (6 sectors × W=48)")

    # Panel B: Alternating chirality
    ax = axes[0, 1]
    ax.imshow(g_alt, cmap="binary", aspect="auto", interpolation="nearest")
    for s in range(1, 6):
        col = "#d62728" if s % 2 == 1 else "#1f77b4"  # odd seam = RR (red), even seam = LL (blue)
        ax.axvline(s * W - 0.5, color=col, lw=1.3, ls="--")
    ax.axvline(-0.5, color="#1f77b4", lw=1.8, ls="--", label="LL seam (firewall)")
    ax.axvline(W - 0.5, color="#d62728", lw=1.3, ls="--", label="RR seam (collision)")
    ax.set_title("B. Alternating Mirror Chirality (30-86-30-86-30-86, Glued) — 99.1% Lock-In")
    ax.set_ylabel("Time step t")
    ax.set_xlabel("Ring cell index (blue = LL ordered seam, red = RR chaotic seam)")
    ax.legend(loc="lower right", framealpha=0.85)

    # Panel C: Alternating + OR-seam (melts back into chaos)
    ax = axes[1, 0]
    ax.imshow(g_or, cmap="binary", aspect="auto", interpolation="nearest")
    for s in range(1, 6):
        ax.axvline(s * W - 0.5, color="#ff7f0e", lw=0.9, ls="--")
    ax.set_title("C. Alternating + OR-Seam (Melts to Chaos: 5.9% Lock-In)")
    ax.set_ylabel("Time step t")
    ax.set_xlabel("Ring cell index (OR spoke injects 1s, breaking LL firewall)")

    # Panel D: Damage spreading overlay (same in red, alt in blue)
    ax = axes[1, 1]
    rgb = np.ones((T - t0, N, 3), dtype=np.float32)
    # Same damage -> light red
    rgb[diff_same == 1] = [0.95, 0.45, 0.45]
    # Alt damage -> deep blue (overlaid)
    rgb[diff_alt == 1] = [0.10, 0.35, 0.85]
    ax.imshow(rgb, aspect="auto", interpolation="nearest")
    for s in range(1, 6):
        col = "#d62728" if s % 2 == 1 else "#1f77b4"
        ax.axvline(s * W - 0.5, color=col, lw=1.0, ls="--")
    ax.axvline(pos, color="black", lw=0.8, ls=":")
    ax.set_title("D. Single-Bit Damage (t₀=110, Sec 0): Same (Red, Floods) vs Alt (Blue, Blocked at LL)")
    ax.set_ylabel("Δt after flip")
    ax.set_xlabel("Ring cell index (0/75 flips cross LL seam 5|0 in Alt)")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.subplots_adjust(wspace=0.22)
    out = os.path.join(IMG_DIR, "fig1_chiral_freezing_transition.png")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out

def make_fig2():
    with open(os.path.join(DATA_DIR, "exp3_multi_hex_flower.json")) as f:
        e3 = json.load(f)["exp3"]
    with open(os.path.join(DATA_DIR, "exp2_apex_and_edge_hex.json")) as f:
        e2 = json.load(f)["edge_inward"]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9))
    fig.suptitle("Fig. 2: Hexagon Sector Chirality Geometry, 7-Hexagon Flower Coupling, and Edge-Inward Localization", fontweight="bold", y=1.01)

    # Panel A: Regular hexagon with 6 equilateral triangles, 30 (blue) / 86 (orange), LL and RR seams
    ax = axes[0]
    angles = np.deg2rad(np.arange(6) * 60)
    verts = np.column_stack([np.cos(angles), np.sin(angles)])
    for s in range(6):
        v1 = verts[s]
        v2 = verts[(s + 1) % 6]
        tri = Polygon([[0, 0], v1, v2], closed=True,
                      facecolor="#d6e9f8" if s % 2 == 0 else "#fde2c8",
                      edgecolor="#444444", lw=1.0)
        ax.add_patch(tri)
        cx, cy = (v1[0] + v2[0]) / 3.0, (v1[1] + v2[1]) / 3.0
        lbl = f"S{s}\nR30 (+)" if s % 2 == 0 else f"S{s}\nR86 (−)"
        ax.text(cx * 1.15, cy * 1.15, lbl, ha="center", va="center", fontsize=8, fontweight="bold")
    # Highlight spokes: even spoke = LL firewall (blue), odd spoke = RR collision (red)
    for s in range(6):
        v = verts[s]
        is_ll = (s % 2 == 0)
        ax.plot([0, v[0]], [0, v[1]], color="#1f77b4" if is_ll else "#d62728", lw=2.6)
    ax.plot([], [], color="#1f77b4", lw=2.6, label="LL seam (one-way firewall)")
    ax.plot([], [], color="#d62728", lw=2.6, label="RR seam (chaotic collision)")
    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("A. Alternating 6-Sector Hexagon")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.14), frameon=True)

    # Panel B: 7-Hex Flower Lock-In & Damage Reach
    ax = axes[1]
    modes = ["none", "y_corner_xor", "y_corner_maj", "edge_mid_xor"]
    labels = ["Uncoupled", "120° Y-XOR", "120° Y-Maj", "Edge-XOR"]
    x = np.arange(len(modes))
    w = 0.2
    same_lk = [e3["runs"]["same"][m]["lock_frac_mean"] for m in modes]
    alt_lk  = [e3["runs"]["alt"][m]["lock_frac_mean"] for m in modes]
    same_dm = [e3["runs"]["same"][m]["centre_flip_hexes_reached_mean"] / 7.0 for m in modes]
    alt_dm  = [e3["runs"]["alt"][m]["centre_flip_hexes_reached_mean"] / 7.0 for m in modes]

    ax.bar(x - 1.5*w, same_lk, w, color="#e377c2", label="Same: Lock-in")
    ax.bar(x - 0.5*w, alt_lk,  w, color="#1f77b4", label="Alt: Lock-in")
    ax.bar(x + 0.5*w, same_dm, w, color="#d62728", alpha=0.75, label="Same: Hexes hit/7")
    ax.bar(x + 1.5*w, alt_dm,  w, color="#2ca02c", alpha=0.75, label="Alt: Hexes hit/7")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15)
    ax.set_ylim(0, 1.15); ax.set_ylabel("Fraction (0 to 1)")
    ax.set_title("B. 7-Hexagon Flower (W=32, n=15)")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Edge-Inward Sector Hit Probability
    ax = axes[2]
    secs = np.arange(6)
    s_hits = e2["same"]["glued"]["centre_sector_flip_probs"]
    a_hits = e2["alt"]["glued"]["centre_sector_flip_probs"]
    ax.plot(secs, s_hits, "o-", color="#d62728", lw=2, label="Same (30⁶, glued)")
    ax.plot(secs, a_hits, "s-", color="#1f77b4", lw=2, label="Alt (30/86)³, glued")
    ax.set_xticks(secs); ax.set_xticklabels([f"S{i}" for i in range(6)])
    ax.set_ylim(0, 0.8); ax.set_ylabel("Centre-apex bit-flip prob.")
    ax.set_xlabel("Sector receiving outer-edge flip at S0")
    ax.set_title("C. Edge-Inward Localization (R=64, n=40)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(IMG_DIR, "fig2_hex_geometry_and_flower.png")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out

def make_fig3():
    with open(os.path.join(DATA_DIR, "exp4_symmetry_and_frustration.json")) as f:
        e4 = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    fig.suptitle("Fig. 2b: Odd-Ring Frustration and Single-Flip Mirror-Balance Quarantine", fontweight="bold", y=1.01)

    # Panel A: T4 Topological Frustration
    ax = axes[0]
    t4 = e4["T4_topological_frustration"]
    keys = ["3arm_30_30_30", "3arm_30_86_54", "3arm_30_86_30_frustrated", "4arm_30_86_30_86_even", "6arm_30_86_even"]
    lbls = ["3-arm\n30-30-30", "3-arm\n30-86-54", "3-arm\n30-86-30\n(frust.)", "4-arm\n(30-86)²", "6-arm Hex\n(30-86)³"]
    lks = [t4[k]["lock_frac_mean"] for k in keys]
    zls = [t4[k]["zlib_mean"] for k in keys]
    x = np.arange(len(keys))
    ax.bar(x - 0.18, lks, 0.35, color="#1f77b4", label="Periodic lock-in")
    ax.bar(x + 0.18, zls, 0.35, color="#ff7f0e", label="zlib ratio (chaos)")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=7.5)
    ax.set_ylim(0, 1.15); ax.set_ylabel("Value (0 to 1)")
    ax.set_title("A. Odd Y-Ring Frustration vs Even Hex")
    ax.legend(loc="upper center", fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: T1 Localized Symmetry Breaking (-n + n = 0)
    ax = axes[1]
    t1 = e4["T1_symmetry_breaking"]
    cats = ["Random transient\n(flip at t=0)", "Frozen stripe\n(flip at t=256)"]
    p0_imb = [t1["t0_random_transient"]["pair0_final_imbalance_mean"],
              t1["t256_frozen_stripe"]["pair0_final_imbalance_mean"]]
    other_brk = [t1["t0_random_transient"]["other_pairs_broken_frac"],
                 t1["t256_frozen_stripe"]["other_pairs_broken_frac"]]
    quarantined = [1.0 - v for v in other_brk]
    x = np.arange(2)
    ax.bar(x - 0.18, p0_imb, 0.34, color="#d62728", label="Pair 0 final imbalance")
    ax.bar(x + 0.18, quarantined, 0.34, color="#2ca02c", label="Pairs 1&2 quarantined (0 leak)")
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Fraction (n=40 trials)")
    ax.set_title("B. Single-flip mirror-balance quarantine")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = os.path.join(IMG_DIR, "fig2b_frustration_and_quarantine.png")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out

if __name__ == "__main__":
    p1 = make_fig1()
    tot = 0
    for p in [p1]:
        sz = os.path.getsize(p)
        tot += sz
        print(f"{p}: {sz/1024:.1f} KB")
    print(f"Total PNG size: {tot/1024:.1f} KB ({tot/1048576:.3f} MB)")
