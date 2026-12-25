#!/usr/bin/env python3
"""Generate 3 compact, publication-grade PNG figures (total size < 1.5 MB) for Phase 3."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp2_breather_control_and_torus import get_live_breather_hex, step_alt

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(IMG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.6,
    "figure.dpi": 130,
})

def make_fig1():
    with open(os.path.join(DATA_DIR, "exp3_nucleation_scaling.json")) as f:
        e3 = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8))
    fig.suptitle("Fig. 5: Complete Census of LL-Seam Period-4 Breathers — Species S (Symmetric) & Species A (Chiral Pair)", fontweight="bold", y=1.02)

    W = 64
    rad = 14
    for idx_ax, (sp, title, core_l, core_r) in enumerate([
        ("S",   "A. Species S (Palindrome, [-4..+3])", -4, 3),
        ("A_L", "B. Species A_L (Chiral, [-5..+2])",   -5, 2),
    ]):
        ax = axes[idx_ax]
        cur, mask30 = get_live_breather_hex(sp, W=W, T_warmup=320)
        snap = np.zeros((40, 2 * rad), dtype=np.uint8)
        for t in range(40):
            idxs = [(-rad + k) % (6 * W) for k in range(2 * rad)]
            snap[t] = cur[idxs]
            cur = step_alt(cur, mask30)
        ax.imshow(snap, cmap="binary", aspect="auto", interpolation="nearest",
                  extent=[-rad - 0.5, rad - 0.5, 39.5, -0.5])
        ax.axvline(-0.5, color="#d62728", lw=1.6, ls="--", label="LL seam (86|30)")
        ax.axvline(core_l - 0.5, color="#1f77b4", lw=1.2, ls=":")
        ax.axvline(core_r + 0.5, color="#1f77b4", lw=1.2, ls=":", label="Period-4 core")
        ax.set_xlabel("Offset dx from LL seam")
        ax.set_ylabel("Time step Δt")
        ax.set_title(title)
        ax.legend(loc="lower right", framealpha=0.88)

    # Panel C: Wild species breakdown (3,600 LL seams) vs RR seams (0/1024)
    ax = axes[2]
    sp_c = e3["global_tests"]["pooled_species"]
    labels = ["Species S\n(Symmetric)", "Species A_L\n(Left twin)", "Species A_R\n(Right twin)", "Any Other\nLL species", "Any RR-seam\nbreather"]
    vals = [sp_c["S"], sp_c["A_L"], sp_c["A_R"], sp_c["OTHER"], 0]
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#888888", "#d62728"]
    bars = ax.bar(range(len(labels)), vals, color=cols, alpha=0.88)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.4, str(v), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 19.5); ax.set_ylabel("Count in 3,600 random LL seams")
    ax.set_title("C. Wild Census (25/3,600 = 0.694%)")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = os.path.join(IMG_DIR, "fig5_breather_census_and_cores.png")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out

def make_fig2():
    with open(os.path.join(DATA_DIR, "exp2_breather_control_and_torus.json")) as f:
        e2 = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8))
    fig.suptitle("Fig. 6: Single-Bit Kill-Switch Maps, Multi-Breather Independence, & 2D Torus Quenching", fontweight="bold", y=1.02)

    cmap = ListedColormap(["#2ca02c", "#d62728", "#ffbf00"])  # 0=KILLED (green), 1=SURVIVED (red), 2=TRANSFORMED (gold)
    dxs = list(range(-8, 9))

    for idx_ax, (sp, title) in enumerate([
        ("A_L", "A. Kill-Switch Map: Species A_L (61/68 killed)"),
        ("S",   "B. Kill-Switch Map: Species S (63/68 killed)"),
    ]):
        ax = axes[idx_ax]
        tbl = e2["test_2a_kill_switch"][sp]["table_dx_to_phi0123"]
        mat = np.zeros((4, len(dxs)), dtype=np.int32)
        for j, dx in enumerate(dxs):
            for phi in range(4):
                c = tbl[str(dx)][phi]
                mat[phi, j] = 0 if c == "KILLED" else (1 if c == sp else 2)
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=2, aspect="auto", interpolation="nearest")
        ax.axvline(7.5, color="white", lw=1.8, ls="--")
        ax.set_xticks(range(0, len(dxs), 2)); ax.set_xticklabels([str(dxs[i]) for i in range(0, len(dxs), 2)])
        ax.set_yticks(range(4)); ax.set_yticklabels([f"φ={p}" for p in range(4)])
        ax.set_xlabel("Single-bit flip offset dx from LL seam")
        ax.set_ylabel("Breather phase φ")
        ax.set_title(title)
        # Legend proxy
        if idx_ax == 0:
            for col, lbl in [("#2ca02c", "Killed (re-freezes)"), ("#d62728", "Survived"), ("#ffbf00", "Mutated")]:
                ax.plot([], [], "s", color=col, ms=6, label=lbl)
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=3, frameon=True, fontsize=7.2)

    # Panel C: Multi-breather additivity + Torus quenching
    ax = axes[2]
    mb = e2["test_2b_multi_breather"]
    xs = [0, 1, 2, 3]
    lks = [1.0, mb["1_breathers"]["lock_mean"], mb["2_breathers"]["lock_mean"], mb["3_breathers"]["lock_mean"]]
    ax.plot(xs, lks, "o-", color="#1f77b4", lw=2.2, ms=6, label="Single hex (100% survival, ±0.000)")
    ax.plot(xs, [1.0 - 0.2526 * k for k in xs], ":", color="#666666", lw=1.4, label="Exact linear additivity")
    ax.scatter([1], [1.0], color="#2ca02c", marker="^", s=90, zorder=5, label="2D 6×6 Torus (Y-XOR/Maj/Edge: quenched!)")
    ax.set_xticks(xs); ax.set_xticklabels(["0", "1", "2", "3"])
    ax.set_ylim(0, 1.12); ax.set_xlabel("Live period-4 breathers seeded on LL spokes")
    ax.set_ylabel("Hexagon / Torus periodic lock-in")
    ax.set_title("C. Multi-Breather Additivity & Torus Quench")
    ax.legend(loc="lower left", fontsize=7.2); ax.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(IMG_DIR, "fig6_kill_switch_and_multi_breather.png")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out

def make_fig3():
    with open(os.path.join(DATA_DIR, "exp3_nucleation_scaling.json")) as f:
        e3 = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    fig.suptitle("Fig. 3: Spontaneous Nucleation Scaling Across W = 32..256 (3,600 LL Seams) & Binomial Independence", fontweight="bold", y=1.02)

    # Panel A: p_seam(W) with 95% Wilson CIs
    ax = axes[0]
    Ws = [32, 64, 128, 256]
    ps = [e3["by_W"][str(w)]["p_seam"] for w in Ws]
    lo = [e3["by_W"][str(w)]["p_seam_ci95"][0] for w in Ws]
    hi = [e3["by_W"][str(w)]["p_seam_ci95"][1] for w in Ws]
    yerr = [np.array(ps) - np.array(lo), np.array(hi) - np.array(ps)]
    ax.errorbar(Ws, np.array(ps) * 100, yerr=np.array(yerr) * 100, fmt="o-", color="#1f77b4", lw=2, capsize=4, label="Observed p_seam(W) (95% Wilson CI)")
    p_pool = e3["global_tests"]["pooled_p_seam"] * 100
    ax.axhline(p_pool, color="#2ca02c", ls="-", lw=1.6, label=f"Pooled constant = {p_pool:.3f}% (homog. p=0.56)")
    ax.axhline(8 / 1024 * 100, color="#ff7f0e", ls="--", lw=1.5, label="Local 10-bit census = 0.781%")
    # Reference 1/W curve anchored to mean
    w_arr = np.array(Ws, dtype=float)
    inv_curve = p_pool * (1 / w_arr) / np.mean(1 / w_arr)
    ax.plot(Ws, inv_curve, ":", color="#d62728", lw=1.5, label="1/W null (p=0.090; W-growth p=3.5e-8)")
    ax.set_xscale("log", base=2); ax.set_xticks(Ws); ax.set_xticklabels([str(w) for w in Ws])
    ax.set_ylim(0, 2.2); ax.set_xlabel("Sector width W (n = 900 LL seams per W)")
    ax.set_ylabel("Spontaneous nucleation rate per LL seam (%)")
    ax.set_title("A. Constant-in-W Local Nucleation Rate")
    ax.legend(loc="upper right", fontsize=7.3); ax.grid(alpha=0.3)

    # Panel B: Coincidence counts vs Binomial(3, p_pool) across 1,200 hexagons
    ax = axes[1]
    obs = e3["global_tests"]["pooled_obs_0_1_2_3"]
    exp = e3["global_tests"]["pooled_exp_binom_0_1_2_3"]
    x = np.arange(4)
    ax.bar(x - 0.18, obs, 0.34, color="#1f77b4", label="Observed (1,200 hexagons)")
    ax.bar(x + 0.18, exp, 0.34, color="#ff7f0e", alpha=0.85, label="Independent Binomial(3, 0.00694)")
    ax.set_yscale("symlog", linthresh=1.0)
    for xi, o, e in zip(x, obs, exp):
        ax.text(xi - 0.18, o + 0.3, str(o), ha="center", va="bottom", fontsize=8)
        ax.text(xi + 0.18, e + 0.3, f"{e:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["0 breathers", "1 breather", "2 breathers", "3 breathers"])
    ax.set_ylim(0, 3500); ax.set_ylabel("Hexagon count (symlog scale)")
    ax.set_title("B. Independent LL Seams (χ² = 0.178, p = 0.673)")
    ax.legend(loc="upper right"); ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = os.path.join(IMG_DIR, "fig3_nucleation_scaling.png")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out

if __name__ == "__main__":
    ps = [make_fig1(), make_fig2()]
    tot = 0
    for p in ps:
        sz = os.path.getsize(p)
        tot += sz
        print(f"{p}: {sz/1024:.1f} KB")
    print(f"Total PNG size: {tot/1024:.1f} KB ({tot/1048576:.3f} MB)")
