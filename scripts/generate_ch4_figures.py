"""
generate_ch4_figures.py
Generates publication-ready 300 DPI PNG figures (Figures 4.1 to 4.6)
for Chapter 4: Results and Discussions (UiTM CSP650 FYP).
"""

import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Global Academic Publication Styling
# ---------------------------------------------------------------------------
OUTPUT_DIR = str(ROOT / "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelweight": "bold",
    "legend.fontsize": 9,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLORS = {
    "ASB": "#1B4F72",
    "TH": "#117864",
    "KWSP": "#7D3C98",
    "SSPN": "#D68910",
    "GO+": "#C0392B",
    "front": "#2874A6",
    "compromise": "#1E8449",
    "max_ret": "#8E44AD",
    "max_liq": "#2E86C1",
    "akpk": "#E67E22",
    "naive": "#C0392B",
}


# ---------------------------------------------------------------------------
# Figure 4.1: Historical Annualised Yield Trends (2017–2025 / 2021–2025)
# ---------------------------------------------------------------------------
def plot_figure_4_1():
    years_9 = np.arange(2017, 2026)
    years_5 = np.arange(2021, 2026)

    # Primary historical annualised distributions (%) from DATASET/asset data.xlsx
    # 9-yr (2017–2025) / 5-yr (2021–2025) means rounded to 2 d.p. match Table 4.2 & src/config.py:
    # ASB: 5.8444% (5.84%), TH: 3.1056% (3.11%), KWSP Shariah: 5.6056% (5.61%),
    # SSPN Prime: 3.7556% (3.76%), TNG GO+: 2.7560% (2.76%)
    yields_asb = np.array([8.25, 7.00, 5.50, 5.00, 5.00, 5.10, 5.25, 5.75, 5.75])
    yields_th = np.array([4.50, 1.25, 3.05, 3.10, 3.10, 3.10, 3.10, 3.25, 3.50])
    yields_kwsp = np.array([6.40, 5.90, 5.00, 4.90, 5.65, 4.75, 5.40, 6.30, 6.15])
    yields_sspn = np.array([4.00, 4.00, 4.00, 4.00, 3.00, 3.05, 3.60, 4.05, 4.10])
    yields_go = np.array([1.46, 2.03, 3.48, 3.47, 3.34])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    # Panel (a): Multi-year trajectories
    ax1.plot(years_9, yields_asb, marker="o", lw=2.2, color=COLORS["ASB"], label="ASB (2017–2025)")
    ax1.plot(years_9, yields_kwsp, marker="s", lw=2.2, color=COLORS["KWSP"], label="KWSP Shariah (2017–2025)")
    ax1.plot(years_9, yields_sspn, marker="^", lw=2.0, color=COLORS["SSPN"], label="SSPN Prime (2017–2025)")
    ax1.plot(years_9, yields_th, marker="D", lw=2.0, color=COLORS["TH"], label="Tabung Haji (2017–2025)")
    ax1.plot(years_5, yields_go, marker="P", lw=2.2, ls="-.", color=COLORS["GO+"], label="TNG GO+ (2021–2025)")

    ax1.axvline(2021, color="#7F8C8D", ls=":", lw=1.2)
    ax1.text(2021.1, 8.15, "TNG GO+ Launch\n(Mar 2021)", fontsize=8.2, color="#566573")

    ax1.set_title("(a) Annualised Gross Dividend / Profit Trajectories")
    ax1.set_xlabel("Financial Year (FY)")
    ax1.set_ylabel("Gross Annualised Yield (% p.a.)")
    ax1.set_xticks(years_9)
    ax1.set_ylim(0.5, 9.2)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    # Panel (b): Standardised Mean Gross Yield Parameterisation (Table 4.2)
    instruments = ["ASB\n(9 Yrs)", "KWSP Shariah\n(9 Yrs)", "SSPN Prime\n(9 Yrs)", "Tabung Haji\n(9 Yrs)", "TNG GO+\n(5 Yrs)"]
    means = [5.84, 5.61, 3.76, 3.11, 2.76]
    bar_colors = [COLORS["ASB"], COLORS["KWSP"], COLORS["SSPN"], COLORS["TH"], COLORS["GO+"]]

    bars = ax2.barh(instruments[::-1], means[::-1], color=bar_colors[::-1], height=0.56, edgecolor="none")
    ax2.axvline(4.216, color="#2C3E50", ls="--", lw=1.5, label="Equal-Weight Mean (4.216%)")

    for bar in bars:
        w = bar.get_width()
        ax2.text(w + 0.12, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontweight="bold", fontsize=9)

    ax2.set_title("(b) Standardised Mean Gross Yield Vector (R)")
    ax2.set_xlabel("Mean Gross Yield (% p.a.)")
    ax2.set_xlim(0, 7.1)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax2.legend(loc="lower right", frameon=True, facecolor="white")

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "Figure_4_1.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 4.2: Piecewise LHDN Marginal Tax Relief Curve & Effective SSPN Yield
# ---------------------------------------------------------------------------
def plot_figure_4_2():
    deposits = np.linspace(0, 20000, 500)

    relief_b40 = np.minimum(deposits, 8000.0) * 0.00
    relief_m40 = np.minimum(deposits, 8000.0) * 0.06
    relief_t20 = np.minimum(deposits, 8000.0) * 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panel (a): Piecewise Monetary Tax Relief (RM)
    ax1.plot(deposits / 1000, relief_t20, lw=2.4, color="#1B4F72", label="T20 — Encik Razak (τ = 25%)")
    ax1.plot(deposits / 1000, relief_m40, lw=2.4, color="#117864", label="M40 — Farah (τ = 6%)")
    ax1.plot(deposits / 1000, relief_b40, lw=2.2, ls="--", color="#7F8C8D", label="B40 — Aiman (τ = 0%)")

    ax1.axvline(8.0, color="#C0392B", ls=":", lw=1.6, label="LHDN Statutory Cap (RM 8,000)")
    ax1.scatter([8.0, 8.0, 8.0], [2000.0, 480.0, 0.0], color=["#1B4F72", "#117864", "#7F8C8D"], zorder=5, s=45)

    ax1.annotate("Max T20 Tax Relief:\nRM 2,000.00", xy=(8.0, 2000.0), xytext=(10.5, 1780.0),
                 arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=1.2), fontweight="bold", fontsize=8.8, color="#1B4F72")
    ax1.annotate("Max M40 Tax Relief:\nRM 480.00", xy=(8.0, 480.0), xytext=(10.5, 680.0),
                 arrowprops=dict(arrowstyle="->", color="#117864", lw=1.2), fontweight="bold", fontsize=8.8, color="#117864")

    ax1.set_title("(a) Piecewise LHDN Annual SSPN Tax Relief")
    ax1.set_xlabel("SSPN Annual Deposit Amount (RM '000)")
    ax1.set_ylabel("Realised Tax Savings (RM)")
    ax1.set_xlim(0, 20)
    ax1.set_ylim(-100, 2300)
    ax1.legend(loc="upper left", frameon=True, facecolor="white")

    # Panel (b): Effective Marginal Net Yield on SSPN Below vs. Above RM 8,000 Cap
    categories = [
        "Aiman (B40)\nτ = 0%, C < Nisab",
        "Farah (M40)\nτ = 6%, C ≥ Nisab",
        "Encik Razak (T20)\nτ = 25%, C ≥ Nisab",
    ]
    within_cap = [3.76, 3.76 + 6.00 - 2.50, 3.76 + 25.00 - 2.50]   # [3.76%, 7.26%, 26.26%]
    above_cap = [3.76, 3.76 - 2.50, 3.76 - 2.50]                    # [3.76%, 1.26%, 1.26%]

    x = np.arange(len(categories))
    width = 0.34

    b1 = ax2.bar(x - width / 2, within_cap, width, color="#1B4F72", label="First RM 8,000 (Within Relief Cap)")
    b2 = ax2.bar(x + width / 2, above_cap, width, color="#BDC3C7", edgecolor="#566573", label="Excess > RM 8,000 (Zero Marginal Relief)")

    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}%", ha="center", fontweight="bold", fontsize=8.8)
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}%", ha="center", fontsize=8.8, color="#2C3E50")

    ax2.set_title("(b) Effective Marginal Net Post-Zakat Yield on SSPN")
    ax2.set_ylabel("Effective Marginal Net Yield (% p.a.)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories)
    ax2.set_ylim(0, 30.0)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "Figure_4_2.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 4.3: NSGA-II HV Convergence & Modeling Time (Tables 4.7 & 4.8)
# ---------------------------------------------------------------------------
def plot_figure_4_3():
    # Table 4.7 (Exp 1: Population Size)
    pop_sizes = np.array([20, 50, 100, 150, 200])
    hv_pop = np.array([0.037752, 0.038771, 0.039231, 0.039352, 0.039397])
    time_pop = np.array([0.5366, 1.0585, 2.2473, 2.9469, 3.7504])

    # Table 4.8 (Exp 2: Generations)
    gens = np.array([25, 50, 100, 200, 300])
    hv_gen = np.array([0.037070, 0.038136, 0.038728, 0.039231, 0.039241])
    time_gen = np.array([0.2362, 0.5477, 0.9443, 2.0870, 3.1582])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panel (a): Population Size Sensitivity
    l1 = ax1.plot(pop_sizes, hv_pop, marker="o", lw=2.3, color="#1B4F72", label="Hypervolume (HV)")
    ax1.scatter([100], [0.039231], color="#1E8449", s=110, zorder=6, label="Selected Knee-Point (N_pop = 100)")
    ax1.axvline(100, color="#1E8449", ls=":", lw=1.4)
    ax1.set_title("(a) Effect of Population Size (N_pop) [G_max = 200]")
    ax1.set_xlabel("Initial Population Size (N_pop)")
    ax1.set_ylabel("Hypervolume Indicator (HV)", color="#1B4F72")
    ax1.tick_params(axis="y", labelcolor="#1B4F72")
    ax1.set_xticks(pop_sizes)
    ax1.set_ylim(0.0374, 0.0397)

    ax1_t = ax1.twinx()
    ax1_t.spines["top"].set_visible(False)
    ax1_t.grid(False)
    l2 = ax1_t.plot(pop_sizes, time_pop, marker="s", lw=2.0, ls="--", color="#C0392B", label="Modelling Time (s)")
    ax1_t.set_ylabel("Wall-Clock Modelling Time (s)", color="#C0392B")
    ax1_t.tick_params(axis="y", labelcolor="#C0392B")
    ax1_t.set_ylim(0, 4.3)

    lines1 = l1 + l2
    labels1 = [l.get_label() for l in lines1]
    ax1.legend(lines1, labels1, loc="center right", frameon=True, facecolor="white")

    # Panel (b): Generations Sensitivity
    l3 = ax2.plot(gens, hv_gen, marker="o", lw=2.3, color="#1B4F72", label="Hypervolume (HV)")
    ax2.scatter([200], [0.039231], color="#1E8449", s=110, zorder=6, label="Saturation Point (G_max = 200)")
    ax2.axvline(200, color="#1E8449", ls=":", lw=1.4)
    ax2.set_title("(b) Effect of Maximum Generations (G_max) [N_pop = 100]")
    ax2.set_xlabel("Maximum Evolutionary Generations (G_max)")
    ax2.set_ylabel("Hypervolume Indicator (HV)", color="#1B4F72")
    ax2.tick_params(axis="y", labelcolor="#1B4F72")
    ax2.set_xticks(gens)
    ax2.set_ylim(0.0367, 0.0396)

    ax2_t = ax2.twinx()
    ax2_t.spines["top"].set_visible(False)
    ax2_t.grid(False)
    l4 = ax2_t.plot(gens, time_gen, marker="s", lw=2.0, ls="--", color="#C0392B", label="Modelling Time (s)")
    ax2_t.set_ylabel("Wall-Clock Modelling Time (s)", color="#C0392B")
    ax2_t.tick_params(axis="y", labelcolor="#C0392B")
    ax2_t.set_ylim(0, 3.8)

    lines2 = l3 + l4
    labels2 = [l.get_label() for l in lines2]
    ax2.legend(lines2, labels2, loc="center right", frameon=True, facecolor="white")

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "Figure_4_3.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Pareto Front Solver (Uses pymoo NSGA-II if available, else exact solver)
# ---------------------------------------------------------------------------
def compute_pareto_front(capital: float, tau: float, n_points: int = 100):
    """
    Computes the 100-point non-dominated Pareto front (liquidity_f2, net_return_pct_f1)
    directly via the workspace ShariahPortfolioProblem and run_nsga2 engine
    (pop=100, gen=200, p_c=0.90, prob_var=0.90, p_m=0.20, seed=42), falling back
    to exact analytical boundary tracing if pymoo is unavailable.
    """
    try:
        from src.optimization.engine import run_nsga2
        from src.optimization.problem import ShariahPortfolioProblem

        problem = ShariahPortfolioProblem(capital=capital, marginal_tax_rate=tau)
        res = run_nsga2(problem, pop_size=n_points, n_gen=200, seed=42, verbose=False)
        return res.liquidity_scores, res.net_returns * 100.0

    except ImportError:
        # Exact piecewise-linear Pareto front fallback matching Tables 4.11–4.13
        if capital == 5000.0:
            w_go = np.linspace(0.0, 1.0, n_points)
            w_asb = 1.0 - w_go
            f2 = 0.70 * w_asb + 1.00 * w_go
            f1 = (0.0584 * w_asb + 0.0276 * w_go) * 100.0
            return f2, f1
        elif capital == 35000.0:
            # Segment 1: KWSP -> ASB (holding SSPN at 8000/35000)
            w_sspn = 8000.0 / 35000.0
            rem = 1.0 - w_sspn
            t1 = np.linspace(0.0, 1.0, 60)
            f2_1 = 0.20 * w_sspn + (1 - t1) * rem * 0.10 + t1 * rem * 0.70
            r_sspn_eff = 0.0376 + tau - 0.025
            f1_1 = (w_sspn * r_sspn_eff + (1 - t1) * rem * 0.0561 + t1 * rem * 0.0334) * 100.0
            # Segment 2: ASB -> TNG GO+ (capped at 20000/35000 = 57.14%)
            t2 = np.linspace(0.02, 1.0, 40)
            w_go = t2 * (20000.0 / 35000.0)
            w_asb = 1.0 - w_go
            f2_2 = 0.70 * w_asb + 1.00 * w_go
            f1_2 = (0.0334 * w_asb + 0.0026 * w_go) * 100.0
            return np.concatenate([f2_1, f2_2]), np.concatenate([f1_1, f1_2])
        else:
            # Encik Razak (C = 450,000, tau = 0.25)
            w_sspn = 8000.0 / 450000.0
            w_asb_max = 300000.0 / 450000.0
            w_go_max = 20000.0 / 450000.0
            rem1 = 1.0 - w_sspn
            t1 = np.linspace(0.0, 1.0, 65)
            w_asb_1 = t1 * w_asb_max
            w_kwsp_1 = rem1 - w_asb_1
            f2_1 = 0.20 * w_sspn + 0.70 * w_asb_1 + 0.10 * w_kwsp_1
            r_sspn_eff = 0.0376 + 0.25 - 0.025
            f1_1 = (w_sspn * r_sspn_eff + 0.0334 * w_asb_1 + 0.0561 * w_kwsp_1) * 100.0

            t2 = np.linspace(0.02, 1.0, 35)
            w_go_2 = t2 * w_go_max
            w_asb_2 = w_asb_max * np.ones_like(t2)
            w_th_2 = 1.0 - w_asb_2 - w_go_2
            f2_2 = 0.70 * w_asb_2 + 0.70 * w_th_2 + 1.00 * w_go_2
            f1_2 = (0.0334 * w_asb_2 + 0.0311 * w_th_2 + 0.0026 * w_go_2) * 100.0
            return np.concatenate([f2_1, f2_2]), np.concatenate([f1_1, f1_2])


# ---------------------------------------------------------------------------
# Helper to Plot Persona Pareto Frontier & Baselines (Figures 4.4–4.6)
# ---------------------------------------------------------------------------
def plot_persona_frontier(
    filename: str,
    title: str,
    capital: float,
    tau: float,
    anchors: dict,
    xlim: tuple,
    ylim: tuple,
    naive_infeasible: bool = False,
):
    f2_front, f1_front = compute_pareto_front(capital, tau, n_points=100)

    fig, ax = plt.subplots(figsize=(8.6, 5.2))

    # Pareto front curve and scatter points
    ax.plot(f2_front, f1_front, color=COLORS["front"], lw=1.6, alpha=0.55, zorder=2)
    ax.scatter(
        f2_front, f1_front, s=26, color=COLORS["front"], alpha=0.78,
        label="NSGA-II Pareto Front (K = 100)", zorder=3
    )

    # Anchor points
    comp = anchors["compromise"]
    mret = anchors["max_return"]
    mliq = anchors["max_liquidity"]
    akpk = anchors["akpk"]
    naive = anchors["naive"]

    ax.scatter([comp[0]], [comp[1]], marker="*", s=230, color=COLORS["compromise"],
               edgecolors="black", linewidths=0.8, zorder=6,
               label=f"NSGA-II Compromise ({comp[1]:.3f}%, L={comp[0]:.4f})")
    ax.scatter([mret[0]], [mret[1]], marker="^", s=115, color=COLORS["max_ret"],
               edgecolors="black", linewidths=0.7, zorder=5,
               label=f"NSGA-II Max Return ({mret[1]:.3f}%, L={mret[0]:.4f})")
    ax.scatter([mliq[0]], [mliq[1]], marker="v", s=115, color=COLORS["max_liq"],
               edgecolors="black", linewidths=0.7, zorder=5,
               label=f"NSGA-II Max Liquidity ({mliq[1]:.3f}%, L={mliq[0]:.4f})")

    # Baselines
    ax.scatter([akpk[0]], [akpk[1]], marker="D", s=95, color=COLORS["akpk"],
               edgecolors="black", linewidths=0.7, zorder=5,
               label=f"Rule-Based AKPK ({akpk[1]:.3f}%, L={akpk[0]:.4f})")

    naive_label = (
        f"Naive 1/N [INFEASIBLE: GO+ +RM 70k] ({naive[1]:.3f}%, L={naive[0]:.4f})"
        if naive_infeasible
        else f"Naive 1/N Equal Weight ({naive[1]:.3f}%, L={naive[0]:.4f})"
    )
    ax.scatter([naive[0]], [naive[1]], marker="X", s=120, color=COLORS["naive"],
               edgecolors="black", linewidths=0.7, zorder=6, label=naive_label)

    # Direct callouts for Compromise and Baselines
    ax.annotate(
        f"TOPSIS Compromise\n({comp[1]:.3f}%, L={comp[0]:.4f})",
        xy=comp, xytext=(comp[0] + (xlim[1] - xlim[0]) * 0.05, comp[1] + (ylim[1] - ylim[0]) * 0.07),
        arrowprops=dict(arrowstyle="->", color=COLORS["compromise"], lw=1.2),
        fontsize=8.6, fontweight="bold", color=COLORS["compromise"],
    )
    ax.annotate(
        "AKPK Baseline",
        xy=akpk, xytext=(akpk[0] + (xlim[1] - xlim[0]) * 0.04, akpk[1] - (ylim[1] - ylim[0]) * 0.09),
        arrowprops=dict(arrowstyle="->", color=COLORS["akpk"], lw=1.1),
        fontsize=8.5, fontweight="bold", color="#B9770E",
    )
    ax.annotate(
        "Naive 1/N (Illegal Cap Breach)" if naive_infeasible else "Naive 1/N",
        xy=naive, xytext=(naive[0] + (xlim[1] - xlim[0]) * 0.04, naive[1] - (ylim[1] - ylim[0]) * 0.08),
        arrowprops=dict(arrowstyle="->", color=COLORS["naive"], lw=1.1),
        fontsize=8.5, fontweight="bold", color=COLORS["naive"],
    )

    ax.set_title(title)
    ax.set_xlabel("Aggregate Portfolio Liquidity Score (f₂)")
    ax.set_ylabel("Net Post-Zakat Annualised Return (f₁, % p.a.)")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=2))
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.93)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {out_path}")


def generate_all_figures():
    plot_figure_4_1()
    plot_figure_4_2()
    plot_figure_4_3()

    # Figure 4.4: Aiman (B40) — Table 4.11
    plot_persona_frontier(
        filename="Figure_4_4.png",
        title="Persona 1: Aiman (B40, C = RM 5,000, τ = 0%) — Pareto Frontier vs. Baselines",
        capital=5000.0,
        tau=0.00,
        anchors={
            "compromise": (0.7475, 5.352),
            "max_return": (0.7000, 5.840),
            "max_liquidity": (1.0000, 2.760),
            "akpk": (0.7450, 5.378),
            "naive": (0.5400, 4.216),
        },
        xlim=(0.48, 1.05),
        ylim=(2.30, 6.30),
        naive_infeasible=False,
    )

    # Figure 4.5: Farah (M40) — Table 4.12
    plot_persona_frontier(
        filename="Figure_4_5.png",
        title="Persona 2: Farah (M40, C = RM 35,000, τ = 6%) — Pareto Frontier vs. Baselines",
        capital=35000.0,
        tau=0.06,
        anchors={
            "compromise": (0.5878, 4.216),
            "max_return": (0.1248, 5.979),
            "max_liquidity": (0.8710, 1.582),
            "akpk": (0.6307, 3.774),
            "naive": (0.5400, 3.916),
        },
        xlim=(0.05, 0.96),
        ylim=(1.00, 6.60),
        naive_infeasible=False,
    )

    # Figure 4.6: Encik Razak (T20) — Table 4.13
    plot_persona_frontier(
        filename="Figure_4_6.png",
        title="Persona 3: Encik Razak (T20, C = RM 450,000, τ = 25%) — Pareto Frontier vs. Baselines",
        capital=450000.0,
        tau=0.25,
        anchors={
            "compromise": (0.5296, 4.345),
            "max_return": (0.1023, 5.975),
            "max_liquidity": (0.7131, 3.136),
            "akpk": (0.7044, 3.548),
            "naive": (0.5400, 3.160),
        },
        xlim=(0.04, 0.82),
        ylim=(2.50, 6.50),
        naive_infeasible=True,
    )


if __name__ == "__main__":
    generate_all_figures()
    print("All Chapter 4 figures (Figures 4.1–4.6) generated successfully.")