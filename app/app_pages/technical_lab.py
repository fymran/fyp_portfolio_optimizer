"""
technical_lab.py
================
Full multi-objective NSGA-II technical workbench for researchers, examiners,
and finance-savvy users. Maintains 100% of the analytical features (Pareto
frontier, continuous TOPSIS slider, breakdown charts, 5-strategy comparison
table, HV/Spacing/CFR metrics, GA hyperparameters, CSV export) using a
compact, zero-scroll top control bar instead of a long scrolling sidebar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.shared import (
    ASSET_LABELS,
    INSTRUMENTS,
    PERSONA_META,
    apply_preset_to_state,
    chart_palette,
    execute_and_store_optimization,
    is_run_stale,
    pct,
    rm,
    suggest_tax_rate,
)
from src.config import (
    ASB_CEILING,
    GOPLUS_CEILING,
    LIQUIDITY,
    RETURNS,
    SSPN_RELIEF_CAP,
    ZAKAT_ELIGIBLE_ASSETS,
    ZAKAT_NISAB,
)
from src.evaluation.metrics import (
    calculate_cfr,
    calculate_hypervolume,
    calculate_spacing,
    extract_compromise_solution,
)
from src.evaluation.personas import PERSONAS
from src.optimization.engine import OptimizationResult

# ── Page-local widget keys synchronized with canonical shared state ────────

def _seed_tl_widgets() -> None:
    """Seed Technical Lab widget keys from canonical shared state when absent."""
    st.session_state.setdefault("tl_preset", st.session_state["preset_key"])
    st.session_state.setdefault("tl_capital", float(st.session_state["capital"]))
    st.session_state.setdefault("tl_income", float(st.session_state["monthly_income"]))
    st.session_state.setdefault("tl_tau", float(st.session_state["tau_pct"]))
    st.session_state.setdefault("tl_w_liq", float(st.session_state["w_liq"]))
    st.session_state.setdefault("tl_nisab", float(st.session_state["nisab"]))
    st.session_state.setdefault("tl_pop", int(st.session_state["pop_size"]))
    st.session_state.setdefault("tl_gen", int(st.session_state["n_gen"]))
    st.session_state.setdefault("tl_seed", int(st.session_state["seed"]))


def _on_tl_preset_change() -> None:
    label = st.session_state["tl_preset"]
    st.session_state["preset_key"] = label
    if PERSONA_META.get(label) is not None:
        apply_preset_to_state(label)
        st.session_state["tl_capital"] = float(st.session_state["capital"])
        st.session_state["tl_income"] = float(st.session_state["monthly_income"])
        st.session_state["tl_tau"] = float(st.session_state["tau_pct"])


def _on_tl_capital_change() -> None:
    st.session_state["capital"] = float(st.session_state["tl_capital"])
    st.session_state["preset_key"] = "Custom input"
    st.session_state["tl_preset"] = "Custom input"


def _on_tl_income_change() -> None:
    inc = float(st.session_state["tl_income"])
    st.session_state["monthly_income"] = inc
    if st.session_state["tl_preset"] == "Custom input":
        est_tau = round(suggest_tax_rate(inc) * 100.0, 1)
        st.session_state["tau_pct"] = est_tau
        st.session_state["tl_tau"] = est_tau


def _on_tl_tau_change() -> None:
    st.session_state["tau_pct"] = float(st.session_state["tl_tau"])


def _on_tl_w_liq_change() -> None:
    st.session_state["w_liq"] = float(st.session_state["tl_w_liq"])


def _on_tl_advanced_change() -> None:
    st.session_state["nisab"] = float(st.session_state["tl_nisab"])
    st.session_state["pop_size"] = int(st.session_state["tl_pop"])
    st.session_state["n_gen"] = int(st.session_state["tl_gen"])
    st.session_state["seed"] = int(st.session_state["tl_seed"])


def _quick_run_persona_tl(preset_label: str) -> None:
    apply_preset_to_state(preset_label)
    st.session_state["tl_preset"] = preset_label
    st.session_state["tl_capital"] = float(st.session_state["capital"])
    st.session_state["tl_income"] = float(st.session_state["monthly_income"])
    st.session_state["tl_tau"] = float(st.session_state["tau_pct"])
    st.session_state["_auto_run"] = True


_seed_tl_widgets()


# ===========================================================================
# HEADER
# ===========================================================================

st.title("Technical Lab — NSGA-II optimizer", icon=":material/science:")
st.caption(
    "Multi-objective NSGA-II decision support · Malaysian retail asset universe · "
    "Tax-adjusted & Zakat-purified yield optimization"
)

with st.container(horizontal=True):
    st.badge("NSGA-II powered", icon=":material/auto_awesome:", color="primary")
    st.badge("BNM & ASNB compliant", icon=":material/verified:", color="green")
    st.badge("Zakat-purified", icon=":material/volunteer_activism:", color="violet")


# ===========================================================================
# COMPACT TOP CONTROL BAR (Zero sidebar, zero scrolling to click Run)
# ===========================================================================

with st.container(border=True):
    # Row 1: Core problem parameters + primary Run button
    c_pre, c_cap, c_inc, c_tau, c_run = st.columns(
        [1.7, 1.25, 1.25, 1.65, 1.25], vertical_alignment="bottom"
    )

    with c_pre:
        st.selectbox(
            "Investor persona preset",
            options=list(PERSONA_META.keys()),
            key="tl_preset",
            on_change=_on_tl_preset_change,
            help="Load a benchmark Malaysian retail investor profile or choose Custom input.",
        )

    with c_cap:
        st.number_input(
            "Capital C (RM)",
            min_value=1_000.0,
            max_value=1_000_000.0,
            step=1_000.0,
            format="%.0f",
            key="tl_capital",
            on_change=_on_tl_capital_change,
            help="Total investable capital across the 5 instruments.",
        )

    with c_inc:
        st.number_input(
            "Monthly income (RM)",
            min_value=0.0,
            max_value=100_000.0,
            step=100.0,
            format="%.0f",
            key="tl_income",
            on_change=_on_tl_income_change,
        )

    suggested_tau = suggest_tax_rate(float(st.session_state["tl_income"]))
    with c_tau:
        st.slider(
            f"Tax rate τ (%) · LHDN est. {pct(suggested_tau, 1)}",
            min_value=0.0,
            max_value=30.0,
            step=0.5,
            key="tl_tau",
            on_change=_on_tl_tau_change,
            help="Override the auto-suggested LHDN marginal tax rate.",
        )

    with c_run:
        run_clicked = st.button(
            "Run optimization",
            type="primary",
            icon=":material/rocket_launch:",
            width="stretch",
            key="tl_run_btn",
        )

    # Row 2: Instant TOPSIS preference slider + Advanced & GA settings popover
    r2_slider, r2_info, r2_adv = st.columns([2.6, 2.2, 1.5], vertical_alignment="center")

    with r2_slider:
        w_liq = float(
            st.slider(
                "TOPSIS liquidity preference wL (instant update)",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                key="tl_w_liq",
                on_change=_on_tl_w_liq_change,
                help="Slides the TOPSIS compromise solution along the Pareto front instantaneously.",
            )
        )
    w_ret = 1.0 - w_liq

    with r2_info:
        active_preset_meta = PERSONA_META.get(st.session_state["tl_preset"])
        preset_note = (
            f" · **{PERSONAS[active_preset_meta[0]].archetype}**"
            if active_preset_meta is not None
            else ""
        )
        st.caption(
            f"Weights: **wR = {w_ret:.2f}** (return) · **wL = {w_liq:.2f}** (liquidity)"
            f"{preset_note}"
        )

    with r2_adv:
        with st.popover("Nisab & NSGA-II settings", icon=":material/tune:", width="stretch"):
            st.caption("Configure Zakat Nisab and evolutionary solver hyperparameters.")
            st.number_input(
                "Zakat Nisab threshold (RM)",
                min_value=1_000.0,
                max_value=100_000.0,
                step=500.0,
                format="%.0f",
                key="tl_nisab",
                on_change=_on_tl_advanced_change,
            )
            st.number_input(
                "Population size (N_pop)",
                min_value=20,
                max_value=500,
                step=10,
                key="tl_pop",
                on_change=_on_tl_advanced_change,
            )
            st.number_input(
                "Generations (G_max)",
                min_value=50,
                max_value=1_000,
                step=50,
                key="tl_gen",
                on_change=_on_tl_advanced_change,
            )
            st.number_input(
                "Random seed",
                min_value=0,
                max_value=9_999,
                step=1,
                key="tl_seed",
                on_change=_on_tl_advanced_change,
            )


# ===========================================================================
# OPTIMIZATION EXECUTION
# ===========================================================================

should_run = run_clicked or bool(st.session_state.pop("_auto_run", False))

if should_run:
    with st.spinner("Running NSGA-II optimization across the 5-asset Shariah universe…"):
        execute_and_store_optimization()


# ===========================================================================
# EMPTY STATE (If visited directly before any optimization run)
# ===========================================================================

if st.session_state["opt_data"] is None:
    st.space("small")
    st.info(
        "Adjust parameters in the top bar and click **Run optimization** — "
        "or launch one of the three benchmark personas below.",
        title="Ready to run NSGA-II",
        icon=":material/explore:",
    )

    st.subheader("Benchmark investor personas", icon=":material/groups:")
    persona_cards = [
        ("Aiman (Student / B40)",          "Aiman",       "blue"),
        ("Farah (Executive / M40)",        "Farah",       "primary"),
        ("Encik Razak (Senior Mgr / T20)", "Encik Razak", "violet"),
    ]
    pcols = st.columns(3)
    for col, (label, key_name, badge_color) in zip(pcols, persona_cards):
        p = PERSONAS[key_name]
        zakat_status = "Zakat active" if p.capital >= ZAKAT_NISAB else "Below Nisab"
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{p.name}**")
            st.badge(p.archetype, color=badge_color)
            st.caption(p.description)
            st.markdown(
                f"- **Capital:** {rm(p.capital, 0)}\n"
                f"- **Tax rate:** {pct(p.marginal_tax_rate, 1)} · **Status:** {zakat_status}"
            )
            st.space("stretch")
            st.button(
                f"Load & run {p.name}",
                key=f"tl_quick_run_{key_name}",
                icon=":material/rocket_launch:",
                width="stretch",
                on_click=_quick_run_persona_tl,
                args=(label,),
            )

    st.stop()


# ===========================================================================
# UNPACK RESULTS & COMPUTE METRICS
# ===========================================================================

data = st.session_state["opt_data"]
result: OptimizationResult = data["result"]
ew = data["ew"]
rb = data["rb"]
run_params = st.session_state["opt_params"]

_C = float(run_params["capital"])
_tau = float(run_params["tau"])
_nisab = float(run_params["nisab"])
_pop = int(run_params["pop_size"])
_gen = int(run_params["n_gen"])
_seed = int(run_params["seed"])

# Extract TOPSIS compromise & Pareto anchors (instant update with w_liq)
compromise = extract_compromise_solution(result, weights_preference=(w_ret, w_liq))
idx_max_ret = int(np.argmax(result.net_returns))
idx_max_liq = int(np.argmax(result.liquidity_scores))

comp_w = compromise["weights"]
comp_f1 = compromise["net_return"]
comp_f2 = compromise["liquidity_score"]
comp_tax = compromise["tax_relief_rm"]
comp_zak = compromise["zakat_rm"]
comp_asb_v = float(result.asb_violations[compromise["index"]])
comp_gop_v = float(result.go_plus_violations[compromise["index"]])
comp_feasible = (comp_asb_v < 1e-4) and (comp_gop_v < 1e-4)

delta_f1_pp = (comp_f1 - rb["net_return"]) * 100.0
delta_f2 = comp_f2 - rb["liquidity_score"]

total_viol = result.asb_violations + result.go_plus_violations
hv = calculate_hypervolume(result.net_returns, result.liquidity_scores)
sp = calculate_spacing(result.net_returns, result.liquidity_scores)
cfr = calculate_cfr(total_viol)
K = result.weights.shape[0]

palette = chart_palette()


# ===========================================================================
# ACTIVE RUN CONTEXT STRIP
# ===========================================================================

with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(
        f"**Active run:** Capital {rm(_C, 0)} · Tax rate {pct(_tau, 1)} · "
        f"Nisab {rm(_nisab, 0)} · TOPSIS (wR={w_ret:.2f}, wL={w_liq:.2f}) · "
        f"NSGA-II ({_pop} pop × {_gen} gen, seed {_seed})"
    )
    if is_run_stale():
        st.badge(
            "Inputs changed — click Run optimization to refresh",
            icon=":material/warning:",
            color="orange",
        )


# ===========================================================================
# PERSISTENT TOP KPI HEADER (5 Equal-Height Bordered Cards)
# ===========================================================================

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

kpi1.metric(
    "Net return f₁ (% p.a.)",
    f"{comp_f1 * 100:.3f}%",
    delta=0 if abs(delta_f1_pp) < 1e-4 else f"{delta_f1_pp:+.3f} pp",
    delta_description="vs. AKPK",
    icon=":material/trending_up:",
    border=True,
    height="stretch",
    help="Net annualised yield after SSPN tax relief and Zakat deduction.",
)

kpi2.metric(
    "Liquidity score f₂",
    f"{comp_f2:.4f}",
    delta=0 if abs(delta_f2) < 1e-4 else f"{delta_f2:+.4f}",
    delta_description="vs. AKPK",
    icon=":material/water_drop:",
    border=True,
    height="stretch",
    help="Weighted average liquidity index across the 5 instruments (0 = illiquid, 1 = instant).",
)

max_possible_relief = SSPN_RELIEF_CAP * _tau
if _tau == 0.0:
    relief_note = "Tax rate 0% (exempt)"
elif max_possible_relief > 0:
    relief_note = f"{min(100.0, (comp_tax / max_possible_relief) * 100.0):.0f}% of max relief"
else:
    relief_note = "RM 8k relief cap"

kpi3.metric(
    "Annual tax relief",
    rm(comp_tax),
    delta=relief_note,
    delta_color="off",
    delta_arrow="off",
    icon=":material/receipt_long:",
    border=True,
    height="stretch",
    help="Annual SSPN income-tax saving capped at RM 8,000 × marginal tax rate τ.",
)

zakat_note = (
    "Exempt (< Nisab)"
    if _C < _nisab
    else f"{(comp_zak / _C) * 100.0:.2f}% effective drag"
)
kpi4.metric(
    "Annual Zakat liability",
    rm(comp_zak),
    delta=zakat_note,
    delta_color="off",
    delta_arrow="off",
    icon=":material/volunteer_activism:",
    border=True,
    height="stretch",
    help="2.5% annual Zakat on ASB, SSPN, and GO+ holdings when capital ≥ Nisab.",
)

kpi5.metric(
    "Statutory compliance",
    "Feasible" if comp_feasible else "Infeasible",
    delta="ASB & GO+ within caps" if comp_feasible else "Ceiling exceeded",
    delta_color="green" if comp_feasible else "red",
    delta_arrow="off",
    icon=":material/gpp_good:" if comp_feasible else ":material/gpp_bad:",
    border=True,
    height="stretch",
    help="Verifies ASB ≤ RM 300,000 and TNG GO+ ≤ RM 20,000 statutory limits.",
)

st.space("small")


# ===========================================================================
# TABBED WORKSPACE (4 Technical Panels)
# ===========================================================================

tab_frontier, tab_breakdown, tab_compare, tab_quality = st.tabs([
    ":material/show_chart: Pareto frontier",
    ":material/pie_chart: Portfolio breakdown",
    ":material/compare_arrows: Strategy comparison",
    ":material/analytics: Quality & export",
])


# ---------------------------------------------------------------------------
# TAB 1 — Interactive Pareto Frontier
# ---------------------------------------------------------------------------
with tab_frontier:
    with st.container(border=True):
        st.subheader("Pareto frontier (net return vs. liquidity)", icon=":material/show_chart:")
        st.caption(
            "Every point along the emerald curve is a non-dominated, Shariah-compliant portfolio. "
            "Drag the TOPSIS liquidity slider above to slide the compromise star along the frontier."
        )

        def _hover_text(w: np.ndarray, f1: float, f2: float) -> str:
            lines = [
                f"<b>Net yield:</b> {f1 * 100:.3f}% p.a.  |  <b>Liquidity:</b> {f2:.4f}",
                "────────────────────────",
            ]
            for i, label in enumerate(ASSET_LABELS):
                lines.append(f"{label}: <b>{w[i] * 100:.1f}%</b> ({rm(w[i] * _C, 0)})")
            return "<br>".join(lines)

        hover_texts = [
            _hover_text(result.weights[i], result.net_returns[i], result.liquidity_scores[i])
            for i in range(K)
        ]

        fig_pareto = go.Figure()

        fig_pareto.add_trace(
            go.Scatter(
                x=result.liquidity_scores,
                y=result.net_returns * 100.0,
                mode="lines+markers",
                name="NSGA-II Pareto front",
                marker=dict(
                    size=7,
                    color=palette["pareto"],
                    opacity=0.82,
                    line=dict(color=palette["outline"], width=0.8),
                ),
                line=dict(color=palette["pareto"], width=2.5),
                hovertemplate="%{customdata}<extra></extra>",
                customdata=hover_texts,
            )
        )

        fig_pareto.add_trace(
            go.Scatter(
                x=[comp_f2],
                y=[comp_f1 * 100.0],
                mode="markers",
                name="TOPSIS compromise",
                marker=dict(
                    size=18,
                    symbol="star",
                    color=palette["compromise"],
                    line=dict(color=palette["outline"], width=1.5),
                ),
                hovertemplate=(
                    "<b>TOPSIS compromise</b><br>"
                    f"Net yield: {comp_f1 * 100:.3f}% p.a.<br>"
                    f"Liquidity: {comp_f2:.4f}<br>"
                    f"Weights: wR={w_ret:.2f}, wL={w_liq:.2f}<extra></extra>"
                ),
            )
        )

        fig_pareto.add_trace(
            go.Scatter(
                x=[rb["liquidity_score"]],
                y=[rb["net_return"] * 100.0],
                mode="markers",
                name="Rule-based (AKPK)",
                marker=dict(
                    size=13,
                    symbol="diamond",
                    color=palette["akpk"],
                    line=dict(color=palette["outline"], width=1.5),
                ),
                hovertemplate=(
                    "<b>Rule-based (AKPK)</b><br>"
                    f"Net yield: {rb['net_return'] * 100:.3f}% p.a.<br>"
                    f"Liquidity: {rb['liquidity_score']:.4f}<br>"
                    + ("Status: Feasible" if rb["is_feasible"] else "Status: Infeasible")
                    + "<extra></extra>"
                ),
            )
        )

        viol_lines = []
        if ew["go_plus_violation_rm"] > 0:
            viol_lines.append(f"GO+ excess: {rm(ew['go_plus_violation_rm'], 0)}")
        if ew["asb_violation_rm"] > 0:
            viol_lines.append(f"ASB excess: {rm(ew['asb_violation_rm'], 0)}")
        viol_suffix = ("<br>" + "<br>".join(viol_lines)) if viol_lines else ""

        fig_pareto.add_trace(
            go.Scatter(
                x=[ew["liquidity_score"]],
                y=[ew["net_return"] * 100.0],
                mode="markers",
                name="Naïve 1/N",
                marker=dict(
                    size=13,
                    symbol="x",
                    color=palette["naive"],
                    line=dict(color=palette["naive"], width=2.5),
                ),
                hovertemplate=(
                    "<b>Naïve 1/N equal-weight</b><br>"
                    f"Net yield: {ew['net_return'] * 100:.3f}% p.a.<br>"
                    f"Liquidity: {ew['liquidity_score']:.4f}"
                    + viol_suffix
                    + ("<br>Status: Infeasible" if not ew["is_feasible"] else "<br>Status: Feasible")
                    + "<extra></extra>"
                ),
            )
        )

        fig_pareto.update_layout(
            xaxis=dict(
                title="Aggregate liquidity score f₂",
                gridcolor=palette["grid"],
                zeroline=False,
            ),
            yaxis=dict(
                title="Net annualised return f₁ (% p.a.)",
                gridcolor=palette["grid"],
                zeroline=False,
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1.0,
                bgcolor="rgba(0,0,0,0)",
            ),
            hovermode="closest",
            hoverlabel=dict(
                bgcolor=palette["hover_bg"],
                bordercolor=palette["hover_bd"],
                font=dict(color=palette["text"], size=12),
            ),
            height=460,
            margin=dict(l=60, r=24, t=42, b=54),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=palette["text"]),
        )

        st.plotly_chart(
            fig_pareto,
            theme="streamlit",
            alt="Pareto frontier plotting net annualised return against aggregate liquidity score with TOPSIS compromise, AKPK rule-based, and naive equal-weight benchmarks",
        )

    ac1, ac2, ac3 = st.columns(3)
    ac1.metric(
        "Yield-maximising anchor",
        f"{result.net_returns[idx_max_ret] * 100:.3f}%",
        delta=f"Liquidity {result.liquidity_scores[idx_max_ret]:.4f}",
        delta_color="off",
        delta_arrow="off",
        icon=":material/trending_up:",
        border=True,
        height="stretch",
    )
    ac2.metric(
        "TOPSIS balanced compromise",
        f"{comp_f1 * 100:.3f}%",
        delta=f"Liquidity {comp_f2:.4f}",
        delta_color="primary",
        delta_arrow="off",
        icon=":material/balance:",
        border=True,
        height="stretch",
    )
    ac3.metric(
        "Liquidity-maximising anchor",
        f"{result.net_returns[idx_max_liq] * 100:.3f}%",
        delta=f"Liquidity {result.liquidity_scores[idx_max_liq]:.4f}",
        delta_color="off",
        delta_arrow="off",
        icon=":material/water_drop:",
        border=True,
        height="stretch",
    )


# ---------------------------------------------------------------------------
# TAB 2 — TOPSIS Portfolio Breakdown
# ---------------------------------------------------------------------------
with tab_breakdown:
    alloc_rm = comp_w * _C
    col_donut, col_bar = st.columns(2)

    with col_donut:
        with st.container(border=True, height="stretch"):
            st.subheader("Asset weight allocation (%)", icon=":material/pie_chart:")
            fig_donut = go.Figure(
                go.Pie(
                    labels=ASSET_LABELS,
                    values=comp_w * 100.0,
                    hole=0.60,
                    marker=dict(
                        colors=palette["assets"],
                        line=dict(color=palette["outline"], width=2),
                    ),
                    texttemplate="%{label}<br>%{percent:.1%}",
                    textposition="outside",
                    hovertemplate=(
                        "<b>%{label}</b><br>"
                        "Weight: %{value:.2f}%<extra></extra>"
                    ),
                )
            )
            fig_donut.add_annotation(
                text=f"<b>{rm(_C, 0)}</b><br><span style='font-size:11px'>Total capital</span>",
                x=0.5,
                y=0.5,
                font=dict(size=14, color=palette["text"]),
                showarrow=False,
            )
            fig_donut.update_layout(
                showlegend=True,
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.06,
                    xanchor="center",
                    x=0.5,
                    bgcolor="rgba(0,0,0,0)",
                ),
                height=390,
                margin=dict(l=20, r=20, t=24, b=48),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=palette["text"]),
            )
            st.plotly_chart(
                fig_donut,
                theme="streamlit",
                alt="Donut chart showing percentage weight allocation across ASB, TH, KWSP, SSPN, and GO+",
            )

    with col_bar:
        with st.container(border=True, height="stretch"):
            st.subheader("Ringgit allocation vs. statutory limits", icon=":material/account_balance:")
            limit_vals = [ASB_CEILING, None, None, SSPN_RELIEF_CAP, GOPLUS_CEILING]
            limit_labels = ["ASB cap", None, None, "SSPN relief zone", "GO+ cap"]

            bar_fig = go.Figure()
            bar_fig.add_trace(
                go.Bar(
                    y=ASSET_LABELS,
                    x=alloc_rm,
                    orientation="h",
                    name="Allocated (RM)",
                    marker=dict(color=palette["assets"], line=dict(width=0)),
                    text=[f"RM {v:,.0f}" for v in alloc_rm],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="<b>%{y}</b><br>Allocated: RM %{x:,.2f}<extra></extra>",
                )
            )

            scale_ref = max(float(alloc_rm.max()), _C)
            shown_limit_max = float(alloc_rm.max())
            off_scale_notes: list[str] = []

            for i, (lv, ll) in enumerate(zip(limit_vals, limit_labels)):
                if lv is None or ll is None:
                    continue
                if lv <= scale_ref * 1.35:
                    shown_limit_max = max(shown_limit_max, lv)
                    bar_fig.add_shape(
                        type="line",
                        x0=lv,
                        x1=lv,
                        y0=i - 0.38,
                        y1=i + 0.38,
                        line=dict(color=palette["limit"], width=2.2, dash="dash"),
                    )
                    bar_fig.add_annotation(
                        x=lv,
                        y=i,
                        text=f" {ll} ({rm(lv, 0)})",
                        showarrow=False,
                        xanchor="left",
                        yshift=14,
                        font=dict(size=10, color=palette["limit"]),
                    )
                else:
                    off_scale_notes.append(f"{ll} ({rm(lv, 0)})")

            bar_fig.update_layout(
                xaxis=dict(
                    title="Allocation (RM)",
                    range=[0, max(shown_limit_max * 1.32, 1.0)],
                    gridcolor=palette["grid"],
                    zeroline=False,
                ),
                yaxis=dict(autorange="reversed"),
                height=390,
                margin=dict(l=52, r=36, t=24, b=48),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=palette["text"]),
                showlegend=False,
            )
            st.plotly_chart(
                bar_fig,
                theme="streamlit",
                alt="Horizontal bar chart comparing Ringgit portfolio allocations against ASB, SSPN, and GO+ statutory limits",
            )
            if off_scale_notes:
                st.caption(
                    "Limits well above current capital scale (automatically satisfied): "
                    + " · ".join(off_scale_notes)
                )

    with st.container(border=True):
        st.subheader("Instrument-level allocation detail", icon=":material/table_view:")
        detail_df = pd.DataFrame(
            {
                "Instrument": [f"{a} — {INSTRUMENTS[a]['full_name']}" for a in ASSET_LABELS],
                "Weight": comp_w * 100.0,
                "Allocation (RM)": alloc_rm,
                "Base Yield (% p.a.)": RETURNS * 100.0,
                "Liquidity": LIQUIDITY,
                "Zakat": [
                    ["Zakatable"] if a in ZAKAT_ELIGIBLE_ASSETS else ["Excluded"]
                    for a in ASSET_LABELS
                ],
            }
        )
        st.dataframe(
            detail_df,
            hide_index=True,
            alt="Detailed breakdown of TOPSIS portfolio weights, Ringgit allocations, base yields, liquidity, and Zakat status",
            column_config={
                "Instrument": st.column_config.TextColumn("Instrument", pinned=True),
                "Weight": st.column_config.ProgressColumn(
                    "Portfolio weight", min_value=0.0, max_value=100.0, format="%.2f%%"
                ),
                "Allocation (RM)": st.column_config.NumberColumn(
                    "Allocation", format="RM %,.2f"
                ),
                "Base Yield (% p.a.)": st.column_config.NumberColumn(
                    "Base yield", format="%.2f%%"
                ),
                "Liquidity": st.column_config.NumberColumn(
                    "Liquidity score", format="%.2f"
                ),
                "Zakat": st.column_config.MultiselectColumn(
                    "Zakat status",
                    options=["Zakatable", "Excluded"],
                    color=["violet", "gray"],
                ),
            },
        )


# ---------------------------------------------------------------------------
# TAB 3 — Comprehensive Strategy Benchmarking Table
# ---------------------------------------------------------------------------
with tab_compare:
    with st.container(border=True):
        hdr_col, view_col = st.columns([3, 2], vertical_alignment="bottom")
        with hdr_col:
            st.subheader("Strategy comparison table", icon=":material/compare_arrows:")
            st.caption(
                "Compare NSGA-II Pareto anchors against deterministic Rule-Based (AKPK) and Naïve 1/N baselines."
            )
        with view_col:
            table_view = st.segmented_control(
                "Column view",
                options=["Weights & metrics", "Ringgit & metrics", "All columns"],
                default="Weights & metrics",
                label_visibility="collapsed",
                width="stretch",
            )
            if table_view is None:
                table_view = "Weights & metrics"

        def _build_row(
            label: str,
            w: np.ndarray,
            f1: float,
            f2: float,
            tax_rm: float,
            zak_rm: float,
            asb_v: float,
            gop_v: float,
        ) -> dict:
            alloc = w * _C
            feasible = (asb_v < 1e-4) and (gop_v < 1e-4)
            row: dict[str, object] = {"Strategy": label}
            for i, a in enumerate(ASSET_LABELS):
                row[f"w_{a} (%)"] = float(w[i] * 100.0)
                row[f"RM_{a}"] = float(alloc[i])
            row["Net Yield (% p.a.)"] = float(f1 * 100.0)
            row["Liquidity Index"] = float(f2)
            row["Tax Relief (RM)"] = float(tax_rm)
            row["Zakat (RM)"] = float(zak_rm)
            row["Statutory Status"] = ["Feasible"] if feasible else ["Infeasible"]
            return row

        bench_rows = []
        for label, idx in [
            ("NSGA-II Compromise (TOPSIS)", compromise["index"]),
            ("NSGA-II Max Return",          idx_max_ret),
            ("NSGA-II Max Liquidity",       idx_max_liq),
        ]:
            bench_rows.append(
                _build_row(
                    label,
                    result.weights[idx],
                    result.net_returns[idx],
                    result.liquidity_scores[idx],
                    result.tax_relief_rm[idx],
                    result.zakat_rm[idx],
                    result.asb_violations[idx],
                    result.go_plus_violations[idx],
                )
            )

        for label, b in [("Rule-Based (AKPK)", rb), ("Naïve 1/N", ew)]:
            bench_rows.append(
                _build_row(
                    label,
                    b["weights"],
                    b["net_return"],
                    b["liquidity_score"],
                    b["tax_relief_rm"],
                    b["zakat_rm"],
                    b["asb_violation_rm"],
                    b["go_plus_violation_rm"],
                )
            )

        bench_df = pd.DataFrame(bench_rows)
        weight_cols = [f"w_{a} (%)" for a in ASSET_LABELS]
        rm_cols = [f"RM_{a}" for a in ASSET_LABELS]
        metric_cols = [
            "Net Yield (% p.a.)",
            "Liquidity Index",
            "Tax Relief (RM)",
            "Zakat (RM)",
            "Statutory Status",
        ]

        if table_view == "Weights & metrics":
            display_cols = ["Strategy"] + weight_cols + metric_cols
        elif table_view == "Ringgit & metrics":
            display_cols = ["Strategy"] + rm_cols + metric_cols
        else:
            display_cols = ["Strategy"] + weight_cols + rm_cols + metric_cols

        col_cfg: dict[str, object] = {
            "Strategy": st.column_config.TextColumn("Strategy", pinned=True),
            "Net Yield (% p.a.)": st.column_config.NumberColumn(
                "Net yield", format="%.3f%%"
            ),
            "Liquidity Index": st.column_config.ProgressColumn(
                "Liquidity", min_value=0.0, max_value=1.0, format="%.4f"
            ),
            "Tax Relief (RM)": st.column_config.NumberColumn(
                "Tax relief", format="RM %,.2f"
            ),
            "Zakat (RM)": st.column_config.NumberColumn(
                "Zakat", format="RM %,.2f"
            ),
            "Statutory Status": st.column_config.MultiselectColumn(
                "Statutory status",
                options=["Feasible", "Infeasible"],
                color=["green", "red"],
            ),
        }
        for a in ASSET_LABELS:
            col_cfg[f"w_{a} (%)"] = st.column_config.NumberColumn(
                f"{a} (%)", format="%.1f%%"
            )
            col_cfg[f"RM_{a}"] = st.column_config.NumberColumn(
                f"{a} (RM)", format="RM %,.0f"
            )

        st.dataframe(
            bench_df[display_cols],
            hide_index=True,
            column_config=col_cfg,
            alt="Strategy comparison table contrasting NSGA-II Compromise, Max Return, and Max Liquidity portfolios against AKPK Rule-Based and Naive 1/N baselines",
        )

        if not ew["is_feasible"]:
            viol_parts = []
            if ew["go_plus_violation_rm"] > 0:
                viol_parts.append(f"GO+ excess {rm(ew['go_plus_violation_rm'], 0)}")
            if ew["asb_violation_rm"] > 0:
                viol_parts.append(f"ASB excess {rm(ew['asb_violation_rm'], 0)}")
            st.warning(
                "The Naïve 1/N equal-weight baseline violates statutory ceilings under this capital profile: "
                + ", ".join(viol_parts)
                + ".",
                title="Baseline statutory violation detected",
                icon=":material/warning:",
            )


# ---------------------------------------------------------------------------
# TAB 4 — Front Quality Metrics & Data Export
# ---------------------------------------------------------------------------
with tab_quality:
    qcol1, qcol2, qcol3, qcol4 = st.columns(4)
    qcol1.metric(
        "Pareto solutions (K)",
        f"{K}",
        icon=":material/query_stats:",
        border=True,
        height="stretch",
        help="Count of unique non-dominated solutions on the final Pareto front.",
    )
    qcol2.metric(
        "Hypervolume (HV)",
        f"{hv:.6f}",
        icon=":material/analytics:",
        border=True,
        height="stretch",
        help="Area of objective space dominated by the Pareto front. Higher is better.",
    )
    qcol3.metric(
        "Spacing (S)",
        f"{sp:.6f}",
        icon=":material/sliders:",
        border=True,
        height="stretch",
        help="Schott's spacing metric. Lower values indicate a more uniformly distributed front.",
    )
    qcol4.metric(
        "Constraint feasibility (CFR)",
        f"{cfr:.1f}%",
        icon=":material/verified:",
        border=True,
        height="stretch",
        help="Percentage of Pareto-front solutions satisfying all statutory limits.",
    )

    st.space("small")

    with st.container(border=True):
        pareto_df = result.to_dataframe()
        csv_bytes = pareto_df.to_csv(index=False).encode("utf-8")
        export_filename = f"pareto_front_C{int(_C)}_tau{int(_tau * 100)}.csv"

        exp_left, exp_right = st.columns([3, 2], vertical_alignment="center")
        with exp_left:
            st.subheader("Export Pareto front dataset", icon=":material/download:")
            st.caption(
                f"Download all **{K}** non-dominated solutions (`{export_filename}`) with weights, "
                "Ringgit allocations, net yield, liquidity, tax relief, and Zakat."
            )
        with exp_right:
            with st.container(horizontal_alignment="right"):
                st.download_button(
                    label="Export Pareto front CSV",
                    data=csv_bytes,
                    file_name=export_filename,
                    mime="text/csv",
                    type="primary",
                    icon=":material/download:",
                    width="content",
                )

        with st.expander("Preview full Pareto front data", icon=":material/table_view:"):
            preview_df = pareto_df.copy()
            for col_name in ["w_ASB", "w_TH", "w_KWSP", "w_SSPN", "w_GOplus", "Net_Return"]:
                if col_name in preview_df.columns:
                    preview_df[col_name] = preview_df[col_name] * 100.0

            preview_cfg = {
                "w_ASB":           st.column_config.NumberColumn("w_ASB", format="%.2f%%"),
                "w_TH":            st.column_config.NumberColumn("w_TH", format="%.2f%%"),
                "w_KWSP":          st.column_config.NumberColumn("w_KWSP", format="%.2f%%"),
                "w_SSPN":          st.column_config.NumberColumn("w_SSPN", format="%.2f%%"),
                "w_GOplus":        st.column_config.NumberColumn("w_GO+", format="%.2f%%"),
                "RM_ASB":          st.column_config.NumberColumn("RM_ASB", format="RM %,.2f"),
                "RM_TH":           st.column_config.NumberColumn("RM_TH", format="RM %,.2f"),
                "RM_KWSP":         st.column_config.NumberColumn("RM_KWSP", format="RM %,.2f"),
                "RM_SSPN":         st.column_config.NumberColumn("RM_SSPN", format="RM %,.2f"),
                "RM_GOplus":       st.column_config.NumberColumn("RM_GO+", format="RM %,.2f"),
                "Net_Return":      st.column_config.NumberColumn("Net return", format="%.3f%%"),
                "Liquidity_Score": st.column_config.NumberColumn("Liquidity", format="%.4f"),
                "Tax_Relief_RM":   st.column_config.NumberColumn("Tax relief", format="RM %,.2f"),
                "Zakat_RM":        st.column_config.NumberColumn("Zakat", format="RM %,.2f"),
            }
            st.dataframe(
                preview_df,
                hide_index=True,
                column_config=preview_cfg,
                alt="Complete table of non-dominated Pareto front solutions generated by NSGA-II",
            )


# ===========================================================================
# FOOTER
# ===========================================================================

st.space("small")
st.caption(
    "Shariah Portfolio Optimizer · NSGA-II Multi-Objective Framework · "
    "pymoo 0.6 · Streamlit · © 2025 FYP Research"
)
