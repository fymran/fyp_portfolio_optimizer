"""
simple_planner.py
=================
Friendly, jargon-free Malaysian Shariah savings planner for everyday users
with little to no background in computer science, optimization, or finance.

Uses the exact same underlying NSGA-II + TOPSIS optimization engine and
statutory rules as Technical Lab, translated into plain Ringgit amounts,
instrument logos, and simple visual cues.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app.shared import (
    ASSET_LABELS,
    GOAL_PRESETS,
    INSTRUMENTS,
    apply_preset_to_state,
    chart_palette,
    execute_and_store_optimization,
    explain_allocation,
    is_run_stale,
    liquidity_to_plain_label,
    pct,
    render_instrument_logo,
    rm,
    suggest_tax_rate,
)
from src.config import RETURNS, SSPN_RELIEF_CAP
from src.evaluation.metrics import extract_compromise_solution
from src.optimization.engine import OptimizationResult

# ── Helpers for syncing Simple Planner controls with shared state ──────────

_SAMPLE_PROFILES = [
    ("Fresh Grad · RM 5k",     "Aiman (Student / B40)",          ":material/school:"),
    ("Working Adult · RM 35k", "Farah (Executive / M40)",        ":material/work:"),
    ("High Saver · RM 450k",   "Encik Razak (Senior Mgr / T20)", ":material/workspace_premium:"),
]


def _closest_goal_label(w_liq: float) -> str:
    if w_liq <= 0.32:
        return "Grow faster"
    if w_liq >= 0.68:
        return "Easy cash"
    return "Balanced"


def _seed_sp_widgets() -> None:
    """Seed Simple Planner widget keys from canonical shared state when absent."""
    st.session_state.setdefault("sp_capital", float(st.session_state["capital"]))
    st.session_state.setdefault("sp_income", float(st.session_state["monthly_income"]))
    st.session_state.setdefault("sp_tau_override", float(st.session_state["tau_pct"]))
    st.session_state.setdefault("sp_nisab_override", float(st.session_state["nisab"]))
    st.session_state.setdefault("sp_goal", _closest_goal_label(float(st.session_state["w_liq"])))


def _pick_sample(preset_label: str) -> None:
    apply_preset_to_state(preset_label)
    st.session_state["sp_capital"] = float(st.session_state["capital"])
    st.session_state["sp_income"] = float(st.session_state["monthly_income"])
    st.session_state["sp_tau_override"] = float(st.session_state["tau_pct"])
    st.session_state["_auto_run"] = True


def _on_sp_capital_change() -> None:
    st.session_state["capital"] = float(st.session_state["sp_capital"])
    st.session_state["preset_key"] = "Custom input"


def _on_sp_income_change() -> None:
    inc = float(st.session_state["sp_income"])
    st.session_state["monthly_income"] = inc
    est_tau = round(suggest_tax_rate(inc) * 100.0, 1)
    st.session_state["tau_pct"] = est_tau
    st.session_state["sp_tau_override"] = est_tau
    st.session_state["preset_key"] = "Custom input"


def _on_sp_goal_change() -> None:
    picked = st.session_state.get("sp_goal")
    if picked in GOAL_PRESETS:
        st.session_state["simple_goal"] = picked
        st.session_state["w_liq"] = GOAL_PRESETS[picked]["w_liq"]


def _on_sp_override_change() -> None:
    st.session_state["tau_pct"] = float(st.session_state["sp_tau_override"])
    st.session_state["nisab"] = float(st.session_state["sp_nisab_override"])


_seed_sp_widgets()


# ===========================================================================
# HEADER
# ===========================================================================

st.title("Smart Shariah savings planner", icon=":material/savings:")
st.caption(
    "See exactly how much Ringgit to place in each Malaysian Shariah account — "
    "balancing yearly profit, easy cash access, tax savings, and Zakat compliance."
)

# ===========================================================================
# SIMPLE 3-STEP INPUT CARD (Above the fold, zero sidebar)
# ===========================================================================

with st.container(border=True):
    # Quick sample profiles strip
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("**Quick examples:**")
        for btn_label, preset_key, icon in _SAMPLE_PROFILES:
            st.button(
                btn_label,
                key=f"sp_sample_{preset_key}",
                icon=icon,
                type="secondary",
                on_click=_pick_sample,
                args=(preset_key,),
                help=f"Load {preset_key} and build plan immediately.",
            )

    # Main 4-column input row
    c_cap, c_inc, c_goal, c_btn = st.columns([1.4, 1.4, 2.0, 1.3], vertical_alignment="bottom")

    with c_cap:
        st.number_input(
            "Total savings to invest (RM)",
            min_value=1_000.0,
            max_value=1_000_000.0,
            step=1_000.0,
            format="%.0f",
            key="sp_capital",
            on_change=_on_sp_capital_change,
            help="How much money you want to split across your Shariah accounts.",
        )

    with c_inc:
        st.number_input(
            "Monthly income (RM)",
            min_value=0.0,
            max_value=100_000.0,
            step=100.0,
            format="%.0f",
            key="sp_income",
            on_change=_on_sp_income_change,
            help="Used automatically to estimate your Malaysian LHDN income-tax bracket.",
        )

    with c_goal:
        selected_goal = st.segmented_control(
            "What matters more to you?",
            options=list(GOAL_PRESETS.keys()),
            key="sp_goal",
            on_change=_on_sp_goal_change,
            width="stretch",
            help="Switch between higher yearly profit and easier emergency cash withdrawals — updates instantly.",
        )
        if selected_goal is None:
            selected_goal = _closest_goal_label(float(st.session_state["w_liq"]))

    with c_btn:
        run_clicked = st.button(
            "Show my plan",
            type="primary",
            icon=":material/auto_awesome:",
            width="stretch",
            key="sp_run_btn",
        )

    # Compact footer row inside input card: auto tax/Zakat note + subtle fine-tune popover
    info_col, pop_col = st.columns([4, 1], vertical_alignment="center")
    with info_col:
        st.caption(
            f"{GOAL_PRESETS[selected_goal]['caption']}  ·  "
            f"Est. tax bracket: **{st.session_state['tau_pct']:.1f}%** · "
            f"Zakat threshold: **{rm(st.session_state['nisab'], 0)}**"
        )
    with pop_col:
        with st.container(horizontal_alignment="right"):
            with st.popover("Adjust tax / Zakat", icon=":material/tune:"):
                st.caption("Optional overrides for your personal LHDN rate or Zakat Nisab.")
                st.slider(
                    "Tax bracket (%)",
                    min_value=0.0,
                    max_value=30.0,
                    step=0.5,
                    key="sp_tau_override",
                    on_change=_on_sp_override_change,
                )
                st.number_input(
                    "Zakat Nisab threshold (RM)",
                    min_value=1_000.0,
                    max_value=100_000.0,
                    step=500.0,
                    format="%.0f",
                    key="sp_nisab_override",
                    on_change=_on_sp_override_change,
                )


# ===========================================================================
# AUTO-RUN ON FIRST VISIT OR ON CLICK
# ===========================================================================

should_run = (
    run_clicked
    or bool(st.session_state.pop("_auto_run", False))
    or (st.session_state["opt_data"] is None)
)

if should_run:
    with st.spinner("Finding the smartest Shariah savings mix for you…"):
        execute_and_store_optimization()


# ===========================================================================
# UNPACK RESULT & TRANSLATE INTO PLAIN ENGLISH
# ===========================================================================

data = st.session_state["opt_data"]
result: OptimizationResult = data["result"]
ew = data["ew"]
rb = data["rb"]
params = st.session_state["opt_params"]

_C = float(params["capital"])
_tau = float(params["tau"])
_nisab = float(params["nisab"])
w_liq = float(st.session_state["w_liq"])
w_ret = 1.0 - w_liq

compromise = extract_compromise_solution(result, weights_preference=(w_ret, w_liq))
comp_w = compromise["weights"]
comp_f1 = compromise["net_return"]
comp_f2 = compromise["liquidity_score"]
comp_tax = compromise["tax_relief_rm"]
comp_zak = compromise["zakat_rm"]
comp_alloc = comp_w * _C

comp_asb_v = float(result.asb_violations[compromise["index"]])
comp_gop_v = float(result.go_plus_violations[compromise["index"]])
comp_feasible = (comp_asb_v < 1e-4) and (comp_gop_v < 1e-4)

yearly_profit_rm = comp_f1 * _C
ew_profit_rm = ew["net_return"] * _C
profit_gain_vs_ew = yearly_profit_rm - ew_profit_rm
access_label, access_color = liquidity_to_plain_label(comp_f2)

if is_run_stale():
    st.info(
        "You updated your savings, income, or tax details — click **Show my plan** above to refresh the amounts.",
        icon=":material/tips_and_updates:",
    )


# ===========================================================================
# HERO OUTCOME STRIP (3 Plain-English Summary Cards)
# ===========================================================================

m1, m2, m3 = st.columns(3)

m1.metric(
    "Estimated yearly profit (after tax & Zakat)",
    f"+{rm(yearly_profit_rm, 0)} / yr",
    delta=0 if abs(profit_gain_vs_ew) < 1.0 else f"{profit_gain_vs_ew:+,.0f} RM",
    delta_description="vs. equal split" if abs(profit_gain_vs_ew) >= 1.0 else "same as equal split",
    icon=":material/paid:",
    border=True,
    height="stretch",
    help=f"Equivalent to {comp_f1 * 100:.2f}% net annual return on {rm(_C, 0)}.",
)

m2.metric(
    "Cash withdrawal ease",
    access_label,
    delta=f"{comp_f2 * 10.0:.1f} / 10 access score",
    delta_color=access_color,
    delta_arrow="off",
    icon=":material/water_drop:",
    border=True,
    height="stretch",
    help="Higher scores mean more of your money sits in accounts you can withdraw from quickly.",
)

zakat_summary = (
    "Zakat exempt (< Nisab)" if _C < _nisab else f"Zakat: {rm(comp_zak, 0)} / yr"
)
m3.metric(
    "Tax relief & Zakat check",
    f"{rm(comp_tax, 0)} tax saved" if comp_tax > 0 else "RM 0 tax relief",
    delta=f"{zakat_summary} · {'All limits OK' if comp_feasible else 'Check limits'}",
    delta_color="green" if comp_feasible else "red",
    delta_arrow="off",
    icon=":material/verified:",
    border=True,
    height="stretch",
    help="Includes LHDN SSPN education tax relief (up to RM 8,000 × tax rate) and 2.5% Zakat when capital ≥ Nisab.",
)

st.space("small")


# ===========================================================================
# 5 INSTRUMENT LOGO CARDS — "WHERE TO PUT YOUR MONEY"
# ===========================================================================

with st.container(horizontal=True, vertical_alignment="center"):
    st.subheader(f"Where to put your {rm(_C, 0)}", icon=":material/account_balance_wallet:")
    st.badge(f"Goal: {selected_goal}", color="primary")
    if comp_feasible:
        st.badge("100% within Malaysian limits", icon=":material/check_circle:", color="green")

# Sort instruments by Ringgit allocation descending so primary accounts come first
order = np.argsort(-comp_alloc)
card_cols = st.columns(5)

for col, idx in zip(card_cols, order):
    code = ASSET_LABELS[idx]
    info = INSTRUMENTS[code]
    amt = float(comp_alloc[idx])
    wt = float(comp_w[idx])
    base_ret = float(RETURNS[idx])
    reason = explain_allocation(code, amt, wt, _C, _tau, _nisab)

    with col.container(border=True, height="stretch"):
        render_instrument_logo(code, width="stretch")
        st.badge(info["role_tag"], color=info["role_color"])

        if amt >= 10.0:
            st.markdown(f"### {rm(amt, 0)}")
            st.caption(f"**{wt * 100:.1f}%** of your savings")
        else:
            st.markdown("### RM 0")
            st.caption("0% · Not needed here")

        st.progress(min(1.0, max(0.0, wt)))
        st.markdown(
            f":material/trending_up: **{base_ret * 100:.2f}%**/yr · "
            f"{info['access_icon']} {info['access_short']}"
        )
        st.space("stretch")
        st.caption(reason)

st.space("small")


# ===========================================================================
# VISUAL MONEY BAR + SIMPLE COMPARISON VS EQUAL SPLIT
# ===========================================================================

palette = chart_palette()

with st.container(border=True):
    st.subheader("Your savings split at a glance", icon=":material/pie_chart:")

    fig_strip = go.Figure()
    for i, idx in enumerate(order):
        wt_pct = float(comp_w[idx] * 100.0)
        if wt_pct < 0.5:
            continue
        code = ASSET_LABELS[idx]
        short = INSTRUMENTS[code]["short_name"]
        amt = float(comp_alloc[idx])
        fig_strip.add_trace(
            go.Bar(
                y=["Your plan"],
                x=[wt_pct],
                orientation="h",
                name=short,
                marker=dict(color=palette["assets"][idx], line=dict(color=palette["outline"], width=1.5)),
                text=[f"{short} · {wt_pct:.0f}%" if wt_pct >= 11.0 else ""],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#FFFFFF", size=12),
                hovertemplate=(
                    f"<b>{short}</b><br>"
                    f"Put in: {rm(amt, 0)} ({wt_pct:.1f}%)<br>"
                    f"Base return: {RETURNS[idx] * 100:.2f}% / yr<extra></extra>"
                ),
            )
        )

    fig_strip.update_layout(
        barmode="stack",
        height=105,
        margin=dict(l=8, r=8, t=8, b=34),
        xaxis=dict(range=[0, 100], visible=False),
        yaxis=dict(visible=False),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.12,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=palette["text"]),
    )
    st.plotly_chart(
        fig_strip,
        theme="streamlit",
        alt="Horizontal stacked bar showing the percentage split of your savings across Malaysian Shariah instruments",
    )

    # Plain-English comparison vs naive 20% equal split
    cmp_left, cmp_right = st.columns(2)
    with cmp_left:
        if profit_gain_vs_ew >= 5.0:
            st.success(
                f"Earns **{rm(profit_gain_vs_ew, 0)} more per year** than splitting equally (20% in each account).",
                icon=":material/trending_up:",
            )
        else:
            st.info(
                f"Gives **{comp_f2 * 10:.1f}/10 cash access** while staying 100% within all Malaysian statutory caps.",
                icon=":material/verified:",
            )
    with cmp_right:
        if not ew["is_feasible"]:
            issues = []
            if ew["go_plus_violation_rm"] > 0:
                issues.append(f"TNG GO+ over RM 20k cap by {rm(ew['go_plus_violation_rm'], 0)}")
            if ew["asb_violation_rm"] > 0:
                issues.append(f"ASB over RM 300k cap by {rm(ew['asb_violation_rm'], 0)}")
            st.warning(
                "Splitting equally breaks Malaysian account limits (" + "; ".join(issues) + "). "
                "Your smart plan automatically keeps every account compliant.",
                icon=":material/gpp_good:",
            )
        else:
            st.caption(
                f"**Comparison:** Equal 20% split earns {rm(ew_profit_rm, 0)}/yr "
                f"({ew['liquidity_score'] * 10:.1f}/10 cash access) · "
                f"AKPK rule-of-thumb earns {rm(rb['net_return'] * _C, 0)}/yr "
                f"({rb['liquidity_score'] * 10:.1f}/10 cash access)."
            )


# ===========================================================================
# 30-SECOND GIST OF THE RESEARCH + NAVIGATION BRIDGE
# ===========================================================================

with st.expander("How does this tool choose my split? (30-second overview)", icon=":material/lightbulb:"):
    s1, s2, s3 = st.columns(3)
    with s1.container(border=True, height="stretch"):
        st.markdown("**:material/gpp_good: 1. Applies Malaysian rules**")
        st.caption(
            "Automatically enforces ASB (RM 300k) and TNG GO+ (RM 20k) limits, "
            "LHDN SSPN tax relief (up to RM 8k/yr), and 2.5% Zakat when above RM 25k."
        )
    with s2.container(border=True, height="stretch"):
        st.markdown("**:material/auto_awesome: 2. Tests thousands of mixes**")
        st.caption(
            "An intelligent evolutionary algorithm tests thousands of savings splits "
            "to discover the best return-vs-cash-access combinations."
        )
    with s3.container(border=True, height="stretch"):
        st.markdown("**:material/touch_app: 3. Matches your goal**")
        st.caption(
            "Pick Grow faster, Balanced, or Easy cash above and it immediately selects "
            "the best compliant split for your lifestyle."
        )

st.space("small")
nav_left, nav_right = st.columns([3, 2], vertical_alignment="center")
with nav_left:
    st.caption(
        "Shariah Portfolio Optimizer · Powered by NSGA-II Multi-Objective Research · © 2025 FYP"
    )
with nav_right:
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("View instruments guide", icon=":material/menu_book:", width="content"):
            st.switch_page("app_pages/instruments_guide.py")
        if st.button("Open Technical Lab", icon=":material/science:", width="content"):
            st.switch_page("app_pages/technical_lab.py")
