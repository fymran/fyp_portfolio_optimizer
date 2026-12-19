"""
instruments_guide.py
====================
Visual, low-text guide to the five Malaysian Shariah-compliant retail savings
instruments and statutory rules modeled in this FYP research.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from app.shared import (
    ASSET_LABELS,
    INSTRUMENTS,
    chart_palette,
    render_instrument_logo,
    rm,
)
from src.config import (
    ASB_CEILING,
    GOPLUS_CEILING,
    LIQUIDITY,
    RETURNS,
    SSPN_RELIEF_CAP,
    ZAKAT_NISAB,
    ZAKAT_RATE,
)

# ===========================================================================
# HEADER
# ===========================================================================

st.title("Malaysian Shariah instruments guide", icon=":material/menu_book:")
st.caption(
    "A quick, jargon-free cheat sheet to the 5 Shariah-compliant accounts and "
    "Malaysian rules behind this savings planner."
)

# ===========================================================================
# 3x2 VISUAL BENTO GRID — 5 INSTRUMENT LOGO CARDS + MALAYSIAN RULES CARD
# ===========================================================================

row1_cols = st.columns(3)
row2_cols = st.columns(3)
grid_slots = list(row1_cols) + list(row2_cols)

for slot, idx in zip(grid_slots[:5], range(5)):
    code = ASSET_LABELS[idx]
    info = INSTRUMENTS[code]
    ret_pct = float(RETURNS[idx] * 100.0)
    liq_10 = float(LIQUIDITY[idx] * 10.0)

    with slot.container(border=True, height="stretch"):
        render_instrument_logo(code, width="stretch")
        st.markdown(f"**{info['short_name']}** · :small[{info['full_name']}]")

        with st.container(horizontal=True):
            st.badge(f"{ret_pct:.2f}% / yr", icon=":material/trending_up:", color="primary")
            st.badge(info["access_short"], icon=info["access_icon"], color=info["access_color"])
            st.badge(info["zakat_badge"], color=info["zakat_color"])

        st.caption(info["one_liner"])
        st.space("stretch")
        st.markdown(
            f":material/shield: **{info['cap_label']}**  ·  "
            f":material/water_drop: Access **{liq_10:.0f}/10**"
        )

# 6th card: Malaysian Rules at a Glance
with grid_slots[5].container(border=True, height="stretch"):
    st.subheader("Malaysian rules modeled", icon=":material/verified:")
    st.caption("Every plan automatically respects these real-world local rules:")
    st.markdown(
        f"- **ASB cap:** Up to **{rm(ASB_CEILING, 0)}** per Bumiputera unit holder.\n"
        f"- **TNG GO+ cap:** Up to **{rm(GOPLUS_CEILING, 0)}** e-wallet ceiling.\n"
        f"- **LHDN tax relief:** SSPN deposits up to **{rm(SSPN_RELIEF_CAP, 0)}/yr** reduce income tax.\n"
        f"- **Zakat ({ZAKAT_RATE * 100:.1f}%):** Applies only when total savings ≥ **{rm(ZAKAT_NISAB, 0)}** (Nisab). Tabung Haji & KWSP are excluded."
    )
    st.space("stretch")
    st.badge("Automatically enforced in every plan", icon=":material/check_circle:", color="green")

st.space("small")

# ===========================================================================
# VISUAL TRADE-OFF MAP — "WHY NOT JUST PICK ONE ACCOUNT?"
# ===========================================================================

palette = chart_palette()

with st.container(border=True):
    st.subheader("Why not put all your money in just one account?", icon=":material/balance:")
    st.caption(
        "No single account wins at everything: instant-cash accounts pay lower returns, "
        "while higher-return accounts either lock your money or have RM ceilings."
    )

    fig_map = go.Figure()
    for i, code in enumerate(ASSET_LABELS):
        info = INSTRUMENTS[code]
        fig_map.add_trace(
            go.Scatter(
                x=[float(LIQUIDITY[i] * 10.0)],
                y=[float(RETURNS[i] * 100.0)],
                mode="markers+text",
                name=info["short_name"],
                text=[f"  {info['short_name']}"],
                textposition="middle right" if LIQUIDITY[i] < 0.85 else "middle left",
                textfont=dict(size=13, color=palette["text"]),
                marker=dict(
                    size=22,
                    color=palette["assets"][i],
                    line=dict(color=palette["outline"], width=2),
                ),
                hovertemplate=(
                    f"<b>{info['short_name']} ({info['full_name']})</b><br>"
                    f"Expected return: {RETURNS[i] * 100:.2f}% / yr<br>"
                    f"Cash access: {LIQUIDITY[i] * 10:.0f} / 10 ({info['access_label']})<br>"
                    f"Rule: {info['cap_label']}<br>"
                    f"Zakat: {info['zakat_label']}<extra></extra>"
                ),
            )
        )

    fig_map.update_layout(
        xaxis=dict(
            title="How easy it is to withdraw cash (0 = locked · 10 = instant)",
            range=[0.0, 11.2],
            gridcolor=palette["grid"],
            zeroline=False,
        ),
        yaxis=dict(
            title="Expected yearly return (% p.a., before tax & Zakat)",
            range=[2.0, 6.6],
            gridcolor=palette["grid"],
            zeroline=False,
        ),
        showlegend=False,
        height=350,
        margin=dict(l=60, r=24, t=18, b=52),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=palette["text"]),
        hoverlabel=dict(
            bgcolor=palette["hover_bg"],
            bordercolor=palette["hover_bd"],
            font=dict(color=palette["text"], size=12),
        ),
    )
    st.plotly_chart(
        fig_map,
        theme="streamlit",
        alt="Scatter map comparing expected yearly return against cash withdrawal ease for ASB, Tabung Haji, KWSP, SSPN, and TNG GO+",
    )

st.space("small")

# ===========================================================================
# CALL TO ACTION FOOTER
# ===========================================================================

cta1, cta2 = st.columns([3, 2], vertical_alignment="center")
with cta1:
    st.caption(
        "Ready to test with your own savings? Try the **Simple Planner**, or inspect the "
        "multi-objective NSGA-II engine in **Technical Lab**."
    )
with cta2:
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Open Simple Planner", type="primary", icon=":material/savings:", width="content"):
            st.switch_page("app_pages/simple_planner.py")
        if st.button("Open Technical Lab", icon=":material/science:", width="content"):
            st.switch_page("app_pages/technical_lab.py")
