"""
shared.py
=========
Shared state helpers, cached NSGA-II execution, theme-aware palettes,
friendly plain-English translators, and instrument logo loading for all
pages of the Shariah-compliant portfolio optimizer.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path regardless of launch working directory
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

from src.baselines.equal_weight import evaluate_equal_weight
from src.baselines.rule_based import evaluate_rule_based
from src.config import (
    ASB_CEILING,
    ASSETS,
    GOPLUS_CEILING,
    LIQUIDITY,
    RETURNS,
    SSPN_RELIEF_CAP,
    ZAKAT_ELIGIBLE_ASSETS,
    ZAKAT_NISAB,
)
from src.optimization.engine import OptimizationResult, run_nsga2
from src.optimization.problem import ShariahPortfolioProblem

# ── Paths ──────────────────────────────────────────────────────────────────
APP_DIR = Path(__file__).resolve().parent
LOGOS_DIR = APP_DIR / "assets" / "logos"

# ── Asset metadata (plain-English + technical) ─────────────────────────────
ASSET_LABELS: list[str] = list(ASSETS)

INSTRUMENTS: dict[str, dict[str, Any]] = {
    "ASB": {
        "code":         "ASB",
        "short_name":   "ASB",
        "full_name":    "Amanah Saham Bumiputera",
        "role_tag":     "Steady high return",
        "role_color":   "green",
        "access_label": "Easy (1–3 days)",
        "access_short": "Easy access",
        "access_color": "green",
        "access_icon":  ":material/schedule:",
        "zakat_label":  "2.5% Zakat applies",
        "zakat_badge":  "Zakatable (2.5%)",
        "zakat_color":  "violet",
        "cap_label":    f"Max RM {ASB_CEILING:,.0f}",
        "one_liner":    "Government-backed fixed-price unit trust with strong, steady annual dividends.",
        "brand_bg":     "#0B4F9C",
        "brand_accent": "#F59E0B",
        "logo_aliases": ["asb", "asnb"],
    },
    "TH": {
        "code":         "TH",
        "short_name":   "Tabung Haji",
        "full_name":    "Lembaga Tabung Haji",
        "role_tag":     "Zakat already paid",
        "role_color":   "primary",
        "access_label": "Easy (with notice)",
        "access_short": "Easy access",
        "access_color": "green",
        "access_icon":  ":material/schedule:",
        "zakat_label":  "Zakat paid by TH",
        "zakat_badge":  "Zakat paid internally",
        "zakat_color":  "gray",
        "cap_label":    "No account ceiling",
        "one_liner":    "Islamic pilgrimage savings fund — Tabung Haji pays your Zakat automatically before distributing profit.",
        "brand_bg":     "#047857",
        "brand_accent": "#34D399",
        "logo_aliases": ["th", "tabung_haji", "tabunghaji"],
    },
    "KWSP": {
        "code":         "KWSP",
        "short_name":   "KWSP (EPF)",
        "full_name":    "Kumpulan Wang Simpanan Pekerja",
        "role_tag":     "Long-term growth",
        "role_color":   "orange",
        "access_label": "Locked (retirement)",
        "access_short": "Long-term lock",
        "access_color": "orange",
        "access_icon":  ":material/lock:",
        "zakat_label":  "Exempt until withdrawal",
        "zakat_badge":  "Zakat deferred",
        "zakat_color":  "gray",
        "cap_label":    "No account ceiling",
        "one_liner":    "Malaysia's Shariah retirement fund — high long-term dividend, best for money you won't need soon.",
        "brand_bg":     "#1E3A8A",
        "brand_accent": "#EF4444",
        "logo_aliases": ["kwsp", "epf"],
    },
    "SSPN": {
        "code":         "SSPN",
        "short_name":   "SSPN-i",
        "full_name":    "Skim Simpanan Pendidikan Nasional",
        "role_tag":     "Tax relief + education",
        "role_color":   "violet",
        "access_label": "Moderate access",
        "access_short": "Education fund",
        "access_color": "yellow",
        "access_icon":  ":material/school:",
        "zakat_label":  "2.5% Zakat applies",
        "zakat_badge":  "Zakatable (2.5%)",
        "zakat_color":  "violet",
        "cap_label":    f"Tax relief up to RM {SSPN_RELIEF_CAP:,.0f}/yr",
        "one_liner":    "National education savings scheme offering LHDN income-tax relief on deposits up to RM 8,000 a year.",
        "brand_bg":     "#6D28D9",
        "brand_accent": "#2DD4BF",
        "logo_aliases": ["sspn", "ptptn", "sspni", "sspn_i"],
    },
    "GO+": {
        "code":         "GO+",
        "short_name":   "TNG GO+",
        "full_name":    "Touch 'n Go eWallet GO+",
        "role_tag":     "Instant daily cash",
        "role_color":   "blue",
        "access_label": "Instant (24/7)",
        "access_short": "Instant cash",
        "access_color": "blue",
        "access_icon":  ":material/bolt:",
        "zakat_label":  "2.5% Zakat applies",
        "zakat_badge":  "Zakatable (2.5%)",
        "zakat_color":  "violet",
        "cap_label":    f"Max RM {GOPLUS_CEILING:,.0f} wallet",
        "one_liner":    "Shariah money-market e-wallet giving daily returns with instant cash-out for emergencies.",
        "brand_bg":     "#0284C7",
        "brand_accent": "#FACC15",
        "logo_aliases": ["goplus", "go+", "go_plus", "tng", "tng_goplus", "tng_go+"],
    },
}

# Benchmark personas registry mapping UI labels -> (PERSONAS key, capital, tau, monthly_income)
PERSONA_META: dict[str, tuple[str, float, float, float] | None] = {
    "Custom input":                   None,
    "Aiman (Student / B40)":          ("Aiman",       5_000.0,   0.00, 1_200.0),
    "Farah (Executive / M40)":        ("Farah",       35_000.0,  0.06, 4_500.0),
    "Encik Razak (Senior Mgr / T20)": ("Encik Razak", 450_000.0, 0.25, 18_000.0),
}

# Friendly goal presets for Simple Planner -> TOPSIS liquidity weight w_L
GOAL_PRESETS: dict[str, dict[str, Any]] = {
    "Grow faster": {
        "w_liq": 0.15,
        "caption": "Prioritises higher yearly profit; accepts locking more savings long-term.",
    },
    "Balanced": {
        "w_liq": 0.50,
        "caption": "Balances strong yearly returns with comfortable emergency cash access.",
    },
    "Easy cash": {
        "w_liq": 0.85,
        "caption": "Prioritises fast, flexible withdrawals whenever you need cash.",
    },
}

# Malaysian LHDN resident individual marginal tax brackets (YA 2023–2025, chargeable income)
_LHDN_BRACKETS = [
    (5_000,        0.00),
    (20_000,       0.01),
    (35_000,       0.03),
    (50_000,       0.06),
    (70_000,       0.11),
    (100_000,      0.19),
    (400_000,      0.25),
    (600_000,      0.26),
    (2_000_000,    0.28),
    (float("inf"), 0.30),
]

# Standard resident reliefs deducted before chargeable-income bracket lookup
_LHDN_INDIVIDUAL_RELIEF: float = 9_000.0
_LHDN_EPF_CONTRIBUTION_RATE: float = 0.11
_LHDN_EPF_RELIEF_CAP: float = 4_000.0


def suggest_tax_rate(monthly_income: float) -> float:
    """Return the estimated LHDN YA 2023–2025 marginal rate from monthly gross income.

    Deducts the mandatory RM 9,000 individual relief and statutory EPF relief
    (11% of annual gross income, capped at RM 4,000) to approximate chargeable
    income prior to applying the progressive LHDN resident tax schedule.
    """
    annual_gross = max(0.0, float(monthly_income) * 12.0)
    epf_relief = min(annual_gross * _LHDN_EPF_CONTRIBUTION_RATE, _LHDN_EPF_RELIEF_CAP)
    chargeable_income = max(0.0, annual_gross - _LHDN_INDIVIDUAL_RELIEF - epf_relief)
    for ceiling, rate in _LHDN_BRACKETS:
        if chargeable_income <= ceiling:
            return rate
    return 0.30


def pct(x: float, dp: int = 3) -> str:
    return f"{x * 100:.{dp}f}%"


def rm(x: float, dp: int = 2) -> str:
    return f"RM {x:,.{dp}f}"


def is_dark_mode() -> bool:
    """Detect whether the active Streamlit theme is dark."""
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def chart_palette() -> dict[str, Any]:
    """Return theme-aware colors for Plotly charts."""
    dark = is_dark_mode()
    return {
        "text":        "#F1F5F9" if dark else "#0F172A",
        "muted":       "#94A3B8" if dark else "#475569",
        "grid":        "rgba(148, 163, 184, 0.16)" if dark else "rgba(15, 23, 42, 0.08)",
        "pareto":      "#10B981" if dark else "#047857",
        "pareto_fill": "rgba(16, 185, 129, 0.10)" if dark else "rgba(4, 120, 87, 0.08)",
        "compromise":  "#FBBF24" if dark else "#D97706",
        "akpk":        "#38BDF8" if dark else "#0284C7",
        "naive":       "#FB7185" if dark else "#DC2626",
        "limit":       "#F87171" if dark else "#DC2626",
        "outline":     "#0B1120" if dark else "#FFFFFF",
        "hover_bg":    "#111B2E" if dark else "#FFFFFF",
        "hover_bd":    "#334155" if dark else "#CBD5E1",
        "assets": (
            ["#10B981", "#38BDF8", "#FBBF24", "#A78BFA", "#FB7185"]
            if dark
            else ["#047857", "#0284C7", "#D97706", "#7C3AED", "#E11D48"]
        ),
    }


# ── Logo discovery & uniform rendering ─────────────────────────────────────

_LOGO_EXTS = (".png", ".svg", ".webp", ".jpg", ".jpeg")


def find_logo_file(code: str) -> Path | None:
    """Search app/assets/logos/ for an official logo matching the instrument code."""
    if not LOGOS_DIR.is_dir():
        return None
    aliases = [a.lower() for a in INSTRUMENTS[code]["logo_aliases"]]
    files_by_stem: dict[str, list[Path]] = {}
    for entry in LOGOS_DIR.iterdir():
        if entry.is_file() and entry.suffix.lower() in _LOGO_EXTS:
            files_by_stem.setdefault(entry.stem.lower(), []).append(entry)

    for alias in aliases:
        matches = files_by_stem.get(alias)
        if matches:
            # Prefer extension priority: .png > .svg > .webp > .jpg > .jpeg
            matches.sort(key=lambda p: _LOGO_EXTS.index(p.suffix.lower()))
            return matches[0]
    return None


@st.cache_data(show_spinner=False, max_entries=20)
def _load_padded_raster_logo(path_str: str, mtime: float) -> Image.Image:
    """Place an official raster logo onto a uniform rounded light pill canvas.

    This ensures every instrument card has identical logo height and keeps
    dark-ink official logos legible in both Light and Dark themes.
    """
    _ = mtime  # Included in cache key so replacing a logo file hot-reloads cleanly
    canvas_w, canvas_h = 260, 96
    pad_x, pad_y = 22, 14

    src = Image.open(path_str).convert("RGBA")
    # Trim excess fully-transparent outer margin if present
    bbox = src.getbbox()
    if bbox:
        src = src.crop(bbox)

    max_w = canvas_w - 2 * pad_x
    max_h = canvas_h - 2 * pad_y
    src.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

    # Rounded clean white card background with subtle slate hairline border
    bg = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(bg)
    draw.rounded_rectangle(
        [(1, 1), (canvas_w - 2, canvas_h - 2)],
        radius=16,
        fill=(255, 255, 255, 255),
        outline=(226, 232, 240, 255),
        width=2,
    )

    x_off = (canvas_w - src.width) // 2
    y_off = (canvas_h - src.height) // 2
    bg.alpha_composite(src, dest=(x_off, y_off))
    return bg


def _fallback_svg_logo(code: str) -> str:
    """Return a clean uniform SVG emblem pill used until official logos are added."""
    info = INSTRUMENTS[code]
    bg = info["brand_bg"]
    accent = info["brand_accent"]
    short = info["short_name"]
    sub = {
        "ASB":  "ASNB UNIT TRUST",
        "TH":   "ISLAMIC SAVINGS",
        "KWSP": "RETIREMENT FUND",
        "SSPN": "PTPTN EDUCATION",
        "GO+":  "TNG EWALLET",
    }[code]
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 96">'
        f'<rect x="1" y="1" width="258" height="94" rx="16" fill="{bg}"/>'
        f'<circle cx="232" cy="22" r="28" fill="{accent}" fill-opacity="0.22"/>'
        f'<rect x="18" y="22" width="6" height="52" rx="3" fill="{accent}"/>'
        f'<text x="36" y="52" fill="#FFFFFF" font-family="Inter, Segoe UI, sans-serif" '
        f'font-size="24" font-weight="700">{short}</text>'
        f'<text x="36" y="72" fill="#E2E8F0" font-family="Inter, Segoe UI, sans-serif" '
        f'font-size="10.5" font-weight="600" letter-spacing="1">{sub}</text>'
        "</svg>"
    )


def render_instrument_logo(code: str, width: int | str = "stretch") -> None:
    """Display the instrument's official logo (if dropped in app/assets/logos/) or fallback emblem."""
    info = INSTRUMENTS[code]
    logo_path = find_logo_file(code)
    alt_text = f"{info['full_name']} ({info['short_name']}) logo"

    if logo_path is not None:
        if logo_path.suffix.lower() == ".svg":
            svg_text = logo_path.read_text(encoding="utf-8")
            st.image(svg_text, width=width, alt=alt_text)
        else:
            img = _load_padded_raster_logo(str(logo_path), logo_path.stat().st_mtime)
            st.image(img, width=width, alt=alt_text)
    else:
        st.image(_fallback_svg_logo(code), width=width, alt=alt_text)


# ── Cached optimization engine ─────────────────────────────────────────────

@st.cache_data(show_spinner=False, max_entries=32)
def run_cached(
    capital: float,
    tau: float,
    pop_size: int,
    n_gen: int,
    seed: int,
    nisab: float,
) -> dict[str, Any]:
    """Run NSGA-II and both deterministic baselines; return plain dict."""
    prob = ShariahPortfolioProblem(
        capital=capital, marginal_tax_rate=tau, nisab=nisab
    )
    result = run_nsga2(
        prob, pop_size=pop_size, n_gen=n_gen, seed=seed, verbose=False
    )
    ew = evaluate_equal_weight(capital, tau, nisab=nisab)
    rb = evaluate_rule_based(capital, tau, nisab=nisab)
    return {"result": result, "ew": ew, "rb": rb}


# ── Plain-English translators for non-technical users ──────────────────────

def liquidity_to_plain_label(f2: float) -> tuple[str, str]:
    """Translate aggregate liquidity score f2 in [0, 1] into plain English + badge color."""
    if f2 >= 0.78:
        return "Instant & flexible", "blue"
    if f2 >= 0.58:
        return "Easy access", "green"
    if f2 >= 0.35:
        return "Balanced access", "primary"
    return "Long-term focused", "orange"


def explain_allocation(
    code: str,
    amount_rm: float,
    weight: float,
    capital: float,
    tau: float,
    nisab: float,
) -> str:
    """Return a concise 1-line human explanation for why RM X was placed here."""
    if amount_rm < 10.0 or weight < 0.005:
        if code == "SSPN" and tau == 0.0:
            return "Skipped — your tax bracket is 0%, so no extra tax bonus applies."
        if code == "KWSP":
            return "Skipped — prioritizes accounts you can withdraw from more easily."
        if code == "GO+":
            return "Not needed — other accounts already meet your cash-access goal."
        if code == "TH":
            return "Not needed — higher-return accounts fit within your limits."
        return "Small/zero share — other instruments gave a better return-access mix."

    if code == "ASB":
        if amount_rm >= ASB_CEILING * 0.96:
            return "Filled right up to the RM 300,000 ASB statutory limit."
        return "Core growth engine — steady 5.84% return with easy withdrawal."
    if code == "TH":
        if capital >= nisab:
            return "Zakat is already paid by TH — lowers your Zakat drag above RM 25k."
        return "Safe, easy-access Shariah savings buffer."
    if code == "KWSP":
        return "High long-term return (5.61%) with Zakat deferred until retirement."
    if code == "SSPN":
        if tau > 0 and amount_rm >= SSPN_RELIEF_CAP * 0.85:
            return f"Captures up to RM {min(amount_rm, SSPN_RELIEF_CAP) * tau:,.0f} in yearly LHDN tax savings."
        if tau > 0:
            return "Boosts your net return via LHDN education tax relief."
        return "Education savings reserve."
    if code == "GO+":
        if amount_rm >= GOPLUS_CEILING * 0.95:
            return "Filled right up to the RM 20,000 TNG GO+ wallet limit."
        return "Instant 24/7 cash buffer for emergencies."
    return ""


# ── Shared session state initialization ────────────────────────────────────

def init_shared_state() -> None:
    """Initialize shared cross-page state in one place.

    Default profile starts at Farah (RM 35,000, 6% tax) so both the
    Simple Planner and Technical Lab showcase a realistic Malaysian saver
    with active Zakat and SSPN tax relief right away.
    """
    defaults: dict[str, Any] = {
        "opt_data":       None,
        "opt_params":     None,
        "preset_key":     "Farah (Executive / M40)",
        "capital":        35_000.0,
        "monthly_income": 4_500.0,
        "tau_pct":        6.0,
        "nisab":          float(ZAKAT_NISAB),
        "w_liq":          0.50,
        "simple_goal":    "Balanced",
        "pop_size":       100,
        "n_gen":          200,
        "seed":           42,
        "_auto_run":      False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset_to_state(preset_label: str) -> None:
    """Update shared financial parameters from a named persona preset."""
    preset = PERSONA_META.get(preset_label)
    if preset is None:
        return
    _, cap, tau_val, income = preset
    st.session_state["preset_key"] = preset_label
    st.session_state["capital"] = float(cap)
    st.session_state["monthly_income"] = float(income)
    st.session_state["tau_pct"] = round(float(tau_val) * 100.0, 1)


def execute_and_store_optimization() -> None:
    """Run cached NSGA-II using current shared state and store result."""
    cap = float(st.session_state["capital"])
    tau = float(st.session_state["tau_pct"]) / 100.0
    nisab = float(st.session_state["nisab"])
    pop_size = int(st.session_state["pop_size"])
    n_gen = int(st.session_state["n_gen"])
    seed = int(st.session_state["seed"])

    st.session_state["opt_data"] = run_cached(
        capital=cap,
        tau=tau,
        pop_size=pop_size,
        n_gen=n_gen,
        seed=seed,
        nisab=nisab,
    )
    st.session_state["opt_params"] = {
        "preset":   st.session_state["preset_key"],
        "capital":  cap,
        "tau":      tau,
        "nisab":    nisab,
        "pop_size": pop_size,
        "n_gen":    n_gen,
        "seed":     seed,
    }


def is_run_stale() -> bool:
    """Return True if shared financial/GA settings changed since last run."""
    params = st.session_state.get("opt_params")
    if not params:
        return False
    return (
        abs(float(params["capital"]) - float(st.session_state["capital"])) > 1e-6
        or abs(float(params["tau"]) - float(st.session_state["tau_pct"]) / 100.0) > 1e-6
        or abs(float(params["nisab"]) - float(st.session_state["nisab"])) > 1e-6
        or int(params["pop_size"]) != int(st.session_state["pop_size"])
        or int(params["n_gen"]) != int(st.session_state["n_gen"])
        or int(params["seed"]) != int(st.session_state["seed"])
    )
