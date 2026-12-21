"""
build_interactive_presentation.py
=================================
Generates a 100% self-contained, offline-ready, GitHub-Pages-ready interactive
static HTML slide presentation (`docs/index.html`) for the UiTM CS259 FYP:
"Smart Shariah Savings Planner (NSGA-II)".

- Uses 100% verified Pareto fronts, baselines, and generation evolution
  snapshots directly from `src/` (or cached `scratch/deck_real_data.json`).
- Embeds all 5 official Malaysian instrument logos and 3 Retina UI screenshots
  as crisp compact WebP data URIs (zero external image or JS dependencies).
- Aligned 1-to-1 with the 12-slide `FYP_Beginner_Friendly_Presentation.pptx`
  while adding live interactive sliders, strategy showdowns, NSGA-II evolution
  playback, hoverable Pareto frontier inspection, examiner deep-dive modals,
  slide overview grid (G), fullscreen (F), and speaker notes + timer (S).
"""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIG_DIR = ROOT / "figures"
LOGO_DIR = ROOT / "quant_ai_assets" / "deck_logos"
OUT_HTML = ROOT / "docs" / "index.html"
CACHE_JSON = Path(
    r"C:\Users\Hafiy Imran\.gemini\antigravity\brain\f2b15ddf-6581-4d28-8dc9-f9bec82c6261\scratch\deck_real_data.json"
)


def encode_webp_data_uri(img_path: Path, max_size: tuple[int, int], quality: int = 86) -> str:
    """Resize preserving aspect ratio and encode image as inline WebP data URI."""
    im = Image.open(img_path).convert("RGB")
    im.thumbnail(max_size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=quality, method=6)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{b64}"


def load_real_data() -> dict:
    """Load pre-exported NSGA-II dataset or compute live from src/."""
    if CACHE_JSON.is_file():
        return json.loads(CACHE_JSON.read_text(encoding="utf-8"))

    import numpy as np
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.optimize import minimize

    from src.baselines.equal_weight import evaluate_equal_weight
    from src.baselines.rule_based import evaluate_rule_based
    from src.evaluation.metrics import (
        calculate_cfr,
        calculate_hypervolume,
        calculate_spacing,
        extract_compromise_solution,
    )
    from src.evaluation.personas import PERSONAS
    from src.optimization.engine import run_nsga2
    from src.optimization.problem import ShariahPortfolioProblem
    from src.optimization.repair import SimplexRepair

    goal_presets = {
        "Grow faster": {"w_liq": 0.15},
        "Balanced": {"w_liq": 0.50},
        "Easy cash": {"w_liq": 0.85},
    }
    out: dict = {"personas": {}, "evolution": [], "goal_presets": goal_presets}

    for _, persona in PERSONAS.items():
        C, tau = persona.capital, persona.marginal_tax_rate
        prob = ShariahPortfolioProblem(capital=C, marginal_tax_rate=tau)
        res = run_nsga2(prob, pop_size=100, n_gen=200, seed=42, verbose=False)
        rows = [
            {
                "w": [round(float(x), 5) for x in res.weights[k]],
                "rm": [round(float(x), 2) for x in res.allocations_rm[k]],
                "ret": round(float(res.net_returns[k]) * 100.0, 3),
                "net_rm": round(float(res.net_returns[k] * C), 2),
                "liq": round(float(res.liquidity_scores[k]), 4),
                "tax": round(float(res.tax_relief_rm[k]), 2),
                "zakat": round(float(res.zakat_rm[k]), 2),
            }
            for k in range(len(res.net_returns))
        ]

        def pick_idx(w_liq: float) -> int:
            return int(
                extract_compromise_solution(res, weights_preference=(1.0 - w_liq, w_liq))["index"]
            )

        def pack_base(b: dict) -> dict:
            return {
                "w": [round(float(x), 5) for x in b["weights"]],
                "rm": [round(float(x), 2) for x in b["allocations_rm"]],
                "ret": round(float(b["net_return"]) * 100.0, 3),
                "net_rm": round(float(b["net_return"] * C), 2),
                "liq": round(float(b["liquidity_score"]), 4),
                "tax": round(float(b["tax_relief_rm"]), 2),
                "zakat": round(float(b["zakat_rm"]), 2),
                "feasible": bool(b["is_feasible"]),
                "asb_over": round(float(b["asb_violation_rm"]), 2),
                "go_over": round(float(b["go_plus_violation_rm"]), 2),
            }

        short_key = "aiman" if "Aiman" in persona.name else ("farah" if "Farah" in persona.name else "razak")
        out["personas"][short_key] = {
            "name": persona.name,
            "archetype": persona.archetype,
            "capital": C,
            "monthly_income": persona.monthly_income,
            "tau": tau,
            "n_pareto": len(rows),
            "hv": round(float(calculate_hypervolume(res.net_returns, res.liquidity_scores)), 6),
            "spacing": round(float(calculate_spacing(res.net_returns, res.liquidity_scores)), 6),
            "cfr": round(float(calculate_cfr(res.asb_violations + res.go_plus_violations)), 2),
            "idx_grow": pick_idx(0.15),
            "idx_bal": pick_idx(0.50),
            "idx_cash": pick_idx(0.85),
            "pareto": rows,
            "naive": pack_base(evaluate_equal_weight(C, tau)),
            "akpk": pack_base(evaluate_rule_based(C, tau)),
        }

    farah = [v for v in PERSONAS.values() if "Farah" in v.name][0]
    prob_f = ShariahPortfolioProblem(capital=farah.capital, marginal_tax_rate=farah.marginal_tax_rate)
    repair = SimplexRepair()
    algo = NSGA2(
        pop_size=100,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.90, eta=15, repair=repair),
        mutation=PM(prob=0.20, eta=20, repair=repair),
        repair=repair,
        eliminate_duplicates=True,
    )
    raw = minimize(prob_f, algo, ("n_gen", 200), seed=42, save_history=True, verbose=False)
    for g in [1, 3, 10, 25, 50, 100, 200]:
        pop = raw.history[g - 1].pop
        F = pop.get("F")
        CV = pop.get("CV").flatten()
        rets, liqs, feas_mask = -F[:, 0], -F[:, 1], CV <= 1e-6
        pts = [[round(float(liqs[i]), 4), round(float(rets[i]) * 100.0, 3), int(feas_mask[i])] for i in range(len(rets))]
        fr, fl = rets[feas_mask], liqs[feas_mask]
        nd = []
        for i in range(len(fr)):
            if not any(
                j != i and fr[j] >= fr[i] and fl[j] >= fl[i] and (fr[j] > fr[i] or fl[j] > fl[i])
                for j in range(len(fr))
            ):
                nd.append((float(fl[i]), float(fr[i])))
        nd.sort(key=lambda x: x[0])
        hv_g = float(calculate_hypervolume(np.array([x[1] for x in nd]), np.array([x[0] for x in nd]))) if nd else 0.0
        out["evolution"].append({
            "gen": g,
            "hv": round(hv_g, 5),
            "cfr": round(100.0 * float(np.mean(feas_mask)), 1),
            "n_nd": len(nd),
            "pts": pts,
        })
    return out


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Smart Shariah Savings Planner — Interactive FYP Presentation (UiTM CS259)</title>
<style>
:root {
  --dark: #0B132B;
  --dark-2: #111D38;
  --dark-card: #162445;
  --dark-border: #233863;
  --canvas: #F8FAFC;
  --white: #FFFFFF;
  --border: #E2E8F0;
  --border-strong: #CBD5E1;
  --text: #0F172A;
  --subtext: #475569;
  --muted: #64748B;

  --emerald: #047857;
  --emerald-br: #10B981;
  --emerald-lt: #ECFDF5;
  --emerald-bd: #A7F3D0;

  --blue: #0284C7;
  --blue-lt: #F0F9FF;
  --blue-bd: #BAE6FD;

  --amber: #B45309;
  --amber-br: #D97706;
  --amber-lt: #FFFBEB;
  --amber-bd: #FDE68A;

  --violet: #6D28D9;
  --violet-lt: #F5F3FF;
  --violet-bd: #DDD6FE;

  --red: #DC2626;
  --red-lt: #FEF2F2;
  --red-bd: #FECACA;

  --radius-sm: 10px;
  --radius-md: 14px;
  --radius-lg: 20px;
  --shadow-sm: 0 2px 8px rgba(15, 23, 42, 0.05);
  --shadow-md: 0 8px 24px rgba(15, 23, 42, 0.08);
  --shadow-lg: 0 18px 42px rgba(11, 19, 43, 0.16);
  --font: "Segoe UI", -apple-system, BlinkMacSystemFont, "Inter", Roboto, "Helvetica Neue", Arial, sans-serif;
}

* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 100%; height: 100%;
  font-family: var(--font);
  background: var(--canvas);
  color: var(--text);
  overflow: hidden;
  -webkit-font-smoothing: antialiased;
}
.tnum { font-variant-numeric: tabular-nums; }

/* ── Top Progress Bar ────────────────────────────────────────── */
.progress-rail {
  position: fixed; top: 0; left: 0; right: 0; height: 4px;
  background: rgba(15, 23, 42, 0.08); z-index: 90;
}
.progress-fill {
  height: 100%; width: 8.33%;
  background: linear-gradient(90deg, var(--emerald), var(--emerald-br));
  transition: width 300ms cubic-bezier(0.22, 1, 0.36, 1);
}

/* ── Slide Deck Container ────────────────────────────────────── */
.deck {
  position: relative; width: 100vw; height: 100vh;
}
.slide {
  position: absolute; inset: 0;
  display: flex; flex-direction: column;
  padding: 20px 36px 66px 36px;
  opacity: 0; pointer-events: none;
  transform: translateX(26px);
  transition: opacity 280ms ease, transform 320ms cubic-bezier(0.22, 1, 0.36, 1);
  overflow-y: auto;
  background: var(--canvas);
}
.slide.prev-out { transform: translateX(-26px); }
.slide.active {
  opacity: 1; pointer-events: auto; transform: translateX(0); z-index: 10;
}
.slide.dark {
  background: radial-gradient(circle at 86% 14%, rgba(16, 185, 129, 0.18), transparent 42%),
              radial-gradient(circle at 12% 88%, rgba(2, 132, 199, 0.16), transparent 44%),
              var(--dark);
  color: #F8FAFC;
}
.slide.dark::before {
  content: ""; position: fixed; top: 0; left: 0; bottom: 0; width: 7px;
  background: linear-gradient(180deg, var(--emerald-br), var(--emerald));
  z-index: 20;
}
.slide-inner {
  width: 100%; max-width: 1260px; margin: 0 auto;
  flex: 1; display: flex; flex-direction: column; justify-content: space-between;
  min-height: 0; gap: 12px;
}

/* ── Standard Slide Header ───────────────────────────────────── */
.s-head { display: flex; flex-direction: column; gap: 4px; }
.s-head-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
.kicker {
  display: inline-flex; align-items: center; gap: 6px;
  font-size: 11px; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase;
  padding: 4px 12px; border-radius: 999px;
  background: var(--emerald-lt); color: var(--emerald); border: 1px solid var(--emerald-bd);
  width: fit-content;
}
.slide.dark .kicker {
  background: rgba(16, 185, 129, 0.14); color: #34D399; border-color: rgba(16, 185, 129, 0.35);
}
.s-title {
  font-size: clamp(22px, 2.35vw, 31px); font-weight: 800; line-height: 1.15; letter-spacing: -0.02em;
  color: var(--text);
}
.slide.dark .s-title { color: #FFFFFF; }
.s-sub { font-size: clamp(13px, 1.15vw, 15.5px); color: var(--subtext); line-height: 1.38; }
.slide.dark .s-sub { color: #CBD5E1; }

/* ── Interactive Pill / Button Styles ────────────────────────── */
.pill-group {
  display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap;
  background: #EEF2F6; padding: 4px; border-radius: 12px; border: 1px solid var(--border);
}
.pill-btn {
  border: none; background: transparent; color: var(--subtext);
  font-family: var(--font); font-size: 12.5px; font-weight: 700;
  padding: 6px 13px; border-radius: 9px; cursor: pointer;
  transition: all 160ms ease; display: inline-flex; align-items: center; gap: 6px;
}
.pill-btn:hover { color: var(--text); background: rgba(255,255,255,0.65); }
.pill-btn.active {
  background: var(--white); color: var(--emerald);
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.09);
}
.pill-btn.active-red { background: var(--red); color: #fff; box-shadow: 0 2px 8px rgba(220,38,38,0.28); }
.pill-btn.active-amber { background: var(--amber-br); color: #fff; }
.pill-btn.active-emerald { background: var(--emerald); color: #fff; box-shadow: 0 2px 8px rgba(4,120,87,0.28); }

.btn-primary {
  display: inline-flex; align-items: center; gap: 8px;
  padding: 11px 22px; border-radius: 12px; border: none; cursor: pointer;
  background: linear-gradient(135deg, var(--emerald-br), var(--emerald));
  color: #fff; font-family: var(--font); font-size: 14.5px; font-weight: 700;
  box-shadow: 0 8px 22px rgba(16, 185, 129, 0.32);
  transition: transform 150ms ease, box-shadow 150ms ease;
}
.btn-primary:hover { transform: translateY(-1px); box-shadow: 0 12px 26px rgba(16, 185, 129, 0.42); }
.btn-ghost {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 9px 16px; border-radius: 11px; cursor: pointer;
  background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.22);
  color: #E2E8F0; font-family: var(--font); font-size: 13.5px; font-weight: 700;
  transition: all 150ms ease; text-decoration: none;
}
.btn-ghost:hover { background: rgba(255,255,255,0.16); color: #fff; }
.btn-light {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 7px 14px; border-radius: 10px; cursor: pointer;
  background: var(--white); border: 1px solid var(--border-strong);
  color: var(--text); font-family: var(--font); font-size: 12.5px; font-weight: 700;
  transition: all 150ms ease;
}
.btn-light:hover { border-color: var(--emerald); color: var(--emerald); background: var(--emerald-lt); }

/* ── Cards & Badges ──────────────────────────────────────────── */
.card {
  background: var(--white); border: 1px solid var(--border);
  border-radius: var(--radius-md); box-shadow: var(--shadow-sm);
}
.badge {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 3px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 700;
}
.b-emerald { background: var(--emerald-lt); color: var(--emerald); border: 1px solid var(--emerald-bd); }
.b-blue    { background: var(--blue-lt); color: var(--blue); border: 1px solid var(--blue-bd); }
.b-amber   { background: var(--amber-lt); color: var(--amber); border: 1px solid var(--amber-bd); }
.b-violet  { background: var(--violet-lt); color: var(--violet); border: 1px solid var(--violet-bd); }
.b-red     { background: var(--red-lt); color: var(--red); border: 1px solid var(--red-bd); }
.b-slate   { background: #F1F5F9; color: var(--subtext); border: 1px solid var(--border); }

/* ── SLIDE 1: Hero ───────────────────────────────────────────── */
.hero-wrap { justify-content: center !important; gap: 20px !important; padding-top: 8px; }
.hero-h1 {
  font-size: clamp(34px, 4.4vw, 56px); font-weight: 900; line-height: 1.06;
  letter-spacing: -0.03em; color: #FFFFFF;
}
.hero-h1 span {
  background: linear-gradient(90deg, #34D399, #38BDF8);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub { font-size: clamp(15px, 1.45vw, 19px); color: #CBD5E1; max-width: 820px; line-height: 1.45; }
.hero-logos {
  display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px;
}
.hero-logo-card {
  background: #FFFFFF; border-radius: 14px; padding: 12px 10px 10px;
  border: 2px solid transparent; cursor: pointer;
  display: flex; flex-direction: column; align-items: center; gap: 6px;
  transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
}
.hero-logo-card:hover, .hero-logo-card.selected {
  transform: translateY(-4px); border-color: var(--emerald-br);
  box-shadow: 0 12px 26px rgba(16, 185, 129, 0.30);
}
.hero-logo-card img { width: 100%; height: 64px; object-fit: contain; }
.hero-logo-card .lbl { font-size: 12.5px; font-weight: 800; color: var(--text); }
.hero-logo-info {
  background: rgba(22, 36, 69, 0.88); border: 1px solid rgba(52, 211, 153, 0.35);
  border-radius: 13px; padding: 11px 18px;
  display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap;
  font-size: 13.5px; color: #E2E8F0;
}
.hero-footer {
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
  background: rgba(22, 36, 69, 0.78); border: 1px solid var(--dark-border);
  border-radius: 14px; padding: 13px 20px; font-size: 13px; color: #CBD5E1;
}
.hero-footer strong { color: #FFFFFF; }

/* ── SLIDE 2: Problem Cards + SSPN Tax Booster ───────────────── */
.grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
.prob-card {
  padding: 18px 18px 15px; display: flex; flex-direction: column; justify-content: space-between;
  border-top: 5px solid var(--blue); gap: 10px;
}
.prob-card.amber { border-top-color: var(--amber-br); }
.prob-card.violet { border-top-color: var(--violet); }
.prob-head { display: flex; align-items: center; gap: 10px; }
.prob-num {
  width: 34px; height: 34px; border-radius: 10px; flex-shrink: 0;
  display: grid; place-items: center; font-weight: 900; font-size: 16px;
}
.prob-title { font-size: 16px; font-weight: 800; color: var(--text); line-height: 1.2; }
.prob-body { font-size: 13.5px; color: var(--subtext); line-height: 1.48; }
.prob-body li { margin-left: 16px; margin-bottom: 4px; }
.prob-foot {
  padding: 9px 12px; border-radius: 10px; font-size: 12.5px; font-weight: 800; text-align: center;
}
.tax-lab-bar {
  padding: 14px 20px; background: linear-gradient(135deg, #0F172A, #1E293B);
  color: #fff; border-radius: 16px;
  display: grid; grid-template-columns: 1.15fr 1.85fr; gap: 18px; align-items: center;
}
.tax-meter-track {
  height: 16px; background: rgba(255,255,255,0.12); border-radius: 999px; overflow: hidden;
  display: flex;
}
.tax-seg-base { background: #38BDF8; transition: width 360ms ease; }
.tax-seg-boost { background: #34D399; transition: width 360ms ease; }

/* ── SLIDE 3: 5 Accounts Explorer ────────────────────────────── */
.grid-5 { display: grid; grid-template-columns: repeat(5, 1fr); gap: 13px; }
.acct-card {
  padding: 14px 12px 12px; display: flex; flex-direction: column; gap: 8px;
  border-top: 5px solid var(--blue); transition: all 220ms ease;
}
.acct-card.dimmed { opacity: 0.34; transform: scale(0.98); }
.acct-card.spotlight {
  border-color: var(--emerald); box-shadow: 0 10px 26px rgba(4, 120, 87, 0.18);
  transform: translateY(-4px);
}
.logo-box {
  background: #FFFFFF; border: 1px solid var(--border); border-radius: 11px;
  padding: 8px; height: 76px; display: flex; align-items: center; justify-content: center;
}
.logo-box img { max-width: 100%; max-height: 100%; object-fit: contain; }
.acct-name { font-size: 14.5px; font-weight: 800; text-align: center; }
.acct-rate {
  text-align: center; font-size: 15px; font-weight: 900; padding: 5px 8px;
  border-radius: 9px; background: var(--emerald-lt); color: var(--emerald); border: 1px solid var(--emerald-bd);
}
.mini-bar-wrap { display: flex; flex-direction: column; gap: 3px; }
.mini-bar-lbl { display: flex; justify-content: space-between; font-size: 10.5px; font-weight: 700; color: var(--muted); }
.mini-bar { height: 7px; background: #E2E8F0; border-radius: 999px; overflow: hidden; }
.mini-bar > div { height: 100%; border-radius: 999px; transition: width 300ms ease; }
.acct-meta { font-size: 11.5px; color: var(--subtext); text-align: center; line-height: 1.3; }
.acct-blurb {
  margin-top: auto; background: var(--canvas); border: 1px solid var(--border);
  border-radius: 9px; padding: 8px; font-size: 11px; color: var(--subtext); text-align: center; line-height: 1.32;
}

/* ── SLIDE 4: Strategy Showdown ──────────────────────────────── */
.showdown-controls {
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
.alert-banner {
  padding: 12px 18px; border-radius: 13px; display: flex; align-items: center; justify-content: space-between;
  gap: 14px; flex-wrap: wrap; font-weight: 700; font-size: 14px; transition: all 220ms ease;
}
.alert-banner.bad { background: var(--red-lt); border: 2px solid var(--red); color: #991B1B; }
.alert-banner.ok  { background: var(--emerald-lt); border: 2px solid var(--emerald-br); color: #065F46; }
.alert-banner.warn { background: var(--amber-lt); border: 2px solid var(--amber-br); color: #92400E; }

.alloc-card {
  padding: 11px 10px; display: flex; flex-direction: column; align-items: center; gap: 6px;
  transition: all 240ms ease; border: 1.5px solid var(--border); position: relative;
}
.alloc-card.active-card { border-color: var(--emerald); background: #FFFFFF; box-shadow: 0 4px 14px rgba(4,120,87,0.09); }
.alloc-card.inactive-card { background: #F1F5F9; opacity: 0.72; }
.alloc-card.breach-card { border-color: var(--red); background: var(--red-lt); box-shadow: 0 6px 18px rgba(220,38,38,0.18); }
.alloc-logo { width: 100%; height: 58px; background: #fff; border: 1px solid var(--border); border-radius: 9px; padding: 5px; display: grid; place-items: center; }
.alloc-logo img { max-width: 100%; max-height: 46px; object-fit: contain; }
.alloc-rm { font-size: clamp(16px, 1.55vw, 21px); font-weight: 900; color: var(--emerald); line-height: 1.1; }
.alloc-card.inactive-card .alloc-rm { color: var(--muted); font-size: 16px; }
.alloc-card.breach-card .alloc-rm { color: var(--red); }
.alloc-bar { width: 100%; height: 8px; background: #E2E8F0; border-radius: 999px; overflow: hidden; }
.alloc-bar-fill { height: 100%; background: var(--emerald-br); border-radius: 999px; transition: width 320ms cubic-bezier(0.22,1,0.36,1); }
.alloc-card.breach-card .alloc-bar-fill { background: var(--red); }
.alloc-pct { font-size: 11.5px; font-weight: 800; color: var(--subtext); }
.alloc-note { font-size: 10.8px; color: var(--muted); text-align: center; line-height: 1.25; min-height: 28px; }
.breach-tag {
  position: absolute; top: -10px; right: 8px;
  background: var(--red); color: #fff; font-size: 10px; font-weight: 900;
  padding: 2px 8px; border-radius: 999px; letter-spacing: 0.03em;
}

/* ── SLIDE 5: NSGA-II Steps + Live Evolution Simulator ───────── */
.steps-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.step-card { padding: 12px 14px; border-top: 4px solid var(--blue); display: flex; flex-direction: column; gap: 5px; }
.step-card h4 { font-size: 14px; font-weight: 800; color: var(--text); }
.step-card p { font-size: 12px; color: var(--subtext); line-height: 1.36; }

.evo-box {
  display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; align-items: stretch;
  padding: 14px 16px; background: #FFFFFF; border: 1px solid var(--border); border-radius: 16px;
  box-shadow: var(--shadow-sm); flex: 1; min-height: 0;
}
.svg-wrap { position: relative; width: 100%; height: 100%; min-height: 230px; }
.svg-wrap svg { width: 100%; height: 100%; display: block; }
.evo-panel { display: flex; flex-direction: column; justify-content: space-between; gap: 10px; }
.evo-kpis { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.evo-kpi { background: var(--canvas); border: 1px solid var(--border); border-radius: 11px; padding: 9px 11px; }
.evo-kpi .k { font-size: 10.5px; font-weight: 800; color: var(--muted); text-transform: uppercase; }
.evo-kpi .v { font-size: 20px; font-weight: 900; color: var(--emerald); margin-top: 2px; }

/* ── SLIDES 6-8: Interactive Persona Explorers ───────────────── */
.kpi-strip { display: grid; grid-template-columns: 1.35fr 1fr 1fr 1fr; gap: 12px; }
.kpi-card { padding: 11px 14px; border-radius: 13px; border: 1px solid var(--border); background: #fff; }
.kpi-card .k-lbl { font-size: 10.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.04em; color: var(--subtext); }
.kpi-card .k-val { font-size: clamp(18px, 1.9vw, 24px); font-weight: 900; margin: 2px 0; line-height: 1.1; }
.kpi-card .k-sub { font-size: 11.5px; color: var(--subtext); }

.comfort-bar {
  display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap;
  padding: 10px 16px; background: #FFFFFF; border: 1.5px solid var(--emerald-bd);
  border-radius: 13px; box-shadow: 0 3px 12px rgba(4, 120, 87, 0.06);
}
.slider-wrap { display: flex; align-items: center; gap: 10px; flex: 1; min-width: 220px; }
.slider-wrap input[type="range"] {
  flex: 1; accent-color: var(--emerald); height: 6px; cursor: pointer;
}
.slider-end { font-size: 11.5px; font-weight: 800; color: var(--subtext); white-space: nowrap; }

.takeaway-box {
  padding: 11px 16px; border-radius: 13px; background: var(--emerald-lt); border: 1.5px solid var(--emerald-bd);
  display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
}
.takeaway-box h5 { font-size: 13px; font-weight: 800; color: var(--emerald); margin-bottom: 2px; }
.takeaway-box p { font-size: 12.5px; color: var(--text); line-height: 1.38; }

.cap-guards { display: flex; gap: 10px; flex-wrap: wrap; }
.cap-guard {
  background: #fff; border: 1px solid var(--emerald-bd); border-radius: 10px;
  padding: 6px 11px; min-width: 195px;
}
.cap-guard .cg-top { display: flex; justify-content: space-between; align-items: center; gap: 12px; font-size: 11px; font-weight: 800; color: var(--emerald); margin-bottom: 4px; white-space: nowrap; }
.cap-guard .cg-track { height: 7px; background: #E2E8F0; border-radius: 999px; overflow: hidden; }
.cap-guard .cg-fill { height: 100%; background: var(--emerald-br); border-radius: 999px; transition: width 260ms ease; }

/* ── SLIDE 9: Simple Planner Hotspot Tour ────────────────────── */
.split-app { display: grid; grid-template-columns: 0.92fr 1.38fr; gap: 18px; flex: 1; min-height: 0; align-items: stretch; }
.hotspot-list { display: flex; flex-direction: column; gap: 11px; justify-content: center; }
.hs-card {
  padding: 14px 16px; border-radius: 13px; background: #fff; border: 1.5px solid var(--border);
  border-left: 5px solid var(--emerald); cursor: pointer; transition: all 180ms ease;
}
.hs-card:hover, .hs-card.active {
  border-color: var(--emerald); background: var(--emerald-lt); transform: translateX(4px);
  box-shadow: var(--shadow-sm);
}
.hs-card h4 { font-size: 15px; font-weight: 800; color: var(--text); margin-bottom: 4px; }
.hs-card p { font-size: 12.8px; color: var(--subtext); line-height: 1.4; }
.browser-frame {
  background: #fff; border: 1.5px solid var(--emerald-bd); border-radius: 15px;
  box-shadow: var(--shadow-md); overflow: hidden; display: flex; flex-direction: column;
  position: relative;
}
.browser-bar {
  background: #F1F5F9; border-bottom: 1px solid var(--border); padding: 7px 12px;
  display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 11.5px; color: var(--muted); font-weight: 700;
}
.dots { display: flex; gap: 5px; }
.dots span { width: 9px; height: 9px; border-radius: 50%; background: #CBD5E1; }
.dots span:nth-child(1) { background: #F87171; }
.dots span:nth-child(2) { background: #FBBF24; }
.dots span:nth-child(3) { background: #34D399; }
.browser-img-wrap {
  position: relative; flex: 1; min-height: 0; background: #fff;
  display: flex; align-items: center; justify-content: center; padding: 6px; overflow: hidden; cursor: zoom-in;
}
.img-stage { position: relative; display: inline-flex; max-width: 100%; max-height: 100%; }
.img-stage img { display: block; max-width: 100%; max-height: 100%; width: auto; height: auto; object-fit: contain; border-radius: 6px; }
.browser-img-wrap > img { max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 6px; }
.hs-ring {
  position: absolute; border: 3px solid var(--emerald-br); background: rgba(16, 185, 129, 0.14);
  border-radius: 12px; pointer-events: none; transition: all 280ms cubic-bezier(0.22,1,0.36,1);
  box-shadow: 0 0 0 4px rgba(16, 185, 129, 0.22);
}

/* ── SLIDE 10: Interactive Pareto Explorer + App Views ───────── */
.split-lab { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; flex: 1; min-height: 0; }
.pareto-card {
  padding: 14px 16px; display: flex; flex-direction: column; gap: 10px; min-height: 0;
}
.point-inspector {
  background: var(--canvas); border: 1px solid var(--border); border-radius: 11px;
  padding: 9px 12px; display: grid; grid-template-columns: auto 1fr; gap: 10px; align-items: center;
  font-size: 12px;
}
.pi-chips { display: flex; gap: 6px; flex-wrap: wrap; }
.pi-chip {
  background: #fff; border: 1px solid var(--border); border-radius: 8px;
  padding: 4px 8px; font-size: 11px; font-weight: 700; color: var(--text);
}

/* ── SLIDE 11: Verification Grid + Examiner Deep Dive ────────── */
.grid-2x2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.proof-card {
  padding: 16px 18px; border-top: 5px solid var(--emerald);
  display: flex; flex-direction: column; gap: 9px;
}
.proof-top { display: flex; align-items: center; gap: 14px; }
.proof-stat {
  padding: 9px 14px; border-radius: 12px; font-size: 20px; font-weight: 900;
  white-space: nowrap; flex-shrink: 0;
}
.proof-title { font-size: 16px; font-weight: 800; color: var(--text); }
.proof-desc { font-size: 13px; color: var(--subtext); line-height: 1.44; }
.examiner-dock {
  background: #0F172A; color: #fff; border-radius: 14px; padding: 12px 16px;
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
.examiner-dock .lbl { font-size: 13px; font-weight: 800; color: #34D399; }
.ex-btn {
  border: 1px solid rgba(255,255,255,0.22); background: rgba(255,255,255,0.08); color: #F8FAFC;
  font-family: var(--font); font-size: 12px; font-weight: 700; padding: 7px 12px; border-radius: 9px;
  cursor: pointer; transition: all 150ms ease;
}
.ex-btn:hover { background: var(--emerald); border-color: var(--emerald-br); }

/* ── SLIDE 12: Finale ────────────────────────────────────────── */
.dark-card {
  background: var(--dark-card); border: 1px solid var(--dark-border);
  border-radius: 16px; padding: 20px; display: flex; flex-direction: column; gap: 8px;
}
.dark-card .num { font-size: 24px; font-weight: 900; color: #34D399; }
.dark-card h4 { font-size: 17px; font-weight: 800; color: #FFFFFF; }
.dark-card p { font-size: 13.5px; color: #CBD5E1; line-height: 1.48; }
.finale-banner {
  background: linear-gradient(135deg, #064E3B, #047857);
  border: 1.5px solid #34D399; border-radius: 18px; padding: 22px 26px;
  display: flex; align-items: center; justify-content: space-between; gap: 20px; flex-wrap: wrap;
}

/* ── Bottom Presenter HUD Dock ───────────────────────────────── */
.hud {
  position: fixed; bottom: 12px; left: 50%; transform: translateX(-50%);
  z-index: 100; display: flex; align-items: center; gap: 8px;
  background: rgba(15, 23, 42, 0.88); backdrop-filter: blur(12px);
  border: 1px solid rgba(255, 255, 255, 0.14); border-radius: 999px;
  padding: 5px 10px; box-shadow: 0 10px 28px rgba(0, 0, 0, 0.25); color: #E2E8F0;
}
.hud-btn {
  border: none; background: transparent; color: #E2E8F0;
  font-family: var(--font); font-size: 12.5px; font-weight: 700;
  padding: 6px 11px; border-radius: 999px; cursor: pointer;
  transition: background 150ms ease, color 150ms ease;
  display: inline-flex; align-items: center; gap: 5px;
}
.hud-btn:hover { background: rgba(255, 255, 255, 0.14); color: #fff; }
.hud-btn.active { background: var(--emerald); color: #fff; }
.hud-sep { width: 1px; height: 18px; background: rgba(255, 255, 255, 0.18); }
.hud-counter { font-size: 12.5px; font-weight: 800; padding: 0 8px; color: #fff; min-width: 58px; text-align: center; }

/* ── Speaker Notes Drawer ────────────────────────────────────── */
.notes-drawer {
  position: fixed; bottom: 62px; left: 50%; transform: translateX(-50%) translateY(18px);
  width: min(860px, 94vw); background: rgba(11, 19, 43, 0.96); backdrop-filter: blur(14px);
  border: 1px solid rgba(52, 211, 153, 0.45); border-radius: 16px;
  padding: 14px 18px; color: #E2E8F0; z-index: 120;
  box-shadow: var(--shadow-lg); opacity: 0; pointer-events: none; transition: all 220ms ease;
}
.notes-drawer.open { opacity: 1; pointer-events: auto; transform: translateX(-50%) translateY(0); }
.notes-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; gap: 10px; }
.notes-head .tag { font-size: 11px; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; color: #34D399; }
.notes-text { font-size: 14px; line-height: 1.55; color: #F1F5F9; }
.timer-box { display: inline-flex; align-items: center; gap: 7px; font-size: 12.5px; font-weight: 800; color: #34D399; }

/* ── Modal Overlays (Overview Grid, Examiner Deep Dive, Zoom) ── */
.overlay {
  position: fixed; inset: 0; background: rgba(11, 19, 43, 0.80); backdrop-filter: blur(8px);
  z-index: 200; display: none; align-items: center; justify-content: center; padding: 24px;
}
.overlay.open { display: flex; }
.modal-box {
  background: #FFFFFF; color: var(--text); border-radius: 18px;
  width: min(980px, 95vw); max-height: 88vh; overflow-y: auto;
  padding: 22px 26px; box-shadow: var(--shadow-lg); border: 1px solid var(--border);
}
.modal-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; gap: 12px; }
.modal-close {
  border: none; background: #F1F5F9; color: var(--text); width: 34px; height: 34px;
  border-radius: 50%; font-size: 18px; font-weight: 800; cursor: pointer;
}
.modal-close:hover { background: var(--red-lt); color: var(--red); }

.grid-overview { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.ov-card {
  padding: 13px 14px; border-radius: 12px; border: 1.5px solid var(--border);
  background: var(--canvas); cursor: pointer; transition: all 150ms ease; text-align: left;
}
.ov-card:hover { border-color: var(--emerald); background: var(--emerald-lt); transform: translateY(-2px); }
.ov-card.current { border-color: var(--emerald); background: var(--emerald-lt); box-shadow: 0 0 0 2px rgba(16,185,129,0.25); }
.ov-card .ov-n { font-size: 11px; font-weight: 800; color: var(--emerald); }
.ov-card .ov-t { font-size: 13.5px; font-weight: 800; color: var(--text); margin-top: 3px; line-height: 1.25; }
.ov-card .ov-s { font-size: 11px; color: var(--muted); margin-top: 4px; }

.data-table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }
.data-table th, .data-table td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
.data-table th { background: #F1F5F9; font-weight: 800; color: var(--text); font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.03em; }
.data-table tr:hover td { background: #F8FAFC; }

.zoom-img { max-width: 92vw; max-height: 86vh; border-radius: 14px; box-shadow: 0 24px 60px rgba(0,0,0,0.45); background: #fff; }

/* ── Toast Feedback ──────────────────────────────────────────── */
.toast {
  position: fixed; top: 18px; right: 22px; z-index: 250;
  background: #064E3B; color: #fff; border: 1px solid #34D399;
  padding: 10px 16px; border-radius: 11px; font-size: 13px; font-weight: 700;
  opacity: 0; transform: translateY(-10px); pointer-events: none; transition: all 220ms ease;
}
.toast.show { opacity: 1; transform: translateY(0); }

/* ── Responsive Fallback ─────────────────────────────────────── */
@media (max-width: 980px) {
  .slide { padding: 16px 18px 72px 18px; }
  .grid-5, .hero-logos { grid-template-columns: repeat(2, 1fr); }
  .grid-3, .steps-4, .kpi-strip, .split-app, .split-lab, .evo-box, .grid-2x2, .tax-lab-bar, .grid-overview {
    grid-template-columns: 1fr;
  }
}
</style>
</head>
<body>

<div class="progress-rail"><div class="progress-fill" id="progressFill"></div></div>
<div class="toast" id="toast">Copied!</div>

<main class="deck" id="deck">

<!-- ===================================================================== -->
<!-- SLIDE 1: HERO TITLE                                                   -->
<!-- ===================================================================== -->
<section class="slide dark active" data-title="Where Should Malaysians Put Their Halal Savings?" data-kicker="Title">
  <div class="slide-inner hero-wrap">
    <div>
      <div class="kicker">UITM CS259 · FINAL YEAR PROJECT · INTERACTIVE PRESENTATION</div>
      <h1 class="hero-h1" style="margin-top:14px;">Where Should Malaysians<br><span>Put Their Halal Savings?</span></h1>
      <p class="hero-sub" style="margin-top:14px;">
        A smart, Shariah-compliant savings planner powered by AI (<strong>NSGA-II</strong>) — balancing higher yearly profit, fast emergency cash, LHDN income-tax savings, and 2.5% Zakat compliance.
      </p>
      <div style="display:flex; gap:12px; flex-wrap:wrap; margin-top:18px; align-items:center;">
        <button class="btn-primary" onclick="goSlide(1)">Start Interactive Tour →</button>
        <a class="btn-ghost" href="https://hafymranfypportfoliooptimizer.streamlit.app/" target="_blank" rel="noopener" style="border-color:rgba(52,211,153,0.45); color:#6EE7B7;">↗ Try Live App</a>
        <button class="btn-ghost" onclick="openOverview()">⊞ Jump to Any Slide (G)</button>
        <span style="font-size:12.5px; color:#94A3B8; margin-left:4px;">Tip: Hover or tap any Malaysian logo below ↓</span>
      </div>
    </div>

    <div>
      <div class="hero-logos" id="heroLogos"></div>
      <div class="hero-logo-info" id="heroLogoInfo" style="margin-top:12px;"></div>
    </div>

    <div class="hero-footer">
      <div>
        <strong>Muhammad Hafiy Imran Bin Khumaidi</strong> (2025189891)<br>
        B.Sc. (Hons.) Intelligent Systems Engineering (CS259)
      </div>
      <div style="text-align:right;">
        <strong>Supervisor:</strong> Professor Dr. Marina binti Yusoff<br>
        Faculty of Computer &amp; Mathematical Sciences, Universiti Teknologi MARA (UiTM)
      </div>
    </div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- SLIDE 2: THE EVERYDAY PROBLEM                                         -->
<!-- ===================================================================== -->
<section class="slide" data-title="Imagine You Saved RM 35,000" data-kicker="The Problem">
  <div class="slide-inner">
    <div class="s-head">
      <div class="kicker">THE PROBLEM</div>
      <h2 class="s-title">Imagine You Saved RM 35,000. Where Do You Put It?</h2>
      <p class="s-sub">Splitting savings across Malaysian Shariah accounts sounds simple — until three real-world local rules collide.</p>
    </div>

    <div class="grid-3">
      <div class="card prob-card">
        <div>
          <div class="prob-head">
            <div class="prob-num b-blue">1</div>
            <div class="prob-title">A Tug-of-War: Profit vs. Cash Access</div>
          </div>
          <div class="prob-body" style="margin-top:10px;">
            <p>High-earning accounts lock your money away (<strong>KWSP Shariah</strong> pays <strong>5.61%</strong>, but 90% is locked until retirement).</p>
            <p style="margin-top:8px;">Instant cash accounts pay much less (<strong>TNG GO+</strong> gives 24/7 cash-out, but earns <strong>2.76%</strong>).</p>
          </div>
        </div>
        <div class="prob-foot b-blue">You can't just chase the highest %!</div>
      </div>

      <div class="card prob-card amber">
        <div>
          <div class="prob-head">
            <div class="prob-num b-amber">2</div>
            <div class="prob-title">Hidden Malaysian Deposit Limits</div>
          </div>
          <div class="prob-body" style="margin-top:10px;">
            <p>You aren't allowed to put unlimited savings into every account:</p>
            <ul style="margin-top:7px;">
              <li><strong>ASB</strong> caps individual holdings at <strong>RM 300,000</strong></li>
              <li><strong>TNG GO+</strong> caps e-wallet balances at <strong>RM 20,000</strong></li>
              <li><strong>SSPN</strong> tax relief stops after <strong>RM 8,000 / year</strong></li>
            </ul>
          </div>
        </div>
        <div class="prob-foot b-amber">Generic calculators ignore local caps!</div>
      </div>

      <div class="card prob-card violet">
        <div>
          <div class="prob-head">
            <div class="prob-num b-violet">3</div>
            <div class="prob-title">Tax Relief &amp; Mandatory 2.5% Zakat</div>
          </div>
          <div class="prob-body" style="margin-top:10px;">
            <p>Your true take-home profit depends on <em>who you are</em>:</p>
            <ul style="margin-top:7px;">
              <li><strong>SSPN</strong> saves RM 0 at 0% tax, but <strong>RM 2,000</strong> at 25% tax!</li>
              <li>Savings ≥ <strong>RM 25,000</strong> (Nisab) trigger <strong>2.5% Zakat</strong> — except Tabung Haji (already paid) &amp; KWSP.</li>
            </ul>
          </div>
        </div>
        <div class="prob-foot b-violet">One-size-fits-all advice loses Ringgit!</div>
      </div>
    </div>

    <!-- Interactive SSPN Tax-Cliff Reality Check -->
    <div class="tax-lab-bar">
      <div>
        <div style="font-size:11px; font-weight:800; letter-spacing:0.08em; text-transform:uppercase; color:#34D399;">INTERACTIVE DEMO · TRY CLICKING A TAX BRACKET</div>
        <div style="font-size:16px; font-weight:800; margin:4px 0 10px;">Same RM 8,000 in Simpan SSPN — Totally Different Profit!</div>
        <div class="pill-group" style="background:rgba(255,255,255,0.10); border-color:rgba(255,255,255,0.16);" id="taxDemoBtns">
          <button class="pill-btn" data-tau="0" onclick="setTaxDemo(0)" style="color:#CBD5E1;">B40 · 0% Tax</button>
          <button class="pill-btn active" data-tau="6" onclick="setTaxDemo(6)">M40 · 6% Tax</button>
          <button class="pill-btn" data-tau="25" onclick="setTaxDemo(25)" style="color:#CBD5E1;">T20 · 25% Tax</button>
        </div>
      </div>
      <div id="taxDemoOut"></div>
    </div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- SLIDE 3: MEET THE 5 MALAYSIAN ACCOUNTS                                -->
<!-- ===================================================================== -->
<section class="slide" data-title="Meet Malaysia's 5 Shariah Accounts" data-kicker="The 5 Accounts">
  <div class="slide-inner">
    <div class="s-head">
      <div class="s-head-row">
        <div>
          <div class="kicker">THE 5 ACCOUNTS</div>
          <h2 class="s-title" style="margin-top:4px;">Meet Malaysia's 5 Popular Shariah Savings Accounts</h2>
          <p class="s-sub">Official 2017–2025 dividends (ASNB, TH, EPF, PTPTN) &amp; 2021–2025 daily yields (TNG GO+). Click a filter to spotlight strengths!</p>
        </div>
        <div class="pill-group" id="acctFilters">
          <button class="pill-btn active" onclick="filterAccounts('all', this)">All 5</button>
          <button class="pill-btn" onclick="filterAccounts('profit', this)">Highest Profit</button>
          <button class="pill-btn" onclick="filterAccounts('cash', this)">Fastest Cash</button>
          <button class="pill-btn" onclick="filterAccounts('zakat', this)">Zakat-Friendly</button>
          <button class="pill-btn" onclick="filterAccounts('tax', this)">Tax Saver</button>
        </div>
      </div>
    </div>

    <div class="grid-5" id="acctGrid"></div>

    <div class="takeaway-box" id="acctFilterNote">
      <div>
        <h5>No Single Account Wins at Everything</h5>
        <p>ASB &amp; KWSP pay the highest returns, TNG GO+ gives instant 24/7 cash, Tabung Haji &amp; KWSP avoid extra Zakat drag, and Simpan SSPN unlocks LHDN tax savings — which is why smart splitting matters.</p>
      </div>
    </div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- SLIDE 4: INTERACTIVE SHOWDOWN (EQUAL 20% vs AKPK vs AI)               -->
<!-- ===================================================================== -->
<section class="slide" data-title="Why Equal 20% Splitting Fails" data-kicker="Interactive Showdown">
  <div class="slide-inner">
    <div class="s-head">
      <div class="kicker">INTERACTIVE SHOWDOWN · WHY SIMPLE GUESSING FAILS</div>
      <h2 class="s-title">What Happens If You Split Equally (20% Each) vs. Smart AI?</h2>
      <p class="s-sub">Switch between the 3 Malaysian savers and toggle strategies to see real Ringgit gains — and illegal cap breaches — live.</p>
    </div>

    <div class="showdown-controls">
      <div class="pill-group" id="sdPersonaBtns">
        <button class="pill-btn" data-p="aiman" onclick="setShowdownPersona('aiman')">Aiman · RM 5k (0% Tax)</button>
        <button class="pill-btn" data-p="farah" onclick="setShowdownPersona('farah')">Farah · RM 35k (6% Tax)</button>
        <button class="pill-btn active" data-p="razak" onclick="setShowdownPersona('razak')">Encik Razak · RM 450k (25% Tax)</button>
      </div>
      <div class="pill-group" id="sdStratBtns">
        <button class="pill-btn active-red" data-s="naive" onclick="setShowdownStrat('naive')">Equal 20% Split (1/N)</button>
        <button class="pill-btn" data-s="akpk" onclick="setShowdownStrat('akpk')">AKPK Rule</button>
        <button class="pill-btn" data-s="ai" onclick="setShowdownStrat('ai')">Our AI (NSGA-II)</button>
      </div>
    </div>

    <div class="alert-banner bad" id="sdBanner"></div>
    <div class="grid-5" id="sdCards"></div>

    <div class="card" style="padding:11px 16px; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px;" id="sdCompareFoot"></div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- SLIDE 5: HOW NSGA-II WORKS + LIVE EVOLUTION SIMULATOR                 -->
<!-- ===================================================================== -->
<section class="slide" data-title="How NSGA-II Works (Live Simulator)" data-kicker="How the AI Works">
  <div class="slide-inner">
    <div class="s-head">
      <div class="kicker">HOW THE AI WORKS · NO HEAVY MATH NEEDED</div>
      <h2 class="s-title">NSGA-II: "Survival of the Smartest Savings Plans"</h2>
      <p class="s-sub">Instead of guessing one rigid formula, our AI evolves 100 candidate plans across 200 rounds (~2.2 seconds) to discover every best trade-off.</p>
    </div>

    <div class="steps-4">
      <div class="card step-card" style="border-top-color:var(--blue);">
        <span class="badge b-blue" style="width:fit-content;">STEP 1</span>
        <h4>Create 100 Plans</h4>
        <p>Generate 100 valid splits across ASB, TH, KWSP, SSPN &amp; GO+ (always summing to 100%).</p>
      </div>
      <div class="card step-card" style="border-top-color:var(--violet);">
        <span class="badge b-violet" style="width:fit-content;">STEP 2</span>
        <h4>Score Profit, Cash &amp; Caps</h4>
        <p>Compute real post-Zakat &amp; tax return, cash access score, and reject any cap breach.</p>
      </div>
      <div class="card step-card" style="border-top-color:var(--amber-br);">
        <span class="badge b-amber" style="width:fit-content;">STEP 3</span>
        <h4>Evolve 200 Rounds</h4>
        <p>Keep top winners, blend their best features, and mutate slightly — 20,000 tests in ~2.2s.</p>
      </div>
      <div class="card step-card" style="border-top-color:var(--emerald);">
        <span class="badge b-emerald" style="width:fit-content;">STEP 4</span>
        <h4>Pick Your Comfort</h4>
        <p>Get 100 winning plans (the Pareto Frontier) — pick Grow Faster, Balanced, or Easy Cash!</p>
      </div>
    </div>

    <!-- Real NSGA-II Generation Evolution Simulator -->
    <div class="evo-box">
      <div class="svg-wrap" id="evoSvgWrap"></div>
      <div class="evo-panel">
        <div>
          <div style="display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap;">
            <span class="badge b-emerald">LIVE REAL NSGA-II RUN · FARAH (RM 35k)</span>
            <button class="btn-primary" style="padding:7px 14px; font-size:12.5px;" id="evoPlayBtn" onclick="toggleEvoPlay()">▶ Watch AI Evolve</button>
          </div>
          <p style="font-size:12.5px; color:var(--subtext); margin-top:8px; line-height:1.42;" id="evoExplain"></p>
        </div>

        <div class="evo-kpis">
          <div class="evo-kpi"><div class="k">Generation</div><div class="v tnum" id="evoGenVal">Gen 1</div></div>
          <div class="evo-kpi"><div class="k">Winning Plans</div><div class="v tnum" id="evoNdVal">21 / 100</div></div>
          <div class="evo-kpi"><div class="k">Frontier Quality (HV)</div><div class="v tnum" id="evoHvVal">0.03377</div></div>
          <div class="evo-kpi"><div class="k">Rule Compliance</div><div class="v tnum" id="evoCfrVal">100.0%</div></div>
        </div>

        <div>
          <div style="font-size:11px; font-weight:800; color:var(--muted); margin-bottom:6px; text-transform:uppercase;">Click or Scrub Generation Snapshot:</div>
          <div class="pill-group" id="evoGenBtns" style="width:100%; justify-content:space-between;"></div>
        </div>
      </div>
    </div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- SLIDE 6: REAL-LIFE EXAMPLE 1 — AIMAN (INTERACTIVE COMFORT SLIDER)     -->
<!-- ===================================================================== -->
<section class="slide" data-title="Aiman — Fresh Grad (RM 5,000)" data-kicker="Example 1: Aiman">
  <div class="slide-inner" id="personaSlide_aiman"></div>
</section>

<!-- ===================================================================== -->
<!-- SLIDE 7: REAL-LIFE EXAMPLE 2 — FARAH (INTERACTIVE COMFORT SLIDER)     -->
<!-- ===================================================================== -->
<section class="slide" data-title="Farah — Working Adult (RM 35,000)" data-kicker="Example 2: Farah">
  <div class="slide-inner" id="personaSlide_farah"></div>
</section>

<!-- ===================================================================== -->
<!-- SLIDE 8: REAL-LIFE EXAMPLE 3 — ENCIK RAZAK (INTERACTIVE SLIDER + CAPS)-->
<!-- ===================================================================== -->
<section class="slide" data-title="Encik Razak — High Saver (RM 450,000)" data-kicker="Example 3: Encik Razak">
  <div class="slide-inner" id="personaSlide_razak"></div>
</section>

<!-- ===================================================================== -->
<!-- SLIDE 9: WEB PROTOTYPE — SIMPLE PLANNER INTERACTIVE TOUR              -->
<!-- ===================================================================== -->
<section class="slide" data-title="Simple Planner — Built for Everyone" data-kicker="The Web App">
  <div class="slide-inner">
    <div class="s-head">
      <div class="s-head-row">
        <div>
          <div class="kicker">THE WEB PROTOTYPE · ZERO JARGON NEEDED</div>
          <h2 class="s-title" style="margin-top:4px;">Designed for Everyday Malaysians — Not Just Programmers</h2>
          <p class="s-sub">Click any step on the left to spotlight that exact feature inside our live Streamlit <strong>Simple Planner</strong>.</p>
        </div>
        <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
          <a class="btn-primary" style="padding:7px 14px; font-size:12.5px; text-decoration:none;" href="https://hafymranfypportfoliooptimizer.streamlit.app/" target="_blank" rel="noopener">↗ Open Live Web App</a>
          <button class="btn-light" onclick="openZoom('simple')">🔍 Fullscreen Screenshot</button>
        </div>
      </div>
    </div>

    <div class="split-app">
      <div class="hotspot-list" id="hsList">
        <div class="hs-card active" onclick="setHotspot(0)">
          <h4>1. Enter 2 Simple Numbers</h4>
          <p>Type your total savings (RM) and monthly income — or tap one of the 3 Malaysian sample buttons (Fresh Grad, Working Adult, High Saver).</p>
        </div>
        <div class="hs-card" style="border-left-color:var(--blue);" onclick="setHotspot(1)">
          <h4>2. Pick Your Comfort Goal</h4>
          <p>Just tap <strong>Grow faster</strong>, <strong>Balanced</strong>, or <strong>Easy cash</strong> — no need to understand Pareto curves or TOPSIS formulas!</p>
        </div>
        <div class="hs-card" style="border-left-color:var(--violet);" onclick="setHotspot(2)">
          <h4>3. See Exact Ringgit Under Official Logos</h4>
          <p>Instantly view how many Ringgit go into ASB, KWSP, Tabung Haji, SSPN &amp; TNG GO+ — with automatic cap, tax &amp; Zakat verification.</p>
        </div>
      </div>

      <div class="browser-frame">
        <div class="browser-bar">
          <div class="dots"><span></span><span></span><span></span></div>
          <span>Smart Shariah Savings Planner — Simple Planner (Default Page)</span>
          <span style="color:var(--emerald);">Click image to zoom</span>
        </div>
        <div class="browser-img-wrap" onclick="openZoom('simple')">
          <div class="img-stage">
            <img id="imgSimple" alt="Simple Planner Streamlit UI" />
            <div class="hs-ring" id="hsRing" style="top:14.5%; left:16%; width:30%; height:9.5%;"></div>
          </div>
        </div>
      </div>
    </div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- SLIDE 10: INTERACTIVE PARETO EXPLORER + INSTRUMENTS & LAB VIEWS       -->
<!-- ===================================================================== -->
<section class="slide" data-title="Interactive Pareto Lab & App Views" data-kicker="Pareto Lab">
  <div class="slide-inner">
    <div class="s-head">
      <div class="s-head-row">
        <div>
          <div class="kicker">INTERACTIVE PARETO EXPLORER &amp; FULL APP VIEWS</div>
          <h2 class="s-title" style="margin-top:4px;">Hover Any AI Portfolio Point — Or Preview the Other App Pages</h2>
          <p class="s-sub">Inspect all 100 real NSGA-II solutions vs. AKPK &amp; Naive 1/N on the left, and switch between app views on the right.</p>
        </div>
      </div>
    </div>

    <div class="split-lab">
      <!-- Live Hoverable Pareto Frontier SVG -->
      <div class="card pareto-card">
        <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px;">
          <div class="pill-group" id="labPersonaBtns">
            <button class="pill-btn" data-p="aiman" onclick="setLabPersona('aiman')">Aiman (5k)</button>
            <button class="pill-btn active" data-p="farah" onclick="setLabPersona('farah')">Farah (35k)</button>
            <button class="pill-btn" data-p="razak" onclick="setLabPersona('razak')">Encik Razak (450k)</button>
          </div>
          <span class="badge b-emerald tnum" id="labHvBadge">HV = 0.039231 · 100% Feasible</span>
        </div>

        <div class="svg-wrap" id="labSvgWrap" style="flex:1; min-height:230px;"></div>

        <div class="point-inspector" id="labInspector"></div>
      </div>

      <!-- Right: Instruments Guide / Technical Lab Switcher -->
      <div class="browser-frame">
        <div class="browser-bar">
          <div class="pill-group" style="padding:2px;">
            <button class="pill-btn active" id="tabGuideBtn" onclick="setAppTab('guide')" style="padding:4px 10px; font-size:11.5px;">Instruments Guide</button>
            <button class="pill-btn" id="tabLabBtn" onclick="setAppTab('lab')" style="padding:4px 10px; font-size:11.5px;">Technical Lab</button>
          </div>
          <button class="btn-light" style="padding:4px 10px; font-size:11px;" onclick="openZoom(currentAppTab)">🔍 Zoom</button>
        </div>
        <div class="browser-img-wrap" onclick="openZoom(currentAppTab)">
          <img id="imgAppSwitch" alt="Streamlit App View" />
        </div>
        <div style="padding:8px 14px; border-top:1px solid var(--border); font-size:12px; color:var(--subtext); text-align:center;" id="appSwitchCap">
          <strong>For Beginners:</strong> Visual cheat sheet of yields, withdrawal speed, Zakat &amp; Malaysian limits.
        </div>
      </div>
    </div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- SLIDE 11: VERIFIED & TRUSTWORTHY + EXAMINER DEEP-DIVE                 -->
<!-- ===================================================================== -->
<section class="slide" data-title="Verified & Trustworthy (Examiner Proof)" data-kicker="Verification">
  <div class="slide-inner">
    <div class="s-head">
      <div class="kicker">VERIFIED &amp; TRUSTWORTHY · 5-LAYER VALIDATION</div>
      <h2 class="s-title">How Do We Know the AI's Recommendations Are Accurate?</h2>
      <p class="s-sub">Every number, persona, and NSGA-II frontier was cross-checked against official Malaysian data, automated tests, and exact math solvers.</p>
    </div>

    <div class="grid-2x2">
      <div class="card proof-card" style="border-top-color:var(--emerald);">
        <div class="proof-top">
          <div class="proof-stat b-emerald tnum">100%</div>
          <div class="proof-title">Rule &amp; Statutory Cap Compliance</div>
        </div>
        <p class="proof-desc"><strong>300 / 300</strong> generated AI portfolios obey every Malaysian limit, tax cliff, and Zakat rule with <strong>RM 0.0000</strong> violation — backed by <strong>6/6</strong> boundary tests &amp; <strong>111/111</strong> automated <code>pytest</code> checks.</p>
      </div>

      <div class="card proof-card" style="border-top-color:var(--blue);">
        <div class="proof-top">
          <div class="proof-stat b-blue tnum">99.2–99.9%</div>
          <div class="proof-title">Near-Exact Mathematical Perfection</div>
        </div>
        <p class="proof-desc">Independently checked against an exact Linear Programming solver (<strong>HiGHS</strong>): NSGA-II captures <strong>99.21% to 99.88%</strong> of theoretical optimal Hypervolume (mean return gap just <strong>0.002%–0.016% p.a.</strong>)!</p>
      </div>

      <div class="card proof-card" style="border-top-color:var(--violet);">
        <div class="proof-top">
          <div class="proof-stat b-violet tnum">+0.80–2.43%</div>
          <div class="proof-title">Outperforms AKPK &amp; Equal Split</div>
        </div>
        <p class="proof-desc">Beats Naive 1/N and deterministic AKPK rules on feasible net post-Zakat return across M40 &amp; T20 profiles — earning up to <strong>+RM 5,330/yr</strong> more than 1/N without breaking BNM's RM 20k e-wallet cap.</p>
      </div>

      <div class="card proof-card" style="border-top-color:var(--amber-br);">
        <div class="proof-top">
          <div class="proof-stat b-amber tnum">~2.2 sec</div>
          <div class="proof-title">Grounded in Official Malaysian Data</div>
        </div>
        <p class="proof-desc">Anchored to official 2017–2025 yields (ASNB, TH, EPF, PTPTN, Principal) plus <strong>DOSM HIS 2022</strong> tiers, <strong>LHDN YA 2023–2025</strong> tax brackets, and <strong>PPZ-MAIWP 2024</strong> 85g gold Nisab.</p>
      </div>
    </div>

    <!-- Interactive Examiner Q&A Drawer Triggers -->
    <div class="examiner-dock">
      <div>
        <div class="lbl">🎓 EXAMINER DEEP-DIVE EVIDENCE (CLICK TO INSPECT EXACT TABLES)</div>
        <div style="font-size:12px; color:#CBD5E1;">Quick viva answers for technical or methodology questions without cluttering the slide.</div>
      </div>
      <div style="display:flex; gap:8px; flex-wrap:wrap;">
        <button class="ex-btn" onclick="openExaminer('personas')">1. Persona Derivation (DOSM/LHDN)</button>
        <button class="ex-btn" onclick="openExaminer('lp')">2. Exact LP &amp; 5-Seed Proof</button>
        <button class="ex-btn" onclick="openExaminer('tests')">3. 6/6 Boundary Tests</button>
        <button class="ex-btn" onclick="openExaminer('tuning')">4. Ch. 4 Parameter Tuning</button>
      </div>
    </div>
  </div>
</section>

<!-- ===================================================================== -->
<!-- SLIDE 12: CONCLUSION & LIVE DEMO                                      -->
<!-- ===================================================================== -->
<section class="slide dark" data-title="Conclusion & Live Demo" data-kicker="Thank You">
  <div class="slide-inner hero-wrap">
    <div>
      <div class="kicker">KEY TAKEAWAYS &amp; LIVE DEMO</div>
      <h2 class="hero-h1" style="font-size:clamp(30px, 3.6vw, 46px); margin-top:12px;">Smart Shariah Wealth Planning — <span>Made Simple.</span></h2>
    </div>

    <div class="grid-3">
      <div class="dark-card">
        <div class="num">01</div>
        <h4>Tailored to Malaysia</h4>
        <p>Models real ASB, Tabung Haji, KWSP Shariah, Simpan SSPN &amp; TNG GO+ rules — including statutory caps, LHDN tax relief, and 2.5% Nisab Zakat.</p>
      </div>
      <div class="dark-card">
        <div class="num">02</div>
        <h4>100 Choices, Not 1 Guess</h4>
        <p>NSGA-II generates 100 compliant trade-off portfolios in ~2.2 seconds, verified within 99.2%–99.9% of mathematical optimality.</p>
      </div>
      <div class="dark-card">
        <div class="num">03</div>
        <h4>Built for Real People</h4>
        <p>A clean, 3-page web-deployable Streamlit app that turns Intelligent Systems research into a tool anyone can understand in 30 seconds.</p>
      </div>
    </div>

    <div class="finale-banner">
      <div>
        <div style="font-size:clamp(24px, 2.5vw, 34px); font-weight:900; color:#FFFFFF;">Terima Kasih · Thank You!</div>
        <div style="font-size:14.5px; color:#D1FAE5; margin-top:6px;">
          Questions &amp; Live Web Prototype Demo<br>
          <strong>Muhammad Hafiy Imran Bin Khumaidi (2025189891)</strong> · UiTM CS259
        </div>
      </div>
      <div style="display:flex; flex-direction:column; gap:8px; min-width:320px;">
        <a class="btn-primary" style="justify-content:center; background:#FFFFFF; color:#065F46; box-shadow:0 8px 20px rgba(0,0,0,0.18); text-decoration:none; white-space:nowrap;" href="https://hafymranfypportfoliooptimizer.streamlit.app/" target="_blank" rel="noopener">🚀 Launch Live Streamlit App ↗</a>
        <div style="display:flex; gap:8px;">
          <a class="btn-ghost" style="flex:1; justify-content:center; white-space:nowrap;" href="https://github.com/fymran/fyp_portfolio_optimizer" target="_blank" rel="noopener">↗ GitHub Repo</a>
          <button class="btn-ghost" style="flex:1; justify-content:center; white-space:nowrap;" onclick="copyAppUrl()">📋 Copy App URL</button>
          <button class="btn-ghost" style="justify-content:center; white-space:nowrap;" onclick="goSlide(0)">↺ Restart</button>
        </div>
        <div style="font-size:11.5px; color:#A7F3D0; text-align:center; font-weight:600; letter-spacing:0.01em;">hafymranfypportfoliooptimizer.streamlit.app</div>
      </div>
    </div>
  </div>
</section>

</main>

<!-- ── Bottom Presenter HUD Dock ────────────────────────────────── -->
<nav class="hud" aria-label="Presentation Controls">
  <button class="hud-btn" onclick="prevSlide()" title="Previous (Left Arrow)">← Prev</button>
  <button class="hud-btn hud-counter tnum" id="hudCounter" onclick="openOverview()" title="Slide Overview (G)">1 / 12</button>
  <button class="hud-btn" onclick="nextSlide()" title="Next (Right Arrow / Space)">Next →</button>
  <div class="hud-sep"></div>
  <button class="hud-btn" id="notesBtn" onclick="toggleNotes()" title="Speaker Notes (S)">📝 Notes</button>
  <button class="hud-btn" onclick="openOverview()" title="All Slides Grid (G)">⊞ Grid</button>
  <button class="hud-btn" onclick="toggleFullscreen()" title="Fullscreen (F)">⛶ Full</button>
</nav>

<!-- ── Presenter Speaker Notes Drawer ───────────────────────────── -->
<aside class="notes-drawer" id="notesDrawer">
  <div class="notes-head">
    <span class="tag" id="notesSlideLbl">SPEAKER NOTES · SLIDE 1</span>
    <div class="timer-box">
      <span class="tnum" id="timerDisplay">00:00</span>
      <button class="ex-btn" style="padding:3px 9px; font-size:11px;" id="timerToggleBtn" onclick="toggleTimer()">Start</button>
      <button class="ex-btn" style="padding:3px 9px; font-size:11px;" onclick="resetTimer()">Reset</button>
      <button class="ex-btn" style="padding:3px 9px; font-size:11px;" onclick="toggleNotes()">✕</button>
    </div>
  </div>
  <div class="notes-text" id="notesText"></div>
</aside>

<!-- ── Slide Overview Grid Overlay ──────────────────────────────── -->
<div class="overlay" id="overviewOverlay" onclick="if(event.target===this) closeOverlays()">
  <div class="modal-box">
    <div class="modal-head">
      <div>
        <div class="kicker">NAVIGATION</div>
        <h3 style="font-size:20px; font-weight:800; margin-top:4px;">All 12 Slides — Jump Anywhere</h3>
      </div>
      <button class="modal-close" onclick="closeOverlays()">✕</button>
    </div>
    <div class="grid-overview" id="overviewGrid"></div>
  </div>
</div>

<!-- ── Examiner Deep-Dive Modal ─────────────────────────────────── -->
<div class="overlay" id="examinerOverlay" onclick="if(event.target===this) closeOverlays()">
  <div class="modal-box">
    <div class="modal-head">
      <div>
        <div class="kicker" id="exModalKicker">EXAMINER VERIFICATION</div>
        <h3 style="font-size:20px; font-weight:800; margin-top:4px;" id="exModalTitle"></h3>
      </div>
      <button class="modal-close" onclick="closeOverlays()">✕</button>
    </div>
    <div id="exModalBody"></div>
  </div>
</div>

<!-- ── Fullscreen Screenshot Zoom Modal ─────────────────────────── -->
<div class="overlay" id="zoomOverlay" onclick="closeOverlays()">
  <img class="zoom-img" id="zoomImg" alt="Zoomed Screenshot" />
</div>

<script>
const REAL_DATA = __REAL_DATA_JSON__;
const ASSETS_IMG = __ASSETS_IMG_JSON__;

const INST_META = [
  { code:"ASB",  key:"asb",    name:"ASB",          full:"Amanah Saham Bumiputera",     ret:5.84, liq:7.0, access:"Easy (1–3 days)",   cap:"Max RM 300,000",   zakat:"2.5% Zakat applies",  zGood:false, taxGood:false, color:"#0284C7", blurb:"Strong steady dividend for core Malaysian wealth growth." },
  { code:"TH",   key:"th",     name:"Tabung Haji",  full:"Lembaga Tabung Haji",         ret:3.11, liq:7.0, access:"Easy (with notice)", cap:"No account limit", zakat:"Zakat ALREADY paid",  zGood:true,  taxGood:false, color:"#047857", blurb:"Safe pilgrimage savings; TH pays Zakat automatically." },
  { code:"KWSP", key:"kwsp",   name:"KWSP Shariah", full:"EPF Simpanan Shariah",        ret:5.61, liq:1.0, access:"Locked (1/10)",      cap:"No account limit", zakat:"Deferred til retired",zGood:true,  taxGood:false, color:"#D97706", blurb:"High long-term dividend for funds you can lock away." },
  { code:"SSPN", key:"sspn",   name:"Simpan SSPN",  full:"Skim Simpanan Pendidikan",    ret:3.76, liq:2.0, access:"Education (2/10)",   cap:"Tax relief ≤ RM 8k", zakat:"2.5% Zakat applies", zGood:false, taxGood:true,  color:"#6D28D9", blurb:"Huge LHDN tax boost on first RM 8,000 for taxpayers!" },
  { code:"GO+",  key:"goplus", name:"TNG GO+",      full:"Touch 'n Go eWallet GO+",     ret:2.76, liq:10.0,access:"Instant 24/7 (10/10)",cap:"Max RM 20,000",   zakat:"2.5% Zakat applies",  zGood:false, taxGood:false, color:"#0EA5E9", blurb:"Instant daily e-wallet cash-out for emergencies." }
];

const SPEAKER_NOTES = [
  "Assalamualaikum and welcome! Today I want to explain my Final Year Project in plain, everyday terms. Almost every Malaysian Muslim faces the same question: when you save money, how do you split it across ASB, Tabung Haji, KWSP, SSPN, and TNG GO+ so you earn more, keep emergency cash ready, save on LHDN tax, and fulfil Zakat properly? Feel free to hover over any logo to see its verified rules.",
  "Why is this a hard problem? Three everyday rules collide: profit vs. cash-access tug-of-war, strict local caps (RM 300k ASB, RM 20k TNG GO+, RM 8k SSPN relief), and progressive LHDN tax + RM 25k Zakat Nisab. Click the 0%, 6%, and 25% buttons below to show how the exact same RM 8,000 in SSPN jumps from 3.76% to 26.26% post-Zakat effective yield!",
  "Here are the 5 official Malaysian Shariah accounts modeled using 2017–2025 dividends and 2021–2025 TNG GO+ daily yields. Use the top filter pills to highlight why no single account wins at everything — each serves a distinct role.",
  "Many beginners guess 'just put 20% in each account.' Toggle between Equal 20% Split, AKPK, and Our AI on Encik Razak (RM 450,000): Equal 20% puts RM 90,000 into TNG GO+ — illegally breaching the RM 20,000 e-wallet cap by +RM 70,000 while losing RM 5,330/year compared to our AI!",
  "How does NSGA-II work without math jargon? Click 'Watch AI Evolve' to play our real recorded NSGA-II run from Generation 1 to 200 on Farah: watch 100 candidate plans evolve from scattered dots into a smooth, 100%-compliant Pareto curve in just 2.2 seconds.",
  "Example 1: Aiman (B40 fresh grad, RM 5,000, 0% tax, below RM 25k Nisab). Drag the Comfort Slider live! Across every comfort setting, the AI focuses on ASB + TNG GO+ and skips SSPN completely because Aiman gets RM 0 tax relief at 0% tax.",
  "Example 2: Farah (M40 working adult, RM 35,000, 6% tax, above Nisab). Drag the Comfort Slider: at Grow Faster the AI uses KWSP + RM 8k SSPN for 5.98% net yield; at Balanced it puts RM 26,950 in ASB + RM 7,833 in SSPN right at the RM 8k tax cliff — beating AKPK by +RM 155/yr.",
  "Example 3: Encik Razak (T20 high saver, RM 450,000, 25% tax, ALL caps active). Watch the two green Statutory Cap Guard bars as you drag the slider from 0 to 99: ASB NEVER crosses RM 300,000 and TNG GO+ NEVER crosses RM 20,000, while capturing the full RM 2,000 tax relief and beating AKPK by +RM 3,587/yr!",
  "Most AI research stays trapped in code scripts. So we built a friendly 3-page Streamlit web app. Click steps 1, 2, and 3 on the left to spotlight each section of the Simple Planner — or click the screenshot to zoom full screen.",
  "For examiners and finance-savvy users, hover or click ANY of the 100 real Pareto dots on the left chart to inspect its exact 5-account Ringgit split vs. AKPK and Naive 1/N. On the right, switch between the beginner Instruments Guide and the Technical Lab screenshots.",
  "How do we verify the AI's outputs? Five complementary layers: 100% cap compliance & 111 pytest passes, 99.2%–99.9% attainment against an exact HiGHS LP solver, outperformance over AKPK & 1/N, and primary DOSM/LHDN/PPZ grounding. Click any Examiner Deep-Dive button at the bottom if a panel member asks for exact tables!",
  "To conclude: we combine official Malaysian Shariah rules with verified NSGA-II optimisation in a beginner-friendly web prototype — now deployed live at hafymranfypportfoliooptimizer.streamlit.app. Click 'Launch Live Streamlit App' to try it live right now! Thank you for listening — I am ready for your questions!"
];

const fmtRM = (v, dec=0) => "RM " + Number(v).toLocaleString("en-MY", { minimumFractionDigits: dec, maximumFractionDigits: dec });
const fmtNum = (v, dec=2) => (Math.round((Number(v) + 1e-9) * Math.pow(10, dec)) / Math.pow(10, dec)).toFixed(dec);
const fmtPct = (v, dec=1) => fmtNum(v, dec) + "%";

/* ── Slide Navigation Engine ──────────────────────────────────── */
const slides = Array.from(document.querySelectorAll(".slide"));
let cur = 0;

function goSlide(idx) {
  const target = Math.max(0, Math.min(slides.length - 1, idx));
  if (target === cur && slides[cur].classList.contains("active")) return;
  const forward = target > cur;
  slides[cur].classList.remove("active");
  slides[cur].classList.toggle("prev-out", forward);
  cur = target;
  slides.forEach((s, i) => {
    if (i !== cur) s.classList.remove("active");
    if (i < cur) s.classList.add("prev-out");
    else s.classList.remove("prev-out");
  });
  slides[cur].classList.add("active");
  slides[cur].scrollTop = 0;
  updateHud();
  if (history.replaceState) history.replaceState(null, "", "#slide-" + (cur + 1));
}
function nextSlide() { goSlide(cur + 1); }
function prevSlide() { goSlide(cur - 1); }

function updateHud() {
  document.getElementById("hudCounter").textContent = `${cur + 1} / ${slides.length}`;
  document.getElementById("progressFill").style.width = `${((cur + 1) / slides.length) * 100}%`;
  document.getElementById("notesSlideLbl").textContent = `SPEAKER NOTES · SLIDE ${cur + 1} OF ${slides.length}`;
  document.getElementById("notesText").textContent = SPEAKER_NOTES[cur];
}

/* ── Keyboard & Touch Support ─────────────────────────────────── */
document.addEventListener("keydown", (e) => {
  const tag = (e.target.tagName || "").toLowerCase();
  if (e.key === "Escape") { closeOverlays(); document.getElementById("notesDrawer").classList.remove("open"); document.getElementById("notesBtn").classList.remove("active"); return; }
  if (tag === "input" || tag === "textarea") return;
  if (document.querySelector(".overlay.open")) return;

  if (e.key === "ArrowRight" || e.key === "PageDown" || e.key === " ") { e.preventDefault(); nextSlide(); }
  else if (e.key === "ArrowLeft" || e.key === "PageUp") { e.preventDefault(); prevSlide(); }
  else if (e.key === "Home") { e.preventDefault(); goSlide(0); }
  else if (e.key === "End") { e.preventDefault(); goSlide(slides.length - 1); }
  else if (e.key.toLowerCase() === "s") { toggleNotes(); }
  else if (e.key.toLowerCase() === "g") { openOverview(); }
  else if (e.key.toLowerCase() === "f") { toggleFullscreen(); }
});

let touchX = null;
document.addEventListener("touchstart", (e) => { if (e.touches.length === 1) touchX = e.touches[0].clientX; }, { passive: true });
document.addEventListener("touchend", (e) => {
  if (touchX === null || e.changedTouches.length !== 1) return;
  const dx = e.changedTouches[0].clientX - touchX;
  touchX = null;
  if (Math.abs(dx) > 60 && !document.querySelector(".overlay.open")) {
    if (dx < 0) nextSlide(); else prevSlide();
  }
}, { passive: true });

/* ── HUD Controls: Notes, Timer, Overview, Fullscreen, Toast ─── */
function toggleNotes() {
  const d = document.getElementById("notesDrawer");
  const open = d.classList.toggle("open");
  document.getElementById("notesBtn").classList.toggle("active", open);
}
let timerSec = 0, timerHandle = null;
function renderTimer() {
  const m = String(Math.floor(timerSec / 60)).padStart(2, "0");
  const s = String(timerSec % 60).padStart(2, "0");
  document.getElementById("timerDisplay").textContent = `${m}:${s}`;
}
function toggleTimer() {
  const btn = document.getElementById("timerToggleBtn");
  if (timerHandle) { clearInterval(timerHandle); timerHandle = null; btn.textContent = "Resume"; }
  else { timerHandle = setInterval(() => { timerSec++; renderTimer(); }, 1000); btn.textContent = "Pause"; }
}
function resetTimer() { clearInterval(timerHandle); timerHandle = null; timerSec = 0; renderTimer(); document.getElementById("timerToggleBtn").textContent = "Start"; }

function openOverview() {
  const g = document.getElementById("overviewGrid");
  g.innerHTML = slides.map((s, i) => `
    <button class="ov-card ${i === cur ? "current" : ""}" onclick="closeOverlays(); goSlide(${i});">
      <div class="ov-n">SLIDE ${String(i + 1).padStart(2, "0")} · ${s.dataset.kicker || ""}</div>
      <div class="ov-t">${s.dataset.title || ""}</div>
      <div class="ov-s">${i === cur ? "● Currently viewing" : "Click to jump →"}</div>
    </button>
  `).join("");
  document.getElementById("overviewOverlay").classList.add("open");
}
function closeOverlays() {
  document.querySelectorAll(".overlay").forEach(o => o.classList.remove("open"));
}
function toggleFullscreen() {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
  else document.exitFullscreen?.();
}
function showToast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg; t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 2000);
}
function copyAppUrl() {
  const url = "https://hafymranfypportfoliooptimizer.streamlit.app/";
  navigator.clipboard?.writeText(url).then(() => showToast("Copied live URL: " + url)).catch(() => showToast(url));
}

/* ── SLIDE 1: Hero Interactive Logos ──────────────────────────── */
let heroSel = 0;
function renderHeroLogos() {
  const wrap = document.getElementById("heroLogos");
  wrap.innerHTML = INST_META.map((m, i) => `
    <div class="hero-logo-card ${i === heroSel ? "selected" : ""}" onmouseenter="selectHeroLogo(${i})" onclick="selectHeroLogo(${i})">
      <img src="${ASSETS_IMG[m.key]}" alt="${m.name}" />
      <div class="lbl">${m.name}</div>
    </div>
  `).join("");
  const m = INST_META[heroSel];
  document.getElementById("heroLogoInfo").innerHTML = `
    <div><strong style="color:#34D399;">${m.name} (${m.full}):</strong> ${m.blurb}</div>
    <div style="display:flex; gap:8px; flex-wrap:wrap;">
      <span class="badge b-emerald tnum">${m.ret.toFixed(2)}% / yr</span>
      <span class="badge b-blue">${m.access}</span>
      <span class="badge b-amber">${m.cap}</span>
      <span class="badge b-violet">${m.zakat}</span>
    </div>
  `;
}
function selectHeroLogo(i) { heroSel = i; renderHeroLogos(); }

/* ── SLIDE 2: SSPN Tax-Cliff Reality Check ────────────────────── */
function setTaxDemo(tau) {
  document.querySelectorAll("#taxDemoBtns .pill-btn").forEach(b => {
    const active = Number(b.dataset.tau) === tau;
    b.classList.toggle("active", active);
    b.style.color = active ? "var(--emerald)" : "#CBD5E1";
  });
  const baseRM = 8000 * 0.0376; // 300.80
  const taxRM = 8000 * (tau / 100);
  const zakatRM = tau > 0 ? 8000 * 0.025 : 0; // below Nisab for Aiman (0%), above for M40/T20
  const netRM = baseRM + taxRM - zakatRM;
  const effPct = (netRM / 8000) * 100;
  const baseW = (3.76 / 30) * 100;
  const boostW = (tau / 30) * 100;

  document.getElementById("taxDemoOut").innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:8px; margin-bottom:7px;">
      <span style="font-size:13px; color:#CBD5E1;">Base dividend <strong style="color:#38BDF8;">RM 301</strong> (3.76%) + Tax saved <strong style="color:#34D399;">${fmtRM(taxRM)}</strong> (${tau}%)${zakatRM ? " − Zakat RM 200" : " (Zakat exempt)"}</span>
      <span class="tnum" style="font-size:20px; font-weight:900; color:#34D399;">${fmtPct(effPct, 2)} net · ${fmtRM(netRM)}/yr</span>
    </div>
    <div class="tax-meter-track">
      <div class="tax-seg-base" style="width:${baseW}%;"></div>
      <div class="tax-seg-boost" style="width:${boostW}%;"></div>
    </div>
    <div style="font-size:11.5px; color:#94A3B8; margin-top:6px;">
      ${tau === 0 ? "At 0% tax, SSPN gives zero tax boost — ASB (5.84%) easily beats it!"
        : tau === 6 ? "At 6% tax, the first RM 8,000 in SSPN jumps to 7.26% post-Zakat — beating ASB (3.34% post-Zakat)!"
        : "At 25% tax, the first RM 8,000 in SSPN earns an extraordinary 26.26% post-Zakat — RM 2,000 instant LHDN saving!"}
    </div>
  `;
}

/* ── SLIDE 3: 5 Accounts Filter Explorer ──────────────────────── */
function renderAccounts(filter = "all") {
  const notes = {
    all: ["No Single Account Wins at Everything", "ASB & KWSP pay the highest returns, TNG GO+ gives instant 24/7 cash, Tabung Haji & KWSP avoid extra Zakat drag, and Simpan SSPN unlocks LHDN tax savings."],
    profit: ["Highest Yearly Profit: ASB (5.84%) & KWSP Shariah (5.61%)", "ASB leads with easy 1–3 day withdrawals (capped at RM 300k), while KWSP offers 5.61% with no ceiling if you can lock funds long-term."],
    cash: ["Fastest Emergency Cash: TNG GO+ (10/10) + ASB & Tabung Haji (7/10)", "TNG GO+ offers instant 24/7 e-wallet cash-out up to RM 20,000; ASB and Tabung Haji provide convenient 1–3 day access for larger balances."],
    zakat: ["Zakat-Advantaged Accounts: Tabung Haji & KWSP Shariah", "Once total savings reach RM 25,000 (Nisab), ASB/SSPN/GO+ incur 2.5% Zakat — whereas Tabung Haji already pays Zakat internally and KWSP is deferred until withdrawal."],
    tax: ["LHDN Tax Relief Champion: Simpan SSPN (Up to RM 8,000/yr)", "Every Ringgit up to RM 8,000 gives an instant 6%–25% tax deduction for M40/T20 parents — making the first RM 8k the highest-returning slice in Malaysia!"]
  };
  const match = (m) => {
    if (filter === "all") return true;
    if (filter === "profit") return m.ret >= 5.5;
    if (filter === "cash") return m.liq >= 7.0;
    if (filter === "zakat") return m.zGood;
    if (filter === "tax") return m.taxGood;
    return true;
  };
  document.getElementById("acctGrid").innerHTML = INST_META.map(m => {
    const hi = match(m);
    const cls = filter === "all" ? "" : (hi ? "spotlight" : "dimmed");
    return `
      <div class="card acct-card ${cls}" style="border-top-color:${m.color};">
        <div class="logo-box"><img src="${ASSETS_IMG[m.key]}" alt="${m.name}" /></div>
        <div class="acct-name">${m.name}</div>
        <div class="acct-rate tnum">${m.ret.toFixed(2)}% / yr</div>
        <div class="mini-bar-wrap">
          <div class="mini-bar-lbl"><span>Profit</span><span class="tnum">${m.ret.toFixed(2)}%</span></div>
          <div class="mini-bar"><div style="width:${(m.ret / 6.2) * 100}%; background:${m.color};"></div></div>
        </div>
        <div class="mini-bar-wrap">
          <div class="mini-bar-lbl"><span>Cash Access</span><span class="tnum">${m.liq.toFixed(0)}/10</span></div>
          <div class="mini-bar"><div style="width:${m.liq * 10}%; background:#10B981;"></div></div>
        </div>
        <div class="acct-meta"><strong>Limit:</strong> ${m.cap}<br><span style="color:${m.zGood ? "var(--emerald)" : "var(--violet)"}; font-weight:700;">${m.zakat}</span></div>
        <div class="acct-blurb">${m.blurb}</div>
      </div>
    `;
  }).join("");
  document.getElementById("acctFilterNote").innerHTML = `<div><h5>${notes[filter][0]}</h5><p>${notes[filter][1]}</p></div>`;
}
function filterAccounts(f, btn) {
  document.querySelectorAll("#acctFilters .pill-btn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  renderAccounts(f);
}

/* ── SLIDE 4: Interactive Strategy Showdown ───────────────────── */
let sdPersona = "razak", sdStrat = "naive";
function setShowdownPersona(p) { sdPersona = p; renderShowdown(); }
function setShowdownStrat(s) { sdStrat = s; renderShowdown(); }

function renderShowdown() {
  document.querySelectorAll("#sdPersonaBtns .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.p === sdPersona));
  document.querySelectorAll("#sdStratBtns .pill-btn").forEach(b => {
    b.classList.remove("active", "active-red", "active-amber", "active-emerald");
    if (b.dataset.s === sdStrat) {
      b.classList.add(sdStrat === "naive" ? "active-red" : (sdStrat === "akpk" ? "active-amber" : "active-emerald"));
    }
  });

  const P = REAL_DATA.personas[sdPersona];
  const aiBal = P.pareto[P.idx_bal];
  const sol = sdStrat === "naive" ? P.naive : (sdStrat === "akpk" ? P.akpk : { ...aiBal, feasible: true, asb_over: 0, go_over: 0 });
  const banner = document.getElementById("sdBanner");

  if (!sol.feasible) {
    banner.className = "alert-banner bad";
    banner.innerHTML = `
      <div>❌ ILLEGAL WALLET OVERFLOW: TNG GO+ receives ${fmtRM(sol.rm[4])} — exceeding the RM 20,000 cap by <strong>+${fmtRM(sol.go_over)} (+350%)</strong>!</div>
      <div class="tnum">Net Profit: ${fmtRM(sol.net_rm)}/yr (${sol.ret.toFixed(2)}%)</div>
    `;
  } else if (sdStrat === "ai") {
    const diffNaive = sol.net_rm - P.naive.net_rm;
    const diffAkpk = sol.net_rm - P.akpk.net_rm;
    banner.className = "alert-banner ok";
    banner.innerHTML = `
      <div>✅ 100% COMPLIANT AI PLAN: Zero cap violations · ${diffNaive >= 0 ? "+" : ""}${fmtRM(diffNaive)}/yr vs Equal 20% · ${diffAkpk >= 0 ? "+" : ""}${fmtRM(diffAkpk)}/yr vs AKPK!</div>
      <div class="tnum">Net Profit: ${fmtRM(sol.net_rm)}/yr (${sol.ret.toFixed(2)}%)</div>
    `;
  } else if (sdStrat === "naive") {
    const lost = aiBal.net_rm - sol.net_rm;
    banner.className = "alert-banner warn";
    banner.innerHTML = `
      <div>⚠️ INEFFICIENT SPLIT: Wastes lock-in &amp; misses smart rules — losing <strong>${fmtRM(lost)}/yr</strong> compared to Our AI (Balanced)!</div>
      <div class="tnum">Net Profit: ${fmtRM(sol.net_rm)}/yr (${sol.ret.toFixed(2)}%)</div>
    `;
  } else {
    const diff = aiBal.net_rm - sol.net_rm;
    banner.className = "alert-banner warn";
    banner.innerHTML = `
      <div>ℹ️ AKPK RULE-OF-THUMB: Safe &amp; compliant, but rigid (fixed 15% GO+, 0% KWSP) — leaves <strong>${diff > 1 ? fmtRM(diff) + "/yr" : "flexibility"}</strong> on the table vs. AI!</div>
      <div class="tnum">Net Profit: ${fmtRM(sol.net_rm)}/yr (${sol.ret.toFixed(2)}%)</div>
    `;
  }

  document.getElementById("sdCards").innerHTML = INST_META.map((m, i) => {
    const amt = sol.rm[i];
    const pct = sol.w[i] * 100;
    const breach = (i === 0 && sol.asb_over > 0) || (i === 4 && sol.go_over > 0);
    const active = pct >= 1.0;
    const cls = breach ? "breach-card" : (active ? "active-card" : "inactive-card");
    let note = m.cap;
    if (breach) note = `OVER LIMIT by +${fmtRM(i === 4 ? sol.go_over : sol.asb_over)}!`;
    else if (i === 3 && amt > 8050 && P.tau > 0) note = `RM ${Math.round(amt - 8000).toLocaleString()} gets 0% extra tax relief!`;
    else if (i === 3 && amt > 100 && P.tau === 0) note = "Locked for RM 0 tax relief!";
    else if (i === 3 && amt >= 7500 && P.tau > 0) note = `Saves ${fmtRM(sol.tax)} LHDN tax!`;

    return `
      <div class="card alloc-card ${cls}">
        ${breach ? '<div class="breach-tag">CAP BREACH!</div>' : ''}
        <div class="alloc-logo"><img src="${ASSETS_IMG[m.key]}" alt="${m.name}" /></div>
        <div style="font-size:12px; font-weight:800; color:var(--subtext);">${m.name}</div>
        <div class="alloc-rm tnum">${fmtRM(amt)}</div>
        <div class="alloc-bar"><div class="alloc-bar-fill" style="width:${Math.min(100, pct)}%;"></div></div>
        <div class="alloc-pct tnum">${pct.toFixed(1)}% of savings</div>
        <div class="alloc-note" style="${breach ? 'color:var(--red); font-weight:800;' : ''}">${note}</div>
      </div>
    `;
  }).join("");

  document.getElementById("sdCompareFoot").innerHTML = `
    <div style="display:flex; gap:18px; flex-wrap:wrap; font-size:13px;">
      <span><strong>Cash Access:</strong> <span class="tnum">${(sol.liq * 10).toFixed(1)} / 10</span></span>
      <span><strong>LHDN Tax Saved:</strong> <span class="tnum" style="color:var(--violet); font-weight:800;">${fmtRM(sol.tax)}</span></span>
      <span><strong>Annual Zakat:</strong> <span class="tnum">${fmtRM(sol.zakat)}</span></span>
    </div>
    <div style="display:flex; gap:8px;">
      <span class="badge b-slate tnum">1/N: ${P.naive.ret.toFixed(2)}%${P.naive.feasible ? "" : " (ILLEGAL)"}</span>
      <span class="badge b-amber tnum">AKPK: ${P.akpk.ret.toFixed(2)}%</span>
      <span class="badge b-emerald tnum">AI Balanced: ${fmtPct(aiBal.ret, 2)}</span>
    </div>
  `;
}

/* ── SLIDE 5: Live Real NSGA-II Evolution Simulator ───────────── */
let evoIdx = 0, evoTimer = null;
const EVO_EXPLAINS = [
  "Generation 1: The AI begins with 100 scattered random guesses — only 21 are near the top edge, and most waste potential profit or liquidity.",
  "Generation 3: Weak portfolios are eliminated and surviving plans blend together — the front starts pushing upward toward the RM 8,000 SSPN tax cliff.",
  "Generation 10: All 100 plans now sit on the non-dominated front! The AI has already discovered the SSPN + ASB + KWSP trade-off curve.",
  "Generation 25: Rapid convergence! Hypervolume jumps to 0.03867 (98.5% of final quality) as crowding distance spreads options evenly.",
  "Generation 50: Smooth, dense trade-off frontier across every comfort level from high-return KWSP+SSPN to high-liquidity GO++ASB.",
  "Generation 100: Fine-tuning precision — every RM 8,000 SSPN tax cliff and Zakat-saving shift is honed to within ~0.02% of exact math.",
  "Generation 200 (Final): Fully converged, 100% rule-compliant Pareto frontier (HV = 0.03924) — ready for the user to pick their comfort level!"
];

function renderEvoControls() {
  document.getElementById("evoGenBtns").innerHTML = REAL_DATA.evolution.map((e, i) => `
    <button class="pill-btn ${i === evoIdx ? "active-emerald" : ""}" style="padding:5px 9px; font-size:11.5px;" onclick="setEvoStep(${i})">G${e.gen}</button>
  `).join("");
}

function renderEvoChart() {
  const ev = REAL_DATA.evolution[evoIdx];
  const finalEv = REAL_DATA.evolution[REAL_DATA.evolution.length - 1];
  document.getElementById("evoGenVal").textContent = "Gen " + ev.gen;
  document.getElementById("evoNdVal").textContent = ev.n_nd + " / 100";
  document.getElementById("evoHvVal").textContent = ev.hv.toFixed(5);
  document.getElementById("evoCfrVal").textContent = ev.cfr.toFixed(1) + "%";
  document.getElementById("evoExplain").textContent = EVO_EXPLAINS[evoIdx];
  renderEvoControls();

  const W = 540, H = 265, pad = { l: 52, r: 20, t: 18, b: 42 };
  const xMin = 0.08, xMax = 0.92, yMin = 0.8, yMax = 6.3;
  const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
  const sy = y => H - pad.b - ((y - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);

  // Ghost final frontier polyline for reference
  const finalPts = [...finalEv.pts].sort((a, b) => a[0] - b[0]);
  const ghostPath = finalPts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ");

  const gridY = [1, 2, 3, 4, 5, 6].map(v => `
    <line x1="${pad.l}" y1="${sy(v)}" x2="${W - pad.r}" y2="${sy(v)}" stroke="#E2E8F0" stroke-dasharray="3,3"/>
    <text x="${pad.l - 8}" y="${sy(v) + 4}" text-anchor="end" font-size="10.5" fill="#64748B" font-weight="700">${v}%</text>
  `).join("");
  const gridX = [0.2, 0.4, 0.6, 0.8].map(v => `
    <line x1="${sx(v)}" y1="${pad.t}" x2="${sx(v)}" y2="${H - pad.b}" stroke="#E2E8F0" stroke-dasharray="3,3"/>
    <text x="${sx(v)}" y="${H - pad.b + 16}" text-anchor="middle" font-size="10.5" fill="#64748B" font-weight="700">${(v * 10).toFixed(0)}/10</text>
  `).join("");

  const dots = ev.pts.map(p => `
    <circle cx="${sx(p[0]).toFixed(1)}" cy="${sy(p[1]).toFixed(1)}" r="${ev.gen >= 50 ? 3.8 : 4.2}"
      fill="${ev.gen === 200 ? "#047857" : "#10B981"}" fill-opacity="${ev.gen >= 25 ? 0.86 : 0.68}" stroke="#FFFFFF" stroke-width="0.9"/>
  `).join("");

  document.getElementById("evoSvgWrap").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">
      ${gridY}${gridX}
      <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#94A3B8" stroke-width="1.3"/>
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#94A3B8" stroke-width="1.3"/>
      <path d="${ghostPath}" fill="none" stroke="#A7F3D0" stroke-width="2.5" stroke-dasharray="5,4"/>
      ${dots}
      <text x="${(pad.l + W - pad.r) / 2}" y="${H - 6}" text-anchor="middle" font-size="11.5" font-weight="800" fill="#334155">Cash Access Score (Higher = Faster Withdrawals →)</text>
      <text x="14" y="${(pad.t + H - pad.b) / 2}" text-anchor="middle" font-size="11.5" font-weight="800" fill="#334155" transform="rotate(-90 14 ${(pad.t + H - pad.b) / 2})">Net Yearly Return (%)</text>
      <text x="${W - pad.r - 4}" y="${pad.t + 12}" text-anchor="end" font-size="10.5" font-weight="700" fill="#047857">Dashed = Final Gen 200 Frontier</text>
    </svg>
  `;
}

function setEvoStep(i) {
  if (evoTimer) { clearInterval(evoTimer); evoTimer = null; document.getElementById("evoPlayBtn").textContent = "▶ Watch AI Evolve"; }
  evoIdx = i; renderEvoChart();
}
function toggleEvoPlay() {
  const btn = document.getElementById("evoPlayBtn");
  if (evoTimer) {
    clearInterval(evoTimer); evoTimer = null; btn.textContent = "▶ Watch AI Evolve";
    return;
  }
  evoIdx = 0; renderEvoChart();
  btn.textContent = "⏸ Pause";
  evoTimer = setInterval(() => {
    evoIdx++;
    if (evoIdx >= REAL_DATA.evolution.length) {
      clearInterval(evoTimer); evoTimer = null; btn.textContent = "↻ Replay Evolution";
      return;
    }
    renderEvoChart();
  }, 850);
}

/* ── SLIDES 6-8: Interactive Persona Slides with Comfort Slider ─ */
const PERSONA_CONFIG = {
  aiman: {
    kicker: "REAL-LIFE EXAMPLE 1 · INTERACTIVE COMFORT SLIDER",
    title: "Aiman — Fresh Graduate Saving RM 5,000",
    sub: "Young urban earner (B40) · Monthly income RM 1,200 · 0% income tax · Exempt from Zakat (< RM 25k)",
    badge: "AIMAN · B40 PROFILE",
    meta: "Total Savings: RM 5,000 · Tax: 0% · Zakat: Exempt",
    showCaps: false,
    noteFn: (sol, P) => sol.liq > 0.90
      ? "At 'Easy Cash', the AI moves nearly all RM 5,000 into TNG GO+ for 24/7 instant liquidity (10/10 access) — still skipping SSPN & KWSP completely."
      : sol.liq < 0.72
      ? "At 'Grow Faster', the AI places almost 100% into ASB (5.84% p.a.) because Aiman pays 0% tax and no Zakat — no locked account can beat ASB here!"
      : "At 'Balanced', the AI puts RM 4,208 in ASB + RM 792 in TNG GO+ — earning +1.14% more per year than splitting equally, with zero wasted lock-in in SSPN!"
  },
  farah: {
    kicker: "REAL-LIFE EXAMPLE 2 · INTERACTIVE COMFORT SLIDER",
    title: "Farah — Working Adult Saving RM 35,000",
    sub: "Mid-career professional (M40) · Monthly income RM 4,500 · 6% income tax · Zakat active (≥ RM 25k)",
    badge: "FARAH · M40 PROFILE",
    meta: "Total Savings: RM 35,000 · Tax: 6% · Zakat: Active",
    showCaps: false,
    noteFn: (sol, P) => sol.liq < 0.30
      ? `At 'Grow Faster', the AI locks in the full RM 8,000 SSPN tax sweet spot (saving ${fmtRM(sol.tax)}) and shifts the rest into Zakat-deferred KWSP (5.61%) — reaching ${sol.ret.toFixed(2)}% net return!`
      : sol.liq > 0.72
      ? `At 'Easy Cash', the AI shifts money into instant TNG GO+ (${fmtRM(sol.rm[4])}) and ASB (${fmtRM(sol.rm[0])}) for ${(sol.liq*10).toFixed(1)}/10 cash speed — staying safely under RM 20k GO+ cap.`
      : `At 'Balanced', the AI spots the RM 8,000 SSPN tax cliff (${fmtRM(sol.rm[3])} → ${fmtRM(sol.tax)} tax saved!) and puts ${fmtRM(sol.rm[0])} in ASB — beating AKPK by +0.44% p.a. (+RM 155/yr)!`
  },
  razak: {
    kicker: "REAL-LIFE EXAMPLE 3 · INTERACTIVE SLIDER + LIVE CAP GUARDS",
    title: "Encik Razak — High Saver With RM 450,000",
    sub: "Senior manager (T20) · Monthly income RM 18,000 · 25% income tax · ALL Malaysian caps & Zakat active",
    badge: "ENCIK RAZAK · T20 PROFILE",
    meta: "Total Savings: RM 450,000 · Tax: 25% · All Caps Active",
    showCaps: true,
    noteFn: (sol, P) => sol.liq < 0.25
      ? `At 'Grow Faster', the AI puts ~RM 8,000 into SSPN (capturing full RM 2,000 tax relief = 26.3% effective yield!) and shifts overflow into Zakat-deferred KWSP — cutting Zakat to ${fmtRM(sol.zakat)} and earning ${fmtRM(sol.net_rm)}/yr!`
      : sol.liq > 0.65
      ? `Even at maximum 'Easy Cash', watch the Cap Guards: TNG GO+ halts strictly at ${fmtRM(sol.rm[4])} (≤ RM 20k) and ASB halts under RM 300k, routing overflow cleanly into Zakat-paid Tabung Haji (${fmtRM(sol.rm[1])})!`
      : `At 'Balanced', the AI fills ASB safely under RM 300k, captures the FULL RM 2,000 SSPN tax saving, and uses Zakat-advantaged KWSP + TH — beating AKPK by +RM 3,587/yr and Equal 20% by +RM 5,330/yr with ZERO cap breaches!`
  }
};

const personaState = {
  aiman: REAL_DATA.personas.aiman.idx_bal,
  farah: REAL_DATA.personas.farah.idx_bal,
  razak: REAL_DATA.personas.razak.idx_bal,
};

function renderPersonaSlide(key) {
  const P = REAL_DATA.personas[key];
  const cfg = PERSONA_CONFIG[key];
  const idx = personaState[key];
  const sol = P.pareto[idx];
  const el = document.getElementById("personaSlide_" + key);

  const isGrow = Math.abs(idx - P.idx_grow) <= 1;
  const isBal  = Math.abs(idx - P.idx_bal) <= 1;
  const isCash = Math.abs(idx - P.idx_cash) <= 1;

  const capHtml = cfg.showCaps ? `
    <div class="cap-guards">
      <div class="cap-guard">
        <div class="cg-top"><span>ASB CAP</span><span class="tnum">${fmtRM(sol.rm[0])} / 300k ✓</span></div>
        <div class="cg-track"><div class="cg-fill" style="width:${Math.min(100, (sol.rm[0]/300000)*100)}%;"></div></div>
      </div>
      <div class="cap-guard">
        <div class="cg-top"><span>TNG GO+ CAP</span><span class="tnum">${fmtRM(sol.rm[4])} / 20k ✓</span></div>
        <div class="cg-track"><div class="cg-fill" style="width:${Math.min(100, (sol.rm[4]/20000)*100)}%;"></div></div>
      </div>
    </div>
  ` : "";

  const cardsHtml = INST_META.map((m, i) => {
    const amt = sol.rm[i];
    const pct = sol.w[i] * 100;
    const isActive = pct >= 1.0 || (i === 3 && amt >= 1000);
    let role = "";
    if (!isActive) role = i === 3 && P.tau === 0 ? "Skipped — 0% tax = RM 0 bonus" : "Minimal / skipped at this comfort";
    else if (i === 0) role = amt > 280000 ? "Safely under RM 300k ASB cap!" : "High-yield core (5.84%, easy access)";
    else if (i === 1) role = "Zakat-paid safe savings reserve";
    else if (i === 2) role = "5.61% growth + Zakat deferred";
    else if (i === 3) role = `Saves ${fmtRM(sol.tax)} LHDN tax!`;
    else if (i === 4) role = amt > 18000 ? "Stops safely at RM 20k cap!" : "Instant 24/7 emergency cash";

    return `
      <div class="card alloc-card ${isActive ? "active-card" : "inactive-card"}">
        <div class="alloc-logo"><img src="${ASSETS_IMG[m.key]}" alt="${m.name}" /></div>
        <div style="font-size:12px; font-weight:800; color:var(--subtext);">${m.name}</div>
        <div class="alloc-rm tnum">${fmtRM(amt)}</div>
        <div class="alloc-bar"><div class="alloc-bar-fill" style="width:${Math.min(100, pct)}%;"></div></div>
        <div class="alloc-pct tnum">${pct.toFixed(1)}% of savings</div>
        <div class="alloc-note">${role}</div>
      </div>
    `;
  }).join("");

  el.innerHTML = `
    <div class="s-head">
      <div class="kicker">${cfg.kicker}</div>
      <h2 class="s-title">${cfg.title}</h2>
      <p class="s-sub">${cfg.sub}</p>
    </div>

    <div class="comfort-bar">
      <div class="pill-group">
        <button class="pill-btn ${isGrow ? "active-emerald" : ""}" onclick="setPersonaIdx('${key}', ${P.idx_grow})">🚀 Grow Faster</button>
        <button class="pill-btn ${isBal ? "active-emerald" : ""}" onclick="setPersonaIdx('${key}', ${P.idx_bal})">⚖️ Balanced (TOPSIS)</button>
        <button class="pill-btn ${isCash ? "active-emerald" : ""}" onclick="setPersonaIdx('${key}', ${P.idx_cash})">⚡ Easy Cash</button>
      </div>
      <div class="slider-wrap">
        <span class="slider-end">Higher Profit</span>
        <input type="range" min="0" max="${P.pareto.length - 1}" value="${idx}" oninput="setPersonaIdx('${key}', Number(this.value))" aria-label="Comfort Slider for ${P.name}" />
        <span class="slider-end">Faster Cash</span>
        <span class="badge b-slate tnum">Plan #${idx + 1}/${P.pareto.length}</span>
      </div>
    </div>

    <div class="kpi-strip">
      <div class="kpi-card" style="background:var(--white);">
        <span class="badge b-emerald">${cfg.badge}</span>
        <div style="font-size:12.5px; font-weight:700; color:var(--text); margin-top:6px;">${cfg.meta}</div>
        <div class="k-sub" style="margin-top:2px;">100% Rule &amp; Cap Compliant ✓</div>
      </div>
      <div class="kpi-card" style="background:var(--emerald-lt); border-color:var(--emerald-bd);">
        <div class="k-lbl">Net Yearly Profit</div>
        <div class="k-val tnum" style="color:var(--emerald);">${fmtPct(sol.ret, 2)}</div>
        <div class="k-sub tnum">+${fmtRM(sol.net_rm)} / yr take-home</div>
      </div>
      <div class="kpi-card" style="background:var(--blue-lt); border-color:var(--blue-bd);">
        <div class="k-lbl">Cash Access Score</div>
        <div class="k-val tnum" style="color:var(--blue);">${(sol.liq * 10).toFixed(1)} / 10</div>
        <div class="k-sub">${sol.liq >= 0.7 ? "Easy / fast emergency cash" : (sol.liq >= 0.45 ? "Balanced accessibility" : "Long-term growth lock")}</div>
      </div>
      <div class="kpi-card" style="background:var(--violet-lt); border-color:var(--violet-bd);">
        <div class="k-lbl">Tax Saved / Zakat</div>
        <div class="k-val tnum" style="color:var(--violet); font-size:clamp(15px,1.4vw,19px);">${fmtRM(sol.tax)} / ${fmtRM(sol.zakat)}</div>
        <div class="k-sub">${P.tau === 0 ? "Tax & Zakat exempt" : `Max tax relief: ${fmtRM(8000 * P.tau)}`}</div>
      </div>
    </div>

    <div class="grid-5">${cardsHtml}</div>

    <div class="takeaway-box">
      <div style="flex:1; min-width:260px;">
        <h5>What Did the AI Automatically Discover Here?</h5>
        <p>${cfg.noteFn(sol, P)}</p>
      </div>
      ${capHtml}
    </div>
  `;
}

function setPersonaIdx(key, idx) {
  personaState[key] = idx;
  renderPersonaSlide(key);
}

/* ── SLIDE 9: Simple Planner Hotspots ─────────────────────────── */
const HS_BOXES = [
  { top: "14.5%", left: "16%",   width: "30%",   height: "9.5%" },
  { top: "14.5%", left: "46.5%", width: "39%",   height: "9.5%" },
  { top: "38%",   left: "16%",   width: "69.5%", height: "35%" }
];
function setHotspot(i) {
  document.querySelectorAll("#hsList .hs-card").forEach((c, idx) => c.classList.toggle("active", idx === i));
  const r = document.getElementById("hsRing");
  const b = HS_BOXES[i];
  r.style.top = b.top; r.style.left = b.left; r.style.width = b.width; r.style.height = b.height;
}

/* ── SLIDE 10: Interactive Pareto Explorer + App Switcher ─────── */
let labPersona = "farah", labSelectedIdx = null, currentAppTab = "guide";

function setLabPersona(p) {
  labPersona = p;
  labSelectedIdx = REAL_DATA.personas[p].idx_bal;
  document.querySelectorAll("#labPersonaBtns .pill-btn").forEach(b => b.classList.toggle("active", b.dataset.p === p));
  renderLabChart();
}

function renderLabChart() {
  const P = REAL_DATA.personas[labPersona];
  if (labSelectedIdx === null || labSelectedIdx >= P.pareto.length) labSelectedIdx = P.idx_bal;
  document.getElementById("labHvBadge").textContent = `HV = ${P.hv.toFixed(6)} · 100% Feasible`;

  const allX = P.pareto.map(r => r.liq).concat([P.akpk.liq, P.naive.liq]);
  const allY = P.pareto.map(r => r.ret).concat([P.akpk.ret, P.naive.ret]);
  const xMin = Math.max(0, Math.min(...allX) - 0.06);
  const xMax = Math.min(1.04, Math.max(...allX) + 0.06);
  const yMin = Math.max(0, Math.min(...allY) - 0.45);
  const yMax = Math.max(...allY) + 0.45;

  const W = 540, H = 290, pad = { l: 50, r: 22, t: 18, b: 42 };
  const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
  const sy = y => H - pad.b - ((y - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);

  const yTicks = 5;
  let gridY = "";
  for (let i = 0; i <= yTicks; i++) {
    const v = yMin + (i / yTicks) * (yMax - yMin);
    gridY += `<line x1="${pad.l}" y1="${sy(v)}" x2="${W - pad.r}" y2="${sy(v)}" stroke="#E2E8F0" stroke-dasharray="3,3"/>
              <text x="${pad.l - 7}" y="${sy(v) + 4}" text-anchor="end" font-size="10" fill="#64748B" font-weight="700">${v.toFixed(1)}%</text>`;
  }
  const xTicks = 4;
  let gridX = "";
  for (let i = 0; i <= xTicks; i++) {
    const v = xMin + (i / xTicks) * (xMax - xMin);
    gridX += `<line x1="${sx(v)}" y1="${pad.t}" x2="${sx(v)}" y2="${H - pad.b}" stroke="#E2E8F0" stroke-dasharray="3,3"/>
              <text x="${sx(v)}" y="${H - pad.b + 15}" text-anchor="middle" font-size="10" fill="#64748B" font-weight="700">${(v * 10).toFixed(1)}</text>`;
  }

  const lineD = P.pareto.map((r, i) => `${i === 0 ? "M" : "L"}${sx(r.liq).toFixed(1)},${sy(r.ret).toFixed(1)}`).join(" ");
  const ptsSvg = P.pareto.map((r, i) => {
    const isSel = i === labSelectedIdx;
    const isBal = i === P.idx_bal;
    return `<circle cx="${sx(r.liq).toFixed(1)}" cy="${sy(r.ret).toFixed(1)}"
      r="${isSel ? 7.5 : (isBal ? 6 : 4)}"
      fill="${isSel ? "#047857" : (isBal ? "#0284C7" : "#10B981")}"
      stroke="#FFFFFF" stroke-width="${isSel ? 2.2 : 1}" style="cursor:pointer;"
      onmouseenter="inspectLabPoint(${i})" onclick="inspectLabPoint(${i})" />`;
  }).join("");

  // AKPK Diamond & Naive Triangle
  const ax = sx(P.akpk.liq), ay = sy(P.akpk.ret);
  const nx = sx(P.naive.liq), ny = sy(P.naive.ret);
  const naiveColor = P.naive.feasible ? "#D97706" : "#DC2626";

  document.getElementById("labSvgWrap").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">
      ${gridY}${gridX}
      <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#94A3B8" stroke-width="1.3"/>
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#94A3B8" stroke-width="1.3"/>
      <path d="${lineD}" fill="none" stroke="#10B981" stroke-width="2.5"/>
      ${ptsSvg}
      <!-- AKPK Diamond -->
      <polygon points="${ax},${ay-8} ${ax+8},${ay} ${ax},${ay+8} ${ax-8},${ay}" fill="#F59E0B" stroke="#fff" stroke-width="1.6" style="cursor:pointer;" onmouseenter="inspectLabBase('akpk')" onclick="inspectLabBase('akpk')"/>
      <text x="${ax}" y="${ay + 20}" text-anchor="middle" font-size="10" font-weight="800" fill="#B45309">AKPK</text>
      <!-- Naive 1/N Triangle -->
      ${!P.naive.feasible ? `<circle cx="${nx}" cy="${ny}" r="14" fill="rgba(220,38,38,0.16)" stroke="#DC2626" stroke-dasharray="3,2"/>` : ""}
      <polygon points="${nx},${ny-8} ${nx+8},${ny+7} ${nx-8},${ny+7}" fill="${naiveColor}" stroke="#fff" stroke-width="1.6" style="cursor:pointer;" onmouseenter="inspectLabBase('naive')" onclick="inspectLabBase('naive')"/>
      <text x="${nx}" y="${ny + 20}" text-anchor="middle" font-size="10" font-weight="800" fill="${naiveColor}">${P.naive.feasible ? "1/N" : "1/N (ILLEGAL)"}</text>

      <text x="${(pad.l + W - pad.r) / 2}" y="${H - 5}" text-anchor="middle" font-size="11" font-weight="800" fill="#334155">Cash Access Score (Out of 10)</text>
      <text x="13" y="${(pad.t + H - pad.b) / 2}" text-anchor="middle" font-size="11" font-weight="800" fill="#334155" transform="rotate(-90 13 ${(pad.t + H - pad.b) / 2})">Net Return (%)</text>
      <!-- Compact Legend -->
      <g transform="translate(${W - 224}, ${pad.t + 2})">
        <rect x="0" y="0" width="204" height="22" rx="6" fill="rgba(255,255,255,0.92)" stroke="#E2E8F0"/>
        <circle cx="12" cy="11" r="4" fill="#10B981"/><text x="20" y="14.5" font-size="9.5" font-weight="700" fill="#334155">AI (100)</text>
        <circle cx="67" cy="11" r="4.5" fill="#0284C7"/><text x="75" y="14.5" font-size="9.5" font-weight="700" fill="#334155">Balanced</text>
        <polygon points="127,7 131,11 127,15 123,11" fill="#F59E0B"/><text x="135" y="14.5" font-size="9.5" font-weight="700" fill="#334155">AKPK</text>
        <polygon points="172,7 176,15 168,15" fill="${naiveColor}"/><text x="180" y="14.5" font-size="9.5" font-weight="700" fill="#334155">1/N</text>
      </g>
    </svg>
  `;
  renderLabInspector("ai", labSelectedIdx);
}

function inspectLabPoint(i) { labSelectedIdx = i; renderLabChart(); }
function inspectLabBase(kind) { renderLabInspector(kind, 0); }

function renderLabInspector(kind, idx) {
  const P = REAL_DATA.personas[labPersona];
  const sol = kind === "akpk" ? P.akpk : (kind === "naive" ? P.naive : P.pareto[idx]);
  const title = kind === "akpk" ? "AKPK Rule Baseline" : (kind === "naive" ? (P.naive.feasible ? "Naive 1/N Split" : "Naive 1/N (ILLEGAL CAP BREACH)") : (idx === P.idx_bal ? `AI Balanced (TOPSIS #${idx+1})` : `AI Pareto Plan #${idx+1}`));
  const bCls = kind === "naive" && !P.naive.feasible ? "b-red" : (kind === "ai" ? "b-emerald" : "b-amber");

  document.getElementById("labInspector").innerHTML = `
    <div>
      <span class="badge ${bCls}">${title}</span>
      <div class="tnum" style="font-size:13px; font-weight:800; margin-top:4px;">${sol.ret.toFixed(2)}% (${fmtRM(sol.net_rm)}/yr) · Access ${(sol.liq*10).toFixed(1)}/10</div>
    </div>
    <div class="pi-chips tnum">
      ${INST_META.map((m, i) => `<span class="pi-chip">${m.code}: ${fmtRM(sol.rm[i])}</span>`).join("")}
    </div>
  `;
}

function setAppTab(tab) {
  currentAppTab = tab;
  document.getElementById("tabGuideBtn").classList.toggle("active", tab === "guide");
  document.getElementById("tabLabBtn").classList.toggle("active", tab === "lab");
  document.getElementById("imgAppSwitch").src = tab === "guide" ? ASSETS_IMG.ui_guide : ASSETS_IMG.ui_lab;
  document.getElementById("appSwitchCap").innerHTML = tab === "guide"
    ? "<strong>For Beginners (Instruments Guide):</strong> Visual cheat sheet of yields, withdrawal speed, Zakat &amp; Malaysian limits."
    : "<strong>For Researchers &amp; Viva (Technical Lab):</strong> Full 100-point Pareto curve, AKPK/1/N markers, HV/Spacing metrics &amp; CSV export.";
}

function openZoom(which) {
  const map = { simple: ASSETS_IMG.ui_simple, guide: ASSETS_IMG.ui_guide, lab: ASSETS_IMG.ui_lab };
  document.getElementById("zoomImg").src = map[which] || ASSETS_IMG.ui_simple;
  document.getElementById("zoomOverlay").classList.add("open");
}

/* ── SLIDE 11: Examiner Deep-Dive Modals ──────────────────────── */
const EXAMINER_CONTENT = {
  personas: {
    kicker: "SECTION 3.5.1 · SYNTHETIC PERSONA CONSTRUCTION",
    title: "How Aiman, Farah & Encik Razak Were Derived (DOSM · LHDN · PPZ)",
    html: `
      <p style="font-size:13.5px; color:var(--subtext); line-height:1.5;">
        Because no public Malaysian micro-dataset pairs personal LHDN tax brackets with balances across ASB, TH, KWSP, SSPN &amp; GO+, the three personas were engineered as <strong>statutorily grounded boundary-test archetypes</strong> spanning all three mathematical regimes of the optimiser:
      </p>
      <table class="data-table tnum">
        <thead><tr><th>Persona &amp; Tier (DOSM HIS 2022)</th><th>Monthly Gross</th><th>Chargeable Income (After RM 9k + EPF)</th><th>LHDN YA 2023–25 τ</th><th>Capital &amp; Mathematical Regime Triggered</th></tr></thead>
        <tbody>
          <tr><td><strong>Aiman</strong> (B40 trainee/part-time)</td><td>RM 1,200</td><td>RM 3,816</td><td><strong>0%</strong></td><td><strong>RM 5,000</strong> · Regime 1: Below RM 25k Nisab (Zakat = 0), Tax Relief = 0</td></tr>
          <tr><td><strong>Farah</strong> (M40 dual-earner; Kamari 2020)</td><td>RM 4,500</td><td>RM 41,000</td><td><strong>6%</strong></td><td><strong>RM 35,000</strong> · Regime 2: Active 2.5% Zakat + RM 8k SSPN inflection (w* = 22.86%)</td></tr>
          <tr><td><strong>Encik Razak</strong> (T20 single-earner)</td><td>RM 18,000</td><td>RM 203,000</td><td><strong>25%</strong></td><td><strong>RM 450,000</strong> · Regime 3: Both ASB (RM 300k) &amp; GO+ (RM 20k) caps binding + RM 2k relief</td></tr>
        </tbody>
      </table>
      <p style="font-size:12px; color:var(--muted); margin-top:10px;">
        <strong>Primary References Added in Thesis:</strong> Department of Statistics Malaysia (2023) <em>HIS 2022</em>; Lembaga Hasil Dalam Negeri Malaysia (2025) <em>Kadar &amp; Pelepasan Cukai YA 2023–2025</em>; Pusat Pungutan Zakat – MAIWP (2024) <em>Arkib Nisab Tahunan</em> (85g gold Nisab standardised at RM 25,000); PTPTN (2025) <em>Simpan SSPN Prime</em>.
      </p>
    `
  },
  lp: {
    kicker: "INDEPENDENT MATHEMATICAL VERIFICATION · HiGHS LP + 5 SEEDS",
    title: "Exact Linear Programming Ground-Truth & Multi-Seed Stability",
    html: `
      <p style="font-size:13.5px; color:var(--subtext); line-height:1.5;">
        For fixed (C, τ), introducing auxiliary variable <em>s = min(w<sub>SSPN</sub>·C, 8000)</em> converts the single-period problem into an exact <strong>ε-constraint Linear Program</strong> solved globally via <code>scipy.optimize.linprog (HiGHS)</code>. Across 5 independent random seeds <code>[0, 7, 21, 42, 99]</code>:
      </p>
      <table class="data-table tnum">
        <thead><tr><th>Persona</th><th>Exact LP HV (1,000 pt)</th><th>NSGA-II HV (seed=42)</th><th>HV Attainment</th><th>Mean Return Gap</th><th>5-Seed HV CV</th><th>CFR (All 5 Seeds)</th></tr></thead>
        <tbody>
          <tr><td><strong>Aiman (B40)</strong></td><td>0.053775</td><td>0.053712</td><td><strong style="color:var(--emerald);">99.88%</strong></td><td>0.18 bps (0.0018%)</td><td>0.0046%</td><td><strong>100.00%</strong></td></tr>
          <tr><td><strong>Farah (M40)</strong></td><td>0.039545</td><td>0.039231</td><td><strong style="color:var(--emerald);">99.21%</strong></td><td>1.61 bps (0.0161%)</td><td>0.0557%</td><td><strong>100.00%</strong></td></tr>
          <tr><td><strong>Encik Razak (T20)</strong></td><td>0.035440</td><td>0.035276</td><td><strong style="color:var(--emerald);">99.54%</strong></td><td>1.32 bps (0.0132%)</td><td>0.3236%</td><td><strong>100.00%</strong></td></tr>
        </tbody>
      </table>
      <p style="font-size:12.5px; color:var(--subtext); margin-top:10px;">
        <strong>Why NSGA-II if single-period LP is solvable?</strong> NSGA-II validates general-purpose evolutionary search that seamlessly scales to future non-linear extensions (covariance risk, cardinality limits, multi-year compounding) while already achieving <strong>99.2%–99.9%</strong> exact optimality today.
      </p>
    `
  },
  tests: {
    kicker: "EXPERIMENT 4 · RO3 FUNCTIONAL TEST-CASE SUITE & PYTEST",
    title: "6/6 Deterministic Boundary Tests + 111/111 Automated Unit Tests",
    html: `
      <table class="data-table tnum">
        <thead><tr><th>Test ID</th><th>Verification Target</th><th>Expected Rule</th><th>Observed Across 300 Solutions</th><th>Status</th></tr></thead>
        <tbody>
          <tr><td><strong>TC-01</strong></td><td>Simplex Weight Summation</td><td>|Σw<sub>i</sub> − 1| ≤ 10<sup>−6</sup>, w<sub>i</sub> ≥ 0</td><td>max|Σw − 1| = 1.00×10<sup>−12</sup>, min w = 2.29×10<sup>−7</sup></td><td><span class="badge b-emerald">PASS</span></td></tr>
          <tr><td><strong>TC-02</strong></td><td>Zero-Tax SSPN Avoidance (Aiman)</td><td>Tax Relief = RM 0.00</td><td>Max Tax Relief = RM 0.00 (max SSPN RM 3.71)</td><td><span class="badge b-emerald">PASS</span></td></tr>
          <tr><td><strong>TC-03</strong></td><td>Nisab Zakat Exemption (Aiman)</td><td>Zakat = RM 0.00 (&lt; RM 25k)</td><td>Max Zakat = RM 0.00</td><td><span class="badge b-emerald">PASS</span></td></tr>
          <tr><td><strong>TC-04</strong></td><td>Active Nisab &amp; SSPN Cap (Farah)</td><td>Relief ≤ RM 480.00, Zakat &gt; 0</td><td>Max Relief = RM 480.00, Zakat RM 202–875</td><td><span class="badge b-emerald">PASS</span></td></tr>
          <tr><td><strong>TC-05</strong></td><td>TNG GO+ Cap (Encik Razak)</td><td>RM<sub>GO+</sub> ≤ RM 20,000</td><td>Max GO+ = RM 19,981.81 (Viol = RM 0.0000)</td><td><span class="badge b-emerald">PASS</span></td></tr>
          <tr><td><strong>TC-06</strong></td><td>ASB Statutory Limit (Encik Razak)</td><td>RM<sub>ASB</sub> ≤ RM 300,000</td><td>Max ASB = RM 299,329.94 (Viol = RM 0.0000)</td><td><span class="badge b-emerald">PASS</span></td></tr>
        </tbody>
      </table>
      <p style="font-size:12.5px; color:var(--subtext); margin-top:10px;">
        Additionally verified via <code>pytest -v</code> across 4 modules (domain, problem, engine, baselines/personas): <strong>111 passed in 7.96s (0 failures)</strong> + headless Streamlit <code>AppTest</code> passing across all 3 pages.
      </p>
    `
  },
  tuning: {
    kicker: "CHAPTER 4 · EMPIRICAL PARAMETER TUNING (EXP 1 – EXP 3B)",
    title: "Why We Chose Pop = 100, Gen = 200, p_c = 0.90, p_m = 0.20",
    html: `
      <table class="data-table tnum">
        <thead><tr><th>Experiment</th><th>Parameter Range Tested</th><th>Observed HV Range</th><th>CFR</th><th>Justification of Final Baseline</th></tr></thead>
        <tbody>
          <tr><td><strong>Exp 1</strong> (Farah)</td><td>Pop N<sub>pop</sub> ∈ {20, 50, 100, 150, 200}</td><td>0.037752 → 0.039397</td><td>100%</td><td><strong>N=100</strong> (HV 0.039231, 1.71s) captures <strong>99.58%</strong> of N=200 HV in half the time.</td></tr>
          <tr><td><strong>Exp 2</strong> (Farah)</td><td>Gen G<sub>max</sub> ∈ {25, 50, 100, 200, 300}</td><td>0.037070 → 0.039241</td><td>100%</td><td><strong>G=200</strong> (HV 0.039231, 1.75s) reaches <strong>99.97%</strong> of G=300 HV — full saturation.</td></tr>
          <tr><td><strong>Exp 3A</strong> (Farah)</td><td>(p<sub>c</sub>, p<sub>m</sub>) from (0.60,0.05) to (0.95,0.40)</td><td>0.038304 → <strong>0.039231</strong></td><td>100%</td><td><strong>(0.90, 0.20)</strong> achieves highest HV across all 4 operator regimes.</td></tr>
          <tr><td><strong>Exp 3B</strong> (Razak)</td><td>(p<sub>c</sub>, p<sub>m</sub>) under dual caps</td><td>0.034961 → <strong>0.035276</strong></td><td>100%</td><td><strong>(0.90, 0.20)</strong> again achieves highest HV under binding ASB &amp; GO+ ceilings.</td></tr>
        </tbody>
      </table>
    `
  }
};

function openExaminer(key) {
  const item = EXAMINER_CONTENT[key];
  document.getElementById("exModalKicker").textContent = item.kicker;
  document.getElementById("exModalTitle").textContent = item.title;
  document.getElementById("exModalBody").innerHTML = item.html;
  document.getElementById("examinerOverlay").classList.add("open");
}

/* ── Boot Initialization ──────────────────────────────────────── */
(function init() {
  document.getElementById("imgSimple").src = ASSETS_IMG.ui_simple;
  setAppTab("guide");
  renderHeroLogos();
  setTaxDemo(6);
  renderAccounts("all");
  renderShowdown();
  renderEvoChart();
  renderPersonaSlide("aiman");
  renderPersonaSlide("farah");
  renderPersonaSlide("razak");
  setLabPersona("farah");
  setHotspot(0);

  // Restore slide from URL hash if present
  const m = window.location.hash.match(/^#slide-(\d+)$/);
  if (m) {
    const idx = parseInt(m[1], 10) - 1;
    if (idx >= 0 && idx < slides.length) goSlide(idx);
  }
  updateHud();
})();
</script>
</body>
</html>
"""


def main() -> None:
    print("Loading verified NSGA-II data...")
    real_data = load_real_data()

    print("Encoding official logos & Retina UI screenshots as compact WebP...")
    assets_img = {
        "asb": encode_webp_data_uri(LOGO_DIR / "asb.png", (320, 150), quality=90),
        "th": encode_webp_data_uri(LOGO_DIR / "th.png", (320, 150), quality=90),
        "kwsp": encode_webp_data_uri(LOGO_DIR / "kwsp.png", (320, 150), quality=90),
        "sspn": encode_webp_data_uri(LOGO_DIR / "sspn.png", (320, 150), quality=90),
        "goplus": encode_webp_data_uri(LOGO_DIR / "goplus.png", (320, 150), quality=90),
        "ui_simple": encode_webp_data_uri(FIG_DIR / "UI_Simple_Planner.png", (1400, 1150), quality=84),
        "ui_guide": encode_webp_data_uri(FIG_DIR / "UI_Instruments_Guide.png", (1400, 1150), quality=84),
        "ui_lab": encode_webp_data_uri(FIG_DIR / "Figure_4_9.png", (1400, 1150), quality=84),
    }

    html = HTML_TEMPLATE.replace(
        "__REAL_DATA_JSON__", json.dumps(real_data, separators=(",", ":"))
    ).replace(
        "__ASSETS_IMG_JSON__", json.dumps(assets_img, separators=(",", ":"))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"SUCCESS: Generated {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
