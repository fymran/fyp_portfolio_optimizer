# Shariah-Compliant Malaysian Retail Portfolio Optimiser (NSGA-II)

[![Live Streamlit App](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-047857?style=for-the-badge&logo=streamlit&logoColor=white)](https://hafymranfypportfoliooptimizer.streamlit.app/)
[![Interactive Slides](https://img.shields.io/badge/Interactive%20Slides-GitHub%20Pages-0284C7?style=for-the-badge&logo=githubpages&logoColor=white)](https://fymran.github.io/fyp_portfolio_optimizer/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Tests](https://img.shields.io/badge/Pytest-111%20Passed-10B981?style=for-the-badge&logo=pytest&logoColor=white)](tests/)

**UiTM CS259 / CSP650 Final Year Project** — *Multi-Objective Portfolio Optimisation of Shariah-Compliant Local Investment Instruments Using Non-Dominated Sorting Genetic Algorithm II*

- **Live Deployed Web App:** https://hafymranfypportfoliooptimizer.streamlit.app/
- **Interactive Static Slide Deck:** [docs/index.html](docs/index.html) *(GitHub Pages: `https://fymran.github.io/fyp_portfolio_optimizer/`)*

This project implements a constrained bi-objective NSGA-II decision-support framework (`pymoo`) tailored to Malaysian Shariah-compliant retail savings and investment instruments. It jointly maximises net after-tax, post-Zakat annualised return ($f_1$) and aggregate portfolio liquidity ($f_2$) while enforcing Malaysian statutory ceilings and fiscal rules.

<p align="center">
  <a href="https://hafymranfypportfoliooptimizer.streamlit.app/">
    <img src="figures/UI_Simple_Planner.png" alt="Smart Shariah Savings Planner — Simple Planner UI" width="88%" />
  </a>
</p>

---

## Repository Structure

```text
fyp_portfolio_optimizer/
├── app/                         # 3-page Streamlit web app (Simple Planner, Instruments Guide, Technical Lab)
│   ├── app_pages/
│   ├── assets/logos/            # Official Malaysian Shariah instrument SVG logos
│   ├── shared.py
│   └── streamlit_app.py
├── src/                         # Core NSGA-II engine, statutory rules, baselines & evaluation metrics
│   ├── baselines/               # Naïve 1/N & AKPK rule-based benchmarks
│   ├── domain/                  # LHDN SSPN tax relief & Nisab Zakat logic
│   ├── evaluation/              # HV, Schott's Spacing, CFR, TOPSIS & benchmark personas
│   └── optimization/            # ShariahPortfolioProblem, NSGA-II engine & SimplexRepair
├── tests/                       # 111 automated unit & integration tests (pytest)
├── figures/                     # Thesis figures (Fig 3.1, Fig 4.1–4.9) & live UI captures
├── docs/                        # Interactive static HTML deck (GitHub Pages), diagrams & viva Q&A proofs
│   ├── diagrams/                # Editable Draw.io architecture & experimental flow sources
│   └── index.html               # Self-contained 12-slide interactive web presentation
├── scripts/                     # Figure & slide deck build scripts
├── run_simulation.py            # Persona benchmark & baseline comparison runner
├── run_ch4_experiments.py       # Chapter 4 parameter tuning & TC-01..TC-06 verification suite
└── requirements.txt
```

---

## 1. Streamlit UI Architecture (3-Page Top Navigation)

The interactive web application uses Streamlit's top-navigation router (`st.navigation(pages, position="top")`) with a collapsed sidebar (`initial_sidebar_state="collapsed"`), sharing cached NSGA-II runs and state across three pages:

- **`app/streamlit_app.py`** — Multi-page entrypoint configuring page metadata, shared state initialisation, and top navigation across the three views.
- **`app/shared.py`** — Shared session-state management (`init_shared_state`, `execute_and_store_optimization`), cached NSGA-II + baseline execution (`run_cached`), LHDN marginal tax estimation (`suggest_tax_rate`), plain-English allocation explanations, theme-aware Plotly palettes, and instrument logo rendering (`app/assets/logos/`).
- **`app/app_pages/simple_planner.py`** *(default page)* — Jargon-free everyday savings planner featuring quick persona examples, a 3-step input bar, goal presets (`Grow faster` $w_L=0.15$, `Balanced` $w_L=0.50$, `Easy cash` $w_L=0.85$), plain-Ringgit allocation cards, stacked split bar, and comparison against a Naïve $1/N$ equal split.
- **`app/app_pages/instruments_guide.py`** — Visual 3×2 bento guide detailing the 5 Malaysian Shariah instruments, their yields, liquidity scores, Zakat treatment, statutory caps, and an interactive return-vs-liquidity trade-off map.
- **`app/app_pages/technical_lab.py`** — Full multi-objective research workbench with persona/custom parameter controls, continuous TOPSIS compromise slider ($w_L \in [0, 1]$), GA hyperparameter popover ($N_{\text{pop}}, G_{\max}, \text{seed}$, Nisab), interactive Plotly Pareto frontier with Naïve $1/N$ and AKPK rule-based overlays, quality metrics (Hypervolume, Schott's Spacing, CFR), and one-click Pareto front CSV export.

---

## 2. Data Provenance

All baseline asset return parameters in `src/config.py` are derived from the external `DATASET/` directory (`..\DATASET` relative to the project repository):

| Instrument | Code | Mean Gross Yield (`RETURNS`) | Window & Dataset Source |
| :--- | :---: | :---: | :--- |
| Amanah Saham Bumiputera | `ASB` | `5.84%` (`0.0584`, raw `5.8444%`) | 2017–2025 (9-year mean), `DATASET/asset data.xlsx` |
| Lembaga Tabung Haji | `TH` | `3.11%` (`0.0311`, raw `3.1056%`) | 2017–2025 (9-year mean), `DATASET/asset data.xlsx` |
| KWSP / EPF Simpanan Shariah | `KWSP` | `5.61%` (`0.0561`, raw `5.6056%`) | 2017–2025 (9-year mean), `DATASET/asset data.xlsx` |
| Skim Simpanan Pendidikan Nasional | `SSPN` | `3.76%` (`0.03760`, raw `3.7556%`) | 2017–2025 (9-year mean), `DATASET/asset data.xlsx` |
| Touch 'n Go eWallet GO+ | `GO+` | `2.76%` (`0.0276`, raw `2.7560%`) | 2021–2025 (5-year annualised mean), `DATASET/asset data.xlsx` & `DATASET/TNG GO+.csv` (1,739 daily rows, `15-03-2021` to `31-12-2025`) |

> **Note:** `DATASET/SHOPEE MONEY+.csv` is excluded and unused in the optimisation model.

---

## 3. Model Parameters, Statutory Constraints & Personas

### Core Constants & Fiscal Rules (`src/config.py`, `src/domain/tax_zakat.py`)
- **Asset Universe (`ASSETS`)**: `["ASB", "TH", "KWSP", "SSPN", "GO+"]` ($N = 5$).
- **Normalised Liquidity Vector (`LIQUIDITY`)**: `[0.7, 0.7, 0.1, 0.2, 1.0]`.
- **Statutory Ceilings**:
  - `ASB_CEILING = RM 300,000.0` ($g_1$: $w_{\text{ASB}} \cdot C \le 300,000$)
  - `GOPLUS_CEILING = RM 20,000.0` ($g_2$: $w_{\text{GO+}} \cdot C \le 20,000$)
- **SSPN LHDN Tax Relief**: `SSPN_RELIEF_CAP = RM 8,000.0`, evaluated as $\text{relief}(w_{\text{SSPN}}, C, \tau) = \min(w_{\text{SSPN}} \cdot C, 8000) \cdot \tau / C$.
- **Zakat Purification**: `ZAKAT_NISAB = RM 25,000.0`, `ZAKAT_RATE = 0.025` ($2.5\%$) applied to `ZAKAT_ELIGIBLE_ASSETS = ["ASB", "SSPN", "GO+"]` when $C \ge \text{Nisab}$. `TH` (Zakat deducted internally) and `KWSP` (deferred until withdrawal) are excluded from the Zakat base.

### Benchmark Personas (`src/evaluation/personas.py`)
- **`Aiman`** (`Young Urban Earner (B40)`): Capital `RM 5,000`, $\tau = 0\%$ (`0.00`), monthly income `RM 1,200` (below Zakat Nisab).
- **`Farah`** (`Mid-Career Professional (M40)`): Capital `RM 35,000`, $\tau = 6\%$ (`0.06`), monthly income `RM 4,500` (active Zakat & SSPN relief).
- **`Encik Razak`** (`High-Net-Worth Investor (T20)`): Capital `RM 450,000`, $\tau = 25\%$ (`0.25`), monthly income `RM 18,000` (triggers both ASB and GO+ ceilings plus Zakat).

### Optimisation & Evaluation Modules (`src/`)
- `src/optimization/problem.py` (`ShariahPortfolioProblem`) — Bi-objective `pymoo` problem formulation with Deb constraint domination.
- `src/optimization/engine.py` (`run_nsga2`, `OptimizationResult`) — Real-coded NSGA-II (`pop_size=100`, `n_gen=200`, `seed=42`, SBX `prob_crossover=0.90`, PM `prob_mutation=0.20`, `eta=20.0`).
- `src/optimization/operators.py` & `src/optimization/repair.py` (`SimplexRepair`, `simplex_normalize`) — 3-stage simplex projection ensuring $w_i \ge 0$ and $\sum w_i = 1$.
- `src/baselines/` — Deterministic benchmarks: Naïve $1/N$ equal weight (`equal_weight.py`) and AKPK rule-based sequential cascade (`rule_based.py`).
- `src/evaluation/metrics.py` — Hypervolume (`calculate_hypervolume`), Schott's Spacing (`calculate_spacing`), Constraint Feasibility Rate (`calculate_cfr`), and TOPSIS compromise extractor (`extract_compromise_solution`).

---

## 4. Verification & Usage Commands

Run all commands from the repository root (`fyp_portfolio_optimizer`) using the project virtual environment:

```powershell
# 1. Run full unit & integration test suite (111 tests across tests/)
.\venv\Scripts\python.exe -m pytest -v

# 2. Run benchmark persona simulation & baseline comparison
.\venv\Scripts\python.exe run_simulation.py

# 3. Run Chapter 4 sensitivity experiments & TC-01..TC-06 functional verification log
.\venv\Scripts\python.exe run_ch4_experiments.py

# 4. Launch the 3-page Streamlit web application
.\venv\Scripts\streamlit.exe run app/streamlit_app.py
```

---

## 5. Deployment (Streamlit Community Cloud)

**Live Production URL:** https://hafymranfypportfoliooptimizer.streamlit.app/

This repository is pre-configured for one-click deployment on [Streamlit Community Cloud](https://share.streamlit.io/) using `.streamlit/config.toml` and `requirements.txt` (`streamlit>=1.57.0`, `pymoo`, `plotly`, `Pillow`, `numpy`, `pandas`):

1. Push your latest commit on `main` to `https://github.com/fymran/fyp_portfolio_optimizer` (ensure `venv/` is untracked via `git rm -r --cached venv`).
2. Open [share.streamlit.io](https://share.streamlit.io/) → **Create app** → **Deploy a public app from GitHub**.
3. Configure:
   - **Repository:** `fymran/fyp_portfolio_optimizer`
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`
   - **Advanced settings → Python version:** `3.11`
4. Click **Deploy** — all 5 official SVG logos (`app/assets/logos/`), dual Light/Dark Emerald & Slate theming (`.streamlit/config.toml`), and cached NSGA-II solvers run directly with zero external API keys or secrets required.

