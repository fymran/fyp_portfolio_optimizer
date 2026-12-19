# Lecturer Q&A — NSGA-II Prototype Output Verification & Baseline Evidence

**Question Addressed:** *"How is the NSGA-II prototype's output verified?"*  
**Project:** Multi-Objective Portfolio Optimisation of Shariah-Compliant Local Investment Instruments Using Non-Dominated Sorting Genetic Algorithm II (UiTM CS259 Final Year Project)  
**Verification Basis:** Direct execution of the workspace test suite (`pytest`), simulation and Chapter 4 experiment scripts (`run_simulation.py`, `run_ch4_experiments.py`), source code audit (`src/`, `app/`, `tests/`), primary literature verification (`REFERENCES/`), and an independent mathematical ground-truth & multi-seed robustness verification (`scipy.optimize.linprog` HiGHS solver + 5-seed evaluation).

---

## Executive Summary (Direct Viva Answer)

The NSGA-II prototype's outputs are **not taken on trust** from a single heuristic run. They are verified through **five complementary, quantitative verification layers**:

1. **Automated Unit & Integration Testing (`pytest` — 111/111 Passed):** Deterministic software tests across four modules (`tests/test_domain.py`, `tests/test_problem.py`, `tests/test_engine.py`, `tests/test_baselines_personas.py`) verify domain tax/Zakat arithmetic, simplex repair invariants, `pymoo` constraint formulation, seeded reproducibility (`seed=42`), DataFrame integrity, metric edge cases, and baseline formulas (`111 passed in 7.96s`).
2. **Functional Boundary & Statutory Constraint Verification (`TC-01` to `TC-06` & `CFR = 100.0%`):** Six end-to-end boundary test cases in `run_ch4_experiments.py` verify across all $K_{\text{total}} = 300$ generated Pareto solutions (100 per persona) that portfolio weights satisfy the probability simplex ($\max|\sum w_i - 1| = 1.00 \times 10^{-12}$, $\min w_i = 2.29 \times 10^{-7}$), zero-tax investors avoid uncompensated SSPN lock-in (`TC-02`), below-Nisab capital triggers zero Zakat (`TC-03`), M40/T20 tax relief caps at $\text{RM } 8,000 \times \tau$ (`TC-04`), and statutory ceilings ($\text{ASB} \le \text{RM } 300,000$; $\text{GO+} \le \text{RM } 20,000$) hold with **0.0000 MYR violation** (**100.0% Constraint Feasibility Rate**).
3. **Deterministic Baseline Benchmarking (Naïve $1/N$ & AKPK Priority Cascade):** Every NSGA-II Pareto frontier is plotted and numerically benchmarked in `run_simulation.py` and the Streamlit `Technical Lab` against two deterministic baselines: **Naïve $1/N$ equal-weighting** (DeMiguel et al., 2009) and a Malaysian **Rule-Based (AKPK) priority cascade** (`src/baselines/rule_based.py`). NSGA-II dominates or matches both heuristics on feasible net yield and/or liquidity while eliminating Naïve $1/N$'s **+RM 70,000.00 TNG GO+ ceiling breach** for Encik Razak (`C = RM 450,000`).
4. **Multi-Objective Pareto Quality Metrics & Parameter Sensitivity:** Front convergence, diversity, and uniformity are quantified via **Hypervolume (HV)** (Zitzler & Thiele, 1999), **Schott's Spacing ($S$)** (Schott, 1995), **CFR** (Coello Coello, 2022), and **TOPSIS compromise closeness** (Hwang & Yoon, 1981). Sensitivity experiments (`Exp 1`–`Exp 3B` in `run_ch4_experiments.py`) justify the tuned configuration ($N_{\text{pop}} = 100$, $G_{\max} = 200$, $p_c = 0.90$, $p_m = 0.20$).
5. **Independent Mathematical Ground-Truth & Multi-Seed Robustness Check (Newly Verified):** Because the single-period model for a fixed persona $(C, \tau)$ is **piecewise-linear concave** in portfolio weights (modelled exactly using one auxiliary variable $s = \min(w_{\text{SSPN}} C, 8000)$), solving the exact $\varepsilon$-constraint **Linear Program (LP)** via `scipy.optimize.linprog` (HiGHS) produces the true analytical Pareto frontier. Across all three personas, NSGA-II (`seed=42`) captures **99.21% to 99.88%** of the exact analytical Hypervolume with mean pointwise return optimality gaps of only **0.18 to 1.61 basis points** (`0.0018%–0.0161% p.a.`). Across 5 random seeds (`[0, 7, 21, 42, 99]`), HV exhibits a coefficient of variation (CV) of **0.0046%–0.3236%** and **100.00% CFR** in every run.

---

## Pillar 1: Automated Unit & Integration Testing (`pytest`)

### 1.1 Direct Execution Evidence
Executed in the project virtual environment:
```powershell
.\venv\Scripts\python.exe -m pytest -v
```
**Observed Result:** `111 passed in 7.96s` (exit code `0`, zero failures, zero skipped tests).

### 1.2 Module-by-Module Verification Scope

| Test Module | Count | Source Modules Verified | Key Invariants & Edge Cases Tested |
| :--- | :---: | :--- | :--- |
| `tests/test_domain.py` | **19** | `src/domain/tax_zakat.py`, `src/optimization/operators.py`, `src/config.py` | `calculate_sspn_tax_relief` ($\tau = 0$, $C = 0$, below cap, exact RM 8,000 boundary, above cap); `calculate_zakat` (RM 24,999.99 exempt, exact RM 25,000 Nisab trigger, 2.5% rate on ASB/SSPN/GO+, strict exclusion of TH and KWSP); `simplex_normalize` (non-negativity, $\sum w_i = 1$, all-negative $\varepsilon$-guard, 200 random vectors). |
| `tests/test_problem.py` | **22** | `src/optimization/repair.py`, `src/optimization/problem.py` | `SimplexRepair._do` across 500-row random matrices and degenerate inputs; `ShariahPortfolioProblem._evaluate` negation `[-f1, -f2]`, piecewise SSPN relief, Zakat activation, scale-invariant dimensionless residuals `g1 = (w_ASB*C - 300k)/C` and `g2 = (w_GO+*C - 20k)/C`, simultaneous/boundary violations, constructor guards (`capital <= 0`, `tau > 0.30`). |
| `tests/test_engine.py` | **27** | `src/optimization/engine.py`, `src/optimization/problem.py` | Byte-identical reproducibility under `seed=42`; distinct-seed variation (`seed=99`); zero ASB/GO+ violations at $C = \text{RM } 450,000$; simplex summation ($\pm 10^{-5}$); minimum front size ($\ge 10$); genuine yield–liquidity trade-off conflict (`liq@max_ret < liq@max_liq`); ascending liquidity sort; `OptimizationResult` & `to_dataframe()` schema/NaN/Inf checks. *(Note: `test_engine.py` uses reduced budget `pop_size=60, n_gen=100` for CI speed <10 s).* |
| `tests/test_baselines_personas.py` | **43** | `src/baselines/equal_weight.py`, `src/baselines/rule_based.py`, `src/evaluation/metrics.py`, `src/evaluation/personas.py` | Exact Naïve $1/N$ RM 70,000 GO+ breach (350% excess over RM 20k cap) for Encik Razak; AKPK cascade allocation accuracy across all 3 personas (`RM 300k ASB, RM 8k SSPN, RM 20k GO+, RM 122k TH, RM 0 KWSP` for Encik Razak); exact 2-D sweep-line HV staircase (`6.0`), Schott's Spacing ($S=0$ for equidistant front, $S>0$ clustered), CFR thresholds ($10^{-5}$), and frozen `Persona` registry values. |
| **Total** | **111** | All core `src/` packages | **111 passed in 7.96s (100% pass rate)** |

---

## Pillar 2: Functional Boundary & Statutory Constraint Verification (`TC-01` to `TC-06` & CFR)

### 2.1 Parameterless Constraint Handling Architecture
Unlike unconstrained Markowitz models or static quadratic penalty methods—which require delicate penalty-weight tuning and can permit boundary leakage—the prototype enforces feasibility via a **two-tier parameterless mechanism** (Deb et al., 2002; Coello Coello, 2022):
1. **Tier 1 — Equality & Non-Negativity (`SimplexRepair`):** Applied after SBX crossover, Polynomial Mutation, and algorithm-level survival in `src/optimization/engine.py` (`run_nsga2`), mapping every candidate vector onto the unit simplex via $\hat{w}_i = \max(0, w_i) / (\sum_j \max(0, w_j) + 10^{-12})$ (`src/optimization/operators.py`).
2. **Tier 2 — Statutory Inequality Constraints (`out["G"]`):** Scale-invariant dimensionless residuals $g_1 = (w_{\text{ASB}} C - 300{,}000)/C \le 0$ and $g_2 = (w_{\text{GO+}} C - 20{,}000)/C \le 0$ are evaluated in `ShariahPortfolioProblem._evaluate` and handled natively by `pymoo`'s `NSGA2` via **Deb's constrained-domination principle** (feasible solutions always outrank infeasible ones; among infeasible solutions, smaller total constraint violation is preferred).

### 2.2 Direct Execution Evidence (`run_ch4_experiments.py` — Experiment 4)
Executed via:
```powershell
.\venv\Scripts\python.exe run_ch4_experiments.py
```
Configuration: `pop_size = 100`, `n_gen = 200`, `p_c = 0.90`, `p_m = 0.20`, `seed = 42` across all three personas ($K_{\text{total}} = 300$ Pareto solutions):

| Test ID | Test Case Description | Input Parameters | Expected Output | Observed Actual Output | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **TC-01** | Simplex Weight Summation ($\sum w_i = 1.0, w_i \ge 0$) | All Pareto fronts ($K_{\text{total}} = 300$) | $|\sum w_i - 1.0| \le 10^{-6}$ and $\min(w_i) \ge 0$ | $\max|\sum w - 1| = 1.00 \times 10^{-12}$, $\min(w) = 2.29 \times 10^{-7}$ | **PASS** |
| **TC-02** | Zero-Tax SSPN Avoidance | Aiman: $C = \text{RM } 5,000, \tau = 0.00$ | Tax Relief = RM 0.00 | Max Tax Relief = RM 0.00 ($\max \text{RM}_{\text{SSPN}} = \text{RM } 3.71$) | **PASS** |
| **TC-03** | Nisab Zakat Exemption | Aiman: $C = \text{RM } 5,000 < \text{RM } 25,000$ | Zakat = RM 0.00 | Max Zakat = RM 0.00 | **PASS** |
| **TC-04** | Active Nisab & SSPN Relief Cap | Farah: $C = \text{RM } 35,000, \tau = 0.06$ | Tax Relief $\le \text{RM } 480.00$, Zakat $> \text{RM } 0.00$ | Max Relief = RM 480.00, Zakat $\in [\text{RM } 202.09, \text{RM } 874.68]$ | **PASS** |
| **TC-05** | TNG GO+ Statutory Wallet Ceiling | Encik Razak: $C = \text{RM } 450,000, \tau = 0.25$ | $\text{RM}_{\text{GO+}} \le \text{RM } 20,000.00$ | $\max \text{RM}_{\text{GO+}} = \text{RM } 19,981.81$ ($\text{Viol} = \text{RM } 0.0000$) | **PASS** |
| **TC-06** | ASB Statutory Holding Limit | Encik Razak: $C = \text{RM } 450,000, \tau = 0.25$ | $\text{RM}_{\text{ASB}} \le \text{RM } 300,000.00$ | $\max \text{RM}_{\text{ASB}} = \text{RM } 299,329.94$ ($\text{Viol} = \text{RM } 0.0000$) | **PASS** |

*Note on `TC-02` (`Max RM_SSPN = RM 3.71`):* Why does Aiman have RM 3.71 (0.074% of RM 5,000) in SSPN on one point rather than RM 0.00? Because Polynomial Mutation continuously perturbs weights on the 5-asset simplex; at $\tau=0$, SSPN yields `3.76%` with `L=0.2` (strictly dominated by ASB `5.84%, L=0.7`), so selection drives $w_{\text{SSPN}} \to 0$ (`<= 0.074%`), confirming zero uncompensated tax-relief capture (`RM 0.00`).

---

## Pillar 3: Deterministic Baseline Benchmarking (`Naïve 1/N` & `Rule-Based AKPK`)

### 3.1 Rationale for the Two Baselines
- **Naïve $1/N$ Equal-Weighting (`src/baselines/equal_weight.py`):** Allocates $w_i = 0.20$ across all 5 assets regardless of capital or tax bracket. Grounded in **DeMiguel, Garlappi, & Uppal (2009)**, who demonstrated across 14 portfolio models and 7 empirical datasets that complex optimization models frequently fail to beat $1/N$ out-of-sample when estimation error dominates—making $1/N$ the canonical lower-bound sanity benchmark in modern portfolio optimization (also benchmarked in Hidalgo-Marín et al., 2026 [cited as 2025 in thesis]). Here, $1/N$ verifies whether NSGA-II delivers genuine structural value by capturing statutory rules and ceilings that uniform diversification ignores.
- **Rule-Based AKPK Priority Cascade (`src/baselines/rule_based.py`):** Encodes standard Malaysian retail financial-planning rules of thumb (Agensi Kaunseling dan Pengurusan Kredit [AKPK], 2024): (1) emergency buffer $15\%$ of $C$ capped at $\text{RM } 20,000$ in GO+; (2) $\text{RM } 8,000$ in SSPN if $\tau > 0$; (3) residual up to $\text{RM } 300,000$ in ASB; (4) overflow into Tabung Haji; (5) KWSP held at `0%` (no voluntary retirement lock-in). This serves as the **domain-expert single-point heuristic** that always remains feasible (`is_feasible = True`) but cannot explore Zakat-exempt KWSP reallocations or continuous yield–liquidity trade-offs.

### 3.2 Direct Execution Evidence (`run_simulation.py`)
Executed via:
```powershell
.\venv\Scripts\python.exe run_simulation.py
```

#### Persona 1: Aiman — B40 ($C = \text{RM } 5,000$, $\tau = 0.00\%$, Below Nisab)
| Strategy | $w_{\text{ASB}}$ | $w_{\text{TH}}$ | $w_{\text{KWSP}}$ | $w_{\text{SSPN}}$ | $w_{\text{GO+}}$ | Net Return $f_1$ | Liquidity $f_2$ | Tax Relief | Zakat | Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NSGA-II Compromise** | 84.16% | 0.00% | 0.00% | 0.00% | 15.84% | **5.352%** | **0.7475** | RM 0.00 | RM 0.00 | None ✓ |
| **NSGA-II Max Return** | 99.99% | 0.00% | 0.00% | 0.00% | 0.00% | **5.840%** | 0.7000 | RM 0.00 | RM 0.00 | None ✓ |
| **NSGA-II Max Liquidity** | 0.00% | 0.00% | 0.00% | 0.00% | 99.99% | 2.760% | **1.0000** | RM 0.00 | RM 0.00 | None ✓ |
| **Rule-Based (AKPK)** | 85.00% | 0.00% | 0.00% | 0.00% | 15.00% | 5.378% | 0.7450 | RM 0.00 | RM 0.00 | None ✓ |
| **Naïve $1/N$** | 20.00% | 20.00% | 20.00% | 20.00% | 20.00% | 4.216% | 0.5400 | RM 0.00 | RM 0.00 | None ✓ |

*Verification Insight:* Without any hardcoded 85%/15% rule, NSGA-II Compromise organically recovers an **84.16% ASB / 15.84% GO+** split closely matching AKPK's emergency-buffer split, while dominating Naïve $1/N$ by **+1.136% p.a.** in net return and **+0.2075** in liquidity. (At Aiman's $f_2 = 0.7450$, NSGA-II also matches AKPK's $5.378\%$ along the linear ASB–GO+ trade-off).

#### Persona 2: Farah — M40 ($C = \text{RM } 35,000$, $\tau = 6.00\%$, Active Nisab & Relief)
| Strategy | $w_{\text{ASB}}$ | $w_{\text{TH}}$ | $w_{\text{KWSP}}$ | $w_{\text{SSPN}}$ | $w_{\text{GO+}}$ | Net Return $f_1$ | Liquidity $f_2$ | Tax Relief | Zakat | Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NSGA-II Compromise** | 77.00% | 0.42% | 0.10% | 22.38% | 0.10% | **4.216%** | **0.5878** | RM 469.98 | RM 870.41 | None ✓ |
| **NSGA-II Max Return** | 0.19% | 0.06% | 76.84% | 22.86% | 0.04% | **5.979%** | 0.1248 | RM 480.00 | RM 202.09 | None ✓ |
| **NSGA-II Max Liquidity** | 42.68% | 0.10% | 0.02% | 0.05% | 57.14% | 1.582% | **0.8710** | RM 1.15 | RM 873.95 | None ✓ |
| **Rule-Based (AKPK)** | 62.14% | 0.00% | 0.00% | 22.86% | 15.00% | 3.774% | 0.6307 | RM 480.00 | RM 875.00 | None ✓ |
| **Naïve $1/N$** | 20.00% | 20.00% | 20.00% | 20.00% | 20.00% | 3.916% | 0.5400 | RM 420.00 | RM 525.00 | None ✓ |

*Verification Insight:* NSGA-II Compromise outperforms Naïve $1/N$ on **both** objectives simultaneously (**+0.300% p.a.** net yield and **+0.0478** liquidity), and outperforms Rule-Based AKPK by **+0.442% p.a.** (`4.216%` vs `3.774%`). At the Max-Return extreme, NSGA-II automatically locks in the exact **22.86% SSPN** cap ($\text{RM } 8,000 / \text{RM } 35,000$) for full $\text{RM } 480.00$ relief while shifting the remaining `76.84%` into Zakat-exempt KWSP (`5.61%` vs ASB's post-Zakat `3.34%`).

#### Persona 3: Encik Razak — T20 ($C = \text{RM } 450,000$, $\tau = 25.00\%$, Both Caps Binding)
| Strategy | $w_{\text{ASB}}$ | $w_{\text{TH}}$ | $w_{\text{KWSP}}$ | $w_{\text{SSPN}}$ | $w_{\text{GO+}}$ | Net Return $f_1$ | Liquidity $f_2$ | Tax Relief | Zakat | Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NSGA-II Compromise** | 65.82% | 5.45% | 26.91% | 1.80% | 0.02% | **4.345%** | **0.5296** | RM 2,000.00 | RM 7,609.22 | None ✓ |
| **NSGA-II Max Return** | 0.03% | 0.03% | 98.15% | 1.78% | 0.02% | **5.975%** | 0.1023 | RM 2,000.00 | RM 205.29 | None ✓ |
| **NSGA-II Max Liquidity** | 64.43% | 31.12% | 0.02% | 0.01% | 4.42% | 3.136% | **0.7131** | RM 14.68 | RM 7,746.94 | None ✓ |
| **Rule-Based (AKPK)** | 66.67% | 27.11% | 0.00% | 1.78% | 4.44% | 3.548% | 0.7044 | RM 2,000.00 | RM 8,200.00 | None ✓ |
| **Naïve $1/N$** | 20.00% | 20.00% | 20.00% | 20.00% | 20.00% | 3.160% | 0.5400 | RM 2,000.00 | RM 6,750.00 | **GO+ +RM 70,000.00** |

*Verification Insight:* Naïve $1/N$ allocates $0.20 \times 450{,}000 = \text{RM } 90,000.00$ to TNG GO+, causing an illegal **+RM 70,000.00** ($350\%$) wallet breach. Meanwhile, NSGA-II Compromise beats AKPK by **+0.797% p.a.** (`4.345%` vs `3.548%`), and NSGA-II Max Return beats AKPK by **+2.427% p.a.** (`5.975%` vs `3.548%`) while reducing annual retail Zakat outflow from RM 8,200.00 to RM 205.29 via Zakat-deferred KWSP.

---

## Pillar 4: Multi-Objective Pareto Quality Metrics, Sensitivity Tuning & TOPSIS

### 4.1 Verified Quality Indicators (`src/evaluation/metrics.py`)

1. **Hypervolume (HV) — `calculate_hypervolume`:** Exact 2-D sweep-line computation of the Lebesgue area dominated by the Pareto front relative to nadir reference point $r = (0.0, 0.0)$:
   $$\text{HV} = \sum_{i=0}^{K-1} (f_1^{(i)} - r_1)\,(f_2^{(i)} - f_2^{(i-1)})$$
   Introduced by **Zitzler & Thiele (1999)** and formalized in **Zitzler et al. (2003)** (cited in `Hidalgo-Marín et al., 2026` [thesis: `2025`] and `Ramezani & Abouei Ardakan, 2026`), HV simultaneously captures both **convergence proximity** and **diversity spread** in a single strictly Pareto-compliant scalar.
2. **Schott's Spacing ($S$) — `calculate_spacing`:** Standard deviation of nearest-neighbour $L_1$ (Manhattan) distances along the front:
   $$S = \sqrt{\frac{1}{K-1} \sum_{i=1}^{K} (d_i - \bar{d})^2}, \quad d_i = \min_{j \neq i} \left(|f_1^{(i)} - f_1^{(j)}| + |f_2^{(i)} - f_2^{(j)}|\right)$$
   Introduced by **Schott (1995)**. Lower $S$ indicates more uniform spacing ($S = 0$ is perfectly equidistant). *(Scholarly precision note for thesis alignment: Thesis Section 3.5 `p=480` cites `Deb et al. (2002)` for $S$, whereas `Deb et al. (2002)` defines the spread metric $\Delta$, while `src/evaluation/metrics.py` implements Schott's 1995 $L_1$ spacing formula $S$.)*
3. **Constraint Feasibility Rate (CFR) — `calculate_cfr`:** Percentage of final Pareto solutions with total violation $v_i \le 10^{-5}$ MYR (Coello Coello, 2022).
4. **TOPSIS Compromise Selector — `extract_compromise_solution`:** Implements **Hwang & Yoon's (1981)** TOPSIS method with min-max normalization to $[0, 1]^2$, user weights $(w_R, w_L)$, ideal $A^+ = (w_R, w_L)$, nadir $A^- = (0, 0)$, and relative closeness $C_i = d_i^- / (d_i^+ + d_i^-)$.

### 4.2 Hyperparameter Sensitivity Evidence (`run_ch4_experiments.py`, Experiments 1–3B)
All runs executed directly (`seed = 42`):

| Experiment | Varied Parameter | Observed HV Range | Observed Spacing $S$ | CFR | Modeling Time (Observed) | Justification of Baseline (`N_pop=100, G_max=200, p_c=0.90, p_m=0.20`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Exp 1** (Farah) | $N_{\text{pop}} \in \{20, 50, 100, 150, 200\}$ | `0.037752` $\to$ `0.039397` | `0.011312` $\to$ `0.001454` | 100.00% | `0.4813 s` $\to$ `3.2919 s` | $N_{\text{pop}} = 100$ (`HV = 0.039231`, `S = 0.002856`, `1.7053 s`) captures **99.58%** of the $N_{\text{pop}}=200$ HV (`0.039397`) in nearly half the runtime (and **89.9%** of the HV gain from $N_{\text{pop}}=20$ to $200$: $(0.039231 - 0.037752)/(0.039397 - 0.037752) = 89.91\%$). |
| **Exp 2** (Farah) | $G_{\max} \in \{25, 50, 100, 200, 300\}$ | `0.037070` $\to$ `0.039241` | `0.003433` $\to$ `0.002701` | 100.00% | `0.2184 s` $\to$ `2.5342 s` | $G_{\max} = 200$ (`HV = 0.039231`, `1.7488 s`) reaches **99.97%** of the $G_{\max}=300$ HV (`0.039241`), confirming convergence saturation by generation 200. |
| **Exp 3A** (Farah) | $(p_c, p_m)$ from `(0.60, 0.05)` to `(0.95, 0.40)` | `0.038304` $\to$ **`0.039231`** | `0.002621`–`0.003203` | 100.00% | `1.8284 s`–`2.2647 s` | `(0.90, 0.20)` achieves the **highest HV** (`0.039231`), outperforming both low exploration (`0.038304`) and excessive mutation (`0.039223`). |
| **Exp 3B** (Razak) | $(p_c, p_m)$ from `(0.60, 0.05)` to `(0.95, 0.40)` | `0.034961` $\to$ **`0.035276`** | `0.002094`–`0.002734` | 100.00% | `1.7878 s`–`2.4288 s` | `(0.90, 0.20)` again achieves the **highest HV** (`0.035276`) under dual binding statutory ceilings. |

*(Baseline persona front summary in `run_simulation.py` for `seed=42`: Aiman `K=100, HV=0.053712, S=0.001129, CFR=100.0%`; Farah `K=100, HV=0.039231, S=0.002856, CFR=100.0%`; Encik Razak `K=100, HV=0.035276, S=0.002734, CFR=100.0%`.)*

---

## Pillar 5: Independent Verification Checks (Exact LP Ground Truth & Multi-Seed Robustness)

To address a critical viva follow-up question—*"How do you know `seed=42` is not a lucky seed, and how close is NSGA-II to the true mathematical Pareto frontier?"*—an independent verification script was executed in an isolated scratch workspace (`verify_nsga2_independent.py`) using `scipy` (`1.17.1`).

### 5.1 Independent Check A: Multi-Seed Stochastic Robustness (`seeds = [0, 7, 21, 42, 99]`)

Running `run_nsga2` (`pop_size=100, n_gen=200, p_c=0.90, p_m=0.20`) across **5 independent seeds** yields:

| Persona | $K$ (All Seeds) | HV Mean $\pm$ SD | HV CV (%) | HV Min–Max | Spacing $S$ Mean $\pm$ SD | CFR (All 5 Seeds) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Aiman (B40)** | `[100, 100, 100, 100, 100]` | `0.053711 ± 0.000002` | **0.0046%** | `[0.053709, 0.053715]` | `0.001192 ± 0.000153` | **100.00%** |
| **Farah (M40)** | `[100, 100, 100, 100, 100]` | `0.039229 ± 0.000022` | **0.0557%** | `[0.039208, 0.039263]` | `0.002968 ± 0.000249` | **100.00%** |
| **Encik Razak (T20)** | `[100, 100, 100, 100, 100]` | `0.035158 ± 0.000114` | **0.3236%** | `[0.034986, 0.035276]` | `0.002385 ± 0.000254` | **100.00%** |

- **Compromise Stability & Mathematical Insight:**
  - **Farah:** Compromise $f_1 = 4.2316\% \pm 0.0267\%$ (`4.1995%–4.2623%`), $f_2 = 0.5830 \pm 0.0046$.
  - **Encik Razak:** Compromise $f_1 = 4.4391\% \pm 0.0707\%$ (`4.3448%–4.5360%`), $f_2 = 0.5066 \pm 0.0175$.
  - **Aiman:** Compromise $f_1 = 4.5166\% \pm 0.5981\%$ (`3.9001%–5.3521%`), $f_2 = 0.8289 \pm 0.0583$. **Why does Aiman's TOPSIS compromise move along the line across seeds while HV stays constant to `0.0046%`?** Because for $\tau=0$ and $C < \text{Nisab}$, Aiman's exact Pareto front is a **straight line segment** connecting `100% ASB` to `100% GO+`. After min–max normalization to $[0, 1]^2$ with equal preference $(0.5, 0.5)$, every point $(t, 1-t)$ on that straight line has equal distance to ideal and nadir ($d_i^+ = d_i^- \implies C_i \equiv 0.5$ identically). Thus, $10^{-5}$ floating-point variations break an exact mathematical tie—an honest structural property of equal-weight TOPSIS on linear frontiers.

### 5.2 Independent Check B: Exact Mathematical LP ($\varepsilon$-Constraint) Ground-Truth Comparison

For any fixed persona $(C, \tau)$, `calculate_zakat` uses the fixed capital indicator $\mathbb{I}\{C \ge \text{Nisab}\}$ (`src/domain/tax_zakat.py`), and the piecewise SSPN relief $\min(w_{\text{SSPN}} C, 8000) \cdot \tau / C$ is **concave piecewise-linear**. Introducing a single auxiliary variable $s \in [0, 8000]$ with $s \le w_{\text{SSPN}} C$ converts the problem of maximizing net return $f_1(w)$ subject to $f_2(w) \ge L_{\text{target}}$ and statutory caps into an **exact Linear Program (LP)** solved globally to machine precision via `scipy.optimize.linprog` (`method="highs"`).

Comparing a 1,000-point exact $\varepsilon$-constraint LP front and exact pointwise LP solves at every NSGA-II solution's liquidity level (`seed=42`):

| Persona | Exact LP HV (1,000 pt) | NSGA-II HV (`seed=42`) | **HV Attainment (%)** | **Mean Return Gap** | **Median Return Gap** | **Max Return Gap** | Compromise LP vs NSGA-II Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Aiman (B40)** | `0.053775` | `0.053712` | **99.8815%** | **0.1755 bps** (`0.0018%`) | `0.1168 bps` | `0.7115 bps` (`0.0071%`) | **0.01 bps** (`5.3523%` vs `5.3521%`) |
| **Farah (M40)** | `0.039545` | `0.039231` | **99.2077%** | **1.6129 bps** (`0.0161%`) | `1.1482 bps` | `5.5911 bps` (`0.0559%`) | **0.42 bps** (`4.2198%` vs `4.2156%`) |
| **Encik Razak (T20)** | `0.035440` | `0.035276` | **99.5378%** | **1.3244 bps** (`0.0132%`) | `0.8694 bps` | `10.6612 bps` (`0.1066%`) | **0.30 bps** (`4.3478%` vs `4.3448%`) |

*Exact LP vs. NSGA-II Anchor Verification:*
- **Aiman:** Exact LP Max Return `f1=5.8400%, f2=0.7000` vs NSGA-II `5.8398%, 0.7000`; Max Liquidity `2.7600%, 1.0000` vs NSGA-II `2.7601%, 1.0000`.
- **Farah:** Exact LP Max Return `5.9871%, 0.1229` vs NSGA-II `5.9788%, 0.1248`; Max Liquidity `1.5800%, 0.8714` vs NSGA-II `1.5825%, 0.8710`.
- **Encik Razak:** Exact LP Max Return `5.9771%, 0.1018` vs NSGA-II `5.9747%, 0.1023`; Max Liquidity `3.1367%, 0.7133` vs NSGA-II `3.1356%, 0.7131`.

**Why this matters:** The tiny 0.18–1.61 bps average gap occurs solely because continuous Polynomial Mutation leaves $\approx 0.02\%\text{–}0.42\%$ residual weights on non-basis instruments instead of snapping strictly to LP simplex vertices. Thus, NSGA-II converges to within **~0.016% p.a. on average** of the true global mathematical optimum while demonstrating general-purpose multi-objective evolutionary search capability suitable for future non-linear extensions (such as return covariance or cardinality constraints).

---

## Honest Scope Limitations & Methodological Caveats (Viva Defense Notes)

1. **Deterministic Single-Period Expected Returns (`RETURNS`):** The current formulation optimizes deterministic mean annual yields (`2017–2025` / `2021–2025`) against liquidity `LIQUIDITY`, without a sample return covariance matrix $\Sigma$, downside risk/CVaR, or multi-period transaction/rebalancing costs. Consequently, for fixed $(C, \tau)$, the exact problem is piecewise-linear rather than non-convex quadratic—which made exact LP ground-truth verification possible in Pillar 5, whereas evolutionary search (NSGA-II) remains justified as an extensible framework once non-linear variance/skewness or cardinality constraints are added (Akbay et al., 2020; Cao & Li, 2023; Li et al., 2023; Ramezani & Abouei Ardakan, 2026).
2. **Nisab Trigger on Total Capital $C$:** `calculate_zakat` triggers 2.5% Zakat on zakatable weights (`ASB`, `SSPN`, `GO+`) whenever $C \ge \text{RM } 25,000$, rather than testing whether the zakatable sub-balance itself exceeds RM 25,000. This is conservative and linearizes Zakat for fixed $C$, though an investor putting RM 34,900 into KWSP and RM 100 into ASB would still incur 2.5% Zakat on that RM 100.
3. **Terminology / Citation Nuance in Thesis Text:** In Thesis Section 3.5 (`p=480`), Spacing ($S$) is attributed to `Deb et al. (2002)`, whereas `src/evaluation/metrics.py` implements **Schott (1995)** nearest-neighbour $L_1$ spacing ($S$); similarly, Hypervolume (`p=478`) originates with **Zitzler & Thiele (1999)** rather than Deb et al. (2002).
4. **Test-Budget Difference in CI vs Production:** `tests/test_engine.py` runs `pop_size=60, n_gen=100` for fast regression testing, whereas `run_simulation.py`, `run_ch4_experiments.py`, and the Streamlit prototype default to the tuned `pop_size=100, n_gen=200`.

---

## Verified References Supporting Verification & Baselines

1. **Agensi Kaunseling dan Pengurusan Kredit (AKPK).** (2024). *Financial management and emergency savings guidelines for Malaysian households*. AKPK. `https://www.akpk.org.my` *(Rule-based heuristic baseline in `src/baselines/rule_based.py`).*
2. **Akbay, M. A., Kalayci, C. B., & Polat, O.** (2020). A parallel variable neighborhood search algorithm with quadratic programming for cardinality constrained portfolio optimization. *Knowledge-Based Systems*, 198, Article 105944. *(Verified in `REFERENCES/Akbay et al (2020).pdf`).*
3. **Cao, X., & Li, S.** (2023). A novel dynamic neural system for nonconvex portfolio optimization with cardinality restrictions. *IEEE Transactions on Systems, Man, and Cybernetics: Systems*, 53(11), 6943–6952 *(note: thesis p=664 lists pages 6960–6971; PDF page 1 shows 6943)*. *(Verified in `REFERENCES/Cao & Li (2023).pdf`).*
4. **Coello Coello, C. A.** (2022). Constraint-handling techniques used with evolutionary algorithms. In *Proceedings of the Genetic and Evolutionary Computation Conference Companion (GECCO '22)* (pp. 1310–1333). ACM. `https://doi.org/10.1145/3520304.3533640` *(Verified in `REFERENCES/3520304.3533640.pdf` and web check).*
5. **Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T.** (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2), 182–197. `https://doi.org/10.1109/4235.996017` *(Verified in `REFERENCES/Deb et al (2002).pdf`).*
6. **DeMiguel, V., Garlappi, L., & Uppal, R.** (2009). Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy? *The Review of Financial Studies*, 22(5), 1915–1953. `https://doi.org/10.1093/rfs/hhm075` *(Verified in `REFERENCES/DeMiguel et al (2009).pdf`).*
7. **Hidalgo-Marín, A. J., Nebro, A. J., & García-Nieto, J.** (2026). Efficient selection of investment portfolios in real-world markets: A multi-objective optimization approach. *Algorithms*, 19(1), Article 20 *(note: published running header on pp. 2–29 of `REFERENCES/Hidalgo-marin et al (2025).pdf` states `Algorithms 2026, 19, 20`; thesis `p=673` lists `2025`)*. *(Benchmarks NSGA-II/MOEA/D/SMS-EMOA/SMPSO against $1/N$ using HV & spacing).*
8. **Hwang, C.-L., & Yoon, K.** (1981). *Multiple attribute decision making: Methods and applications — A state-of-the-art survey* (Lecture Notes in Economics and Mathematical Systems, Vol. 186). Springer-Verlag. *(Verified primary source for TOPSIS compromise selection).*
9. **Li, X., Li, B., Jin, T., & Zheng, P.** (2023). Uncertain random portfolio optimization with non-dominated sorting genetic algorithm-II and optimal solution criterion. *Artificial Intelligence Review*, 56(8), 8511–8546. `https://doi.org/10.1007/s10462-022-10388-x` *(Verified in `REFERENCES/Li et al (2023).pdf`).*
10. **Ramezani, D., & Abouei Ardakan, M.** (2026). Large-scale portfolio optimization problem under cardinality constraint with enhanced multi-objective evolutionary algorithms. *arXiv:2607.09566v1* *(unresolved discrepancy noted in `docs/THESIS_ALIGNMENT_AND_FIX_LIST.md`: local PDF `REFERENCES/Ramezani et al (2026).pdf` is `arXiv:2607.09566v1` under this title, whereas thesis `p=686` cites *Fast-converging and extensive search strategies in evolutionary algorithms for cardinality-constrained portfolio optimization*, *Soft Computing*, 1–28 without a verified DOI)*. *(Cites Zitzler et al. 2003 for HV and Deb et al. 2002 for diversity $\Delta$).*
11. **Schott, J. R.** (1995). *Fault tolerant design using single and multicriteria genetic algorithm optimization* (Master's thesis). Massachusetts Institute of Technology. *(Verified primary origin of Spacing metric $S$ implemented in `src/evaluation/metrics.py`).*
12. **Mokhtar @ Mother, M.** (2021). *Fuzzy mixed integer goal programming models for Shariah-compliant equities portfolio selection* (Doctoral dissertation). Universiti Teknologi MARA (UiTM). *(Verified in `REFERENCES/MBT (2021).pdf` pp. 1–2, which lists author **Mazura Bt Mokhtar @ Mother**; thesis `p=689` erroneously cites `Wahab, M. B. T.`).*
13. **Wang, Z., Ding, Q., Ding, D., Zhu, S., Ren, J., Wang, Y., & Tan, C. H.** (2026). Reinforcement learning-guided NSGA-II enhanced with gray relational coefficient for multi-objective optimization: Application to NASDAQ portfolio optimization. *Mathematics*, 14, Article 296 *(note: thesis p=690 lists Algorithms 19(1) Art. 35; PDF p. 2 header reads `Mathematics 2026, 14, 296`)*. *(Verified in `REFERENCES/wang et al (2026).pdf`).*
14. **Zitzler, E., & Thiele, L.** (1999). Multiobjective evolutionary algorithms: A comparative case study and the strength Pareto approach. *IEEE Transactions on Evolutionary Computation*, 3(4), 257–271; and **Zitzler, E., Thiele, L., Laumanns, M., Fonseca, C. M., & da Fonseca, V. G.** (2003). Performance assessment of multiobjective optimizers: An analysis and review. *IEEE Transactions on Evolutionary Computation*, 7(2), 117–132. *(Verified primary origin of Hypervolume indicator).*
