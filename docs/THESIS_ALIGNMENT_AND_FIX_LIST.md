# Thesis-to-Code, Dataset & Lecturer-Guideline Alignment and Fix List

**Project:** *Multi-Objective Portfolio Optimisation of Shariah-Compliant Local Investment Instruments Using Non-Dominated Sorting Genetic Algorithm II*  
**Audited Thesis File:** `FYP_Thesis_Muhammad_Hafiy_Imran_UiTM.docx` (691 top-level body paragraphs `p=000`–`p=690`, 26 `w:tbl` tables inside `w:sdtContent`, 9 embedded media images, 8 Word sections)  
**External Sources Audited (Read-Only):**
- `C:\Users\Hafiy Imran\Desktop\CSP 650 FYP\DATASET\` (`asset data.xlsx`, `TNG GO+.csv`, `SHOPEE MONEY+.csv`)
- `C:\Users\Hafiy Imran\Desktop\CSP 650 FYP\REFERENCES\` (21 PDF files)
- `C:\Users\Hafiy Imran\Desktop\CSP 650 FYP\material\` (`Thesis Formatting.pdf`, `CSP650 Chapter 4 - updated 2.pdf`, `Copy of Chapter 3 Guide.pdf`, `ch3-to-ch4-block-map.png`, `20264 Final Year Project 6A.pdf`, `CSP600 - LR.pdf`, `CSP600 - RM.pdf`)
- Scribbr Dissertation Guides (`https://www.scribbr.com/dissertation/results/`, `https://www.scribbr.com/dissertation/discussion/`)

> **Access & Scope Disclosures:**
> 1. **Canva Slide Decks (`DAHFl9OP6j8`, `DAHGAMiZN9A`):** Direct inspection via the Canva MCP `read-design` tool returned `permission_denied` because both URLs are external view-only share links not owned by the authenticated Canva account. In accordance with strict integrity rules, no contents from those two slide decks are guessed or fabricated in this audit.
> 2. **Parallel Milestone 1 Coordination:** Milestone 1 is updating `src/config.py` (comment-only lines 22–30), updating `Figure_3_1_System_Architecture_QuantAI.drawio`, and creating `README.md` in parallel. Both the pre-M1 baseline state and the M1 alignment target are documented below without modifying those files here.
> 3. **Direct Execution Baseline:** All workspace metrics reported below were verified directly via:
>    - `.\venv\Scripts\python.exe -m pytest -v` → **111 passed in 18.37s**
>    - `.\venv\Scripts\python.exe run_simulation.py` → clean exit `0` across `Aiman`, `Farah`, `Encik Razak`
>    - `.\venv\Scripts\python.exe run_ch4_experiments.py` → clean exit `0`, `TC-01` through `TC-06` all `PASS` (`K_total = 300`)

---

## Part A: Codebase, Dataset & Diagram vs. Thesis Alignment Matrix

### A.1 Master Alignment Summary

| Area | Codebase / Dataset / Diagram State | Thesis Statement / Location | Status | Required Action |
| :--- | :--- | :--- | :--- | :--- |
| **Streamlit UI Navigation & Layout** | `app/streamlit_app.py` (`L29–58`) uses `st.navigation(pages, position="top")` with `initial_sidebar_state="collapsed"` across 3 pages: `Simple Planner` (`app/app_pages/simple_planner.py`), `Instruments Guide` (`app/app_pages/instruments_guide.py`), `Technical Lab (NSGA-II)` (`app/app_pages/technical_lab.py`), backed by `app/shared.py`. No sidebar exists. | Sec 3.4.5 (`p=441`), Sec 4.6.1 (`p=608`: *"Sidebar controls capture..."*), Table 4.14 (`Table 20` in `.docx`, `p=601`, col 2 header: *"Sidebar User Inputs (C, Income, τ)"*). | **MISALIGNED** | Update thesis Sec 3.4.5, Sec 4.6.1, and Table 4.14 to describe the 3-page top-navigation architecture (`Simple Planner`, `Instruments Guide`, `Technical Lab`) and compact top control bar / popovers instead of sidebar controls. |
| **Prototype Screenshots (Figs 4.7–4.9)** | Live 3-page Streamlit app runs via `streamlit run app/streamlit_app.py`. | `Tables 21–23` (`p=603`, `p=605`, `p=607`) contain `[INSERT SCREENSHOT: FIGURE 4.7/4.8/4.9]` placeholder boxes with zero embedded UI images. | **INCOMPLETE** | Capture and insert screenshots of the running 3-page UI (Simple Planner / Technical Lab) for Input Sets I–III and replace placeholder tables `Tables 21–23`. |
| **Table 4.14 GO+ Ringgit Value (Encik Razak)** | `run_simulation.py` / `technical_lab.py` TOPSIS compromise (`w_L=0.50`) yields exact `allocations_rm[GO+] = RM 98.18` (`w_GO+ = 0.021818%`, displayed rounded as `0.02%` in weight tables). | Table 4.14 (`Table 20`, row 3, `p=601`) writes `GO+ RM 90.00 / RM 20k` (computed from rounded `0.02% × 450,000`). | **MINOR DISCREPANCY** | Update Table 4.14 (`Table 20`) Encik Razak GO+ allocation to `RM 98.18` (or `RM 98` if rounded to whole Ringgit as in `Simple Planner` cards). |
| **Expected Returns Vector (`R`) & Comments** | `src/config.py` `L31`: `RETURNS = np.array([0.0584, 0.0311, 0.0561, 0.03760, 0.0276])` matches `DATASET/asset data.xlsx` means (`5.8444%`, `3.1056%`, `5.6056%`, `3.7556%`, `2.7560%`). Pre-M1 comments (`L24–30`) falsely stated `"placeholder / illustrative values"` and listed stale 2023 rates (`5.25%, 3.10%, 5.40%, 3.60%, 3.45%`). | Table 4.2 (`Table 8`, `p=506`) & `p=505` match `RETURNS` (`5.84%`, `3.11%`, `5.61%`, `3.76%`, `2.76%`; equal-weight mean `4.216%`). | **PARTIALLY ALIGNED** (M1 updating `src/config.py` comments) | Keep `RETURNS` unchanged; verify M1's comment-only update on `src/config.py` `L22–30` reflects `DATASET/asset data.xlsx` & `TNG GO+.csv`. |
| **Figure 4.1 Annual Yield Trajectories** | `generate_ch4_figures.py` `L63–67` (`plot_figure_4_1`) hardcodes annual arrays that **do not match** `DATASET/asset data.xlsx` or `DATASET/TNG GO+.csv` for multiple years (see Section A.2 below), even though 9-yr/5-yr means coincide (`5.84%`, `3.11%`, `5.61%`, `3.76%`, `2.76%`). | Embedded Figure 4.1 (`p=507–508`, `media/image8.png`) plots those mismatched trajectories from `generate_ch4_figures.py`. | **MISALIGNED (DATA)** | Correct `yields_asb`, `yields_th`, `yields_kwsp`, `yields_sspn`, `yields_go` in `generate_ch4_figures.py` to match `DATASET/asset data.xlsx`, regenerate `Figure_4_1.png`, and re-embed in `.docx` `p=507–508`. |
| **Unused Dataset (`SHOPEE MONEY+.csv`)** | `DATASET/SHOPEE MONEY+.csv` (210 rows, `17/11/2025` to `25/09/2026`, fund price `1.0000`–`1.0302`) is present in `DATASET/` but completely unused by code. Also `TNG GO+.csv` mixes `dd-mm-yyyy` and `dd/mm/yyyy` date formats (`12/12/2025`). | Thesis covers only 5 instruments (`ASB, TH, KWSP, SSPN, GO+`) through FY2025 and never mentions `SHOPEE MONEY+.csv`. | **UNREFERENCED FILE** | Either archive/exclude `SHOPEE MONEY+.csv` from the FY2025 benchmark dataset folder or explicitly document in Thesis Sec 3.2 / Appendix that it was collected during exploratory scoping and excluded due to <1-year history and 2026 dates. |
| **`run_simulation.py` Table Header Typo** | `run_simulation.py` `L166` prints `w__KWSP | w__SSPN` (double underscores). | Tables 4.11–4.13 (`Tables 17–19`) use clean headers `KWSP (%)`, `SSPN (%)`. | **COSMETIC CODE DEFECT** | Fix `w__KWSP` / `w__SSPN` → `w_KWSP` / `w_SSPN` in `run_simulation.py` `L166` (if non-core formatting edits are permitted later; keep locked under current run). |
| **`run_ch4_experiments.py` vs. Tables 4.7–4.10 & 4.15** | Executed directly: Exp 1 (`HV=0.037752..0.039397`, `S=0.011312..0.001454`), Exp 2 (`HV=0.037070..0.039241`), Exp 3A/3B, Exp 4 (`TC-01`..`TC-06` all `PASS`). Wall-clock runtime varies slightly by CPU load (`2.20–3.04 s` vs `2.09–2.33 s`). | Tables 4.7–4.10 & 4.15 (`Tables 13–16, 24`) match every deterministic metric (`K`, `HV`, `S`, `CFR`, `max|sum(w)-1|=1.00e-12`, `min(w)=2.29e-07`, `RM_SSPN<=3.71`, `RM_GO+<=19,981.81`, `RM_ASB<=299,329.94`). | **ALIGNED** | Note hardware environment / seed in Table 4.6–4.9 footnotes so minor wall-clock differences (`~2.1–3.0 s`) are expected on re-execution. |
| **`engine.py` Hardcoded `ZAKAT_NISAB` vs Custom `nisab`** | `src/optimization/problem.py` `L167` passes `self.nisab` to `calculate_zakat`, so UI overrides (`simple_planner.py` `L198`, `technical_lab.py` `L227`) affect `res.F` (`OptimizationResult.net_returns`). **However**, `src/optimization/engine.py` `L249` computes `OptimizationResult.zakat_rm` using global `ZAKAT_NISAB` (`25_000.0`) instead of `problem.nisab`. | Thesis only tests default `Nisab = RM 25,000` (`p=380`, `p=532`), where `problem.nisab == ZAKAT_NISAB`. | **LATENT BUG (CODE)** | Flag for future maintenance: `engine.py` `L249` should read `problem.nisab` instead of `ZAKAT_NISAB` so custom UI Nisab overrides stay consistent between `net_returns` and `zakat_rm`. |
| **Algorithmic & Mathematical Details (`engine.py`, `operators.py`, `Table 3.2`, `Table 3.3`)** | 1) `engine.py` `L208` passes `SBX(prob=0.90, prob_var=0.90, eta=20.0)` (`prob_var=0.90` overrides pymoo's `0.5` default).<br>2) `operators.py` `L54–57` (`simplex_normalize`) returns `[0,...,0]` when all raw weights `<= 0`, whereas its docstring (`L52`) claims uniform output (`tests/test_domain.py` `L167–173` documents actual `[0,...,0]` behaviour).<br>3) `metrics.py` implements `HV`, `S`, `CFR`, `TOPSIS`. | 1) Thesis Sec 3.4.2 (`p=422`) & `Table 3.2` (`Table 5`) specify `p_c = 0.90`, `η_c = 20`, omitting `prob_var = 0.90`.<br>2) Eq at `p=306`/`p=417` (`max(0, c'_i) / (sum max(0, c'_j) + ε)`) matches actual `operators.py` code.<br>3) `Table 3.3` (`Table 6`, `p=476`) omits `Zakat Liability (RM)` from the 3-row financial metrics column despite Sec 3.6.2 & Tables 4.5, 4.11–4.14. | **MINOR GAPS** | Document `prob_var = 0.90` in Table 3.2 / Sec 3.4.2; add `Annual Zakat Liability (RM)` to `Table 3.3` (`Table 6`); align `operators.py` docstring with `test_domain.py` in future maintenance. |
| **Diagrams (`Figure_3_1` & `Experiment_Design_Flow`)** | `Figure_3_1_System_Architecture_QuantAI.drawio` (pre-M1) cited non-existent `historical_returns.csv` in `L1` and omitted 3-page top-nav UI in `L4` (M1 updating). `Experiment_Design_Flow_QuantAI.drawio` cell `S1c` writes `"RM 2k rebate"`; metrics in `S2a`, `S3b`, `S3c` match `run_ch4_experiments.py`. | Thesis Fig 3.1 (`p=347`, `media/image5.png`) matches the pre-M1 diagram (`historical_returns.csv`, single-view Layer 4). Thesis `p=528`, `p=530`, `p=595` and `generate_ch4_figures.py` `L136, 138` also say `"rebate"` despite Sec 2.3.3 (`p=257`) distinguishing **tax relief** from **tax rebate**. | **MISALIGNED** | Re-export updated `Figure_3_1` (post-M1) into Thesis `p=347`. Replace `"rebate"` with `"tax relief"` / `"tax savings"` in `Experiment_Design_Flow` (`S1c`), `generate_ch4_figures.py` (`L136, 138`), and Thesis `p=528, 530, 595`. |
| **Instrument Logos (`app/assets/logos/`) & App Copyright** | `app/assets/logos/` contains 5 `.svg` files (`asnb.svg`, `epf.svg`, `ptptn.svg`, `tabung_haji.svg`, `tng.svg`), all resolved by `find_logo_file()` via `logo_aliases` in `app/shared.py`. `README.txt` lists `.png` as recommended filenames (`asb.png`, `th.png`, `kwsp.png`, `sspn.png`, `goplus.png`). `simple_planner.py` `L477` & `technical_lab.py` `L1079` display `© 2025 FYP`. | Thesis cover/front matter is dated `FEBRUARY 2027` (`p=029, 050, 071, 084`), while citing `2026` institutional sources (`p=662, 663, 670, 683–685`). | **MINOR COSMETIC** | Logos work cleanly; optionally note `.svg` files in `README.txt` and align app footer year (`2025`/`2026`/`2027`) with submission date. |

### A.2 Exact Year-by-Year Mismatch: `generate_ch4_figures.py` (`plot_figure_4_1`) vs. `DATASET/`

In `generate_ch4_figures.py` (`L63–67`), the annual arrays plotted in **Figure 4.1(a)** (`media/image8.png` in Thesis `p=507–508`) diverge from `DATASET/asset data.xlsx` (`Sheet1`, rows 2–10) and `DATASET/TNG GO+.csv` as follows:

| Instrument | Year(s) | `DATASET/asset data.xlsx` (Primary) | `DATASET/TNG GO+.csv` Annual Mean | `generate_ch4_figures.py` (`L63–67`) | Effect on Mean (`RETURNS`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ASB** | 2020 | **5.00%** | — | **4.25%** (-0.75 pp) | `asset data.xlsx` 9-yr sum = `52.60` → `5.8444%` (`0.0584`); script sum = `52.56` → `5.8400%` |
| **ASB** | 2022 | **5.10%** | — | **4.60%** (-0.50 pp) | — |
| **ASB** | 2025 | **5.75%** | — | **6.96%** (+1.21 pp) | Fabricated upward spike in 2025 instead of flat `5.75%` (2024–2025) |
| **Tabung Haji (TH)** | 2025 | **3.50%** | — | **3.54%** (+0.04 pp) | `asset data.xlsx` mean `3.1056%` (`0.0311`); script mean `3.1100%` |
| **KWSP Shariah** | 2025 | **6.15%** | — | **6.19%** (+0.04 pp) | `asset data.xlsx` mean `5.6056%` (`0.0561`); script mean `5.6100%` |
| **SSPN Prime** | 2025 | **4.10%** | — | **4.14%** (+0.04 pp) | `asset data.xlsx` mean `3.7556%` (`0.0376`); script mean `3.7600%` |
| **TNG GO+** | 2021 | **1.46%** | `1.4556%` (292 days) | **1.45%** (-0.01 pp) | `asset data.xlsx` 5-yr mean = `2.7560%` (`0.0276`); `TNG GO+.csv` = `2.7572%`; script = `2.7600%` |
| **TNG GO+** | 2022 | **2.03%** | `2.0308%` (365 days) | **2.15%** (+0.12 pp) | — |
| **TNG GO+** | 2023 | **3.48%** | `3.4823%` (364 days) | **3.42%** (-0.06 pp) | — |
| **TNG GO+** | 2024 | **3.47%** | `3.4747%` (361 days) | **3.43%** (-0.04 pp) | — |
| **TNG GO+** | 2025 | **3.34%** | `3.3425%` (357 days) | **3.35%** (+0.01 pp) | — |

> **Root Cause Note:** Someone appears to have back-adjusted the 2025 values (and ASB 2020/2022, GO+ 2021–2025) in `generate_ch4_figures.py` so the arrays would sum to exact 2-decimal multiples of `9 × 5.84 = 52.56`, `9 × 3.11 = 27.99`, etc., rather than plotting the true primary yearly rates from `asset data.xlsx`. Figure 4.1(a) in the thesis must be regenerated from `asset data.xlsx` so the chart matches official ASNB/TH/KWSP/PTPTN/Principal declarations.

---

## Part B: Lecturer Guidelines (`material/` + Scribbr) Compliance Audit

### B.1 UiTM `Thesis Formatting.pdf` (Appendices A–L) Compliance

| Guideline Criterion | UiTM `Thesis Formatting.pdf` Standard | Observed State in `.docx` | Compliance |
| :--- | :--- | :--- | :--- |
| **Cover & Title Page Margins** (App. A–B) | 5 cm Top, Bottom, Left, Right. | `Sect 0` & `Sect 1`: `top=5.0, bottom=5.0, left=5.0, right=5.0` cm (A4 `21.0 × 29.7` cm). | **COMPLIANT** |
| **Body & Front Matter Margins** (App. C–K) | Top 3.0 cm, Bottom 2.0 cm, Left 4.0 cm, Right 2.5 cm. | `Sect 2`–`Sect 7`: `top=3.0, bottom=2.0, left=4.0, right=2.5` cm. | **COMPLIANT** |
| **Font Family & Size** (App. D–K) | **Times New Roman (TNR)**: 12 pt body/front-matter text; 14 pt bold headings (`Title` 18 pt on Cover/Title Page). | **Non-TNR fonts embedded**: `Gungsuh` (46 runs + Tables 2, 5, 9, 11, 20, 24), `Arial` (51 runs), `Cardo` (8 runs), `Caudex` (5 runs + Table 5), `Calibri` (`Heading4–6`, `Subtitle` in `styles.xml`). Also `p=030` (`Universiti Teknologi MARA`) and `p=034` (Title) are 18 pt, matching App. B, while `p=000` (`UNIVERSITI TEKNOLOGI MARA`) and `p=013, 019, 029` use `12 pt` instead of `14 pt` bold (App. A). | **NON-COMPLIANT** |
| **Abstract Word Count & Spacing** (App. F) | Single spacing (`240`), justified, preferably one paragraph, 250–300 words. | `p=095`: `sp=240`, `jc=both`, 1 paragraph, **273 words**. | **COMPLIANT** |
| **Line Spacing & Justification** (App. E, G–K) | Front matter single-spaced; Body 1.5 line spacing (`360`), justified (`both`), 2 single lines after Chapter heading, 1.5 lines after Section headings. | Body prose mostly `sp=360, jc=both`, **but** LOF (`p=107–118`) has `sp=None` (`after=40`) instead of 1.5 spacing; some body headings/paragraphs (`p=350, 372, 387, 405, 414, 440, 503, 504, 514, 590, 598, 599, 611, 632, 635, 638`) have `sp=None` (inheriting default single spacing instead of `360`); `Table 2.1`–`Table 5.1` captions have `sp=240` (acceptable for captions, though `p=319`–`p=630` table captions are left-aligned `jc=left` / `jc=None` whereas Figure captions are `jc=center`). | **PARTIALLY COMPLIANT** |
| **Front-Matter Roman Page Numbers** (App. C–J) | Dynamic lowercase Roman numerals (`i` omitted on title page, `ii`–`ix` centered at bottom in TNR 12 pt). | `word/footer1.xml` (`ii`), `footer3.xml` (`iii`), `footer4.xml` (`iv`), `footer5.xml` (`v`) are **hardcoded literal text** (no `PAGE` field, no TNR font/size); `word/footer6.xml` (`Sect 6`: TOC, LOF, LOT, Abbreviations) is **completely empty** (missing `vi`–`ix`). Only `Sect 7` (`footer2.xml`) uses a `PAGE` field (`1..`). | **NON-COMPLIANT** |
| **TOC / LOF / LOT Structure** (App. G–I) | Complete TOC, LOF, LOT with right-aligned page numbers (`CONTENT / PAGE`, `FIGURE / PAGE`, `TABLE / PAGE`). | `TABLE OF CONTENTS` (`p=097–102`) is **completely empty**; `LIST OF FIGURES` (`p=107–118`) and `LIST OF TABLES` (`p=123–145`) lack all page numbers (trailing `<w:tab/>` with empty value). LOF uses `2.1` while LOT uses `Table 2.1` (prefix style mismatch). | **NON-COMPLIANT** |
| **Referencing Style** (App. L) | UiTM guide specifies **APA 6th Edition** (`Location: Publisher`, `&` in parenthetical, `and` in narrative). | Thesis uses **APA 7th Edition** (no publisher locations, `Article 105944`, DOIs as `https://doi.org/...`). Acceptable if faculty permits APA 7th, but must be consistent and accurate against primary PDFs (see Part C.9). | **STYLE DRIFT (APA 7th vs 6th)** |
| **Supervisor Name Consistency** | Consistent academic title & name across Approval & Acknowledgement. | `p=060`: `Professor Dr. Marina binti Yusoff`; `p=068`: `Professor Dr Marina Yusoff`; `p=089`: `Professor Dr Marina binti Yusoff` (`Dr.` vs `Dr`, `binti` omitted in `p=068`). | **INCONSISTENT** |

### B.2 `ch3-to-ch4-block-map.png`, `CSP650 Chapter 4 - updated 2.pdf` & `Copy of Chapter 3 Guide.pdf`

1. **Chapter 3 → Chapter 4 Block Alignment (`ch3-to-ch4-block-map.png`):**
   - `3.1 System Architecture` → `4.1 Overview (Table 4.1 Roadmap)` ✅ (Present and well-mapped).
   - `3.2 Data Acquisition & Parameterisation` → `4.2 Dataset Profile & Parameterisation (Tables 4.2–4.3, Fig 4.1)` ✅ (Present; fix Fig 4.1 data mismatch per A.2).
   - `3.3 Mathematical Formulation` → `4.3 Model & Constraint Verification (Tables 4.4–4.5, Fig 4.2)` ✅ (Present).
   - `3.4 NSGA-II Architecture` → `4.4 Experimental Setup & Parameter Tuning (Tables 4.6–4.9, Fig 4.3)` ✅ (Present).
   - `3.5 Persona Simulation & Baselines` → `4.5 Comparative Persona Simulation (Tables 4.10–4.13, Figs 4.4–4.6)` ✅ (Present).
   - `3.6 Prototype & Validation` → `4.6 Prototype Implementation & Functional Testing (Tables 4.14–4.15, Figs 4.7–4.9)` ⚠️ (**Gaps:** Missing Figs 4.7–4.9 screenshots; `red dashed box` in `ch3-to-ch4-block-map.png` highlights *"Testing results / usability score — most often missing"*; functional tests `TC-01`–`TC-06` are present, while user/usability testing is omitted and acknowledged in Sec 5.4 Limitation 4).
   - **Research Methodology Table (`Copy of Chapter 3 Guide.pdf` p. 2–4):** Ch 3 (`p=337–491`) lists 4 phases in bullet text (`p=342–345`) and Figure 3.1, but does **not** include the lecturer's recommended **Research Methodology Table** (`Research Objective | Phase | Activities | Sources | Deliverables`) at the start of Ch 3.
   - **Algorithm Comparison (`CSP650 Chapter 4 - updated 2.pdf` p. 22):** Under `"Optimization"`, the slide lists `Effects of Parameter Tuning`, `Comparison between GA and XX algorithms (Modeling Time, Performance Accuracy)`, and `Prototype Interface (Set of Input I, Set of Input II)`. The thesis compares NSGA-II against two non-evolutionary baselines (`Naive 1/N` and `Rule-Based AKPK`), rather than a second metaheuristic (e.g., `MOEA/D` or `SPEA2`), which is deferred to Sec 5.5 Recommendation 3 (`p=655`). Worth noting explicitly for viva defense.
   - **Diagram Colours (`Copy of Chapter 3 Guide.pdf` p. 5):** Warns against dark colours in diagrams for hardcopy printing; `Figure_3_1` and `Experiment_Design_Flow` use dark `#0B132B` / `#0F172A` swimlane headers.

### B.3 Scribbr Results vs. Discussion Separation (`scribbr.com/dissertation/results/` & `discussion/`)

- **Scribbr Rule:** Results should present objective findings (tests, descriptive stats, tables/figures, past tense) **without** literature citations or subjective interpretation; Discussion should interpret meaning, tie back to RQs and literature, state implications, acknowledge limitations, and give recommendations **without** introducing new results or copy-pasting raw tables.
- **UiTM Context (`CSP650 Chapter 4 - updated 2.pdf` p. 4, 10–14):** UiTM allows either a combined `Chapter 4: Results and Discussions` or separate subsections, while cautioning against repeating table values verbatim and against *"the discussion does not discuss"*.
- **Findings in the Thesis:**
  1. **Chapter 4 (`p=492–622`, titled `RESULTS AND DISCUSSIONS`):** Interleaves **43 in-text citations** (e.g., `Markowitz, 1952`, `Deb et al., 2002`, `DeMiguel et al., 2009`, `Kamari, 2020`, `Razak, 2020`, `AKPK, 2024`, `Coello Coello, 2022`) directly inside every subsection (`4.2.1`–`4.6.2`). While permitted under UiTM's combined Results & Discussions model, **Sections `4.3.2` (`p=536`), `4.5.2` (`p=580`), `4.5.3` (`p=589`), `4.5.4` (`p=597`), `4.6.1` (`p=610`), and `4.6.2` (`p=616`)** repeat nearly identical literature-comparison boilerplate (*"Compared with Markowitz (1952) and Naive 1/N (DeMiguel et al., 2009)..."*). Also, Chapter 4 uses **present tense** throughout (`"confirms"`, `"shows"`, `"achieves"`) rather than Scribbr's recommended past tense for reporting completed experimental results.
  2. **Chapter 5 (`p=623–657`, titled `CONCLUSION AND RECOMMENDATIONS`):** Contains **13 in-text citations** and repeats granular Chapter 4 metrics in `5.2.1–5.2.3` (`p=633–640`: `5.352%`, `4.216%`, `HV = 0.039231`, `S <= 0.002856`, `RM 8,200.00` vs `RM 205.29`, `+RM 70,000.00`). Per Scribbr's Discussion/Conclusion guides, Chapter 5 should keep summary findings high-level rather than re-listing decimal metrics, and should avoid introducing new citations in conclusion summaries unless tying interpretations to prior work. On the positive side, **Section 5.4 (`Research Limitations`, `p=645–650`)** and **Section 5.5 (`Recommendations for Future Work`, `p=651–655`)** follow Scribbr's framework closely.

### B.4 `20264 Final Year Project 6A.pdf` (Academic Writing, UK vs. US Spelling, Turnitin Hygiene)

1. **Mixed UK vs. US Spelling (Slide 25 & Slide 34):**
   - The thesis predominantly follows **British/Malaysian English**: `optimisation` (×35), `parameterisation` (×9), `normalisation` (×8), `standardised` (×8), `maximisation` (×8), `modelling` (×4), `minimisation` (×4), `initialisation` (×2), `behaviour` (×1), `penalised` (×1), `fulfilment` (×2), `acknowledgement` (×1).
   - **US Spelling Leaks (Fix to UK `"Modelling"`):** `Modeling` appears in **`p=112`** (LOF: `Wall-Clock Modeling Time`), **`p=540`** (Sec 4.4.1: `Modeling Time`), **`p=555`** (Fig 4.3 caption: `Wall-Clock Modeling Time`), and inside `Figure_4_3.png` axis labels (`generate_ch4_figures.py` `L216, 239`), directly conflicting with `Modelling Time` in Tables 4.7–4.9 (`Tables 13–15`) and `modelling` in `p=323, 340, 620, 657`!
2. **Turnitin & Examiner Red Flags (Slide 33 & Slide 34):**
   - **"Invalid sources or citations that do not match with the reference section":** Critical mismatches found against `REFERENCES/` PDFs (see Part C.9, notably `Wahab, M. B. T. (2021)` vs `Mazura Bt Mokhtar @ Mother`, `Rasoulzadeh et al. (2022)` uncited + wrong DOI/authors/title, `Kamari (2020)` fabricated Malay title, `Fauzi et al. (2020)` wrong issue/pages, `Cao & Li (2023)` wrong pages, `Ramezani & Abouei Ardakan (2026)` wrong title/venue).
   - **"Inconsistent layout/fonts" & "Replaced characters":** Non-TNR fonts (`Gungsuh` CJK font on English/math text, `Cardo`, `Caudex`, `Arial`) and raw LaTeX tokens (`∑_{i=1}^5`, `I_{C ≥ RM 25,000}`) in prose paragraphs.

---

## Part C: Complete Formatting, Cross-Reference, Mathematical Typesetting & Reference Fix List

### C.1 Empty Table of Contents (`p=097–102`) & 22 Empty Heading Paragraphs

- **Defect 1 — Empty TOC (`p=097–102`):** `p=097` (`TABLE OF CONTENTS`), `p=100` (`\tCONTENT\tPAGE`), `p=101` (`\t`), `p=102` (`\n` page break). There is **no Word TOC field** (`TOC \o "1-3" \h \z \u`) and zero chapter/section listings.
  - **Fix:** After fixing the 22 empty heading paragraphs below, place cursor at `p=101`, go to **References → Table of Contents → Custom Table of Contents** (3 levels, TNR 12 pt, 1.5 line spacing, right-aligned dotted leader tab at right margin), insert the automated TOC field, and press **F9 → Update entire table**.
- **Defect 2 — 22 Empty Paragraphs Styled as `Heading2` / `Heading3`:** Paragraphs **`p=186, 198, 211, 218, 231, 237, 246, 255, 274, 285, 293, 315, 329, 349, 386, 419, 431, 443, 502, 513, 537, 543`** contain only a blank line/break (`\n`) while carrying style `Heading2` or `Heading3`. Updating an automated TOC will generate 22 blank numbered/unnumbered TOC lines!
  - **Fix:** Change style of all 22 paragraphs from `Heading2`/`Heading3` to `Normal` (or delete the spacer paragraphs and control spacing via `Heading2`/`Heading3` *Spacing Before/After*).

### C.2 List of Figures (`p=106–119`) & List of Tables (`p=122–145`)

- **Defect:** Both lists are static plain text with leading double tabs (`\t\t2.1\t...`), trailing `<w:tab/>` characters, and **zero page numbers**. Moreover:
  - LOF (`p=107–118`) has `spacing_line = None` and `after = 40` (single-spaced, cramped) and omits the `"Figure "` prefix (`2.1` vs `Table 2.1` in LOT). Also `p=112` has US spelling `Modeling`.
  - LOT (`p=123–145`) has `spacing_line = 360, after = 40`, and `p=135–137` contain raw underscores (`N_pop`, `G_max`, `p_c`, `p_m`).
  - `p=119` (`\t\t\t`) is a stray empty tabbed paragraph at the end of LOF.
- **Fix:** Replace static entries with automated Word **Insert Table of Figures** (for Figure captions and Table captions separately, TNR 12 pt, 1.5 line spacing, right-aligned page numbers with dot leaders) OR populate exact page numbers manually after final pagination, remove leading double tabs/stray `p=119`, standardize prefix (`Figure 2.1` / `Table 2.1`), and fix `Modeling` → `Modelling` at `p=112`.

### C.3 Duplicate Figure 2.1 Caption, Cropped Dual-Panel Drawings & Heading/Caption Consistency

| Location | Exact Symptom | Concrete Word / XML Fix |
| :--- | :--- | :--- |
| **`p=209` & `p=210`** | **Duplicate Figure 2.1 caption:** `p=209` is static bold `Figure 2.1: Efficient Frontier in Markowitz Mean-Variance Optimisation`, immediately followed by `p=210`: `Figure 2. [FLD: SEQ 2.]1 Efficient Frontier in Markowitz Mean-Variance Optimisation` (broken `SEQ 2.` field + extra space in `2. 1` + missing colon). | Delete `p=210` completely (or convert all 13 Figure captions to proper `SEQ Figure \* ARABIC` fields consistently). Ensure `p=209` is `TNR 12 pt bold` centered. |
| **`p=228/229`, `p=507/508`, `p=525/526`, `p=553/554`** | **Four figures embedded twice in consecutive paragraphs:** `media/image4.png` (Fig 2.2), `media/image8.png` (Fig 4.1), `media/image1.png` (Fig 4.2), and `media/image6.png` (Fig 4.3) each appear in two stacked paragraphs using `<a:srcRect>` left/right crops (`r=43771` then `l=55823`). Both paragraphs also carry `<w:ind w:left="708.66"/>` (1.25 cm left indent despite `jc=center`), shifting images off-center! | Replace `p=507/508` with a single full-width (or vertically stacked) regenerated `Figure_4_1.png` (corrected against `asset data.xlsx`), and remove the artificial `w:ind left="708.66"` from all figure paragraphs (`p=208, 228–229, 347, 507–508, 525–526, 553–554, 576, 585, 593`) so figures center cleanly between margins. |
| **`p=656` (`5.6   Concluding Remarks`)** | Uses **3 ASCII spaces** instead of `<w:tab/>` (`5.6\tConcluding Remarks`), unlike all other `Heading2` paragraphs (`1.1`–`5.5`). | Replace the 3 spaces in `p=656` with a tab (`\t`) aligned to the `Heading2` tab stop. |
| **`p=000`–`p=050` (Cover & Title Page)** | `p=000` (`UNIVERSITI TEKNOLOGI MARA`), `p=013`, `p=019`, `p=029` use `12 pt` instead of `14 pt` bold (App. A); `p=038, 043, 050` use `12 pt` instead of `14 pt` bold (App. B). Also `p=068` (`Professor Dr Marina Yusoff`) vs `p=060` (`Professor Dr. Marina binti Yusoff`) vs `p=089` (`Professor Dr Marina binti Yusoff`). | Format Cover (`p=000, 013, 019, 029`) and Title Page (`p=038, 043, 050`) in TNR 14 pt bold per `Thesis Formatting.pdf` App. A–B; standardize supervisor's name across `p=060, 068, 089`. |
| **Table Captions (`p=249`..`p=630`)** | Table captions `p=319, 332, 353, 438, 476, 501, 506, 516, 523, 533, 541, 546, 552, 561, 568, 574, 583, 592, 601, 613, 619, 630` use `jc=left` (and `p=249` uses `jc=None`), single spacing `240`. | Standardize all Table captions (`Table 2.1`–`Table 5.1`) to consistent alignment, bold prefix, and spacing per UiTM guidelines. |

### C.4 Raw ASCII Underscores (`_`) & Raw LaTeX Syntax in Body Text and Tables (93 Paragraphs + 9 Tables)

A total of **93 top-level paragraphs** contain raw ASCII underscores `_` inside `w:t` text runs (**90 prose/caption paragraphs**, excluding URLs at `p=680, 685` and file path `app/streamlit_app.py` at `p=441`). Of these, **12 paragraphs also contain raw LaTeX braces/carets** (`_{...}`, `^`):

1. **Raw LaTeX Braces/Carets in Prose (12 paragraphs — highest priority):**
   - `p=268`: `∑_{i=1}^5 w_i = 1`
   - `p=272`: `∑_{i=1}^5 w_i L_i`
   - `p=292`: `P_{t+1}`
   - `p=309`: `∑_{i=1}^5 w_i = 1.0`
   - `p=314`: `f_{1,penalised}(w) = f₁(w) − ∑_{k=1}^K γ_k`
   - `p=360`: `y_{t,k}`
   - `p=363`: `R_{GO+}`
   - `p=409`: `∑_{i=1}^5 w_i = 1.0`
   - `p=418`: `∑_{i=1}^5 ŵ_i = 1.0`
   - `p=532`: `I_{C ≥ RM 25,000}`
   - `p=534`: `I_{C ≥ 25,000}`
   - `p=634`: `I_{C ≥ RM 25,000}`
   - *(Plus raw caret notation `^T`, `^5`, `^(N×N)`, `^(1)`, `^(2)`, `^Equal` in `p=202, 295, 296, 369, 375, 388, 416, 422, 461, 478, 515, 569, 633`.)*

2. **All 90 Prose/Caption Paragraphs with Raw ASCII Underscores (`_`):**
   - **Front Matter (LOT captions):** `p=135` (`N_pop`), `p=136` (`G_max`), `p=137` (`p_c`, `p_m`).
   - **Chapter 2:** `p=202` (`μ_N`, `σ_ij`, `R_target`), `p=207` (`f_var`, `R_target`), `p=221` (`l_i`, `u_i`), `p=224` (`z_i`), `p=227` (`z_i`), `p=233` (`l_i`, `u_i`), `p=262` (`w_SSPN`), `p=268` (`w_i`), `p=269` (`w_ASB`), `p=270` (`w_GO+`), `p=271` (`w_SSPN`), `p=272` (`L_i`, `L_ASB`, `L_TH`, `L_KWSP`, `L_SSPN`, `L_GO+`), `p=273` (`w_SSPN`), `p=280` (`f_m`, `w_A`, `w_B`), `p=288` (`n_p`, `S_p`, `F_k`), `p=291` (`d_i`, `≺_n`, `rank_i`, `rank_j`), `p=292` (`P_t`, `Q_t`, `R_t`, `P_{t+1}`), `p=295` (`w_ASB..w_GO+`, `w_i`), `p=296` (`p_c`), `p=299` (`β_i`, `η_c`), `p=301` (`p_m`, `N_var`), `p=303` (`u_i`, `l_i`, `δ_i`, `η_m`), `p=309` (`w_i`), `p=313` (`g_k`), `p=314` (`f_{1,penalised}`, `g_k`, `γ_k`), `p=333` (`w_i`).
   - **Chapter 3:** `p=360` (`Y_k`, `y_{t,k}`, `T_k`), `p=363` (`R_{GO+}`), `p=371` (`w_i`), `p=375` (`R_gross`, `R_ASB..R_GO+`), `p=378` (`R_tax`), `p=388` (`w_ASB..w_GO+`), `p=391–395` (`L_GO+`, `L_ASB`, `L_TH`, `L_KWSP`, `L_SSPN`), `p=409` (`w_i`), `p=413` (`G_k`), `p=416` (`w_ASB..w_GO+`), `p=418` (`ŵ_i`), `p=422` (`p_c`), `p=425` (`β_i`, `η_c`), `p=427` (`p_m`, `N_var`), `p=429` (`u_i`, `l_i`, `δ_i`, `η_m`), `p=433` (`G_max`), `p=442` (`w_L`, `w_R`), `p=450` (`L_SSPN`), `p=454` (`w_SSPN`, `w_GO+`), `p=458` (`w_ASB`, `w_GO+`, `w_SSPN`), `p=461` (`w_i^Equal`), `p=480` (`d_i`), `p=489` (`w_SSPN`). *(Note: `p=441` contains only `app/streamlit_app.py` and is excluded from the 90 math-underscore count.)*
   - **Chapter 4:** `p=517` (`L_GO+`), `p=528` (`R_tax`, `w_SSPN`, `L_SSPN`, `w_SSPN*`), `p=532` (`I_{C ≥ RM 25,000}`), `p=534` (`I_{C ≥ 25,000}`, `w_ASB`, `w_SSPN`, `w_GO+`), `p=540` (`η_c`, `η_m`), `p=544` (`N_pop`), `p=545` (`N_pop`), `p=546` (`N_pop`), `p=547` (`N_pop`, `d_i`), `p=548` (`N_pop`), `p=549` (`N_pop`), `p=550` (`G_max`), `p=551` (`G_max`), `p=552` (`G_max`), `p=556` (`w_SSPN*`), `p=557` (`G_max`), `p=558` (`G_max`, `N_pop`), `p=559` (`p_c`, `p_m`), `p=560` (`p_c`, `p_m`), `p=561` (`p_c`, `p_m`), `p=562` (`p_c`, `p_m`, `N_var`), `p=563` (`p_c`, `p_m`), `p=564` (`p_c`, `p_m`, `N_pop`, `G_max`), `p=567` (`N_pop`, `G_max`, `p_c`, `p_m`), `p=587` (`w_SSPN*`), `p=595` (`w_ASB`, `w_GO+`), `p=600` (`N_pop`, `G_max`, `p_c`, `p_m`), `p=608` (`w_L`, plus `app/streamlit_app.py`), `p=621` (`w_i`, `N_pop`, `G_max`, `p_c`, `p_m`).
   - **Chapter 5:** `p=634` (`I_{C ≥ RM 25,000}`), `p=636` (`w_i`), `p=637` (`N_pop`, `G_max`, `p_c`, `p_m`, `η_c`, `η_m`), `p=647` (`R_i`), `p=649` (`L_KWSP`).
   - **Inside Tables:** `Table 2` (`w_i`), `Table 5` (`N_var`, `N_pop`, `G_max`, `p_c`, `η_c`, `p_m`, `η_m`, `≺_n`, `w_i`), `Table 7` (`N_pop`, `G_max`), `Table 9` (`L_i`), `Table 12` (`N_pop`, `G_max`, `p_c`, `p_m`), `Table 13` (`N_pop`), `Table 14` (`G_max`), `Table 15` (`p_c`, `p_m`), `Table 20` (`w_L`), `Table 24` (`w_i`, `K_total`, `RM_SSPN`, `RM_GO+`, `RM_ASB`).
   - **Fix:** Replace all raw `_` and `_{...}`/`^...` in prose and table cells with proper Word Unicode subscripts/superscripts (`<w:vertAlign w:val="subscript"/>` / `"superscript"`) or inline OMML (`m:oMath`), except intentional code identifiers (`out["G"]`, `app/streamlit_app.py`).

### C.5 Broken / Split OMML Piecewise & Multi-Line Equations

| Paragraph(s) | Equation | Exact Defect in `.docx` XML | Concrete Word / OMML Fix |
| :--- | :--- | :--- | :--- |
| **`p=300` & `p=426`** | SBX spread factor `β_i` | Uses a literal `<m:r><m:t>{</m:t></m:r>` followed by both branches concatenated on one single line without an OMML `<m:eqArr>` cases matrix. | Rebuild as a single OMML `<m:d>` with `<m:begChr m:val="{"/>` `<m:endChr m:val=""/>` wrapping a 2-row `<m:eqArr>` (`(2u)^{1/(η_c+1)}, & if u ≤ 0.5` // `(1/(2(1-u)))^{1/(η_c+1)}, & if u > 0.5`). |
| **`p=304` & `p=430`** | Polynomial Mutation `δ_i` | Same literal `{` and flattened one-line concatenation of both branches. | Rebuild with `<m:d begChr="{" endChr="">` + 2-row `<m:eqArr>`. |
| **`p=381` & `p=382`** | Zakat `Z(w, C)` | **Split across 2 paragraphs**; `p=381` ends with unclosed `{0.025 · (w_ASB + w_SSPN + w_GO+)` and `p=382` holds `if C ≥ Nisab  0  if C < Nisab`. | Merge `p=381–382` into **one** centered OMML equation using `<m:d begChr="{" endChr="">` + 2-row `<m:eqArr>`. |
| **`p=384` & `p=385`** | Combined Objective `f₁(w)` | **Split across 2 paragraphs** (`p=384` ends after `/C`; `p=385` begins with `− 0.025 · ...`). | Merge into a single OMML `<m:oMathPara>` (or aligned 2-line `<m:eqArr>`) with right-aligned equation number. |
| **`p=466` & `p=467`** | AKPK Step 2 `C_SSPN` | **Broken mid-condition across paragraphs:** `p=466` has `{min(C₁, 8000) if τ > 0  0  if τ` and `p=467` continues `= 0 ,  C₂ = C₁ − C_SSPN`! | Merge into one clean OMML `<m:oMathPara>` with proper 2-row `{` cases array for `C_SSPN`, followed by `C₂ = C₁ − C_SSPN`. |
| **`p=469` & `p=470`** | AKPK Step 3 & 4 `C_ASB`, `C_TH` | **Broken mid-assignment across paragraphs:** `p=469` ends with `,  C_TH` and `p=470` starts with `= C₂ − C_ASB,  C_KWSP = 0`. | Merge or split cleanly at the comma so `C_TH = C₂ − C_ASB` is never broken across lines (`C_ASB = min(C₂, 300000)` on one line, `C_TH = C₂ − C_ASB, C_KWSP = 0` on the next). |
| **`p=204, 206, 226, 235, 362, 365, 412`** | Equation numbers `(2.1a)`–`(3.3)` | Equation numbers sit in separate centered paragraphs underneath the formula (`\t(2.1a)`), and most Ch 3 equations (`p=370, 374, 376, 379, 381, 384, 389, 400, 402, 404, 407, 417, 423–434, 479–483`) have no numbers at all. | Use a 1-row borderless 3-column layout table (or center + right-aligned tab stop at `8220` twips) so each numbered equation and its `(X.Y)` label sit on the same line, and number Ch 3 equations consistently. |

### C.6 Non-Times New Roman Fonts (`Gungsuh`, `Arial`, `Cardo`, `Caudex`, `Calibri`)

- **`Gungsuh` (Korean CJK font — 46 runs in `document.xml`):** Appears in `p=224, 227, 268, 269, 270, 271, 280, 291, 292, 295, 309, 313, 333, 360, 369, 380, 409, 413, 416, 442, 454, 458, 461, 518, 532, 534, 547, 595, 621, 634, 636`, plus **Tables 2, 5, 9, 11, 20, 24**.
- **`Arial` (51 runs in `document.xml`):** Embedded in specific runs/breaks across body & tables.
- **`Cardo` (8 runs):** `p=202, 259, 299, 303, 398, 425, 528, 637`.
- **`Caudex` (5 runs):** `p=272, 314, 410, 519`, plus **Table 5**.
- **`Calibri` / Theme fonts (`majorHAnsi`) in `word/styles.xml`:** `Heading4`, `Heading5`, `Heading6`, `Subtitle`, `Heading1Char–9Char`, `TitleChar`, `SubtitleChar`.
- **Fix:** Select All (`Ctrl+A`) in Word body + Tables → set font explicitly to **Times New Roman** (preserving `Cambria Math` strictly inside `m:oMath` math zones), and update `word/styles.xml` (`Normal`, `Heading1–6`, `Title`, `Subtitle`, `Caption`, `TableGrid`) to `Times New Roman`.

### C.7 Hardcoded Roman Footers & Missing Front-Matter Page Numbers

- **`word/footer1.xml`** (`Sect 2`, Supervisor Approval): Hardcoded literal text `'ii'` (no `PAGE` field, no TNR font/size).
- **`word/footer3.xml`** (`Sect 3`, Student Declaration): Hardcoded literal text `'iii'`.
- **`word/footer4.xml`** (`Sect 4`, Acknowledgement): Hardcoded literal text `'iv'`.
- **`word/footer5.xml`** (`Sect 5`, Abstract): Hardcoded literal text `'v'`.
- **`word/footer6.xml`** (`Sect 6`, TOC, LOF, LOT, List of Abbreviations): **Completely empty** (`''`) — missing `vi`, `vii`, `viii`, `ix` (etc.)!
- **Fix:** Unlink headers/footers if needed, configure `Sect 2`–`Sect 6` with `<w:pgNumType w:fmt="lowerRoman" w:start="2"/>` on `Sect 2` (continuing automatically through `Sect 6`), and insert a dynamic centered `PAGE` field formatted in **Times New Roman 12 pt** in `footer1/3/4/5/6.xml` (replacing literal strings). Keep `Sect 7` (`footer2.xml`) starting Arabic at `1`.

### C.8 Table Formatting & Internal Metric Consistency

- **`Table 4.9` (`Table 15`, `p=561`):** `CFR (%)` header includes `(%)`, while cells display `100.00` without `%` (unlike `Table 4.7`/`4.8` which display `100.00%`, and `Table 4.10` which displays `100.0`). Standardize to `100.00%` or `100.00`.
- **`Table 4.11`–`4.13` (`Tables 17–19`):** `Table 4.12` (`Table 18`) appends `%` to every cell under `Return (%)` (`4.216%`), whereas `Table 4.11` and `Table 4.13` omit `%` (`5.352`, `4.345`). Also `Table 4.11`–`4.13` round `Relief` and `Zakat` to whole Ringgit (`RM 470`, `RM 870`), whereas body prose (`p=535, 587, 595`) quotes 2 decimals (`RM 469.98`, `RM 870.41`, `RM 7,609.22`). Add a rounding note or use 2 decimals consistently.

### C.9 Reference List & In-Text Citation Verification vs. `REFERENCES/`

Every entry in `REFERENCES` (`p=659–690`) was checked against all body/table citations and the 21 PDFs in `C:\Users\Hafiy Imran\Desktop\CSP 650 FYP\REFERENCES\`:

| Ref `p=` | Thesis Reference Entry | Local PDF in `REFERENCES/` | Verification Finding & Required Fix |
| :--- | :--- | :--- | :--- |
| **`p=689`** | `Wahab, M. B. T. (2021). Fuzzy mixed integer goal programming models for Shariah-compliant equities portfolio selection (Doctoral dissertation). Universiti Teknologi MARA (UiTM).` | `MBT (2021).pdf` | **CRITICAL — WRONG AUTHOR:** Actual thesis author on `MBT (2021).pdf` is **Mazura Bt Mokhtar @ Mother** (UiTM PhD, Nov/Dec 2021), NOT `Wahab, M. B. T.`! Fix reference entry to `Mokhtar @ Mother, M.` (or `Mazura, B. M.`) and update all 5 in-text citations (`p=191, 240, 244, 326` + `Wahab, 2021`). |
| **`p=687`** | `Rasoulzadeh, M., Fallah, M., & Najafi, S. E. (2022)... https://doi.org/10.31181/dmame0318062022r` | `Rasoulzadeh et al (2022).pdf` | **CRITICAL — UNCITED + 3 ERRORS:** (1) **0 in-text citations** anywhere in thesis; (2) omits 2nd author **Seyyed Ahmad Edalatpanah** (4 authors total); (3) wrong title (omits *"the intuitionistic fuzzy"* and *"selection problem"*); (4) wrong DOI (`dmame0318062022r` vs actual **`https://doi.org/10.31181/dmame0324062022e`**). Either cite it in Ch 2 with corrected metadata or remove from References (`CSP650 Chapter 4` p. 15: *"Make sure you cite all the references that you have listed"*). |
| **`p=674`** | `Kamari, N. (2020). Tahap kesedaran dan pemahaman pembayar cukai berpendapatan penggajian terhadap pelepasan cukai individu di Lembah Klang (Master's thesis). Universiti Utara Malaysia.` | `Kamari (2020).pdf` | **CRITICAL — WRONG INITIAL & INVENTED MALAY TITLE:** Actual author is **Zura Zuwan Dolah Kamari** (`Kamari, Z. Z. D.`), and actual title (p. 2) is English: ***Awareness and attitude towards tax reliefs' understanding among salaried group taxpayers in Klang Valley*** (MSc International Accounting, UUM). Fix author initials and title. |
| **`p=671`** | `Fauzi, S. N. M., Ghazali, P. L., & Foziah, H. (2020). ... The Journal of Management Theory and Practice, 1(2), 26–31.` | `Fauzi & Ghazali (2020).pdf` | **WRONG ISSUE & PAGES:** Actual PDF states `http://dx.doi.org/10.37231/jmtp.2020.1.1.1` and prints footer page numbers **`19, 20, 21, 22`** (**Vol. 1, Issue 1, pp. 19–22** — not `1(2), 26–31`). Fix volume/issue/pages and add DOI. |
| **`p=688`** | `Razak, S. H. A. (2020). ... International Journal of Sociology and Social Policy, 40(3/4), 249–266. https://doi.org/10.1108/IJSSP-11-2018-0214` | `Razak (2019).pdf` | **DOI TYPO:** Author, title, journal, volume/issue, and pages (`249–266`) match (accepted 2019, published 2020), **but** thesis prints `https://doi.org/10.1108/IJSSP-11-2018-0214`, whereas the verified true DOI of Razak (2020) is **`https://doi.org/10.1108/IJSSP-11-2018-0208`** (matching PDF metadata `IJSSP-11-2018-0208_proof 249..266`). Fix DOI suffix `-0214` → `-0208`. |
| **`p=664`** | `Cao, X., & Li, S. (2023). ... 53(11), 6960–6971.` | `Cao & Li (2023).pdf` | **WRONG PAGE NUMBERS:** Actual PDF (`IEEE Trans. SMC: Systems, Vol. 53, No. 11, Nov 2023`) is **pp. 6943–6952** (10 pages), not `6960–6971`. Fix page range. |
| **`p=673`** | `Hidalgo-Marín, A. J., Nebro, A. J., & García-Nieto, J. (2025). ... Algorithms, 19(1), Article 20.` | `Hidalgo-marin et al (2025).pdf` | **YEAR MISMATCH:** Running header on p. 2–29 states **`Algorithms 2026, 19, 20`** (received Nov 2025, revised Dec 2025, published Jan 2026). Update `(2025)` → `(2026)` across ref and 5 in-text citations (`p=287, 478, 549, 653`, `Table 2.2`). |
| **`p=686`** | `Ramezani, D., & Abouei Ardakan, M. (2026). Fast-converging and extensive search strategies... Soft Computing, 1–28.` | `Ramezani et al (2026).pdf` | **TITLE / VENUE MISMATCH vs. LOCAL PDF:** Local PDF is arXiv preprint **`arXiv:2607.09566v1`** titled ***Large-Scale Portfolio Optimization Problem Under Cardinality Constraint With Enhanced Multi-Objective Evolutionary Algorithms***. Verify published Soft Computing DOI/title or cite the archived `arXiv:2607.09566` PDF directly. |
| **`p=676`** | `Laws of Malaysia. (2006). Lembaga Tabung Haji Act 1995 (Act 535).` | `akta_8ed948ab31.pdf` | **REPRINT YEAR MISMATCH:** Local PDF `akta_8ed948ab31.pdf` is the official AGC reprint *"As at 1 May 2014"* (not 2006). Verify which reprint year is intended (`2014` vs `2006`). |
| **`p=682`** | `Perbadanan Tabung Pendidikan Tinggi Nasional. (2024). Brochure Simpan SSPN Prime: Penjimatan cukai sehingga RM8,000...` | `BROCHURE-TRIFOLD-SIMPAN-SSPN-PRIME.pdf` | **DATE & TITLE MISMATCH:** Local brochure states **`Tarikh Kemaskini : 15 Oktober 2025`** (`2025`) and is titled ***Simpan SSPN Prime: Masa Depan Cerah Bermula Dengan Simpanan Hari Ini***. Update year/title to match brochure. |
| **`p=661`** | `Ali, A. H. A.-N., & Lalisan, A. K. (2023). ... Journal of Halal Service Research, 4(2), 22–43.` | `Ali & Lalisan (2023).pdf` | **WRONG PAGE RANGE:** Local PDF has 10 pages carrying printed bottom pagination `31–39` on pages 2–10 (i.e., **`pp. [30]–39`**), contradicting `22–43` (22 pages) at thesis `p=661`. Fix page range to `30–39` (and verify page 30 against journal issue). |
| **`p=675`** | `Khan, A. H., ... (2020). ... IEEE Access, 8, 57437–57450.` | `Khan et al (2020).pdf` | **VERIFIED (14 pp., DOI matches):** `57437–57450` (14 pages) matches PDF metadata (`10.1109/ACCESS.2020.2982195`). |
| **`p=660, 665, 668, 669, 672, 677, 681, 690`** | `Akbay et al. (2020)`, `Coello Coello (2022)`, `Deb et al. (2002)`, `DeMiguel et al. (2009)`, `Hasnat et al. (2024)`, `Li et al. (2023)`, `Muneem et al. (2025)`, `Wang et al. (2026)` | Corresponding PDFs in `REFERENCES/` | **VERIFIED** (except `p=690` below): Authors, titles, volumes, pages, and DOIs match primary PDFs (note `Hasnal et al (2024).pdf` has a filename typo; PDF text confirms `Hasnat`). **Fix `p=690` (`Wang et al., 2026`):** published in **`Mathematics, 14(2), Article 296`** (`Mathematics 2026, 14, 296` on p. 2 of PDF), **NOT** `Algorithms, 19(1), Article 35`; verify its `Mathematics` DOI. |
| **Not in `REFERENCES/`** | `Sulaiman & Hasan (2021).pdf` *(in folder, uncited)* | `Sulaiman & Hasan (2021).pdf` | Unused PDF in `REFERENCES/` (neither cited nor listed in thesis). |
| **Web / Classic Refs (`p=659, 662, 663, 666, 667, 670, 678, 679, 680, 683, 684, 685`)** | `AKPK (2024)`, `ASNB (2026)`, `Amin (2026)`, `Das & Dennis (1997)`, `Deb & Agrawal (1995)`, `EPF (2026)`, `Markowitz (1952)`, `Michaud (1989)`, `Ministry of Digital & DOSM (2025)`, `PTPTN (2026)`, `Principal (2026)`, `Principal & TNG (2026)` | Not downloaded in `REFERENCES/` | All 12 are cited in body text (`p=174–655`). Verify live URLs (`akpk.org.my`, `asnb.com.my`, `theedgemalaysia.com`, `kwsp.gov.my`, `data.gov.my`, `ptptn.gov.my`, `principal.com.my`) and `Wang et al. (2026)` DOI before final submission. |

> **Additional `p=690` Finding (`Wang et al., 2026`):** Page 2 running header of `wang et al (2026).pdf` explicitly reads **`Mathematics 2026, 14, 296`**, whereas `p=690` in the thesis erroneously copied `Algorithms, 19(1), Article 35` (`https://doi.org/10.3390/a19010035`) from `Hidalgo-Marín`! Fix `p=690` journal, volume, article number, and verify its `Mathematics` DOI.

---

## Summary Priority Checklist for Thesis Author

1. **High Priority (Examiner / Turnitin Compliance):**
   - Fix fabricated/mismatched references in `p=659–690`: `Wahab (2021)` → `Mokhtar @ Mother, M. (2021)`, `Rasoulzadeh et al. (2022)` (remove or cite & fix authors/title/DOI), `Kamari (2020)` (fix initials & English title), `Wang et al. (2026)` (`Mathematics, 14, 296`), `Razak (2020)` (DOI `-0214` → `-0208`), `Fauzi et al. (2020)` (`1(1), 19–22`), `Cao & Li (2023)` (`6943–6952`), `Ali & Lalisan (2023)` (`[30]–39`), `Hidalgo-Marín et al.` (`2026`), `Ramezani & Abouei Ardakan (2026)`, `PTPTN (2025)`.
   - Replace stale `"Sidebar"` descriptions in Sec 3.4.5, Sec 4.6.1 (`p=608`), and Table 4.14 (`p=601`) with the 3-page top-navigation UI (`Simple Planner`, `Instruments Guide`, `Technical Lab`), and insert real screenshots into `Tables 21–23` (Figs 4.7–4.9).
   - Regenerate `Figure_4_1.png` (`generate_ch4_figures.py` `L63–67`) using true primary annual yields from `DATASET/asset data.xlsx` and re-embed at `p=507–508`.
   - Fix `"Modeling"` → `"Modelling"` (`p=112, 540, 555` + `Figure_4_3.png`) and `"rebate"` → `"tax relief"` (`p=528, 530, 595` + `Experiment_Design_Flow_QuantAI.drawio` `S1c` + `Figure_4_2.png`).
2. **Medium Priority (UiTM Formatting & Math Typesetting):**
   - Remove `Heading2`/`Heading3` styles from the 22 blank spacer paragraphs and generate an automated **Table of Contents** (`p=097–102`).
   - Populate page numbers and fix spacing/prefixes in **List of Figures** (`p=106–119`) and **List of Tables** (`p=122–145`).
   - Replace hardcoded Roman footers (`ii–v`) and empty `footer6.xml` with dynamic Roman `PAGE` fields in TNR 12 pt.
   - Strip all `Gungsuh`, `Arial`, `Cardo`, `Caudex`, `Calibri` fonts in favour of **Times New Roman** (and `Cambria Math` inside OMML only).
   - Fix split/broken OMML equations (`p=300, 304, 381–382, 384–385, 426, 430, 466–467, 469–470`), delete duplicate Figure 2.1 caption (`p=210`), and convert all 90 prose/caption paragraphs with raw `_` and LaTeX `_{...}` to proper Word subscripts/superscripts.
3. **Low Priority (Polish):**
   - Standardize `Table 4.9`, `Table 4.11–4.13`, `Table 4.14` (`RM 98.18` GO+ for Encik Razak), `Table 3.3` (add Zakat), `p=656` (`5.6\tConcluding Remarks`), `p=060/068/089` supervisor name, and `p=000–050` cover/title font sizes (`14 pt` bold).
