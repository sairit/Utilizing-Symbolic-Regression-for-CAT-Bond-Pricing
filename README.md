# Catastrophe Bond Pricing via Leak-Free Target Encoding and Symbolic Regression

**Author:** Sai Yadavalli (yada@unc.edu)

**Adivsors:** Dr. Harrison Zeff, Dr. Yash Amonkar

**Affiliation:** UNC Institute for Risk Management and Insurance Innovation

---

## Overview

Catastrophe (CAT) bonds transfer extreme natural-disaster tail risk from insurers, reinsurers, and public risk pools directly to capital-market investors through fully collateralized Special Purpose Vehicles (SPVs). Despite rapid primary-market growth driven by climate risk and rising coastal exposures, CAT bond pricing remains bespoke and opaque, and secondary trading suffers from wide bid–ask spreads and infrequent reference marks.

This repository develops an auditable, leak-free empirical pipeline to discover **closed-form primary-market CAT bond pricing equations**. Combining **expanding-window empirical Bayes target encoding** (anchored to a rolling 365-day market prior) with **evolutionary symbolic regression (`PySR`)**, the pipeline searches over mathematical expression trees to model primary coupon spreads across **591 property-catastrophe tranches** issued between **May 2015 and May 2026**.

### Headline Findings

1. **Multiplicative structure beats additive linear models:** Once symbolic regression allows sponsor pricing history (`Cedent_Encoded`, denoted $\text{CE}$) to scale the marginal slope on `Expected_Loss` ($\text{EL}$) rather than shifting the intercept, out-of-sample accuracy surpasses matched-feature Ordinary Least Squares (OLS).

2. **Best generalizing formula (`Eq 9`, complexity 9):**

$$
\widehat{y} = \left(\frac{\text{EL}}{\text{CR} + 1.0023}\right)\text{CE} + 0.033386
$$

where $\widehat{y}$ is predicted `Coupon_Rate`, $\text{EL}$ is `Expected_Loss`, $\text{CE}$ is `Cedent_Encoded`, and $\text{CR}$ is `Cedent_Relative`. On the chronological 2025–2026 holdout cohort (119 tranches, during which market multiples softened from `4.04x` to `3.16x`), `Eq 9` achieves $R^2 = 0.6985$ and **RMSE = 266.5 bp**, outperforming 3-feature OLS ($R^2 = 0.6818$, RMSE = 273.8 bp) while higher-complexity trees (`Eq 10`, `Eq 12`) overfit.

3. **Exact harmonic-mean interpretation:** Because `Cedent_Relative = Cedent_Encoded / Market_Prior` ($\text{CR} = \text{CE} / \text{MP}$), the effective slope $m$ on `Expected_Loss` simplifies algebraically to:

$$
m = \frac{\text{CE} \cdot \text{MP}}{\text{CE} + 1.0023 \, \text{MP}} \approx \frac{1}{2} \, \text{HM}(\text{CE}, \text{MP})
$$

Without `Market_Prior` ($\text{MP}$) passed directly as an input, `PySR` reconstructed it from the ratio of `Cedent_Encoded` and `Cedent_Relative`, blending each sponsor's long-run historical multiple ($\text{CE}$) with the trailing 365-day market multiple ($\text{MP}$) via half their harmonic mean above a `334 bp` base spread floor.

---

## Repository Structure

```text
CATBonds/
├── README.md                           # Project documentation and data dictionary
├── LICENSE                             # BSD 3-Clause License
├── requirements.txt                    # Python package dependencies
├── .gitignore                          # Excludes local data/, outputs/, .venv/, and caches
├── catbond_core.py                     # Leak-free encoding, diagnostics, Lane (2000) benchmark & CV utilities
├── data_v4.ipynb                       # Stage 1: Cleaning, feature engineering & causal target encoding
├── pricing.ipynb                       # Stage 2: PySR evolutionary search over training data
├── testing.ipynb                       # Stage 3: Out-of-sample evaluation vs. matched-feature OLS baselines
├── formula9_analysis.ipynb             # Stage 4: Mathematical, elasticity & residual audit of Formula 9
├── data/                               # Local only (git-ignored)
│   ├── CAT_BOND_MAIN_06182026.csv      # Raw primary-market tranche records (806 rows, 16 columns)
│   └── CAT_Bond_Main_Encoded_v4.csv    # Processed leak-free modeling dataset (591 rows, 46 columns)
└── outputs/                            # Local only (git-ignored): PySR hall-of-fame checkpoints & logs
```

### Pipeline Execution Order
1. **[`data_v4.ipynb`](./data_v4.ipynb)** — Ingests `data/CAT_BOND_MAIN_06182026.csv`, normalizes sponsor and peril text, removes non-property deals and tail/negative-spread anomalies, builds literature covariates and strictly causal target encodings via [`catbond_core.py`](./catbond_core.py), and exports `data/CAT_Bond_Main_Encoded_v4.csv`.
2. **[`pricing.ipynb`](./pricing.ipynb)** — Splits `data/CAT_Bond_Main_Encoded_v4.csv` chronologically (80% train / 20% test) and runs `PySRRegressor` on the 472 training tranches to evolve the Pareto frontier of candidate pricing formulas.
3. **[`testing.ipynb`](./testing.ipynb)** — Evaluates every Pareto-frontier equation (`Eq 1`–`Eq 12`) out of sample on the 119 test tranches against matched-feature OLS models trained on the exact same predictors.
4. **[`formula9_analysis.ipynb`](./formula9_analysis.ipynb)** — Audits the winning `Eq 9` specification: proves the `CR = CE / MP` harmonic-mean identity, contrasts naive partial slices against fixed-market economic slices, tests `C = 1` vs. `1.0023`, and examines residuals across predicted levels and issuance dates.

---

## Methodology

### 1. Sample Construction and Filtering ([`data_v4.ipynb`](./data_v4.ipynb))

Every time-dependent transformation requires complete loss/pricing inputs and strict chronological ordering (`Issuance_Date` from `2015-05-01` to `2026-05-01`). Note that in primary-market deal records, `Coupon_Rate` denotes the **risk spread** above money-market collateral yield (`Multiple = Coupon_Rate / Expected_Loss`, `Risk_Premium = Coupon_Rate - Expected_Loss`).

| Pipeline Step | Rows Remaining | Rows Dropped | Rationale |
|---|---:|---:|---|
| Raw deal sheet (`CAT_BOND_MAIN_06182026.csv`) | 806 | — | Initial tranche records |
| Core completeness filter | 614 | 192 | Missing `Attachment_Probability` (190), `Expected_Loss` (12), or `Multiple` (2) |
| Property-catastrophe filter (`DROP_NON_CAT = True`) | 606 | 8 | Removes `MEDICAL_BIOLOGICAL` health/mortality tranches (e.g., 1 bp EL Aetna deals at 160–175x multiples) |
| Tail & positive risk-premium filter | 592 | 14 | Trims outside 1st–99th `Multiple` percentiles (`[1.245x, 17.285x]`) and drops `Coupon_Rate < Expected_Loss` |
| Burn-in removal (final v4 CSV) | 591 | 1 | Earliest date (`2015-04-01`) has no strictly prior deals to form a market prior |

### 2. Text Normalization and Literature Covariates
- **Sponsor (`Cedent_Cleaned`):** Strips legal suffixes (`LTD.`, `SE`), fixes spelling variants, and standardizes joint-sponsor delimiters (`/` and `AND` $\rightarrow$ `,`), consolidating raw entries into **160 unique sponsors**.
- **Perils (`Risk_Cleaned`):** Maps free-text risk descriptions via whole-word regexes into 10 canonical peril tags (`EARTHQUAKE`, `NAMED_STORM`, `THUNDERSTORM`, `WILDFIRE`, `WINTER_STORM`, `VOLCANIC_ERUPTION`, `METEORITE`, `FLOOD`, `WIND`, `MEDICAL_BIOLOGICAL`, plus `OTHER`).
- **Lane (2000) Risk Decomposition (`PFL`, `CEL`):** Decomposes `Expected_Loss` ($`\text{EL}`$) into attachment frequency ($`\text{PFL} = \text{Attachment Probability}`$) and conditional loss severity ($`\text{CEL} = \min(\text{EL} / \text{PFL}, 1)`$), so $`\text{EL} = \text{PFL} \times \text{CEL}`$. Replacing `(EL, PFL)` ($`r = 0.953`$, $`\text{VIF} \approx 11`$) with `(PFL, CEL)` reduces pairwise correlation to $`r = -0.208`$ without losing information.
- **Structural & Seasonal Controls:** Multi-peril count `N_Perils` and `Is_Multi_Peril` (Gürtler et al., 2016), peak windstorm indicator `Is_Peak_Peril` (`82.5%` of tranches; Lane & Mahul, 2008; Braun, 2016), liquidity proxy `log_Tranche_Size` (Dieckmann, 2010), June–November `Hurricane_Season` (`23.1%` of issuance), and circular month terms `Month_Sin`, `Month_Cos` (Herrmann & Hibbeln, 2021).

### 3. Leak-Free Empirical Bayes Target Encoding
One-hot encoding 160 sponsors across ~600 deals causes severe sparsity, overfits single-deal issuers, and cannot score first-time test sponsors; `PySR` also requires continuous features. Each sponsor (`Cedent_Cleaned`) and peril (`Risk_Cleaned`) is encoded using **strictly prior issuances** ($t_j < t_i$) so same-day tranches never leak into one another:

1. **Rolling Market Regime (`Market_Prior`, denoted $\text{MP}$):** Mean `Multiple_W` over tranches issued in $[d - 365\text{ days}, d)$, requiring at least `PRIOR_MIN_OBS = 20` deals (falling back to an all-prior expanding mean at the start of the sample). Anchoring shrinkage to a 1-year trailing window rather than a static sample mean prevents cold-start deals in a hard market (e.g., 2023) from being pulled toward soft-market averages (e.g., 2017).

2. **Empirical Bayes Shrinkage (`Cedent_Encoded`, `Risk_Encoded`):**

$$
\text{Encoded}_k = \frac{n_k \mu_k + w \cdot \text{MP}}{n_k + w}, \qquad \text{OwnWeight}_k = \frac{n_k}{n_k + w}, \qquad w = 2.3
$$

Multi-sponsor and multi-peril tranches split on commas and average across components.

3. **Variance-Components Validation of $w = 2.3$:** A one-way random-effects ANOVA on `Multiple_W` across repeat sponsors ($\ge 3$ deals) yields an Intraclass Correlation of $\text{ICC} = 0.302$ ($F = 4.06$, $\sigma_{\text{between}} = 1.264$, $\sigma_{\text{within}} = 1.921$). The theoretical empirical Bayes prior weight is $w^* = (1 - \text{ICC}) / \text{ICC} = 2.31$, confirming `ENCODING_WEIGHT = 2.3`.

4. **Cold-Start Diagnostics:** **34.0% (201 / 592)** of pre-burn-in tranches come from first-time sponsors ($n_k = 0$), for which `Cedent_Encoded = Market_Prior` and `Cedent_Relative = 1.0`. The remaining **66.0% (391 tranches)** come from repeat sponsors (mean `Cedent_Own_Weight = 0.604`, median within-sponsor EL CV = `0.463`).

---

## Data Dictionary (`data/CAT_Bond_Main_Encoded_v4.csv`)

Final dimensions: **591 rows by 46 columns** (`2015-05-01` to `2026-05-01`). All core modeling features have **0 missing values**.

### A. Standardized Deal & Pricing Columns (1–18)
| Column | Type | Missing | Description |
|---|---|---:|---|
| `Issuance_Date` | `str` (`YYYY-MM-DD`) | 0 | Primary-market issuance date (chronological sort key) |
| `Maturity_Date` | `str` | 440 | Scheduled maturity date when disclosed |
| `Bond_Name` | `str` | 0 | SPV / series name (e.g., *Residential Reinsurance 2015 Ltd. (Series 2015-1)*) |
| `Cedent` | `str` | 0 | Raw sponsor / ceding insurer name |
| `Type_Of_Risk` | `str` | 0 | Raw peril and geographic coverage text |
| `Tranche_Name` | `str` | 8 | Class or layer identifier (`A`, `B`, `10`, etc.) |
| `Tranche_Size_M` | `float64` | 0 | Tranche principal in millions USD |
| `Attachment_Point_M` | `str` | 160 | Layer attachment point in millions USD when disclosed |
| `Exhaustion_Point_M` | `float64` | 204 | Layer exhaustion cap in millions USD when disclosed |
| `Attachment_Probability` | `float64` | 0 | Annual probability of first dollar loss (decimal, e.g., `0.026` = 2.60%) |
| `Expected_Loss` | `float64` | 0 | Annualized modeled expected loss as a fraction of principal (`[0.0024, 0.1575]`) |
| `Coupon_Rate` | `float64` | 0 | **Target variable:** primary risk spread as a fraction of principal (`[0.0200, 0.3510]`) |
| `Multiple` | `float64` | 0 | `Coupon_Rate / Expected_Loss` (`[1.245, 17.285]` after trimming) |
| `CUSIP` | `str` | 48 | Security identifier when available |
| `Trigger_Type` | `float64` | 400 | Encoded trigger indicator when available |
| `Notes` | `str` | 529 | Manual deal-entry notes |
| `Cedent_Cleaned` | `str` | 0 | Uppercase alias-normalized sponsor string (comma-delimited for co-sponsors) |
| `Risk_Cleaned` | `str` | 0 | Standardized comma-delimited peril category tags |

### B. Risk Decomposition, Structural & Seasonal Columns (19–30)
| Column | Type | Missing | Description |
|---|---|---:|---|
| `PFL` | `float64` | 0 | Probability of First Loss (`= Attachment_Probability`) |
| `CEL` | `float64` | 0 | Conditional Expected Loss (`= clip(Expected_Loss / PFL, upper=1.0)`) |
| `N_Perils` | `int64` | 0 | Number of standardized perils in `Risk_Cleaned` (`1` to `8`) |
| `Is_Multi_Peril` | `int64` | 0 | `1` if `N_Perils > 1`, else `0` |
| `Is_Peak_Peril` | `int64` | 0 | `1` if `Risk_Cleaned` contains `NAMED_STORM`, else `0` |
| `log_Tranche_Size` | `float64` | 0 | `ln(max(Tranche_Size_M, 1))` |
| `Issue_Month` | `int64` | 0 | Calendar month of issuance (`1`–`12`) |
| `Hurricane_Season` | `int64` | 0 | `1` if issued June–November (`Issue_Month` in `{6..11}`), else `0` |
| `Month_Sin`, `Month_Cos` | `float64` | 0 | Cyclical month transforms $\sin(2\pi m/12)$, $\cos(2\pi m/12)$ |
| `Risk_Premium` | `float64` | 0 | `Coupon_Rate - Expected_Loss` (`>= 0` for all retained rows) |
| `Multiple_W` | `float64` | 0 | Post-trim `Multiple` column consumed by `catbond_core` encoders |

### C. Market Regime & Target-Encoding Columns (31–46)
| Column | Type | Leakage Safe? | Description |
|---|---|:---:|---|
| `Market_Prior` | `float64` | Yes | Trailing 365-day mean `Multiple_W` strictly before `Issuance_Date` |
| `Prior_N` | `int64` | Yes | Count of prior tranches inside the trailing 365-day window |
| `Cedent_Encoded_expanding` | `float64` | Yes | Sponsor target encoding using strictly earlier dates ($t < d$) |
| `Cedent_OwnWeight_expanding` | `float64` | Yes | $n_k / (n_k + 2.3)$ under `expanding` scope |
| `Cedent_Encoded_leave_one_out` | `float64` | **No** | Leave-one-out sponsor encoding (uses future deals; **descriptive diagnostics only**) |
| `Cedent_OwnWeight_leave_one_out`| `float64` | **No** | $n_k / (n_k + 2.3)$ under `leave_one_out` scope |
| `Cedent_Encoded_full` | `float64` | **No** | Full-sample sponsor encoding (uses self + future; **descriptive diagnostics only**) |
| `Cedent_OwnWeight_full` | `float64` | **No** | $n_k / (n_k + 2.3)$ under `full` scope |
| `Cedent_Encoded` | `float64` | Yes | Active sponsor encoding (`= Cedent_Encoded_expanding`) |
| `Cedent_Own_Weight` | `float64` | Yes | Active sponsor own-weight (`= Cedent_OwnWeight_expanding`) |
| `Risk_Encoded` | `float64` | Yes | Expanding-window peril target encoding ($t < d$, $w = 2.3$) |
| `Risk_Own_Weight` | `float64` | Yes | Expanding-window peril own-weight |
| `Cedent_Relative` | `float64` | Yes | `Cedent_Encoded / Market_Prior` (`1.0` for cold-start sponsors) |
| `Risk_Relative` | `float64` | Yes | `Risk_Encoded / Market_Prior` |
| `Saturation_Index` | `float64` | Yes | Cumulative strictly-prior dollar issuance share of the bond's peril(s) |
| `Is_Repeat_Sponsor` | `int64` | Yes | `1` if sponsor has prior history (`Cedent_Relative != 1.0`), else `0` |

> **Leakage Warning:** Never include `Multiple`, `Multiple_W`, `Risk_Premium`, `Cedent_Encoded_leave_one_out`, or `Cedent_Encoded_full` as predictive features when modeling `Coupon_Rate`.

---

## Symbolic Regression & Out-of-Sample Benchmark Results

### Train / Test Split & Search Configuration
- **Training set (`[:472]`):** `2015-05-01` to `2025-06-23` — mean `Coupon_Rate` = `8.06%`, mean `Expected_Loss` = `2.63%`, mean `Multiple` = `4.04x`.
- **Test set (`[472:]`):** `2025-06-23` to `2026-05-01` (119 tranches) — mean `Coupon_Rate` = `7.29%`, mean `Expected_Loss` = `2.87%`, mean `Multiple` = `3.16x`.
- **`PySRRegressor` settings ([`pricing.ipynb`](./pricing.ipynb)):** `niterations=1000`, `maxsize=13`, binary operators `["+", "-", "*", "/"]`, unary operator `["log"]` with `nested_constraints={"log": {"log": 0}}`, squared-error loss, `deterministic=True`, `parallelism="serial"`, `random_state=42`.

### Head-to-Head Test-Set Performance ([`testing.ipynb`](./testing.ipynb))
Each symbolic formula is compared on the 119-tranche holdout set against an OLS linear regression trained on the **exact same feature subset**:

| Complexity | Discovered Symbolic Formula ($\widehat{y}$ = predicted `Coupon_Rate`) | Features Used | Symbolic RMSE | OLS RMSE | Symbolic MAE | OLS MAE | Symbolic $R^2$ | OLS $R^2$ |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **1** | $0.08063$ | None | 0.0492 | 0.0492 | 0.0348 | 0.0348 | -0.0254 | -0.0254 |
| **3** | $\text{EL} + 0.054354$ | `EL` | 0.0333 | 0.0296 | 0.0253 | 0.0239 | 0.5280 | 0.6285 |
| **5** | $\text{EL} + 0.013657 \cdot \text{CE}$ | `EL, CE` | 0.0339 | 0.0281 | 0.0256 | 0.0236 | 0.5136 | 0.6653 |
| **6** | $\ln(\text{CE}) \cdot \text{EL} + 0.049286$ | `EL, CE` | 0.0289 | 0.0281 | 0.0250 | 0.0236 | 0.6451 | 0.6653 |
| **7** | $(\text{CE} \cdot \text{EL}) / 1.9792 + 0.034374$ | `EL, CE` | 0.0276 | 0.0281 | 0.0239 | 0.0236 | **0.6772** | 0.6653 |
| **8** | $\ln(1.6321 \cdot \text{CE}) \cdot (\text{EL} + 0.020701)$ | `EL, CE` | 0.0276 | 0.0281 | 0.0243 | 0.0236 | **0.6777** | 0.6653 |
| **9** | $(\text{EL} \cdot \text{CE}) / (\text{CR} + 1.0023) + 0.033386$ | `EL, CE, CR` | **0.0267** | 0.0274 | 0.0231 | **0.0218** | **0.6985** | 0.6818 |
| **10** | $(\text{EL} + 0.016734) \cdot \ln((\text{CE} - \text{CR}) / 0.3718)$ | `EL, CE, CR` | 0.0283 | 0.0274 | 0.0247 | 0.0218 | 0.6598 | 0.6818 |
| **12** | $(\text{EL} + 0.019673) \cdot \ln((\text{CE} - 0.43491) / (0.55423 \cdot \text{CR}))$ | `EL, CE, CR` | 0.0285 | 0.0274 | 0.0239 | 0.0218 | 0.6542 | 0.6818 |

---

## Structural & Residual Audit of Formula 9 ([`formula9_analysis.ipynb`](./formula9_analysis.ipynb))

1. **Concave Sponsor Scaling Under Fixed Market Regimes:** Holding `Market_Prior` ($\text{MP}$) fixed so $\text{CR} = \text{CE} / \text{MP}$ co-moves, `Eq 9` is strictly increasing and concave in `Cedent_Encoded` ($\partial g / \partial \text{CE} > 0$, $\partial^2 g / \partial \text{CE}^2 < 0$). A 3x increase in `CE` (`2.5 -> 7.5` at `MP = 3.99`) increases the risk load by **1.70x** (`m: 1.53 -> 2.60`), preventing extreme historical multiples from extrapolating linearly.
2. **Symmetric Elasticity Split:** By Euler's theorem for degree-1 homogeneous functions in $(\text{CE}, \text{MP})$, the variable coupon share at the sample mean (`61.1%` variable risk load vs. `38.9%` fixed floor) divides evenly between sponsor history ($\varepsilon_{\text{CE} \mid \text{MP}} = +0.311$) and current market regime ($\varepsilon_{\text{MP} \mid \text{CE}} = +0.301$).
3. **`C = 1` Equivalence & Unreachable Pole:** Because $\text{CE} > 0$ and $\text{MP} > 0$, $\text{CR} \in [0.472, 2.340] > 0$, keeping the singularity at $\text{CR} = -1.0023$ strictly outside the domain. Replacing `1.0023` with exact `1` (exact half harmonic mean) leaves RMSE unchanged at `0.0267` across Train, Test, and Full splits.
4. **Bimodal Effective Multipliers:** Across all 591 deals, $m = \text{CE}/(\text{CR} + 1.0023) \in [1.09, 3.13]$ splits into two modes around `1.45`: the **2015–2021 soft market** (`n = 167`, mean `m = 1.28`) and the **2022–2026 post-Hurricane Ian hard/moderating market** (`n = 424`, mean `m = 2.19`).
5. **Known Empirical Limitations:**
   - *Hard spread floor:* `B = 334 bp` sets a minimum prediction of `3.65%`, overpredicting all **67 soft-market tranches** that cleared below `3.65%`.
   - *Tail heteroskedasticity:* Residual variance widens with predicted coupon, and extreme tail tranches (`Actual > 20%`) are underpredicted.
   - *Cycle turn lag:* Backward-looking encodings produce positive average residuals (`+86` to `+136 bp`) during rapid hardening (2021–2023) and mild negative residuals (`-86` to `-106 bp`) during the 2025–2026 softening.

---

## Core Module Reference ([`catbond_core.py`](./catbond_core.py))

| Function | Purpose |
|---|---|
| `standardise_columns(df)` | Maps inconsistent raw CSV column headers onto canonical `snake_case` names |
| `winsorise(s, lower, upper)` | Clips heavy-tailed series at empirical quantiles |
| `expanding_target_encode(...)` | Strictly causal ($t < d$) empirical Bayes target encoding toward an expanding global mean |
| `rolling_market_prior(...)` | Trailing-window market prior ($[d - \text{window}, d)$) with minimum-observation expanding fallback |
| `hybrid_target_encode(...)` | Empirical Bayes target encoding shrunk toward `rolling_market_prior` (`expanding`, `leave_one_out`, or `full`) |
| `expanding_saturation_index(...)` | Cumulative strictly-prior primary-market dollar share by peril |
| `sponsor_effect_icc(...)` | One-way random-effects ANOVA and Intraclass Correlation (ICC) across sponsors |
| `within_cedent_el_spread(...)` | Median within-sponsor coefficient of variation in `Expected_Loss` |
| `fit_lane_model(...)` / `predict_lane(...)` | Lane (2000) log-linear benchmark ($\text{EER} = \gamma \cdot \text{PFL}^\alpha \cdot \text{CEL}^\beta$) with Duan (1983) smearing correction |
| `score(y_true, y_pred)` | Computes valid-sample `n`, `RMSE_bp`, `MAE_bp`, and `R2` |
| `bootstrap_linear_ci(...)` | Nonparametric bootstrap confidence intervals for refitted OLS slope and intercept |
| `paired_bootstrap_r2(...)` | Paired test-set bootstrap confidence interval for $\Delta R^2 = R^2_A - R^2_B$ |
| `three_way_split(...)` | Chronological train / validation / test partition |
| `rolling_origin_folds(...)` / `select_by_pooled_cv(...)` | Expanding walk-forward folds and pooled out-of-fold complexity selection with Breiman's 1-SE rule |

---

## Environment Setup & Reproducibility

### Prerequisites
- **Python 3.12+**
- **Julia** (automatically installed and managed by `juliapkg` / `pysr` on first run of [`pricing.ipynb`](./pricing.ipynb))

### Installation
Install all required packages from [`requirements.txt`](./requirements.txt):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **macOS / SSL Note for `PySR`:** Before importing `pysr` in a fresh Python session, set certificate paths so Julia package downloads succeed (handled automatically in [`pricing.ipynb`](./pricing.ipynb)):
> ```python
> import os, certifi
> os.environ["SSL_CERT_FILE"] = certifi.where()
> os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
> os.environ["PYTHON_JULIACALL_AUTOLOAD_IPYTHON_EXTENSION"] = "no"
> ```

### Reproducing the Full Study
Place the raw dataset at `data/CAT_BOND_MAIN_06182026.csv` (kept local and excluded via [`.gitignore`](./.gitignore)), then run:
1. **[`data_v4.ipynb`](./data_v4.ipynb)** to generate `data/CAT_Bond_Main_Encoded_v4.csv` (`591 rows x 46 columns`).
2. *(Optional — ~2–3 min multithreaded, ~12 min serial)* **[`pricing.ipynb`](./pricing.ipynb)** to run the 1,000-iteration `PySR` search.
3. **[`testing.ipynb`](./testing.ipynb)** to reproduce all out-of-sample scatter plots, matched-OLS benchmarks, and complexity curves.
4. **[`formula9_analysis.ipynb`](./formula9_analysis.ipynb)** to reproduce all analytical derivative checks, harmonic-mean tests, and residual diagnostics.

---

## References

- **Artemis. (2026).** Catastrophe Bond & ILS Deal Directory.
- **Braun, A. (2016).** Pricing in the primary market for catastrophe bonds: New empirical evidence. *Journal of Risk and Insurance*, 83(4), 811–847.
- **Cranmer, M. (2023).** Interpretable Machine Learning for Science with PySR and SymbolicRegression.jl. *arXiv preprint* arXiv:2305.01582.
- **Dieckmann, S. (2010).** By force of nature: Explaining the yield spread on catastrophe bonds. Working Paper, Wharton School, University of Pennsylvania.
- **Duan, N. (1983).** Smearing estimate: A nonparametric retransformation method. *Journal of the American Statistical Association*, 78(383), 605–610.
- **Götze, T., & Gürtler, M. (2020).** Hard markets, hard times: On the inefficiency of the CAT bond market. *Journal of Corporate Finance*, 62, 101553.
- **Gürtler, M., Hibbeln, M., & Winkelvos, C. (2016).** The impact of the financial crisis and natural catastrophes on CAT bonds. *Journal of Risk and Insurance*, 83(3), 579–612.
- **Herrmann, M., & Hibbeln, M. (2021).** Seasonality in catastrophe bond spreads. *Journal of Risk and Insurance*, 88(3), 785–818.
- **Lane, M. N. (2000).** Pricing risk transfer transactions. *ASTIN Bulletin*, 30(2), 259–293.
- **Lane, M., & Mahul, O. (2008).** Catastrophe risk pricing: An empirical analysis. World Bank Policy Research Working Paper No. 4765.
- **NOAA National Centers for Environmental Information (NCEI). (2026).** U.S. Billion-Dollar Weather and Climate Disasters.
