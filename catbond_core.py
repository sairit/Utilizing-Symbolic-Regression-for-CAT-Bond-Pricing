"""Core functions for the leak-free CAT bond pricing pipeline.

These are the functions that go into data_v2.ipynb / testing_v2.ipynb.
Kept here so they can be unit-tested before being embedded in notebooks.
"""
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# 1. Column standardisation
# ----------------------------------------------------------------------
CANONICAL = {
    "issuance date": "Issuance_Date",
    "maturity date": "Maturity_Date",
    "cat bond name": "Bond_Name",
    "cedent": "Cedent",
    "type of risk": "Type_Of_Risk",
    "tranche name": "Tranche_Name",
    "size of tranche (million)": "Tranche_Size_M",
    "attachment point (million)": "Attachment_Point_M",
    "exhaustion point (million)": "Exhaustion_Point_M",
    "attachment probability": "Attachment_Probability",
    "expected loss": "Expected_Loss",
    "coupon rate": "Coupon_Rate",
    "multiple": "Multiple",
    "cusip": "CUSIP",
}


def standardise_columns(df):
    """Map every known column spelling onto one canonical name.

    The v1 pipeline read 'Expected Loss' in data.ipynb and 'Expected_Loss' in
    pricing.ipynb, which only worked because the CSV was hand-edited between
    steps. That silently breaks reproducibility. Fix it once, here.
    """
    out = df.copy()
    rename = {}
    for c in out.columns:
        key = c.strip().lower()
        if key in CANONICAL:
            rename[c] = CANONICAL[key]
        elif key.startswith("trigger type"):
            rename[c] = "Trigger_Type"
    out = out.rename(columns=rename)
    return out


# ----------------------------------------------------------------------
# 2. Winsorisation
# ----------------------------------------------------------------------
def winsorise(s, lower=0.01, upper=0.99):
    """Clip a heavy-tailed series at empirical quantiles.

    Multiple has median 3.09 and max 175 in the v1 data. A single 175x
    observation moves a group mean far more than it should, even with w=10
    smoothing. Clip before aggregating.
    """
    lo, hi = s.quantile(lower), s.quantile(upper)
    return s.clip(lo, hi)


# ----------------------------------------------------------------------
# 3. Expanding-window target encoding  (the main fix)
# ----------------------------------------------------------------------
def expanding_target_encode(
    df,
    key_col,
    target_col,
    date_col="Issuance_Date",
    w=10,
    sep=",",
    agg="mean",
):
    """Smoothed target encoding using ONLY bonds issued strictly earlier.

    For bond i issued on date d:

        score_k = (n_k * mu_k + w * mu_global) / (n_k + w)

    where n_k, mu_k and mu_global are computed over bonds with date < d only.
    Rows sharing an issuance date cannot see each other. A row whose keys have
    no prior history falls back to the running market prior; a row issued
    before any history exists at all returns NaN (drop these as burn-in).

    Multi-value keys ("USAA, SWISS RE") are split on `sep` and averaged.

    Returns
    -------
    encoded  : float Series aligned to df.index
    coverage : float Series, fraction of a row's keys that had prior history.
               Use it to check the encoding is doing real work rather than
               returning the market prior over and over.
    """
    if agg not in ("mean", "median"):
        raise ValueError("agg must be 'mean' or 'median'")

    work = df[[date_col, key_col, target_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col])

    history = {}          # key -> list of prior target values
    global_hist = []      # all prior target values

    encoded = pd.Series(np.nan, index=df.index, dtype=float)
    coverage = pd.Series(np.nan, index=df.index, dtype=float)

    reduce_fn = np.mean if agg == "mean" else np.median

    for _, block in work.sort_values(date_col).groupby(date_col, sort=True):
        # --- (a) score this date's bonds off strictly-earlier state ---
        g_mu = reduce_fn(global_hist) if global_hist else np.nan

        for idx, row in block.iterrows():
            keys = [k.strip() for k in str(row[key_col]).split(sep) if k.strip()]
            if not keys or np.isnan(g_mu):
                continue

            scores, seen = [], 0
            for k in keys:
                prior = history.get(k, [])
                n = len(prior)
                if n > 0:
                    mu_k = reduce_fn(prior)
                    scores.append((n * mu_k + w * g_mu) / (n + w))
                    seen += 1
                else:
                    scores.append(g_mu)      # cold start -> market prior
            encoded.loc[idx] = float(np.mean(scores))
            coverage.loc[idx] = seen / len(keys)

        # --- (b) only now fold this date's bonds into state ---
        for _, row in block.iterrows():
            y = row[target_col]
            if pd.isna(y):
                continue
            for k in [k.strip() for k in str(row[key_col]).split(sep) if k.strip()]:
                history.setdefault(k, []).append(y)
            global_hist.append(y)

    return encoded, coverage


# ----------------------------------------------------------------------
# 4. Market-cycle feature
# ----------------------------------------------------------------------
def trailing_market_multiple(df, date_col="Issuance_Date", mult_col="Multiple_W",
                             window_days=365, min_obs=20):
    """Median market multiple over the trailing `window_days`, prior bonds only.

    The market average multiple ran ~4.8x in Q2 2023 and fell below 3x by
    Q2 2026. A single fixed intercept cannot represent that. This gives the
    model a regime variable that is legal at prediction time.
    """
    work = df[[date_col, mult_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col])
    out = pd.Series(np.nan, index=df.index, dtype=float)

    dates = work[date_col].values
    vals = work[mult_col].values

    for idx in df.index:
        d = work.at[idx, date_col]
        lo = d - pd.Timedelta(days=window_days)
        mask = (dates < np.datetime64(d)) & (dates >= np.datetime64(lo))
        sel = vals[mask]
        sel = sel[~np.isnan(sel)]
        if len(sel) >= min_obs:
            out.loc[idx] = float(np.median(sel))
    return out


# ----------------------------------------------------------------------
# 5. Saturation index  (tranche dollars, not bond counts)
# ----------------------------------------------------------------------
def expanding_saturation_index(df, risk_col="Risk_Cleaned", size_col="Tranche_Size_M",
                               date_col="Issuance_Date", sep=","):
    """Share of trailing market issuance *dollars* attributable to each peril.

    The v1 markdown defined this on tranche size but the code divided by bond
    count. This implements the markdown, expanding-window.
    """
    work = df[[date_col, risk_col, size_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col])

    peril_dollars, total_dollars = {}, 0.0
    out = pd.Series(np.nan, index=df.index, dtype=float)

    for _, block in work.sort_values(date_col).groupby(date_col, sort=True):
        for idx, row in block.iterrows():
            if total_dollars <= 0:
                continue
            perils = [p.strip() for p in str(row[risk_col]).split(sep) if p.strip()]
            if not perils:
                continue
            out.loc[idx] = float(np.mean(
                [peril_dollars.get(p, 0.0) / total_dollars for p in perils]
            ))

        for _, row in block.iterrows():
            size = row[size_col]
            if pd.isna(size):
                continue
            perils = [p.strip() for p in str(row[risk_col]).split(sep) if p.strip()]
            for p in perils:
                peril_dollars[p] = peril_dollars.get(p, 0.0) + float(size)
            total_dollars += float(size)

    return out


# ----------------------------------------------------------------------
# 6. Evaluation
# ----------------------------------------------------------------------
def score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isinf(y_pred))
    y_true, y_pred = y_true[ok], y_pred[ok]
    resid = y_true - y_pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "n": int(ok.sum()),
        "RMSE_bp": float(np.sqrt(np.mean(resid ** 2)) * 1e4),
        "MAE_bp": float(np.mean(np.abs(resid)) * 1e4),
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
    }


def bootstrap_linear_ci(z_train, y_train, n_boot=2000, seed=42, alpha=0.05):
    """Bootstrap CIs for y = a*z + b, refit by OLS on each resample.

    PySR's evolved constants carry no standard errors. Once the functional
    form is chosen, refit it properly and report intervals.
    """
    rng = np.random.default_rng(seed)
    z = np.asarray(z_train, dtype=float)
    y = np.asarray(y_train, dtype=float)
    ok = ~(np.isnan(z) | np.isnan(y))
    z, y = z[ok], y[ok]
    n = len(z)

    a_hat, b_hat = np.polyfit(z, y, 1)
    draws = np.empty((n_boot, 2))
    for i in range(n_boot):
        s = rng.integers(0, n, n)
        draws[i] = np.polyfit(z[s], y[s], 1)

    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "a": float(a_hat),
        "a_ci": (float(np.percentile(draws[:, 0], lo)),
                 float(np.percentile(draws[:, 0], hi))),
        "b": float(b_hat),
        "b_ci": (float(np.percentile(draws[:, 1], lo)),
                 float(np.percentile(draws[:, 1], hi))),
    }


# ----------------------------------------------------------------------
# 7. Hybrid encoding: full/LOO/expanding cedent stats + rolling market prior
# ----------------------------------------------------------------------
def rolling_market_prior(df, target_col, date_col="Issuance_Date",
                         window_days=365, min_obs=20, agg="mean",
                         fallback="expanding"):
    """Market-level prior from the trailing `window_days` BEFORE each bond.

    This is the strict improvement over v1. In v1 mu_global was one number for
    the whole 2019-2026 sample, during which the market average multiple ran
    ~2.2x, peaked near 4.8x, and fell back below 3x. Smoothing a 2023 cold-start
    cedent toward a seven-year average anchors it to a regime that was not in
    force. A trailing window anchors it to the market it actually priced into.

    fallback : 'expanding' | 'none'
        What to use when the trailing window holds fewer than `min_obs` bonds
        (which it always does at the start of the sample).
    """
    reduce_fn = np.mean if agg == "mean" else np.median
    work = df[[date_col, target_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col])

    dates = work[date_col].values.astype("datetime64[ns]")
    targ = work[target_col].values.astype(float)
    good = ~np.isnan(targ)

    prior = np.full(len(work), np.nan)
    n_in_window = np.zeros(len(work), dtype=int)

    for pos in range(len(work)):
        d = dates[pos]
        lo = d - np.timedelta64(int(window_days), "D")
        m = (dates < d) & (dates >= lo) & good
        n_in_window[pos] = int(m.sum())
        if m.sum() >= min_obs:
            prior[pos] = float(reduce_fn(targ[m]))
        elif fallback == "expanding":
            m2 = (dates < d) & good
            if m2.sum() > 0:
                prior[pos] = float(reduce_fn(targ[m2]))

    return (pd.Series(prior, index=df.index),
            pd.Series(n_in_window, index=df.index))


def hybrid_target_encode(df, key_col, target_col, date_col="Issuance_Date",
                         w=10, sep=",", agg="mean",
                         scope="full", window_days=365, min_obs=20,
                         fallback="expanding"):
    """Target encoding with independently chosen scopes for the two terms.

        score_k = (n_k * mu_k + w * mu_prior) / (n_k + w)

    mu_prior is ALWAYS the trailing-window market level (see above).
    `scope` controls only the cedent-level term mu_k:

      'full'           every bond by that cedent, including this one and
                       later ones. Descriptive only - NOT valid for a
                       predictive claim.
      'leave_one_out'  every bond by that cedent except this one. Removes the
                       direct self-leak; still uses later bonds.
      'expanding'      only bonds by that cedent issued strictly earlier.
                       The only scope valid for an out-of-sample claim.

    Returns
    -------
    encoded    : the score
    own_weight : n_k / (n_k + w), the share of the score coming from the
                 cedent term rather than the market prior. Under scope='full'
                 this is exactly how exposed each row is to its own cohort.
    """
    if scope not in ("full", "leave_one_out", "expanding"):
        raise ValueError("scope must be full | leave_one_out | expanding")

    reduce_fn = np.mean if agg == "mean" else np.median

    work = df[[date_col, key_col, target_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col])
    dates = work[date_col].values.astype("datetime64[ns]")
    targ = work[target_col].values.astype(float)

    keys_per_row = [
        [k.strip() for k in str(s).split(sep) if k.strip()]
        for s in work[key_col]
    ]

    key_rows = {}
    for pos, ks in enumerate(keys_per_row):
        for k in ks:
            key_rows.setdefault(k, []).append(pos)

    prior, _ = rolling_market_prior(df, target_col, date_col,
                                    window_days, min_obs, agg, fallback)
    prior = prior.values

    encoded = np.full(len(work), np.nan)
    own_weight = np.full(len(work), np.nan)

    for pos, ks in enumerate(keys_per_row):
        mu_prior = prior[pos]
        if not ks or np.isnan(mu_prior):
            continue

        scores, weights = [], []
        for k in ks:
            cand = key_rows.get(k, [])
            if scope == "leave_one_out":
                cand = [p for p in cand if p != pos]
            elif scope == "expanding":
                cand = [p for p in cand if dates[p] < dates[pos]]

            vals = targ[cand]
            vals = vals[~np.isnan(vals)]
            n_k = len(vals)

            if n_k > 0:
                mu_k = float(reduce_fn(vals))
                scores.append((n_k * mu_k + w * mu_prior) / (n_k + w))
            else:
                scores.append(mu_prior)
            weights.append(n_k / (n_k + w))

        encoded[pos] = float(np.mean(scores))
        own_weight[pos] = float(np.mean(weights))

    return (pd.Series(encoded, index=df.index),
            pd.Series(own_weight, index=df.index))


# ----------------------------------------------------------------------
# 8. Is there a sponsor effect to extract at all?
# ----------------------------------------------------------------------
def sponsor_effect_icc(df, key_col="Cedent_Cleaned", val_col="Multiple_W",
                       sep=",", min_bonds=3):
    """One-way random-effects ICC: share of variance in Multiple that sits
    BETWEEN sponsors rather than WITHIN them.

    ICC ~ 0  -> a cedent's multiple is unpredictable from its own history.
                The encoding carries no signal and collapses to the prior.
    ICC high -> sponsors have persistent pricing levels, so prior deals
                genuinely inform the next one.
    """
    ex = df.assign(_k=df[key_col].astype(str).str.split(sep)).explode("_k")
    ex["_k"] = ex["_k"].str.strip()
    ex = ex[["_k", val_col]].dropna()

    sizes = ex.groupby("_k")[val_col].size()
    ex = ex[ex["_k"].isin(sizes[sizes >= min_bonds].index)]
    if ex["_k"].nunique() < 2:
        return None

    grand = ex[val_col].mean()
    g = ex.groupby("_k")[val_col]
    n_i, mu_i = g.size(), g.mean()
    a, N = len(n_i), int(n_i.sum())

    ss_b = float((n_i * (mu_i - grand) ** 2).sum())
    ss_w = float(((ex[val_col] - ex["_k"].map(mu_i)) ** 2).sum())
    ms_b, ms_w = ss_b / (a - 1), ss_w / (N - a)
    n0 = (N - (n_i ** 2).sum() / N) / (a - 1)
    var_b = max((ms_b - ms_w) / n0, 0.0)

    return {"n_sponsors": a, "n_bonds": N,
            "ICC": var_b / (var_b + ms_w) if (var_b + ms_w) > 0 else 0.0,
            "F": ms_b / ms_w,
            "between_sd": np.sqrt(var_b), "within_sd": np.sqrt(ms_w)}


def within_cedent_el_spread(df, key_col="Cedent_Cleaned",
                            el_col="Expected_Loss", sep=",", min_bonds=3):
    """If a sponsor always issues at the same expected loss, EL x Cedent_Encoded
    cannot separate a sponsor effect from that sponsor's typical coupon -- the
    multiplicative form has nothing to bite on."""
    ex = df.assign(_k=df[key_col].astype(str).str.split(sep)).explode("_k")
    ex["_k"] = ex["_k"].str.strip()
    g = ex.groupby("_k")[el_col]
    keep = g.size()[g.size() >= min_bonds].index
    cv = (g.std() / g.mean()).loc[keep].dropna()
    return {"median_within_cedent_EL_CV": float(cv.median()),
            "sponsors_scored": int(len(cv))}


# ----------------------------------------------------------------------
# 9. Lane (2000) Cobb-Douglas benchmark
# ----------------------------------------------------------------------
def fit_lane_model(pfl, cel, spread, el):
    """Lane (2000): the canonical CAT bond pricing benchmark.

        EER = gamma * PFL^alpha * CEL^beta        (expected excess return)
        Spread = EER + EL

    Estimated log-linearly:  log(EER) = log(gamma) + alpha*log(PFL) + beta*log(CEL)

    PFL = probability of first loss (= attachment probability)
    CEL = conditional expected loss (= EL / PFL)

    Lane's point is that EL alone is insufficient: two bonds with identical EL
    price differently depending on whether the loss is frequent-and-small or
    rare-and-severe. alpha != beta is the empirical content.

    Returns dict of parameters, or None if too few usable rows.
    """
    pfl = np.asarray(pfl, float)
    cel = np.asarray(cel, float)
    spread = np.asarray(spread, float)
    el = np.asarray(el, float)

    eer = spread - el
    ok = (eer > 0) & (pfl > 0) & (cel > 0) & np.isfinite(eer)
    if ok.sum() < 20:
        return None

    A = np.column_stack([np.ones(ok.sum()), np.log(pfl[ok]), np.log(cel[ok])])
    coef, *_ = np.linalg.lstsq(A, np.log(eer[ok]), rcond=None)

    # Duan (1983) smearing factor. The model is fit by least squares on
    # log(EER) but scored on the level of the spread. Exponentiating a
    # log-space fit returns roughly the conditional MEDIAN, not the mean, so
    # naive predictions are biased LOW and Lane is handicapped against models
    # fit directly in levels. E[exp(eps)] is estimated by the mean of the
    # exponentiated residuals.
    resid = np.log(eer[ok]) - A @ coef
    smearing = float(np.mean(np.exp(resid)))

    return {"gamma": float(np.exp(coef[0])), "alpha": float(coef[1]),
            "beta": float(coef[2]), "smearing": smearing,
            "log_resid_sd": float(resid.std()),
            "n_used": int(ok.sum()), "n_dropped": int((~ok).sum())}


def predict_lane(params, pfl, cel, el, smearing=True):
    """Spread = gamma * PFL^alpha * CEL^beta * smear + EL.

    Set smearing=False to reproduce the uncorrected version.
    """
    pfl = np.clip(np.asarray(pfl, float), 1e-9, None)
    cel = np.clip(np.asarray(cel, float), 1e-9, None)
    core = params["gamma"] * pfl ** params["alpha"] * cel ** params["beta"]
    if smearing:
        core = core * params.get("smearing", 1.0)
    return core + np.asarray(el, float)


# ----------------------------------------------------------------------
# 10. Is a scoring gap real?
# ----------------------------------------------------------------------
def paired_bootstrap_r2(y_true, pred_a, pred_b, n_boot=5000, seed=42, alpha=0.05):
    """Paired bootstrap of R2(a) - R2(b) on the same test set.

    Resamples test rows, not residuals, so it respects the pairing. If the
    interval straddles zero the two models are indistinguishable on this test
    set and you should say so rather than claim a winner.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, float)
    a = np.asarray(pred_a, float)
    b = np.asarray(pred_b, float)
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    y, a, b = y[ok], a[ok], b[ok]
    n = len(y)

    def r2(yy, pp):
        ss_tot = np.sum((yy - yy.mean()) ** 2)
        return 1 - np.sum((yy - pp) ** 2) / ss_tot if ss_tot > 0 else np.nan

    obs = r2(y, a) - r2(y, b)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.integers(0, n, n)
        draws[i] = r2(y[s], a[s]) - r2(y[s], b[s])

    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"delta_R2": float(obs), "ci_low": float(lo), "ci_high": float(hi),
            "p_a_better": float((draws > 0).mean()),
            "significant": bool(lo > 0 or hi < 0)}


# ----------------------------------------------------------------------
# 11. Chronological validation slice
# ----------------------------------------------------------------------
def three_way_split(df, train_frac=0.65, val_frac=0.15):
    """Chronological train / validation / test.

    Complexity must be selected on `val`, never on training loss and never on
    `test`. PySR's model_selection='best' ranks by training-loss-per-complexity,
    which has no view of generalisation -- on the v3 run it chose complexity 6
    (test 0.651) while complexity 8 scored 0.662.
    """
    n = len(df)
    i1 = int(n * train_frac)
    i2 = int(n * (train_frac + val_frac))
    return df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]


# ----------------------------------------------------------------------
# 12. Rolling-origin (walk-forward) folds
# ----------------------------------------------------------------------
def rolling_origin_folds(n, n_folds=5, min_train_frac=0.50):
    """Expanding-window (train_end, val_end) index pairs.

    A single chronological validation slice makes complexity selection hostage
    to one regime. In the v4 run the validation window averaged a 4.27 multiple
    against train 3.99 and test 3.16, so it resembled neither -- it picked
    complexity 10 (test 0.663) while complexity 12 scored 0.716.

    Walk-forward folds pool validation observations across several regimes.
    Training always precedes validation, so no fold sees its own future.
    """
    start = int(n * min_train_frac)
    step = max((n - start) // n_folds, 1)
    folds = []
    for k in range(n_folds):
        tr_end = start + k * step
        va_end = n if k == n_folds - 1 else min(tr_end + step, n)
        if va_end > tr_end and tr_end < n:
            folds.append((int(tr_end), int(va_end)))
    return folds


def select_by_pooled_cv(fold_records, one_se=True):
    """Choose complexity from pooled out-of-fold predictions.

    `fold_records` : list of dicts with keys fold, complexity, y_true, y_pred.

    Pools residuals across folds rather than averaging per-fold R2, which is
    unstable when folds differ in size or variance. Only complexities that
    appear in EVERY fold are eligible -- a form that shows up in three folds
    out of five is not a stable structure.

    With `one_se`, returns the SIMPLEST complexity whose pooled R2 is within one
    standard error of the best (Breiman's 1-SE rule), which buys parsimony at
    negligible accuracy cost.
    """
    from collections import defaultdict
    pool = defaultdict(lambda: {"y": [], "p": [], "folds": set(), "per_fold": []})

    for r in fold_records:
        c = int(r["complexity"])
        pool[c]["y"].append(np.asarray(r["y_true"], float))
        pool[c]["p"].append(np.asarray(r["y_pred"], float))
        pool[c]["folds"].add(r["fold"])

    n_folds = len({r["fold"] for r in fold_records})
    rows = []
    for c, d in sorted(pool.items()):
        y = np.concatenate(d["y"]); p = np.concatenate(d["p"])
        s = score(y, p)
        per = [score(yy, pp)["R2"] for yy, pp in zip(d["y"], d["p"])]
        rows.append({"complexity": c, "n_folds": len(d["folds"]),
                     "n_obs": s["n"], "pooled_R2": s["R2"],
                     "pooled_RMSE_bp": s["RMSE_bp"],
                     "se_R2": float(np.std(per, ddof=1) / np.sqrt(len(per)))
                              if len(per) > 1 else np.nan})

    table = pd.DataFrame(rows)
    eligible = table[table["n_folds"] == n_folds]
    if eligible.empty:
        eligible = table[table["n_folds"] == table["n_folds"].max()]

    best = eligible.loc[eligible["pooled_R2"].idxmax()]
    chosen = best
    if one_se and np.isfinite(best["se_R2"]):
        thresh = best["pooled_R2"] - best["se_R2"]
        within = eligible[eligible["pooled_R2"] >= thresh]
        chosen = within.loc[within["complexity"].idxmin()]

    return table, int(chosen["complexity"]), int(best["complexity"])
