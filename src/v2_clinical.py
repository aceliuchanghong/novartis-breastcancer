from pathlib import Path
import json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from lifelines import CoxPHFitter
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

from eval_harness import (
    load_raw_data, get_rct_proxy_mask, get_15fold_splits,
    make_shifted_raw_data, to_rank, to_gauss, eval_predictions_15fold
)


def make_martingale_target(times, events):
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    uniq_t = np.unique(t[e == 1])
    cum_h = np.zeros_like(uniq_t, dtype=float)
    running = 0.0
    for idx, ut in enumerate(uniq_t):
        at_risk = np.sum(t >= ut)
        d = np.sum((t == ut) & (e == 1))
        if at_risk > 0:
            running += d / at_risk
        cum_h[idx] = running
    pos = np.searchsorted(uniq_t, t, side="right") - 1
    h_t = np.where(pos >= 0, cum_h[np.clip(pos, 0, len(cum_h) - 1)], 0.0)
    return e - h_t


def km_censoring_survival(times, events):
    """Kaplan-Meier estimate of censoring survival G(t) = P(C > t) on train fold."""
    t = np.asarray(times, dtype=float)
    c_ev = 1 - np.asarray(events, dtype=int)  # censoring is the event
    uniq_t = np.unique(t)
    surv = np.ones_like(uniq_t, dtype=float)
    s = 1.0
    for i, ut in enumerate(uniq_t):
        n_risk = np.sum(t >= ut)
        d_c = np.sum((t == ut) & (c_ev == 1))
        if n_risk > 0:
            s *= (1.0 - d_c / n_risk)
        surv[i] = max(s, 0.05)

    def eval_G(query_t):
        qt = np.asarray(query_t, dtype=float)
        pos = np.searchsorted(uniq_t, qt, side="right") - 1
        return np.where(pos >= 0, surv[np.clip(pos, 0, len(surv) - 1)], 1.0)

    return eval_G


def _base_fu_stats(df, day_col, val_col, prefix, base_max=0, fu_min=28):
    sub = df[["USUBJID", day_col, val_col]].copy()
    sub[val_col] = pd.to_numeric(sub[val_col], errors="coerce")
    sub = sub.dropna(subset=[val_col]).sort_values(["USUBJID", day_col])
    if sub.empty:
        return pd.DataFrame(columns=["USUBJID"])

    g_all = sub.groupby("USUBJID", sort=False)[val_col]
    out = pd.DataFrame(index=g_all.size().index)
    out[f"{prefix}_mean"] = g_all.mean()

    base = sub[sub[day_col] <= base_max].groupby("USUBJID", sort=False)[val_col].last()
    # fallback to earliest measurement if none <= base_max
    first_any = g_all.first()
    base_filled = base.reindex(out.index).combine_first(first_any)

    fu = sub[sub[day_col] >= fu_min].groupby("USUBJID", sort=False)[val_col].last()
    last_any = g_all.last()
    fu_filled = fu.reindex(out.index).combine_first(last_any)

    out[f"{prefix}_base"] = base_filled
    out[f"{prefix}_last"] = fu_filled
    out[f"{prefix}_delta"] = fu_filled - base_filled
    return out.reset_index()


def build_v2_features(main_df, aux_dict):
    """
    Returns (X_core, X_registry) DataFrames indexed aligned with main_df.
    X_core: strictly clinical/biological, shift-safe (~60 cols).
    X_registry: X_core + registry visit-count/timing features (~72 cols).
    """
    ids = main_df["USUBJID"].values
    core = pd.DataFrame({"USUBJID": ids})

    # 1. Baseline clinical panel
    for c in [
        "AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
        "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
        "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
        "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4",
    ]:
        core[c] = pd.to_numeric(main_df[c], errors="coerce").values

    meta_cols = [f"METALOC{i}" for i in range(1, 7)]
    core["n_meta_sites"] = core[meta_cols].fillna(0).sum(axis=1)
    core["bone_only"] = ((core["METALOC2"] == 1) & (core["n_meta_sites"] == 1)).astype(float)
    core["n_therapies"] = core[["THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"]].fillna(0).sum(axis=1)

    hg = pd.to_numeric(main_df["HISTGRAD"], errors="coerce").values.astype(float)
    core["grade_unknown"] = ((hg == 99.0) | np.isnan(hg)).astype(float)
    hg_clean = np.where(hg == 99.0, np.nan, hg)
    core["HISTGRAD_clean"] = hg_clean

    sday = pd.to_numeric(main_df["STAGEINITDAY"], errors="coerce").values.astype(float)
    core["log_elapsed_diag"] = np.log1p(np.clip(-sday, 0.0, None) / 365.25)
    core["de_novo_meta"] = (core["STAGEINIT"] == 8).astype(float)

    ae = pd.to_numeric(main_df["AEACNRIB"], errors="coerce").values
    core["ae_dose_mod"] = (~np.isnan(ae)).astype(float)
    core["ae_dose_red"] = (ae == 1.0).astype(float)
    core["ae_dose_int"] = (ae == 2.0).astype(float)

    core["log_sae"] = np.log1p(pd.to_numeric(main_df["SAECOUNT"], errors="coerce").fillna(0).values)
    core["log_ctc"] = np.log1p(pd.to_numeric(main_df["CTCCOUNT"], errors="coerce").fillna(0).values)
    core["log_mh"] = np.log1p(pd.to_numeric(main_df["MHCOUNT"], errors="coerce").fillna(0).values)
    core["log_cm"] = np.log1p(pd.to_numeric(main_df["CMCOUNT"], errors="coerce").fillna(0).values)

    # 2. ECOG longitudinal
    ecog = aux_dict["ECOG"].copy()
    ecog_s = _base_fu_stats(ecog, "ECOGDAY", "ECOG", "ecog", base_max=0, fu_min=28)
    ecog_w = ecog.groupby("USUBJID")["ECOG"].max().rename("ecog_worst").reset_index()
    core = core.merge(ecog_s, on="USUBJID", how="left").merge(ecog_w, on="USUBJID", how="left")
    core["ecog_worsened"] = (core["ecog_delta"] > 0).astype(float)

    # 3. VS longitudinal (WEIGHT % change, BMI, SYSBP, DIABP, HRTRATE)
    vs = aux_dict["VS"].copy()
    h_m = pd.to_numeric(vs["HEIGHT"], errors="coerce") / 100.0
    w_kg = pd.to_numeric(vs["WEIGHT"], errors="coerce")
    vs["BMI"] = w_kg / np.where(h_m > 0.5, h_m ** 2, np.nan)

    wt_s = _base_fu_stats(vs, "VSTESTDAY", "WEIGHT", "wt", base_max=0, fu_min=28)
    wt_s["wt_pct_chg"] = (wt_s["wt_last"] - wt_s["wt_base"]) / np.where(wt_s["wt_base"] > 20, wt_s["wt_base"], np.nan)
    core = core.merge(wt_s[["USUBJID", "wt_base", "wt_pct_chg"]], on="USUBJID", how="left")

    bmi_s = _base_fu_stats(vs, "VSTESTDAY", "BMI", "bmi", base_max=0, fu_min=28)
    core = core.merge(bmi_s[["USUBJID", "bmi_base", "bmi_delta"]], on="USUBJID", how="left")

    for col, pfx in [("SYSBP", "sbp"), ("DIABP", "dbp"), ("HRTRATE", "hr")]:
        st = _base_fu_stats(vs, "VSTESTDAY", col, pfx, base_max=0, fu_min=28)
        core = core.merge(st[["USUBJID", f"{pfx}_base", f"{pfx}_last", f"{pfx}_delta"]], on="USUBJID", how="left")
    core["pp_base"] = core["sbp_base"] - core["dbp_base"]

    # 4. ECG longitudinal
    ecg = aux_dict["ECG"].copy()
    qt_s = _base_fu_stats(ecg, "ECGDAY", "QTCFTIME", "qtcf", base_max=0, fu_min=14)
    eghr_s = _base_fu_stats(ecg, "ECGDAY", "EGHEARTRAT", "eghr", base_max=0, fu_min=14)
    qtcat = ecg.groupby("USUBJID")["QTINTERCAT"].max().rename("qtcat_max").reset_index()
    core = (core
            .merge(qt_s[["USUBJID", "qtcf_base", "qtcf_delta"]], on="USUBJID", how="left")
            .merge(eghr_s[["USUBJID", "eghr_base", "eghr_delta"]], on="USUBJID", how="left")
            .merge(qtcat, on="USUBJID", how="left"))

    # 5. QS1 & QS2 (direction aligned: HIGHER = WORSE)
    qs1 = aux_dict["QS1"].copy()
    qs1["W1"] = -pd.to_numeric(qs1["SCORE1"], errors="coerce")
    qs1["W2"] = -pd.to_numeric(qs1["SCORE2"], errors="coerce")
    qs1["W3"] = pd.to_numeric(qs1["SCORE3"], errors="coerce")
    qs1["Q1_COMP"] = qs1[["W1", "W2", "W3"]].mean(axis=1)
    for col, pfx in [("W1", "qs_w1"), ("W2", "qs_w2"), ("W3", "qs_w3"), ("Q1_COMP", "qs1_comp")]:
        st = _base_fu_stats(qs1, "QSDAY", col, pfx, base_max=14, fu_min=28)
        core = core.merge(st[["USUBJID", f"{pfx}_mean", f"{pfx}_delta"]], on="USUBJID", how="left")

    qs2 = aux_dict["QS2"].copy()
    qs2["W4"] = pd.to_numeric(qs2["SCORE4"], errors="coerce")
    qs2["W5"] = -pd.to_numeric(qs2["SCORE5"], errors="coerce")
    qs2["Q2_COMP"] = qs2[["W4", "W5"]].mean(axis=1)
    for col, pfx in [("W4", "qs_w4"), ("W5", "qs_w5"), ("Q2_COMP", "qs2_comp")]:
        st = _base_fu_stats(qs2, "QSDAY", col, pfx, base_max=14, fu_min=28)
        core = core.merge(st[["USUBJID", f"{pfx}_mean", f"{pfx}_delta"]], on="USUBJID", how="left")

    # 6. PriorMED
    pmed = aux_dict["PriorMED"].copy()
    if not pmed.empty:
        pmed["end_d"] = pd.to_numeric(pmed["PTMEDENDDAY"], errors="coerce")
        pmed["start_d"] = pd.to_numeric(pmed["PTMEDSTARTDAY"], errors="coerce")
        pmed["is_prog"] = ((pmed["PTMEDREAS"] == 1) | (pmed["PTMEDBRESP"] == 4)).astype(float)
        pmed["is_resp"] = pmed["PTMEDBRESP"].isin([1, 2]).astype(float)
        pmed["is_meta_set"] = pmed["PTMEDSET"].isin([2, 3]).astype(float)
        g = pmed.groupby("USUBJID", sort=False)
        pm = pd.DataFrame(index=g.size().index)
        pm["pmed_n"] = g.size().astype(float)
        pm["pmed_last_end"] = g["end_d"].max()
        pm["pmed_first_start"] = g["start_d"].min()
        pm["pmed_log_gap"] = np.log1p(np.clip((99.0 - pm["pmed_last_end"]) / 30.0, 0.0, None))
        pm["pmed_recent_1yr"] = (pm["pmed_last_end"] >= -365.0).astype(float)
        pm["pmed_prior_prog"] = g["is_prog"].max()
        pm["pmed_prior_resp"] = g["is_resp"].max()
        pm["pmed_meta_set"] = g["is_meta_set"].max()
        core = core.merge(pm.drop(columns=["pmed_last_end", "pmed_first_start"]).reset_index(), on="USUBJID", how="left")
    for c in ["pmed_n", "pmed_recent_1yr", "pmed_prior_prog", "pmed_prior_resp", "pmed_meta_set"]:
        core[c] = core[c].fillna(0.0)
    core["pmed_any"] = (core["pmed_n"] > 0).astype(float)

    # 7. PriorRAD
    prad = aux_dict["PriorRAD"].copy()
    if not prad.empty:
        prad["end_d"] = pd.to_numeric(prad["RADIOENDDAY"], errors="coerce")
        g = prad.groupby("USUBJID", sort=False)
        pr = pd.DataFrame(index=g.size().index)
        pr["prad_n"] = g.size().astype(float)
        pr["prad_last_end"] = g["end_d"].max()
        pr["prad_log_gap"] = np.log1p(np.clip((99.0 - pr["prad_last_end"]) / 30.0, 0.0, None))
        pr["prad_recent_1yr"] = (pr["prad_last_end"] >= -365.0).astype(float)
        core = core.merge(pr.drop(columns=["prad_last_end"]).reset_index(), on="USUBJID", how="left")
    for c in ["prad_n", "prad_recent_1yr"]:
        core[c] = core[c].fillna(0.0)

    # 8. PriorSUR
    psur = aux_dict["PriorSUR"].copy()
    if not psur.empty:
        psur["s_d"] = pd.to_numeric(psur["SURGERYDAY"], errors="coerce")
        psur["resid_pos"] = (psur["SURGERYRESIDIS"] == 1).astype(float)
        g = psur.groupby("USUBJID", sort=False)
        ps = pd.DataFrame(index=g.size().index)
        ps["psur_n"] = g.size().astype(float)
        ps["psur_last_day"] = g["s_d"].max()
        ps["psur_log_gap"] = np.log1p(np.clip((99.0 - ps["psur_last_day"]) / 30.0, 0.0, None))
        ps["psur_resid_pos"] = g["resid_pos"].max()
        core = core.merge(ps.drop(columns=["psur_last_day"]).reset_index(), on="USUBJID", how="left")
    for c in ["psur_n", "psur_resid_pos"]:
        core[c] = core[c].fillna(0.0)

    X_core = core.drop(columns=["USUBJID"]).copy()

    # Registry-specific visit/timing/missingness view
    reg = X_core.copy()
    reg["ecog_n_visits"] = core["USUBJID"].map(ecog.groupby("USUBJID").size()).fillna(0).values
    reg["ecog_last_day"] = core["USUBJID"].map(ecog.groupby("USUBJID")["ECOGDAY"].max()).values
    reg["vs_n_visits"] = core["USUBJID"].map(vs.groupby("USUBJID").size()).fillna(0).values
    reg["vs_last_day"] = core["USUBJID"].map(vs.groupby("USUBJID")["VSTESTDAY"].max()).values
    reg["ecg_n_visits"] = core["USUBJID"].map(ecg.groupby("USUBJID").size()).fillna(0).values
    reg["qs1_n_visits"] = core["USUBJID"].map(qs1.groupby("USUBJID").size()).fillna(0).values
    reg["qs2_n_visits"] = core["USUBJID"].map(qs2.groupby("USUBJID").size()).fillna(0).values
    reg["has_ecog_fu"] = (core["USUBJID"].map(ecog[ecog["ECOGDAY"] >= 28].groupby("USUBJID").size()).fillna(0) > 0).astype(float).values
    reg["has_vs_fu"] = (core["USUBJID"].map(vs[vs["VSTESTDAY"] >= 28].groupby("USUBJID").size()).fillna(0) > 0).astype(float).values
    reg["core_miss_count"] = X_core.isna().sum(axis=1).values.astype(float)

    return X_core, reg


def fit_predict_fold_v2(X_tr, T_tr, E_tr, X_va_list, seed=42, sample_weight=None):
    """
    Fits all 7 v2 model families on (X_tr, T_tr, E_tr) and predicts on each X_va in X_va_list.
    Returns dict: model_name -> list of prediction arrays matching X_va_list.
    """
    y_cox = np.where(E_tr == 1, T_tr, -T_tr)
    y_lower = T_tr.copy()
    y_upper = np.where(E_tr == 1, T_tr, np.inf)
    y_mart = make_martingale_target(T_tr, E_tr)

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(imp.fit_transform(X_tr))
    X_va_s_list = [sc.transform(imp.transform(xv)) for xv in X_va_list]

    out = {}

    # 1. Penalized CoxPH (lifelines L2 CoxRidge)
    df_cox = pd.DataFrame(X_tr_s, columns=[f"f{i}" for i in range(X_tr_s.shape[1])])
    df_cox["T"] = T_tr
    df_cox["E"] = E_tr
    if sample_weight is not None:
        df_cox["W"] = sample_weight
        cph = CoxPHFitter(penalizer=0.5, l1_ratio=0.0)
        cph.fit(df_cox, duration_col="T", event_col="E", weights_col="W", robust=False)
    else:
        cph = CoxPHFitter(penalizer=0.5, l1_ratio=0.0)
        cph.fit(df_cox, duration_col="T", event_col="E", robust=False)
    out["cox_ridge"] = [
        cph.predict_log_partial_hazard(pd.DataFrame(xvs, columns=[f"f{i}" for i in range(X_tr_s.shape[1])])).values
        for xvs in X_va_s_list
    ]

    # 2. Shallow XGBoost Cox (2-seed avg)
    dtr = xgb.DMatrix(X_tr, label=y_cox, weight=sample_weight)
    dvas = [xgb.DMatrix(xv) for xv in X_va_list]
    p_xc = [np.zeros(len(xv)) for xv in X_va_list]
    for s_off in (0, 100):
        bst = xgb.train(
            {"objective": "survival:cox", "eval_metric": "cox-nloglik", "learning_rate": 0.02,
             "max_depth": 2, "min_child_weight": 20, "subsample": 0.75, "colsample_bytree": 0.5,
             "reg_alpha": 2.0, "reg_lambda": 15.0, "seed": seed + s_off, "nthread": 4},
            dtr, num_boost_round=220, verbose_eval=False
        )
        for i, dva in enumerate(dvas):
            p_xc[i] += bst.predict(dva) / 2.0
    out["xgb_cox"] = p_xc

    # 3. Shallow XGBoost AFT (normal + logistic avg)
    dtr_a = xgb.DMatrix(X_tr, weight=sample_weight)
    dtr_a.set_float_info("label_lower_bound", y_lower)
    dtr_a.set_float_info("label_upper_bound", y_upper)
    p_xa = [np.zeros(len(xv)) for xv in X_va_list]
    for dist, scale, s_off in [("normal", 1.2, 0), ("logistic", 1.0, 200)]:
        bst_a = xgb.train(
            {"objective": "survival:aft", "eval_metric": "aft-nloglik",
             "aft_loss_distribution": dist, "aft_loss_distribution_scale": scale,
             "learning_rate": 0.02, "max_depth": 2, "min_child_weight": 20,
             "subsample": 0.75, "colsample_bytree": 0.5, "reg_alpha": 2.0, "reg_lambda": 15.0,
             "seed": seed + s_off, "nthread": 4},
            dtr_a, num_boost_round=220, verbose_eval=False
        )
        for i, dva in enumerate(dvas):
            p_xa[i] += (-bst_a.predict(dva)) / 2.0
    out["xgb_aft"] = p_xa

    # 4. Shallow CatBoost Cox
    cb = CatBoostRegressor(
        loss_function="Cox", iterations=350, learning_rate=0.025,
        depth=2, l2_leaf_reg=20.0, subsample=0.75, rsm=0.4,
        random_seed=seed, thread_count=4, verbose=False
    )
    cb.fit(X_tr, y_cox, sample_weight=sample_weight, verbose=False)
    out["catboost_cox"] = [cb.predict(xv) for xv in X_va_list]

    # 5. LightGBM Martingale Residual
    lgbm = lgb.LGBMRegressor(
        n_estimators=180, learning_rate=0.02, num_leaves=4, max_depth=2,
        min_child_samples=35, subsample=0.75, subsample_freq=1, colsample_bytree=0.5,
        reg_alpha=2.0, reg_lambda=15.0, random_state=seed, n_jobs=4, verbose=-1
    )
    lgbm.fit(X_tr, y_mart, sample_weight=sample_weight)
    out["lgb_mart"] = [lgbm.predict(xv) for xv in X_va_list]

    # 6. Multi-Horizon IPCW Classifiers (LogReg + shallow LGBM across 5 horizons)
    eval_G = km_censoring_survival(T_tr, E_tr)
    horizons = [180, 365, 540, 730, 1095]
    p_ipcw_lr = [np.zeros(len(xv)) for xv in X_va_list]
    p_ipcw_gb = [np.zeros(len(xv)) for xv in X_va_list]
    for h in horizons:
        pos = (T_tr <= h) & (E_tr == 1)
        neg = (T_tr > h)
        keep = pos | neg
        if pos.sum() < 15 or neg.sum() < 15:
            continue
        y_h = pos[keep].astype(int)
        t_eff = np.where(pos[keep], T_tr[keep], h)
        w_h = np.clip(1.0 / eval_G(t_eff), 0.2, 5.0)
        if sample_weight is not None:
            w_h = w_h * sample_weight[keep]

        lr = LogisticRegression(C=0.05, max_iter=300)
        lr.fit(X_tr_s[keep], y_h, sample_weight=w_h)
        for i, xvs in enumerate(X_va_s_list):
            p_ipcw_lr[i] += to_rank(lr.predict_proba(xvs)[:, 1]) / len(horizons)

        gb = lgb.LGBMClassifier(
            n_estimators=100, learning_rate=0.03, num_leaves=4, max_depth=2,
            min_child_samples=30, subsample=0.75, subsample_freq=1, colsample_bytree=0.5,
            reg_alpha=2.0, reg_lambda=15.0, random_state=seed + h, n_jobs=4, verbose=-1
        )
        gb.fit(X_tr.iloc[keep], y_h, sample_weight=w_h)
        for i, xv in enumerate(X_va_list):
            p_ipcw_gb[i] += to_rank(gb.predict_proba(xv)[:, 1]) / len(horizons)

    out["ipcw_multi"] = [0.5 * to_rank(p_ipcw_lr[i]) + 0.5 * to_rank(p_ipcw_gb[i]) for i in range(len(X_va_list))]

    # 7. Comparable-Pairs Pairwise Ranker (direct C-index surrogate)
    rng = np.random.default_rng(seed)
    ev_idx = np.where(E_tr == 1)[0]
    pairs_i, pairs_j, pairs_w = [], [], []
    # Sample ~30 comparable partners per event subject -> ~14k pairs
    for i in ev_idx:
        comp = np.where(T_tr > T_tr[i])[0]
        if len(comp) == 0:
            continue
        k = min(30, len(comp))
        chosen = rng.choice(comp, size=k, replace=False)
        pairs_i.append(np.full(k, i, dtype=int))
        pairs_j.append(chosen)
        if sample_weight is not None:
            pairs_w.append(np.sqrt(sample_weight[i] * sample_weight[chosen]))
    pi = np.concatenate(pairs_i)
    pj = np.concatenate(pairs_j)
    sign = rng.choice([-1.0, 1.0], size=len(pi))
    X_pair = (X_tr_s[pi] - X_tr_s[pj]) * sign[:, None]
    y_pair = (sign > 0).astype(int)
    w_pair = np.concatenate(pairs_w) if sample_weight is not None else None

    pr_lr = LogisticRegression(C=0.005, fit_intercept=False, max_iter=300)
    pr_lr.fit(X_pair, y_pair, sample_weight=w_pair)
    coef = pr_lr.coef_[0]
    out["pairwise_ranker"] = [xvs @ coef for xvs in X_va_s_list]

    return out


def run_v2():
    t0 = time.time()
    train_raw, aux_raw = load_raw_data()
    train_shift, aux_shift = make_shifted_raw_data(train_raw, aux_raw, seed=999)

    X_core_c, X_reg_c = build_v2_features(train_raw, aux_raw)
    X_core_s, X_reg_s = build_v2_features(train_shift, aux_shift)

    T = train_raw["PROGRESSDAY"].values.astype(float)
    E = train_raw["PROGRESS"].values.astype(int)
    rct_mask = get_rct_proxy_mask(train_raw, aux_raw)
    splits = get_15fold_splits(train_raw)

    print(f"v2 feature counts: core_shift_safe={X_core_c.shape[1]}, full_registry={X_reg_c.shape[1]}")

    model_names = ["cox_ridge", "xgb_cox", "xgb_aft", "catboost_cox", "lgb_mart", "ipcw_multi", "pairwise_ranker"]
    all_results = {}

    for view_name, Xc, Xs in [("core_shift_safe", X_core_c, X_core_s), ("full_registry", X_reg_c, X_reg_s)]:
        t_v = time.time()
        pc = {m: [] for m in model_names}
        ps = {m: [] for m in model_names}
        for f, (tr_idx, va_idx) in enumerate(splits):
            fold_preds = fit_predict_fold_v2(
                Xc.iloc[tr_idx], T[tr_idx], E[tr_idx],
                [Xc.iloc[va_idx], Xs.iloc[va_idx]],
                seed=42 + f
            )
            for m in model_names:
                pc[m].append(fold_preds[m][0])
                ps[m].append(fold_preds[m][1])

        view_res = {}
        for m in model_names:
            view_res[m] = eval_predictions_15fold(T, E, rct_mask, splits, pc[m], ps[m])

        # Equal-weight Rank Ensemble & Gaussian-Quantile Ensemble
        ens_rank_c, ens_rank_s = [], []
        ens_gauss_c, ens_gauss_s = [], []
        # Weighted ensemble favoring stronger survival + linear/pairwise diversity
        w_map = {
            "cox_ridge": 0.16, "pairwise_ranker": 0.16, "ipcw_multi": 0.16,
            "xgb_cox": 0.14, "xgb_aft": 0.14, "catboost_cox": 0.14, "lgb_mart": 0.10
        }
        for f in range(len(splits)):
            ens_rank_c.append(sum(w_map[m] * to_rank(pc[m][f]) for m in model_names))
            ens_rank_s.append(sum(w_map[m] * to_rank(ps[m][f]) for m in model_names))
            ens_gauss_c.append(sum(w_map[m] * to_gauss(pc[m][f]) for m in model_names))
            ens_gauss_s.append(sum(w_map[m] * to_gauss(ps[m][f]) for m in model_names))

        view_res["ens_rank"] = eval_predictions_15fold(T, E, rct_mask, splits, ens_rank_c, ens_rank_s)
        view_res["ens_gauss"] = eval_predictions_15fold(T, E, rct_mask, splits, ens_gauss_c, ens_gauss_s)
        all_results[view_name] = view_res

        print(f"\n=== v2 [{view_name}] ({Xc.shape[1]} feats, {time.time()-t_v:.1f}s) ===")
        for k, v in view_res.items():
            print(f"  {k:16s} | CV_all={v['CV_all_mean']:.4f}±{v['CV_all_std']:.4f} | CV_rct={v['CV_rct_mean']:.4f}±{v['CV_rct_std']:.4f} | CV_shift={v['CV_shift_mean']:.4f}±{v['CV_shift_std']:.4f}")

    with open(Path(__file__).resolve().parent.parent / "results" / "results_v2.json", "w") as fp:
        json.dump(all_results, fp, indent=2)
    print(f"\nTotal v2 elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    run_v2()
