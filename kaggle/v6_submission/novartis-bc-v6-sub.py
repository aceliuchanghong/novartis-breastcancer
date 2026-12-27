"""v6_minimal_clinical: Self-contained offline Kaggle CPU submission script (Option A).

Design (disciplined reverse-test after v3=0.70 -> v4=0.69 -> v5=0.68 monotonic LB drop):
  - Strictly ZERO prior_block (42 cols), ZERO domain_block (25 cols), ZERO v5 timing bands,
    ZERO lit_risk_score, ZERO CLINICAL_PRIOR_DIRS, ZERO PriorMED/RAD/SUR timing gaps.
  - 76 trial-invariant core clinical & functional features (M3_bio_diag_flags):
      * Baseline tumor biology, receptor status, grade (98/99 cleaned), staging, metastasis sites, therapy
      * Safety/exposure: AE dose mods, log(SAE), log(CTC), log(MH), log(CM)
      * Elapsed time from initial diagnosis (log_elapsed_diag, de_novo_meta)
      * Longitudinal ECOG, VS (per-patient HEIGHT backfill for BMI), ECG (QTcF clipped [320, 600]),
        QS1/QS2 (direction-aligned)
      * Coarse binary prior-history flags ONLY: pmed_any, pmed_prior_prog, prad_any, psur_any
  - Preprocessing: safe scaling ONLY on continuous cols (nunique > 3); binary/low-card cols stay
    in centered raw {0, 1} scale (NEVER z-score amplified to 4-5 sigma).
  - Balanced 7-model survival ensemble (55% GBDT survival trees / 45% L2 linear survival):
      * xgb_cox (0.15), xgb_aft (0.15), cb_cox (0.15), cb_aft (0.10), lgb_cox (0.10)?
        Wait: 0.14*4 + 0.12*2 + 0.20? Use clean exact weights:
        cox_l2=0.18, pw_l2=0.18, xgb_cox=0.14, xgb_aft=0.14, lgb_cox=0.12, cb_cox=0.12, cb_aft=0.12
  - Pure offline CPU, zero lifelines, zero internet, 15-fold stratified CV.
  - Within-STUDYTYPE Gaussian rank normalization on final test predictions.
"""
import glob
import json
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
T_START = time.time()

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, rankdata
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

OUT = Path("/kaggle/working") if os.path.isdir("/kaggle/working") else Path(".")
SEEDS = [42, 1024, 2026]
N_SPLITS = 5
AUX_NAMES = ["ECG", "ECOG", "PriorMED", "PriorRAD", "PriorSUR", "QS1", "QS2", "VS"]
ID = "USUBJID"
YEAR = 365.25

V6_WEIGHTS = {
    "cox_l2": 0.18,
    "pw_l2": 0.18,
    "xgb_cox": 0.14,
    "xgb_aft": 0.14,
    "lgb_cox": 0.12,
    "cb_cox": 0.12,
    "cb_aft": 0.12,
}

MAIN_REQUIRED_COLS = [
    "AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
    "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
    "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
    "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4",
    "HISTGRAD", "STAGEINITDAY", "AEACNRIB", "SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT", "STUDYTYPE",
]

AUX_REQUIRED_COLS = {
    "ECOG": ["USUBJID", "ECOGDAY", "ECOG"],
    "VS": ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"],
    "ECG": ["USUBJID", "ECGDAY", "QTCFTIME", "QTINTERCAT", "EGHEARTRAT"],
    "QS1": ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"],
    "QS2": ["USUBJID", "QSDAY", "SCORE4", "SCORE5"],
    "PriorMED": ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"],
    "PriorRAD": ["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"],
    "PriorSUR": ["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"],
}

V6_FEATURE_COLS = [
    "AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
    "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
    "n_meta_sites", "bone_only",
    "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
    "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "n_therapies",
    "HISTGRAD_clean", "grade_unknown",
    "ae_dose_mod", "ae_dose_red", "ae_dose_int", "log_sae", "log_ctc",
    "ecog_mean", "ecog_base", "ecog_last", "ecog_delta", "ecog_worst", "ecog_worsened",
    "wt_base", "wt_pct_chg", "bmi_base", "bmi_delta",
    "sbp_base", "sbp_last", "sbp_delta", "dbp_base", "dbp_last", "dbp_delta",
    "hr_base", "hr_last", "hr_delta", "pp_base",
    "qtcf_base", "qtcf_delta", "eghr_base", "eghr_delta", "qtcat_max",
    "qs_w1_mean", "qs_w1_delta", "qs_w2_mean", "qs_w2_delta", "qs_w3_mean", "qs_w3_delta",
    "qs1_comp_mean", "qs1_comp_delta",
    "qs_w4_mean", "qs_w4_delta", "qs_w5_mean", "qs_w5_delta",
    "qs2_comp_mean", "qs2_comp_delta",
    "log_elapsed_diag", "de_novo_meta", "log_mh", "log_cm",
    "pmed_any", "pmed_prior_prog", "prad_any", "psur_any",
]


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def find_root():
    places = [
        os.environ.get("NBC_DATA", ""),
        *map(os.path.dirname, sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True))),
        str(Path(__file__).resolve().parent.parent.parent / "data"),
    ]
    for p in places:
        if p and all(os.path.isfile(f"{p}/{s}.csv") for s in ("train", "test")):
            return Path(p)
    raise FileNotFoundError("competition data not found")


DATA_DIR = find_root()
print("data root:", DATA_DIR, flush=True)


def load_raw_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    aux = {name: pd.read_csv(DATA_DIR / "train" / f"{name}.csv") for name in AUX_NAMES}
    return train, aux


def load_test_data():
    test = pd.read_csv(DATA_DIR / "test.csv")
    aux = {}
    for name in AUX_NAMES:
        p = DATA_DIR / "test" / f"{name}.csv"
        aux[name] = pd.read_csv(p) if p.is_file() else pd.DataFrame({ID: []})
    return test, aux


def to_gauss(arr):
    a = np.asarray(arr, dtype=float)
    r = rankdata(a, method="average") / (len(a) + 1.0)
    return norm.ppf(np.clip(r, 1e-6, 1.0 - 1e-6))


def cohort_gauss(x, st, min_group=10):
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    if not finite.all():
        fill = float(np.nanmedian(x[finite])) if finite.any() else 0.0
        x = np.where(finite, x, fill)
    out = to_gauss(x)
    for s in np.unique(st):
        m = st == s
        if m.sum() >= min_group:
            out[m] = to_gauss(x[m])
    return out


def harrell_c_index(event_times, risk_scores, event_observed):
    t = np.asarray(event_times, dtype=float)
    r = np.asarray(risk_scores, dtype=float)
    e = np.asarray(event_observed, dtype=int)
    concordant = 0.0
    permissible = 0.0
    for i in range(len(t)):
        if e[i] != 1:
            continue
        mask = t > t[i]
        if not np.any(mask):
            continue
        permissible += mask.sum()
        diff = r[i] - r[mask]
        concordant += np.sum(diff > 0) + 0.5 * np.sum(diff == 0)
    return float(concordant / permissible) if permissible > 0 else 0.5


def get_rct_proxy_mask(train, aux):
    ecog_df = aux["ECOG"]
    ecog_base = ecog_df[ecog_df["ECOGDAY"] <= 0].sort_values("ECOGDAY").groupby(ID)["ECOG"].last()
    ecog_fu = ecog_df[ecog_df["ECOGDAY"] >= 28].groupby(ID)["ECOG"].count()
    vs_df = aux["VS"]
    vs_base = vs_df[vs_df["VSTESTDAY"] <= 0].groupby(ID).size()
    vs_fu = vs_df[vs_df["VSTESTDAY"] >= 28].groupby(ID).size()
    ecg_any = aux["ECG"].groupby(ID).size()
    qs1_any = aux["QS1"].groupby(ID).size()
    ids = train[ID]
    mask = (
        ids.map(ecog_base).isin([0, 1])
        & (ids.map(vs_base).fillna(0) > 0)
        & (ids.map(vs_fu).fillna(0) > 0)
        & (ids.map(ecog_fu).fillna(0) > 0)
        & (_num(train["META"]) == 1)
        & (ids.map(ecg_any).fillna(0) > 0)
        & (ids.map(qs1_any).fillna(0) > 0)
    )
    return mask.values


def get_15fold_splits(train):
    t_q = pd.qcut(train["PROGRESSDAY"].values, q=4, labels=False, duplicates="drop")
    strata = train["PROGRESS"].values.astype(int) * 4 + np.asarray(t_q, dtype=int)
    splits = []
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for tr_idx, va_idx in skf.split(train, strata):
            splits.append((tr_idx, va_idx))
    return splits


def sanitize_inputs(main_df, aux_dict):
    df = main_df.copy()
    df[ID] = df[ID].astype(str)
    for c in MAIN_REQUIRED_COLS:
        if c not in df.columns:
            df[c] = np.nan
    df["STUDYTYPE"] = _num(df["STUDYTYPE"]).fillna(2).astype(int)
    aux_out = {}
    for name, cols in AUX_REQUIRED_COLS.items():
        adf = aux_dict.get(name)
        if adf is None or len(adf) == 0:
            adf = pd.DataFrame(columns=cols)
        else:
            adf = adf.copy()
            for c in cols:
                if c not in adf.columns:
                    adf[c] = np.nan
            adf[ID] = adf[ID].astype(str)
        aux_out[name] = adf
    return df, aux_out


def _base_fu_stats_safe(df, day_col, val_col, prefix, base_max=0, fu_min=28):
    cols_out = [ID, f"{prefix}_mean", f"{prefix}_base", f"{prefix}_last", f"{prefix}_delta"]
    if df.empty or day_col not in df.columns or val_col not in df.columns:
        return pd.DataFrame(columns=cols_out)
    sub = df[[ID, day_col, val_col]].copy()
    sub[day_col] = _num(sub[day_col])
    sub[val_col] = _num(sub[val_col])
    sub = sub.dropna(subset=[val_col]).sort_values([ID, day_col])
    if sub.empty:
        return pd.DataFrame(columns=cols_out)
    g_all = sub.groupby(ID, sort=False)[val_col]
    out = pd.DataFrame(index=g_all.size().index)
    out[f"{prefix}_mean"] = g_all.mean()
    base = sub[sub[day_col] <= base_max].groupby(ID, sort=False)[val_col].last()
    base_filled = base.reindex(out.index).combine_first(g_all.first())
    fu = sub[sub[day_col] >= fu_min].groupby(ID, sort=False)[val_col].last()
    fu_filled = fu.reindex(out.index).combine_first(g_all.last())
    out[f"{prefix}_base"] = base_filled
    out[f"{prefix}_last"] = fu_filled
    out[f"{prefix}_delta"] = fu_filled - base_filled
    return out.reset_index()


def build_v6_features(main_df, aux_dict):
    m_s, a_s = sanitize_inputs(main_df, aux_dict)
    # Minimal universal data cleaning only (no EDA cutoffs!)
    if "QTCFTIME" in a_s["ECG"].columns:
        a_s["ECG"]["QTCFTIME"] = _num(a_s["ECG"]["QTCFTIME"]).clip(320.0, 600.0)
    if "HEIGHT" in a_s["VS"].columns and len(a_s["VS"]):
        a_s["VS"]["HEIGHT"] = _num(a_s["VS"]["HEIGHT"])
        h_med = a_s["VS"].groupby(ID)["HEIGHT"].transform("median")
        a_s["VS"]["HEIGHT"] = a_s["VS"]["HEIGHT"].fillna(h_med)
    if "PTMEDBRESP" in a_s["PriorMED"].columns:
        br = _num(a_s["PriorMED"]["PTMEDBRESP"])
        a_s["PriorMED"]["PTMEDBRESP"] = br.where(~br.isin([98, 99]))
    hg = _num(m_s["HISTGRAD"])
    m_s["HISTGRAD"] = hg.where(hg != 98.0, 99.0)

    ids = m_s[ID].values
    core = pd.DataFrame({ID: ids})
    for c in [
        "AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
        "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
        "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
        "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4",
    ]:
        core[c] = _num(m_s[c]).values

    meta_cols = [f"METALOC{i}" for i in range(1, 7)]
    core["n_meta_sites"] = core[meta_cols].fillna(0).sum(axis=1)
    core["bone_only"] = ((core["METALOC2"] == 1) & (core["n_meta_sites"] == 1)).astype(float)
    core["n_therapies"] = core[["THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"]].fillna(0).sum(axis=1)

    hg_v = _num(m_s["HISTGRAD"]).values.astype(float)
    core["grade_unknown"] = ((hg_v == 99.0) | np.isnan(hg_v)).astype(float)
    core["HISTGRAD_clean"] = np.where(hg_v == 99.0, np.nan, hg_v)

    sday = _num(m_s["STAGEINITDAY"]).values.astype(float)
    core["log_elapsed_diag"] = np.log1p(np.clip(-sday, 0.0, None) / YEAR)
    core["de_novo_meta"] = (core["STAGEINIT"] == 8).astype(float)

    ae = _num(m_s["AEACNRIB"]).values
    core["ae_dose_mod"] = (~np.isnan(ae)).astype(float)
    core["ae_dose_red"] = (ae == 1.0).astype(float)
    core["ae_dose_int"] = (ae == 2.0).astype(float)

    core["log_sae"] = np.log1p(_num(m_s["SAECOUNT"]).fillna(0).values)
    core["log_ctc"] = np.log1p(_num(m_s["CTCCOUNT"]).fillna(0).values)
    core["log_mh"] = np.log1p(_num(m_s["MHCOUNT"]).fillna(0).values)
    core["log_cm"] = np.log1p(_num(m_s["CMCOUNT"]).fillna(0).values)

    ecog = a_s["ECOG"].copy()
    ecog_s = _base_fu_stats_safe(ecog, "ECOGDAY", "ECOG", "ecog", base_max=0, fu_min=28)
    ecog["ECOG"] = _num(ecog["ECOG"])
    ecog_w = (ecog.groupby(ID)["ECOG"].max().rename("ecog_worst").reset_index()
              if len(ecog) else pd.DataFrame(columns=[ID, "ecog_worst"]))
    core = core.merge(ecog_s, on=ID, how="left").merge(ecog_w, on=ID, how="left")
    core["ecog_worsened"] = (core["ecog_delta"] > 0).astype(float)

    vs = a_s["VS"].copy()
    h_m = _num(vs["HEIGHT"]) / 100.0
    w_kg = _num(vs["WEIGHT"])
    vs["BMI"] = w_kg / np.where(h_m > 0.5, h_m ** 2, np.nan)
    wt_s = _base_fu_stats_safe(vs, "VSTESTDAY", "WEIGHT", "wt", base_max=0, fu_min=28)
    wt_s["wt_pct_chg"] = (wt_s["wt_last"] - wt_s["wt_base"]) / np.where(wt_s["wt_base"] > 20, wt_s["wt_base"], np.nan)
    core = core.merge(wt_s[[ID, "wt_base", "wt_pct_chg"]], on=ID, how="left")

    bmi_s = _base_fu_stats_safe(vs, "VSTESTDAY", "BMI", "bmi", base_max=0, fu_min=28)
    core = core.merge(bmi_s[[ID, "bmi_base", "bmi_delta"]], on=ID, how="left")

    for col, pfx in [("SYSBP", "sbp"), ("DIABP", "dbp"), ("HRTRATE", "hr")]:
        st = _base_fu_stats_safe(vs, "VSTESTDAY", col, pfx, base_max=0, fu_min=28)
        core = core.merge(st[[ID, f"{pfx}_base", f"{pfx}_last", f"{pfx}_delta"]], on=ID, how="left")
    core["pp_base"] = core["sbp_base"] - core["dbp_base"]

    ecg = a_s["ECG"].copy()
    qt_s = _base_fu_stats_safe(ecg, "ECGDAY", "QTCFTIME", "qtcf", base_max=0, fu_min=14)
    eghr_s = _base_fu_stats_safe(ecg, "ECGDAY", "EGHEARTRAT", "eghr", base_max=0, fu_min=14)
    ecg["QTINTERCAT"] = _num(ecg["QTINTERCAT"])
    qtcat = (ecg.groupby(ID)["QTINTERCAT"].max().rename("qtcat_max").reset_index()
             if len(ecg) else pd.DataFrame(columns=[ID, "qtcat_max"]))
    core = (core
            .merge(qt_s[[ID, "qtcf_base", "qtcf_delta"]], on=ID, how="left")
            .merge(eghr_s[[ID, "eghr_base", "eghr_delta"]], on=ID, how="left")
            .merge(qtcat, on=ID, how="left"))

    qs1 = a_s["QS1"].copy()
    qs1["W1"] = -_num(qs1["SCORE1"])
    qs1["W2"] = -_num(qs1["SCORE2"])
    qs1["W3"] = _num(qs1["SCORE3"])
    qs1["Q1_COMP"] = qs1[["W1", "W2", "W3"]].mean(axis=1)
    for col, pfx in [("W1", "qs_w1"), ("W2", "qs_w2"), ("W3", "qs_w3"), ("Q1_COMP", "qs1_comp")]:
        st = _base_fu_stats_safe(qs1, "QSDAY", col, pfx, base_max=14, fu_min=28)
        core = core.merge(st[[ID, f"{pfx}_mean", f"{pfx}_delta"]], on=ID, how="left")

    qs2 = a_s["QS2"].copy()
    qs2["W4"] = _num(qs2["SCORE4"])
    qs2["W5"] = -_num(qs2["SCORE5"])
    qs2["Q2_COMP"] = qs2[["W4", "W5"]].mean(axis=1)
    for col, pfx in [("W4", "qs_w4"), ("W5", "qs_w5"), ("Q2_COMP", "qs2_comp")]:
        st = _base_fu_stats_safe(qs2, "QSDAY", col, pfx, base_max=14, fu_min=28)
        core = core.merge(st[[ID, f"{pfx}_mean", f"{pfx}_delta"]], on=ID, how="left")

    # Coarse binary prior-history flags ONLY (zero timing gaps, zero drug class/setting details!)
    pmed = a_s["PriorMED"].copy()
    if len(pmed):
        pmed["is_prog"] = ((_num(pmed["PTMEDREAS"]) == 1) | (_num(pmed["PTMEDBRESP"]) == 4)).astype(float)
        pm_any = set(pmed[ID].values)
        pm_prog = set(pmed.loc[pmed["is_prog"] > 0, ID].values)
        core["pmed_any"] = pd.Series(ids).isin(pm_any).astype(float).values
        core["pmed_prior_prog"] = pd.Series(ids).isin(pm_prog).astype(float).values
    else:
        core["pmed_any"] = 0.0
        core["pmed_prior_prog"] = 0.0

    prad = a_s["PriorRAD"]
    core["prad_any"] = pd.Series(ids).isin(set(prad[ID].values)).astype(float).values if len(prad) else 0.0
    psur = a_s["PriorSUR"]
    core["psur_any"] = pd.Series(ids).isin(set(psur[ID].values)).astype(float).values if len(psur) else 0.0

    X = core.reindex(columns=V6_FEATURE_COLS).apply(pd.to_numeric, errors="coerce").astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    X.index = np.arange(len(main_df))
    return X


def prep_safe_linear(X_tr, X_va_list, clip_z=4.0):
    """Scale ONLY continuous columns (nunique > 3); keep binary/low-card columns in centered
    raw scale so rare binary flags are NEVER amplified to 4-5 sigma.
    """
    cols = list(X_tr.columns)
    A = np.zeros((len(X_tr), len(cols)), dtype=float)
    B = [np.zeros((len(xv), len(cols)), dtype=float) for xv in X_va_list]
    for j, c in enumerate(cols):
        tr_v = X_tr[c].values.astype(float)
        ok = np.isfinite(tr_v)
        if ok.sum() < 5:
            continue
        med = float(np.median(tr_v[ok]))
        tr_f = np.where(ok, tr_v, med)
        if len(np.unique(tr_v[ok])) <= 3:
            A[:, j] = tr_f - med
            for i, xv in enumerate(X_va_list):
                v = xv[c].values.astype(float)
                B[i][:, j] = np.where(np.isfinite(v), v, med) - med
        else:
            mu, sd = float(tr_f.mean()), float(tr_f.std())
            sd = sd if sd > 1e-8 else 1.0
            A[:, j] = np.clip((tr_f - mu) / sd, -clip_z, clip_z)
            for i, xv in enumerate(X_va_list):
                v = xv[c].values.astype(float)
                v = np.where(np.isfinite(v), v, med)
                B[i][:, j] = np.clip((v - mu) / sd, -clip_z, clip_z)
    return A, B


def cox_l2_fit(X, T, E, penalizer=1.0):
    X = np.asarray(X, dtype=float)
    T = np.asarray(T, dtype=float)
    E = np.asarray(E, dtype=int)
    n, p = X.shape
    order = np.argsort(T, kind="mergesort")
    Xs, Ts, Es = X[order], T[order], E[order]
    starts = np.r_[0, np.where(np.diff(Ts) != 0)[0] + 1]
    ev_w = np.add.reduceat(Es.astype(float), starts)
    ev_wx = np.add.reduceat(Es[:, None].astype(float) * Xs, starts, axis=0)
    has_ev = ev_w > 0
    ev_wx_sum = ev_wx[has_ev].sum(axis=0)
    pen = n * penalizer
    inv_n = 1.0 / n

    def fg(beta):
        eta = np.clip(Xs @ beta, -30.0, 30.0)
        mx = eta.max()
        we = np.exp(eta - mx)
        S0 = np.cumsum(we[::-1])[::-1]
        S1 = np.cumsum((we[:, None] * Xs)[::-1], axis=0)[::-1]
        S0g = S0[starts[has_ev]]
        S1g = S1[starts[has_ev]]
        ll = float(ev_wx_sum @ beta) - float(np.sum(ev_w[has_ev] * (np.log(S0g) + mx)))
        grad = ev_wx_sum - (ev_w[has_ev, None] * (S1g / S0g[:, None])).sum(axis=0)
        return (-ll + 0.5 * pen * float(beta @ beta)) * inv_n, (-grad + pen * beta) * inv_n

    res = minimize(fg, np.zeros(p), method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-11})
    return res.x


def fit_pairwise_exact(A_tr, T_tr, E_tr, B_va_list, lam=0.8):
    n, p = A_tr.shape
    ev = np.where(E_tr == 1)[0]
    M = ((T_tr[None, :] > T_tr[ev, None]) | ((T_tr[None, :] == T_tr[ev, None]) & (E_tr[None, :] == 0))).astype(float)
    inv_P = 1.0 / max(float(M.sum()), 1.0)

    def lg(beta):
        s = A_tr @ beta
        D = s[ev, None] - s[None, :]
        loss = inv_P * float(np.sum(M * np.logaddexp(0.0, -D))) + 0.5 * lam * float(beta @ beta)
        Q = M * expit(-D) * inv_P
        ds = np.zeros(n, dtype=float)
        np.add.at(ds, ev, -Q.sum(axis=1))
        ds += Q.sum(axis=0)
        return loss, A_tr.T @ ds + lam * beta

    res = minimize(lg, np.zeros(p), method="L-BFGS-B", jac=True, options={"maxiter": 80, "ftol": 1e-8})
    return [B @ res.x for B in B_va_list]


def fit_lgb_breslow_cox(X_tr, T_tr, E_tr, X_va_list, seed=42):
    T, E = np.asarray(T_tr, dtype=float), np.asarray(E_tr, dtype=int)
    order = np.argsort(T, kind="mergesort")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(T))
    Ts, Es = T[order], E[order]
    starts = np.r_[0, np.where(np.diff(Ts) != 0)[0] + 1]
    ev_c = np.add.reduceat(Es.astype(float), starts)
    has_ev = ev_c > 0
    grp_of_row = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(T)]))

    def obj(preds, _data):
        eta = np.clip(preds[order], -20.0, 20.0)
        r = np.exp(eta - eta.max())
        S0g = np.cumsum(r[::-1])[::-1][starts]
        A = np.cumsum(np.where(has_ev, ev_c / S0g, 0.0))[grp_of_row]
        B = np.cumsum(np.where(has_ev, ev_c / (S0g * S0g), 0.0))[grp_of_row]
        return (r * A - Es)[inv_order], np.maximum(r * A - (r * r) * B, 1e-6)[inv_order]

    bst = lgb.train({
        "objective": obj, "learning_rate": 0.02, "num_leaves": 4, "max_depth": 2,
        "min_child_samples": 30, "subsample": 0.75, "subsample_freq": 1,
        "colsample_bytree": 0.5, "reg_alpha": 2.0, "reg_lambda": 12.0,
        "seed": seed, "n_jobs": 4, "verbose": -1,
    }, lgb.Dataset(X_tr, label=T, free_raw_data=False), num_boost_round=200)
    return [bst.predict(xv) for xv in X_va_list]


def fit_v6_fold(X_tr, T_tr, E_tr, X_va_list, seed=42):
    A_tr, B_vas = prep_safe_linear(X_tr, X_va_list)
    y_cox = np.where(E_tr == 1, T_tr, -T_tr)
    y_lo = T_tr.copy()
    y_hi = np.where(E_tr == 1, T_tr, np.inf)
    y_cb = np.column_stack([T_tr, np.where(E_tr == 1, T_tr, -1.0)])

    out = {}
    beta = cox_l2_fit(A_tr, T_tr, E_tr, penalizer=0.8)
    out["cox_l2"] = [B @ beta for B in B_vas]
    out["pw_l2"] = fit_pairwise_exact(A_tr, T_tr, E_tr, B_vas, lam=0.8)

    dm_tr = xgb.DMatrix(X_tr, label=y_cox)
    xm_cox = xgb.train({
        "objective": "survival:cox", "learning_rate": 0.02, "max_depth": 2,
        "min_child_weight": 20, "subsample": 0.75, "colsample_bytree": 0.5,
        "reg_alpha": 2.0, "reg_lambda": 12.0, "seed": seed, "nthread": 4, "verbosity": 0,
    }, dm_tr, num_boost_round=220)
    out["xgb_cox"] = [xm_cox.predict(xgb.DMatrix(xv)) for xv in X_va_list]

    dm_aft = xgb.DMatrix(X_tr)
    dm_aft.set_float_info("label_lower_bound", y_lo)
    dm_aft.set_float_info("label_upper_bound", y_hi)
    xm_aft = xgb.train({
        "objective": "survival:aft", "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 1.2, "learning_rate": 0.02, "max_depth": 2,
        "min_child_weight": 20, "subsample": 0.75, "colsample_bytree": 0.5,
        "reg_alpha": 2.0, "reg_lambda": 12.0, "seed": seed, "nthread": 4, "verbosity": 0,
    }, dm_aft, num_boost_round=220)
    out["xgb_aft"] = [-xm_aft.predict(xgb.DMatrix(xv)) for xv in X_va_list]

    out["lgb_cox"] = fit_lgb_breslow_cox(X_tr, T_tr, E_tr, X_va_list, seed=seed)

    cb_cox = CatBoostRegressor(
        loss_function="Cox", iterations=360, learning_rate=0.025, depth=3,
        l2_leaf_reg=18.0, subsample=0.75, rsm=0.5, random_seed=seed, thread_count=4, verbose=False
    ).fit(X_tr, y_cox, verbose=False)
    out["cb_cox"] = [cb_cox.predict(xv) for xv in X_va_list]

    cb_aft = CatBoostRegressor(
        loss_function="SurvivalAft:dist=Normal;scale=1.2", iterations=360, learning_rate=0.025,
        depth=3, l2_leaf_reg=20.0, subsample=0.75, rsm=0.5, random_seed=seed + 100, thread_count=4, verbose=False
    ).fit(X_tr, y_cb, verbose=False)
    out["cb_aft"] = [-cb_aft.predict(xv) for xv in X_va_list]

    return out


def run_submission():
    t0 = time.time()
    train_raw, aux_raw = load_raw_data()
    test_raw, aux_test = load_test_data()

    T = train_raw["PROGRESSDAY"].values.astype(float)
    E = train_raw["PROGRESS"].values.astype(int)
    rct_mask = get_rct_proxy_mask(train_raw, aux_raw)
    splits = get_15fold_splits(train_raw)
    nf = len(splits)

    X_tr_all = build_v6_features(train_raw, aux_raw)
    X_te_all = build_v6_features(test_raw, aux_test)
    assert list(X_tr_all.columns) == list(X_te_all.columns) == V6_FEATURE_COLS

    st_te = _num(test_raw["STUDYTYPE"]).fillna(2).astype(int).values if "STUDYTYPE" in test_raw.columns else np.full(len(test_raw), 2, dtype=int)
    print(
        f"v6_minimal_clinical | train={len(train_raw)} test={len(test_raw)} "
        f"features={X_tr_all.shape[1]} folds={nf} "
        f"test STUDYTYPE counts={dict(zip(*np.unique(st_te, return_counts=True)))}",
        flush=True,
    )

    model_names = list(V6_WEIGHTS.keys())
    oof_fold = {m: [] for m in model_names}
    oof = {m: np.zeros(len(train_raw), dtype=float) for m in model_names}
    oof_cnt = np.zeros(len(train_raw), dtype=float)
    te_fold = {m: [] for m in model_names}

    for f, (tr_idx, va_idx) in enumerate(splits):
        tf = time.time()
        fp = fit_v6_fold(X_tr_all.iloc[tr_idx], T[tr_idx], E[tr_idx], [X_tr_all.iloc[va_idx], X_te_all], seed=42 + f)
        for m in model_names:
            va_p = np.asarray(fp[m][0], dtype=float)
            te_p = np.asarray(fp[m][1], dtype=float)
            assert len(va_p) == len(va_idx) and len(te_p) == len(test_raw), m
            assert np.isfinite(va_p).all() and np.isfinite(te_p).all(), f"non-finite in {m}"
            oof_fold[m].append(va_p)
            oof[m][va_idx] += to_gauss(va_p)
            te_fold[m].append(cohort_gauss(te_p, st_te))
        oof_cnt[va_idx] += 1.0
        print(f"fold {f+1:2d}/{nf} done in {time.time()-tf:.1f}s (elapsed {time.time()-t0:.0f}s)", flush=True)

    assert (oof_cnt == 3).all()
    for m in model_names:
        oof[m] /= oof_cnt

    v6_fold = [sum(V6_WEIGHTS[m] * to_gauss(oof_fold[m][f]) for m in model_names) for f in range(nf)]
    c_all = [harrell_c_index(T[vi], v6_fold[f], E[vi]) for f, (_, vi) in enumerate(splits)]
    c_rct = [harrell_c_index(T[vi][rct_mask[vi]], v6_fold[f][rct_mask[vi]], E[vi][rct_mask[vi]]) for f, (_, vi) in enumerate(splits)]
    v6_oof = sum(V6_WEIGHTS[m] * to_gauss(oof[m]) for m in model_names)
    pooled_all = harrell_c_index(T, v6_oof, E)
    pooled_rct = harrell_c_index(T[rct_mask], v6_oof[rct_mask], E[rct_mask])

    print(
        f"\n=== {nf}-fold OOF ===\n"
        f"  v6_minimal_clinical | CV_all={np.mean(c_all):.4f}+-{np.std(c_all):.4f} "
        f"| CV_rct_proxy={np.mean(c_rct):.4f}+-{np.std(c_rct):.4f} "
        f"| pooled_oof={pooled_all:.4f} (rct={pooled_rct:.4f})",
        flush=True,
    )
    assert pooled_all > 0.58, f"v6 sign check failed (C={pooled_all:.4f})"

    comp = {m: np.mean(te_fold[m], axis=0) for m in model_names}
    final = np.zeros(len(test_raw), dtype=float)
    for m, w in V6_WEIGHTS.items():
        final += w * cohort_gauss(comp[m], st_te)
    final = np.asarray(final, dtype=float)

    sub = pd.DataFrame({ID: test_raw[ID].astype(str).values, "prediction": final})
    ss_path = DATA_DIR / "sample_submission.csv"
    if ss_path.is_file():
        sample = pd.read_csv(ss_path, dtype={ID: str})
        assert len(sample) == len(sub), (len(sample), len(sub))
        if not (sample[ID].values == sub[ID].values).all():
            mp = dict(zip(sub[ID], sub["prediction"]))
            sub = pd.DataFrame({ID: sample[ID].values, "prediction": [mp[u] for u in sample[ID]]})
    assert list(sub.columns) == [ID, "prediction"]
    assert len(sub) == len(test_raw)
    assert np.isfinite(sub["prediction"].values).all()
    sub.to_csv(OUT / "submission.csv", index=False)

    print("\n=== submission.csv ===")
    print("shape", sub.shape, flush=True)
    print(sub.head(10).to_string(), flush=True)
    for s in np.unique(st_te):
        ps = final[st_te == s]
        print(f"  STUDYTYPE={s}: n={len(ps)} std={ps.std():.4f} min={ps.min():.4f} max={ps.max():.4f}", flush=True)

    with open(OUT / "sub_report.json", "w") as fp:
        json.dump({
            "version": "v6_minimal_clinical",
            "features": len(V6_FEATURE_COLS),
            "weights": V6_WEIGHTS,
            "oof": {
                "CV_all": float(np.mean(c_all)), "CV_all_std": float(np.std(c_all)),
                "CV_rct_proxy": float(np.mean(c_rct)), "CV_rct_proxy_std": float(np.std(c_rct)),
                "pooled_oof": float(pooled_all), "pooled_oof_rct": float(pooled_rct),
            },
            "runtime_sec": round(time.time() - T_START, 1),
        }, fp, indent=2)
    print(f"total runtime {time.time()-T_START:.0f}s", flush=True)


if __name__ == "__main__":
    run_submission()
