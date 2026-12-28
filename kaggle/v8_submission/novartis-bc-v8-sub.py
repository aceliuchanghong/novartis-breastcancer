"""Novartis BC v8: Strictly Rule-C(13)(c)-Compliant, Protocol-Pruned Dual-View 25-Fold Ensemble.

Self-contained offline Kaggle CPU script (zero xgboost, zero lifelines, zero internet, ~4-6 min for 25 folds).

Design principles (validated on 15-fold matched CV + 25-fold full CV + 6-split Zero-Shot LOSO + Label-Shuffle):
  1. 100% Rule C(13)(c) Compliant:
     - ZERO guessed semantic meanings on masked columns (METALOC1-6, RECSTATUS1-3, THERAPY1-5, PTMEDNAM1-5, SCORE1-5).
     - All masked codes are aggregated and interacted strictly symmetrically across every code index (1..6, 1..5, 1..3),
       with all effects learned exclusively from train.csv.
     - ZERO manual time-band cutoffs (no 1-3y / inv_u / >10y), ZERO lit_risk_score, ZERO hand-coded priors.
  2. Protocol-Shift-Pruned Dual-View Features (S2=107 cols / S5=90 cols, empty-table safe):
     - S2 (107 cols): removes 13 protocol-dependent columns vs v7 (AEACNRIB, SAECOUNT, CTCCOUNT, MHCOUNT, CMCOUNT,
       all ECG features incl. ECG fallback inside shock_mean, and PriorRAD setting flags prad_set_1..3).
       Retains clean universal timing, ECOG, VS, symmetric masked aggregates/interactions, and QS1/QS2.
     - S5 (90 cols): subset of S2 further dropping all 10 QS1/QS2 cols and 7 low-signal/near-constant cols
       (MENOSTAT, STAGEBSL, META, LOC, psur_resid_pos, pmed_prior_resp, n_therapies) to immunize GBDT trees
       against cohort protocol/missingness shift while preserving Registry QS signal inside Smooth + ExtraTrees views.
  3. Safe Floor-SD Preprocessing & Fold-Fit B-Splines:
     - Continuous cols (nunique > 3): fold-fit Rank-Gauss (missing -> 0.0).
     - Binary/low-card cols (nunique <= 3): median-imputed & scaled by max(sd, 0.30), clipped [-3.5, 3.5].
     - Quadratic B-splines fit strictly inside each fold on 5 documented continuous timing cols.
  4. Truly Balanced 50% Tree / 50% Smooth Survival Ensemble (12 models, 5x5 = 25 folds):
     - 6 Smooth/NN models on S2 (50%): Block-Dropout Spline CoxPH, Exact All-Pairs Spline Ranker,
       Exact Censored Parametric Spline AFT (Log-Logistic + Log-Normal), Multi-Horizon IPCW Logistic,
       Bagged L2 Cox MLP, Vectorized Jackknife RMST RidgeCV.
     - 6 Tree models (50%): 5 GBDT on S5 (CatBoost 3-Dist SurvivalAft, CIBMTR Factorized+KM CatBoost,
       CatBoost Censoring-Weighted Discrete Hazard, CIBMTR Factorized+KM LightGBM,
       LightGBM Censoring-Weighted Discrete Hazard) + ExtraTrees RMST+KM on S2.
     - Within-STUDYTYPE Gaussian rank normalization on test predictions.
"""
import glob
import json
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
T_START = time.time()

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer

OUT = Path("/kaggle/working") if os.path.isdir("/kaggle/working") else Path(".")
SEEDS = [42, 1024, 2026, 777, 31415]
N_SPLITS = 5
# ECG is loaded strictly for get_rct_proxy_mask() evaluation consistency; build_v8_features() never reads ECG.
AUX_NAMES = ["ECG", "ECOG", "PriorMED", "PriorRAD", "PriorSUR", "QS1", "QS2", "VS"]
ID = "USUBJID"
YEAR = 365.25

SMOOTH_MODELS = ["spline_cox_drop", "spline_pw", "spline_aft", "ipcw_lr", "cox_mlp", "spline_rmst"]
TREE_MODELS = ["cb_aft_3d", "cibmtr_cb", "cb_disc", "lgb_cibmtr", "lgb_disc", "et_rmst_km"]
ALL_MODELS = SMOOTH_MODELS + TREE_MODELS

MAIN_REQUIRED_COLS = [
    "AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
    "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
    "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
    "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4",
    "HISTGRAD", "STAGEINITDAY", "STUDYTYPE",
]

AUX_REQUIRED_COLS = {
    "ECOG": ["USUBJID", "ECOGDAY", "ECOG"],
    "VS": ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"],
    "QS1": ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"],
    "QS2": ["USUBJID", "QSDAY", "SCORE4", "SCORE5"],
    "PriorMED": ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"],
    "PriorRAD": ["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"],
    "PriorSUR": ["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"],
}

DROP_QS_LOW = {
    "MENOSTAT", "STAGEBSL", "META", "LOC",
    "psur_resid_pos", "pmed_prior_resp", "n_therapies",
}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _rec(days_ago, tau):
    arr = np.asarray(days_ago, dtype=float)
    ok = np.isfinite(arr) & (arr >= 0.0)
    return np.where(ok, 1.0 / (1.0 + np.where(ok, arr, 0.0) / float(tau)), 0.0)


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


def get_cv_splits(train, seeds=SEEDS):
    t_q = pd.qcut(train["PROGRESSDAY"].values, q=4, labels=False, duplicates="drop")
    strata = train["PROGRESS"].values.astype(int) * 4 + np.asarray(t_q, dtype=int)
    splits = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for tr_idx, va_idx in skf.split(train, strata):
            splits.append((tr_idx, va_idx))
    return splits


# ==================== Rule-C(13)(c)-Compliant Dual-View Feature Builder ====================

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


def build_v8_features(main_df, aux_dict, ref_cols_s2=None, ref_cols_s5=None):
    """Build Dual-View strictly Rule-C(13)(c)-compliant feature matrices:
    - X_s2 (107 cols): protocol-shift-pruned (no AE/SAE/CTC/MH/CM/ECG/prad_set_1..3), keeps QS1/QS2.
    - X_s5 (90 cols): subset of X_s2 further dropping all 10 QS cols and 7 low-signal cols.
    """
    m_s, a_s = sanitize_inputs(main_df, aux_dict)
    # Documented universal data cleaning only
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
    F = pd.DataFrame({ID: ids})

    # 1. Main table (masked columns treated symmetrically as numbered codes; omits AEACNRIB/SAE/CTC/MH/CM)
    for c in [
        "AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
        "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
        "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
        "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4",
    ]:
        F[c] = _num(m_s[c]).values

    F["n_meta_sites"] = F[[f"METALOC{i}" for i in range(1, 7)]].fillna(0).sum(axis=1)
    F["n_rec_pos"] = (F[[f"RECSTATUS{i}" for i in range(1, 4)]] == 1).sum(axis=1).astype(float)
    F["n_rec_neg"] = (F[[f"RECSTATUS{i}" for i in range(1, 4)]] == 0).sum(axis=1).astype(float)
    F["n_therapies"] = F[[f"THERAPY{i}" for i in range(1, 5)]].fillna(0).sum(axis=1)

    hg_v = _num(m_s["HISTGRAD"]).values.astype(float)
    F["grade_unknown"] = ((hg_v == 99.0) | np.isnan(hg_v)).astype(float)
    F["HISTGRAD_clean"] = np.where(hg_v == 99.0, np.nan, hg_v)

    stage = _num(m_s["STAGEINIT"]).values.astype(float)
    dx_ago = np.clip(-_num(m_s["STAGEINITDAY"]).values.astype(float), 0.0, None)
    F["is_recurrent"] = np.where(np.isfinite(stage), (stage < 8.0).astype(float), np.nan)
    F["de_novo_stage8"] = (stage == 8.0).astype(float)
    F["log_elapsed_diag"] = np.log1p(dx_ago / YEAR)
    F["rec_dx_decay_365"] = np.where(stage < 8.0, _rec(dx_ago, 365.0), 0.0)
    F["rec_dx_decay_1095"] = np.where(stage < 8.0, _rec(dx_ago, 1095.0), 0.0)

    # 2. ECOG
    ecog = a_s["ECOG"].copy()
    ecog_s = _base_fu_stats_safe(ecog, "ECOGDAY", "ECOG", "ecog", base_max=0, fu_min=28)
    ecog["ECOG"] = _num(ecog["ECOG"])
    ecog_w = (ecog.groupby(ID)["ECOG"].max().rename("ecog_worst").reset_index()
              if len(ecog) else pd.DataFrame(columns=[ID, "ecog_worst"]))
    F = F.merge(ecog_s[[ID, "ecog_base", "ecog_last", "ecog_delta"]], on=ID, how="left").merge(ecog_w, on=ID, how="left")
    F["ecog_worsened"] = (F["ecog_delta"] > 0).astype(float)

    # 3. VS (de-duplicated summaries; 100% ECG-free shock_mean)
    vs = a_s["VS"].copy()
    for c in ["VSTESTDAY", "WEIGHT", "HEIGHT", "HRTRATE", "SYSBP", "DIABP"]:
        vs[c] = _num(vs[c])
    h_m = vs["HEIGHT"] / 100.0
    vs["BMI"] = vs["WEIGHT"] / np.where(h_m > 0.5, h_m ** 2, np.nan)
    wt_s = _base_fu_stats_safe(vs, "VSTESTDAY", "WEIGHT", "wt", base_max=0, fu_min=28)
    wt_s["wt_pct_chg"] = ((wt_s["wt_last"] - wt_s["wt_base"]) / np.where(wt_s["wt_base"] > 20, wt_s["wt_base"], np.nan)).clip(-0.3, 0.3)
    bmi_s = _base_fu_stats_safe(vs, "VSTESTDAY", "BMI", "bmi", base_max=0, fu_min=28)
    sbp_s = _base_fu_stats_safe(vs, "VSTESTDAY", "SYSBP", "sbp", base_max=0, fu_min=28)
    dbp_s = _base_fu_stats_safe(vs, "VSTESTDAY", "DIABP", "dbp", base_max=0, fu_min=28)
    hr_s = _base_fu_stats_safe(vs, "VSTESTDAY", "HRTRATE", "hr", base_max=0, fu_min=28)
    F = (F
         .merge(wt_s[[ID, "wt_base", "wt_pct_chg"]], on=ID, how="left")
         .merge(bmi_s[[ID, "bmi_base", "bmi_last"]], on=ID, how="left")
         .merge(sbp_s[[ID, "sbp_mean"]], on=ID, how="left")
         .merge(dbp_s[[ID, "dbp_mean"]], on=ID, how="left")
         .merge(hr_s[[ID, "hr_mean"]], on=ID, how="left"))
    F["pp_mean"] = F["sbp_mean"] - F["dbp_mean"]
    F["shock_mean"] = F["hr_mean"] / F["sbp_mean"].where(F["sbp_mean"] > 50.0)

    # 4. QS1 & QS2 (raw SCORE1..5 base & mean, no guessed sign inversions; kept in S2 only)
    qs1 = a_s["QS1"].copy()
    for col, pfx in [("SCORE1", "qs1_s1"), ("SCORE2", "qs1_s2"), ("SCORE3", "qs1_s3")]:
        st = _base_fu_stats_safe(qs1, "QSDAY", col, pfx, base_max=14, fu_min=28)
        F = F.merge(st[[ID, f"{pfx}_base", f"{pfx}_mean"]], on=ID, how="left")
    qs2 = a_s["QS2"].copy()
    for col, pfx in [("SCORE4", "qs2_s4"), ("SCORE5", "qs2_s5")]:
        st = _base_fu_stats_safe(qs2, "QSDAY", col, pfx, base_max=14, fu_min=28)
        F = F.merge(st[[ID, f"{pfx}_base", f"{pfx}_mean"]], on=ID, how="left")

    # 5. PriorMED (symmetric over codes 1..5 & settings 1..3 + smooth recency)
    pmed = a_s["PriorMED"].copy()
    for c in ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]:
        pmed[c] = _num(pmed[c])
    if len(pmed):
        pmed["is_prog"] = ((pmed["PTMEDREAS"] == 1) | (pmed["PTMEDBRESP"] == 4)).astype(float)
        pmed["is_resp"] = pmed["PTMEDBRESP"].isin([1, 2]).astype(float)
        g = pmed.groupby(ID, sort=False)
        pm = pd.DataFrame(index=g.size().index)
        pm["pmed_n"] = g.size().astype(float)
        pm["pmed_nclass"] = g["PTMEDNAM"].nunique().astype(float)
        for k in range(1, 6):
            pm[f"pmed_nam_{k}"] = (pmed["PTMEDNAM"] == k).groupby(pmed[ID]).sum().astype(float)
            sub_k = pmed[pmed["PTMEDNAM"] == k]
            ago_k = (-sub_k.groupby(ID)["PTMEDSTARTDAY"].max()).reindex(pm.index)
            pm[f"pmed_nam_{k}_rec"] = _rec(ago_k.values, 730.0)
        for k in (1, 2, 3):
            pm[f"pmed_set_{k}"] = (pmed["PTMEDSET"] == k).groupby(pmed[ID]).sum().astype(float)
        end = pmed["PTMEDENDDAY"]
        pm["pmed_ongoing"] = (end.isna() | (end > 0)).groupby(pmed[ID]).sum().astype(float)
        pm["pmed_prior_prog"] = g["is_prog"].max()
        pm["pmed_prior_resp"] = g["is_resp"].max()
        last_start_ago = (-g["PTMEDSTARTDAY"].max()).values
        last_end_ago = (-g["PTMEDENDDAY"].max()).values
        first_start_ago = (-g["PTMEDSTARTDAY"].min()).values
        pm["pmed_log_last_start"] = np.log1p(np.clip(last_start_ago, 0.0, None) / YEAR)
        pm["pmed_log_last_end"] = np.log1p(np.clip(last_end_ago, 0.0, None) / YEAR)
        pm["pmed_log_first_start"] = np.log1p(np.clip(first_start_ago, 0.0, None) / YEAR)
        pm["pmed_rec_start_365"] = _rec(last_start_ago, 365.0)
        pm["pmed_rec_start_1095"] = _rec(last_start_ago, 1095.0)
        pm["pmed_rec_end_365"] = _rec(last_end_ago, 365.0)
        F = F.merge(pm.reset_index(), on=ID, how="left")
    zero_pmed = (
        ["pmed_n", "pmed_nclass", "pmed_ongoing", "pmed_prior_prog", "pmed_prior_resp",
         "pmed_rec_start_365", "pmed_rec_start_1095", "pmed_rec_end_365"]
        + [f"pmed_nam_{k}" for k in range(1, 6)]
        + [f"pmed_nam_{k}_rec" for k in range(1, 6)]
        + [f"pmed_set_{k}" for k in (1, 2, 3)]
    )
    for c in zero_pmed:
        if c not in F.columns:
            F[c] = 0.0
        F[c] = F[c].fillna(0.0)
    for c in ["pmed_log_last_start", "pmed_log_last_end", "pmed_log_first_start"]:
        if c not in F.columns:
            F[c] = np.nan
    F["pmed_any"] = (F["pmed_n"] > 0).astype(float)

    # 6. PriorRAD (omits protocol-shifted prad_set_1..3)
    prad = a_s["PriorRAD"].copy()
    for c in ["RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET"]:
        prad[c] = _num(prad[c])
    if len(prad):
        g = prad.groupby(ID, sort=False)
        pr = pd.DataFrame(index=g.size().index)
        pr["prad_n"] = g.size().astype(float)
        r_ago = (-g["RADIOSTARTDAY"].max()).values
        pr["prad_log_last_start"] = np.log1p(np.clip(r_ago, 0.0, None) / YEAR)
        pr["prad_rec_730"] = _rec(r_ago, 730.0)
        F = F.merge(pr.reset_index(), on=ID, how="left")
    for c in ["prad_n", "prad_rec_730"]:
        if c not in F.columns:
            F[c] = 0.0
        F[c] = F[c].fillna(0.0)
    if "prad_log_last_start" not in F.columns:
        F["prad_log_last_start"] = np.nan

    # 7. PriorSUR
    psur = a_s["PriorSUR"].copy()
    for c in ["SURGERYDAY", "SURGERYRESIDIS"]:
        psur[c] = _num(psur[c])
    if len(psur):
        g = psur.groupby(ID, sort=False)
        ps = pd.DataFrame(index=g.size().index)
        ps["psur_n"] = g.size().astype(float)
        ps["psur_resid_pos"] = (psur["SURGERYRESIDIS"] == 1).groupby(psur[ID]).max().astype(float)
        s_ago = (-g["SURGERYDAY"].max()).values
        ps["psur_log_last"] = np.log1p(np.clip(s_ago, 0.0, None) / YEAR)
        ps["psur_rec_730"] = _rec(s_ago, 730.0)
        F = F.merge(ps.reset_index(), on=ID, how="left")
    for c in ["psur_n", "psur_resid_pos", "psur_rec_730"]:
        if c not in F.columns:
            F[c] = 0.0
        F[c] = F[c].fillna(0.0)
    if "psur_log_last" not in F.columns:
        F["psur_log_last"] = np.nan

    X = F.drop(columns=[ID]).apply(pd.to_numeric, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    X.index = np.arange(len(main_df))

    # 8. Symmetric generic interactions (identical across ALL METALOC1..6 and RECSTATUS1..3)
    ecog_fill = X["ecog_last"].fillna(0.5)
    grade_fill = X["HISTGRAD_clean"].fillna(2.0)
    pmed_rc = X["pmed_rec_start_365"]
    for k in range(1, 7):
        mk = X[f"METALOC{k}"].fillna(0.0)
        X[f"sym_m{k}_x_ecog"] = mk * (ecog_fill + 0.5)
        X[f"sym_m{k}_x_grade"] = mk * grade_fill
        X[f"sym_m{k}_x_pmrec"] = mk * pmed_rc
    for k in range(1, 4):
        rk = (X[f"RECSTATUS{k}"] == 0).astype(float)
        X[f"sym_r{k}_x_grade"] = rk * grade_fill

    X_s2 = X.reindex(columns=ref_cols_s2) if ref_cols_s2 is not None else X
    if ref_cols_s5 is not None:
        X_s5 = X_s2.reindex(columns=ref_cols_s5)
    else:
        s5_cols = [c for c in X_s2.columns if (not c.startswith("qs")) and (c not in DROP_QS_LOW)]
        X_s5 = X_s2[s5_cols]
    return X_s2, X_s5


# ==================== Safe Preprocessing & Survival Target Transforms ====================

def prep_floor_sd(X_tr, X_va_list, sd_floor=0.30, clip_z=3.5):
    """Continuous cols (nunique > 3): fold-fit Rank-Gauss (missing -> 0.0).
    Binary/low-card cols (nunique <= 3): median-imputed & scaled by max(sd, sd_floor), clipped [-clip_z, clip_z].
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
            mu = float(tr_f.mean())
            sd = max(float(tr_f.std()), sd_floor)
            A[:, j] = np.clip((tr_f - mu) / sd, -clip_z, clip_z)
            for i, xv in enumerate(X_va_list):
                v = xv[c].values.astype(float)
                v = np.where(np.isfinite(v), v, med)
                B[i][:, j] = np.clip((v - mu) / sd, -clip_z, clip_z)
        else:
            sv = np.sort(tr_v[ok])
            m = len(sv)

            def _rg(arr):
                out = np.zeros(len(arr), dtype=float)
                m_ok = np.isfinite(arr)
                if m_ok.any():
                    lo = np.searchsorted(sv, arr[m_ok], side="left")
                    hi = np.searchsorted(sv, arr[m_ok], side="right")
                    u = (0.5 * (lo + hi) + 0.5) / (m + 1.0)
                    out[m_ok] = norm.ppf(np.clip(u, 1e-3, 1.0 - 1e-3))
                return out

            A[:, j] = _rg(tr_v)
            for i, xv in enumerate(X_va_list):
                B[i][:, j] = _rg(xv[c].values.astype(float))
    return A, B, cols


def add_fold_splines(A_tr, B_vas, cols):
    """Fold-fit smooth quadratic B-splines on documented continuous time columns."""
    t_cols = [c for c in ["log_elapsed_diag", "pmed_log_last_start", "pmed_log_last_end",
                          "prad_log_last_start", "psur_log_last"] if c in cols]
    if not t_cols:
        return A_tr, B_vas
    idx = [cols.index(c) for c in t_cols]
    st = SplineTransformer(n_knots=4, degree=2, include_bias=False, extrapolation="constant")
    S_tr = st.fit_transform(A_tr[:, idx])
    mu = S_tr.mean(axis=0)
    sd = np.where(S_tr.std(axis=0) > 1e-6, S_tr.std(axis=0), 1.0)
    Z_tr = np.hstack([A_tr, 0.5 * (S_tr - mu) / sd])
    Z_vas = [np.hstack([B, 0.5 * (st.transform(B[:, idx]) - mu) / sd]) for B in B_vas]
    return Z_tr, Z_vas


def km_censoring_survival(times, events):
    t = np.asarray(times, dtype=float)
    c_ev = 1 - np.asarray(events, dtype=int)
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


def fast_jackknife_rmst(T, E, tau):
    T = np.asarray(T, dtype=float)
    E = np.asarray(E, dtype=int)
    n = len(T)
    u_times, inv = np.unique(T, return_inverse=True)
    lt = u_times < tau
    u = u_times[lt]
    m = len(u)
    if m == 0:
        return np.full(n, float(tau))
    t_bin = np.where(T < tau, inv, m)
    n_at_bin = np.bincount(t_bin, minlength=m + 1)
    d_at_bin = np.bincount(t_bin, weights=E, minlength=m + 1)[:m]
    at_risk = np.cumsum(n_at_bin[::-1])[::-1][:m].astype(float)
    dt = np.diff(np.append(u, tau))
    surv_full = np.cumprod(1.0 - d_at_bin / at_risk)
    full_rmst = float(u[0] + np.dot(surv_full, dt))
    keys = t_bin * 2 + E
    uniq_keys, key_inv = np.unique(keys, return_inverse=True)
    uniq_vals = np.empty(len(uniq_keys), dtype=float)
    for idx, key in enumerate(uniq_keys):
        b, ev = key // 2, key % 2
        ar = at_risk.copy()
        d = d_at_bin.copy()
        ar[:min(b + 1, m)] -= 1.0
        if b < m and ev == 1:
            d[b] -= 1.0
        s = np.cumprod(np.where(ar > 0, 1.0 - d / np.maximum(ar, 1.0), 1.0))
        uniq_vals[idx] = n * full_rmst - (n - 1) * (u[0] + np.dot(s, dt))
    return uniq_vals[key_inv]


def km_survival_target(T, E, event_shift=0.15):
    T = np.asarray(T, dtype=float)
    E = np.asarray(E, dtype=int)
    uniq = np.unique(T)
    surv = np.ones_like(uniq, dtype=float)
    s = 1.0
    for i, ut in enumerate(uniq):
        ar = np.sum(T >= ut)
        d = np.sum((T == ut) & (E == 1))
        if ar > 0:
            s *= (1.0 - d / ar)
        surv[i] = s
    s_t = surv[np.searchsorted(uniq, T, side="left")]
    return np.where(E == 1, s_t + event_shift, s_t * 0.5)


# ==================== 12-Model Balanced Survival Library (Zero XGB / Zero Lifelines) ====================

def cox_l2_fit(X, T, E, W=None, penalizer=1.5):
    X = np.asarray(X, dtype=float)
    T = np.asarray(T, dtype=float)
    E = np.asarray(E, dtype=int)
    n, p = X.shape
    w = np.ones(n) if W is None else np.asarray(W, dtype=float)
    order = np.argsort(T, kind="mergesort")
    Xs, Ts, Es, ws = X[order], T[order], E[order], w[order]
    starts = np.r_[0, np.where(np.diff(Ts) != 0)[0] + 1]
    ev_w = np.add.reduceat(ws * Es, starts)
    ev_wx = np.add.reduceat((ws * Es)[:, None] * Xs, starts, axis=0)
    has_ev = ev_w > 0
    ev_wx_sum = ev_wx[has_ev].sum(axis=0)
    w_tot = float(np.sum(w))
    pen = w_tot * penalizer
    inv_n = 1.0 / w_tot

    def fg(beta):
        eta = np.clip(Xs @ beta, -30.0, 30.0)
        mx = eta.max()
        we = ws * np.exp(eta - mx)
        S0 = np.cumsum(we[::-1])[::-1]
        S1 = np.cumsum((we[:, None] * Xs)[::-1], axis=0)[::-1]
        S0g = S0[starts[has_ev]]
        S1g = S1[starts[has_ev]]
        ll = float(ev_wx_sum @ beta) - float(np.sum(ev_w[has_ev] * (np.log(S0g) + mx)))
        grad = ev_wx_sum - (ev_w[has_ev, None] * (S1g / S0g[:, None])).sum(axis=0)
        return (-ll + 0.5 * pen * float(beta @ beta)) * inv_n, (-grad + pen * beta) * inv_n

    res = minimize(fg, np.zeros(p), method="L-BFGS-B", jac=True,
                   options={"maxiter": 200, "ftol": 1e-11, "gtol": 1e-7})
    return res.x


def fit_pairwise_exact(A_tr, T_tr, E_tr, B_va_list, lam=1.2):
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


def fit_parametric_aft(A_tr, T_tr, E_tr, B_va_list, dist="loglogistic", penalizer=0.5):
    X = np.asarray(A_tr, dtype=float)
    y = np.log(np.clip(np.asarray(T_tr, dtype=float), 1.0, None))
    E = np.asarray(E_tr, dtype=float)
    n, p = X.shape
    inv_n = 1.0 / n

    def fg(theta):
        mu = theta[0]
        log_sig = np.clip(theta[1], -3.0, 2.0)
        sig = np.exp(log_sig)
        inv_sig = 1.0 / sig
        beta = theta[2:]
        z = np.clip((y - mu - X @ beta) * inv_sig, -25.0, 25.0)
        if dist == "loglogistic":
            lp = np.logaddexp(0.0, z)
            p_z = expit(z)
            nll = np.sum(E * (log_sig - z) + (1.0 + E) * lp)
            dnll_dz = (1.0 + E) * p_z - E
            dnll_dlogsig = np.sum(E - dnll_dz * z)
        elif dist == "lognormal":
            c_idx = (E < 0.5)
            nll_e = E * (log_sig + 0.5 * z * z)
            ls_c = np.zeros(n)
            mill = np.zeros(n)
            if c_idx.any():
                zc = z[c_idx]
                lnd = log_ndtr(-zc)
                ls_c[c_idx] = -lnd
                mill[c_idx] = np.exp(np.clip(-0.5 * zc * zc - 0.5 * np.log(2.0 * np.pi) - lnd, -30.0, 20.0))
            nll = np.sum(nll_e + ls_c)
            dnll_dz = E * z + (1.0 - E) * mill
            dnll_dlogsig = np.sum(E - dnll_dz * z)
        else:
            raise ValueError(dist)
        loss = nll * inv_n + 0.5 * penalizer * float(beta @ beta)
        d_mu = -np.sum(dnll_dz) * inv_sig * inv_n
        d_logsig = dnll_dlogsig * inv_n
        d_beta = -(X.T @ dnll_dz) * inv_sig * inv_n + penalizer * beta
        return float(loss), np.concatenate([[d_mu, d_logsig], d_beta])

    init = np.concatenate([[float(np.median(y)), 0.0], np.zeros(p)])
    res = minimize(fg, init, method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-10})
    beta = res.x[2:]
    return [-(B @ beta) for B in B_va_list]


def fit_cox_mlp(X_tr_s, T_tr, E_tr, X_va_s_list, hidden=16, lam=0.14, seed=42, n_bag=4):
    X = np.asarray(X_tr_s, dtype=float)
    T = np.asarray(T_tr, dtype=float)
    E = np.asarray(E_tr, dtype=int)
    n, p = X.shape
    order = np.argsort(T, kind="mergesort")
    Xs, Ts, Es = X[order], T[order], E[order]
    starts = np.r_[0, np.where(np.diff(Ts) != 0)[0] + 1]
    ev_c = np.add.reduceat(Es.astype(float), starts)
    has_ev = ev_c > 0
    grp_of_row = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, n]))
    inv_n = 1.0 / n

    def unpack(theta):
        i1 = p * hidden
        i2 = i1 + hidden
        return theta[:i1].reshape(p, hidden), theta[i1:i2], theta[i2:i2 + hidden]

    def loss_grad(theta):
        W1, b1, W2 = unpack(theta)
        H = np.tanh(Xs @ W1 + b1)
        eta = np.clip(H @ W2, -25.0, 25.0)
        mx = eta.max()
        r = np.exp(eta - mx)
        S0 = np.cumsum(r[::-1])[::-1]
        S0g = S0[starts]
        nll = (-np.dot(Es, eta) + np.sum(ev_c[has_ev] * (np.log(S0g[has_ev]) + mx))) * inv_n
        reg = 0.5 * lam * (np.sum(W1 * W1) + np.sum(W2 * W2))
        A = np.cumsum(np.where(has_ev, ev_c / S0g, 0.0))[grp_of_row]
        d_eta = (r * A - Es) * inv_n
        dW2 = H.T @ d_eta + lam * W2
        dZ = np.outer(d_eta, W2) * (1.0 - H * H)
        return float(nll + reg), np.concatenate([(Xs.T @ dZ + lam * W1).ravel(), dZ.sum(axis=0), dW2])

    preds = [np.zeros(len(b)) for b in X_va_s_list]
    rng = np.random.default_rng(seed)
    n_params = p * hidden + 2 * hidden
    for _ in range(n_bag):
        res = minimize(loss_grad, rng.normal(0.0, 0.05, size=n_params), method="L-BFGS-B", jac=True,
                       options={"maxiter": 120, "ftol": 1e-7})
        W1, b1, W2 = unpack(res.x)
        for i, xv in enumerate(X_va_s_list):
            preds[i] += (np.tanh(xv @ W1 + b1) @ W2) / n_bag
    return preds


def fit_ipcw_lr(A_tr, T_tr, E_tr, B_va_list, C=0.025):
    eval_G = km_censoring_survival(T_tr, E_tr)
    preds = [np.zeros(len(B)) for B in B_va_list]
    used = 0
    for h in (365, 730, 1095, 1460):
        known = ((E_tr == 1) & (T_tr <= h)) | (T_tr > h)
        if known.sum() < 50:
            continue
        yk = ((E_tr[known] == 1) & (T_tr[known] <= h)).astype(int)
        if yk.sum() < 10 or (len(yk) - yk.sum()) < 10:
            continue
        t_eff = np.where(yk == 1, T_tr[known], float(h))
        wk = np.clip(1.0 / eval_G(t_eff), 1.0, 8.0)
        lr = LogisticRegression(C=C, max_iter=300).fit(A_tr[known], yk, sample_weight=wk)
        for i, B in enumerate(B_va_list):
            preds[i] += to_gauss(lr.predict_proba(B)[:, 1])
        used += 1
    return [p / max(used, 1) for p in preds]


def fit_discrete_cb(X_tr, T_tr, E_tr, X_va_list, cuts=(180, 280, 400, 540, 720, 950, 1250, 1650), seed=42):
    edges = np.array([99.0] + list(cuts) + [2200.0], dtype=float)
    widths = np.diff(edges)
    K = len(widths)
    Xv = X_tr.reset_index(drop=True)
    rows, ys, ws, ivs = [], [], [], []
    for k in range(K):
        lo, hi = edges[k], edges[k + 1]
        idx = np.where(T_tr > lo)[0]
        if len(idx) == 0:
            continue
        t_i, e_i = T_tr[idx], E_tr[idx]
        ev = (e_i == 1) & (t_i <= hi)
        cens = (e_i == 0) & (t_i <= hi)
        w_i = np.where(cens, np.clip((t_i - lo) / (hi - lo), 0.05, 1.0), 1.0)
        rows.append(idx); ys.append(ev.astype(int)); ws.append(w_i); ivs.append(np.full(len(idx), k, dtype=int))
    rows, ys, ws, ivs = np.concatenate(rows), np.concatenate(ys), np.concatenate(ws), np.concatenate(ivs)
    XL = Xv.iloc[rows].reset_index(drop=True).copy()
    for k in range(K):
        XL[f"_iv{k}"] = (ivs == k).astype(float)
    XL["_iv_ord"] = ivs.astype(float) / K
    clf = CatBoostClassifier(
        iterations=400, learning_rate=0.025, depth=3, l2_leaf_reg=15.0,
        subsample=0.75, rsm=0.5, random_seed=seed, thread_count=4, verbose=False
    ).fit(XL, ys, sample_weight=ws)
    out = []
    for xv in X_va_list:
        xv = xv.reset_index(drop=True)
        n_v = len(xv)
        H = np.zeros((n_v, K), dtype=float)
        for k in range(K):
            XX = xv.copy()
            for kk in range(K):
                XX[f"_iv{kk}"] = 1.0 if kk == k else 0.0
            XX["_iv_ord"] = float(k) / K
            H[:, k] = clf.predict_proba(XX)[:, 1]
        S = np.cumprod(1.0 - np.clip(H, 0.0, 0.999), axis=1)
        S_prev = np.hstack([np.ones((n_v, 1)), S[:, :-1]])
        out.append(-((0.5 * (S_prev + S)) @ widths))
    return out


def fit_discrete_lgb(X_tr, T_tr, E_tr, X_va_list, cuts=(180, 280, 400, 540, 720, 950, 1250, 1650), seed=42):
    edges = np.array([99.0] + list(cuts) + [2200.0], dtype=float)
    widths = np.diff(edges)
    K = len(widths)
    Xv = X_tr.reset_index(drop=True)
    rows, ys, ws, ivs = [], [], [], []
    for k in range(K):
        lo, hi = edges[k], edges[k + 1]
        idx = np.where(T_tr > lo)[0]
        if len(idx) == 0:
            continue
        t_i, e_i = T_tr[idx], E_tr[idx]
        ev = (e_i == 1) & (t_i <= hi)
        cens = (e_i == 0) & (t_i <= hi)
        w_i = np.where(cens, np.clip((t_i - lo) / (hi - lo), 0.05, 1.0), 1.0)
        rows.append(idx); ys.append(ev.astype(int)); ws.append(w_i); ivs.append(np.full(len(idx), k, dtype=int))
    rows, ys, ws, ivs = np.concatenate(rows), np.concatenate(ys), np.concatenate(ws), np.concatenate(ivs)
    XL = Xv.iloc[rows].reset_index(drop=True).copy()
    XL["_iv_ord"] = ivs.astype(float) / K
    clf = lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.025, num_leaves=6, max_depth=3, min_child_samples=60,
        subsample=0.75, subsample_freq=1, colsample_bytree=0.45, reg_alpha=2.0, reg_lambda=20.0,
        random_state=seed, n_jobs=4, verbose=-1
    ).fit(XL, ys, sample_weight=ws)
    out = []
    for xv in X_va_list:
        xv = xv.reset_index(drop=True)
        n_v = len(xv)
        H = np.zeros((n_v, K), dtype=float)
        for k in range(K):
            XX = xv.copy()
            XX["_iv_ord"] = float(k) / K
            H[:, k] = clf.predict_proba(XX)[:, 1]
        S = np.cumprod(1.0 - np.clip(H, 0.0, 0.999), axis=1)
        S_prev = np.hstack([np.ones((n_v, 1)), S[:, :-1]])
        out.append(-((0.5 * (S_prev + S)) @ widths))
    return out


def fit_cibmtr_factorized(X_tr, T_tr, E_tr, X_va_list, seed=42):
    eval_G = km_censoring_survival(T_tr, E_tr)
    p_ev = [np.zeros(len(xv)) for xv in X_va_list]
    horizons = (365, 730, 1095)
    for h in horizons:
        known = ((E_tr == 1) & (T_tr <= h)) | (T_tr > h)
        yk = ((E_tr[known] == 1) & (T_tr[known] <= h)).astype(int)
        if yk.sum() < 15 or (len(yk) - yk.sum()) < 15:
            continue
        t_eff = np.where(yk == 1, T_tr[known], float(h))
        wk = np.clip(1.0 / eval_G(t_eff), 1.0, 8.0)
        cb_e = CatBoostClassifier(
            iterations=260, learning_rate=0.025, depth=3, l2_leaf_reg=20.0,
            subsample=0.75, rsm=0.5, random_seed=seed + h, thread_count=4, verbose=False
        ).fit(X_tr.iloc[known], yk, sample_weight=wk)
        for i, xv in enumerate(X_va_list):
            p_ev[i] += to_gauss(cb_e.predict_proba(xv)[:, 1]) / len(horizons)

    ev_m = (E_tr == 1)
    y_t = -np.log(np.clip(T_tr[ev_m], 1.0, None))
    cb_t = CatBoostRegressor(
        iterations=280, learning_rate=0.025, depth=3, l2_leaf_reg=25.0,
        subsample=0.75, rsm=0.5, random_seed=seed + 77, thread_count=4, verbose=False
    ).fit(X_tr.iloc[ev_m], y_t, verbose=False)

    y_km = km_survival_target(T_tr, E_tr, event_shift=0.15)
    cb_km = CatBoostRegressor(
        iterations=320, learning_rate=0.025, depth=3, l2_leaf_reg=25.0,
        subsample=0.75, rsm=0.5, random_seed=seed + 177, thread_count=4, verbose=False
    ).fit(X_tr, y_km, verbose=False)

    return [
        0.40 * to_gauss(p_ev[i]) + 0.25 * to_gauss(cb_t.predict(xv)) + 0.35 * to_gauss(cb_km.predict(xv))
        for i, xv in enumerate(X_va_list)
    ]


def fit_lgb_cibmtr(X_tr, T_tr, E_tr, X_va_list, seed=42):
    eval_G = km_censoring_survival(T_tr, E_tr)
    p_ev = [np.zeros(len(xv)) for xv in X_va_list]
    horizons = (365, 730, 1095)
    for h in horizons:
        known = ((E_tr == 1) & (T_tr <= h)) | (T_tr > h)
        yk = ((E_tr[known] == 1) & (T_tr[known] <= h)).astype(int)
        if yk.sum() < 15 or (len(yk) - yk.sum()) < 15:
            continue
        t_eff = np.where(yk == 1, T_tr[known], float(h))
        wk = np.clip(1.0 / eval_G(t_eff), 1.0, 8.0)
        clf = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.025, num_leaves=6, max_depth=3, min_child_samples=35,
            subsample=0.75, subsample_freq=1, colsample_bytree=0.45, reg_alpha=2.0, reg_lambda=20.0,
            random_state=seed + h, n_jobs=4, verbose=-1
        ).fit(X_tr.iloc[known], yk, sample_weight=wk)
        for i, xv in enumerate(X_va_list):
            p_ev[i] += to_gauss(clf.predict_proba(xv)[:, 1]) / len(horizons)

    ev_m = (E_tr == 1)
    y_t = -np.log(np.clip(T_tr[ev_m], 1.0, None))
    reg_t = lgb.LGBMRegressor(
        n_estimators=180, learning_rate=0.025, num_leaves=6, max_depth=3, min_child_samples=25,
        subsample=0.75, subsample_freq=1, colsample_bytree=0.45, reg_alpha=2.0, reg_lambda=20.0,
        random_state=seed + 77, n_jobs=4, verbose=-1
    ).fit(X_tr.iloc[ev_m], y_t)

    y_km = km_survival_target(T_tr, E_tr, event_shift=0.15)
    reg_km = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.025, num_leaves=6, max_depth=3, min_child_samples=35,
        subsample=0.75, subsample_freq=1, colsample_bytree=0.45, reg_alpha=2.0, reg_lambda=20.0,
        random_state=seed + 177, n_jobs=4, verbose=-1
    ).fit(X_tr, y_km)

    return [
        0.40 * to_gauss(p_ev[i]) + 0.25 * to_gauss(reg_t.predict(xv)) + 0.35 * to_gauss(reg_km.predict(xv))
        for i, xv in enumerate(X_va_list)
    ]


def fit_v8_fold(X_tr_s2, X_tr_s5, T_tr, E_tr, va_s2_list, va_s5_list, seed=42):
    A2, B2_list, cols_s2 = prep_floor_sd(X_tr_s2, va_s2_list, sd_floor=0.30, clip_z=3.5)
    Z2_tr, Z2_vas = add_fold_splines(A2, B2_list, cols_s2)
    y_cb = np.column_stack([T_tr, np.where(E_tr == 1, T_tr, -1.0)])

    out = {}
    # === 6 SMOOTH / LINEAR + FOLD-FIT SPLINES ON S2 (107 cols, 50% weight) ===
    rng = np.random.default_rng(seed)
    blocks = [
        [i for i, c in enumerate(cols_s2) if c.startswith("qs")],
        [i for i, c in enumerate(cols_s2) if c.startswith(("sbp", "dbp", "hr", "pp_", "shock"))],
        [i for i, c in enumerate(cols_s2) if c.startswith(("wt_", "bmi_"))],
        [i for i, c in enumerate(cols_s2) if c.startswith("ecog_")],
        [i for i, c in enumerate(cols_s2) if c.startswith("pmed_")],
    ]
    blocks = [b for b in blocks if b]
    n = len(Z2_tr)
    Zp, Tp, Ep, Wp = [Z2_tr], [T_tr], [E_tr], [np.ones(n)]
    for _ in range(2):
        Zd = Z2_tr.copy()
        for blk in blocks:
            m = rng.random(n) < 0.25
            Zd[np.ix_(m, blk)] = 0.0
        Zp.append(Zd); Tp.append(T_tr); Ep.append(E_tr); Wp.append(np.full(n, 0.25))
    b_cox = cox_l2_fit(np.vstack(Zp), np.concatenate(Tp), np.concatenate(Ep), W=np.concatenate(Wp), penalizer=1.8)
    out["spline_cox_drop"] = [zv @ b_cox for zv in Z2_vas]
    out["spline_pw"] = fit_pairwise_exact(Z2_tr, T_tr, E_tr, Z2_vas, lam=1.2)
    p_ll = fit_parametric_aft(Z2_tr, T_tr, E_tr, Z2_vas, dist="loglogistic", penalizer=0.5)
    p_ln = fit_parametric_aft(Z2_tr, T_tr, E_tr, Z2_vas, dist="lognormal", penalizer=0.5)
    out["spline_aft"] = [0.5 * to_gauss(p_ll[i]) + 0.5 * to_gauss(p_ln[i]) for i in range(len(Z2_vas))]
    out["ipcw_lr"] = fit_ipcw_lr(Z2_tr, T_tr, E_tr, Z2_vas, C=0.025)
    out["cox_mlp"] = fit_cox_mlp(Z2_tr, T_tr, E_tr, Z2_vas, hidden=16, lam=0.14, seed=seed + 50, n_bag=4)

    rmst_t = [fast_jackknife_rmst(T_tr, E_tr, tau) for tau in (730.0, 1095.0, 1460.0)]
    p_rm = [np.zeros(len(z)) for z in Z2_vas]
    p_et = [np.zeros(len(b)) for b in B2_list]
    for h_i, y_po in enumerate(rmst_t):
        rd = RidgeCV(alphas=np.logspace(1.0, 4.0, 15)).fit(Z2_tr, y_po)
        for i, z in enumerate(Z2_vas):
            p_rm[i] += to_gauss(-rd.predict(z)) / 3.0
        et = ExtraTreesRegressor(
            n_estimators=220, max_depth=8, min_samples_leaf=14, max_features=0.4,
            random_state=seed + 100 * h_i, n_jobs=4
        ).fit(A2, y_po)
        for i, b in enumerate(B2_list):
            p_et[i] += to_gauss(-et.predict(b)) / 3.0
    out["spline_rmst"] = p_rm

    # === 6 NON-LINEAR SURVIVAL TREES (5 GBDT on S5 90 cols + ET on S2 107 cols, 50% weight) ===
    p_ca = [np.zeros(len(xv)) for xv in va_s5_list]
    for dist, sc, off in [("Normal", 1.2, 0), ("Logistic", 1.2, 100), ("Extreme", 1.0, 200)]:
        cb_a = CatBoostRegressor(
            loss_function=f"SurvivalAft:dist={dist};scale={sc}", iterations=380, learning_rate=0.025,
            depth=3, l2_leaf_reg=22.0, subsample=0.75, rsm=0.45, random_seed=seed + off, thread_count=4, verbose=False
        ).fit(X_tr_s5, y_cb, verbose=False)
        for i, xv in enumerate(va_s5_list):
            p_ca[i] += to_gauss(-cb_a.predict(xv)) / 3.0
    out["cb_aft_3d"] = p_ca
    out["cibmtr_cb"] = fit_cibmtr_factorized(X_tr_s5, T_tr, E_tr, va_s5_list, seed=seed)
    out["cb_disc"] = fit_discrete_cb(X_tr_s5, T_tr, E_tr, va_s5_list, seed=seed)
    out["lgb_cibmtr"] = fit_lgb_cibmtr(X_tr_s5, T_tr, E_tr, va_s5_list, seed=seed)
    out["lgb_disc"] = fit_discrete_lgb(X_tr_s5, T_tr, E_tr, va_s5_list, seed=seed)

    y_km = km_survival_target(T_tr, E_tr)
    et_km = ExtraTreesRegressor(
        n_estimators=260, max_depth=8, min_samples_leaf=14, max_features=0.4,
        random_state=seed + 500, n_jobs=4
    ).fit(A2, y_km)
    out["et_rmst_km"] = [0.6 * to_gauss(p_et[i]) + 0.4 * to_gauss(et_km.predict(B2_list[i])) for i in range(len(B2_list))]

    return out


# ==================== Offline Submission Runner ====================

def _summarize_oof(splits_sub, oof_fold_sub, T, E, rct_mask, n_repeats):
    n = len(T)
    oof_sub = {m: np.zeros(n, dtype=float) for m in ALL_MODELS}
    cnt = np.zeros(n, dtype=float)
    v8_fold, sm_fold, tr_fold = [], [], []
    for f, (_, va_idx) in enumerate(splits_sub):
        sm_f = sum(to_gauss(oof_fold_sub[m][f]) for m in SMOOTH_MODELS) / len(SMOOTH_MODELS)
        tr_f = sum(to_gauss(oof_fold_sub[m][f]) for m in TREE_MODELS) / len(TREE_MODELS)
        sm_fold.append(sm_f)
        tr_fold.append(tr_f)
        v8_fold.append(0.5 * to_gauss(sm_f) + 0.5 * to_gauss(tr_f))
        for m in ALL_MODELS:
            oof_sub[m][va_idx] += to_gauss(oof_fold_sub[m][f])
        cnt[va_idx] += 1.0
    assert (cnt == n_repeats).all(), f"unexpected OOF count distribution: {np.unique(cnt)}"
    for m in ALL_MODELS:
        oof_sub[m] /= cnt

    c_all = [harrell_c_index(T[vi], v8_fold[f], E[vi]) for f, (_, vi) in enumerate(splits_sub)]
    c_rct = [harrell_c_index(T[vi][rct_mask[vi]], v8_fold[f][rct_mask[vi]], E[vi][rct_mask[vi]]) for f, (_, vi) in enumerate(splits_sub)]
    c_tr = [harrell_c_index(T[vi], tr_fold[f], E[vi]) for f, (_, vi) in enumerate(splits_sub)]
    c_sm = [harrell_c_index(T[vi], sm_fold[f], E[vi]) for f, (_, vi) in enumerate(splits_sub)]

    sm_oof = sum(to_gauss(oof_sub[m]) for m in SMOOTH_MODELS) / len(SMOOTH_MODELS)
    tr_oof = sum(to_gauss(oof_sub[m]) for m in TREE_MODELS) / len(TREE_MODELS)
    v8_oof = 0.5 * to_gauss(sm_oof) + 0.5 * to_gauss(tr_oof)
    pooled_all = harrell_c_index(T, v8_oof, E)
    pooled_rct = harrell_c_index(T[rct_mask], v8_oof[rct_mask], E[rct_mask])
    return {
        "CV_all": float(np.mean(c_all)), "CV_all_std": float(np.std(c_all)),
        "CV_rct_proxy": float(np.mean(c_rct)), "CV_rct_proxy_std": float(np.std(c_rct)),
        "pooled_oof": float(pooled_all), "pooled_oof_rct": float(pooled_rct),
        "trees_CV_all": float(np.mean(c_tr)), "smooth_CV_all": float(np.mean(c_sm)),
    }


def run_submission():
    t0 = time.time()
    train_raw, aux_raw = load_raw_data()
    test_raw, aux_test = load_test_data()

    T = train_raw["PROGRESSDAY"].values.astype(float)
    E = train_raw["PROGRESS"].values.astype(int)
    rct_mask = get_rct_proxy_mask(train_raw, aux_raw)
    splits = get_cv_splits(train_raw, seeds=SEEDS)
    nf = len(splits)

    X_tr_s2, X_tr_s5 = build_v8_features(train_raw, aux_raw)
    assert X_tr_s2.shape[1] == 107, f"expected 107 S2 cols, got {X_tr_s2.shape[1]}"
    assert X_tr_s5.shape[1] == 90, f"expected 90 S5 cols, got {X_tr_s5.shape[1]}"
    ref_cols_s2 = list(X_tr_s2.columns)
    ref_cols_s5 = list(X_tr_s5.columns)

    X_te_s2, X_te_s5 = build_v8_features(test_raw, aux_test, ref_cols_s2=ref_cols_s2, ref_cols_s5=ref_cols_s5)
    assert list(X_te_s2.columns) == ref_cols_s2
    assert list(X_te_s5.columns) == ref_cols_s5

    st_te = _num(test_raw["STUDYTYPE"]).fillna(2).astype(int).values if "STUDYTYPE" in test_raw.columns else np.full(len(test_raw), 2, dtype=int)
    print(
        f"v8_dual_view_compliant | train={len(train_raw)} test={len(test_raw)} "
        f"S2={X_tr_s2.shape[1]} S5={X_tr_s5.shape[1]} folds={nf} "
        f"test STUDYTYPE counts={dict(zip(*np.unique(st_te, return_counts=True)))}",
        flush=True,
    )

    oof_fold = {m: [] for m in ALL_MODELS}
    te_fold = {m: [] for m in ALL_MODELS}

    for f, (tr_idx, va_idx) in enumerate(splits):
        tf = time.time()
        fp = fit_v8_fold(
            X_tr_s2.iloc[tr_idx], X_tr_s5.iloc[tr_idx],
            T[tr_idx], E[tr_idx],
            [X_tr_s2.iloc[va_idx], X_te_s2],
            [X_tr_s5.iloc[va_idx], X_te_s5],
            seed=42 + f,
        )
        for m in ALL_MODELS:
            va_p = np.asarray(fp[m][0], dtype=float)
            te_p = np.asarray(fp[m][1], dtype=float)
            assert len(va_p) == len(va_idx) and len(te_p) == len(test_raw), m
            assert np.isfinite(va_p).all() and np.isfinite(te_p).all(), f"non-finite in {m}"
            oof_fold[m].append(va_p)
            te_fold[m].append(cohort_gauss(te_p, st_te))
        print(f"fold {f+1:2d}/{nf} done in {time.time()-tf:.1f}s (elapsed {time.time()-t0:.0f}s)", flush=True)

    # Matched 15-fold OOF (seeds [42, 1024, 2026]) vs v7 + full 25-fold OOF
    n15 = 3 * N_SPLITS
    m15 = _summarize_oof(splits[:n15], {m: oof_fold[m][:n15] for m in ALL_MODELS}, T, E, rct_mask, 3)
    m25 = _summarize_oof(splits, oof_fold, T, E, rct_mask, len(SEEDS))

    print(
        f"\n=== Matched 15-fold OOF (seeds [42, 1024, 2026]) ===\n"
        f"  v8_50_50   | CV_all={m15['CV_all']:.4f}+-{m15['CV_all_std']:.4f} "
        f"| CV_rct_proxy={m15['CV_rct_proxy']:.4f}+-{m15['CV_rct_proxy_std']:.4f} "
        f"| pooled_oof={m15['pooled_oof']:.4f} (rct={m15['pooled_oof_rct']:.4f})\n"
        f"  trees_6avg | CV_all={m15['trees_CV_all']:.4f} | smooth_6avg | CV_all={m15['smooth_CV_all']:.4f}"
        f"\n=== Full {nf}-fold OOF (seeds {SEEDS}) ===\n"
        f"  v8_50_50   | CV_all={m25['CV_all']:.4f}+-{m25['CV_all_std']:.4f} "
        f"| CV_rct_proxy={m25['CV_rct_proxy']:.4f}+-{m25['CV_rct_proxy_std']:.4f} "
        f"| pooled_oof={m25['pooled_oof']:.4f} (rct={m25['pooled_oof_rct']:.4f})\n"
        f"  trees_6avg | CV_all={m25['trees_CV_all']:.4f} | smooth_6avg | CV_all={m25['smooth_CV_all']:.4f}",
        flush=True,
    )
    assert m25["pooled_oof"] > 0.62, f"v8 sign check failed (C={m25['pooled_oof']:.4f})"

    # Combine 25-fold test predictions with within-STUDYTYPE Gaussian rank normalization
    comp = {m: np.mean(te_fold[m], axis=0) for m in ALL_MODELS}
    sm_te = sum(cohort_gauss(comp[m], st_te) for m in SMOOTH_MODELS) / len(SMOOTH_MODELS)
    tr_te = sum(cohort_gauss(comp[m], st_te) for m in TREE_MODELS) / len(TREE_MODELS)
    final = 0.5 * cohort_gauss(sm_te, st_te) + 0.5 * cohort_gauss(tr_te, st_te)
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
    assert np.isfinite(sub["prediction"].values).all(), "non-finite final predictions"
    sub.to_csv(OUT / "submission.csv", index=False)

    print("\n=== submission.csv ===", flush=True)
    print("shape", sub.shape, flush=True)
    print(sub.head(10).to_string(), flush=True)
    for s in np.unique(st_te):
        ps = final[st_te == s]
        print(f"  STUDYTYPE={s}: n={len(ps)} std={ps.std():.4f} min={ps.min():.4f} max={ps.max():.4f}", flush=True)

    with open(OUT / "sub_report.json", "w") as fp:
        json.dump({
            "version": "v8_dual_view_protocol_pruned_25fold",
            "rule_c13c_compliant": True,
            "seeds": SEEDS,
            "folds": nf,
            "features_s2": len(ref_cols_s2),
            "features_s5": len(ref_cols_s5),
            "smooth_models": SMOOTH_MODELS,
            "tree_models": TREE_MODELS,
            "oof_15fold_matched": m15,
            "oof_25fold": m25,
            "runtime_sec": round(time.time() - T_START, 1),
        }, fp, indent=2)
    print(f"total runtime {time.time()-T_START:.0f}s", flush=True)


if __name__ == "__main__":
    run_submission()
