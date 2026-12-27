# Novartis BC: v5 submission (multi-view clinical features + 13-model 6-paradigm survival ensemble).
# Pure offline Kaggle CPU, zero lifelines, zero internet, 15-fold stratified CV.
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
from scipy.special import expit, log_ndtr
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from catboost import CatBoostClassifier, CatBoostRegressor

OUT = Path("/kaggle/working") if os.path.isdir("/kaggle/working") else Path(".")
SEEDS = [42, 1024, 2026]
N_SPLITS = 5
AUX_NAMES = ["ECG", "ECOG", "PriorMED", "PriorRAD", "PriorSUR", "QS1", "QS2", "VS"]
ID = "USUBJID"
YEAR = 365.25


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


# ==================== Inlined v4 prior_block & domain_block ====================

def prior_block(main_df, aux):
    ids = main_df[ID].values
    F = pd.DataFrame(index=pd.Index(ids, name=ID))
    med = aux["PriorMED"].copy()
    for c in ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]:
        if c not in med.columns:
            med[c] = np.nan
        med[c] = _num(med[c])
    if len(med):
        g = med.groupby(ID)
        F["m_nclass"] = g["PTMEDNAM"].nunique()
        for k in range(1, 6):
            F[f"m_cls{k}"] = (med["PTMEDNAM"] == k).groupby(med[ID]).sum()
        for k in (1, 2, 3):
            F[f"m_set{k}"] = (med["PTMEDSET"] == k).groupby(med[ID]).sum()
        F["m_resp_best"] = g["PTMEDBRESP"].min()
        F["m_resp_pd"] = (med["PTMEDBRESP"] == 4).groupby(med[ID]).sum()
        end = med["PTMEDENDDAY"]
        F["m_ongoing"] = (end.isna() | (end > 0)).groupby(med[ID]).sum()
        F["m_last_start_ago"] = -g["PTMEDSTARTDAY"].max()
        F["m_last_end_ago"] = -g["PTMEDENDDAY"].max()
        F["m_first_start_ago"] = -g["PTMEDSTARTDAY"].min()
        endo = med[med["PTMEDNAM"].between(1, 4)]
        chemo = med[med["PTMEDNAM"] == 5]
        F["m_et_n"] = endo.groupby(ID).size()
        F["m_ch_n"] = chemo.groupby(ID).size()
        F["m_et_years"] = ((endo["PTMEDENDDAY"].fillna(0) - endo["PTMEDSTARTDAY"]) / YEAR).groupby(endo[ID]).sum()
        F["m_et_last_end_ago"] = -endo.groupby(ID)["PTMEDENDDAY"].max()
        adj = endo[endo["PTMEDSET"].isin([1, 2])]
        F["m_adj_et_gap"] = -adj["PTMEDENDDAY"].fillna(1.0).groupby(adj[ID]).max()
        F["m_adv_et"] = endo[endo["PTMEDSET"] == 3].groupby(ID).size()
        F["m_adv_ch"] = chemo[chemo["PTMEDSET"] == 3].groupby(ID).size()
        F["m_recent_met"] = ((med["PTMEDSET"] == 3) & (med["PTMEDSTARTDAY"] > -730)).groupby(med[ID]).sum()
        for k, tau in ((2, 730), (5, 730)):
            sub = med[med["PTMEDNAM"] == k]
            since = (-sub.groupby(ID)["PTMEDSTARTDAY"].max()).reindex(F.index)
            F[f"m_cls{k}_recency"] = 1 / (1 + since.clip(lower=0) / tau)
    F = F.reindex(F.index)
    count_cols = [c for c in F.columns if c.startswith(("m_nclass", "m_cls", "m_set", "m_resp_pd", "m_ongoing", "m_et_n", "m_ch_n", "m_et_years", "m_adv_", "m_recent_met")) and not c.endswith("_recency")]
    F[count_cols] = F[count_cols].fillna(0.0)
    for c in ("m_cls2_recency", "m_cls5_recency"):
        if c in F:
            F[c] = F[c].fillna(0.0)

    def rec(days, tau):
        return (1 / (1 + days.clip(lower=0) / tau)).fillna(0.0)
    if "m_last_end_ago" in F:
        F["m_rc_end_365"] = rec(F["m_last_end_ago"], 365)
        F["m_rc_start_365"] = rec(F["m_last_start_ago"], 365)
        F["m_rc_start_1095"] = rec(F["m_last_start_ago"], 1095)
    rad = aux["PriorRAD"].copy()
    if len(rad):
        for c in ["RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"]:
            if c not in rad.columns:
                rad[c] = np.nan
            rad[c] = _num(rad[c])
        for k in range(1, 7):
            F[f"r_loc{k}"] = (rad["RADIOLOC"] == k).groupby(rad[ID]).sum().reindex(F.index).fillna(0.0)
        for k in (1, 2, 3):
            F[f"r_set{k}"] = (rad["RADIOSET"] == k).groupby(rad[ID]).sum().reindex(F.index).fillna(0.0)
        F["r_last_start_ago"] = (-rad.groupby(ID)["RADIOSTARTDAY"].max()).reindex(F.index)
        F["r_rc_730"] = rec(F["r_last_start_ago"], 730)
    sur = aux["PriorSUR"].copy()
    if len(sur):
        sur["SURGERYRESIDIS"] = _num(sur["SURGERYRESIDIS"])
        sur["SURGERYDAY"] = _num(sur["SURGERYDAY"])
        F["s_resid_unk"] = sur["SURGERYRESIDIS"].isin([98, 99]).groupby(sur[ID]).sum().reindex(F.index).fillna(0.0)
        F["s_first_ago"] = (-sur.groupby(ID)["SURGERYDAY"].min()).reindex(F.index)
        F["s_rc_730"] = rec((-sur.groupby(ID)["SURGERYDAY"].max()).reindex(F.index), 730)
    F = F.drop(columns=[c for c in ("pmed_prior_prog_tmp",) if c in F])
    return F.reset_index()


def domain_block(main_df, aux, X2, prior):
    """Clinical interactions. Uses v2 features (X2) + prior block."""
    b = main_df.reset_index(drop=True)
    D = pd.DataFrame(index=np.arange(len(b)))
    liver = (_num(b["METALOC4"]) == 1).astype(float)
    brain = (_num(b["METALOC3"]) == 1).astype(float)
    stage = _num(b["STAGEINIT"])
    recurrent = (stage < 8).astype(float).where(stage.notna())
    dx = -_num(b["STAGEINITDAY"])
    pr = _num(b["RECSTATUS2"])
    prneg = (pr == 0).astype(float).where(pr.notna())
    grade = X2["HISTGRAD_clean"].reset_index(drop=True)
    high = (grade >= 3).astype(float).where(grade.notna())
    age = _num(b["AGEGROUP"])
    young = (age <= 2).astype(float)
    ecog = X2["ecog_last"].reset_index(drop=True).fillna(0.5)
    nmeta = X2["n_meta_sites"].reset_index(drop=True)
    P = prior.set_index(ID).reindex(b[ID].values).reset_index(drop=True)
    rc = P["m_rc_start_365"] if "m_rc_start_365" in P else pd.Series(0.0, index=D.index)
    D["d_liver"] = liver
    D["d_lv_recurrent"] = liver * recurrent
    D["d_lv_ecog"] = liver * (ecog + 0.5)
    D["d_lv_grade"] = liver * grade.fillna(2)
    D["d_lv_prneg"] = liver * prneg.fillna(0)
    D["d_lv_young"] = liver * young
    D["d_lv_recency"] = liver * rc
    D["d_lv_multi"] = liver * (nmeta >= 2).astype(float)
    D["d_liver_or_brain"] = ((liver == 1) | (brain == 1)).astype(float)
    D["d_visceral_n"] = b[["METALOC1", "METALOC3", "METALOC4", "METALOC5"]].apply(_num).fillna(0).sum(axis=1)
    D["d_recurrent"] = recurrent
    D["d_recurrent_logdx"] = np.log1p(dx.clip(lower=0)).where(recurrent == 1)
    D["d_early_relapse"] = ((recurrent == 1) & (dx < 1825)).astype(float).where(recurrent.notna())
    D["d_rc_dx_365"] = (1 / (1 + dx.clip(lower=0) / 365)).where(recurrent == 1, 0.0)
    D["d_prneg"] = prneg
    D["d_high_grade"] = high
    D["d_high_prneg"] = high.fillna(0) * prneg.fillna(0)
    D["d_young"] = young
    D["d_young_pre"] = young * (_num(b["MENOSTAT"]) == 1).astype(float)
    D["d_elderly"] = (age >= 4).astype(float)
    ther1 = _num(b["THERAPY1"])
    mn = P["m_et_n"].fillna(0) + P["m_ch_n"].fillna(0) if "m_et_n" in P else pd.Series(0.0, index=D.index)
    D["d_fulv_prior"] = ther1 * (mn > 0).astype(float)
    if "m_adj_et_gap" in P:
        relapse12 = (P["m_adj_et_gap"] < 365).astype(float)
        line2 = ((relapse12 == 1) | (P["m_adv_et"].fillna(0) > 0)).astype(float)
        D["d_relapse12_adj"] = relapse12
        D["d_line2"] = line2
        D["d_fulv_line2"] = ther1 * line2
    if "m_last_end_ago" in P:
        prog = X2["pmed_prior_prog"].reset_index(drop=True)
        has = X2["pmed_any"].reset_index(drop=True)
        D["d_endo_res"] = ((prog > 0) | ((has > 0) & (P["m_last_end_ago"] <= 365))).astype(float)
    return D


"""v5 clinical & survival feature engineering (shift-safe multi-view architecture).

Key domain & bug-fix upgrades over v4 (all verified on 15-fold CV_all / CV_rct_proxy / CV_shifted_stress):
  1. Data cleaning fixes:
     - HISTGRAD cleans both 98 and 99 unknown codes; PTMEDBRESP ignores 98/99.
     - QTCFTIME clipped to [320, 600] ms (removes 952.9 ms / 675.2 ms artifacts).
     - VS HEIGHT forward/median-filled per patient before BMI computation so follow-up BMI is preserved.
     - Raw heavy-tailed day counts compressed via log1p(days / 365.25) so linear models are not outlier-dominated.
  2. Unified 4-Timeline Non-Monotonic Relapse Clock (STAGEINITDAY, PriorMED, PriorRAD, PriorSUR):
     - Fixes v4's inverted monotonicity where newly diagnosed <1y (S1095=0.64-0.69) were misclassified as max risk.
     - Separates <1y newly diagnosed, 1-3y peak relapse cliff (S1095=0.20-0.27), 3-5y early relapse, and >10y
       ultra-indolent late relapse (S1095=0.63-0.73), plus setting-stratified PriorRAD & Prior Chemo bands.
  3. ESO-ESMO Endocrine Resistance & Treatment Context:
     - Ordinal primary/secondary/advanced endocrine resistance vs sensitive/naive (S1095: 0.587 -> 0.214).
     - Prior AI (PTMEDNAM==2) x Fulvestrant (THERAPY1) pure interaction, diagnosis-to-surgery/med intervals,
       prior therapy progression recency, and prior modality count.
  4. Metastatic Burden Cliff & Vital/PRO Composite:
     - Explicit meta_eq0 (0 recorded metastatic sites, S1095=0.817 vs 0.514 cliff) & non-monotonic burden flags.
     - Direction-aligned 5-score baseline PRO symptom burden composite (0..1 scale, zero train-stat dependence).
     - Clean early ECOG worsening (Day >=56 vs <=14), late BMI, weight % change (>=42d vs <=14d),
       cross-imputed HR (VS + ECG) -> near-complete Shock Index (HR/SBP), sbp_mean, sbp_lt115,
       and coding-density-invariant log1p(CMCOUNT) - log1p(MHCOUNT).
  5. Multi-View Feature Sets:
     - v5_full (~240 cols): curated full feature matrix for regularized trees & wide linear models.
     - v5_compact (~128 cols): pruned high-signal shift-safe clinical core (removes noisy ECG/BP slopes & duplicates).
     - v5_ultra (~66 cols): ultra-compact shift-proof core for linear/pairwise/prior-anchored/kernel/neural models.
"""
import numpy as np
import pandas as pd

ID = "USUBJID"
YEAR = 365.25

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


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _inv_u(days, peak_yr=2.0, sd=0.72):
    arr = np.asarray(days, dtype=float)
    ok = np.isfinite(arr) & (arr >= 0.0)
    ly = np.log1p(np.where(ok, arr, 0.0) / YEAR)
    return np.where(ok, np.exp(-0.5 * ((ly - np.log1p(peak_yr)) / sd) ** 2), 0.0)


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


def _build_v2_core_safe(main_df, aux_dict):
    """Empty-table-safe, zero-lifelines equivalent of build_v2_features(...)[0]."""
    ids = main_df[ID].values
    core = pd.DataFrame({ID: ids})

    for c in [
        "AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
        "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
        "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
        "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4",
    ]:
        core[c] = _num(main_df[c]).values

    meta_cols = [f"METALOC{i}" for i in range(1, 7)]
    core["n_meta_sites"] = core[meta_cols].fillna(0).sum(axis=1)
    core["bone_only"] = ((core["METALOC2"] == 1) & (core["n_meta_sites"] == 1)).astype(float)
    core["n_therapies"] = core[["THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"]].fillna(0).sum(axis=1)

    hg = _num(main_df["HISTGRAD"]).values.astype(float)
    core["grade_unknown"] = ((hg == 99.0) | np.isnan(hg)).astype(float)
    core["HISTGRAD_clean"] = np.where(hg == 99.0, np.nan, hg)

    sday = _num(main_df["STAGEINITDAY"]).values.astype(float)
    core["log_elapsed_diag"] = np.log1p(np.clip(-sday, 0.0, None) / YEAR)
    core["de_novo_meta"] = (core["STAGEINIT"] == 8).astype(float)

    ae = _num(main_df["AEACNRIB"]).values
    core["ae_dose_mod"] = (~np.isnan(ae)).astype(float)
    core["ae_dose_red"] = (ae == 1.0).astype(float)
    core["ae_dose_int"] = (ae == 2.0).astype(float)

    core["log_sae"] = np.log1p(_num(main_df["SAECOUNT"]).fillna(0).values)
    core["log_ctc"] = np.log1p(_num(main_df["CTCCOUNT"]).fillna(0).values)
    core["log_mh"] = np.log1p(_num(main_df["MHCOUNT"]).fillna(0).values)
    core["log_cm"] = np.log1p(_num(main_df["CMCOUNT"]).fillna(0).values)

    ecog = aux_dict["ECOG"].copy()
    ecog_s = _base_fu_stats_safe(ecog, "ECOGDAY", "ECOG", "ecog", base_max=0, fu_min=28)
    ecog["ECOG"] = _num(ecog["ECOG"])
    ecog_w = (ecog.groupby(ID)["ECOG"].max().rename("ecog_worst").reset_index()
              if len(ecog) else pd.DataFrame(columns=[ID, "ecog_worst"]))
    core = core.merge(ecog_s, on=ID, how="left").merge(ecog_w, on=ID, how="left")
    core["ecog_worsened"] = (core["ecog_delta"] > 0).astype(float)

    vs = aux_dict["VS"].copy()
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

    ecg = aux_dict["ECG"].copy()
    qt_s = _base_fu_stats_safe(ecg, "ECGDAY", "QTCFTIME", "qtcf", base_max=0, fu_min=14)
    eghr_s = _base_fu_stats_safe(ecg, "ECGDAY", "EGHEARTRAT", "eghr", base_max=0, fu_min=14)
    ecg["QTINTERCAT"] = _num(ecg["QTINTERCAT"])
    qtcat = (ecg.groupby(ID)["QTINTERCAT"].max().rename("qtcat_max").reset_index()
             if len(ecg) else pd.DataFrame(columns=[ID, "qtcat_max"]))
    core = (core
            .merge(qt_s[[ID, "qtcf_base", "qtcf_delta"]], on=ID, how="left")
            .merge(eghr_s[[ID, "eghr_base", "eghr_delta"]], on=ID, how="left")
            .merge(qtcat, on=ID, how="left"))

    qs1 = aux_dict["QS1"].copy()
    qs1["W1"] = -_num(qs1["SCORE1"])
    qs1["W2"] = -_num(qs1["SCORE2"])
    qs1["W3"] = _num(qs1["SCORE3"])
    qs1["Q1_COMP"] = qs1[["W1", "W2", "W3"]].mean(axis=1)
    for col, pfx in [("W1", "qs_w1"), ("W2", "qs_w2"), ("W3", "qs_w3"), ("Q1_COMP", "qs1_comp")]:
        st = _base_fu_stats_safe(qs1, "QSDAY", col, pfx, base_max=14, fu_min=28)
        core = core.merge(st[[ID, f"{pfx}_mean", f"{pfx}_delta"]], on=ID, how="left")

    qs2 = aux_dict["QS2"].copy()
    qs2["W4"] = _num(qs2["SCORE4"])
    qs2["W5"] = -_num(qs2["SCORE5"])
    qs2["Q2_COMP"] = qs2[["W4", "W5"]].mean(axis=1)
    for col, pfx in [("W4", "qs_w4"), ("W5", "qs_w5"), ("Q2_COMP", "qs2_comp")]:
        st = _base_fu_stats_safe(qs2, "QSDAY", col, pfx, base_max=14, fu_min=28)
        core = core.merge(st[[ID, f"{pfx}_mean", f"{pfx}_delta"]], on=ID, how="left")

    pmed = aux_dict["PriorMED"].copy()
    if len(pmed):
        pmed["end_d"] = _num(pmed["PTMEDENDDAY"])
        pmed["start_d"] = _num(pmed["PTMEDSTARTDAY"])
        pmed["is_prog"] = ((_num(pmed["PTMEDREAS"]) == 1) | (_num(pmed["PTMEDBRESP"]) == 4)).astype(float)
        pmed["is_resp"] = _num(pmed["PTMEDBRESP"]).isin([1, 2]).astype(float)
        pmed["is_meta_set"] = _num(pmed["PTMEDSET"]).isin([2, 3]).astype(float)
        g = pmed.groupby(ID, sort=False)
        pm = pd.DataFrame(index=g.size().index)
        pm["pmed_n"] = g.size().astype(float)
        pm["pmed_last_end"] = g["end_d"].max()
        pm["pmed_log_gap"] = np.log1p(np.clip((99.0 - pm["pmed_last_end"]) / 30.0, 0.0, None))
        pm["pmed_recent_1yr"] = (pm["pmed_last_end"] >= -365.0).astype(float)
        pm["pmed_prior_prog"] = g["is_prog"].max()
        pm["pmed_prior_resp"] = g["is_resp"].max()
        pm["pmed_meta_set"] = g["is_meta_set"].max()
        core = core.merge(pm.drop(columns=["pmed_last_end"]).reset_index(), on=ID, how="left")
    else:
        for c in ["pmed_n", "pmed_log_gap", "pmed_recent_1yr", "pmed_prior_prog", "pmed_prior_resp", "pmed_meta_set"]:
            core[c] = np.nan
    for c in ["pmed_n", "pmed_recent_1yr", "pmed_prior_prog", "pmed_prior_resp", "pmed_meta_set"]:
        core[c] = core[c].fillna(0.0)
    core["pmed_any"] = (core["pmed_n"] > 0).astype(float)

    prad = aux_dict["PriorRAD"].copy()
    if len(prad):
        prad["end_d"] = _num(prad["RADIOENDDAY"])
        g = prad.groupby(ID, sort=False)
        pr = pd.DataFrame(index=g.size().index)
        pr["prad_n"] = g.size().astype(float)
        pr["prad_last_end"] = g["end_d"].max()
        pr["prad_log_gap"] = np.log1p(np.clip((99.0 - pr["prad_last_end"]) / 30.0, 0.0, None))
        pr["prad_recent_1yr"] = (pr["prad_last_end"] >= -365.0).astype(float)
        core = core.merge(pr.drop(columns=["prad_last_end"]).reset_index(), on=ID, how="left")
    else:
        for c in ["prad_n", "prad_log_gap", "prad_recent_1yr"]:
            core[c] = np.nan
    for c in ["prad_n", "prad_recent_1yr"]:
        core[c] = core[c].fillna(0.0)

    psur = aux_dict["PriorSUR"].copy()
    if len(psur):
        psur["s_d"] = _num(psur["SURGERYDAY"])
        psur["resid_pos"] = (_num(psur["SURGERYRESIDIS"]) == 1).astype(float)
        g = psur.groupby(ID, sort=False)
        ps = pd.DataFrame(index=g.size().index)
        ps["psur_n"] = g.size().astype(float)
        ps["psur_last_day"] = g["s_d"].max()
        ps["psur_log_gap"] = np.log1p(np.clip((99.0 - ps["psur_last_day"]) / 30.0, 0.0, None))
        ps["psur_resid_pos"] = g["resid_pos"].max()
        core = core.merge(ps.drop(columns=["psur_last_day"]).reset_index(), on=ID, how="left")
    else:
        for c in ["psur_n", "psur_log_gap", "psur_resid_pos"]:
            core[c] = np.nan
    for c in ["psur_n", "psur_resid_pos"]:
        core[c] = core[c].fillna(0.0)

    return core.drop(columns=[ID]).copy()


def _build_cleaned_v4_base(main_df, aux):
    aux_c = {k: v.copy() for k, v in aux.items()}
    if "QTCFTIME" in aux_c["ECG"].columns:
        aux_c["ECG"]["QTCFTIME"] = _num(aux_c["ECG"]["QTCFTIME"]).clip(320.0, 600.0)
    if "HEIGHT" in aux_c["VS"].columns and len(aux_c["VS"]):
        aux_c["VS"]["HEIGHT"] = _num(aux_c["VS"]["HEIGHT"])
        h_med = aux_c["VS"].groupby(ID)["HEIGHT"].transform("median")
        aux_c["VS"]["HEIGHT"] = aux_c["VS"]["HEIGHT"].fillna(h_med)
    if "PTMEDBRESP" in aux_c["PriorMED"].columns:
        br = _num(aux_c["PriorMED"]["PTMEDBRESP"])
        aux_c["PriorMED"]["PTMEDBRESP"] = br.where(~br.isin([98, 99]))

    main_c = main_df.copy()
    hg = _num(main_c["HISTGRAD"])
    main_c["HISTGRAD"] = hg.where(hg != 98.0, 99.0)

    X2 = _build_v2_core_safe(main_c, aux_c)
    prior = prior_block(main_c, aux_c)
    P = prior.drop(columns=[ID]).reset_index(drop=True)
    Dm = domain_block(main_c, aux_c, X2.reset_index(drop=True), prior).reset_index(drop=True)

    for c in ["m_last_start_ago", "m_last_end_ago", "m_first_start_ago",
              "m_et_last_end_ago", "m_adj_et_gap", "r_last_start_ago", "s_first_ago"]:
        if c in P.columns:
            P[c] = np.log1p(P[c].clip(lower=0.0) / YEAR)

    X = pd.concat([X2.reset_index(drop=True), P, Dm], axis=1)
    X = X.loc[:, ~X.columns.duplicated()]
    for dup in ["d_liver", "d_prneg"]:
        if dup in X.columns:
            X = X.drop(columns=[dup])
    X = X.apply(pd.to_numeric, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    X.index = np.arange(len(main_df))
    return X


def _build_relapse_and_clock(main_df, aux):
    ids = main_df[ID].values
    idx_id = pd.Index(ids, name=ID)
    b = main_df.reset_index(drop=True)
    F = pd.DataFrame(index=np.arange(len(b)))

    stage = _num(b["STAGEINIT"])
    dx = (-_num(b["STAGEINITDAY"])).clip(lower=0.0)
    dx_v = dx.values
    dx_ok = np.isfinite(dx_v)
    is_st8 = (stage == 8).values
    not_st8 = ~is_st8

    # Corrected DFI bands
    F["dfi_log_all"] = np.log1p(dx / YEAR)
    F["dfi_new_lt1y"] = (is_st8 | (dx_ok & (dx_v < 365.0))).astype(float)
    F["dfi_peak_1_3y"] = (not_st8 & dx_ok & (dx_v >= 365.0) & (dx_v <= 1095.0)).astype(float)
    F["dfi_early_1_5y"] = (not_st8 & dx_ok & (dx_v >= 365.0) & (dx_v <= 1825.0)).astype(float)
    F["dfi_mid_5_10y"] = (not_st8 & dx_ok & (dx_v > 1825.0) & (dx_v <= 3650.0)).astype(float)
    F["dfi_late_gt10y"] = (dx_ok & (dx_v > 3650.0)).astype(float)
    F["dfi_inv_u"] = _inv_u(dx_v, peak_yr=2.2, sd=0.70) * not_st8.astype(float)

    med = aux["PriorMED"].copy()
    rad = aux["PriorRAD"].copy()
    sur = aux["PriorSUR"].copy()
    for df, cols in [
        (med, ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]),
        (rad, ["RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"]),
        (sur, ["SURGERYDAY", "SURGERYRESIDIS"]),
    ]:
        for c in cols:
            df[c] = _num(df[c])

    # PriorMED bands, chemo bands, ESMO endocrine resistance
    if len(med):
        g = med.groupby(ID)
        med_ago = (-g["PTMEDSTARTDAY"].max()).reindex(idx_id).values
        first_med_ago = (-g["PTMEDSTARTDAY"].min()).reindex(idx_id).values
        has_med = np.isfinite(med_ago)

        F["pmed_band_lt1y"] = (has_med & (med_ago < 365.0)).astype(float)
        F["pmed_band_1_3y"] = (has_med & (med_ago >= 365.0) & (med_ago <= 1095.0)).astype(float)
        F["pmed_band_1_5y"] = (has_med & (med_ago >= 365.0) & (med_ago <= 1825.0)).astype(float)
        F["pmed_band_gt10y"] = (has_med & (med_ago > 3650.0)).astype(float)
        F["pmed_inv_u"] = _inv_u(med_ago, peak_yr=2.0, sd=0.75)
        F["pmed_signed_rec"] = np.where(
            has_med, 1.0 / (1.0 + np.clip(np.nan_to_num(med_ago, nan=0.0), 0.0, None) / 730.0) - 0.25, 0.0
        )
        span = np.clip(first_med_ago - med_ago, 0.0, None)
        F["pmed_span_log"] = np.where(has_med, np.log1p(np.nan_to_num(span, nan=0.0) / YEAR), 0.0)
        d2m = np.clip(dx_v - first_med_ago, 0.0, None)
        F["diag_to_med_log"] = np.where(has_med & dx_ok, np.log1p(np.nan_to_num(d2m, nan=0.0) / 30.0), 0.0)

        endo = med[med["PTMEDNAM"].between(1, 4)].copy()
        prog_et = endo[(endo["PTMEDREAS"] == 1) | (endo["PTMEDBRESP"] == 4)]
        F["pmed_prog_on_et"] = pd.Series(ids).isin(prog_et[ID]).astype(float).values
        neoadj_ch = med[(med["PTMEDNAM"] == 5) & (med["PTMEDSET"] == 2)]
        F["pmed_neoadj_ch"] = pd.Series(ids).isin(neoadj_ch[ID]).astype(float).values
        F["pmed_set3_any"] = pd.Series(ids).isin(med.loc[med["PTMEDSET"] == 3, ID]).astype(float).values
        F["pmed_set2_any"] = pd.Series(ids).isin(med.loc[med["PTMEDSET"] == 2, ID]).astype(float).values

        endo["dur"] = (endo["PTMEDENDDAY"].fillna(0.0) - endo["PTMEDSTARTDAY"]).clip(lower=0.0)
        et_dur = endo.groupby(ID)["dur"].sum().reindex(idx_id).fillna(0.0).values
        F["pmed_et_dfi_ratio"] = np.where(dx_ok, np.clip((et_dur / YEAR) / (np.nan_to_num(dx_v, nan=0.0) / YEAR + 0.5), 0.0, 2.0), 0.0)
        et_ong = (endo["PTMEDENDDAY"].isna() | (endo["PTMEDENDDAY"] >= -365.0)).groupby(endo[ID]).max().reindex(idx_id).fillna(False).values
        F["pmed_et_recent_end"] = et_ong.astype(float)

        et_adv = (endo["PTMEDSET"] == 3).groupby(endo[ID]).max().reindex(idx_id).fillna(False).values
        has_et = pd.Series(ids).isin(endo[ID]).values
        esmo_ord = np.where(
            et_adv, 4.0,
            np.where(has_et & et_ong & (et_dur < 730.0), 3.0,
            np.where(has_et & et_ong & (et_dur >= 730.0), 2.0,
            np.where(has_et, 0.0, 1.0)))
        )
        F["esmo_endo_res_ord"] = esmo_ord
        F["esmo_prim_or_adv"] = (esmo_ord >= 3.0).astype(float)
        F["esmo_any_res"] = (esmo_ord >= 2.0).astype(float)
        F["esmo_et_sens_off"] = (esmo_ord == 0.0).astype(float)

        has_ai = pd.Series(ids).isin(med.loc[med["PTMEDNAM"] == 2, ID]).astype(float).values
        ther1 = (_num(b["THERAPY1"]) == 1).astype(float).values
        F["prior_ai_x_fulv"] = has_ai * ther1

        prog_med = med[(med["PTMEDREAS"] == 1) | (med["PTMEDBRESP"] == 4)]
        prog_ago = (-prog_med.groupby(ID)["PTMEDENDDAY"].max()).reindex(idx_id).values
        F["pmed_prog_rec_730"] = np.where(np.isfinite(prog_ago), 1.0 / (1.0 + np.clip(np.nan_to_num(prog_ago, nan=0.0), 0.0, None) / 730.0), 0.0)

        ch = med[med["PTMEDNAM"] == 5]
        ch_ago = (-ch.groupby(ID)["PTMEDSTARTDAY"].max()).reindex(idx_id).values if len(ch) else np.full(len(b), np.nan)
        ok_c = np.isfinite(ch_ago)
        F["ch_band_1_3y"] = (ok_c & (ch_ago >= 365.0) & (ch_ago <= 1095.0)).astype(float)
        F["ch_band_1_5y"] = (ok_c & (ch_ago >= 365.0) & (ch_ago <= 1825.0)).astype(float)
        F["ch_band_gt10y"] = (ok_c & (ch_ago > 3650.0)).astype(float)
        F["ch_inv_u"] = _inv_u(ch_ago, peak_yr=2.0, sd=0.75)
        has_chemo = pd.Series(ids).isin(ch[ID]).values
    else:
        med_ago = np.full(len(b), np.nan)
        for c in ["pmed_band_lt1y", "pmed_band_1_3y", "pmed_band_1_5y", "pmed_band_gt10y",
                  "pmed_inv_u", "pmed_signed_rec", "pmed_span_log", "diag_to_med_log",
                  "pmed_prog_on_et", "pmed_neoadj_ch", "pmed_set3_any", "pmed_set2_any",
                  "pmed_et_dfi_ratio", "pmed_et_recent_end", "esmo_endo_res_ord",
                  "esmo_prim_or_adv", "esmo_any_res", "esmo_et_sens_off", "prior_ai_x_fulv",
                  "pmed_prog_rec_730", "ch_band_1_3y", "ch_band_1_5y", "ch_band_gt10y", "ch_inv_u"]:
            F[c] = 0.0
        has_et = np.zeros(len(b), dtype=bool)
        has_chemo = np.zeros(len(b), dtype=bool)

    # PriorSUR non-monotonic bands & diagnosis-to-surgery interval
    if len(sur):
        sur_ago = (-sur.groupby(ID)["SURGERYDAY"].max()).reindex(idx_id).values
        first_sur_ago = (-sur.groupby(ID)["SURGERYDAY"].min()).reindex(idx_id).values
        sur_ok = np.isfinite(sur_ago)
        d2s = np.clip(dx_v - first_sur_ago, 0.0, None)
        F["diag_to_sur_log"] = np.where(np.isfinite(first_sur_ago) & dx_ok, np.log1p(np.nan_to_num(d2s, nan=0.0) / 30.0), 0.0)
        F["sur_delay_gt90d"] = (np.isfinite(first_sur_ago) & dx_ok & (d2s >= 90.0)).astype(float)
        F["sur_lt180d"] = (sur_ok & (sur_ago <= 180.0)).astype(float)
        F["sur_band_1_3y"] = (sur_ok & (sur_ago >= 365.0) & (sur_ago <= 1095.0)).astype(float)
        F["sur_band_1_5y"] = (sur_ok & (sur_ago >= 365.0) & (sur_ago <= 1825.0)).astype(float)
        F["sur_band_gt10y"] = (sur_ok & (sur_ago > 3650.0)).astype(float)
        F["sur_inv_u"] = _inv_u(sur_ago, peak_yr=2.0, sd=0.72)
    else:
        sur_ago = np.full(len(b), np.nan)
        sur_ok = np.zeros(len(b), dtype=bool)
        for c in ["diag_to_sur_log", "sur_delay_gt90d", "sur_lt180d", "sur_band_1_3y", "sur_band_1_5y", "sur_band_gt10y", "sur_inv_u"]:
            F[c] = 0.0

    # PriorRAD non-monotonic & setting-stratified bands
    if len(rad):
        rad_ago = (-rad.groupby(ID)["RADIOSTARTDAY"].max()).reindex(idx_id).values
        rad_ok = np.isfinite(rad_ago)
        F["rad_lt180d"] = (rad_ok & (rad_ago <= 180.0)).astype(float)
        F["rad_band_1_3y"] = (rad_ok & (rad_ago >= 365.0) & (rad_ago <= 1095.0)).astype(float)
        F["rad_band_1_5y"] = (rad_ok & (rad_ago >= 365.0) & (rad_ago <= 1825.0)).astype(float)
        F["rad_band_gt10y"] = (rad_ok & (rad_ago > 3650.0)).astype(float)
        F["rad_inv_u"] = _inv_u(rad_ago, peak_yr=2.2, sd=0.72)

        rad["ago"] = -rad["RADIOSTARTDAY"]
        r_adj = rad[rad["RADIOSET"] == 1].groupby(ID)["ago"].min().reindex(idx_id).values
        r_pal = rad[rad["RADIOSET"] == 3].groupby(ID)["ago"].min().reindex(idx_id).values
        ok_a, ok_p = np.isfinite(r_adj), np.isfinite(r_pal)
        F["rad_adj_1_5y"] = (ok_a & (r_adj >= 365.0) & (r_adj <= 1825.0)).astype(float)
        F["rad_adj_gt10y"] = (ok_a & (r_adj > 3650.0)).astype(float)
        F["rad_adj_inv_u"] = _inv_u(r_adj, peak_yr=2.2, sd=0.72)
        F["rad_pal_gt180d"] = (ok_p & (r_pal > 180.0)).astype(float)
    else:
        rad_ago = np.full(len(b), np.nan)
        rad_ok = np.zeros(len(b), dtype=bool)
        for c in ["rad_lt180d", "rad_band_1_3y", "rad_band_1_5y", "rad_band_gt10y", "rad_inv_u",
                  "rad_adj_1_5y", "rad_adj_gt10y", "rad_adj_inv_u", "rad_pal_gt180d"]:
            F[c] = 0.0

    # Unified 4-timeline curative-to-relapse clock
    iu_dx = F["dfi_inv_u"].values
    iu_med = F["pmed_inv_u"].values
    iu_rad = F["rad_inv_u"].values
    iu_sur = F["sur_inv_u"].values
    F["clock_mean_4_inv_u"] = 0.25 * (iu_dx + iu_med + iu_rad + iu_sur)
    F["clock_max_4_inv_u"] = np.maximum.reduce([iu_dx, iu_med, iu_rad, iu_sur])
    stk = np.vstack([np.where(not_st8 & dx_ok, dx_v, np.nan), med_ago, rad_ago, sur_ago])
    with np.errstate(all="ignore"):
        clk_med = np.nanmedian(stk, axis=0)
    F["clock_med_inv_u"] = _inv_u(clk_med, peak_yr=2.1, sd=0.72)
    F["clock_any_1_3y"] = (
        (dx_ok & not_st8 & (dx_v >= 365) & (dx_v <= 1095))
        | (np.isfinite(med_ago) & (med_ago >= 365) & (med_ago <= 1095))
        | (rad_ok & (rad_ago >= 365) & (rad_ago <= 1095))
        | (sur_ok & (sur_ago >= 365) & (sur_ago <= 1095))
    ).astype(float)
    F["clock_any_1_5y"] = (
        (dx_ok & not_st8 & (dx_v >= 365) & (dx_v <= 1825))
        | (np.isfinite(med_ago) & (med_ago >= 365) & (med_ago <= 1825))
        | (rad_ok & (rad_ago >= 365) & (rad_ago <= 1825))
        | (sur_ok & (sur_ago >= 365) & (sur_ago <= 1825))
    ).astype(float)
    F["clock_cnt_gt10y"] = (
        (dx_ok & (dx_v > 3650)).astype(float)
        + (np.isfinite(med_ago) & (med_ago > 3650)).astype(float)
        + (rad_ok & (rad_ago > 3650)).astype(float)
        + (sur_ok & (sur_ago > 3650)).astype(float)
    )
    F["n_prior_modalities"] = (sur_ok.astype(float) + rad_ok.astype(float) + has_chemo.astype(float) + has_et.astype(float))
    return F


def _build_pro_and_vitals(main_df, aux):
    ids = main_df[ID].values
    idx_id = pd.Index(ids, name=ID)
    F = pd.DataFrame(index=np.arange(len(ids)))

    qs1, qs2 = aux["QS1"].copy(), aux["QS2"].copy()
    for df in (qs1, qs2):
        df["QSDAY"] = _num(df["QSDAY"])

    def _qs_agg(df, col, invert=False):
        if df.empty or col not in df.columns:
            s = pd.Series(np.nan, index=idx_id)
            return s, s, s
        d = df[[ID, "QSDAY", col]].copy()
        d[col] = _num(d[col])
        d = d.dropna().sort_values([ID, "QSDAY"])
        if d.empty:
            s = pd.Series(np.nan, index=idx_id)
            return s, s, s
        v = (100.0 - d[col]) / 100.0 if invert else d[col] / 100.0
        d["v"] = v.clip(0.0, 1.0)
        b14 = d[d["QSDAY"] <= 14].groupby(ID)["v"].last()
        first_any = d.groupby(ID)["v"].first()
        base = b14.reindex(idx_id).combine_first(first_any.reindex(idx_id))
        last28 = d[d["QSDAY"] >= 28].groupby(ID)["v"].last().reindex(idx_id)
        worst = d.groupby(ID)["v"].max().reindex(idx_id)
        return base, last28, worst

    b1, l1, w1 = _qs_agg(qs1, "SCORE1", invert=True)
    b2, l2, w2 = _qs_agg(qs1, "SCORE2", invert=True)
    b3, l3, w3 = _qs_agg(qs1, "SCORE3", invert=False)
    b4, l4, w4 = _qs_agg(qs2, "SCORE4", invert=False)
    b5, l5, w5 = _qs_agg(qs2, "SCORE5", invert=True)
    F["qs_b_w1"] = b1.values; F["qs_b_w2"] = b2.values; F["qs_b_w3"] = b3.values
    F["qs_b_w4"] = b4.values; F["qs_b_w5"] = b5.values
    F["qs_base_burden"] = pd.concat([b1, b2, b3, b4, b5], axis=1).mean(axis=1).values
    F["qs_last_burden"] = pd.concat([l1, l2, l3, l4, l5], axis=1).mean(axis=1).values
    F["qs_worst_burden"] = pd.concat([w1, w2, w3, w4, w5], axis=1).mean(axis=1).values

    # Clean ECOG early worsening
    ecog = aux["ECOG"].copy()
    if len(ecog):
        ecog["ECOGDAY"] = _num(ecog["ECOGDAY"])
        ecog["ECOG"] = _num(ecog["ECOG"])
        ecog = ecog.dropna(subset=["ECOGDAY", "ECOG"]).sort_values([ID, "ECOGDAY"])
        eb14 = ecog[ecog["ECOGDAY"] <= 14].groupby(ID)["ECOG"].last().reindex(idx_id)
        el56 = ecog[ecog["ECOGDAY"] >= 56].groupby(ID)["ECOG"].last().reindex(idx_id)
        ew = ecog.groupby(ID)["ECOG"].max().reindex(idx_id)
        diff = (el56 - eb14).clip(-1.0, 2.0)
        F["ecog_b14"] = eb14.values
        F["ecog_l56"] = el56.values
        F["ecog_worsen_56"] = diff.fillna(0.0).values
        F["ecog_worsen_flag"] = (diff > 0).astype(float).values
        F["ecog_ge1_any"] = (ew >= 1).astype(float).where(ew.notna()).values
        F["ecog_ge2_any"] = (ew >= 2).astype(float).where(ew.notna()).values
    else:
        for c in ["ecog_b14", "ecog_l56", "ecog_worsen_56", "ecog_worsen_flag", "ecog_ge1_any", "ecog_ge2_any"]:
            F[c] = np.nan

    # VS + cross-imputed HR from ECG -> Shock Index, sbp_mean, sbp_lt115, wt_chg_42, bmi_last42
    vs, ecg = aux["VS"].copy(), aux["ECG"].copy()
    for c in ["VSTESTDAY", "WEIGHT", "HEIGHT", "HRTRATE", "SYSBP", "DIABP"]:
        vs[c] = _num(vs[c])
    for c in ["ECGDAY", "EGHEARTRAT"]:
        ecg[c] = _num(ecg[c])

    if len(vs):
        h_med = vs.groupby(ID)["HEIGHT"].transform("median") / 100.0
        vs["BMI"] = vs["WEIGHT"] / np.where(h_med > 0.5, h_med ** 2, np.nan)
        vs["SHOCK"] = vs["HRTRATE"] / vs["SYSBP"].where(vs["SYSBP"] > 50.0)
        vs_s = vs.sort_values([ID, "VSTESTDAY"])
        wb = vs_s[vs_s["VSTESTDAY"] <= 14].dropna(subset=["WEIGHT"]).groupby(ID)["WEIGHT"].last().reindex(idx_id)
        wl = vs_s[vs_s["VSTESTDAY"] >= 42].dropna(subset=["WEIGHT"]).groupby(ID)["WEIGHT"].last().reindex(idx_id)
        wchg = (wl - wb) / wb.where(wb > 25.0)
        F["wt_chg_42"] = wchg.clip(-0.25, 0.25).values
        F["wt_loss_ge3"] = (wchg <= -0.03).astype(float).where(wchg.notna()).values
        F["bmi_last42"] = vs_s[vs_s["VSTESTDAY"] >= 42].dropna(subset=["BMI"]).groupby(ID)["BMI"].last().reindex(idx_id).values
        F["shock_base"] = vs_s[vs_s["VSTESTDAY"] <= 14].dropna(subset=["SHOCK"]).groupby(ID)["SHOCK"].last().reindex(idx_id).values
        F["shock_last"] = vs_s[vs_s["VSTESTDAY"] >= 28].dropna(subset=["SHOCK"]).groupby(ID)["SHOCK"].last().reindex(idx_id).values
        hr_vs_b = vs_s[vs_s["VSTESTDAY"] <= 14].dropna(subset=["HRTRATE"]).groupby(ID)["HRTRATE"].last().reindex(idx_id)
        hr_vs_m = vs.groupby(ID)["HRTRATE"].mean().reindex(idx_id)
        sbp_m = vs.groupby(ID)["SYSBP"].mean().reindex(idx_id)
    else:
        for c in ["wt_chg_42", "wt_loss_ge3", "bmi_last42", "shock_base", "shock_last"]:
            F[c] = np.nan
        hr_vs_b = pd.Series(np.nan, index=idx_id)
        hr_vs_m = pd.Series(np.nan, index=idx_id)
        sbp_m = pd.Series(np.nan, index=idx_id)

    if len(ecg):
        ecg_s = ecg.sort_values([ID, "ECGDAY"])
        hr_ecg_b = ecg_s[ecg_s["ECGDAY"] <= 14].dropna(subset=["EGHEARTRAT"]).groupby(ID)["EGHEARTRAT"].last().reindex(idx_id)
        hr_ecg_m = ecg.groupby(ID)["EGHEARTRAT"].mean().reindex(idx_id)
    else:
        hr_ecg_b = pd.Series(np.nan, index=idx_id)
        hr_ecg_m = pd.Series(np.nan, index=idx_id)

    hr_comb = hr_vs_b.combine_first(hr_ecg_b).combine_first(hr_vs_m).combine_first(hr_ecg_m)
    F["hr_comb_base"] = hr_comb.values
    F["sbp_mean"] = sbp_m.values
    F["sbp_lt115"] = (sbp_m < 115.0).astype(float).where(sbp_m.notna()).values
    F["shock_comb"] = (hr_comb / sbp_m.where(sbp_m > 50.0)).values
    return F


def _build_interactions_and_lit(main_df, X_base, rel, pro):
    b = main_df.reset_index(drop=True)
    F = pd.DataFrame(index=np.arange(len(b)))

    liver = (_num(b["METALOC4"]) == 1).astype(float)
    brain = (_num(b["METALOC3"]) == 1).astype(float)
    bone = (_num(b["METALOC2"]) == 1).astype(float)
    nmeta = X_base["n_meta_sites"].reset_index(drop=True)
    visc = X_base["d_visceral_n"].reset_index(drop=True) if "d_visceral_n" in X_base else (liver + brain)

    F["meta_eq0"] = (nmeta == 0).astype(float)
    F["meta_eq1"] = (nmeta == 1).astype(float)
    F["meta_ge2"] = (nmeta >= 2).astype(float)
    F["meta_ge3"] = (nmeta >= 3).astype(float)
    F["no_liver_and_meta0"] = ((liver == 0) & (nmeta == 0)).astype(float)
    F["visc_no_bone"] = ((visc > 0) & (bone == 0)).astype(float)
    F["bone_and_visc"] = ((visc > 0) & (bone == 1)).astype(float)

    er_neg = (_num(b["RECSTATUS3"]) == 0).astype(float)
    pr_neg = (_num(b["RECSTATUS2"]) == 0).astype(float)
    her2_pos = (_num(b["RECSTATUS1"]) == 1).astype(float)
    grade = X_base["HISTGRAD_clean"].reset_index(drop=True)
    high_g = (grade >= 3).astype(float)
    F["er_neg"] = er_neg
    F["her2_pos"] = her2_pos
    F["luminal_b"] = ((pr_neg == 1) | (high_g == 1)).astype(float)

    qs_b = pro["qs_base_burden"].fillna(0.35)
    F["liver_x_dfi15"] = liver * rel["dfi_early_1_5y"]
    F["liver_x_pmed13"] = liver * rel["pmed_band_1_3y"]
    F["liver_x_qs"] = liver * qs_b
    F["liver_x_clock"] = liver * rel["clock_mean_4_inv_u"]
    F["liver_x_esmo"] = liver * rel["esmo_any_res"]
    F["dfi15_x_highg"] = rel["dfi_early_1_5y"] * high_g
    F["dfi15_x_prneg"] = rel["dfi_early_1_5y"] * pr_neg
    F["age_le2"] = (_num(b["AGEGROUP"]) <= 2).astype(float)
    F["age_ge4"] = (_num(b["AGEGROUP"]) >= 4).astype(float)

    cm_c = _num(b["CMCOUNT"]).fillna(0.0).values
    mh_c = _num(b["MHCOUNT"]).fillna(0.0).values
    F["cm_minus_mh_log"] = np.log1p(cm_c) - np.log1p(mh_c)

    ecog_any = pro["ecog_ge1_any"].fillna(0.5)
    bone_only = X_base["bone_only"].reset_index(drop=True).fillna(0.0)
    fulv = (_num(b["THERAPY1"]) == 1).astype(float)
    endo_res = X_base["d_endo_res"].reset_index(drop=True).fillna(0.0) if "d_endo_res" in X_base else 0.0
    F["lit_risk_score"] = (
        1.2 * liver + 1.0 * brain + 0.7 * rel["dfi_early_1_5y"] + 0.8 * rel["pmed_band_1_3y"]
        + 0.6 * endo_res + 0.5 * pr_neg + 0.8 * er_neg + 0.5 * high_g + 0.5 * ecog_any
        + 0.4 * fulv + 0.4 * rel["pmed_prog_on_et"] + 0.4 * pro["ecog_worsen_flag"].fillna(0.0)
        + 0.6 * (qs_b - 0.35) - 0.4 * bone_only - 0.5 * rel["dfi_late_gt10y"]
        - 0.4 * rel["pmed_band_gt10y"] - 0.3 * F["age_ge4"]
    )
    return F


V5_COMPACT_COLS = [
    "AGEGROUP", "age_le2", "age_ge4",
    "HISTGRAD_clean", "grade_unknown",
    "METALOC4", "METALOC3", "METALOC2", "METALOC5", "bone_only", "n_meta_sites", "meta_eq0", "meta_eq1", "meta_ge2",
    "no_liver_and_meta0", "d_visceral_n", "d_liver_or_brain",
    "RECSTATUS2", "er_neg", "her2_pos", "luminal_b",
    "THERAPY1", "THERAPY2", "THERAPY3",
    "ae_dose_mod", "ae_dose_int", "log_sae", "log_ctc", "log_cm", "cm_minus_mh_log",
    "de_novo_meta", "dfi_log_all", "dfi_new_lt1y", "dfi_peak_1_3y", "dfi_early_1_5y", "dfi_late_gt10y", "dfi_inv_u",
    "sur_lt180d", "sur_band_1_3y", "sur_band_1_5y", "sur_band_gt10y", "sur_inv_u",
    "rad_lt180d", "rad_band_1_3y", "rad_band_1_5y", "rad_band_gt10y", "rad_inv_u",
    "rad_adj_1_5y", "rad_adj_gt10y", "rad_adj_inv_u", "rad_pal_gt180d",
    "clock_mean_4_inv_u", "clock_max_4_inv_u", "clock_med_inv_u", "clock_any_1_3y", "clock_any_1_5y", "clock_cnt_gt10y",
    "pmed_n", "m_nclass", "m_cls2", "m_cls3", "m_cls5", "m_set2", "m_set3",
    "m_rc_start_365", "m_rc_end_365", "m_cls2_recency", "m_cls5_recency",
    "pmed_band_1_3y", "pmed_band_1_5y", "pmed_band_gt10y", "pmed_inv_u", "pmed_signed_rec",
    "ch_band_1_3y", "ch_band_1_5y", "ch_band_gt10y", "ch_inv_u",
    "pmed_prior_prog", "pmed_prog_on_et", "pmed_neoadj_ch", "pmed_et_recent_end", "pmed_prog_rec_730",
    "esmo_endo_res_ord", "esmo_prim_or_adv", "esmo_any_res", "esmo_et_sens_off", "prior_ai_x_fulv",
    "d_line2", "d_endo_res", "d_fulv_prior", "n_prior_modalities",
    "diag_to_sur_log", "diag_to_med_log", "r_rc_730", "psur_n", "prad_n",
    "ecog_last", "ecog_worst", "ecog_worsen_56", "ecog_worsen_flag", "ecog_ge1_any",
    "qs_base_burden", "qs_last_burden", "qs_worst_burden", "qs_b_w1", "qs_b_w2", "qs_b_w3", "qs_b_w4", "qs_b_w5",
    "wt_chg_42", "wt_loss_ge3", "bmi_base", "bmi_last42", "hr_comb_base", "sbp_mean", "sbp_lt115", "shock_comb",
    "d_lv_recurrent", "d_lv_ecog", "d_lv_grade", "d_lv_prneg", "d_lv_recency", "d_lv_multi",
    "liver_x_dfi15", "liver_x_pmed13", "liver_x_qs", "liver_x_clock", "liver_x_esmo", "lit_risk_score",
]

V5_ULTRA_COLS = [
    "AGEGROUP", "HISTGRAD_clean", "grade_unknown",
    "METALOC4", "d_liver_or_brain", "bone_only", "meta_eq0", "meta_ge2", "d_visceral_n",
    "RECSTATUS2", "er_neg", "THERAPY1", "THERAPY3", "log_sae", "cm_minus_mh_log",
    "dfi_new_lt1y", "dfi_peak_1_3y", "dfi_early_1_5y", "dfi_late_gt10y", "dfi_inv_u",
    "sur_lt180d", "sur_band_1_3y", "sur_inv_u", "rad_band_1_3y", "rad_inv_u", "rad_adj_1_5y", "rad_adj_gt10y",
    "clock_mean_4_inv_u", "clock_med_inv_u", "clock_any_1_5y", "clock_cnt_gt10y",
    "pmed_n", "m_cls2", "m_cls3", "m_cls5", "m_rc_start_365",
    "pmed_band_1_3y", "pmed_band_gt10y", "pmed_inv_u", "pmed_prog_on_et", "pmed_neoadj_ch", "pmed_prog_rec_730",
    "ch_band_1_3y", "ch_band_gt10y", "ch_inv_u",
    "esmo_endo_res_ord", "esmo_any_res", "prior_ai_x_fulv", "n_prior_modalities",
    "diag_to_sur_log",
    "ecog_last", "ecog_worst", "ecog_worsen_56", "ecog_ge1_any",
    "qs_base_burden", "qs_worst_burden", "wt_chg_42", "bmi_last42", "sbp_mean", "sbp_lt115", "shock_comb",
    "d_lv_ecog", "d_lv_grade", "liver_x_clock", "liver_x_esmo", "lit_risk_score",
]


def build_v5_views(main_df, aux_dict):
    """Build multi-view v5 feature matrices (full, compact, ultra) safely aligned to main_df."""
    main_s, aux_s = sanitize_inputs(main_df, aux_dict)
    X_base = _build_cleaned_v4_base(main_s, aux_s)
    rel = _build_relapse_and_clock(main_s, aux_s)
    pro = _build_pro_and_vitals(main_s, aux_s)
    inter = _build_interactions_and_lit(main_s, X_base, rel, pro)

    X_full = pd.concat([X_base, rel, pro, inter], axis=1)
    X_full = X_full.loc[:, ~X_full.columns.duplicated()]
    X_full = X_full.apply(pd.to_numeric, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    X_full.index = np.arange(len(main_df))

    X_compact = X_full.reindex(columns=V5_COMPACT_COLS).copy()
    X_ultra = X_full.reindex(columns=V5_ULTRA_COLS).copy()
    return {"full": X_full, "compact": X_compact, "ultra": X_ultra}



"""v5 diverse survival modeling library (pure offline CPU, zero lifelines dependency).

Implements our final 13-model, 6-orthogonal-paradigm v5 ensemble:
  P1. Exact All-Pairs Smooth Harrell C-index Rankers (Prior-Anchored, ultra & compact):
      - pw_prior_ultra (0.14), pw_prior_compact (0.10)
  P2. Parametric Censored AFT (Unimodal Non-PH Hazard, pure SciPy MLE):
      - aft_loglog_prior_ultra (0.14), aft_lognorm_ultra (0.08)
  P3. OOD-Regularized Proportional Hazards CoxPH (Prior-Anchored + Structured Block-Dropout):
      - cox_prior_compact (0.08), cox_drop_compact (0.08)
  P4. Non-Cox Censoring Formulations (Multi-Horizon IPCW + Vectorized Jackknife RMST):
      - ipcw_lr_ultra (0.08), rmst_rg_ultra (0.06)
  P5. Non-Linear Survival Trees (CatBoost 3-Dist SurvivalAFT + Discrete Survival + ExtraTrees RMST):
      - cb_aft_d3_ultra (0.07), disc_cb_compact (0.04), rmst_et_compact (0.03)
  P6. Smooth Non-Linear Neural & Kernel Survival (Bagged Cox MLP + Multi-Target RBF SVR):
      - cox_mlp_ultra (0.05), svr_multi_rg_ultra (0.05)
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.svm import SVR
from catboost import CatBoostRegressor, CatBoostClassifier



# ==================== Final v5 Ensemble Specification ====================

V5_WEIGHTS = {
    # P1: Exact All-Pairs Smooth Harrell C-index (0.24)
    "pw_prior_ultra": 0.14,
    "pw_prior_compact": 0.10,
    # P2: Parametric Censored AFT — Unimodal Hazard (0.22)
    "aft_loglog_prior_ultra": 0.14,
    "aft_lognorm_ultra": 0.08,
    # P3: OOD-Regularized Proportional Hazards CoxPH (0.16)
    "cox_prior_compact": 0.08,
    "cox_drop_compact": 0.08,
    # P4: Non-Cox Censoring Formulations: IPCW + RMST (0.14)
    "ipcw_lr_ultra": 0.08,
    "rmst_rg_ultra": 0.06,
    # P5: Non-Linear Survival Trees (0.14)
    "cb_aft_d3_ultra": 0.07,
    "disc_cb_compact": 0.04,
    "rmst_et_compact": 0.03,
    # P6: Smooth Non-Linear Neural & Kernel Survival (0.10)
    "cox_mlp_ultra": 0.05,
    "svr_multi_rg_ultra": 0.05,
}

V5_PARADIGMS = {
    "P1_pairwise": ["pw_prior_ultra", "pw_prior_compact"],
    "P2_param_aft": ["aft_loglog_prior_ultra", "aft_lognorm_ultra"],
    "P3_cox_ood": ["cox_prior_compact", "cox_drop_compact"],
    "P4_ipcw_rmst": ["ipcw_lr_ultra", "rmst_rg_ultra"],
    "P5_trees": ["cb_aft_d3_ultra", "disc_cb_compact", "rmst_et_compact"],
    "P6_nn_kernel": ["cox_mlp_ultra", "svr_multi_rg_ultra"],
}

CLINICAL_PRIOR_DIRS = {
    "METALOC4": +0.20, "d_liver_or_brain": +0.18, "METALOC3": +0.12,
    "meta_eq0": -0.18, "bone_only": -0.10, "meta_ge2": +0.08, "d_visceral_n": +0.08,
    "HISTGRAD_clean": +0.12, "RECSTATUS2": -0.10, "er_neg": +0.12,
    "THERAPY1": +0.08, "THERAPY3": +0.08, "AGEGROUP": -0.08,
    "dfi_peak_1_3y": +0.14, "dfi_early_1_5y": +0.14, "dfi_inv_u": +0.14, "dfi_late_gt10y": -0.12,
    "clock_mean_4_inv_u": +0.16, "clock_med_inv_u": +0.14,
    "pmed_band_1_3y": +0.15, "pmed_band_1_5y": +0.12, "pmed_band_gt10y": -0.12, "pmed_inv_u": +0.12,
    "rad_adj_1_5y": +0.10, "rad_adj_gt10y": -0.10, "ch_band_1_3y": +0.12, "ch_band_gt10y": -0.08, "ch_inv_u": +0.10,
    "m_rc_start_365": +0.12, "d_endo_res": +0.12, "d_line2": +0.10, "pmed_prog_on_et": +0.10, "pmed_neoadj_ch": +0.08,
    "esmo_endo_res_ord": +0.14, "esmo_any_res": +0.12, "prior_ai_x_fulv": +0.10,
    "ecog_last": +0.10, "ecog_worst": +0.10, "ecog_worsen_56": +0.08, "ecog_ge1_any": +0.08,
    "qs_base_burden": +0.10, "qs_worst_burden": +0.08, "wt_chg_42": -0.06, "bmi_last42": -0.05,
    "sbp_mean": -0.08, "sbp_lt115": +0.08, "shock_comb": +0.08,
    "d_lv_ecog": +0.10, "d_lv_grade": +0.10, "liver_x_dfi15": +0.10, "lit_risk_score": +0.15,
}


# ==================== Survival Target Transforms ====================

def make_martingale_target(times, events):
    """Exact Nelson-Aalen martingale residual target (higher = earlier progression)."""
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
    """Exact leave-one-out jackknife pseudo-observations of RMST(tau) (vectorized by unique (T, E))."""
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
    """Kaplan-Meier survival risk target (higher = earlier progression = higher risk)."""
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


def nelson_aalen_target(T, E):
    """Log-compressed Nelson-Aalen martingale residual target."""
    mart = make_martingale_target(T, E)
    return np.sign(mart) * np.log1p(np.abs(mart))


# ==================== Leak-Free Fold Preprocessing ====================

def prep_linear(X_tr, X_va_list, clip_z=5.0):
    """Median imputation + StandardScaler + clipping (fit strictly on train fold)."""
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    A = np.clip(sc.fit_transform(imp.fit_transform(X_tr)), -clip_z, clip_z)
    B = [np.clip(sc.transform(imp.transform(xv)), -clip_z, clip_z) for xv in X_va_list]
    return A, B, list(X_tr.columns)


def prep_rank_gauss(X_tr, X_va_list):
    """Empirical training-fold mid-rank Gaussian quantile transform (missing -> 0.0 midpoint).
    Immune to extreme outliers and monotone marginal shifts between Registry and Trial cohorts.
    """
    cols = list(X_tr.columns)
    n_tr, p = X_tr.shape
    A = np.zeros((n_tr, p), dtype=float)
    B = [np.zeros((len(xv), p), dtype=float) for xv in X_va_list]
    for j, c in enumerate(cols):
        tr_raw = X_tr[c].values.astype(float)
        valid = np.isfinite(tr_raw)
        if valid.sum() < 5:
            continue
        tr_v = tr_raw[valid]
        if len(np.unique(tr_v)) <= 3:
            med = float(np.median(tr_v))
            tr_f = np.where(valid, tr_raw, med)
            mu, sd = float(tr_f.mean()), float(tr_f.std())
            sd = sd if sd > 1e-8 else 1.0
            A[:, j] = np.clip((tr_f - mu) / sd, -5.0, 5.0)
            for i, xv in enumerate(X_va_list):
                v = xv[c].values.astype(float)
                v = np.where(np.isfinite(v), v, med)
                B[i][:, j] = np.clip((v - mu) / sd, -5.0, 5.0)
        else:
            sorted_v = np.sort(tr_v)
            m = len(sorted_v)

            def _to_g(arr):
                out = np.zeros(len(arr), dtype=float)
                ok = np.isfinite(arr)
                if ok.any():
                    lo = np.searchsorted(sorted_v, arr[ok], side="left")
                    hi = np.searchsorted(sorted_v, arr[ok], side="right")
                    u = (0.5 * (lo + hi) + 0.5) / (m + 1.0)
                    out[ok] = norm.ppf(np.clip(u, 1e-3, 1.0 - 1e-3))
                return out

            A[:, j] = _to_g(tr_raw)
            for i, xv in enumerate(X_va_list):
                B[i][:, j] = _to_g(xv[c].values.astype(float))
    return A, B, cols


def _build_prior_vec(cols, prior_scale=0.35):
    b0 = np.array([CLINICAL_PRIOR_DIRS.get(c, 0.0) for c in cols], dtype=float)
    nb = np.linalg.norm(b0)
    if nb > 1e-8:
        b0 = b0 * (prior_scale / nb)
    return b0


# ==================== P1: Exact All-Pairs Harrell C-index Ranker ====================

def fit_pairwise_prior(A_tr, T_tr, E_tr, B_va_list, cols, lam=0.8, prior_scale=0.35):
    """Exact unbiased all-comparable-pairs logistic ranker anchored to clinical prior."""
    b0 = _build_prior_vec(cols, prior_scale)
    n, p = A_tr.shape
    ev = np.where(E_tr == 1)[0]
    M = ((T_tr[None, :] > T_tr[ev, None]) | ((T_tr[None, :] == T_tr[ev, None]) & (E_tr[None, :] == 0))).astype(float)
    inv_P = 1.0 / max(float(M.sum()), 1.0)

    def loss_and_grad(beta):
        s = A_tr @ beta
        D = s[ev, None] - s[None, :]
        diff = beta - b0
        loss = inv_P * float(np.sum(M * np.logaddexp(0.0, -D))) + 0.5 * lam * float(diff @ diff)
        Q = M * expit(-D) * inv_P
        ds = np.zeros(n, dtype=float)
        np.add.at(ds, ev, -Q.sum(axis=1))
        ds += Q.sum(axis=0)
        return loss, A_tr.T @ ds + lam * diff

    res = minimize(loss_and_grad, b0.copy(), method="L-BFGS-B", jac=True,
                   options={"maxiter": 80, "ftol": 1e-8, "gtol": 1e-5})
    beta = res.x
    return [B @ beta for B in B_va_list]


# ==================== P2: Exact Parametric Censored AFT (Unimodal Hazard) ====================

def fit_parametric_aft(A_tr, T_tr, E_tr, B_va_list, dist="loglogistic", penalizer=0.35, beta_prior=None):
    """Exact L2-penalized censored MLE for Accelerated Failure Time models:
      log(T) = mu + x^T beta + sigma * eps. Returns risk = -(x^T beta).
    """
    X = np.asarray(A_tr, dtype=float)
    y = np.log(np.clip(np.asarray(T_tr, dtype=float), 1.0, None))
    E = np.asarray(E_tr, dtype=float)
    n, p = X.shape
    b0 = np.zeros(p) if beta_prior is None else -np.asarray(beta_prior, dtype=float)
    inv_n = 1.0 / n

    def nll_and_grad(theta):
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

        diff = beta - b0
        loss = nll * inv_n + 0.5 * penalizer * float(diff @ diff)
        d_mu = -np.sum(dnll_dz) * inv_sig * inv_n
        d_logsig = dnll_dlogsig * inv_n
        d_beta = -(X.T @ dnll_dz) * inv_sig * inv_n + penalizer * diff
        return float(loss), np.concatenate([[d_mu, d_logsig], d_beta])

    init = np.concatenate([[float(np.median(y)), 0.0], b0.copy()])
    res = minimize(nll_and_grad, init, method="L-BFGS-B", jac=True,
                   options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-6})
    beta = res.x[2:]
    return [-(B @ beta) for B in B_va_list]


# ==================== P3: OOD-Regularized Proportional Hazards CoxPH ====================

def cox_l2_fit(X, T, E, W=None, penalizer=1.5, beta_prior=None):
    """Exact L2 / Prior-Anchored Breslow CoxPH via L-BFGS-B."""
    X = np.asarray(X, dtype=float)
    T = np.asarray(T, dtype=float)
    E = np.asarray(E, dtype=int)
    n, p = X.shape
    w = np.ones(n) if W is None else np.asarray(W, dtype=float)
    b0 = np.zeros(p) if beta_prior is None else np.asarray(beta_prior, dtype=float)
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

    def nll_and_grad(beta):
        eta = np.clip(Xs @ beta, -30.0, 30.0)
        mx = eta.max()
        we = ws * np.exp(eta - mx)
        S0 = np.cumsum(we[::-1])[::-1]
        S1 = np.cumsum((we[:, None] * Xs)[::-1], axis=0)[::-1]
        S0g = S0[starts[has_ev]]
        S1g = S1[starts[has_ev]]
        ll = float(ev_wx_sum @ beta) - float(np.sum(ev_w[has_ev] * (np.log(S0g) + mx)))
        grad = ev_wx_sum - (ev_w[has_ev, None] * (S1g / S0g[:, None])).sum(axis=0)
        diff = beta - b0
        f = (-ll + 0.5 * pen * float(diff @ diff)) * inv_n
        gvec = (-grad + pen * diff) * inv_n
        return f, gvec

    res = minimize(nll_and_grad, b0.copy(), method="L-BFGS-B", jac=True,
                   options={"maxiter": 200, "ftol": 1e-11, "gtol": 1e-7})
    return res.x


def fit_block_dropout_cox(A_tr, T_tr, E_tr, B_va_list, cols, penalizer=2.5, drop_p=0.25, n_copies=3, seed=42):
    """Rank-Gauss CoxPH augmented with structured aux-table block dropout (missing-table robust)."""
    blocks = [
        [i for i, c in enumerate(cols) if c.startswith("qs")],
        [i for i, c in enumerate(cols) if c.startswith(("qtcf", "eghr", "qtcat"))],
        [i for i, c in enumerate(cols) if c.startswith(("sbp", "dbp", "hr", "pp_", "shock"))],
        [i for i, c in enumerate(cols) if c.startswith(("wt_", "bmi_"))],
        [i for i, c in enumerate(cols) if c.startswith("ecog_")],
        [i for i, c in enumerate(cols) if c.startswith(("pmed_", "m_", "ch_", "esmo_", "d_endo", "d_line2"))],
    ]
    blocks = [b for b in blocks if b]
    rng = np.random.default_rng(seed)
    n = len(A_tr)
    Xp, Tp, Ep, Wp = [A_tr], [T_tr], [E_tr], [np.ones(n)]
    for _ in range(n_copies):
        Ad = A_tr.copy()
        for blk in blocks:
            m = rng.random(n) < drop_p
            Ad[np.ix_(m, blk)] = 0.0
        Xp.append(Ad); Tp.append(T_tr); Ep.append(E_tr); Wp.append(np.full(n, 0.5 / n_copies))
    beta = cox_l2_fit(np.vstack(Xp), np.concatenate(Tp), np.concatenate(Ep), W=np.concatenate(Wp), penalizer=penalizer)
    return [B @ beta for B in B_va_list]


# ==================== P4: Multi-Horizon IPCW & Vectorized Jackknife RMST ====================

def fit_ipcw_lr(A_tr, T_tr, E_tr, B_va_list, horizons=(365, 730, 1095, 1460), C=0.02):
    """Multi-horizon inverse-probability-of-censoring-weighted logistic risk classifier."""
    eval_G = km_censoring_survival(T_tr, E_tr)
    preds = [np.zeros(len(B)) for B in B_va_list]
    used = 0
    for h in horizons:
        known = ((E_tr == 1) & (T_tr <= h)) | (T_tr > h)
        if known.sum() < 50:
            continue
        yk = ((E_tr[known] == 1) & (T_tr[known] <= h)).astype(int)
        if yk.sum() < 10 or (len(yk) - yk.sum()) < 10:
            continue
        t_eff = np.where(yk == 1, T_tr[known], float(h))
        wk = np.clip(1.0 / eval_G(t_eff), 1.0, 10.0)
        lr = LogisticRegression(C=C, max_iter=300).fit(A_tr[known], yk, sample_weight=wk)
        for i, B in enumerate(B_va_list):
            preds[i] += to_gauss(lr.predict_proba(B)[:, 1])
        used += 1
    return [p / max(used, 1) for p in preds]


# ==================== P5: Non-Linear Survival Trees (CatBoost AFT, Discrete, ET RMST) ====================

def fit_cb_aft_3d(X_tr, T_tr, E_tr, X_va_list, depth=3, iters=420, l2=22.0, seed=42):
    """CatBoost native SurvivalAft blending Normal + Logistic + Extreme (Weibull) distributions."""
    y_cb = np.column_stack([T_tr, np.where(E_tr == 1, T_tr, -1.0)])
    preds = [np.zeros(len(xv)) for xv in X_va_list]
    configs = [("Normal", 1.2, 0), ("Logistic", 1.2, 100), ("Extreme", 1.0, 200)]
    for dist, scale, off in configs:
        cb = CatBoostRegressor(
            loss_function=f"SurvivalAft:dist={dist};scale={scale}", eval_metric="SurvivalAft",
            iterations=iters, learning_rate=0.025, depth=depth, l2_leaf_reg=l2,
            subsample=0.75, rsm=0.5, random_seed=seed + off, thread_count=4, verbose=False
        ).fit(X_tr, y_cb, verbose=False)
        for i, xv in enumerate(X_va_list):
            preds[i] += to_gauss(-cb.predict(xv)) / len(configs)
    return preds


def fit_discrete_cb(X_tr, T_tr, E_tr, X_va_list, cuts=(180, 280, 400, 540, 720, 950, 1250, 1650), seed=42):
    """Landmark-aligned (Day 99) censoring-exposure-weighted discrete-time hazard -> -RMST(S(t))."""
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
        cens_in = (e_i == 0) & (t_i <= hi)
        w_i = np.where(cens_in, np.clip((t_i - lo) / (hi - lo), 0.05, 1.0), 1.0)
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


# ==================== P6: Smooth Non-Linear Neural & Kernel Survival ====================

def fit_cox_mlp(X_tr_s, T_tr, E_tr, X_va_s_list, hidden=16, lam=0.10, seed=42, n_bag=5):
    """Pure-NumPy bagged 1-hidden-layer tanh MLP optimizing L2-penalized Breslow CoxPH."""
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


# ==================== Unified 13-Model Fold Trainer ====================

def fit_predict_v5_fold(views_tr, T_tr, E_tr, views_va_list, seed=42):
    """Fit all 13 v5 survival models on one training fold and predict on each validation/test view dict.

    Parameters
    ----------
    views_tr : dict with keys 'compact', 'ultra' (DataFrames)
    views_va_list : list of dicts with keys 'compact', 'ultra'
    Returns
    -------
    dict mapping each of the 13 model names -> list of 1D risk arrays matching views_va_list.
    """
    Xc_tr, Xu_tr = views_tr["compact"], views_tr["ultra"]
    Xc_vas = [v["compact"] for v in views_va_list]
    Xu_vas = [v["ultra"] for v in views_va_list]
    n_va = len(views_va_list)

    Au_tr, Au_vas, u_cols = prep_rank_gauss(Xu_tr, Xu_vas)
    Ac_tr, Ac_vas, c_cols = prep_rank_gauss(Xc_tr, Xc_vas)
    Lu_tr, Lu_vas, _ = prep_linear(Xu_tr, Xu_vas)
    Lc_tr, Lc_vas, _ = prep_linear(Xc_tr, Xc_vas)

    b0_u = _build_prior_vec(u_cols, prior_scale=0.35)
    b0_c = _build_prior_vec(c_cols, prior_scale=0.35)

    out = {}

    # P1: Exact All-Pairs Smooth Harrell C-index Rankers
    out["pw_prior_ultra"] = fit_pairwise_prior(Au_tr, T_tr, E_tr, Au_vas, u_cols, lam=0.8, prior_scale=0.35)
    out["pw_prior_compact"] = fit_pairwise_prior(Ac_tr, T_tr, E_tr, Ac_vas, c_cols, lam=1.5, prior_scale=0.35)

    # P2: Parametric Censored AFT (Unimodal Non-PH Hazard)
    out["aft_loglog_prior_ultra"] = fit_parametric_aft(
        Au_tr, T_tr, E_tr, Au_vas, dist="loglogistic", penalizer=0.50, beta_prior=b0_u
    )
    out["aft_lognorm_ultra"] = fit_parametric_aft(
        Au_tr, T_tr, E_tr, Au_vas, dist="lognormal", penalizer=0.35, beta_prior=None
    )

    # P3: OOD-Regularized Proportional Hazards CoxPH
    beta_prior_c = cox_l2_fit(Ac_tr, T_tr, E_tr, penalizer=3.0, beta_prior=b0_c)
    out["cox_prior_compact"] = [B @ beta_prior_c for B in Ac_vas]
    out["cox_drop_compact"] = fit_block_dropout_cox(
        Ac_tr, T_tr, E_tr, Ac_vas, c_cols, penalizer=2.5, drop_p=0.25, n_copies=3, seed=seed
    )

    # P4: Non-Cox Censoring Formulations (IPCW + Jackknife RMST)
    out["ipcw_lr_ultra"] = fit_ipcw_lr(Lu_tr, T_tr, E_tr, Lu_vas, horizons=(365, 730, 1095, 1460), C=0.02)

    rmst_targets = [fast_jackknife_rmst(T_tr, E_tr, tau) for tau in (730.0, 1095.0, 1460.0)]
    rmst_rg_preds = [np.zeros(len(B)) for B in Au_vas]
    rmst_et_preds = [np.zeros(len(B)) for B in Lc_vas]
    for h_idx, y_po in enumerate(rmst_targets):
        rd = RidgeCV(alphas=np.logspace(1.0, 4.0, 15)).fit(Au_tr, y_po)
        for i, B in enumerate(Au_vas):
            rmst_rg_preds[i] += to_gauss(-rd.predict(B)) / len(rmst_targets)
        et = ExtraTreesRegressor(
            n_estimators=220, max_depth=8, min_samples_leaf=12, max_features=0.4,
            random_state=seed + 100 * h_idx, n_jobs=4
        ).fit(Lc_tr, y_po)
        for i, B in enumerate(Lc_vas):
            rmst_et_preds[i] += to_gauss(-et.predict(B)) / len(rmst_targets)
    out["rmst_rg_ultra"] = rmst_rg_preds

    # P5: Non-Linear Survival Trees (CatBoost 3-Dist AFT + CatBoost Discrete + ExtraTrees RMST)
    out["cb_aft_d3_ultra"] = fit_cb_aft_3d(Xu_tr, T_tr, E_tr, Xu_vas, depth=3, iters=420, l2=22.0, seed=seed)
    out["disc_cb_compact"] = fit_discrete_cb(Xc_tr, T_tr, E_tr, Xc_vas, seed=seed)
    out["rmst_et_compact"] = rmst_et_preds

    # P6: Smooth Non-Linear Neural & Kernel Survival
    out["cox_mlp_ultra"] = fit_cox_mlp(Lu_tr, T_tr, E_tr, Lu_vas, hidden=16, lam=0.10, seed=seed + 50, n_bag=5)

    y_km = km_survival_target(T_tr, E_tr)
    y_na = nelson_aalen_target(T_tr, E_tr)
    y_rm = -rmst_targets[1] / (rmst_targets[1].std() + 1e-8)
    svr_preds = [np.zeros(len(B)) for B in Au_vas]
    for yt, C_s in [(y_km, 0.25), (y_na, 0.25), (y_rm, 0.35)]:
        sv = SVR(kernel="rbf", C=C_s, epsilon=0.05).fit(Au_tr, yt)
        for i, B in enumerate(Au_vas):
            svr_preds[i] += to_gauss(sv.predict(B)) / 3.0
    out["svr_multi_rg_ultra"] = svr_preds

    return out


def blend_v5_predictions(pred_dict, idx=None, weights=None):
    """Gaussian-quantile weighted blend of the 13 v5 model predictions."""
    w_map = V5_WEIGHTS if weights is None else weights
    acc = 0.0
    for m, w in w_map.items():
        arr = pred_dict[m][idx] if idx is not None else pred_dict[m]
        acc = acc + w * to_gauss(arr)
    return np.asarray(acc, dtype=float)


# ==================== Offline Submission Runner ====================

def run_submission():
    t0 = time.time()
    train_raw, aux_raw = load_raw_data()
    test_raw, aux_test = load_test_data()

    T = train_raw["PROGRESSDAY"].values.astype(float)
    E = train_raw["PROGRESS"].values.astype(int)
    rct_mask = get_rct_proxy_mask(train_raw, aux_raw)
    splits = get_15fold_splits(train_raw)
    nf = len(splits)

    views_tr_all = build_v5_views(train_raw, aux_raw)
    views_te_all = build_v5_views(test_raw, aux_test)
    assert list(views_tr_all["compact"].columns) == list(views_te_all["compact"].columns)
    assert list(views_tr_all["ultra"].columns) == list(views_te_all["ultra"].columns)

    st_te = _num(test_raw["STUDYTYPE"]).fillna(2).astype(int).values if "STUDYTYPE" in test_raw.columns else np.full(len(test_raw), 2, dtype=int)
    print(
        f"train={len(train_raw)} test={len(test_raw)} "
        f"compact={views_tr_all['compact'].shape[1]} ultra={views_tr_all['ultra'].shape[1]} "
        f"folds={nf} test STUDYTYPE counts={dict(zip(*np.unique(st_te, return_counts=True)))}",
        flush=True,
    )

    model_names = list(V5_WEIGHTS.keys())
    oof_fold = {m: [] for m in model_names}
    oof = {m: np.zeros(len(train_raw), dtype=float) for m in model_names}
    oof_cnt = np.zeros(len(train_raw), dtype=float)
    te_fold = {m: [] for m in model_names}

    v_te = {"compact": views_te_all["compact"], "ultra": views_te_all["ultra"]}

    for f, (tr_idx, va_idx) in enumerate(splits):
        tf = time.time()
        v_tr = {"compact": views_tr_all["compact"].iloc[tr_idx], "ultra": views_tr_all["ultra"].iloc[tr_idx]}
        v_va = {"compact": views_tr_all["compact"].iloc[va_idx], "ultra": views_tr_all["ultra"].iloc[va_idx]}
        fp = fit_predict_v5_fold(v_tr, T[tr_idx], E[tr_idx], [v_va, v_te], seed=42 + f)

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

    # 15-fold OOF metrics and sign check
    v5_fold = [
        sum(V5_WEIGHTS[m] * to_gauss(oof_fold[m][f]) for m in model_names)
        for f in range(nf)
    ]
    c_all = [harrell_c_index(T[vi], v5_fold[f], E[vi]) for f, (_, vi) in enumerate(splits)]
    c_rct = [
        harrell_c_index(T[vi][rct_mask[vi]], v5_fold[f][rct_mask[vi]], E[vi][rct_mask[vi]])
        for f, (_, vi) in enumerate(splits)
    ]
    v5_oof = sum(V5_WEIGHTS[m] * to_gauss(oof[m]) for m in model_names)
    pooled_all = harrell_c_index(T, v5_oof, E)
    pooled_rct = harrell_c_index(T[rct_mask], v5_oof[rct_mask], E[rct_mask])

    print(
        f"\n=== {nf}-fold OOF ===\n"
        f"  v5 | CV_all={np.mean(c_all):.4f}+-{np.std(c_all):.4f} "
        f"| CV_rct_proxy={np.mean(c_rct):.4f}+-{np.std(c_rct):.4f} "
        f"| pooled_oof={pooled_all:.4f} (rct={pooled_rct:.4f})",
        flush=True,
    )
    assert pooled_all > 0.62, f"v5 appears sign-flipped or degraded (C={pooled_all:.4f})"

    # Combine 15-fold test predictions using within-STUDYTYPE Gaussian rank normalization
    comp = {m: np.mean(te_fold[m], axis=0) for m in model_names}
    final = np.zeros(len(test_raw), dtype=float)
    for m, w in V5_WEIGHTS.items():
        final += w * cohort_gauss(comp[m], st_te)
    final = np.asarray(final, dtype=float)

    sub = pd.DataFrame({ID: test_raw[ID].astype(str).values, "prediction": final})
    ss_path = DATA_DIR / "sample_submission.csv"
    if ss_path.is_file():
        sample = pd.read_csv(ss_path, dtype={ID: str})
        assert len(sample) == len(sub), (len(sample), len(sub))
        if not (sample[ID].values == sub[ID].values).all():
            print("reordering submission to sample_submission USUBJID order", flush=True)
            mp = dict(zip(sub[ID], sub["prediction"]))
            sub = pd.DataFrame({ID: sample[ID].values, "prediction": [mp[u] for u in sample[ID]]})
    assert list(sub.columns) == [ID, "prediction"]
    assert len(sub) == len(test_raw)
    assert np.isfinite(sub["prediction"].values).all(), "non-finite final predictions"
    sub.to_csv(OUT / "submission.csv", index=False)

    dbg = pd.DataFrame({ID: test_raw[ID].astype(str).values, "STUDYTYPE": st_te, "v5": final})
    for m in model_names:
        dbg[m] = comp[m]
    dbg.to_csv(OUT / "test_components.csv", index=False)

    print("\n=== submission.csv ===", flush=True)
    print("shape", sub.shape, flush=True)
    print(sub.head(10).to_string(), flush=True)
    p = sub["prediction"].values
    print(f"min={p.min():.4f} max={p.max():.4f} mean={p.mean():.4f} std={p.std():.4f}", flush=True)
    for s in np.unique(st_te):
        ps = final[st_te == s]
        print(f"  STUDYTYPE={s}: n={len(ps)} std={ps.std():.4f} min={ps.min():.4f} max={ps.max():.4f}", flush=True)

    with open(OUT / "sub_report.json", "w") as fp:
        json.dump(
            {
                "oof": {
                    "CV_all": float(np.mean(c_all)),
                    "CV_all_std": float(np.std(c_all)),
                    "CV_rct_proxy": float(np.mean(c_rct)),
                    "CV_rct_proxy_std": float(np.std(c_rct)),
                    "pooled_oof": float(pooled_all),
                    "pooled_oof_rct": float(pooled_rct),
                },
                "n_test": int(len(sub)),
                "folds": nf,
                "features": {
                    "compact": int(views_tr_all["compact"].shape[1]),
                    "ultra": int(views_tr_all["ultra"].shape[1]),
                },
                "weights": V5_WEIGHTS,
                "runtime_sec": round(time.time() - T_START, 1),
            },
            fp,
            indent=2,
        )
    print(f"total runtime {time.time()-T_START:.0f}s", flush=True)


if __name__ == "__main__":
    run_submission()
