"""Novartis BC v11: Rule-C(13)(c)-Compliant Shift-Pure 5-Paradigm Two-Study Survival Ensemble.

Self-contained offline Kaggle CPU script (zero external datasets/wheels, zero lifelines, zero PyTorch, ~7-9 min for 15 folds).

Design principles (validated on 15-fold matched CV + Shifted Stress + 6-Split Zero-Shot LOSO + Label-Shuffle):
  1. 100% Rule C(13)(c) Compliant:
     - ZERO guessed semantic meanings on masked columns (METALOC1-6, RECSTATUS1-3, THERAPY1-4, PTMEDNAM1-6,
       MHHLG/MHSOC/CMATC/SAEHLG/SAESOC/CTCHLG/CTCSOC).
     - All masked codes enter strictly as numbered codes, symmetric counts, or symmetric interactions
       identical across every code index, with all effects learned exclusively from train.csv.
     - Uses ONLY officially documented Kaggle data-page definitions:
       EORTC QLQ-C30/BR23 (SCORE1/2/5 higher=better, SCORE3/4 higher=worse), RADIOLOC1..6,
       RADIOENDDAY/RADIOSET, PTMEDSET/PTMEDREAS/PTMEDBRESP, HISTGRAD, STAGEINIT/STAGEBSL, VS, ECOG, ECG
       (strictly omitting QRSINTERV/PRINTERV absent in Trial ECG).
     - Removes P1_fork (weakest CV/LOSO & sparse/isna traps on Trial) and zero-inflated WSQA.
  2. Five Genuinely Orthogonal Survival Paradigms with Two-Study Specialization:
     - P8_shift_pure (45% Trial / 35% Reg) — 79 pure shift-invariant clinical cols (ZERO sparse codes,
       ZERO raw AE/CTC/MH/CM counts, ZERO isna flags) + 15 verified same_dir=True clinical features
       (paired Days 60-99 vs -30..29 window changes on ECOG/WT%/SBP/HR/QT/QTcF, non-monotonic METALOC
       counts, 366-1095d prior-med band, shock index, QoL*ECOG reserve/symptoms, RADIOENDDAY):
       5 non-Cox objectives: Pure-NumPy Pairwise-Ranking MLP + 5-Horizon IPCW LR + 5-Horizon IPCW CatBoost
       + Discrete-Time Hazard CatBoost (-RMST) + 3-Horizon Jackknife-RMST (RidgeCV + ExtraTrees).
     - P5_v2 (20% Trial / 25% Reg) — 83 Domain-Recency v2 cols (79 pure cols + fold/cohort percentile-ranked
       CTCCOUNT/SAECOUNT/MHCOUNT ONLY): 50% Smooth/Kernel (ProbitCoxRidge + exact RKHS spectral Poly2 gap=0 & 0.5)
       + 50% Depth-2 Trees (XGBCox + CatBoost Cox + MultiScaleCatAFT).
     - P3_v2 (15% Trial / 15% Reg) — 176 curated documented physiological/prior cols (ZERO AE/MH/sparse counts,
       empty-QS2 safe): rebalanced 55% Smooth/Kernel (Poly2 gap=0/0.5 + SplinePairwise + FISTA ENet + ProbitCox)
       + 45% Depth-2 Trees (MultiScaleCatAFT + XGBCox + CatBoost Cox).
     - P2_trio (10% Trial / 10% Reg) — by_day dedup Clinical Cox Trio (Registry: full+core+compact;
       Trial: shift-safe core+compact only).
     - P6_v7 (10% Trial / 15% Reg) — 120-col 50/50 historical anchor (parametric Log-Logistic/Log-Normal AFT,
       CIBMTR factorized, Block-Dropout Cox, Cox MLP, XGB AFT, Discrete CB, RMST).
  3. Two-Study Routing & Test-Time Robustness:
     - Registry (STUDYTYPE != 1): 35% P8 + 25% P5_v2(train-CDF pct) + 15% P3_v2 + 10% P2(reg) + 15% P6_v7.
     - Trial    (STUDYTYPE == 1): 45% P8 + 20% P5_v2(within-ST1 pct when n>=20) + 15% P3_v2 + 10% P2(trial) + 10% P6_v7.
     - Empty-table & missing-column safe across all 8 auxiliary tables and main table.
     - Within-STUDYTYPE Gaussian rank normalization on all test predictions.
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
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer
import xgboost as xgb

OUT = Path("/kaggle/working") if os.path.isdir("/kaggle/working") else Path(".")
SEEDS = [42, 1024, 2026]
N_SPLITS = 5
AUX_NAMES = ["ECG", "ECOG", "PriorMED", "PriorRAD", "PriorSUR", "QS1", "QS2", "VS"]
ID = "USUBJID"
YEAR = 365.25

TOTAL_COLS = ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT")
PCT_TOTAL_COLS = ("CTCCOUNT", "SAECOUNT", "MHCOUNT")
SPARSE_PFX = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
SITES = [f"METALOC{k}" for k in range(1, 7)]
RECS = [f"RECSTATUS{k}" for k in (1, 2, 3)]

MAIN_REQUIRED_COLS = [
    "AGEGROUP", "MENOSTAT", "ETHNIC", "STAGEINIT", "STAGEBSL", "META", "LOC",
    *SITES, *RECS, "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4",
    "HISTGRAD", "STAGEINITDAY", "AEACNRIB", *TOTAL_COLS, "STUDYTYPE",
]

AUX_REQUIRED_COLS = {
    "ECOG": ["USUBJID", "ECOGDAY", "ECOG"],
    "VS": ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"],
    "ECG": ["USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "RRINTERV", "QTINTERCAT", "EGHEARTRAT"],
    "QS1": ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"],
    "QS2": ["USUBJID", "QSDAY", "SCORE4", "SCORE5"],
    "PriorMED": ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"],
    "PriorRAD": ["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"],
    "PriorSUR": ["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"],
}

VISIT_TABLES = {
    "VS": ("v_", "VSTESTDAY", "HRTRATE DIABP SYSBP WEIGHT BMI"),
    "ECOG": ("e_", "ECOGDAY", "ECOG"),
    "ECG": ("g_", "ECGDAY", "QTCFTIME QTINTERV RRINTERV EGHEARTRAT QTINTERCAT"),
    "QS1": ("q_", "QSDAY", "SCORE1 SCORE2 SCORE3"),
    "QS2": ("q_", "QSDAY", "SCORE4 SCORE5"),
}

SPLINE_BIO_COLS = {
    "p_logdx", "m_recency_start_730", "m_recency_end_365", "m_last_start_over_dx",
    "r_log_last_end", "v_PULSE_PRESSURE_mean", "v_SHOCK_INDEX_mean", "v_SYSBP_mean",
    "v_BMI_mean", "v_wpct_last", "g_QTINTERV_delta", "g_QTCF_R_mean",
    "g_EGHEARTRAT_delta", "q_GLOBAL_RESERVE_mean", "q_SCORE2_mean", "q_SCORE5_mean", "e_ECOG_mean",
}

P5_ADD_EXT_COLS = [
    "wchg_ecog", "wchg_wt_pct", "wchg_sbp", "wchg_hr", "wchg_qt", "wchg_qtcf",
    "nmeta_eq0", "nmeta_eq2", "nmeta_ge2", "pm_start_366_1095",
]
P5_ADD_BIO_COLS = [
    "v_SHOCK_INDEX_mean", "q_ecog_x_res", "q_ecog_x_symp", "q_GLOBAL_RESERVE_mean", "r_log_last_end",
]

V7_SMOOTH = ["spline_cox_drop", "spline_pw", "spline_aft", "ipcw_lr", "cox_mlp", "spline_rmst"]
V7_TREE = ["cb_aft_3d", "cb_cox", "cb_disc", "cibmtr_fact", "xgb_aft_d3", "et_rmst_km"]

W_REG = {"P8_shift_pure": 0.35, "P5_v2": 0.25, "P3_v2": 0.15, "P2_trio_reg": 0.10, "P6_v7": 0.15}
W_TRIAL = {"P8_shift_pure": 0.45, "P5_v2_tr": 0.20, "P3_v2": 0.15, "P2_trio_tr": 0.10, "P6_v7": 0.10}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _yes(c):
    return c.astype(float)


def _tally(tbl, cond):
    return cond.groupby(tbl[ID]).sum()


def _rec(days_ago, tau):
    arr = np.asarray(days_ago, dtype=float)
    ok = np.isfinite(arr) & (arr >= 0.0)
    return np.where(ok, 1.0 / (1.0 + np.where(ok, arr, 0.0) / float(tau)), 0.0)


def _nanmean_stack(arrays):
    M = np.vstack([np.asarray(a, dtype=float) for a in arrays])
    cnt = np.sum(np.isfinite(M), axis=0)
    s = np.nansum(M, axis=0)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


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


def probit_rank(x):
    a = np.asarray(x, dtype=float)
    n = len(a)
    r = rankdata(a, method="average")
    if n <= 4:
        return r / float(max(n, 1)) - 0.5
    return norm.ppf(np.clip((r - 0.5) / float(n), 1e-4, 1.0 - 1e-4))


def cohort_gauss(x, st, min_group=10):
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    if not finite.all():
        fill = float(np.nanmedian(x[finite])) if finite.any() else 0.0
        x = np.where(finite, x, fill)
    out = probit_rank(x)
    for s in np.unique(st):
        m = st == s
        if m.sum() >= min_group:
            out[m] = probit_rank(x[m])
    return out


class PairEngine:
    """Exact lifelines-compatible Harrell's C-index (includes same-day censored ties)."""
    def __init__(self, times, events):
        t = np.asarray(times, dtype=float)
        e = np.asarray(events, dtype=bool)
        first = np.flatnonzero(e)
        later = t[first][:, None] < t[None, :]
        same_c = (t[first][:, None] == t[None, :]) & (~e[None, :])
        rows, cols = np.nonzero(later | same_c)
        self.i = first[rows]
        self.j = cols

    def __call__(self, scores):
        if len(self.i) == 0:
            return 0.5
        s = np.asarray(scores, dtype=float)
        a, b = s[self.i], s[self.j]
        return float((np.count_nonzero(a > b) + 0.5 * np.count_nonzero(a == b)) / len(a))


def cindex(times, events, scores):
    return PairEngine(times, events)(scores)


def get_rct_proxy_mask(train, aux):
    ecog_df = aux["ECOG"].copy()
    ecog_df[ID] = ecog_df[ID].astype(str)
    ecog_df["ECOGDAY"] = _num(ecog_df["ECOGDAY"])
    ecog_df["ECOG"] = _num(ecog_df["ECOG"])
    ecog_base = ecog_df[ecog_df["ECOGDAY"] <= 0].sort_values("ECOGDAY").groupby(ID)["ECOG"].last()
    ecog_fu = ecog_df[ecog_df["ECOGDAY"] >= 28].groupby(ID)["ECOG"].count()
    vs_df = aux["VS"].copy()
    vs_df[ID] = vs_df[ID].astype(str)
    vs_df["VSTESTDAY"] = _num(vs_df["VSTESTDAY"])
    vs_base = vs_df[vs_df["VSTESTDAY"] <= 0].groupby(ID).size()
    vs_fu = vs_df[vs_df["VSTESTDAY"] >= 28].groupby(ID).size()
    ecg_any = aux["ECG"].assign(**{ID: aux["ECG"][ID].astype(str)}).groupby(ID).size()
    qs1_any = aux["QS1"].assign(**{ID: aux["QS1"][ID].astype(str)}).groupby(ID).size()
    ids = train[ID].astype(str)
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
        for tr_i, va_i in skf.split(train, strata):
            splits.append((tr_i, va_i))
    return splits


# ==================== Shared Trajectory & Window Helpers ====================

def trajectory(tbl, day_col, val_col, prefix):
    if len(tbl) == 0 or day_col not in tbl.columns or val_col not in tbl.columns:
        return None
    d = tbl[[ID, day_col, val_col]].copy()
    d[day_col] = _num(d[day_col])
    d[val_col] = _num(d[val_col])
    d = d.dropna().sort_values([ID, day_col])
    if d.empty:
        return None
    x, y = d[day_col].astype(float), d[val_col].astype(float)
    by = d.groupby(ID)[val_col]
    n = (x * 0 + 1).groupby(d[ID]).sum()
    sx = x.groupby(d[ID]).sum()
    sy = y.groupby(d[ID]).sum()
    sxx = (x * x).groupby(d[ID]).sum()
    sxy = (x * y).groupby(d[ID]).sum()
    spread = n * sxx - sx * sx
    out = by.agg(["first", "last", "min", "max", "mean"])
    out["slope"] = (n * sxy - sx * sy) / spread.where(spread > 1e-9) * 30.0
    dist = d[day_col].abs() + 1000.0 * (d[day_col] > 0)
    near = d.assign(dist=dist)[d[day_col] <= 14].sort_values([ID, "dist"], kind="stable")
    out["base"] = near.groupby(ID)[val_col].first()
    out["late"] = d[d[day_col] >= 56].groupby(ID)[val_col].last()
    out["dlate"] = out["late"] - out["base"]
    return out.add_prefix(prefix)


def by_day(table, day, value, old="clip"):
    cols_out = ["last", "median", "mean", "max", "base", "recent", "change"]
    if len(table) == 0 or day not in table.columns or value not in table.columns:
        return pd.DataFrame(columns=cols_out)
    t = table[[ID, day, value]].copy()
    t[day] = _num(t[day])
    t[value] = _num(t[value])
    t = t.dropna(subset=[day])
    t[day] = t[day].clip(lower=-365.0) if old == "clip" else t[day]
    if old != "clip":
        t = t[t[day] >= -365.0]
    d = t.groupby([ID, day])[value].median().dropna().reset_index()
    if d.empty:
        return pd.DataFrame(columns=cols_out)
    g = d.groupby(ID)[value]
    out = g.agg(["last", "median", "mean", "max"])
    near = d[d[day] <= 14].assign(far=lambda z: z[day].abs()).sort_values([ID, "far", day])
    out["base"] = near.groupby(ID)[value].first()
    out["recent"] = d[d[day] > 14].groupby(ID)[value].last()
    out["change"] = out["recent"] - out["base"]
    return out


def build_window_and_meta_extras(base, tabs):
    """100% Rule-C(13)(c)-compliant documented paired window changes (Days 60-99 minus -30..29),
    prior-med 366-1095d band, and non-monotonic METALOC count indicators."""
    b_raw, lt = sanitize_inputs(base, tabs)
    b = b_raw.set_index(ID)
    ids = b.index
    out = pd.DataFrame(index=ids)

    def win_chg(tbl, dc, vc, do_pct=False):
        if len(tbl) == 0 or dc not in tbl.columns or vc not in tbl.columns:
            return pd.Series(np.nan, index=ids), pd.Series(np.nan, index=ids)
        d = tbl[[ID, dc, vc]].copy()
        d[dc] = _num(d[dc])
        d[vc] = _num(d[vc])
        d = d.dropna()
        if d.empty:
            return pd.Series(np.nan, index=ids), pd.Series(np.nan, index=ids)
        d = d.groupby([ID, dc])[vc].median().reset_index()
        early = d[(d[dc] >= -30) & (d[dc] <= 29)].groupby(ID)[vc].mean()
        mid = d[(d[dc] >= 30) & (d[dc] <= 59)].groupby(ID)[vc].mean()
        late = d[(d[dc] >= 60) & (d[dc] <= 99)].groupby(ID)[vc].mean()
        chg = (late - early).reindex(ids)
        if do_pct:
            chg = (100.0 * chg / early.reindex(ids).replace(0, np.nan)).clip(-30.0, 30.0)
        acc = ((late - mid) - (mid - early)).reindex(ids)
        return chg, acc

    vs = lt["VS"].copy()
    for c in ["VSTESTDAY", "WEIGHT", "SYSBP", "DIABP", "HRTRATE"]:
        vs[c] = _num(vs[c])
    ecg = lt["ECG"].copy()
    for c in ["ECGDAY", "QTCFTIME", "QTINTERV"]:
        ecg[c] = _num(ecg[c])
    if len(ecg):
        ecg["QTCFTIME"] = ecg["QTCFTIME"].clip(300, 650)

    out["wchg_ecog"], _ = win_chg(lt["ECOG"], "ECOGDAY", "ECOG")
    out["wchg_wt_pct"], _ = win_chg(vs, "VSTESTDAY", "WEIGHT", do_pct=True)
    out["wchg_sbp"], out["wacc_sbp"] = win_chg(vs, "VSTESTDAY", "SYSBP")
    out["wchg_hr"], _ = win_chg(vs, "VSTESTDAY", "HRTRATE")
    out["wchg_qt"], _ = win_chg(ecg, "ECGDAY", "QTINTERV")
    out["wchg_qtcf"], _ = win_chg(ecg, "ECGDAY", "QTCFTIME")

    sites = pd.DataFrame({f"M{k}": _num(b[f"METALOC{k}"]) for k in range(1, 7)}, index=ids).sum(axis=1, min_count=1)
    out["nmeta_eq0"] = (sites == 0).where(sites.notna()).astype(float)
    out["nmeta_eq1"] = (sites == 1).where(sites.notna()).astype(float)
    out["nmeta_eq2"] = (sites == 2).where(sites.notna()).astype(float)
    out["nmeta_ge2"] = (sites >= 2).where(sites.notna()).astype(float)

    pmed = lt["PriorMED"].copy()
    if len(pmed):
        ms_ago = (-_num(pmed["PTMEDSTARTDAY"]).groupby(pmed[ID]).max()).reindex(ids)
        me_ago = (-_num(pmed["PTMEDENDDAY"]).groupby(pmed[ID]).max()).reindex(ids)
        out["pm_start_366_1095"] = ((ms_ago >= 366) & (ms_ago <= 1095)).astype(float)
        out["pm_end_0_365"] = ((me_ago >= 0) & (me_ago <= 365)).astype(float)
    else:
        out["pm_start_366_1095"] = 0.0
        out["pm_end_0_365"] = 0.0

    return out.replace([np.inf, -np.inf], np.nan).astype(float).reset_index(drop=True)


# ==================== Base Helper Table for P3 Bio Features ====================

def build_f0_base(base, tabs, sparse_ref=None):
    b_raw, lt = sanitize_inputs(base, tabs)
    b = b_raw.set_index(ID)
    site = {k: _num(b[f"METALOC{k}"]) for k in range(1, 7)}
    known_day = _num(b["STAGEINITDAY"])
    st_init = _num(b["STAGEINIT"])
    hg = _num(b["HISTGRAD"])
    cols = dict(
        p_age=_num(b["AGEGROUP"]),
        p_meno=_num(b["MENOSTAT"]),
        p_eth_cauc=_yes(_num(b["ETHNIC"]) == 1),
        p_stageinit=st_init,
        p_denovo=_yes(st_init == 8).where(st_init.notna()),
        p_stagebsl=_num(b["STAGEBSL"]),
        p_dx_days=-known_day,
        p_logdx=np.log1p((-known_day).clip(lower=0)),
        p_meta=_num(b["META"]),
        p_loc=_num(b["LOC"]),
    )
    cols.update({f"p_metaloc{k}": v for k, v in site.items()})
    cols["p_nmeta"] = pd.DataFrame(site, index=b.index).sum(axis=1, min_count=1)
    cols.update({f"p_rec{k}": _num(b[f"RECSTATUS{k}"]) for k in (1, 2, 3)})
    cols["p_grade"] = hg.mask(hg.isin([98, 99]))
    ae = _num(b["AEACNRIB"])
    cols.update({f"p_ae_rib{k}": _yes(ae == k) for k in (1, 2)})
    for k in range(1, 5):
        cols[f"p_ther{k}"] = _num(b[f"THERAPY{k}"])

    sp_cols = list(sparse_ref) if sparse_ref is not None else [c for c in b.columns if c.startswith(SPARSE_PFX)]
    P = pd.DataFrame(cols, index=b.index)

    V = pd.DataFrame(index=b.index)
    vs = lt["VS"].copy()
    if len(vs):
        vs["HEIGHT"] = _num(vs["HEIGHT"])
        vs["WEIGHT"] = _num(vs["WEIGHT"])
        h_med = vs[ID].map(vs.groupby(ID)["HEIGHT"].median())
        lt["VS"] = vs.assign(BMI=vs["WEIGHT"] / (h_med / 100.0) ** 2)
    if len(lt["ECG"]):
        lt["ECG"] = lt["ECG"].assign(QTCFTIME=_num(lt["ECG"]["QTCFTIME"]).clip(300, 650))
    for name, (pfx, dc, vals) in VISIT_TABLES.items():
        t = lt[name]
        if len(t):
            parts = [trajectory(t, dc, v, f"{pfx}{v}_") for v in vals.split() if v in t.columns]
            ne = [p for p in parts if p is not None]
            if ne:
                V = V.join(ne)
    if "v_WEIGHT_base" in V.columns and "v_WEIGHT_late" in V.columns:
        V["v_wpct"] = 100.0 * (V["v_WEIGHT_late"] - V["v_WEIGHT_base"]) / V["v_WEIGHT_base"]
        V["v_wpct_last"] = 100.0 * (V["v_WEIGHT_last"] - V["v_WEIGHT_first"]) / V["v_WEIGHT_first"]
    if "e_ECOG_last" in V.columns and "e_ECOG_first" in V.columns:
        V["e_worse"] = _yes(V["e_ECOG_last"] > V["e_ECOG_first"]).where(V["e_ECOG_last"].notna())

    med, rad, sur = lt["PriorMED"].copy(), lt["PriorRAD"].copy(), lt["PriorSUR"].copy()
    c_d, d_d, order = {}, {}, []
    def _cnt(k, s): c_d[k] = s; order.append(k)
    def _val(k, s): d_d[k] = s; order.append(k)
    if len(med):
        for col in ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]:
            med[col] = _num(med[col])
        br = med["PTMEDBRESP"]
        med["PTMEDBRESP"] = br.where(~br.isin([98, 99]))
        g, st, en = med.groupby(ID), med["PTMEDSTARTDAY"], med["PTMEDENDDAY"]
        _cnt("m_n", g.size()); _val("m_nclass", g["PTMEDNAM"].nunique())
        for k in range(1, 7):
            _cnt(f"m_cls{k}", _tally(med, med["PTMEDNAM"] == k))
        for k in (1, 2, 3):
            _cnt(f"m_set{k}", _tally(med, med["PTMEDSET"] == k))
        _cnt("m_reas_prog", _tally(med, med["PTMEDREAS"] == 1))
        _cnt("m_resp_pd", _tally(med, med["PTMEDBRESP"] == 4))
        _val("m_resp_best", g["PTMEDBRESP"].min())
        _val("m_last_end", -g["PTMEDENDDAY"].max())
        _val("m_first_start", -g["PTMEDSTARTDAY"].min())
        _val("m_last_start", -g["PTMEDSTARTDAY"].max())
        _cnt("m_ongoing", _tally(med, en.isna() | (en > 0)))
        _cnt("m_recent_met", _tally(med, (med["PTMEDSET"] == 3) & (st > -730)))
    if len(rad):
        for col in ["RADIOSTARTDAY", "RADIOENDDAY", "RADIOLOC", "RADIOSET"]:
            rad[col] = _num(rad[col])
        g = rad.groupby(ID)
        _cnt("r_n", g.size())
        _val("r_last_end", -g["RADIOENDDAY"].max())
        _val("r_first_start", -g["RADIOSTARTDAY"].min())
        for k in range(1, 7):
            _cnt(f"r_loc{k}", _tally(rad, rad["RADIOLOC"] == k))
        for k in (1, 2, 3):
            _cnt(f"r_set{k}", _tally(rad, rad["RADIOSET"] == k))
    if len(sur):
        for col in ["SURGERYDAY", "SURGERYRESIDIS"]:
            sur[col] = _num(sur[col])
        g = sur.groupby(ID)
        _cnt("s_n", g.size())
        _val("s_last", -g["SURGERYDAY"].max())
        _val("s_first", -g["SURGERYDAY"].min())
        _cnt("s_resid", _tally(sur, sur["SURGERYRESIDIS"] == 1))
        _cnt("s_resid_unk", _tally(sur, sur["SURGERYRESIDIS"] == 99))
    PR = pd.DataFrame({k: (c_d[k].reindex(b.index).fillna(0.0) if k in c_d else d_d[k].reindex(b.index)) for k in order}, index=b.index)

    F = pd.concat([P, V, PR], axis=1)
    hc = [c for c in ("p_dx_days", "m_first_start", "r_first_start", "s_first") if c in F.columns]
    F["p_hist_days"] = F[hc].max(axis=1) if hc else np.nan
    return F.replace([np.inf, -np.inf], np.nan).astype(float), sp_cols


# ==================== View 1: P2 Clinical Cox Trio (by_day dedup) ====================

def build_trio_tables(base, tabs, ref_cols=None, sparse_ref=None):
    b_raw, lt = sanitize_inputs(base, tabs)
    b = b_raw.set_index(ID)
    ids = b.index
    hg = _num(b["HISTGRAD"]).where(_num(b["HISTGRAD"]).between(1, 4))
    plain = ["AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
             *SITES, *RECS, "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"]
    core = pd.DataFrame({c: _num(b[c]) for c in plain}, index=ids)
    core["HISTGRAD"] = hg
    core["sites"] = core[SITES].sum(axis=1, min_count=1)
    core["history"] = np.log1p((-_num(b["STAGEINITDAY"])).clip(0.0, 365.0 * 40.0))
    core["stage_change"] = core["STAGEBSL"] - core["STAGEINIT"]

    rest = pd.DataFrame(index=ids)
    rest["AEACNRIB"] = _num(b["AEACNRIB"]).fillna(0.0)
    for c in TOTAL_COLS:
        rest[c] = _num(b[c]).fillna(0.0)
    eth = _num(b["ETHNIC"])
    for k in (1, 2, 3, 97, 98):
        rest[f"ETHNIC_{k}"] = _yes(eth == k)

    sp_list = list(sparse_ref) if sparse_ref is not None else [c for c in b.columns if c.startswith(SPARSE_PFX)]
    sp_mat = pd.DataFrame({c: (_num(b[c]).fillna(0.0).values if c in b.columns else 0.0) for c in sp_list}, index=ids)
    for block in SPARSE_PFX:
        bc = [c for c in sp_list if c.startswith(block)]
        if bc:
            sub = sp_mat[bc]
            rest[block + "distinct"] = (sub > 0).sum(axis=1).astype(float)
            rest[block + "total"] = sub.sum(axis=1).astype(float)
    logs_df = np.log1p(sp_mat.clip(lower=0.0))

    codes = {}
    for name, days, kinds in (
        ("PriorMED", ["PTMEDSTARTDAY", "PTMEDENDDAY"], ["PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]),
        ("PriorRAD", ["RADIOSTARTDAY", "RADIOENDDAY"], ["RADIOSET", "RADIOLOC"]),
        ("PriorSUR", ["SURGERYDAY"], ["SURGERYRESIDIS"]),
    ):
        t = lt[name]
        core[name + "_count"] = t.groupby(ID).size().reindex(ids, fill_value=0).astype(float) if len(t) else 0.0
        for day in days:
            if len(t):
                latest = _num(t[day]).groupby(t[ID]).max().reindex(ids)
                core[f"{name}_{day}_last"] = np.sign(latest) * np.log1p(latest.abs())
            else:
                core[f"{name}_{day}_last"] = np.nan
        for kind in kinds:
            kv = _num(t[kind]) if len(t) else pd.Series(dtype=float)
            for v in (0, 1, 2, 3, 4, 5, 6, 98, 99):
                codes[f"{kind}_{v}"] = _tally(t, kv == v).reindex(ids, fill_value=0).astype(float) if len(t) else 0.0
    rest = pd.concat([rest, pd.DataFrame(codes, index=ids)], axis=1)

    vs = lt["VS"].copy()
    if len(vs):
        for col in ["VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"]:
            vs[col] = _num(vs[col])
        h_ok = vs["HEIGHT"].where(vs["HEIGHT"].between(100, 230))
        h_med = vs[ID].map(h_ok.groupby(vs[ID]).median())
        vs["BMI"] = vs["WEIGHT"] / (h_med / 100.0) ** 2
        vs["PULSE"] = vs["SYSBP"] - vs["DIABP"]

    for name, day, values in (
        ("ECOG", "ECOGDAY", "ECOG"),
        ("VS", "VSTESTDAY", "HRTRATE DIABP SYSBP WEIGHT HEIGHT BMI PULSE"),
        ("ECG", "ECGDAY", "QTCFTIME QTINTERV RRINTERV EGHEARTRAT"),
        ("QS1", "QSDAY", "SCORE1 SCORE2 SCORE3"),
        ("QS2", "QSDAY", "SCORE4 SCORE5"),
    ):
        t = vs if name == "VS" else lt[name]
        if len(t):
            dd = t[[ID, day]].copy()
            dd[day] = _num(dd[day])
            dd = dd.dropna().assign(d=lambda z: z[day].clip(lower=-365.0)).drop_duplicates([ID, "d"])
            if len(dd):
                g = dd.groupby(ID)["d"]
                rest[f"{name}_visits"] = g.size().reindex(ids, fill_value=0).astype(float)
                rest[f"{name}_first_day"] = g.min().reindex(ids)
                rest[f"{name}_last_day"] = g.max().reindex(ids)
                rest[f"{name}_span"] = (g.max() - g.min()).reindex(ids)
                rest[f"{name}_after_day_14"] = dd[dd["d"] > 14].groupby(ID).size().reindex(ids, fill_value=0).astype(float)
            else:
                for x in ("visits", "first_day", "last_day", "span", "after_day_14"):
                    rest[f"{name}_{x}"] = 0.0 if x in ("visits", "after_day_14") else np.nan
        else:
            for x in ("visits", "first_day", "last_day", "span", "after_day_14"):
                rest[f"{name}_{x}"] = 0.0 if x in ("visits", "after_day_14") else np.nan
        for v in values.split():
            s = by_day(t, day, v, "clip").reindex(ids)
            home, away = (rest, ()) if name == "ECG" else (core, ("recent", "median"))
            for x in ("base", "recent", "last", "change", "median"):
                (rest if x in away else home)[f"{name}_{v}_{x}"] = s[x] if x in s.columns else np.nan

    core = core.replace([np.inf, -np.inf], np.nan).astype(float).reset_index(drop=True)
    full = pd.concat([core, rest.reset_index(drop=True), logs_df.reset_index(drop=True)], axis=1).replace([np.inf, -np.inf], np.nan).astype(float)
    compact = full[[
        c for c in full.columns
        if not c.startswith(("VS_", "ECG_", "CM", "MH", "SAE", "CTC", "AEACNRIB", "THERAPY", "ETHNIC_"))
        and not c.endswith(("_visits", "_first_day", "_last_day", "_span", "_after_day_14"))
    ]].copy()
    views = dict(core=core, full=full, compact=compact)
    if ref_cols is not None:
        for vn in views:
            views[vn] = views[vn].reindex(columns=ref_cols[vn])
    return views


# ==================== View 2: P3_v2 Compliant Probit-Bio (176 cols, 100% Compliant) ====================

def build_bio_clean(base, tabs, F0=None, ref_cols=None):
    b_raw, lt = sanitize_inputs(base, tabs)
    if F0 is None:
        F0, _ = build_f0_base(b_raw, lt)
    b = b_raw.set_index(ID)
    blank = pd.Series(np.nan, index=b.index, dtype=float)
    a = lambda c: F0[c] if c in F0.columns else blank
    n0 = lambda c: a(c).fillna(0.0)
    known = lambda fl, src: _yes(fl).where(src.notna())
    fade = lambda days, tau: (1.0 / (1.0 + days.clip(lower=0.0) / tau)).fillna(0.0)
    logd = lambda days: np.log1p(days.clip(lower=0.0))

    med, rad, vs, ecg = lt["PriorMED"].copy(), lt["PriorRAD"].copy(), lt["VS"].copy(), lt["ECG"].copy()
    ec, qs1, qs2 = lt["ECOG"].copy(), lt["QS1"].copy(), lt["QS2"].copy()
    since = lambda t, dc, m=None: (
        (-_num((t if m is None else t[m])[dc]).groupby((t if m is None else t[m])[ID]).max()).reindex(b.index)
        if len(t) and (m is None or m.any()) else blank
    )

    O = pd.DataFrame(index=b.index)
    age, meno, stage = _num(b["AGEGROUP"]), _num(b["MENOSTAT"]), _num(b["STAGEINIT"])
    dx, grade, nmeta = a("p_dx_days"), a("p_grade"), a("p_nmeta")
    back, young, high = stage < 8, age <= 2, grade >= 3

    O["p_age"] = age
    O["p_age_young"] = _yes(young)
    O["p_age_elderly"] = _yes(age >= 4)
    O["p_meno"] = meno
    O["p_age_x_meno"] = age * meno
    O["p_stageinit"] = stage
    O["p_st_1_2"] = known(stage.between(1, 4), stage)
    O["p_st_3"] = known(stage.between(5, 7), stage)
    O["p_denovo"] = a("p_denovo")
    O["p_stagebsl"] = a("p_stagebsl")
    O["p_logdx"] = a("p_logdx")
    O["p_log_hist_days"] = logd(a("p_hist_days"))
    O["p_recurrent"] = known(back, stage)
    O["p_recurrent_logdx"] = logd(dx.where(back))
    O["p_rec_short_dfi_5y"] = known(back & (dx < 1825.0), stage)
    for tau in (1095.0, 365.0):
        O[f"p_recency_rec_dx_{int(tau)}"] = fade(dx.fillna(1e6), tau).where(back, 0.0)
    O["p_meta"] = a("p_meta")
    O["p_non_meta"] = _yes(a("p_meta") == 0)
    O["p_loc"] = a("p_loc")

    for k in range(1, 7):
        O[f"p_metaloc{k}"] = a(f"p_metaloc{k}")
    O["p_nmeta"] = nmeta
    O["p_nmeta_eq1"] = known(nmeta == 1, nmeta)
    O["p_nmeta_ge2"] = known(nmeta >= 2, nmeta)
    for k in (1, 2, 3):
        O[f"p_rec{k}"] = a(f"p_rec{k}")
    rec_df = pd.concat([a(f"p_rec{k}") for k in (1, 2, 3)], axis=1)
    O["p_nrec_pos"] = (rec_df == 1).sum(axis=1).astype(float)
    O["p_nrec_neg"] = (rec_df == 0).sum(axis=1).astype(float)

    O["p_grade"] = grade
    O["p_high_grade"] = known(high, grade)
    O["p_grade1"] = known(grade == 1, grade)
    for k in (1, 2, 3, 4):
        O[f"p_ther{k}"] = a(f"p_ther{k}")
    O["p_ae_rib1"] = a("p_ae_rib1")
    O["p_ae_rib2"] = a("p_ae_rib2")

    start, end, first = a("m_last_start"), a("m_last_end"), a("m_first_start")
    rad_start = since(rad, "RADIOSTARTDAY")
    O["m_n"] = n0("m_n")
    O["m_has"] = _yes(n0("m_n") > 0)
    O["m_nclass"] = n0("m_nclass")
    O["m_reas_prog"] = n0("m_reas_prog")
    O["m_resp_pd"] = n0("m_resp_pd")
    O["m_ongoing"] = n0("m_ongoing")
    O["m_prog_or_rec1y"] = _yes((n0("m_reas_prog") > 0) | ((n0("m_n") > 0) & (end <= 365.0)))
    O["m_adj_rec2y"] = _yes((n0("m_set1") > 0) & (first <= 730.0))
    if len(med):
        for col in ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET"]:
            med[col] = _num(med[col])
        O["m_total_dur"] = (med["PTMEDENDDAY"] - med["PTMEDSTARTDAY"]).clip(lower=0).groupby(med[ID]).sum().reindex(b.index).fillna(0.0)
    else:
        O["m_total_dur"] = 0.0
    for tau in (365.0, 730.0, 1825.0):
        O[f"m_recency_start_{int(tau)}"] = fade(start, tau)
    for tau in (365.0, 1095.0):
        O[f"m_recency_end_{int(tau)}"] = fade(end, tau)
    for nm, dy in (
        ("m_log_last_start", start), ("m_log_last_end", end),
        ("r_log_last_start", rad_start), ("r_log_last_end", a("r_last_end")),
        ("s_log_last", a("s_last")),
    ):
        O[nm] = logd(dy)
    O["m_last_start_over_dx"] = start / dx.clip(lower=30.0)
    O["m_last_end_over_dx"] = end / dx.clip(lower=30.0)
    for k in range(1, 7):
        O[f"m_cls{k}"] = n0(f"m_cls{k}")
        O[f"m_cls{k}_recency"] = fade(since(med, "PTMEDSTARTDAY", med["PTMEDNAM"] == k) if len(med) else blank, 730.0)
    for k in (1, 2, 3):
        O[f"m_set{k}"] = n0(f"m_set{k}")
        O[f"m_set{k}_recency"] = fade(since(med, "PTMEDSTARTDAY", med["PTMEDSET"] == k) if len(med) else blank, 730.0)

    O["r_n"] = n0("r_n")
    O["r_recency_start_730"] = fade(rad_start, 730.0)
    O["r_recency_end_730"] = fade(a("r_last_end"), 730.0)
    if len(rad):
        rad["RADIOSET"] = _num(rad["RADIOSET"])
        rad["RADIOLOC"] = _num(rad["RADIOLOC"])
    O["r_set1_recency"] = fade(since(rad, "RADIOSTARTDAY", rad["RADIOSET"] == 1) if len(rad) else blank, 730.0)
    for k in range(1, 7):
        O[f"r_loc{k}"] = n0(f"r_loc{k}")
    O["s_n"] = n0("s_n")
    O["s_recency_730"] = fade(a("s_last"), 730.0)
    O["s_resid"] = n0("s_resid")

    latest = O[["m_recency_start_730", "m_recency_end_365", "r_recency_start_730", "s_recency_730"]]
    O["p_prior_max_recency"] = latest.max(axis=1)
    O["p_prior_mean_recency"] = pd.concat([latest, O["p_recency_rec_dx_1095"]], axis=1).mean(axis=1)
    O["p_prior_any_x_rec"] = np.log1p(n0("m_n") + n0("r_n") + n0("s_n")) * O["p_prior_max_recency"]
    for k in range(1, 5):
        tk = _num(b[f"THERAPY{k}"]).fillna(0.0)
        O[f"p_ther{k}_x_pm"] = tk * O["m_has"]
        O[f"p_ther{k}_x_pm_rec"] = tk * O["m_recency_end_365"]
    O["p_high_grade_x_pm_rec"] = _yes(high) * O["m_recency_start_730"]

    def _add(tbl, dc, vc, nm):
        if len(tbl) and vc in tbl.columns:
            tr = trajectory(tbl, dc, vc, nm + "_")
            if tr is not None:
                cnt_valid = tbl.dropna(subset=[dc, vc]).groupby(ID).size()
                tr[nm + "_delta"] = (tr[nm + "_last"] - tr[nm + "_first"]).where(cnt_valid >= 2)
                for c in tr.columns:
                    O[c] = tr[c]

    if len(vs):
        for col in ["VSTESTDAY", "HEIGHT", "WEIGHT", "SYSBP", "DIABP", "HRTRATE"]:
            vs[col] = _num(vs[col])
        h_med = vs[ID].map(vs.groupby(ID)["HEIGHT"].median())
        s_nz = vs["SYSBP"].replace(0, np.nan)
        gap = vs["SYSBP"] - vs["DIABP"]
        vsa = vs.assign(
            BSA=np.sqrt((h_med * vs["WEIGHT"]).clip(lower=0) / 3600.0),
            PULSE_PRESSURE=gap, MEAN_AP=vs["DIABP"] + gap / 3.0,
            SHOCK_INDEX=vs["HRTRATE"] / s_nz, PP_RATIO=gap / s_nz,
        )
        for v in ("BSA", "PULSE_PRESSURE", "MEAN_AP", "SHOCK_INDEX", "PP_RATIO"):
            _add(vsa, "VSTESTDAY", v, "v_" + v)

    if len(ecg):
        for col in ["ECGDAY", "QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"]:
            ecg[col] = _num(ecg[col])
        rr, rate, qt = ecg["RRINTERV"], ecg["EGHEARTRAT"].where(ecg["EGHEARTRAT"] > 0), ecg["QTINTERV"]
        ecga = ecg.assign(
            QTCF_R=ecg["QTCFTIME"].fillna(qt / np.power((rr / 1000.0).where(rr > 0), 1.0 / 3.0)).fillna(qt / np.power(60.0 / rate, 1.0 / 3.0)).clip(300, 650),
            RR_R=rr.fillna(60000.0 / rate).clip(300, 1800),
        )
        for v in ("QTCF_R", "QTINTERV", "RR_R", "EGHEARTRAT"):
            _add(ecga, "ECGDAY", v, "g_" + v)

    pulse = []
    if len(vs):
        pulse.append(vs[[ID, "VSTESTDAY", "HRTRATE"]].set_axis([ID, "DAY", "HR"], axis=1).dropna())
    if len(ecg):
        pulse.append(ecg[[ID, "ECGDAY", "EGHEARTRAT"]].set_axis([ID, "DAY", "HR"], axis=1).dropna())
    if pulse:
        _add(pd.concat(pulse, ignore_index=True), "DAY", "HR", "v_FUSED_HR")
    if len(ec):
        _add(ec, "ECOGDAY", "ECOG", "e_ECOG")
    if len(qs1):
        for col in ["QSDAY", "SCORE1", "SCORE2", "SCORE3"]:
            qs1[col] = _num(qs1[col])
        _add(qs1.assign(NET=qs1["SCORE2"] - qs1["SCORE3"]), "QSDAY", "NET", "q_QS1_NET")
    if len(qs2):
        for col in ["QSDAY", "SCORE4", "SCORE5"]:
            qs2[col] = _num(qs2[col])
        _add(qs2.assign(NET=qs2["SCORE5"] - qs2["SCORE4"]), "QSDAY", "NET", "q_QS2_NET")

    for col in ("v_SYSBP_mean", "v_SYSBP_last", "v_DIABP_mean", "v_HRTRATE_mean",
                "v_WEIGHT_last", "v_BMI_mean", "v_wpct_last", "e_worse",
                "q_SCORE1_first", "q_SCORE1_mean", "q_SCORE2_first", "q_SCORE2_mean", "q_SCORE2_last",
                "q_SCORE3_mean", "q_SCORE4_mean", "q_SCORE5_first", "q_SCORE5_mean"):
        O[col] = a(col)
    O["v_wpct_late"] = a("v_wpct")
    O["v_wloss_ge3"] = known(a("v_wpct_last") <= -3.0, a("v_wpct_last"))
    for s in ("mean", "last"):
        O[f"v_FUSED_SHOCK_{s}"] = O.get(f"v_FUSED_HR_{s}", blank) / a(f"v_SYSBP_{s}").replace(0, np.nan)
    O["p_pp_over_age"] = O.get("v_PULSE_PRESSURE_mean", blank) / age.clip(lower=1.0)
    O["g_qtcf_ge450"] = known(O.get("g_QTCF_R_max", blank) >= 450.0, O.get("g_QTCF_R_max", blank))
    O["e_ever_ge1"] = known(O.get("e_ECOG_max", blank) >= 1, O.get("e_ECOG_max", blank))
    O["e_ever_ge2"] = known(O.get("e_ECOG_max", blank) >= 2, O.get("e_ECOG_max", blank))

    for s in ("mean", "first", "last"):
        q1, q2, q3, q4, q5 = (a(f"q_SCORE{k}_{s}").values for k in range(1, 6))
        O[f"q_GLOBAL_RESERVE_{s}"] = _nanmean_stack([q1, q2, q5, -q3, -q4])
    O["q_GLOBAL_RESERVE_delta"] = O["q_GLOBAL_RESERVE_last"] - O["q_GLOBAL_RESERVE_first"]
    q1, q2, q3, q4, q5 = (a(f"q_SCORE{k}_mean").values for k in range(1, 6))
    frail = O.get("e_ECOG_last", blank).fillna(0.5).values + 0.5
    O["q_ecog_x_symp"] = frail * (_nanmean_stack([q3, q4]) / 100.0)
    O["q_ecog_x_res"] = frail * (1.0 - _nanmean_stack([q1, q2, q5]) / 100.0)
    O["p_ecog_x_shock"] = frail * O["v_FUSED_SHOCK_mean"].values

    KEEP_TRAJ = {
        "v_PULSE_PRESSURE_mean", "v_PULSE_PRESSURE_last", "v_PULSE_PRESSURE_max",
        "v_MEAN_AP_mean", "v_PP_RATIO_mean", "v_SHOCK_INDEX_mean", "v_SHOCK_INDEX_max",
        "v_FUSED_HR_mean", "v_FUSED_HR_max", "v_FUSED_HR_slope", "v_BSA_mean",
        "g_QTCF_R_mean", "g_QTCF_R_last", "g_QTCF_R_delta",
        "g_QTINTERV_delta", "g_RR_R_mean", "g_EGHEARTRAT_delta",
        "e_ECOG_first", "e_ECOG_last", "e_ECOG_mean", "e_ECOG_max",
        "e_ECOG_slope", "e_ECOG_delta", "e_ECOG_dlate",
        "q_QS1_NET_first", "q_QS1_NET_mean", "q_QS2_NET_first", "q_QS2_NET_mean",
    }
    drop_raw_traj = [
        c for c in O.columns
        if any(c.startswith(p) for p in ("v_BSA_", "v_PULSE_PRESSURE_", "v_MEAN_AP_", "v_SHOCK_INDEX_", "v_PP_RATIO_",
                                         "v_FUSED_HR_", "g_QTCF_R_", "g_QTINTERV_", "g_RR_R_", "g_EGHEARTRAT_",
                                         "e_ECOG_", "q_QS1_NET_", "q_QS2_NET_"))
        and c not in KEEP_TRAJ
    ]
    O = O.drop(columns=drop_raw_traj).replace([np.inf, -np.inf], np.nan).astype(float).reset_index(drop=True)
    if ref_cols is not None:
        return O.reindex(columns=ref_cols)
    keep = [c for c in O.columns if O[c].nunique() > 1 and len(O) - int(O[c].fillna(0).value_counts().iloc[0]) >= 10]
    return O[keep]


# ==================== View 3 & 4: P5_v2 (83 cols) & P8_shift_pure (79 cols, ZERO _pct) ====================

def build_domain_recency_base(base, tabs, ref_cols=None):
    b_raw, lt = sanitize_inputs(base, tabs)
    b = b_raw.set_index(ID)
    ids = b.index
    med, rad, sur = lt["PriorMED"].copy(), lt["PriorRAD"].copy(), lt["PriorSUR"].copy()
    n0 = lambda s: s.reindex(ids).fillna(0.0).astype(float)
    fade = lambda day: np.exp(-(-day).clip(lower=0.0) / YEAR).reindex(ids).fillna(0.0)

    def raw_v(tbl, day, val):
        if len(tbl) == 0 or day not in tbl.columns or val not in tbl.columns:
            return pd.DataFrame(index=ids, columns=["first", "last", "max", "mean", "base", "change"], dtype=float)
        d = tbl[[ID, day, val]].copy()
        d[day] = _num(d[day]); d[val] = _num(d[val])
        d = d.dropna().sort_values([ID, day])
        if d.empty:
            return pd.DataFrame(index=ids, columns=["first", "last", "max", "mean", "base", "change"], dtype=float)
        g = d.groupby(ID)[val]
        out = g.agg(["first", "last", "max", "mean"])
        out["base"] = d[d[day] <= 7].groupby(ID)[val].last().fillna(out["first"])
        return out.assign(change=out["last"] - out["base"]).reindex(ids)

    hg = _num(b["HISTGRAD"]).where(_num(b["HISTGRAD"]).between(1, 4))
    A = pd.DataFrame(dict(
        age=_num(b["AGEGROUP"]),
        premeno=_yes(_num(b["MENOSTAT"]) == 1),
        denovo=_yes(_num(b["STAGEINIT"]) == 8),
        since=np.log1p((-_num(b["STAGEINITDAY"])).clip(lower=0.0)),
        meta=_num(b["META"]),
        loc=_num(b["LOC"]),
        grade=hg,
    ), index=ids)
    for c in SITES + RECS + ["THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"]:
        A[c] = _num(b[c])
    A["sites"] = A[SITES].sum(axis=1, min_count=1)
    for tc in PCT_TOTAL_COLS:
        A[tc + "_pct"] = _num(b[tc]).fillna(0.0)
    A["dose_action"] = _yes(_num(b["AEACNRIB"]).notna())

    if len(med):
        for col in ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]:
            med[col] = _num(med[col])
        end = med["PTMEDENDDAY"]
        has = lambda rows: _yes(n0(_tally(med, rows)) > 0)
        newest = lambda rows=None: (med if rows is None else med[rows]).groupby(ID)["PTMEDENDDAY"].max()
        A["lines"] = n0(med.groupby(ID).size())
        A["stopped_pd"] = n0(_tally(med, med["PTMEDREAS"] == 1))
        A["best_pd"] = n0(_tally(med, med["PTMEDBRESP"] == 4))
        A["advanced"] = n0(_tally(med, med["PTMEDSET"] == 3))
        A["f_end"] = fade(med.groupby(ID)["PTMEDENDDAY"].max().fillna(med.groupby(ID)["PTMEDSTARTDAY"].max()))
        A["f_start"] = fade(med.groupby(ID)["PTMEDSTARTDAY"].max())
        A["f_first"] = fade(med.groupby(ID)["PTMEDSTARTDAY"].min())
        A["f_pd"] = fade(newest(med["PTMEDREAS"] == 1))
        A["f_adjuvant"] = fade(newest(med["PTMEDSET"] == 1))
        for k in range(1, 6):
            A[f"f_cls{k}"] = fade(newest(med["PTMEDNAM"] == k))
        A["within_1y"] = has((end > -365) | end.isna())
        A["within_6m"] = has((end > -183) | end.isna())
        A["pd_1y"] = has((med["PTMEDREAS"] == 1) & (end > -365))
        A["adv_or_pd"] = np.maximum(has(med["PTMEDSET"] == 3), A["pd_1y"])
    else:
        for c in ["lines", "stopped_pd", "best_pd", "advanced", "f_end", "f_start", "f_first", "f_pd", "f_adjuvant",
                  *[f"f_cls{k}" for k in range(1, 6)], "within_1y", "within_6m", "pd_1y", "adv_or_pd"]:
            A[c] = 0.0

    A["f_rad"] = fade(_num(rad["RADIOENDDAY"]).groupby(rad[ID]).max()) if len(rad) else 0.0
    A["f_sur"] = fade(_num(sur["SURGERYDAY"]).groupby(sur[ID]).max()) if len(sur) else 0.0
    A["f_relapse"] = fade(_num(b["STAGEINITDAY"]).where(_num(b["STAGEINIT"]) != 8))
    A["rad_n"] = n0(rad.groupby(ID).size()) if len(rad) else 0.0
    A["sur_n"] = n0(sur.groupby(ID).size()) if len(sur) else 0.0

    ecog = raw_v(lt["ECOG"], "ECOGDAY", "ECOG")
    for k in ("base", "last", "max", "mean", "change"):
        A["ecog_" + k] = ecog[k]

    vs = lt["VS"].copy()
    if len(vs):
        for col in ["VSTESTDAY", "HEIGHT", "WEIGHT", "SYSBP", "DIABP", "HRTRATE"]:
            vs[col] = _num(vs[col])
        h_med = vs["HEIGHT"].where(vs["HEIGHT"].between(130, 210)).groupby(vs[ID]).median()
        vs["PULSE"] = vs["SYSBP"] - vs["DIABP"]
        vs["BMI"] = vs["WEIGHT"] / (vs[ID].map(h_med) / 100.0) ** 2
        kg = raw_v(vs, "VSTESTDAY", "WEIGHT")
        A["weight_change"] = 100.0 * kg["change"] / kg["base"].replace(0, np.nan)
        for v in ("PULSE", "SYSBP", "HRTRATE", "BMI"):
            A["mean_" + v] = by_day(vs, "VSTESTDAY", v, "clip")["mean"].reindex(ids)
    else:
        A["weight_change"] = np.nan
        for v in ("PULSE", "SYSBP", "HRTRATE", "BMI"):
            A["mean_" + v] = np.nan

    ecg = lt["ECG"].copy()
    if len(ecg):
        for col in ["ECGDAY", "QTCFTIME", "RRINTERV", "QTINTERV"]:
            ecg[col] = _num(ecg[col])
        ecg["QTCFTIME"] = ecg["QTCFTIME"].clip(300, 650)
        ecg["RRINTERV"] = ecg["RRINTERV"].clip(300, 1600)
        A["mean_RR"] = by_day(ecg, "ECGDAY", "RRINTERV", "clip")["mean"].reindex(ids)
        A["mean_QTCF"] = by_day(ecg, "ECGDAY", "QTCFTIME", "clip")["mean"].reindex(ids)
        A["change_QT"] = by_day(ecg, "ECGDAY", "QTINTERV", "clip")["change"].reindex(ids)
    else:
        A["mean_RR"] = np.nan; A["mean_QTCF"] = np.nan; A["change_QT"] = np.nan

    for t_name, k in (("QS1", 1), ("QS1", 2), ("QS1", 3), ("QS2", 4), ("QS2", 5)):
        s = raw_v(lt[t_name], "QSDAY", f"SCORE{k}")
        A[f"mean_SCORE{k}"] = s["mean"]
        if k in (1, 3):
            A[f"change_SCORE{k}"] = s["change"]
    A = A.replace([np.inf, -np.inf], np.nan).astype(float).reset_index(drop=True)
    if ref_cols is not None:
        return A.reindex(columns=ref_cols)
    return A


def apply_pct_totals(X_tr, X_eval_list, within_cohort_flags):
    """Fold-strict empirical CDF percentile ranking on CTCCOUNT/SAECOUNT/MHCOUNT ONLY."""
    pct_cols = [c + "_pct" for c in PCT_TOTAL_COLS if c + "_pct" in X_tr.columns]
    X_tr_o = X_tr.copy()
    sorted_ref = {}
    for c in pct_cols:
        v = X_tr_o[c].fillna(0.0).to_numpy(dtype=float)
        sv = np.sort(v)
        sorted_ref[c] = sv
        X_tr_o[c] = ((np.searchsorted(sv, v, "left") + np.searchsorted(sv, v, "right")) * 0.5 + 0.5) / (len(sv) + 1.0)
    outs = []
    for xv, use_cohort in zip(X_eval_list, within_cohort_flags):
        xo = xv.copy()
        for c in pct_cols:
            v = xo[c].fillna(0.0).to_numpy(dtype=float)
            if use_cohort and len(v) >= 20:
                xo[c] = (rankdata(v, method="average") - 0.5) / float(len(v))
            else:
                sv = sorted_ref[c]
                xo[c] = ((np.searchsorted(sv, v, "left") + np.searchsorted(sv, v, "right")) * 0.5 + 0.5) / (len(sv) + 1.0)
        outs.append(xo)
    return X_tr_o, outs


# ==================== View 5: P6 v7 Compliant Feature Builder (120 cols) ====================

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


def build_v7_features(main_df, aux_dict, ref_cols=None):
    m_s, a_s = sanitize_inputs(main_df, aux_dict)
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
    F = pd.DataFrame({ID: ids})
    for c in ["AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
              *SITES, *RECS, "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"]:
        F[c] = _num(m_s[c]).values
    F["n_meta_sites"] = F[SITES].fillna(0).sum(axis=1)
    F["n_rec_pos"] = (F[RECS] == 1).sum(axis=1).astype(float)
    F["n_rec_neg"] = (F[RECS] == 0).sum(axis=1).astype(float)
    F["n_therapies"] = F[["THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"]].fillna(0).sum(axis=1)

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

    ae = _num(m_s["AEACNRIB"]).values
    F["ae_dose_mod"] = (~np.isnan(ae)).astype(float)
    F["ae_dose_red"] = (ae == 1.0).astype(float)
    F["ae_dose_int"] = (ae == 2.0).astype(float)
    F["log_sae"] = np.log1p(_num(m_s["SAECOUNT"]).fillna(0).values)
    F["log_ctc"] = np.log1p(_num(m_s["CTCCOUNT"]).fillna(0).values)
    F["log_mh"] = np.log1p(_num(m_s["MHCOUNT"]).fillna(0).values)
    F["log_cm"] = np.log1p(_num(m_s["CMCOUNT"]).fillna(0).values)

    ecog = a_s["ECOG"].copy()
    ecog_s = _base_fu_stats_safe(ecog, "ECOGDAY", "ECOG", "ecog", base_max=0, fu_min=28)
    ecog["ECOG"] = _num(ecog["ECOG"])
    ecog_w = (ecog.groupby(ID)["ECOG"].max().rename("ecog_worst").reset_index()
              if len(ecog) else pd.DataFrame(columns=[ID, "ecog_worst"]))
    F = F.merge(ecog_s[[ID, "ecog_base", "ecog_last", "ecog_delta"]], on=ID, how="left").merge(ecog_w, on=ID, how="left")
    F["ecog_worsened"] = (F["ecog_delta"] > 0).astype(float)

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

    ecg = a_s["ECG"].copy()
    for c in ["ECGDAY", "QTCFTIME", "QTINTERCAT", "EGHEARTRAT"]:
        ecg[c] = _num(ecg[c])
    qt_s = _base_fu_stats_safe(ecg, "ECGDAY", "QTCFTIME", "qtcf", base_max=0, fu_min=14)
    eghr_s = _base_fu_stats_safe(ecg, "ECGDAY", "EGHEARTRAT", "eghr", base_max=0, fu_min=14)
    qtcat = (ecg.groupby(ID)["QTINTERCAT"].max().rename("qtcat_max").reset_index()
             if len(ecg) else pd.DataFrame(columns=[ID, "qtcat_max"]))
    F = (F.merge(qt_s[[ID, "qtcf_base"]], on=ID, how="left")
          .merge(eghr_s[[ID, "eghr_base"]], on=ID, how="left")
          .merge(qtcat, on=ID, how="left"))
    hr_comb = F["hr_mean"].combine_first(F["eghr_base"])
    F["shock_mean"] = hr_comb / F["sbp_mean"].where(F["sbp_mean"] > 50.0)

    qs1 = a_s["QS1"].copy()
    for col, pfx in [("SCORE1", "qs1_s1"), ("SCORE2", "qs1_s2"), ("SCORE3", "qs1_s3")]:
        st = _base_fu_stats_safe(qs1, "QSDAY", col, pfx, base_max=14, fu_min=28)
        F = F.merge(st[[ID, f"{pfx}_base", f"{pfx}_mean"]], on=ID, how="left")
    qs2 = a_s["QS2"].copy()
    for col, pfx in [("SCORE4", "qs2_s4"), ("SCORE5", "qs2_s5")]:
        st = _base_fu_stats_safe(qs2, "QSDAY", col, pfx, base_max=14, fu_min=28)
        F = F.merge(st[[ID, f"{pfx}_base", f"{pfx}_mean"]], on=ID, how="left")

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

    prad = a_s["PriorRAD"].copy()
    for c in ["RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET"]:
        prad[c] = _num(prad[c])
    if len(prad):
        g = prad.groupby(ID, sort=False)
        pr = pd.DataFrame(index=g.size().index)
        pr["prad_n"] = g.size().astype(float)
        for k in (1, 2, 3):
            pr[f"prad_set_{k}"] = (prad["RADIOSET"] == k).groupby(prad[ID]).sum().astype(float)
        r_ago = (-g["RADIOSTARTDAY"].max()).values
        pr["prad_log_last_start"] = np.log1p(np.clip(r_ago, 0.0, None) / YEAR)
        pr["prad_rec_730"] = _rec(r_ago, 730.0)
        F = F.merge(pr.reset_index(), on=ID, how="left")
    for c in ["prad_n", "prad_set_1", "prad_set_2", "prad_set_3", "prad_rec_730"]:
        if c not in F.columns:
            F[c] = 0.0
        F[c] = F[c].fillna(0.0)
    if "prad_log_last_start" not in F.columns:
        F["prad_log_last_start"] = np.nan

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
    if ref_cols is not None:
        X = X.reindex(columns=ref_cols)
    return X


# ==================== Scalers & Core Survival Primitives ====================

class StandardScalerMiss:
    def __init__(self, X, clip=True):
        xf = X.astype(float)
        blank = xf.isna().mean()
        self.med = xf.median()
        self.flags = list(blank.index[blank > 0.05])
        self.clip = clip
        self.lo = xf.quantile(0.01) if clip else None
        self.hi = xf.quantile(0.99) if clip else None
        z = self._fill(xf)
        self.mu = z.mean()
        self.sd = z.std().replace(0.0, 1.0)

    def _fill(self, X):
        z = X[self.med.index].fillna(self.med)
        if self.clip:
            z = z.clip(self.lo, self.hi, axis=1)
        return pd.concat([z, X[self.flags].isna().astype(float).add_prefix("isna_")], axis=1) if self.flags else z

    def __call__(self, X):
        return ((self._fill(X.astype(float)) - self.mu) / self.sd).fillna(0.0).to_numpy(dtype=float)


class ProbitScaler:
    def __init__(self, X):
        xf = X.astype(float)
        self.cols = list(xf.columns)
        self.med, self.lo, self.hi = xf.median(), xf.quantile(0.01), xf.quantile(0.99)
        z = xf.fillna(self.med).clip(self.lo, self.hi, axis=1)
        self.levels = {c: np.sort(z[c].to_numpy(dtype=float)) for c in z.columns if z[c].nunique() > 10}
        zg = self._gauss(z)
        self.mu, self.sd = zg.mean(), zg.std().replace(0.0, 1.0).fillna(1.0)

    def _gauss(self, z):
        out = z.copy()
        for c, v in self.levels.items():
            vals = out[c].to_numpy(dtype=float)
            u = ((np.searchsorted(v, vals, "left") + np.searchsorted(v, vals, "right")) * 0.5 + 0.5) / (len(v) + 1.0)
            out[c] = norm.ppf(np.clip(u, 1e-4, 1.0 - 1e-4))
        return out

    def __call__(self, X):
        z = X[self.cols].astype(float).fillna(self.med).clip(self.lo, self.hi, axis=1)
        return np.ascontiguousarray(((self._gauss(z) - self.mu) / self.sd).fillna(0.0).to_numpy(dtype=float))


def _pair_weights(T, E, gap=0.0):
    t = np.asarray(T, float)
    e = np.asarray(E, int)
    ev = np.where(e == 1)[0]
    M = ((t[None, :] > t[ev, None]) | ((t[None, :] == t[ev, None]) & (e[None, :] == 0))).astype(float)
    if gap > 0.0:
        M = M * (np.maximum(np.log(np.maximum(t[None, :], 1.0) / np.maximum(t[ev, None], 1.0)), 1e-3) ** gap)
    W = M / max(float(M.sum()), 1.0)
    return ev, W


def _poly2_spectral(Z, c_poly):
    line = (Z @ Z.T) / float(Z.shape[1])
    K = line + c_poly * (line * line)
    evals, evecs = np.linalg.eigh(K)
    keep = evals > 1e-10
    sq = np.sqrt(evals[keep])
    R = np.ascontiguousarray(evecs[:, keep] * sq[None, :])
    inv_U = np.ascontiguousarray(evecs[:, keep] / sq[None, :])
    return R, inv_U


class CoxRidgeMiss:
    def __init__(self, l2=1.0, cols=None):
        self.l2, self.cols = l2, cols
    def fit(self, X, T, E):
        xf = X[self.cols] if self.cols else X
        self.sc = StandardScalerMiss(xf, clip=True)
        o = np.argsort(-T, kind="stable")
        Z, t, e = self.sc(xf)[o], np.asarray(T, float)[o], np.asarray(E, float)[o]
        n, end = len(t), np.searchsorted(-t, -t, "right") - 1
        def obj(b):
            eta = np.clip(Z @ b, -30.0, 30.0); eta -= eta.max()
            w = np.exp(eta); at_r = np.cumsum(w)[end]
            pull = np.cumsum(np.bincount(end, e / at_r, minlength=n)[::-1])[::-1]
            return float((e @ (np.log(at_r) - eta)) / n + 0.5 * self.l2 * (b @ b)), Z.T @ (w * pull - e) / n + self.l2 * b
        self.beta = minimize(obj, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}).x
        return self
    def predict(self, X):
        return self.sc(X[self.cols] if self.cols else X) @ self.beta


class XGBCox:
    def __init__(self, cols=None, rounds=320, max_depth=2, seed=0, min_child_weight=8.0, reg_lambda=8.0):
        self.cols, self.rounds = cols, rounds
        self.params = dict(objective="survival:cox", eta=0.02, max_depth=max_depth, subsample=0.8,
                           colsample_bynode=0.5, min_child_weight=min_child_weight, reg_lambda=reg_lambda,
                           seed=seed, nthread=4, verbosity=0)
    def fit(self, X, T, E):
        xf = X[self.cols] if self.cols else X
        d = xgb.DMatrix(xf.to_numpy(dtype=float))
        d.set_label(np.where(np.asarray(E) == 1, T, -np.asarray(T, float)))
        self.m = xgb.train(self.params, d, self.rounds)
        return self
    def predict(self, X):
        xf = X[self.cols] if self.cols else X
        return self.m.predict(xgb.DMatrix(xf.to_numpy(dtype=float)), output_margin=True)


class Poly2KernelPairwise:
    def __init__(self, gap=0.0, l2=0.015, c_poly=0.30, maxiter=80):
        self.gap, self.l2, self.c_poly, self.maxiter = gap, l2, c_poly, maxiter
    def _gram(self, A, B):
        line = (A @ B.T) / float(A.shape[1])
        return line + self.c_poly * (line * line)
    def fit(self, X, T, E, sc=None, Z=None, spec=None, pair=None):
        self.sc = ProbitScaler(X) if sc is None else sc
        self.Z = self.sc(X) if Z is None else Z
        R, inv_U = _poly2_spectral(self.Z, self.c_poly) if spec is None else spec
        ev, W = _pair_weights(T, E, gap=self.gap) if pair is None else pair
        def obj(c):
            sr = R @ c; s = np.clip(sr, -30.0, 30.0)
            D = s[None, :] - s[ev, None]
            loss = float(np.sum(W * np.logaddexp(0.0, D)) + 0.5 * self.l2 * np.dot(c, c))
            Q = W * expit(D)
            gs = Q.sum(axis=0); gs[ev] -= Q.sum(axis=1)
            gs = np.where(np.abs(sr) < 30.0, gs, 0.0)
            return loss, R.T @ gs + self.l2 * c
        res = minimize(obj, np.zeros(R.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": self.maxiter, "ftol": 1e-9})
        self.a = inv_U @ res.x
        return self
    def predict(self, X, Z=None):
        Zv = self.sc(X) if Z is None else Z
        return self._gram(Zv, self.Z) @ self.a


class SplinePairwise:
    def __init__(self, l2=2.0):
        self.l2 = l2
    def _widen(self, Z):
        b = self.sp.transform(Z[:, self.at])
        return np.ascontiguousarray(np.hstack([Z, 0.5 * ((b - self.bmu) / self.bsd)]))
    def fit(self, X, T, E, sc=None, Z=None, pair=None):
        self.sc = ProbitScaler(X) if sc is None else sc
        Z = self.sc(X) if Z is None else Z
        self.at = [k for k, c in enumerate(self.sc.cols) if c in SPLINE_BIO_COLS]
        self.sp = SplineTransformer(n_knots=4, degree=2, include_bias=False).fit(Z[:, self.at])
        B = self.sp.transform(Z[:, self.at]); self.bmu = B.mean(0); sd = B.std(0); self.bsd = np.where(sd > 1e-6, sd, 1.0)
        ZW = self._widen(Z)
        ev, W = _pair_weights(T, E, gap=0.0) if pair is None else pair
        def obj(w):
            s = np.clip(ZW @ w, -30.0, 30.0)
            D = s[None, :] - s[ev, None]
            Q = W * expit(D)
            gs = Q.sum(axis=0); gs[ev] -= Q.sum(axis=1)
            return float(np.sum(W * np.logaddexp(0.0, D)) + 0.5 * self.l2 * (w @ w)), ZW.T @ gs + self.l2 * w
        self.w = minimize(obj, np.zeros(ZW.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-9}).x
        return self
    def predict(self, X, Z=None):
        Zv = self.sc(X) if Z is None else Z
        return self._widen(Zv) @ self.w


class PairwiseElasticNet:
    def __init__(self, l1=0.002, l2=3.0, n_iter=160):
        self.l1, self.l2, self.n_iter = l1, l2, n_iter
    def fit(self, X, T, E, sc=None, Z=None, pair=None):
        self.sc = ProbitScaler(X) if sc is None else sc
        Z = self.sc(X) if Z is None else Z
        ev, W = _pair_weights(T, E, gap=0.0) if pair is None else pair
        _, p = Z.shape; w = y = np.zeros(p); k = 1.0
        step = 1.0 / (self.l2 + 0.5 * float((Z * Z).sum(1).mean()) + 1e-6)
        for _ in range(self.n_iter):
            s = np.clip(Z @ y, -30.0, 30.0)
            Q = W * expit(s[None, :] - s[ev, None])
            gs = Q.sum(axis=0); gs[ev] -= Q.sum(axis=1)
            zs = y - step * (Z.T @ gs + self.l2 * y)
            wn = np.sign(zs) * np.maximum(np.abs(zs) - step * self.l1, 0.0)
            kn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * k * k))
            y = wn + ((k - 1.0) / kn) * (wn - w); w, k = wn, kn
        self.w = w
        return self
    def predict(self, X, Z=None):
        Zv = self.sc(X) if Z is None else Z
        return Zv @ self.w


class ProbitCoxRidge:
    def __init__(self, l2=1.5):
        self.l2 = l2
    def fit(self, X, T, E, sc=None, Z=None):
        self.sc = ProbitScaler(X) if sc is None else sc
        Z0 = self.sc(X) if Z is None else Z
        o = np.argsort(-T, kind="stable")
        Z, t, e = Z0[o], np.asarray(T, float)[o], np.asarray(E, float)[o]
        n, last, hit = len(t), np.searchsorted(-t, -t, "right") - 1, e == 1
        def obj(b):
            eta = np.clip(Z @ b, -30.0, 30.0); eta -= eta.max(); w = np.exp(eta)
            s0 = np.cumsum(w)[last]; s1 = np.cumsum(w[:, None] * Z, axis=0)[last]
            return float(-np.sum(e * (eta - np.log(s0))) / n + 0.5 * self.l2 * (b @ b)), -(Z[hit].sum(0) - (s1[hit] / s0[hit, None]).sum(0)) / n + self.l2 * b
        self.w = minimize(obj, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-9}).x
        return self
    def predict(self, X, Z=None):
        Zv = self.sc(X) if Z is None else Z
        return Zv @ self.w


class PairwiseMLP:
    """Pure-NumPy bagged 1-hidden-layer tanh MLP directly minimizing smooth pairwise Harrell's C loss."""
    def __init__(self, hidden=18, lam=0.22, n_bag=3, seed=42, maxiter=55):
        self.hidden, self.lam, self.n_bag, self.seed, self.maxiter = hidden, lam, n_bag, seed, maxiter

    def fit(self, X, T, E, sc=None, Z=None, pair=None):
        self.sc = ProbitScaler(X) if sc is None else sc
        Zv = self.sc(X) if Z is None else Z
        ev, W = _pair_weights(T, E, gap=0.0) if pair is None else pair
        _, p = Zv.shape
        h = self.hidden
        i1 = p * h; i2 = i1 + h
        n_par = i2 + h

        def fg(theta):
            W1 = theta[:i1].reshape(p, h); b1 = theta[i1:i2]; W2 = theta[i2:]
            H = np.tanh(Zv @ W1 + b1)
            s = np.clip(H @ W2, -25.0, 25.0)
            D = s[None, :] - s[ev, None]
            loss = float(np.sum(W * np.logaddexp(0.0, D))) + 0.5 * self.lam * float(np.sum(W1 * W1) + np.sum(W2 * W2))
            Q = W * expit(D)
            gs = Q.sum(axis=0); gs[ev] -= Q.sum(axis=1)
            dW2 = H.T @ gs + self.lam * W2
            dZ = np.outer(gs, W2) * (1.0 - H * H)
            return loss, np.concatenate([(Zv.T @ dZ + self.lam * W1).ravel(), dZ.sum(axis=0), dW2])

        rng = np.random.default_rng(self.seed)
        self.params = []
        for _ in range(self.n_bag):
            th0 = rng.normal(0.0, 0.05, size=n_par)
            res = minimize(fg, th0, jac=True, method="L-BFGS-B", options={"maxiter": self.maxiter, "ftol": 1e-7})
            W1 = res.x[:i1].reshape(p, h); b1 = res.x[i1:i2]; W2 = res.x[i2:]
            self.params.append((W1, b1, W2))
        return self

    def predict(self, X, Z=None):
        Zv = self.sc(X) if Z is None else Z
        return np.mean([np.tanh(Zv @ W1 + b1) @ W2 for W1, b1, W2 in self.params], axis=0)


class MultiScaleCatAFT:
    def __init__(self, seeds=(11, 23, 37, 53)):
        self.seeds = seeds
    def fit(self, X, T, E):
        tt = np.asarray(T, float)
        lbl = np.column_stack([tt, np.where(np.asarray(E) == 1, tt, -1.0)])
        menu = [(0.60, 30.0, 410), (0.75, 35.0, 390), (0.55, 35.0, 430), (0.85, 30.0, 375)]
        xv = X.to_numpy(dtype=float)
        self.ms = [
            CatBoostRegressor(
                loss_function=f"SurvivalAft:dist=Normal;scale={sc}",
                iterations=it, depth=2, learning_rate=0.028, l2_leaf_reg=l2,
                rsm=0.35, subsample=0.75, random_seed=sd, thread_count=4,
                verbose=False, allow_writing_files=False,
            ).fit(xv, lbl)
            for sd, (sc, l2, it) in zip(self.seeds, menu)
        ]
        return self
    def predict(self, X):
        xv = X.to_numpy(dtype=float)
        return np.mean([-m.predict(xv) for m in self.ms], axis=0)


# ==================== Survival Targets & Auxiliary Learners ====================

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
    def eval_G(qt):
        pos = np.searchsorted(uniq_t, np.asarray(qt, dtype=float), side="right") - 1
        return np.where(pos >= 0, surv[np.clip(pos, 0, len(surv) - 1)], 1.0)
    return eval_G


def fast_jackknife_rmst(T, E, tau):
    T = np.asarray(T, dtype=float); E = np.asarray(E, dtype=int); n = len(T)
    u_times, inv = np.unique(T, return_inverse=True)
    lt = u_times < tau; u = u_times[lt]; m = len(u)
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
        ar = at_risk.copy(); d = d_at_bin.copy()
        ar[:min(b + 1, m)] -= 1.0
        if b < m and ev == 1:
            d[b] -= 1.0
        s = np.cumprod(np.where(ar > 0, 1.0 - d / np.maximum(ar, 1.0), 1.0))
        uniq_vals[idx] = n * full_rmst - (n - 1) * (u[0] + np.dot(s, dt))
    return uniq_vals[key_inv]


def km_survival_target(T, E, event_shift=0.15):
    T = np.asarray(T, dtype=float); E = np.asarray(E, dtype=int)
    uniq = np.unique(T); surv = np.ones_like(uniq, dtype=float); s = 1.0
    for i, ut in enumerate(uniq):
        ar = np.sum(T >= ut); d = np.sum((T == ut) & (E == 1))
        if ar > 0:
            s *= (1.0 - d / ar)
        surv[i] = s
    s_t = surv[np.searchsorted(uniq, T, side="left")]
    return np.where(E == 1, s_t + event_shift, s_t * 0.5)


def fit_discrete_cb(X_tr, T_tr, E_tr, X_va_list, cuts=(180, 280, 400, 540, 720, 950, 1250, 1650), seed=42, iters=320):
    edges = np.array([99.0] + list(cuts) + [2200.0], dtype=float)
    widths = np.diff(edges); K = len(widths); Xv = X_tr.reset_index(drop=True)
    rows, ys, ws, ivs = [], [], [], []
    for k in range(K):
        lo, hi = edges[k], edges[k + 1]; idx = np.where(T_tr > lo)[0]
        if len(idx) == 0:
            continue
        t_i, e_i = T_tr[idx], E_tr[idx]
        ev = (e_i == 1) & (t_i <= hi); cens = (e_i == 0) & (t_i <= hi)
        w_i = np.where(cens, np.clip((t_i - lo) / (hi - lo), 0.05, 1.0), 1.0)
        rows.append(idx); ys.append(ev.astype(int)); ws.append(w_i); ivs.append(np.full(len(idx), k, dtype=int))
    rows, ys, ws, ivs = np.concatenate(rows), np.concatenate(ys), np.concatenate(ws), np.concatenate(ivs)
    XL = Xv.iloc[rows].reset_index(drop=True).copy()
    for k in range(K):
        XL[f"_iv{k}"] = (ivs == k).astype(float)
    XL["_iv_ord"] = ivs.astype(float) / K
    clf = CatBoostClassifier(
        iterations=iters, learning_rate=0.03, depth=3, l2_leaf_reg=15.0,
        subsample=0.75, rsm=0.5, random_seed=seed, thread_count=4, verbose=False
    ).fit(XL, ys, sample_weight=ws)
    out = []
    for xv in X_va_list:
        xv = xv.reset_index(drop=True); n_v = len(xv); H = np.zeros((n_v, K), dtype=float)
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


# ==================== Five Orthogonal Paradigm Heads ====================

def fit_p8_shift_pure_fold(X_tr, T_tr, E_tr, X_va_list, st_list=None, seed=42):
    """P8 Shift-Pure Paradigm (79 pure clinical cols, ZERO sparse/AE/MH/isna):
    PairwiseMLP + 5-Horizon IPCW (LR + depth-2 CatBoost) + Discrete-Time Hazard + 3-Horizon Jackknife-RMST."""
    cols = [c for c in X_tr.columns if X_tr[c].nunique() > 1]
    Xtr = X_tr[cols]; Xvas = [xv[cols] for xv in X_va_list]
    sc = ProbitScaler(Xtr); Ztr = sc(Xtr); Zvas = [sc(xv) for xv in Xvas]
    p0 = _pair_weights(T_tr, E_tr, gap=0.0)

    # 1) Pure-NumPy Pairwise-Ranking MLP
    mlp = PairwiseMLP(hidden=18, lam=0.22, n_bag=3, seed=seed, maxiter=50).fit(Xtr, T_tr, E_tr, sc=sc, Z=Ztr, pair=p0)

    # 2) 5-Horizon IPCW (LogisticRegression + depth-2 CatBoost)
    eval_G = km_censoring_survival(T_tr, E_tr)
    p_ipcw_lr = [np.zeros(len(xv)) for xv in Xvas]
    p_ipcw_cb = [np.zeros(len(xv)) for xv in Xvas]
    n_h = 0
    for h in (270, 450, 730, 1095, 1460):
        known = ((E_tr == 1) & (T_tr <= h)) | (T_tr > h)
        yk = ((E_tr[known] == 1) & (T_tr[known] <= h)).astype(int)
        if yk.sum() < 15 or (len(yk) - yk.sum()) < 15:
            continue
        t_eff = np.where(yk == 1, T_tr[known], float(h))
        wk = np.clip(1.0 / eval_G(t_eff), 1.0, 8.0)
        lr = LogisticRegression(C=0.03, max_iter=300).fit(Ztr[known], yk, sample_weight=wk)
        cb_h = CatBoostClassifier(
            iterations=200, learning_rate=0.028, depth=2, l2_leaf_reg=22.0,
            subsample=0.75, rsm=0.5, random_seed=seed + h, thread_count=4, verbose=False
        ).fit(Xtr.iloc[known], yk, sample_weight=wk)
        for i, (xv, zv) in enumerate(zip(Xvas, Zvas)):
            st_i = st_list[i] if st_list is not None else None
            nf = (lambda v: cohort_gauss(v, st_i)) if st_i is not None else probit_rank
            p_ipcw_lr[i] += nf(lr.predict_proba(zv)[:, 1])
            p_ipcw_cb[i] += nf(cb_h.predict_proba(xv)[:, 1])
        n_h += 1

    # 3) Discrete-Time Hazard CatBoost (-RMST)
    p_disc = fit_discrete_cb(Xtr, T_tr, E_tr, Xvas, seed=seed + 3, iters=300)

    # 4) 3-Horizon Jackknife-RMST (RidgeCV + ExtraTrees)
    p_rm_r = [np.zeros(len(xv)) for xv in Xvas]
    p_rm_e = [np.zeros(len(xv)) for xv in Xvas]
    for hi, tau in enumerate((540.0, 900.0, 1350.0)):
        ypo = fast_jackknife_rmst(T_tr, E_tr, tau)
        rd = RidgeCV(alphas=np.logspace(1.0, 4.0, 15)).fit(Ztr, ypo)
        et = ExtraTreesRegressor(
            n_estimators=180, max_depth=7, min_samples_leaf=14, max_features=0.4,
            random_state=seed + 100 * hi, n_jobs=4
        ).fit(Ztr, ypo)
        for i, zv in enumerate(Zvas):
            st_i = st_list[i] if st_list is not None else None
            nf = (lambda v: cohort_gauss(v, st_i)) if st_i is not None else probit_rank
            p_rm_r[i] += nf(-rd.predict(zv)) / 3.0
            p_rm_e[i] += nf(-et.predict(zv)) / 3.0

    outs = []
    for i, (xv, zv) in enumerate(zip(Xvas, Zvas)):
        st_i = st_list[i] if st_list is not None else None
        nf = (lambda v: cohort_gauss(v, st_i)) if st_i is not None else probit_rank
        p_mlp = nf(mlp.predict(xv, Z=zv))
        p_lr = nf(p_ipcw_lr[i] / max(n_h, 1))
        p_cb = nf(p_ipcw_cb[i] / max(n_h, 1))
        p_dc = nf(p_disc[i])
        p_rm = 0.55 * nf(p_rm_r[i]) + 0.45 * nf(p_rm_e[i])
        outs.append(0.25 * p_mlp + 0.20 * p_lr + 0.20 * p_cb + 0.15 * p_dc + 0.20 * p_rm)
    return outs


class DomainRecencyV2Head:
    """P5_v2 (83 cols): 50% Smooth/Kernel (ProbitCoxRidge + exact RKHS Poly2 gap=0/0.5)
    + 50% Depth-2 Trees (XGBCox + CatBoost Cox + MultiScaleCatAFT)."""
    def __init__(self, seed=42):
        self.seed = seed
    def fit(self, X, T, E):
        self.cols = [c for c in X.columns if X[c].nunique() > 1]
        Xf = X[self.cols]
        y_cox = np.where(E == 1, T, -T)
        self.sc = ProbitScaler(Xf)
        Z = self.sc(Xf)
        spec = _poly2_spectral(Z, 0.25)
        p0 = _pair_weights(T, E, gap=0.0)
        p5 = _pair_weights(T, E, gap=0.5)
        self.cr = ProbitCoxRidge(l2=1.2).fit(Xf, T, E, sc=self.sc, Z=Z)
        self.pw0 = Poly2KernelPairwise(gap=0.0, l2=0.02, c_poly=0.25).fit(Xf, T, E, sc=self.sc, Z=Z, spec=spec, pair=p0)
        self.pw5 = Poly2KernelPairwise(gap=0.5, l2=0.02, c_poly=0.25).fit(Xf, T, E, sc=self.sc, Z=Z, spec=spec, pair=p5)
        self.xc = XGBCox(rounds=320, max_depth=2, seed=self.seed, min_child_weight=8.0, reg_lambda=8.0).fit(Xf, T, E)
        self.cb = CatBoostRegressor(
            loss_function="Cox", iterations=340, learning_rate=0.027, depth=2,
            l2_leaf_reg=22.0, subsample=0.8, rsm=0.5, random_seed=self.seed, thread_count=4, verbose=False
        ).fit(Xf, y_cox)
        self.aft = MultiScaleCatAFT(seeds=(self.seed, self.seed + 13, self.seed + 29, self.seed + 47)).fit(Xf, T, E)
        return self
    def predict(self, X, st=None):
        Xf = X[self.cols]
        Zv = self.sc(Xf)
        nf = (lambda v: cohort_gauss(v, st)) if st is not None else probit_rank
        sm = 0.35 * nf(self.cr.predict(Xf, Z=Zv)) + 0.35 * nf(self.pw0.predict(Xf, Z=Zv)) + 0.30 * nf(self.pw5.predict(Xf, Z=Zv))
        tr_p = 0.30 * nf(self.xc.predict(Xf)) + 0.35 * nf(self.cb.predict(Xf)) + 0.35 * nf(self.aft.predict(Xf))
        return 0.50 * nf(sm) + 0.50 * nf(tr_p)


class ProbitBioV2Head:
    """P3_v2 (176 curated documented cols): rebalanced 55% Smooth/Kernel + 45% Depth-2 Trees."""
    def __init__(self, seed=42):
        self.seed = seed
    def fit(self, X, T, E):
        self.cols = [c for c in X.columns if X[c].nunique() > 1]
        Xf = X[self.cols]
        y_cox = np.where(E == 1, T, -T)
        self.sc = ProbitScaler(Xf)
        Z = self.sc(Xf)
        spec = _poly2_spectral(Z, 0.30)
        p0 = _pair_weights(T, E, gap=0.0)
        p5 = _pair_weights(T, E, gap=0.5)
        self.z_models = [
            Poly2KernelPairwise(gap=0.0, l2=0.015, c_poly=0.30).fit(Xf, T, E, sc=self.sc, Z=Z, spec=spec, pair=p0),
            Poly2KernelPairwise(gap=0.5, l2=0.015, c_poly=0.30).fit(Xf, T, E, sc=self.sc, Z=Z, spec=spec, pair=p5),
            SplinePairwise(l2=2.0).fit(Xf, T, E, sc=self.sc, Z=Z, pair=p0),
            PairwiseElasticNet(l1=0.002, l2=3.0).fit(Xf, T, E, sc=self.sc, Z=Z, pair=p0),
            ProbitCoxRidge(l2=1.5).fit(Xf, T, E, sc=self.sc, Z=Z),
        ]
        self.aft = MultiScaleCatAFT(seeds=(self.seed, self.seed + 12, self.seed + 26, self.seed + 42)).fit(Xf, T, E)
        self.xc = XGBCox(rounds=320, max_depth=2, seed=self.seed, min_child_weight=8.0, reg_lambda=10.0).fit(Xf, T, E)
        self.cb = CatBoostRegressor(
            loss_function="Cox", iterations=340, learning_rate=0.027, depth=2,
            l2_leaf_reg=25.0, subsample=0.75, rsm=0.40, random_seed=self.seed + 7, thread_count=4, verbose=False
        ).fit(Xf, y_cox)
        return self
    def predict(self, X, st=None):
        Xf = X[self.cols]
        Zv = self.sc(Xf)
        nf = (lambda v: cohort_gauss(v, st)) if st is not None else probit_rank
        sm = np.mean([nf(m.predict(Xf, Z=Zv)) for m in self.z_models], axis=0)
        tr_p = 0.50 * nf(self.aft.predict(Xf)) + 0.25 * nf(self.xc.predict(Xf)) + 0.25 * nf(self.cb.predict(Xf))
        return 0.55 * nf(sm) + 0.45 * nf(tr_p)


class ClinicalCoxTrioHead:
    """P2 Clinical Cox Trio (by_day dedup; Registry uses full+core+compact; Trial uses shift-safe core+compact)."""
    def __init__(self, seed=42):
        self.seed = seed
    def fit(self, views, T, E):
        y_cox = np.where(E == 1, T, -T)
        self.cols = {}
        for vn in ("core", "full", "compact"):
            X = views[vn]
            self.cols[vn] = [c for c in X.columns if X[c].nunique() > 1 and len(X) - int(X[c].fillna(0).value_counts().iloc[0]) >= 8]
        self.cb_core = CatBoostRegressor(
            loss_function="Cox", iterations=320, learning_rate=0.03, depth=3,
            l2_leaf_reg=18.0, subsample=0.8, rsm=0.45, random_seed=self.seed, thread_count=4, verbose=False
        ).fit(views["core"][self.cols["core"]], y_cox)
        self.cb_comp = CatBoostRegressor(
            loss_function="Cox", iterations=280, learning_rate=0.03, depth=3,
            l2_leaf_reg=18.0, subsample=0.8, rsm=0.5, random_seed=self.seed + 17, thread_count=4, verbose=False
        ).fit(views["compact"][self.cols["compact"]], y_cox)
        self.cb_full = CatBoostRegressor(
            loss_function="Cox", iterations=320, learning_rate=0.03, depth=3,
            l2_leaf_reg=22.0, subsample=0.8, rsm=0.35, random_seed=self.seed + 31, thread_count=4, verbose=False
        ).fit(views["full"][self.cols["full"]], y_cox)
        self.cr_core = CoxRidgeMiss(l2=1.2).fit(views["core"][self.cols["core"]], T, E)
        self.cr_comp = CoxRidgeMiss(l2=1.0).fit(views["compact"][self.cols["compact"]], T, E)
        self.hz_core, self.hz_full = [], []
        for h in (365, 730, 1095):
            known = ((E == 1) & (T <= h)) | (T > h)
            yk = ((E[known] == 1) & (T[known] <= h)).astype(int)
            if yk.sum() < 15 or (len(yk) - yk.sum()) < 15:
                continue
            self.hz_core.append(CatBoostClassifier(
                iterations=200, learning_rate=0.032, depth=3, l2_leaf_reg=18.0,
                subsample=0.8, rsm=0.45, random_seed=self.seed + h, thread_count=4, verbose=False
            ).fit(views["core"][self.cols["core"]].iloc[known], yk))
            self.hz_full.append(CatBoostClassifier(
                iterations=200, learning_rate=0.032, depth=3, l2_leaf_reg=22.0,
                subsample=0.8, rsm=0.35, random_seed=self.seed + h + 7, thread_count=4, verbose=False
            ).fit(views["full"][self.cols["full"]].iloc[known], yk))
        return self
    def predict(self, views, mode="registry", st=None):
        nf = (lambda v: cohort_gauss(v, st)) if st is not None else probit_rank
        p_cbc = nf(self.cb_core.predict(views["core"][self.cols["core"]]))
        p_cbm = nf(self.cb_comp.predict(views["compact"][self.cols["compact"]]))
        p_crc = nf(self.cr_core.predict(views["core"][self.cols["core"]]))
        p_crm = nf(self.cr_comp.predict(views["compact"][self.cols["compact"]]))
        p_hzc = np.mean([nf(m.predict_proba(views["core"][self.cols["core"]])[:, 1]) for m in self.hz_core], axis=0)
        if mode == "trial":
            return 0.25 * p_cbc + 0.20 * p_cbm + 0.20 * p_crc + 0.15 * p_crm + 0.20 * p_hzc
        p_cbf = nf(self.cb_full.predict(views["full"][self.cols["full"]]))
        p_hzf = np.mean([nf(m.predict_proba(views["full"][self.cols["full"]])[:, 1]) for m in self.hz_full], axis=0)
        return 0.20 * p_cbc + 0.12 * p_cbm + 0.20 * p_cbf + 0.14 * p_crc + 0.10 * p_crm + 0.12 * p_hzc + 0.12 * p_hzf


# ==================== P6: v7 Compliant 50/50 Core ====================

def prep_floor_sd(X_tr, X_va_list, sd_floor=0.30, clip_z=3.5):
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
            sv = np.sort(tr_v[ok]); m = len(sv)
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
    t_cols = [c for c in ["log_elapsed_diag", "pmed_log_last_start", "pmed_log_last_end",
                          "prad_log_last_start", "psur_log_last"] if c in cols]
    if not t_cols:
        return A_tr, B_vas
    idx = [cols.index(c) for c in t_cols]
    st = SplineTransformer(n_knots=4, degree=2, include_bias=False, extrapolation="constant")
    S_tr = st.fit_transform(A_tr[:, idx])
    mu = S_tr.mean(axis=0)
    sd = np.where(S_tr.std(axis=0) > 1e-6, S_tr.std(axis=0), 1.0)
    return np.hstack([A_tr, 0.5 * (S_tr - mu) / sd]), [np.hstack([B, 0.5 * (st.transform(B[:, idx]) - mu) / sd]) for B in B_vas]


def cox_l2_fit(X, T, E, W=None, penalizer=1.5):
    X = np.asarray(X, float); T = np.asarray(T, float); E = np.asarray(E, int)
    n, p = X.shape; w = np.ones(n) if W is None else np.asarray(W, float)
    order = np.argsort(T, kind="mergesort")
    Xs, Ts, Es, ws = X[order], T[order], E[order], w[order]
    starts = np.r_[0, np.where(np.diff(Ts) != 0)[0] + 1]
    ev_w = np.add.reduceat(ws * Es, starts)
    ev_wx = np.add.reduceat((ws * Es)[:, None] * Xs, starts, axis=0)
    has_ev = ev_w > 0; ev_wx_sum = ev_wx[has_ev].sum(axis=0)
    w_tot = float(np.sum(w)); pen = w_tot * penalizer; inv_n = 1.0 / w_tot
    def fg(beta):
        eta = np.clip(Xs @ beta, -30.0, 30.0); mx = eta.max()
        we = ws * np.exp(eta - mx)
        S0 = np.cumsum(we[::-1])[::-1]
        S1 = np.cumsum((we[:, None] * Xs)[::-1], axis=0)[::-1]
        S0g, S1g = S0[starts[has_ev]], S1[starts[has_ev]]
        ll = float(ev_wx_sum @ beta) - float(np.sum(ev_w[has_ev] * (np.log(S0g) + mx)))
        grad = ev_wx_sum - (ev_w[has_ev, None] * (S1g / S0g[:, None])).sum(axis=0)
        return (-ll + 0.5 * pen * float(beta @ beta)) * inv_n, (-grad + pen * beta) * inv_n
    return minimize(fg, np.zeros(p), method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-11, "gtol": 1e-7}).x


def fit_pairwise_exact(A_tr, T_tr, E_tr, B_va_list, lam=1.2):
    n, p = A_tr.shape; ev = np.where(E_tr == 1)[0]
    M = ((T_tr[None, :] > T_tr[ev, None]) | ((T_tr[None, :] == T_tr[ev, None]) & (E_tr[None, :] == 0))).astype(float)
    inv_P = 1.0 / max(float(M.sum()), 1.0)
    def lg(beta):
        s = A_tr @ beta; D = s[ev, None] - s[None, :]
        loss = inv_P * float(np.sum(M * np.logaddexp(0.0, -D))) + 0.5 * lam * float(beta @ beta)
        Q = M * expit(-D) * inv_P
        ds = Q.sum(axis=0); ds[ev] -= Q.sum(axis=1)
        return loss, A_tr.T @ ds + lam * beta
    res = minimize(lg, np.zeros(p), method="L-BFGS-B", jac=True, options={"maxiter": 80, "ftol": 1e-8})
    return [B @ res.x for B in B_va_list]


def fit_parametric_aft(A_tr, T_tr, E_tr, B_va_list, dist="loglogistic", penalizer=0.5):
    X = np.asarray(A_tr, float); y = np.log(np.clip(np.asarray(T_tr, float), 1.0, None))
    E = np.asarray(E_tr, float); n, p = X.shape; inv_n = 1.0 / n
    def fg(theta):
        mu = theta[0]; log_sig = np.clip(theta[1], -3.0, 2.0); sig = np.exp(log_sig); inv_sig = 1.0 / sig
        beta = theta[2:]; z = np.clip((y - mu - X @ beta) * inv_sig, -25.0, 25.0)
        if dist == "loglogistic":
            lp = np.logaddexp(0.0, z); p_z = expit(z)
            nll = np.sum(E * (log_sig - z) + (1.0 + E) * lp)
            dnll_dz = (1.0 + E) * p_z - E
        else:
            c_idx = (E < 0.5); nll_e = E * (log_sig + 0.5 * z * z)
            ls_c = np.zeros(n); mill = np.zeros(n)
            if c_idx.any():
                zc = z[c_idx]; lnd = log_ndtr(-zc)
                ls_c[c_idx] = -lnd
                mill[c_idx] = np.exp(np.clip(-0.5 * zc * zc - 0.5 * np.log(2.0 * np.pi) - lnd, -30.0, 20.0))
            nll = np.sum(nll_e + ls_c); dnll_dz = E * z + (1.0 - E) * mill
        loss = nll * inv_n + 0.5 * penalizer * float(beta @ beta)
        return float(loss), np.concatenate([[-np.sum(dnll_dz) * inv_sig * inv_n, np.sum(E - dnll_dz * z) * inv_n],
                                            -(X.T @ dnll_dz) * inv_sig * inv_n + penalizer * beta])
    init = np.concatenate([[float(np.median(y)), 0.0], np.zeros(p)])
    beta = minimize(fg, init, method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-10}).x[2:]
    return [-(B @ beta) for B in B_va_list]


def fit_cox_mlp(X_tr_s, T_tr, E_tr, X_va_s_list, hidden=16, lam=0.14, seed=42, n_bag=3):
    X = np.asarray(X_tr_s, float); T = np.asarray(T_tr, float); E = np.asarray(E_tr, int)
    n, p = X.shape; order = np.argsort(T, kind="mergesort")
    Xs, Ts, Es = X[order], T[order], E[order]
    starts = np.r_[0, np.where(np.diff(Ts) != 0)[0] + 1]
    ev_c = np.add.reduceat(Es.astype(float), starts); has_ev = ev_c > 0
    grp_of_row = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, n])); inv_n = 1.0 / n
    def unpack(theta):
        i1 = p * hidden; i2 = i1 + hidden
        return theta[:i1].reshape(p, hidden), theta[i1:i2], theta[i2:i2 + hidden]
    def loss_grad(theta):
        W1, b1, W2 = unpack(theta)
        H = np.tanh(Xs @ W1 + b1); eta = np.clip(H @ W2, -25.0, 25.0); mx = eta.max()
        r = np.exp(eta - mx); S0 = np.cumsum(r[::-1])[::-1]; S0g = S0[starts]
        nll = (-np.dot(Es, eta) + np.sum(ev_c[has_ev] * (np.log(S0g[has_ev]) + mx))) * inv_n
        reg = 0.5 * lam * (np.sum(W1 * W1) + np.sum(W2 * W2))
        A = np.cumsum(np.where(has_ev, ev_c / S0g, 0.0))[grp_of_row]
        d_eta = (r * A - Es) * inv_n; dW2 = H.T @ d_eta + lam * W2
        dZ = np.outer(d_eta, W2) * (1.0 - H * H)
        return float(nll + reg), np.concatenate([(Xs.T @ dZ + lam * W1).ravel(), dZ.sum(axis=0), dW2])
    preds = [np.zeros(len(b)) for b in X_va_s_list]
    rng = np.random.default_rng(seed); n_params = p * hidden + 2 * hidden
    for _ in range(n_bag):
        res = minimize(loss_grad, rng.normal(0.0, 0.05, size=n_params), method="L-BFGS-B", jac=True,
                       options={"maxiter": 90, "ftol": 1e-7})
        W1, b1, W2 = unpack(res.x)
        for i, xv in enumerate(X_va_s_list):
            preds[i] += (np.tanh(xv @ W1 + b1) @ W2) / n_bag
    return preds


def fit_ipcw_lr(A_tr, T_tr, E_tr, B_va_list, C=0.025):
    eval_G = km_censoring_survival(T_tr, E_tr)
    preds = [np.zeros(len(B)) for B in B_va_list]; used = 0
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
            preds[i] += probit_rank(lr.predict_proba(B)[:, 1])
        used += 1
    return [p / max(used, 1) for p in preds]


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
            iterations=210, learning_rate=0.032, depth=3, l2_leaf_reg=20.0,
            subsample=0.75, rsm=0.5, random_seed=seed + h, thread_count=4, verbose=False
        ).fit(X_tr.iloc[known], yk, sample_weight=wk)
        for i, xv in enumerate(X_va_list):
            p_ev[i] += probit_rank(cb_e.predict_proba(xv)[:, 1]) / len(horizons)
    ev_m = (E_tr == 1); y_t = -np.log(np.clip(T_tr[ev_m], 1.0, None))
    cb_t = CatBoostRegressor(
        iterations=220, learning_rate=0.032, depth=3, l2_leaf_reg=25.0,
        subsample=0.75, rsm=0.5, random_seed=seed + 77, thread_count=4, verbose=False
    ).fit(X_tr.iloc[ev_m], y_t, verbose=False)
    y_km = km_survival_target(T_tr, E_tr, event_shift=0.15)
    cb_km = CatBoostRegressor(
        iterations=240, learning_rate=0.032, depth=3, l2_leaf_reg=25.0,
        subsample=0.75, rsm=0.5, random_seed=seed + 177, thread_count=4, verbose=False
    ).fit(X_tr, y_km, verbose=False)
    return [0.40 * probit_rank(p_ev[i]) + 0.25 * probit_rank(cb_t.predict(xv)) + 0.35 * probit_rank(cb_km.predict(xv))
            for i, xv in enumerate(X_va_list)]


def fit_v7_fold(X_tr, T_tr, E_tr, X_va_list, st_list=None, seed=42):
    A_rg, B_rg, cols = prep_floor_sd(X_tr, X_va_list, sd_floor=0.30, clip_z=3.5)
    Z_tr, Z_vas = add_fold_splines(A_rg, B_rg, cols)
    y_cox = np.where(E_tr == 1, T_tr, -T_tr)
    y_lo = T_tr.copy(); y_hi = np.where(E_tr == 1, T_tr, np.inf)
    y_cb = np.column_stack([T_tr, np.where(E_tr == 1, T_tr, -1.0)])
    out = {}

    rng = np.random.default_rng(seed)
    blocks = [
        [i for i, c in enumerate(cols) if c.startswith("qs")],
        [i for i, c in enumerate(cols) if c.startswith(("qtcf", "eghr", "qtcat"))],
        [i for i, c in enumerate(cols) if c.startswith(("sbp", "dbp", "hr", "pp_", "shock"))],
        [i for i, c in enumerate(cols) if c.startswith(("wt_", "bmi_"))],
        [i for i, c in enumerate(cols) if c.startswith("ecog_")],
    ]
    blocks = [b for b in blocks if b]
    n = len(Z_tr)
    Zp, Tp, Ep, Wp = [Z_tr], [T_tr], [E_tr], [np.ones(n)]
    for _ in range(2):
        Zd = Z_tr.copy()
        for blk in blocks:
            m = rng.random(n) < 0.25
            Zd[np.ix_(m, blk)] = 0.0
        Zp.append(Zd); Tp.append(T_tr); Ep.append(E_tr); Wp.append(np.full(n, 0.25))
    b_cox = cox_l2_fit(np.vstack(Zp), np.concatenate(Tp), np.concatenate(Ep), W=np.concatenate(Wp), penalizer=1.8)
    out["spline_cox_drop"] = [zv @ b_cox for zv in Z_vas]
    out["spline_pw"] = fit_pairwise_exact(Z_tr, T_tr, E_tr, Z_vas, lam=1.2)
    p_ll = fit_parametric_aft(Z_tr, T_tr, E_tr, Z_vas, dist="loglogistic", penalizer=0.5)
    p_ln = fit_parametric_aft(Z_tr, T_tr, E_tr, Z_vas, dist="lognormal", penalizer=0.5)
    out["spline_aft"] = [0.5 * probit_rank(p_ll[i]) + 0.5 * probit_rank(p_ln[i]) for i in range(len(Z_vas))]
    out["ipcw_lr"] = fit_ipcw_lr(Z_tr, T_tr, E_tr, Z_vas, C=0.025)
    out["cox_mlp"] = fit_cox_mlp(Z_tr, T_tr, E_tr, Z_vas, hidden=16, lam=0.14, seed=seed + 50, n_bag=3)

    rmst_t = [fast_jackknife_rmst(T_tr, E_tr, tau) for tau in (730.0, 1095.0, 1460.0)]
    p_rm = [np.zeros(len(z)) for z in Z_vas]; p_et = [np.zeros(len(b)) for b in B_rg]
    for h_i, y_po in enumerate(rmst_t):
        rd = RidgeCV(alphas=np.logspace(1.0, 4.0, 15)).fit(Z_tr, y_po)
        for i, z in enumerate(Z_vas):
            p_rm[i] += probit_rank(-rd.predict(z)) / 3.0
        et = ExtraTreesRegressor(
            n_estimators=160, max_depth=8, min_samples_leaf=14, max_features=0.4,
            random_state=seed + 100 * h_i, n_jobs=4
        ).fit(A_rg, y_po)
        for i, b in enumerate(B_rg):
            p_et[i] += probit_rank(-et.predict(b)) / 3.0
    out["spline_rmst"] = p_rm

    p_ca = [np.zeros(len(xv)) for xv in X_va_list]
    for dist, sc, off in [("Normal", 1.2, 0), ("Logistic", 1.2, 100), ("Extreme", 1.0, 200)]:
        cb_a = CatBoostRegressor(
            loss_function=f"SurvivalAft:dist={dist};scale={sc}", iterations=280, learning_rate=0.032,
            depth=3, l2_leaf_reg=22.0, subsample=0.75, rsm=0.45, random_seed=seed + off, thread_count=4, verbose=False
        ).fit(X_tr, y_cb, verbose=False)
        for i, xv in enumerate(X_va_list):
            p_ca[i] += probit_rank(-cb_a.predict(xv)) / 3.0
    out["cb_aft_3d"] = p_ca
    cb_c = CatBoostRegressor(
        loss_function="Cox", iterations=280, learning_rate=0.032, depth=3,
        l2_leaf_reg=22.0, subsample=0.75, rsm=0.45, random_seed=seed + 300, thread_count=4, verbose=False
    ).fit(X_tr, y_cox, verbose=False)
    out["cb_cox"] = [cb_c.predict(xv) for xv in X_va_list]
    out["cb_disc"] = fit_discrete_cb(X_tr, T_tr, E_tr, X_va_list, seed=seed, iters=300)
    out["cibmtr_fact"] = fit_cibmtr_factorized(X_tr, T_tr, E_tr, X_va_list, seed=seed)

    dvas = [xgb.DMatrix(xv) for xv in X_va_list]
    da = xgb.DMatrix(X_tr)
    da.set_float_info("label_lower_bound", y_lo); da.set_float_info("label_upper_bound", y_hi)
    p_xa = [np.zeros(len(xv)) for xv in X_va_list]
    for dist, sc, off in [("normal", 1.2, 0), ("logistic", 1.0, 100)]:
        xa = xgb.train({
            "objective": "survival:aft", "aft_loss_distribution": dist, "aft_loss_distribution_scale": sc,
            "learning_rate": 0.022, "max_depth": 3, "min_child_weight": 25,
            "subsample": 0.75, "colsample_bytree": 0.45, "reg_alpha": 2.5, "reg_lambda": 20.0,
            "seed": seed + off, "nthread": 4, "verbosity": 0,
        }, da, num_boost_round=220)
        for i, d in enumerate(dvas):
            p_xa[i] += probit_rank(-xa.predict(d)) / 2.0
    out["xgb_aft_d3"] = p_xa
    et_km = ExtraTreesRegressor(
        n_estimators=180, max_depth=8, min_samples_leaf=14, max_features=0.4,
        random_state=seed + 500, n_jobs=4
    ).fit(A_rg, km_survival_target(T_tr, E_tr))
    out["et_rmst_km"] = [0.6 * probit_rank(p_et[i]) + 0.4 * probit_rank(et_km.predict(B_rg[i])) for i in range(len(B_rg))]

    blends = []
    for i in range(len(X_va_list)):
        st_i = st_list[i] if st_list is not None else None
        nf = (lambda v: cohort_gauss(v, st_i)) if st_i is not None else probit_rank
        sm = sum(nf(out[m][i]) for m in V7_SMOOTH) / len(V7_SMOOTH)
        tr = sum(nf(out[m][i]) for m in V7_TREE) / len(V7_TREE)
        blends.append(0.5 * nf(sm) + 0.5 * nf(tr))
    return blends


# ==================== Feature Assembly Helper ====================

def build_all_v11_views(train_raw, aux_raw, test_raw, aux_test):
    F0_tr, sp_ref = build_f0_base(train_raw, aux_raw)
    F0_te, _ = build_f0_base(test_raw, aux_test, sparse_ref=sp_ref)

    trio_tr = build_trio_tables(train_raw, aux_raw, sparse_ref=sp_ref)
    trio_cols = {k: list(v.columns) for k, v in trio_tr.items()}
    trio_te = build_trio_tables(test_raw, aux_test, ref_cols=trio_cols, sparse_ref=sp_ref)

    B_tr_base = build_bio_clean(train_raw, aux_raw, F0=F0_tr)
    B_te_base = build_bio_clean(test_raw, aux_test, F0=F0_te, ref_cols=list(B_tr_base.columns))

    D_tr_base = build_domain_recency_base(train_raw, aux_raw)
    D_te_base = build_domain_recency_base(test_raw, aux_test, ref_cols=list(D_tr_base.columns))

    EXT_tr = build_window_and_meta_extras(train_raw, aux_raw)
    EXT_te = build_window_and_meta_extras(test_raw, aux_test).reindex(columns=EXT_tr.columns)

    # P3_v2 (176 cols): B_base + all non-duplicate EXT cols
    p3_add = [c for c in EXT_tr.columns if c not in B_tr_base.columns]
    B_tr = pd.concat([B_tr_base, EXT_tr[p3_add]], axis=1)
    B_te = pd.concat([B_te_base, EXT_te[p3_add]], axis=1).reindex(columns=B_tr.columns)

    # P5_v2 (83 cols): D_base + 10 verified EXT cols + 5 high-C Bio cols
    D_tr = pd.concat([D_tr_base, EXT_tr[P5_ADD_EXT_COLS], B_tr_base[P5_ADD_BIO_COLS]], axis=1)
    D_tr = D_tr.loc[:, ~D_tr.columns.duplicated()]
    D_te = pd.concat([D_te_base, EXT_te[P5_ADD_EXT_COLS], B_te_base[P5_ADD_BIO_COLS]], axis=1).reindex(columns=D_tr.columns)

    # P8_shift_pure (79 cols): D_v2 strictly WITHOUT *_pct columns (zero AE/CTC/MH/CM counts!)
    p8_cols = [c for c in D_tr.columns if not c.endswith("_pct")]
    P8_tr = D_tr[p8_cols].copy()
    P8_te = D_te[p8_cols].copy()

    # P6_v7 (120 cols)
    X7_tr = build_v7_features(train_raw, aux_raw)
    X7_te = build_v7_features(test_raw, aux_test, ref_cols=list(X7_tr.columns))

    return dict(
        P8_tr=P8_tr, P8_te=P8_te,
        D_tr=D_tr, D_te=D_te,
        B_tr=B_tr, B_te=B_te,
        trio_tr=trio_tr, trio_te=trio_te, trio_cols=trio_cols,
        X7_tr=X7_tr, X7_te=X7_te,
    )


# ==================== Offline Two-Study Submission Runner ====================

def run_submission():
    t0 = time.time()
    train_raw, aux_raw = load_raw_data()
    test_raw, aux_test = load_test_data()

    T = train_raw["PROGRESSDAY"].values.astype(float)
    E = train_raw["PROGRESS"].values.astype(int)
    rct_mask = get_rct_proxy_mask(train_raw, aux_raw)
    splits = get_cv_splits(train_raw, seeds=SEEDS)
    nf = len(splits)

    st_te = _num(test_raw["STUDYTYPE"]).fillna(2).astype(int).values if "STUDYTYPE" in test_raw.columns else np.full(len(test_raw), 2, dtype=int)
    st1_mask = (st_te == 1)

    V = build_all_v11_views(train_raw, aux_raw, test_raw, aux_test)
    P8_tr, P8_te = V["P8_tr"], V["P8_te"]
    D_tr, D_te = V["D_tr"], V["D_te"]
    B_tr, B_te = V["B_tr"], V["B_te"]
    trio_tr, trio_te, trio_cols = V["trio_tr"], V["trio_te"], V["trio_cols"]
    X7_tr, X7_te = V["X7_tr"], V["X7_te"]

    print(
        f"v11_5p_shift_pure | train={len(train_raw)} test={len(test_raw)} folds={nf} "
        f"| P8(pure={P8_tr.shape[1]}) P5_v2(dom={D_tr.shape[1]}) P3_v2(bio={B_tr.shape[1]}) "
        f"P2(c={len(trio_cols['core'])},f={len(trio_cols['full'])},m={len(trio_cols['compact'])}) "
        f"P6(v7={X7_tr.shape[1]}) | test STUDYTYPE={dict(zip(*np.unique(st_te, return_counts=True)))} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    p_keys = ["P8_shift_pure", "P5_v2", "P3_v2", "P2_trio_reg", "P2_trio_tr", "P6_v7"]
    oof_fold = {k: [] for k in p_keys}
    te_fold = {k: [] for k in p_keys + ["P5_v2_tr"]}

    for f, (tr_i, va_i) in enumerate(splits):
        tf = time.time()

        # P8: Shift-Pure 5-Objective Non-Cox Paradigm (79 cols, ZERO sparse/AE/MH/isna)
        p8_va, p8_te = fit_p8_shift_pure_fold(
            P8_tr.iloc[tr_i], T[tr_i], E[tr_i], [P8_tr.iloc[va_i], P8_te],
            st_list=[None, st_te], seed=42 + f,
        )

        # P5_v2: Domain-Recency v2 (fold-strict CDF pct on val/Reg; within-ST1 cohort pct on Trial when n_st1 >= 20)
        D_tr_f, [D_va_f, D_te_reg_f] = apply_pct_totals(
            D_tr.iloc[tr_i], [D_tr.iloc[va_i], D_te], [False, False]
        )
        m5 = DomainRecencyV2Head(seed=42 + f).fit(D_tr_f, T[tr_i], E[tr_i])
        p5_va = m5.predict(D_va_f)
        p5_te_reg = m5.predict(D_te_reg_f, st=st_te)
        if int(st1_mask.sum()) >= 20:
            _, [D_te_st1_f] = apply_pct_totals(D_tr.iloc[tr_i], [D_te.iloc[st1_mask]], [True])
            p5_te_tr = p5_te_reg.copy()
            p5_te_tr[st1_mask] = probit_rank(m5.predict(D_te_st1_f))
        else:
            p5_te_tr = p5_te_reg.copy()

        # P3_v2: Rebalanced Compliant Probit-Bio v2 (176 cols, 55% smooth/kernel + 45% depth-2 trees)
        m3 = ProbitBioV2Head(seed=42 + f).fit(B_tr.iloc[tr_i], T[tr_i], E[tr_i])
        p3_va = m3.predict(B_tr.iloc[va_i])
        p3_te = m3.predict(B_te, st=st_te)

        # P2: Clinical Cox Trio (Registry vs Trial shift-safe routing)
        m2 = ClinicalCoxTrioHead(seed=42 + f).fit({k: v.iloc[tr_i] for k, v in trio_tr.items()}, T[tr_i], E[tr_i])
        v_va = {k: v.iloc[va_i] for k, v in trio_tr.items()}
        p2r_va = m2.predict(v_va, "registry")
        p2t_va = m2.predict(v_va, "trial")
        p2r_te = m2.predict(trio_te, "registry", st=st_te)
        p2t_te = m2.predict(trio_te, "trial", st=st_te)

        # P6: v7 Compliant 50/50 Core
        p6_va, p6_te = fit_v7_fold(
            X7_tr.iloc[tr_i], T[tr_i], E[tr_i], [X7_tr.iloc[va_i], X7_te],
            st_list=[None, st_te], seed=42 + f,
        )

        for k, va_p, te_p in [
            ("P8_shift_pure", p8_va, p8_te),
            ("P5_v2", p5_va, p5_te_reg),
            ("P3_v2", p3_va, p3_te),
            ("P2_trio_reg", p2r_va, p2r_te),
            ("P2_trio_tr", p2t_va, p2t_te),
            ("P6_v7", p6_va, p6_te),
        ]:
            va_p = np.asarray(va_p, float); te_p = np.asarray(te_p, float)
            assert len(va_p) == len(va_i) and len(te_p) == len(test_raw), k
            assert np.isfinite(va_p).all() and np.isfinite(te_p).all(), f"non-finite in {k}"
            oof_fold[k].append(va_p)
            te_fold[k].append(cohort_gauss(te_p, st_te))
        assert np.isfinite(p5_te_tr).all(), "non-finite in P5_v2_tr"
        te_fold["P5_v2_tr"].append(cohort_gauss(p5_te_tr, st_te))
        print(f"fold {f+1:2d}/{nf} done in {time.time()-tf:.1f}s (elapsed {time.time()-t0:.0f}s)", flush=True)

    # Summarize 15-fold OOF for each paradigm + Registry Head + Trial Head
    def _eval_head(name, wdict):
        c_all, c_rct = [], []
        po = np.zeros(len(T), dtype=float)
        for f, (_, vi) in enumerate(splits):
            bf = sum(w * probit_rank(oof_fold[k][f]) for k, w in wdict.items())
            c_all.append(cindex(T[vi], E[vi], bf))
            c_rct.append(cindex(T[vi][rct_mask[vi]], E[vi][rct_mask[vi]], bf[rct_mask[vi]]))
            po[vi] += probit_rank(bf) / float(len(SEEDS))
        pa = cindex(T, E, po); pr_s = cindex(T[rct_mask], E[rct_mask], po[rct_mask])
        print(f"  {name:18s} | CV_all={np.mean(c_all):.4f}+-{np.std(c_all):.4f} "
              f"| CV_rct={np.mean(c_rct):.4f}+-{np.std(c_rct):.4f} | pooled={pa:.4f} (rct={pr_s:.4f})", flush=True)
        return dict(CV_all=float(np.mean(c_all)), CV_all_std=float(np.std(c_all)),
                    CV_rct_proxy=float(np.mean(c_rct)), CV_rct_proxy_std=float(np.std(c_rct)),
                    pooled_oof=float(pa), pooled_oof_rct=float(pr_s))

    print(f"\n=== {nf}-Fold OOF Summary (Exact Lifelines C-index) ===", flush=True)
    par_metrics = {}
    for k in p_keys:
        par_metrics[k] = _eval_head(k, {k: 1.0})
    w_tr_oof = {"P8_shift_pure": 0.45, "P5_v2": 0.20, "P3_v2": 0.15, "P2_trio_tr": 0.10, "P6_v7": 0.10}
    m_reg = _eval_head("v11_Reg_Head", W_REG)
    m_tr = _eval_head("v11_Trial_Head", w_tr_oof)
    assert m_reg["pooled_oof"] > 0.62 and m_tr["pooled_oof"] > 0.62, "v11 sign check failed"

    # Combine 15-fold test predictions with Two-Study Routing
    comp = {k: np.mean(te_fold[k], axis=0) for k in te_fold}
    reg_pred = sum(w * cohort_gauss(comp[k], st_te) for k, w in W_REG.items())
    tr_pred = sum(w * cohort_gauss(comp[k], st_te) for k, w in W_TRIAL.items())
    final = np.where(st1_mask, tr_pred, reg_pred)
    final = np.asarray(cohort_gauss(final, st_te, min_group=10), dtype=float)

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
            "version": "v11_5p_shift_pure_two_study_15fold",
            "rule_c13c_compliant": True,
            "seeds": SEEDS,
            "folds": nf,
            "weights_reg": W_REG,
            "weights_trial": W_TRIAL,
            "paradigm_oof": par_metrics,
            "oof_reg_head": m_reg,
            "oof_trial_head": m_tr,
            "runtime_sec": round(time.time() - T_START, 1),
        }, fp, indent=2)
    print(f"total runtime {time.time()-T_START:.0f}s", flush=True)


if __name__ == "__main__":
    run_submission()
