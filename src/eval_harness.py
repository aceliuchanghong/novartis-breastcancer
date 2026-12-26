import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm
from sklearn.model_selection import StratifiedKFold

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
AUX_NAMES = ["ECG", "ECOG", "PriorMED", "PriorRAD", "PriorSUR", "QS1", "QS2", "VS"]
SEEDS = [42, 1024, 2026]
N_SPLITS = 5


def load_raw_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    aux = {name: pd.read_csv(DATA_DIR / "train" / f"{name}.csv") for name in AUX_NAMES}
    return train, aux


def harrell_c_index(event_times, risk_scores, event_observed):
    """Exact Harrell's C-index (higher risk_scores => earlier progression)."""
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
    """
    RCT-like (STUDYTYPE=1 proxy) subcohort (n=498, 43.5%):
    ECOG baseline <= 1, has VS base & follow-up (>=28d), has ECOG follow-up (>=28d),
    metastatic (META==1), has ECG, and has QS1.
    """
    ecog_df = aux["ECOG"]
    ecog_base = ecog_df[ecog_df["ECOGDAY"] <= 0].sort_values("ECOGDAY").groupby("USUBJID")["ECOG"].last()
    ecog_fu = ecog_df[ecog_df["ECOGDAY"] >= 28].groupby("USUBJID")["ECOG"].count()
    vs_df = aux["VS"]
    vs_base = vs_df[vs_df["VSTESTDAY"] <= 0].groupby("USUBJID").size()
    vs_fu = vs_df[vs_df["VSTESTDAY"] >= 28].groupby("USUBJID").size()
    ecg_any = aux["ECG"].groupby("USUBJID").size()
    qs1_any = aux["QS1"].groupby("USUBJID").size()

    ids = train["USUBJID"]
    mask = (
        ids.map(ecog_base).isin([0, 1])
        & (ids.map(vs_base).fillna(0) > 0)
        & (ids.map(vs_fu).fillna(0) > 0)
        & (ids.map(ecog_fu).fillna(0) > 0)
        & (train["META"] == 1)
        & (ids.map(ecg_any).fillna(0) > 0)
        & (ids.map(qs1_any).fillna(0) > 0)
    )
    return mask.values


def get_15fold_splits(train):
    """5-fold x 3-repeat StratifiedKFold stratified by PROGRESS + PROGRESSDAY quartile."""
    q = pd.qcut(train["PROGRESSDAY"], q=4, labels=False)
    strat = train["PROGRESS"].astype(int) * 4 + q.astype(int)
    splits = []
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for tr_idx, va_idx in skf.split(train, strat):
            splits.append((tr_idx, va_idx))
    return splits


def make_shifted_raw_data(train, aux, seed=999):
    """
    Create a deterministic domain-shifted copy of the raw tables to simulate
    STUDYTYPE=1 (RCT) inference-time shift:
      1. Protocolize visit schedules: keep at most 1 baseline visit (closest to Day 0)
         and 1 follow-up visit (closest to Day 56 among >=28) for ECOG, VS, ECG, QS1, QS2.
         This neutralizes irregular registry visit-count artifacts.
      2. Coding-density shift: randomly mask 50% of positive sparse registry code flags
         (MHHLG_*, CMATC_*, SAEHLG_*, CTCHLG_*, MHSOC_*, SAESOC_*, CTCSOC_*).
      3. Mild continuous measurement location/scale shift (simulating trial equipment/cohort shift):
         WEIGHT * 1.03, SYSBP - 4.0, DIABP - 2.0, QTCFTIME + 6.0, SCORE1-5 mild shift.
    """
    rng = np.random.default_rng(seed)
    tr_s = train.copy()
    sparse_prefixes = ("MHHLG_", "CMATC_", "SAEHLG_", "CTCHLG_", "MHSOC_", "SAESOC_", "CTCSOC_")
    sparse_cols = [c for c in tr_s.columns if c.startswith(sparse_prefixes)]
    for c in sparse_cols:
        vals = tr_s[c].values.copy()
        pos = np.where((vals != 0) & (~np.isnan(vals)))[0]
        if len(pos) > 0:
            drop_mask = rng.random(len(pos)) < 0.5
            vals[pos[drop_mask]] = 0
            tr_s[c] = vals

    aux_s = {k: v.copy() for k, v in aux.items()}

    def protocolize(df, day_col, target_fu=56.0):
        # Keep 1 baseline (<=0, closest to 0) and 1 follow-up (>=28, closest to target_fu)
        base = df[df[day_col] <= 0].copy()
        base["_dist"] = base[day_col].abs()
        base = base.sort_values("_dist").groupby("USUBJID", as_index=False).first().drop(columns="_dist")

        fu = df[df[day_col] >= 28].copy()
        fu["_dist"] = (fu[day_col] - target_fu).abs()
        fu = fu.sort_values("_dist").groupby("USUBJID", as_index=False).first().drop(columns="_dist")

        out = pd.concat([base, fu], ignore_index=True)
        return out

    aux_s["ECOG"] = protocolize(aux_s["ECOG"], "ECOGDAY", 56.0)
    aux_s["VS"] = protocolize(aux_s["VS"], "VSTESTDAY", 56.0)
    aux_s["ECG"] = protocolize(aux_s["ECG"], "ECGDAY", 42.0)
    aux_s["QS1"] = protocolize(aux_s["QS1"], "QSDAY", 56.0)
    aux_s["QS2"] = protocolize(aux_s["QS2"], "QSDAY", 56.0)

    # Mild measurement location/scale shift
    if "WEIGHT" in aux_s["VS"].columns:
        aux_s["VS"]["WEIGHT"] = aux_s["VS"]["WEIGHT"] * 1.03
    if "SYSBP" in aux_s["VS"].columns:
        aux_s["VS"]["SYSBP"] = aux_s["VS"]["SYSBP"] - 4.0
    if "DIABP" in aux_s["VS"].columns:
        aux_s["VS"]["DIABP"] = aux_s["VS"]["DIABP"] - 2.0
    if "QTCFTIME" in aux_s["ECG"].columns:
        aux_s["ECG"]["QTCFTIME"] = aux_s["ECG"]["QTCFTIME"] + 6.0
    for sc in ["SCORE1", "SCORE2", "SCORE3"]:
        if sc in aux_s["QS1"].columns:
            aux_s["QS1"][sc] = aux_s["QS1"][sc] * 0.95 + 2.0
    for sc in ["SCORE4", "SCORE5"]:
        if sc in aux_s["QS2"].columns:
            aux_s["QS2"][sc] = aux_s["QS2"][sc] * 0.95 + 2.0

    return tr_s, aux_s


def to_rank(x):
    return rankdata(x) / (len(x) + 1.0)


def to_gauss(x):
    r = np.clip(to_rank(x), 1e-4, 1.0 - 1e-4)
    return norm.ppf(r)


def summarize_fold_scores(scores):
    arr = np.asarray(scores, dtype=float)
    return float(arr.mean()), float(arr.std())


def eval_predictions_15fold(y_time, y_event, rct_mask, splits, preds_clean_list, preds_shift_list):
    """
    preds_clean_list[f]: array of shape (len(va_idx),) on clean val fold f
    preds_shift_list[f]: array of shape (len(va_idx),) on shifted val fold f
    """
    c_all, c_rct, c_shift = [], [], []
    for f, (_, va_idx) in enumerate(splits):
        t_va = y_time[va_idx]
        e_va = y_event[va_idx]
        m_va = rct_mask[va_idx]
        pc = preds_clean_list[f]
        ps = preds_shift_list[f]
        c_all.append(harrell_c_index(t_va, pc, e_va))
        c_rct.append(harrell_c_index(t_va[m_va], pc[m_va], e_va[m_va]))
        c_shift.append(harrell_c_index(t_va, ps, e_va))
    return {
        "CV_all_mean": float(np.mean(c_all)),
        "CV_all_std": float(np.std(c_all)),
        "CV_rct_mean": float(np.mean(c_rct)),
        "CV_rct_std": float(np.std(c_rct)),
        "CV_shift_mean": float(np.mean(c_shift)),
        "CV_shift_std": float(np.std(c_shift)),
    }
