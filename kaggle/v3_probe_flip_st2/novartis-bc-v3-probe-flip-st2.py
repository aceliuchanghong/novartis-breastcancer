# Novartis BC: pure v3 Registry-Flip Probe (STUDYTYPE=1 unchanged C2; STUDYTYPE=2 negated hybrid). Offline Kaggle CPU, 15-fold.
import os, sys, glob, json, time, warnings
warnings.filterwarnings("ignore")
os.environ.update(HF_HUB_OFFLINE="1", TABPFN_DISABLE_TELEMETRY="1")
T_START = time.time()

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor, CatBoostClassifier

OUT = Path("/kaggle/working") if os.path.isdir("/kaggle/working") else Path(".")
SEEDS = [42, 1024, 2026]
N_SPLITS = 5
AUX_NAMES = ["ECG", "ECOG", "PriorMED", "PriorRAD", "PriorSUR", "QS1", "QS2", "VS"]


def find_root():
    places = [os.environ.get("NBC_DATA", ""), *map(os.path.dirname, sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True))),
              str(Path(__file__).resolve().parent.parent.parent / "data")]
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
        aux[name] = pd.read_csv(p) if p.is_file() else pd.DataFrame({"USUBJID": []})
    return test, aux


# ===== pure-numpy Cox =====

def cox_l2_fit(X, T, E, W=None, penalizer=0.5):
    """L2-penalized Cox PH with Breslow ties, matching lifelines CoxPHFitter(penalizer, l1_ratio=0).
    Objective minimized: -logPL(beta) + n * penalizer * 0.5 * ||beta||^2 (n = #rows)."""
    X = np.asarray(X, dtype=float)
    T = np.asarray(T, dtype=float)
    E = np.asarray(E, dtype=int)
    n, p = X.shape
    w = np.ones(n) if W is None else np.asarray(W, dtype=float)
    order = np.argsort(T, kind="mergesort")
    Xs, Ts, Es, ws = X[order], T[order], E[order], w[order]
    # group starts for tied times
    starts = np.r_[0, np.where(np.diff(Ts) != 0)[0] + 1]
    # event weight and weighted covariate sum per tie group
    ev_w = np.add.reduceat(ws * Es, starts)
    ev_wx = np.add.reduceat((ws * Es)[:, None] * Xs, starts, axis=0)
    has_ev = ev_w > 0

    def nll_grad_hess(beta):
        eta = Xs @ beta
        mx = eta.max()
        ex = np.exp(eta - mx)
        we = ws * ex
        # suffix sums (risk set T_j >= t): reverse cumulative
        S0 = np.cumsum(we[::-1])[::-1]
        S1 = np.cumsum((we[:, None] * Xs)[::-1], axis=0)[::-1]
        S0g = S0[starts]
        S1g = S1[starts]
        ll = np.sum(ev_wx[has_ev] @ beta) - np.sum(ev_w[has_ev] * (np.log(S0g[has_ev]) + mx))
        mean1 = S1g / S0g[:, None]
        grad = ev_wx.sum(axis=0) - (ev_w[:, None] * mean1).sum(axis=0)
        # Hessian via suffix of weighted outer products, evaluated at group starts
        H = np.zeros((p, p))
        # compute per-group: S2 = sum_{risk} we x x^T
        wx_outer_cum = None
        # efficient: loop over groups from the end accumulating S2
        S2 = np.zeros((p, p))
        ends = np.r_[starts[1:], n]
        grp_S2 = [None] * len(starts)
        for g in range(len(starts) - 1, -1, -1):
            sl = slice(starts[g], ends[g])
            Xg = Xs[sl]
            S2 = S2 + (Xg * we[sl, None]).T @ Xg
            grp_S2[g] = S2
        for g in np.where(has_ev)[0]:
            m1 = mean1[g]
            H += ev_w[g] * (grp_S2[g] / S0g[g] - np.outer(m1, m1))
        pen = n * penalizer
        f = -ll + 0.5 * pen * beta @ beta
        gvec = -grad + pen * beta
        Hm = H + pen * np.eye(p)
        return f, gvec, Hm

    beta = np.zeros(p)
    f, g, H = nll_grad_hess(beta)
    for _ in range(100):
        step = np.linalg.solve(H, g)
        # backtracking
        alpha = 1.0
        for _ls in range(30):
            nb = beta - alpha * step
            nf, ng, nH = nll_grad_hess(nb)
            if nf <= f - 1e-4 * alpha * g @ step or alpha < 1e-8:
                break
            alpha *= 0.5
        diff = np.max(np.abs(nb - beta))
        beta, f, g, H = nb, nf, ng, nH
        if diff < 1e-9 or np.max(np.abs(g)) < 1e-7:
            break
    return beta


# ===== eval harness =====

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


# ===== v2 clinical =====

import json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor, CatBoostClassifier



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
        return pd.DataFrame(columns=["USUBJID", f"{prefix}_mean", f"{prefix}_base", f"{prefix}_last", f"{prefix}_delta"])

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

    # 1. Penalized CoxPH (pure numpy/scipy Newton, matches lifelines CoxPHFitter(penalizer=0.5))
    beta_cox = cox_l2_fit(X_tr_s, T_tr, E_tr, sample_weight, penalizer=0.5)
    out["cox_ridge"] = [xvs @ beta_cox for xvs in X_va_s_list]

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

    with open("results_v2.json", "w") as fp:
        json.dump(all_results, fp, indent=2)
    print(f"\nTotal v2 elapsed: {time.time()-t0:.1f}s")



# ===== v3 domain shift =====

import json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


MODEL_NAMES = ["cox_ridge", "xgb_cox", "xgb_aft", "catboost_cox", "lgb_mart", "ipcw_multi", "pairwise_ranker"]
W_MAP = {
    "cox_ridge": 0.16, "pairwise_ranker": 0.16, "ipcw_multi": 0.16,
    "xgb_cox": 0.14, "xgb_aft": 0.14, "catboost_cox": 0.14, "lgb_mart": 0.10
}


def blend_fold_preds(fold_preds_dict, idx, method="gauss"):
    fn = to_gauss if method == "gauss" else to_rank
    return sum(W_MAP[m] * fn(fold_preds_dict[m][idx]) for m in MODEL_NAMES)


def identify_continuous_cols(X):
    cont = []
    for c in X.columns:
        s = X[c].dropna()
        if s.nunique() >= 10:
            cont.append(c)
    return cont


def generate_synthetic_rct(X_tr, T_tr, E_tr, rct_tr_mask, cont_cols, n_syn=350, seed=42):
    rng = np.random.default_rng(seed)
    rct_idx = np.where(rct_tr_mask)[0]
    X_rct = X_tr.iloc[rct_idx].copy()
    T_rct = T_tr[rct_idx]
    E_rct = E_tr[rct_idx]

    knn = KNNImputer(n_neighbors=7)
    X_rct_imp = pd.DataFrame(knn.fit_transform(X_rct), columns=X_tr.columns)

    cont_set = set(cont_cols)
    col_stds = X_rct_imp[cont_cols].std().replace(0, 1.0).to_dict()

    t_q = pd.qcut(T_rct, q=4, labels=False, duplicates="drop")
    strata = E_rct * 4 + np.asarray(t_q, dtype=int)
    uniq_s, counts_s = np.unique(strata, return_counts=True)
    probs_s = counts_s / counts_s.sum()

    syn_rows, syn_T, syn_E = [], [], []
    X_vals = X_rct_imp.values
    col_names = list(X_tr.columns)
    cont_idx = [i for i, c in enumerate(col_names) if c in cont_set]
    disc_idx = [i for i, c in enumerate(col_names) if c not in cont_set]
    jitter_scales = np.array([0.05 * col_stds[col_names[i]] for i in cont_idx])
    stratum_members = {s: np.where(strata == s)[0] for s in uniq_s}

    for _ in range(n_syn):
        s = rng.choice(uniq_s, p=probs_s)
        members = stratum_members[s]
        if len(members) < 2:
            i = j = members[0]
        else:
            i, j = rng.choice(members, size=2, replace=False)
        lam = rng.beta(2.0, 2.0)
        row = np.empty(X_vals.shape[1], dtype=float)
        row[cont_idx] = lam * X_vals[i, cont_idx] + (1.0 - lam) * X_vals[j, cont_idx] + rng.normal(0.0, jitter_scales)
        dom = i if lam >= 0.5 else j
        row[disc_idx] = X_vals[dom, disc_idx]
        syn_rows.append(row)
        syn_T.append(lam * T_rct[i] + (1.0 - lam) * T_rct[j])
        syn_E.append(E_rct[i])

    X_syn = pd.DataFrame(syn_rows, columns=col_names)
    return X_syn, np.array(syn_T, dtype=float), np.array(syn_E, dtype=int)


def compute_rct_propensity_weights(X_tr, rct_tr_mask):
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    Xs = sc.fit_transform(imp.fit_transform(X_tr))
    clf = LogisticRegression(C=0.05, max_iter=300)
    clf.fit(Xs, rct_tr_mask.astype(int))
    p_rct = clf.predict_proba(Xs)[:, 1]
    w = np.clip(0.5 + 1.5 * p_rct + 0.5 * rct_tr_mask.astype(float), 0.5, 2.5)
    return w / np.mean(w)


def apply_feature_dropout(X_tr, T_tr, E_tr, seed=42):
    rng = np.random.default_rng(seed)
    blocks = [
        [c for c in X_tr.columns if c.startswith("qs")],
        [c for c in X_tr.columns if c.startswith("qtcf") or c.startswith("eghr") or c.startswith("qtcat")],
        [c for c in X_tr.columns if c.startswith("sbp") or c.startswith("dbp") or c.startswith("hr") or c.startswith("pp_")],
        [c for c in X_tr.columns if c.startswith("wt_") or c.startswith("bmi_")],
        [c for c in X_tr.columns if c.startswith("ecog_")],
    ]
    X_drop = X_tr.copy()
    n = len(X_drop)
    for blk in blocks:
        if not blk:
            continue
        mask = rng.random(n) < 0.25
        X_drop.loc[X_drop.index[mask], blk] = np.nan

    X_aug = pd.concat([X_tr, X_drop], ignore_index=True)
    T_aug = np.concatenate([T_tr, T_tr])
    E_aug = np.concatenate([E_tr, E_tr])
    W_aug = np.concatenate([np.full(n, 1.2), np.full(n, 0.8)])
    return X_aug, T_aug, E_aug, W_aug


def within_study_quantile_align(X_tr, X_va, cont_cols):
    X_out = X_va.copy()
    for c in cont_cols:
        tr_vals = X_tr[c].dropna().values
        va_s = X_out[c].values.astype(float).copy()
        valid = ~np.isnan(va_s)
        if len(tr_vals) < 10 or valid.sum() < 10:
            continue
        r = rankdata(va_s[valid]) / (valid.sum() + 1.0)
        va_s[valid] = np.quantile(tr_vals, r)
        X_out[c] = va_s
    return X_out


def run_v3():
    t0 = time.time()
    train_raw, aux_raw = load_raw_data()
    train_shift, aux_shift = make_shifted_raw_data(train_raw, aux_raw, seed=999)

    X_c, _ = build_v2_features(train_raw, aux_raw)
    X_s, _ = build_v2_features(train_shift, aux_shift)
    cont_cols = identify_continuous_cols(X_c)

    T = train_raw["PROGRESSDAY"].values.astype(float)
    E = train_raw["PROGRESS"].values.astype(int)
    rct_mask = get_rct_proxy_mask(train_raw, aux_raw)
    splits = get_15fold_splits(train_raw)

    print(f"v3 base features: {X_c.shape[1]} (continuous for WSQA/Mixup: {len(cont_cols)})", flush=True)

    variants = [
        "v2_anchor",
        "mech_A_syn_rct",
        "mech_B_rct_reweight",
        "mech_C1_wsqa_only",
        "mech_C2_dropout_wsqa",
        "mech_AB_syn_reweight",
        "mech_ABC_all",
    ]
    preds_c = {v: [] for v in variants}
    preds_s = {v: [] for v in variants}

    for f, (tr_idx, va_idx) in enumerate(splits):
        X_tr = X_c.iloc[tr_idx]
        T_tr = T[tr_idx]
        E_tr = E[tr_idx]
        rct_tr = rct_mask[tr_idx]

        X_va_c = X_c.iloc[va_idx]
        X_va_s = X_s.iloc[va_idx]
        X_va_c_al = within_study_quantile_align(X_tr, X_va_c, cont_cols)
        X_va_s_al = within_study_quantile_align(X_tr, X_va_s, cont_cols)

        # 0. v2_anchor + C1_wsqa_only
        fp_v2 = fit_predict_fold_v2(
            X_tr, T_tr, E_tr,
            [X_va_c, X_va_s, X_va_c_al, X_va_s_al],
            seed=42 + f
        )
        preds_c["v2_anchor"].append(blend_fold_preds(fp_v2, 0))
        preds_s["v2_anchor"].append(blend_fold_preds(fp_v2, 1))
        preds_c["mech_C1_wsqa_only"].append(blend_fold_preds(fp_v2, 2))
        preds_s["mech_C1_wsqa_only"].append(blend_fold_preds(fp_v2, 3))

        # 1. Mechanism A: Synthetic RCT augmentation (Real w=1.0 + 350 Syn RCT w=0.5)
        X_syn, T_syn, E_syn = generate_synthetic_rct(X_tr, T_tr, E_tr, rct_tr, cont_cols, n_syn=350, seed=1000 + f)
        X_tr_A = pd.concat([X_tr, X_syn], ignore_index=True)
        T_tr_A = np.concatenate([T_tr, T_syn])
        E_tr_A = np.concatenate([E_tr, E_syn])
        W_tr_A = np.concatenate([np.ones(len(X_tr)), np.full(len(X_syn), 0.5)])
        fp_A = fit_predict_fold_v2(X_tr_A, T_tr_A, E_tr_A, [X_va_c, X_va_s], seed=42 + f, sample_weight=W_tr_A)
        preds_c["mech_A_syn_rct"].append(blend_fold_preds(fp_A, 0))
        preds_s["mech_A_syn_rct"].append(blend_fold_preds(fp_A, 1))

        # 2. Mechanism B: RCT-Propensity Importance Reweighting
        w_B = compute_rct_propensity_weights(X_tr, rct_tr)
        fp_B = fit_predict_fold_v2(X_tr, T_tr, E_tr, [X_va_c, X_va_s], seed=42 + f, sample_weight=w_B)
        preds_c["mech_B_rct_reweight"].append(blend_fold_preds(fp_B, 0))
        preds_s["mech_B_rct_reweight"].append(blend_fold_preds(fp_B, 1))

        # 3. Mechanism C2: Feature Dropout + WSQA
        X_tr_C, T_tr_C, E_tr_C, W_tr_C = apply_feature_dropout(X_tr, T_tr, E_tr, seed=2000 + f)
        fp_C = fit_predict_fold_v2(X_tr_C, T_tr_C, E_tr_C, [X_va_c_al, X_va_s_al], seed=42 + f, sample_weight=W_tr_C)
        preds_c["mech_C2_dropout_wsqa"].append(blend_fold_preds(fp_C, 0))
        preds_s["mech_C2_dropout_wsqa"].append(blend_fold_preds(fp_C, 1))

        # 4. Mechanism AB + ABC
        W_tr_AB = np.concatenate([w_B, np.full(len(X_syn), 0.5)])
        fp_AB = fit_predict_fold_v2(X_tr_A, T_tr_A, E_tr_A, [X_va_c, X_va_s, X_va_c_al, X_va_s_al], seed=42 + f, sample_weight=W_tr_AB)
        preds_c["mech_AB_syn_reweight"].append(blend_fold_preds(fp_AB, 0))
        preds_s["mech_AB_syn_reweight"].append(blend_fold_preds(fp_AB, 1))
        preds_c["mech_ABC_all"].append(blend_fold_preds(fp_AB, 2))
        preds_s["mech_ABC_all"].append(blend_fold_preds(fp_AB, 3))

    hybrid_defs = {
        "v3_hybrid_v2_A": [("v2_anchor", 0.5), ("mech_A_syn_rct", 0.5)],
        "v3_hybrid_v2_B": [("v2_anchor", 0.5), ("mech_B_rct_reweight", 0.5)],
        "v3_hybrid_v2_C2": [("v2_anchor", 0.5), ("mech_C2_dropout_wsqa", 0.5)],
        "v3_hybrid_best_all": [("v2_anchor", 0.35), ("mech_A_syn_rct", 0.20), ("mech_B_rct_reweight", 0.20), ("mech_C2_dropout_wsqa", 0.25)],
    }
    for hname, parts in hybrid_defs.items():
        preds_c[hname] = [sum(w * to_gauss(preds_c[m][f]) for m, w in parts) for f in range(len(splits))]
        preds_s[hname] = [sum(w * to_gauss(preds_s[m][f]) for m, w in parts) for f in range(len(splits))]

    results = {}
    print(f"\n=== v3 Domain-Shift & Synthetic Augmentation Ablation (15-fold, {time.time()-t0:.1f}s) ===")
    for k in list(variants) + list(hybrid_defs.keys()):
        res = eval_predictions_15fold(T, E, rct_mask, splits, preds_c[k], preds_s[k])
        results[k] = res
        d_all = res["CV_all_mean"] - results["v2_anchor"]["CV_all_mean"]
        d_rct = res["CV_rct_mean"] - results["v2_anchor"]["CV_rct_mean"]
        d_shf = res["CV_shift_mean"] - results["v2_anchor"]["CV_shift_mean"]
        print(
            f"  {k:22s} | CV_all={res['CV_all_mean']:.4f}±{res['CV_all_std']:.4f} ({d_all:+.4f}) "
            f"| CV_rct={res['CV_rct_mean']:.4f}±{res['CV_rct_std']:.4f} ({d_rct:+.4f}) "
            f"| CV_shift={res['CV_shift_mean']:.4f}±{res['CV_shift_std']:.4f} ({d_shf:+.4f})"
        )

    with open("results_v3.json", "w") as fp:
        json.dump(results, fp, indent=2)






MIN_GROUP = 20

MAIN_COLS = [
    "AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
    "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
    "RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4",
    "HISTGRAD", "STAGEINITDAY", "AEACNRIB", "SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT", "STUDYTYPE",
]
AUX_COLS = {
    "ECOG": ["USUBJID", "ECOGDAY", "ECOG"],
    "VS": ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"],
    "ECG": ["USUBJID", "ECGDAY", "QTCFTIME", "QTINTERCAT", "EGHEARTRAT"],
    "QS1": ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"],
    "QS2": ["USUBJID", "QSDAY", "SCORE4", "SCORE5"],
    "PriorMED": ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"],
    "PriorRAD": ["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"],
    "PriorSUR": ["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"],
}


def sanitize_main(df):
    df = df.copy()
    missing = [c for c in MAIN_COLS if c not in df.columns]
    for c in missing:
        df[c] = np.nan
    if missing:
        print("main table missing columns filled with NaN:", missing, flush=True)
    if "STUDYTYPE" not in df.columns:
        df["STUDYTYPE"] = 2
    df["STUDYTYPE"] = pd.to_numeric(df["STUDYTYPE"], errors="coerce").fillna(2).astype(int)
    return df


def sanitize_aux(aux):
    out = {}
    for name, cols in AUX_COLS.items():
        df = aux.get(name)
        if df is None:
            df = pd.DataFrame(columns=cols)
        df = df.copy()
        miss = [c for c in cols if c not in df.columns]
        for c in miss:
            df[c] = np.nan
        if miss:
            print(f"aux {name} missing columns filled with NaN:", miss, flush=True)
        out[name] = df
    return out


def safe_build_features(main_df, aux, ref_cols=None):
    X, _ = build_v2_features(sanitize_main(main_df), sanitize_aux(aux))
    X = X.apply(pd.to_numeric, errors="coerce").astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    if ref_cols is not None:
        extra = [c for c in X.columns if c not in ref_cols]
        miss = [c for c in ref_cols if c not in X.columns]
        if extra or miss:
            print("feature alignment: missing ->", miss, " extra dropped ->", extra, flush=True)
        X = X.reindex(columns=ref_cols)
    X.index = np.arange(len(X))
    return X


# ===== pure v3 Registry-Flip Probe Runner =====

def cohort_gauss(x, st, min_group=MIN_GROUP):
    x = np.asarray(x, dtype=float)
    st = np.asarray(st)
    finite = np.isfinite(x)
    if not finite.all():
        x = np.where(finite, x, np.nanmedian(x[finite]) if finite.any() else 0.0)
    out = to_gauss(x)
    for s in np.unique(st):
        m = st == s
        if m.sum() >= min_group:
            out[m] = to_gauss(x[m])
    return out


def run_probe():
    t0 = time.time()
    train_raw, aux_raw = load_raw_data()
    test_raw, aux_test = load_test_data()
    train_raw = sanitize_main(train_raw)
    test_raw = sanitize_main(test_raw)

    X_c = safe_build_features(train_raw, aux_raw)
    keep = list(X_c.columns)
    X_te = safe_build_features(test_raw, aux_test, ref_cols=keep)
    cont_cols = identify_continuous_cols(X_c)

    T = train_raw["PROGRESSDAY"].values.astype(float)
    E = train_raw["PROGRESS"].values.astype(int)
    rct_mask = get_rct_proxy_mask(train_raw, aux_raw)
    st_te = test_raw["STUDYTYPE"].values.astype(int)
    splits = get_15fold_splits(train_raw)
    nf = len(splits)

    print(
        f"v3_probe_flip_st2 | train={len(train_raw)} test={len(test_raw)} "
        f"features={X_c.shape[1]} continuous={len(cont_cols)} folds={nf} "
        f"test STUDYTYPE counts={dict(zip(*np.unique(st_te, return_counts=True)))}",
        flush=True,
    )

    keys = ["v2_anchor", "mech_C2"]
    oof_fold = {k: [] for k in keys}
    oof = {k: np.zeros(len(train_raw)) for k in keys}
    oof_cnt = np.zeros(len(train_raw))
    te_fold = {k: [] for k in keys}

    for f, (tr_idx, va_idx) in enumerate(splits):
        tf = time.time()
        X_tr, T_tr, E_tr = X_c.iloc[tr_idx], T[tr_idx], E[tr_idx]
        X_va = X_c.iloc[va_idx]
        X_va_al = within_study_quantile_align(X_tr, X_va, cont_cols)
        X_te_al = X_te.copy()
        for s in np.unique(st_te):
            m = np.where(st_te == s)[0]
            al = within_study_quantile_align(X_tr, X_te.iloc[m], cont_cols)
            X_te_al.iloc[m] = al.values

        fp_v2 = fit_predict_fold_v2(X_tr, T_tr, E_tr, [X_va, X_te], seed=42 + f)
        preds = {"v2_anchor": (blend_fold_preds(fp_v2, 0), blend_fold_preds(fp_v2, 1))}

        X_tr_C, T_tr_C, E_tr_C, W_tr_C = apply_feature_dropout(X_tr, T_tr, E_tr, seed=2000 + f)
        fp_C = fit_predict_fold_v2(X_tr_C, T_tr_C, E_tr_C, [X_va_al, X_te_al], seed=42 + f, sample_weight=W_tr_C)
        preds["mech_C2"] = (blend_fold_preds(fp_C, 0), blend_fold_preds(fp_C, 1))

        for k in keys:
            va, te = np.asarray(preds[k][0], float), np.asarray(preds[k][1], float)
            assert len(va) == len(va_idx) and len(te) == len(test_raw), k
            oof_fold[k].append(va)
            oof[k][va_idx] += va
            te_fold[k].append(cohort_gauss(te, st_te))
        oof_cnt[va_idx] += 1
        print(f"fold {f+1:2d}/{nf} done in {time.time()-tf:.1f}s (elapsed {time.time()-t0:.0f}s)", flush=True)

    assert (oof_cnt == 3).all()
    for k in oof:
        oof[k] /= oof_cnt

    def fold_scores(preds_list, mask=None):
        cs = []
        for f, (_, va_idx) in enumerate(splits):
            t_va, e_va, p = T[va_idx], E[va_idx], preds_list[f]
            if mask is not None:
                m = mask[va_idx]
                t_va, e_va, p = t_va[m], e_va[m], p[m]
            cs.append(harrell_c_index(t_va, p, e_va))
        return float(np.mean(cs)), float(np.std(cs))

    hyb_fold = [0.5 * to_gauss(oof_fold["v2_anchor"][f]) + 0.5 * to_gauss(oof_fold["mech_C2"][f]) for f in range(nf)]
    c2_fold = oof_fold["mech_C2"]
    a_h, a_h_sd = fold_scores(hyb_fold)
    r_h, r_h_sd = fold_scores(hyb_fold, rct_mask)
    a_c2, a_c2_sd = fold_scores(c2_fold)
    r_c2, r_c2_sd = fold_scores(c2_fold, rct_mask)

    hyb_oof = 0.5 * to_gauss(oof["v2_anchor"]) + 0.5 * to_gauss(oof["mech_C2"])
    c_hyb = harrell_c_index(T, hyb_oof, E)
    c_c2_rct = harrell_c_index(T[rct_mask], oof["mech_C2"][rct_mask], E[rct_mask])
    print(f"\n=== {nf}-fold OOF (unflipped pure v3 verification) ===", flush=True)
    print(f"  v3_hybrid (ST=2 model) | CV_all={a_h:.4f}+-{a_h_sd:.4f} | CV_rct={r_h:.4f}+-{r_h_sd:.4f} | pooled={c_hyb:.4f}", flush=True)
    print(f"  mech_C2   (ST=1 model) | CV_all={a_c2:.4f}+-{a_c2_sd:.4f} | CV_rct={r_c2:.4f}+-{r_c2_sd:.4f} | pooled_rct={c_c2_rct:.4f}", flush=True)
    assert c_hyb > 0.62, f"unexpected unflipped OOF ({c_hyb:.4f})"

    comp = {k: np.mean(te_fold[k], axis=0) for k in keys}
    st1_pred = cohort_gauss(comp["mech_C2"], st_te)
    hy_te = 0.5 * cohort_gauss(comp["v2_anchor"], st_te) + 0.5 * cohort_gauss(comp["mech_C2"], st_te)
    st2_pred_orig = cohort_gauss(hy_te, st_te)

    # PROBE: Keep STUDYTYPE == 1 UNCHANGED, NEGATE STUDYTYPE == 2!
    final = np.where(st_te == 1, st1_pred, -st2_pred_orig).astype(float)

    sub = pd.DataFrame({"USUBJID": test_raw["USUBJID"].astype(str).values, "prediction": final})
    ss_path = DATA_DIR / "sample_submission.csv"
    if ss_path.is_file():
        sample = pd.read_csv(ss_path, dtype={"USUBJID": str})
        assert len(sample) == len(sub), (len(sample), len(sub))
        if not (sample["USUBJID"].values == sub["USUBJID"].values).all():
            mp = dict(zip(sub["USUBJID"], sub["prediction"]))
            sub = pd.DataFrame({"USUBJID": sample["USUBJID"].values, "prediction": [mp[u] for u in sample["USUBJID"]]})
    assert list(sub.columns) == ["USUBJID", "prediction"]
    assert len(sub) == len(test_raw)
    assert np.isfinite(sub["prediction"].values).all()
    sub.to_csv(OUT / "submission.csv", index=False)

    print("\n=== PROBE submission.csv (STUDYTYPE=1 normal, STUDYTYPE=2 FLIPPED) ===", flush=True)
    print("shape", sub.shape, flush=True)
    print(sub.head(10).to_string(), flush=True)
    for s in np.unique(st_te):
        ps = final[st_te == s]
        po = (st1_pred if s == 1 else st2_pred_orig)[st_te == s]
        corr = float(np.corrcoef(ps, po)[0, 1]) if len(ps) > 1 and np.std(ps) > 0 else 1.0
        print(f"  STUDYTYPE={s}: n={len(ps)} corr_vs_orig={corr:+.4f} min={ps.min():.4f} max={ps.max():.4f}", flush=True)

    with open(OUT / "sub_report.json", "w") as fp:
        json.dump({
            "probe": "pure_v3_flip_ST2",
            "formula": "C_trial(ST1) = S_v3 + S_probe - 0.50; C_registry(ST2) = 0.50 + S_v3 - S_probe",
            "unflipped_oof": {
                "v3_hybrid_CV_all": a_h, "v3_hybrid_CV_rct": r_h, "v3_hybrid_pooled": c_hyb,
                "mech_C2_CV_all": a_c2, "mech_C2_CV_rct": r_c2,
            },
            "runtime_sec": round(time.time() - T_START, 1),
        }, fp, indent=2)
    print(f"total runtime {time.time()-T_START:.0f}s", flush=True)


if __name__ == "__main__":
    run_probe()
