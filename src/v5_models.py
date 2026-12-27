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

from eval_harness import to_gauss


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
