"""Extra model families used by the public 0.72-0.73 recipes, for controlled ablations."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from lifelines import CoxPHFitter
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from v2_clinical import make_martingale_target, km_censoring_survival
from eval_harness import to_rank


def _prep(X_tr, X_va_list):
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    A = sc.fit_transform(imp.fit_transform(X_tr))
    return A, [sc.transform(imp.transform(x)) for x in X_va_list]


def jackknife_rmst(T, E, tau):
    """Jackknife pseudo-observations of RMST(tau) (Andersen-Klein-Rosthoej). Higher = longer survival."""
    T = np.asarray(T, float); E = np.asarray(E, int); n = len(T)

    def rmst(t, e):
        order = np.argsort(t)
        t, e = t[order], e[order]
        surv, area, prev, at_risk = 1.0, 0.0, 0.0, len(t)
        i = 0
        while i < len(t) and t[i] < tau:
            j = i
            d = 0
            while j < len(t) and t[j] == t[i]:
                d += e[j]; j += 1
            area += surv * (t[i] - prev)
            prev = t[i]
            if at_risk > 0:
                surv *= (1 - d / at_risk)
            at_risk -= (j - i)
            i = j
        area += surv * (tau - prev)
        return area

    full = rmst(T, E)
    out = np.empty(n)
    for k in range(n):
        m = np.ones(n, bool); m[k] = False
        out[k] = n * full - (n - 1) * rmst(T[m], E[m])
    return out


def fit_extra(X_tr, T_tr, E_tr, X_va_list, seed=42):
    """ExtraTrees on the martingale residual (the public 'domain pair' uses ExtraTrees on martingale)."""
    y = make_martingale_target(T_tr, E_tr)
    A, B = _prep(X_tr, X_va_list)
    et = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=15, max_features=0.4, random_state=seed, n_jobs=4)
    et.fit(A, y)
    return [et.predict(b) for b in B]


def fit_rmst(X_tr, T_tr, E_tr, X_va_list, seed=42, taus=(365.0, 730.0, 1095.0)):
    """Ridge + ExtraTrees regression on RMST pseudo-observations; risk = negative predicted RMST."""
    from sklearn.linear_model import Ridge
    A, B = _prep(X_tr, X_va_list)
    preds = [np.zeros(len(b)) for b in B]
    for tau in taus:
        y = jackknife_rmst(T_tr, E_tr, tau)
        rg = Ridge(alpha=30.0).fit(A, y)
        et = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=15, max_features=0.4, random_state=seed, n_jobs=4).fit(A, y)
        for i, b in enumerate(B):
            preds[i] += 0.5 * to_rank(-rg.predict(b)) / len(taus) + 0.5 * to_rank(-et.predict(b)) / len(taus)
    return preds


def fit_horizon_cat(X_tr, T_tr, E_tr, X_va_list, seed=42, horizons=(250, 400, 600, 900)):
    """'Progressed by day h?' CatBoost classifiers with IPCW weights (public Cox-trio 'days' member)."""
    eval_G = km_censoring_survival(T_tr, E_tr)
    preds = [np.zeros(len(x)) for x in X_va_list]
    used = 0
    for h in horizons:
        pos = (T_tr <= h) & (E_tr == 1)
        neg = T_tr > h
        keep = pos | neg
        if pos.sum() < 15 or neg.sum() < 15:
            continue
        y = pos[keep].astype(int)
        t_eff = np.where(pos[keep], T_tr[keep], h)
        w = np.clip(1.0 / eval_G(t_eff), 0.2, 5.0)
        cb = CatBoostClassifier(iterations=300, learning_rate=0.03, depth=3, l2_leaf_reg=10.0, random_seed=seed + h,
                                thread_count=4, verbose=False)
        cb.fit(X_tr.iloc[keep], y, sample_weight=w)
        for i, x in enumerate(X_va_list):
            preds[i] += to_rank(cb.predict_proba(x)[:, 1])
        used += 1
    return [p / max(used, 1) for p in preds]


def fit_interval_hazard(X_tr, T_tr, E_tr, X_va_list, seed=42, cuts=(180, 300, 450, 600, 800, 1050, 1400)):
    """Discrete-time hazard: person-interval expansion, CatBoost classifier, risk = sum of interval hazards."""
    edges = np.array([0.0] + list(cuts) + [np.inf])
    rows, ys, iv = [], [], []
    Xv = X_tr.reset_index(drop=True)
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        at_risk = T_tr > lo
        ev = at_risk & (E_tr == 1) & (T_tr <= hi)
        idx = np.where(at_risk)[0]
        rows.append(idx); ys.append(ev[idx].astype(int)); iv.append(np.full(len(idx), k))
    rows = np.concatenate(rows); ys = np.concatenate(ys); iv = np.concatenate(iv)
    XL = Xv.iloc[rows].reset_index(drop=True).copy()
    K = len(edges) - 1
    for k in range(K):
        XL[f"_iv{k}"] = (iv == k).astype(float)
    cb = CatBoostClassifier(iterations=400, learning_rate=0.03, depth=3, l2_leaf_reg=10.0, random_seed=seed,
                            thread_count=4, verbose=False)
    cb.fit(XL, ys)
    out = []
    for x in X_va_list:
        x = x.reset_index(drop=True)
        haz = np.zeros(len(x))
        for k in range(K):
            XX = x.copy()
            for kk in range(K):
                XX[f"_iv{kk}"] = 1.0 if kk == k else 0.0
            haz += cb.predict_proba(XX)[:, 1]
        out.append(haz)
    return out


def fit_cox_enet(X_tr, T_tr, E_tr, X_va_list, penalizer=0.05, l1_ratio=0.5):
    A, B = _prep(X_tr, X_va_list)
    cols = [f"f{i}" for i in range(A.shape[1])]
    df = pd.DataFrame(A, columns=cols); df["T"] = T_tr; df["E"] = E_tr
    cph = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
    cph.fit(df, duration_col="T", event_col="E")
    return [cph.predict_log_partial_hazard(pd.DataFrame(b, columns=cols)).values for b in B]
