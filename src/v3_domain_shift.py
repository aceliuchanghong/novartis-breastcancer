from pathlib import Path
import json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from eval_harness import (
    load_raw_data, get_rct_proxy_mask, get_15fold_splits,
    make_shifted_raw_data, to_rank, to_gauss, eval_predictions_15fold
)
from v2_clinical import build_v2_features, fit_predict_fold_v2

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

    with open(Path(__file__).resolve().parent.parent / "results" / "results_v3.json", "w") as fp:
        json.dump(results, fp, indent=2)


if __name__ == "__main__":
    run_v3()
