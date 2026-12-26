"""v4 local 15-fold evaluation.

v4 = prior-therapy detail + clinical domain interactions on top of the v2 85 shift-safe features,
     v3 recipe (0.5 gaussianized v2-anchor + 0.5 gaussianized C2 dropout+WSQA),
     blended with three extra survival views trained on the same features:
        0.55 * G(v3 recipe on prior+domain)
      + 0.15 * G(ExtraTrees on martingale residual)
      + 0.15 * G(RMST pseudo-observation regression)
      + 0.15 * G(discrete-time interval hazard)
Local only. Does not push to Kaggle or submit.
"""
import sys, json, time, os
from pathlib import Path
ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from ablate import (load_all, evaluate, run_v3_recipe, deployed, prune_columns, assemble, fmt, CACHE)
from models_extra import fit_extra, fit_rmst, fit_interval_hazard
from eval_harness import to_gauss, to_rank, harrell_c_index

W_HY, W_EX = 0.55, 0.15
EXTRAS = ["extratrees_mart", "rmst_pseudo", "interval_hazard"]
T0 = time.time()


def pooled(D, folds):
    n = len(D["T"]); oof = np.zeros(n); cnt = np.zeros(n)
    for f, (_, va) in enumerate(D["splits"]):
        oof[va] += to_gauss(folds[f]); cnt[va] += 1
    return oof / cnt


def v1_oof(D):
    """Recompute the v1 baseline ensemble OOF on the same 15 folds (eval_v1_15fold.py recipe)."""
    path = f"{CACHE}/v1_oof_folds.npz"
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return list(z["c"]), list(z["s"])
    import xgboost as xgb, lightgbm as lgb
    from catboost import CatBoostRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from eval_harness import make_shifted_raw_data
    src = open(f"{ROOT}/eval_v1_15fold.py").read()
    ns = {"pd": pd, "np": np}
    # take only the feature builder definitions, not the top-level training run
    start = src.index("def make_martingale_target")
    end = src.index("t0 = time.time()")
    exec(compile(src[start:end], "eval_v1_defs", "exec"), ns)
    build_v1_features = ns["build_v1_features"]
    make_martingale_target = ns["make_martingale_target"]
    tr, aux = D["tr"], D["aux"]
    trs, auxs = make_shifted_raw_data(tr, aux, seed=999)
    df_clean = build_v1_features(tr, aux)
    df_shift = build_v1_features(trs, auxs)
    target_cols = {"USUBJID", "PROGRESS", "PROGRESSDAY"}
    feature_cols = []
    for c in df_clean.columns:
        if c in target_cols or c not in df_shift.columns:
            continue
        s = df_clean[c].dropna()
        if s.nunique() <= 1:
            continue
        vc = s.value_counts()
        if len(s) - vc.iloc[0] < 10:
            continue
        feature_cols.append(c)
    Xc, Xs = df_clean[feature_cols].copy(), df_shift[feature_cols].copy()
    T, E = D["T"], D["E"]
    y_cox = np.where(E == 1, T, -T)
    y_lower = T.copy()
    y_upper = np.where(E == 1, T, np.inf)
    models = ["xgb_cox", "xgb_aft", "catboost_cox", "lgb_mart", "ridge_mart"]
    pc = {m: [] for m in models}; ps = {m: [] for m in models}
    for f, (tri, vai) in enumerate(D["splits"]):
        X_tr, X_va, X_vs = Xc.iloc[tri], Xc.iloc[vai], Xs.iloc[vai]
        dtr = xgb.DMatrix(X_tr, label=y_cox[tri])
        bst = xgb.train({"objective": "survival:cox", "eval_metric": "cox-nloglik", "learning_rate": 0.02,
                         "max_depth": 2, "min_child_weight": 15, "subsample": 0.75, "colsample_bytree": 0.4,
                         "reg_alpha": 2.0, "reg_lambda": 10.0, "seed": 42 + f, "nthread": 4},
                        dtr, num_boost_round=250, verbose_eval=False)
        pc["xgb_cox"].append(bst.predict(xgb.DMatrix(X_va))); ps["xgb_cox"].append(bst.predict(xgb.DMatrix(X_vs)))
        dtr_a = xgb.DMatrix(X_tr)
        dtr_a.set_float_info("label_lower_bound", y_lower[tri]); dtr_a.set_float_info("label_upper_bound", y_upper[tri])
        bst_a = xgb.train({"objective": "survival:aft", "eval_metric": "aft-nloglik", "aft_loss_distribution": "normal",
                           "aft_loss_distribution_scale": 1.2, "learning_rate": 0.02, "max_depth": 2, "min_child_weight": 15,
                           "subsample": 0.75, "colsample_bytree": 0.4, "reg_alpha": 2.0, "reg_lambda": 10.0,
                           "seed": 142 + f, "nthread": 4}, dtr_a, num_boost_round=250, verbose_eval=False)
        pc["xgb_aft"].append(-bst_a.predict(xgb.DMatrix(X_va))); ps["xgb_aft"].append(-bst_a.predict(xgb.DMatrix(X_vs)))
        cb = CatBoostRegressor(loss_function="Cox", iterations=350, learning_rate=0.025, depth=3, l2_leaf_reg=15.0,
                               subsample=0.75, rsm=0.35, random_seed=42 + f, thread_count=4, verbose=False)
        cb.fit(X_tr, y_cox[tri], verbose=False)
        pc["catboost_cox"].append(cb.predict(X_va)); ps["catboost_cox"].append(cb.predict(X_vs))
        y_tr_m = make_martingale_target(T[tri], E[tri])
        lgbm = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.02, num_leaves=7, max_depth=3, min_child_samples=30,
                                 subsample=0.75, subsample_freq=1, colsample_bytree=0.4, reg_alpha=2.0, reg_lambda=10.0,
                                 random_state=42 + f, n_jobs=4, verbose=-1)
        lgbm.fit(X_tr, y_tr_m)
        pc["lgb_mart"].append(lgbm.predict(X_va)); ps["lgb_mart"].append(lgbm.predict(X_vs))
        imp = SimpleImputer(strategy="median"); sc = StandardScaler()
        A = sc.fit_transform(imp.fit_transform(X_tr))
        reg = Ridge(alpha=500.0).fit(A, y_tr_m)
        pc["ridge_mart"].append(reg.predict(sc.transform(imp.transform(X_va))))
        ps["ridge_mart"].append(reg.predict(sc.transform(imp.transform(X_vs))))
    weights = {"xgb_cox": 0.25, "xgb_aft": 0.25, "catboost_cox": 0.25, "lgb_mart": 0.15, "ridge_mart": 0.10}
    ens_c = [sum(weights[m] * to_rank(pc[m][f]) for m in weights) for f in range(len(D["splits"]))]
    ens_s = [sum(weights[m] * to_rank(ps[m][f]) for m in weights) for f in range(len(D["splits"]))]
    np.savez(path, c=np.array(ens_c, dtype=object), s=np.array(ens_s, dtype=object))
    return ens_c, ens_s


def main():
    D = load_all()
    X = assemble(D["X2"], D["B"], ["prior", "domain"])
    Xs = assemble(D["X2s"], D["Bs"], ["prior", "domain"])
    (X, Xs), keep = prune_columns(X, Xs)
    print(f"v4 features: {X.shape[1]} (v2 core {D['X2'].shape[1]} + prior + domain, after prune)", flush=True)

    o_v3 = run_v3_recipe(D, D["X2"], D["X2s"], "v3_base")
    o_pd = run_v3_recipe(D, X, Xs, "blk_prior_domain")
    z = np.load(f"{CACHE}/models_pd.npz", allow_pickle=True)
    M = {k: list(z[k]) for k in z.files}

    def v4_side(side, base):
        out = []
        for f in range(len(D["splits"])):
            acc = W_HY * to_gauss(base[side][f])
            for nm in EXTRAS:
                acc = acc + W_EX * to_gauss(M[nm + "_" + side][f])
            out.append(acc)
        return out

    hy_c, hy_s = deployed(o_pd, "c"), deployed(o_pd, "s")
    v4_c, v4_s = v4_side("c", {"c": hy_c, "s": hy_s}), v4_side("s", {"c": hy_c, "s": hy_s})
    v3_c, v3_s = deployed(o_v3, "c"), deployed(o_v3, "s")
    v2_c, v2_s = o_v3["v2_c"], o_v3["v2_s"]
    v1_c, v1_s = v1_oof(D)

    versions = {
        "v1": (v1_c, v1_s),
        "v2": (v2_c, v2_s),
        "v3": (v3_c, v3_s),
        "v4_features_only_prior_domain": (hy_c, hy_s),
        "v4": (v4_c, v4_s),
    }
    results = {"recipe": {
        "features": "v2 85 shift-safe core + prior-therapy block + clinical domain interactions (147 cols after dropping constants/duplicates)",
        "base": "v3 recipe: 0.5*G(v2 7-model anchor) + 0.5*G(C2 feature-dropout + within-study quantile alignment)",
        "blend": {"v3_recipe_prior_domain": W_HY, "extratrees_martingale": W_EX, "rmst_pseudo": W_EX, "interval_hazard": W_EX},
        "excluded": ["longitudinal trajectory block (hurt all three metrics)", "sparse registry codes (hurt)", "ETHNIC (neutral)",
                     "horizon classifiers and elastic-net Cox (no extra gain beyond the three kept views; Cox also needs lifelines)"],
    }}
    oofs = {}
    base3 = None
    for name, (pc, ps) in versions.items():
        r, oof = evaluate(D, pc, ps)
        results[name] = r
        oofs[name] = oof
    base3 = results["v3"]
    print("\n=== 15-fold comparison ===")
    for name in versions:
        print(fmt(name, results[name], base3))
        r = results[name]
        r["delta_vs_v3"] = {k: r[k] - base3[k] for k in ["CV_all_mean", "CV_rct_mean", "CV_shift_mean", "CV_strict_trial_mean"]}

    corr = {}
    for a, b in [("v4", "v3"), ("v4", "v1"), ("v4", "v2"), ("v3", "v1"), ("v3", "v2")]:
        corr[f"{a}_vs_{b}"] = {
            "spearman": float(spearmanr(oofs[a], oofs[b]).correlation),
            "pearson": float(pearsonr(oofs[a], oofs[b])[0]),
            "spearman_rct_proxy": float(spearmanr(oofs[a][D["rct"]], oofs[b][D["rct"]]).correlation),
        }
    results["oof_correlation"] = corr
    results["sign_check"] = {k: float(harrell_c_index(D["T"], oofs[k], D["E"])) for k in oofs}
    results["runtime_sec"] = time.time() - T0
    np.savez(f"{ROOT}/v4_work/v4_oof.npz", **oofs)
    with open(f"{ROOT}/results/results_v4.json", "w") as fp:
        json.dump(results, fp, indent=2)
    print(json.dumps(corr, indent=2))
    print("sign check pooled OOF", results["sign_check"])
    print(f"saved results_v4.json in {results['runtime_sec']:.0f}s")


if __name__ == "__main__":
    main()
