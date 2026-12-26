from pathlib import Path
"""Controlled 15-fold ablations on the exact eval_harness protocol."""
import sys, json, time, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from eval_harness import (load_raw_data, get_rct_proxy_mask, get_15fold_splits, make_shifted_raw_data,
                         to_rank, to_gauss, eval_predictions_15fold, harrell_c_index)
from v2_clinical import build_v2_features, fit_predict_fold_v2
from v3_domain_shift import apply_feature_dropout, within_study_quantile_align, identify_continuous_cols, blend_fold_preds
from v4_features import build_blocks, assemble

CACHE = str(Path(__file__).resolve().parent.parent / ".cache")
os.makedirs(CACHE, exist_ok=True)


def strict_trial_mask(train, aux):
    """Diagnostic: registry patients that look like the public test STUDYTYPE=1 rows:
    on THERAPY2 (letrozole/anastrozole), ECOG baseline <= 1, metastatic, has ECG and QS."""
    ecog = aux["ECOG"]
    eb = ecog[ecog["ECOGDAY"] <= 14].sort_values("ECOGDAY").groupby("USUBJID")["ECOG"].last()
    ids = train["USUBJID"]
    m = ((train["THERAPY2"] == 1) & ids.map(eb).isin([0, 1]) & (train["META"] == 1)
         & (ids.map(aux["ECG"].groupby("USUBJID").size()).fillna(0) > 0)
         & (ids.map(aux["QS1"].groupby("USUBJID").size()).fillna(0) > 0))
    return m.values


def load_all():
    tr, aux = load_raw_data()
    trs, auxs = make_shifted_raw_data(tr, aux, seed=999)
    X2, X2reg = build_v2_features(tr, aux)
    X2s, X2sreg = build_v2_features(trs, auxs)
    B = build_blocks(tr, aux, X2)
    Bs = build_blocks(trs, auxs, X2s)
    T = tr["PROGRESSDAY"].values.astype(float)
    E = tr["PROGRESS"].values.astype(int)
    return dict(tr=tr, aux=aux, X2=X2, X2s=X2s, X2reg=X2reg, X2sreg=X2sreg, B=B, Bs=Bs, T=T, E=E,
                rct=get_rct_proxy_mask(tr, aux), strict=strict_trial_mask(tr, aux), splits=get_15fold_splits(tr))


def evaluate(D, pc, ps, extra_mask=None):
    res = eval_predictions_15fold(D["T"], D["E"], D["rct"], D["splits"], pc, ps)
    cs = []
    for f, (_, va) in enumerate(D["splits"]):
        m = D["strict"][va]
        if m.sum() > 5:
            cs.append(harrell_c_index(D["T"][va][m], pc[f][m], D["E"][va][m]))
    res["CV_strict_trial_mean"] = float(np.mean(cs)); res["CV_strict_trial_std"] = float(np.std(cs))
    # pooled OOF (average over repeats)
    n = len(D["T"]); oof = np.zeros(n); cnt = np.zeros(n)
    for f, (_, va) in enumerate(D["splits"]):
        oof[va] += to_gauss(pc[f]); cnt[va] += 1
    oof /= cnt
    res["pooled_oof"] = harrell_c_index(D["T"], oof, D["E"])
    res["pooled_oof_rct"] = harrell_c_index(D["T"][D["rct"]], oof[D["rct"]], D["E"][D["rct"]])
    res["pooled_oof_strict"] = harrell_c_index(D["T"][D["strict"]], oof[D["strict"]], D["E"][D["strict"]])
    return res, oof


def run_v3_recipe(D, X, Xs, tag, wsqa_c2=True, dropout=True, cont_override=None, folds=None):
    """Returns per-fold predictions for v2_anchor and mech_C2 (clean & shifted), cached by tag."""
    path = f"{CACHE}/{tag}.npz"
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return {k: list(z[k]) for k in z.files}
    cont = identify_continuous_cols(X) if cont_override is None else cont_override
    out = {k: [] for k in ["v2_c", "v2_s", "c2_c", "c2_s"]}
    splits = D["splits"] if folds is None else D["splits"][:folds]
    t0 = time.time()
    for f, (tri, vai) in enumerate(splits):
        Xtr, Ttr, Etr = X.iloc[tri], D["T"][tri], D["E"][tri]
        fp = fit_predict_fold_v2(Xtr, Ttr, Etr, [X.iloc[vai], Xs.iloc[vai]], seed=42 + f)
        out["v2_c"].append(blend_fold_preds(fp, 0)); out["v2_s"].append(blend_fold_preds(fp, 1))
        va_c, va_s = X.iloc[vai], Xs.iloc[vai]
        if wsqa_c2:
            va_c = within_study_quantile_align(Xtr, va_c, cont)
            va_s = within_study_quantile_align(Xtr, va_s, cont)
        if dropout:
            Xa, Ta, Ea, Wa = apply_feature_dropout(Xtr, Ttr, Etr, seed=2000 + f)
        else:
            Xa, Ta, Ea, Wa = Xtr, Ttr, Etr, None
        fp2 = fit_predict_fold_v2(Xa, Ta, Ea, [va_c, va_s], seed=42 + f, sample_weight=Wa)
        out["c2_c"].append(blend_fold_preds(fp2, 0)); out["c2_s"].append(blend_fold_preds(fp2, 1))
    np.savez(path, **{k: np.array(v, dtype=object) for k, v in out.items()})
    print(f"  [{tag}] fitted in {time.time()-t0:.0f}s", flush=True)
    return out


def deployed(o, side):
    """v3 deployed hybrid: 0.5 G(v2) + 0.5 G(C2) per fold. side 'c' or 's'."""
    return [0.5 * to_gauss(a) + 0.5 * to_gauss(b) for a, b in zip(o[f"v2_{side}"], o[f"c2_{side}"])]


def fmt(name, r, base=None):
    s = (f"{name:34s} | all={r['CV_all_mean']:.4f} | rct={r['CV_rct_mean']:.4f} | shift={r['CV_shift_mean']:.4f}"
         f" | strict={r['CV_strict_trial_mean']:.4f}")
    if base:
        s += (f" || d_all={r['CV_all_mean']-base['CV_all_mean']:+.4f} d_rct={r['CV_rct_mean']-base['CV_rct_mean']:+.4f}"
              f" d_shift={r['CV_shift_mean']-base['CV_shift_mean']:+.4f} d_strict={r['CV_strict_trial_mean']-base['CV_strict_trial_mean']:+.4f}")
    return s


def prune_columns(X, Xs, Xtest=None, min_count=10):
    """Drop columns that are (near) constant on train or exact duplicates of an earlier column.
    lifelines Cox fails on constant/collinear columns. Same column set applied to shifted/test frames."""
    keep = []
    seen = []
    for c in X.columns:
        s = X[c]
        if s.nunique(dropna=True) <= 1:
            continue
        vc = s.fillna(-1e18).value_counts()
        if len(s) - vc.iloc[0] < min_count and s.nunique(dropna=True) <= 2:
            continue
        key = s.fillna(-1e18).values
        if any(np.array_equal(key, k) for k in seen):
            continue
        keep.append(c); seen.append(key)
    outs = [X[keep], Xs[keep]]
    if Xtest is not None:
        outs.append(Xtest.reindex(columns=keep))
    return outs, keep
