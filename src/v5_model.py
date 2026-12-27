"""v5 full 15-fold evaluation, paradigm breakdown, paired bootstrap vs v4, and JSON report.

Saves results/results_v5.json for direct comparison against results_v1..v4.json.
Uses the exact same 5x3=15 stratified folds and metrics from src/eval_harness.py.
Pure offline CPU, zero lifelines dependency.
"""
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from eval_harness import (
    load_raw_data,
    make_shifted_raw_data,
    get_rct_proxy_mask,
    get_15fold_splits,
    harrell_c_index,
    to_gauss,
    eval_predictions_15fold,
)
from v5_features import build_v5_views
from v5_models import V5_WEIGHTS, V5_PARADIGMS, fit_predict_v5_fold, blend_v5_predictions


def strict_trial_mask(train_df, aux):
    """Stricter RCT-like trial proxy cohort (ECOG<=1, META=1, no brain/recent prior PD, etc.)."""
    ecog_df = aux["ECOG"]
    ecog_base = (
        ecog_df[ecog_df["ECOGDAY"] <= 0]
        .sort_values("ECOGDAY")
        .groupby("USUBJID")["ECOG"]
        .last()
    )
    ids = train_df["USUBJID"]
    meta = pd.to_numeric(train_df["META"], errors="coerce").fillna(0)
    ecog_b = ids.map(ecog_base)
    has_vs_b = ids.map(aux["VS"][aux["VS"]["VSTESTDAY"] <= 0].groupby("USUBJID").size()).fillna(0) > 0
    has_vs_f = ids.map(aux["VS"][aux["VS"]["VSTESTDAY"] >= 28].groupby("USUBJID").size()).fillna(0) > 0
    has_ecg = ids.map(aux["ECG"].groupby("USUBJID").size()).fillna(0) > 0
    has_qs1 = ids.map(aux["QS1"].groupby("USUBJID").size()).fillna(0) > 0
    has_ecog_f = ids.map(ecog_df[ecog_df["ECOGDAY"] >= 28].groupby("USUBJID").size()).fillna(0) > 0
    brain = pd.to_numeric(train_df["METALOC3"], errors="coerce").fillna(0)
    return (
        ecog_b.isin([0, 1])
        & (meta == 1)
        & (brain == 0)
        & has_vs_b
        & has_vs_f
        & has_ecg
        & has_qs1
        & has_ecog_f
    ).values


def _eval_mask_15fold(T, E, mask, splits, preds_list):
    scores = []
    for f, (_, va_idx) in enumerate(splits):
        m = mask[va_idx]
        scores.append(harrell_c_index(T[va_idx][m], preds_list[f][m], E[va_idx][m]))
    return float(np.mean(scores)), float(np.std(scores))


def paired_bootstrap_c(T, E, p_new, p_old, n_boot=2000, mask=None, seed=42):
    rng = np.random.default_rng(seed)
    if mask is not None:
        T, E, p_new, p_old = T[mask], E[mask], p_new[mask], p_old[mask]
    n = len(T)
    c_new = harrell_c_index(T, p_new, E)
    c_old = harrell_c_index(T, p_old, E)
    delta = c_new - c_old
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = harrell_c_index(T[idx], p_new[idx], E[idx]) - harrell_c_index(T[idx], p_old[idx], E[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    rho = float(spearmanr(p_new, p_old).correlation)
    return {
        "c_new": float(c_new),
        "c_old": float(c_old),
        "delta": float(delta),
        "boot_mean": float(diffs.mean()),
        "boot_sd": float(diffs.std()),
        "ci95": [float(lo), float(hi)],
        "p_better": float(np.mean(diffs > 0)),
        "spearman": rho,
    }


def _load_prev_json(path):
    if not path.is_file():
        return None
    with open(path) as fp:
        return json.load(fp)


def run_v5():
    t0 = time.time()
    train_raw, aux_raw = load_raw_data()
    train_shift, aux_shift = make_shifted_raw_data(train_raw, aux_raw, seed=999)

    T = train_raw["PROGRESSDAY"].values.astype(float)
    E = train_raw["PROGRESS"].values.astype(int)
    rct_mask = get_rct_proxy_mask(train_raw, aux_raw)
    strict_mask = strict_trial_mask(train_raw, aux_raw)
    splits = get_15fold_splits(train_raw)
    nf = len(splits)

    views_c = build_v5_views(train_raw, aux_raw)
    views_s = build_v5_views(train_shift, aux_shift)

    # Sanity check: empty auxiliary table handling
    empty_aux = {k: v.iloc[0:0].copy() for k, v in aux_raw.items()}
    views_empty = build_v5_views(train_raw.iloc[:5].copy(), empty_aux)
    assert list(views_empty["compact"].columns) == list(views_c["compact"].columns), "compact cols mismatch on empty aux"
    assert list(views_empty["ultra"].columns) == list(views_c["ultra"].columns), "ultra cols mismatch on empty aux"

    print(
        f"v5 views: full={views_c['full'].shape[1]}, "
        f"compact={views_c['compact'].shape[1]}, "
        f"ultra={views_c['ultra'].shape[1]} | folds={nf} "
        f"| n={len(T)} (events={E.sum()}, rct_proxy={rct_mask.sum()}, strict_trial={strict_mask.sum()})",
        flush=True,
    )

    model_names = list(V5_WEIGHTS.keys())
    pc = {m: [] for m in model_names}
    ps = {m: [] for m in model_names}
    ens_c, ens_s = [], []

    for f, (tr_idx, va_idx) in enumerate(splits):
        tf = time.time()
        v_tr = {k: views_c[k].iloc[tr_idx] for k in ("compact", "ultra")}
        v_va_c = {k: views_c[k].iloc[va_idx] for k in ("compact", "ultra")}
        v_va_s = {k: views_s[k].iloc[va_idx] for k in ("compact", "ultra")}

        fp = fit_predict_v5_fold(v_tr, T[tr_idx], E[tr_idx], [v_va_c, v_va_s], seed=42 + f)
        for m in model_names:
            pc[m].append(np.asarray(fp[m][0], dtype=float))
            ps[m].append(np.asarray(fp[m][1], dtype=float))

        ens_c.append(blend_v5_predictions(fp, idx=0))
        ens_s.append(blend_v5_predictions(fp, idx=1))
        print(f"  fold {f+1:2d}/{nf} done in {time.time()-tf:.1f}s (elapsed {time.time()-t0:.0f}s)", flush=True)

    # Pooled OOF predictions
    oof_v5 = np.zeros(len(T))
    oof_v5_s = np.zeros(len(T))
    cnt = np.zeros(len(T))
    for f, (_, va_idx) in enumerate(splits):
        oof_v5[va_idx] += to_gauss(ens_c[f])
        oof_v5_s[va_idx] += to_gauss(ens_s[f])
        cnt[va_idx] += 1.0
    oof_v5 /= cnt
    oof_v5_s /= cnt

    def summarize(preds_c, preds_s):
        ev = eval_predictions_15fold(T, E, rct_mask, splits, preds_c, preds_s)
        st_m, st_sd = _eval_mask_15fold(T, E, strict_mask, splits, preds_c)
        o = np.zeros(len(T))
        c = np.zeros(len(T))
        for f, (_, va_idx) in enumerate(splits):
            o[va_idx] += to_gauss(preds_c[f])
            c[va_idx] += 1.0
        o /= c
        ev["CV_strict_mean"] = st_m
        ev["CV_strict_std"] = st_sd
        ev["pooled_oof"] = harrell_c_index(T, o, E)
        ev["pooled_oof_rct"] = harrell_c_index(T[rct_mask], o[rct_mask], E[rct_mask])
        return ev, o

    v5_summary, _ = summarize(ens_c, ens_s)

    model_results = {}
    for m in model_names:
        model_results[m], _ = summarize(pc[m], ps[m])

    paradigm_results = {}
    for pname, mlist in V5_PARADIGMS.items():
        w_sub = {m: 1.0 / len(mlist) for m in mlist}
        p_c = [sum(w * to_gauss(pc[m][f]) for m, w in w_sub.items()) for f in range(nf)]
        p_s = [sum(w * to_gauss(ps[m][f]) for m, w in w_sub.items()) for f in range(nf)]
        paradigm_results[pname], _ = summarize(p_c, p_s)

    # Save v5 fold cache for OOD/report reuse
    cache_dir = REPO / ".cache"
    cache_dir.mkdir(exist_ok=True)
    np.savez(
        cache_dir / "v5_final_oof.npz",
        v5_c=np.array(ens_c, dtype=object),
        v5_s=np.array(ens_s, dtype=object),
        oof_v5=oof_v5,
        oof_v5_s=oof_v5_s,
    )

    # Paired bootstrap vs v4 (if cached)
    bootstrap_vs_v4 = {}
    v4_fold_wins = None
    v4_cache = cache_dir / "v4_breakdown.npz"
    if v4_cache.is_file():
        z4 = np.load(v4_cache, allow_pickle=True)
        v4_c = list(z4["v4_c"])
        v4_s = list(z4["v4_s"])
        oof_v4 = np.zeros(len(T))
        oof_v4_s = np.zeros(len(T))
        for f, (_, va_idx) in enumerate(splits):
            oof_v4[va_idx] += to_gauss(v4_c[f])
            oof_v4_s[va_idx] += to_gauss(v4_s[f])
        oof_v4 /= cnt
        oof_v4_s /= cnt

        wins = 0
        for f, (_, va_idx) in enumerate(splits):
            c5 = harrell_c_index(T[va_idx], ens_c[f], E[va_idx])
            c4 = harrell_c_index(T[va_idx], v4_c[f], E[va_idx])
            if c5 > c4:
                wins += 1
        v4_fold_wins = f"{wins}/{nf}"

        print("\n=== PAIRED BOOTSTRAP (2,000x): v5 vs v4 ===", flush=True)
        for tag, on, oo, msk in [
            ("all", oof_v5, oof_v4, None),
            ("rct_proxy", oof_v5, oof_v4, rct_mask),
            ("shifted_stress", oof_v5_s, oof_v4_s, None),
            ("strict_trial", oof_v5, oof_v4, strict_mask),
        ]:
            bs = paired_bootstrap_c(T, E, on, oo, n_boot=2000, mask=msk)
            bootstrap_vs_v4[tag] = bs
            print(
                f"  {tag:16s} | delta={bs['delta']:+.4f} | 95%CI=[{bs['ci95'][0]:+.4f}, {bs['ci95'][1]:+.4f}] "
                f"| P(v5>v4)={bs['p_better']:.4f} | rho={bs['spearman']:.3f}",
                flush=True,
            )

    print("\n=== V5 FINAL 15-FOLD SUMMARY ===", flush=True)
    print(
        f"  v5 (13 models, 6 paradigms) | "
        f"CV_all={v5_summary['CV_all_mean']:.4f}+-{v5_summary['CV_all_std']:.4f} | "
        f"CV_rct={v5_summary['CV_rct_mean']:.4f}+-{v5_summary['CV_rct_std']:.4f} | "
        f"CV_shift={v5_summary['CV_shift_mean']:.4f}+-{v5_summary['CV_shift_std']:.4f} | "
        f"CV_strict={v5_summary['CV_strict_mean']:.4f}+-{v5_summary['CV_strict_std']:.4f} | "
        f"pool={v5_summary['pooled_oof']:.4f} | wins_vs_v4={v4_fold_wins}",
        flush=True,
    )

    print("\n=== PARADIGM BREAKDOWN ===", flush=True)
    for pn, r in paradigm_results.items():
        print(
            f"  {pn:16s} | all={r['CV_all_mean']:.4f} | rct={r['CV_rct_mean']:.4f} "
            f"| shift={r['CV_shift_mean']:.4f} | strict={r['CV_strict_mean']:.4f} | pool={r['pooled_oof']:.4f}",
            flush=True,
        )

    print("\n=== INDIVIDUAL MODEL BREAKDOWN ===", flush=True)
    for m, r in model_results.items():
        print(
            f"  {m:24s} w={V5_WEIGHTS[m]:.2f} | all={r['CV_all_mean']:.4f} | rct={r['CV_rct_mean']:.4f} "
            f"| shift={r['CV_shift_mean']:.4f} | strict={r['CV_strict_mean']:.4f} | pool={r['pooled_oof']:.4f}",
            flush=True,
        )

    out_json = {
        "v5": v5_summary,
        "fold_wins_vs_v4": v4_fold_wins,
        "weights": V5_WEIGHTS,
        "paradigms": V5_PARADIGMS,
        "paradigm_results": paradigm_results,
        "model_results": model_results,
        "bootstrap_vs_v4": bootstrap_vs_v4,
        "feature_counts": {k: int(v.shape[1]) for k, v in views_c.items()},
        "runtime_sec": round(time.time() - t0, 1),
    }

    res_path = REPO / "results" / "results_v5.json"
    res_path.parent.mkdir(exist_ok=True)
    with open(res_path, "w") as fp:
        json.dump(out_json, fp, indent=2)
    print(f"\nSaved {res_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    run_v5()
