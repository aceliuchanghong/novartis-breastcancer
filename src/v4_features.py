"""v4 candidate feature blocks, built on top of v2's 85 shift-safe core features.

Blocks (each can be switched on independently for ablations):
  prior   : prior-therapy detail the public 0.72-0.73 recipes use and v3 dropped
            (PTMEDNAM drug classes, endocrine vs chemo, settings, ongoing, recency decay,
             endocrine resistance, second line, radiation site/setting, surgery residual unknown)
  domain  : clinical interactions (liver mets products, visceral count, PR-negative, high grade,
            young, early relapse, recurrent x time since diagnosis, fulvestrant x prior)
  traj    : longitudinal trajectory (per-30-day slopes, min/max, late>=56 readings, late-baseline),
            strict baseline windows (no late-visit fallback), ECG QT interval / RR / QTcF clip,
            shock index, pulse pressure, weight loss >=3%, ECOG>=1 flags
  sparse  : the 263 sparse registry code flags (MH/CM/SAE/CTC SOC+HLG) -- expected shift-fragile
  eth     : ETHNIC one-hots
"""
import numpy as np
import pandas as pd

ID = "USUBJID"
YEAR = 365.25
SPARSE = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _traj(df, day_col, val_col, prefix):
    d = df[[ID, day_col, val_col]].copy()
    d[val_col] = _num(d[val_col])
    d[day_col] = _num(d[day_col])
    d = d.dropna().sort_values([ID, day_col])
    if d.empty:
        return pd.DataFrame(columns=[ID])
    x, y = d[day_col].astype(float), d[val_col].astype(float)
    g = d.groupby(ID)
    out = g[val_col].agg(["first", "min", "max"])
    n = g.size().astype(float)
    sx = x.groupby(d[ID]).sum(); sy = y.groupby(d[ID]).sum()
    sxx = (x * x).groupby(d[ID]).sum(); sxy = (x * y).groupby(d[ID]).sum()
    spread = n * sxx - sx ** 2
    out["slope"] = ((n * sxy - sx * sy) / spread.where(spread > 1e-9)) * 30.0
    # strict baseline: reading closest to day 0 within [-inf, 14], preferring pre-day-0 readings; NO late fallback
    dist = d[day_col].abs() + 1000.0 * (d[day_col] > 0)
    near = d.assign(_d=dist)[d[day_col] <= 14].sort_values([ID, "_d"], kind="stable")
    out["base_strict"] = near.groupby(ID)[val_col].first()
    out["late"] = d[d[day_col] >= 56].groupby(ID)[val_col].last()
    out["dlate"] = out["late"] - out["base_strict"]
    out["n_days"] = g[day_col].nunique().astype(float)
    out = out.add_prefix(prefix + "_").reset_index()
    return out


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


def traj_block(main_df, aux):
    ids = main_df[ID].values
    F = pd.DataFrame({ID: ids})
    ecog = aux["ECOG"]
    F = F.merge(_traj(ecog, "ECOGDAY", "ECOG", "t_ecog"), on=ID, how="left")
    vs = aux["VS"].copy()
    h = vs.groupby(ID)["HEIGHT"].transform("median") / 100.0
    vs["BMI"] = _num(vs["WEIGHT"]) / np.where(h > 0.5, h ** 2, np.nan)
    vs["PP"] = _num(vs["SYSBP"]) - _num(vs["DIABP"])
    vs["SHOCK"] = _num(vs["HRTRATE"]) / _num(vs["SYSBP"]).replace(0, np.nan)
    for col, p in [("WEIGHT", "t_wt"), ("BMI", "t_bmi"), ("SYSBP", "t_sbp"), ("DIABP", "t_dbp"), ("HRTRATE", "t_hr"), ("PP", "t_pp"), ("SHOCK", "t_shock")]:
        F = F.merge(_traj(vs, "VSTESTDAY", col, p), on=ID, how="left")
    ecg = aux["ECG"].copy()
    ecg["QTCF_CLIP"] = _num(ecg["QTCFTIME"]).clip(300, 650)
    for col, p in [("QTCF_CLIP", "t_qtcf"), ("QTINTERV", "t_qt"), ("RRINTERV", "t_rr"), ("EGHEARTRAT", "t_eghr")]:
        if col in ecg.columns:
            F = F.merge(_traj(ecg, "ECGDAY", col, p), on=ID, how="left")
    qs1 = aux["QS1"].copy()
    qs2 = aux["QS2"].copy()
    for col, p, src in [("SCORE1", "t_qs1", qs1), ("SCORE2", "t_qs2", qs1), ("SCORE3", "t_qs3", qs1), ("SCORE4", "t_qs4", qs2), ("SCORE5", "t_qs5", qs2)]:
        day = "QSDAY"
        F = F.merge(_traj(src, day, col, p), on=ID, how="left")
    # derived
    if "t_wt_late" in F and "t_wt_base_strict" in F:
        F["t_wpct_late"] = 100 * (F["t_wt_late"] - F["t_wt_base_strict"]) / F["t_wt_base_strict"].where(F["t_wt_base_strict"] > 20)
        F["t_wloss_ge3"] = (F["t_wpct_late"] <= -3).astype(float).where(F["t_wpct_late"].notna())
    if "t_ecog_max" in F:
        F["t_ecog_ge1"] = (F["t_ecog_max"] >= 1).astype(float).where(F["t_ecog_max"].notna())
        F["t_ecog_ge2"] = (F["t_ecog_max"] >= 2).astype(float).where(F["t_ecog_max"].notna())
    if "t_qtcf_max" in F:
        F["t_qtcf_ge450"] = (F["t_qtcf_max"] >= 450).astype(float).where(F["t_qtcf_max"].notna())
    # drop raw first/min duplicates? keep all; tree models handle redundancy
    return F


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


def sparse_block(main_df):
    cols = [c for c in main_df.columns if c.startswith(SPARSE)]
    S = main_df[cols].apply(_num).fillna(0.0).reset_index(drop=True)
    return S


def eth_block(main_df):
    e = _num(main_df["ETHNIC"]) if "ETHNIC" in main_df else pd.Series(np.nan, index=main_df.index)
    return pd.DataFrame({f"eth_{k}": (e == k).astype(float).values for k in (1, 2, 3, 97, 98)})


def build_blocks(main_df, aux, X2):
    prior = prior_block(main_df, aux)
    blocks = {
        "prior": prior.drop(columns=[ID]).reset_index(drop=True),
        "traj": traj_block(main_df, aux).drop(columns=[ID]).reset_index(drop=True),
        "sparse": sparse_block(main_df),
        "eth": eth_block(main_df),
    }
    blocks["domain"] = domain_block(main_df, aux, X2.reset_index(drop=True), prior)
    for k in blocks:
        blocks[k] = blocks[k].apply(pd.to_numeric, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        blocks[k].index = np.arange(len(main_df))
    return blocks


def assemble(X2, blocks, use):
    parts = [X2.reset_index(drop=True)] + [blocks[u] for u in use]
    X = pd.concat(parts, axis=1)
    X = X.loc[:, ~X.columns.duplicated()]
    return X
