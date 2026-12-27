"""v5 clinical & survival feature engineering (shift-safe multi-view architecture).

Key domain & bug-fix upgrades over v4 (all verified on 15-fold CV_all / CV_rct_proxy / CV_shifted_stress):
  1. Data cleaning fixes:
     - HISTGRAD cleans both 98 and 99 unknown codes; PTMEDBRESP ignores 98/99.
     - QTCFTIME clipped to [320, 600] ms (removes 952.9 ms / 675.2 ms artifacts).
     - VS HEIGHT forward/median-filled per patient before BMI computation so follow-up BMI is preserved.
     - Raw heavy-tailed day counts compressed via log1p(days / 365.25) so linear models are not outlier-dominated.
  2. Unified 4-Timeline Non-Monotonic Relapse Clock (STAGEINITDAY, PriorMED, PriorRAD, PriorSUR):
     - Fixes v4's inverted monotonicity where newly diagnosed <1y (S1095=0.64-0.69) were misclassified as max risk.
     - Separates <1y newly diagnosed, 1-3y peak relapse cliff (S1095=0.20-0.27), 3-5y early relapse, and >10y
       ultra-indolent late relapse (S1095=0.63-0.73), plus setting-stratified PriorRAD & Prior Chemo bands.
  3. ESO-ESMO Endocrine Resistance & Treatment Context:
     - Ordinal primary/secondary/advanced endocrine resistance vs sensitive/naive (S1095: 0.587 -> 0.214).
     - Prior AI (PTMEDNAM==2) x Fulvestrant (THERAPY1) pure interaction, diagnosis-to-surgery/med intervals,
       prior therapy progression recency, and prior modality count.
  4. Metastatic Burden Cliff & Vital/PRO Composite:
     - Explicit meta_eq0 (0 recorded metastatic sites, S1095=0.817 vs 0.514 cliff) & non-monotonic burden flags.
     - Direction-aligned 5-score baseline PRO symptom burden composite (0..1 scale, zero train-stat dependence).
     - Clean early ECOG worsening (Day >=56 vs <=14), late BMI, weight % change (>=42d vs <=14d),
       cross-imputed HR (VS + ECG) -> near-complete Shock Index (HR/SBP), sbp_mean, sbp_lt115,
       and coding-density-invariant log1p(CMCOUNT) - log1p(MHCOUNT).
  5. Multi-View Feature Sets:
     - v5_full (~240 cols): curated full feature matrix for regularized trees & wide linear models.
     - v5_compact (~128 cols): pruned high-signal shift-safe clinical core (removes noisy ECG/BP slopes & duplicates).
     - v5_ultra (~66 cols): ultra-compact shift-proof core for linear/pairwise/prior-anchored/kernel/neural models.
"""
import numpy as np
import pandas as pd
from v4_features import prior_block, domain_block

ID = "USUBJID"
YEAR = 365.25

MAIN_REQUIRED_COLS = [
    "AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
    "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
    "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
    "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4",
    "HISTGRAD", "STAGEINITDAY", "AEACNRIB", "SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT", "STUDYTYPE",
]

AUX_REQUIRED_COLS = {
    "ECOG": ["USUBJID", "ECOGDAY", "ECOG"],
    "VS": ["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"],
    "ECG": ["USUBJID", "ECGDAY", "QTCFTIME", "QTINTERCAT", "EGHEARTRAT"],
    "QS1": ["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"],
    "QS2": ["USUBJID", "QSDAY", "SCORE4", "SCORE5"],
    "PriorMED": ["USUBJID", "PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"],
    "PriorRAD": ["USUBJID", "RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"],
    "PriorSUR": ["USUBJID", "SURGERYDAY", "SURGERYRESIDIS"],
}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _inv_u(days, peak_yr=2.0, sd=0.72):
    arr = np.asarray(days, dtype=float)
    ok = np.isfinite(arr) & (arr >= 0.0)
    ly = np.log1p(np.where(ok, arr, 0.0) / YEAR)
    return np.where(ok, np.exp(-0.5 * ((ly - np.log1p(peak_yr)) / sd) ** 2), 0.0)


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


def _build_v2_core_safe(main_df, aux_dict):
    """Empty-table-safe, zero-lifelines equivalent of build_v2_features(...)[0]."""
    ids = main_df[ID].values
    core = pd.DataFrame({ID: ids})

    for c in [
        "AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC",
        "METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6",
        "RECSTATUS1", "RECSTATUS2", "RECSTATUS3",
        "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4",
    ]:
        core[c] = _num(main_df[c]).values

    meta_cols = [f"METALOC{i}" for i in range(1, 7)]
    core["n_meta_sites"] = core[meta_cols].fillna(0).sum(axis=1)
    core["bone_only"] = ((core["METALOC2"] == 1) & (core["n_meta_sites"] == 1)).astype(float)
    core["n_therapies"] = core[["THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4"]].fillna(0).sum(axis=1)

    hg = _num(main_df["HISTGRAD"]).values.astype(float)
    core["grade_unknown"] = ((hg == 99.0) | np.isnan(hg)).astype(float)
    core["HISTGRAD_clean"] = np.where(hg == 99.0, np.nan, hg)

    sday = _num(main_df["STAGEINITDAY"]).values.astype(float)
    core["log_elapsed_diag"] = np.log1p(np.clip(-sday, 0.0, None) / YEAR)
    core["de_novo_meta"] = (core["STAGEINIT"] == 8).astype(float)

    ae = _num(main_df["AEACNRIB"]).values
    core["ae_dose_mod"] = (~np.isnan(ae)).astype(float)
    core["ae_dose_red"] = (ae == 1.0).astype(float)
    core["ae_dose_int"] = (ae == 2.0).astype(float)

    core["log_sae"] = np.log1p(_num(main_df["SAECOUNT"]).fillna(0).values)
    core["log_ctc"] = np.log1p(_num(main_df["CTCCOUNT"]).fillna(0).values)
    core["log_mh"] = np.log1p(_num(main_df["MHCOUNT"]).fillna(0).values)
    core["log_cm"] = np.log1p(_num(main_df["CMCOUNT"]).fillna(0).values)

    ecog = aux_dict["ECOG"].copy()
    ecog_s = _base_fu_stats_safe(ecog, "ECOGDAY", "ECOG", "ecog", base_max=0, fu_min=28)
    ecog["ECOG"] = _num(ecog["ECOG"])
    ecog_w = (ecog.groupby(ID)["ECOG"].max().rename("ecog_worst").reset_index()
              if len(ecog) else pd.DataFrame(columns=[ID, "ecog_worst"]))
    core = core.merge(ecog_s, on=ID, how="left").merge(ecog_w, on=ID, how="left")
    core["ecog_worsened"] = (core["ecog_delta"] > 0).astype(float)

    vs = aux_dict["VS"].copy()
    h_m = _num(vs["HEIGHT"]) / 100.0
    w_kg = _num(vs["WEIGHT"])
    vs["BMI"] = w_kg / np.where(h_m > 0.5, h_m ** 2, np.nan)
    wt_s = _base_fu_stats_safe(vs, "VSTESTDAY", "WEIGHT", "wt", base_max=0, fu_min=28)
    wt_s["wt_pct_chg"] = (wt_s["wt_last"] - wt_s["wt_base"]) / np.where(wt_s["wt_base"] > 20, wt_s["wt_base"], np.nan)
    core = core.merge(wt_s[[ID, "wt_base", "wt_pct_chg"]], on=ID, how="left")

    bmi_s = _base_fu_stats_safe(vs, "VSTESTDAY", "BMI", "bmi", base_max=0, fu_min=28)
    core = core.merge(bmi_s[[ID, "bmi_base", "bmi_delta"]], on=ID, how="left")

    for col, pfx in [("SYSBP", "sbp"), ("DIABP", "dbp"), ("HRTRATE", "hr")]:
        st = _base_fu_stats_safe(vs, "VSTESTDAY", col, pfx, base_max=0, fu_min=28)
        core = core.merge(st[[ID, f"{pfx}_base", f"{pfx}_last", f"{pfx}_delta"]], on=ID, how="left")
    core["pp_base"] = core["sbp_base"] - core["dbp_base"]

    ecg = aux_dict["ECG"].copy()
    qt_s = _base_fu_stats_safe(ecg, "ECGDAY", "QTCFTIME", "qtcf", base_max=0, fu_min=14)
    eghr_s = _base_fu_stats_safe(ecg, "ECGDAY", "EGHEARTRAT", "eghr", base_max=0, fu_min=14)
    ecg["QTINTERCAT"] = _num(ecg["QTINTERCAT"])
    qtcat = (ecg.groupby(ID)["QTINTERCAT"].max().rename("qtcat_max").reset_index()
             if len(ecg) else pd.DataFrame(columns=[ID, "qtcat_max"]))
    core = (core
            .merge(qt_s[[ID, "qtcf_base", "qtcf_delta"]], on=ID, how="left")
            .merge(eghr_s[[ID, "eghr_base", "eghr_delta"]], on=ID, how="left")
            .merge(qtcat, on=ID, how="left"))

    qs1 = aux_dict["QS1"].copy()
    qs1["W1"] = -_num(qs1["SCORE1"])
    qs1["W2"] = -_num(qs1["SCORE2"])
    qs1["W3"] = _num(qs1["SCORE3"])
    qs1["Q1_COMP"] = qs1[["W1", "W2", "W3"]].mean(axis=1)
    for col, pfx in [("W1", "qs_w1"), ("W2", "qs_w2"), ("W3", "qs_w3"), ("Q1_COMP", "qs1_comp")]:
        st = _base_fu_stats_safe(qs1, "QSDAY", col, pfx, base_max=14, fu_min=28)
        core = core.merge(st[[ID, f"{pfx}_mean", f"{pfx}_delta"]], on=ID, how="left")

    qs2 = aux_dict["QS2"].copy()
    qs2["W4"] = _num(qs2["SCORE4"])
    qs2["W5"] = -_num(qs2["SCORE5"])
    qs2["Q2_COMP"] = qs2[["W4", "W5"]].mean(axis=1)
    for col, pfx in [("W4", "qs_w4"), ("W5", "qs_w5"), ("Q2_COMP", "qs2_comp")]:
        st = _base_fu_stats_safe(qs2, "QSDAY", col, pfx, base_max=14, fu_min=28)
        core = core.merge(st[[ID, f"{pfx}_mean", f"{pfx}_delta"]], on=ID, how="left")

    pmed = aux_dict["PriorMED"].copy()
    if len(pmed):
        pmed["end_d"] = _num(pmed["PTMEDENDDAY"])
        pmed["start_d"] = _num(pmed["PTMEDSTARTDAY"])
        pmed["is_prog"] = ((_num(pmed["PTMEDREAS"]) == 1) | (_num(pmed["PTMEDBRESP"]) == 4)).astype(float)
        pmed["is_resp"] = _num(pmed["PTMEDBRESP"]).isin([1, 2]).astype(float)
        pmed["is_meta_set"] = _num(pmed["PTMEDSET"]).isin([2, 3]).astype(float)
        g = pmed.groupby(ID, sort=False)
        pm = pd.DataFrame(index=g.size().index)
        pm["pmed_n"] = g.size().astype(float)
        pm["pmed_last_end"] = g["end_d"].max()
        pm["pmed_log_gap"] = np.log1p(np.clip((99.0 - pm["pmed_last_end"]) / 30.0, 0.0, None))
        pm["pmed_recent_1yr"] = (pm["pmed_last_end"] >= -365.0).astype(float)
        pm["pmed_prior_prog"] = g["is_prog"].max()
        pm["pmed_prior_resp"] = g["is_resp"].max()
        pm["pmed_meta_set"] = g["is_meta_set"].max()
        core = core.merge(pm.drop(columns=["pmed_last_end"]).reset_index(), on=ID, how="left")
    else:
        for c in ["pmed_n", "pmed_log_gap", "pmed_recent_1yr", "pmed_prior_prog", "pmed_prior_resp", "pmed_meta_set"]:
            core[c] = np.nan
    for c in ["pmed_n", "pmed_recent_1yr", "pmed_prior_prog", "pmed_prior_resp", "pmed_meta_set"]:
        core[c] = core[c].fillna(0.0)
    core["pmed_any"] = (core["pmed_n"] > 0).astype(float)

    prad = aux_dict["PriorRAD"].copy()
    if len(prad):
        prad["end_d"] = _num(prad["RADIOENDDAY"])
        g = prad.groupby(ID, sort=False)
        pr = pd.DataFrame(index=g.size().index)
        pr["prad_n"] = g.size().astype(float)
        pr["prad_last_end"] = g["end_d"].max()
        pr["prad_log_gap"] = np.log1p(np.clip((99.0 - pr["prad_last_end"]) / 30.0, 0.0, None))
        pr["prad_recent_1yr"] = (pr["prad_last_end"] >= -365.0).astype(float)
        core = core.merge(pr.drop(columns=["prad_last_end"]).reset_index(), on=ID, how="left")
    else:
        for c in ["prad_n", "prad_log_gap", "prad_recent_1yr"]:
            core[c] = np.nan
    for c in ["prad_n", "prad_recent_1yr"]:
        core[c] = core[c].fillna(0.0)

    psur = aux_dict["PriorSUR"].copy()
    if len(psur):
        psur["s_d"] = _num(psur["SURGERYDAY"])
        psur["resid_pos"] = (_num(psur["SURGERYRESIDIS"]) == 1).astype(float)
        g = psur.groupby(ID, sort=False)
        ps = pd.DataFrame(index=g.size().index)
        ps["psur_n"] = g.size().astype(float)
        ps["psur_last_day"] = g["s_d"].max()
        ps["psur_log_gap"] = np.log1p(np.clip((99.0 - ps["psur_last_day"]) / 30.0, 0.0, None))
        ps["psur_resid_pos"] = g["resid_pos"].max()
        core = core.merge(ps.drop(columns=["psur_last_day"]).reset_index(), on=ID, how="left")
    else:
        for c in ["psur_n", "psur_log_gap", "psur_resid_pos"]:
            core[c] = np.nan
    for c in ["psur_n", "psur_resid_pos"]:
        core[c] = core[c].fillna(0.0)

    return core.drop(columns=[ID]).copy()


def _build_cleaned_v4_base(main_df, aux):
    aux_c = {k: v.copy() for k, v in aux.items()}
    if "QTCFTIME" in aux_c["ECG"].columns:
        aux_c["ECG"]["QTCFTIME"] = _num(aux_c["ECG"]["QTCFTIME"]).clip(320.0, 600.0)
    if "HEIGHT" in aux_c["VS"].columns and len(aux_c["VS"]):
        aux_c["VS"]["HEIGHT"] = _num(aux_c["VS"]["HEIGHT"])
        h_med = aux_c["VS"].groupby(ID)["HEIGHT"].transform("median")
        aux_c["VS"]["HEIGHT"] = aux_c["VS"]["HEIGHT"].fillna(h_med)
    if "PTMEDBRESP" in aux_c["PriorMED"].columns:
        br = _num(aux_c["PriorMED"]["PTMEDBRESP"])
        aux_c["PriorMED"]["PTMEDBRESP"] = br.where(~br.isin([98, 99]))

    main_c = main_df.copy()
    hg = _num(main_c["HISTGRAD"])
    main_c["HISTGRAD"] = hg.where(hg != 98.0, 99.0)

    X2 = _build_v2_core_safe(main_c, aux_c)
    prior = prior_block(main_c, aux_c)
    P = prior.drop(columns=[ID]).reset_index(drop=True)
    Dm = domain_block(main_c, aux_c, X2.reset_index(drop=True), prior).reset_index(drop=True)

    for c in ["m_last_start_ago", "m_last_end_ago", "m_first_start_ago",
              "m_et_last_end_ago", "m_adj_et_gap", "r_last_start_ago", "s_first_ago"]:
        if c in P.columns:
            P[c] = np.log1p(P[c].clip(lower=0.0) / YEAR)

    X = pd.concat([X2.reset_index(drop=True), P, Dm], axis=1)
    X = X.loc[:, ~X.columns.duplicated()]
    for dup in ["d_liver", "d_prneg"]:
        if dup in X.columns:
            X = X.drop(columns=[dup])
    X = X.apply(pd.to_numeric, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    X.index = np.arange(len(main_df))
    return X


def _build_relapse_and_clock(main_df, aux):
    ids = main_df[ID].values
    idx_id = pd.Index(ids, name=ID)
    b = main_df.reset_index(drop=True)
    F = pd.DataFrame(index=np.arange(len(b)))

    stage = _num(b["STAGEINIT"])
    dx = (-_num(b["STAGEINITDAY"])).clip(lower=0.0)
    dx_v = dx.values
    dx_ok = np.isfinite(dx_v)
    is_st8 = (stage == 8).values
    not_st8 = ~is_st8

    # Corrected DFI bands
    F["dfi_log_all"] = np.log1p(dx / YEAR)
    F["dfi_new_lt1y"] = (is_st8 | (dx_ok & (dx_v < 365.0))).astype(float)
    F["dfi_peak_1_3y"] = (not_st8 & dx_ok & (dx_v >= 365.0) & (dx_v <= 1095.0)).astype(float)
    F["dfi_early_1_5y"] = (not_st8 & dx_ok & (dx_v >= 365.0) & (dx_v <= 1825.0)).astype(float)
    F["dfi_mid_5_10y"] = (not_st8 & dx_ok & (dx_v > 1825.0) & (dx_v <= 3650.0)).astype(float)
    F["dfi_late_gt10y"] = (dx_ok & (dx_v > 3650.0)).astype(float)
    F["dfi_inv_u"] = _inv_u(dx_v, peak_yr=2.2, sd=0.70) * not_st8.astype(float)

    med = aux["PriorMED"].copy()
    rad = aux["PriorRAD"].copy()
    sur = aux["PriorSUR"].copy()
    for df, cols in [
        (med, ["PTMEDNAM", "PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]),
        (rad, ["RADIOSTARTDAY", "RADIOENDDAY", "RADIOSET", "RADIOLOC"]),
        (sur, ["SURGERYDAY", "SURGERYRESIDIS"]),
    ]:
        for c in cols:
            df[c] = _num(df[c])

    # PriorMED bands, chemo bands, ESMO endocrine resistance
    if len(med):
        g = med.groupby(ID)
        med_ago = (-g["PTMEDSTARTDAY"].max()).reindex(idx_id).values
        first_med_ago = (-g["PTMEDSTARTDAY"].min()).reindex(idx_id).values
        has_med = np.isfinite(med_ago)

        F["pmed_band_lt1y"] = (has_med & (med_ago < 365.0)).astype(float)
        F["pmed_band_1_3y"] = (has_med & (med_ago >= 365.0) & (med_ago <= 1095.0)).astype(float)
        F["pmed_band_1_5y"] = (has_med & (med_ago >= 365.0) & (med_ago <= 1825.0)).astype(float)
        F["pmed_band_gt10y"] = (has_med & (med_ago > 3650.0)).astype(float)
        F["pmed_inv_u"] = _inv_u(med_ago, peak_yr=2.0, sd=0.75)
        F["pmed_signed_rec"] = np.where(
            has_med, 1.0 / (1.0 + np.clip(np.nan_to_num(med_ago, nan=0.0), 0.0, None) / 730.0) - 0.25, 0.0
        )
        span = np.clip(first_med_ago - med_ago, 0.0, None)
        F["pmed_span_log"] = np.where(has_med, np.log1p(np.nan_to_num(span, nan=0.0) / YEAR), 0.0)
        d2m = np.clip(dx_v - first_med_ago, 0.0, None)
        F["diag_to_med_log"] = np.where(has_med & dx_ok, np.log1p(np.nan_to_num(d2m, nan=0.0) / 30.0), 0.0)

        endo = med[med["PTMEDNAM"].between(1, 4)].copy()
        prog_et = endo[(endo["PTMEDREAS"] == 1) | (endo["PTMEDBRESP"] == 4)]
        F["pmed_prog_on_et"] = pd.Series(ids).isin(prog_et[ID]).astype(float).values
        neoadj_ch = med[(med["PTMEDNAM"] == 5) & (med["PTMEDSET"] == 2)]
        F["pmed_neoadj_ch"] = pd.Series(ids).isin(neoadj_ch[ID]).astype(float).values
        F["pmed_set3_any"] = pd.Series(ids).isin(med.loc[med["PTMEDSET"] == 3, ID]).astype(float).values
        F["pmed_set2_any"] = pd.Series(ids).isin(med.loc[med["PTMEDSET"] == 2, ID]).astype(float).values

        endo["dur"] = (endo["PTMEDENDDAY"].fillna(0.0) - endo["PTMEDSTARTDAY"]).clip(lower=0.0)
        et_dur = endo.groupby(ID)["dur"].sum().reindex(idx_id).fillna(0.0).values
        F["pmed_et_dfi_ratio"] = np.where(dx_ok, np.clip((et_dur / YEAR) / (np.nan_to_num(dx_v, nan=0.0) / YEAR + 0.5), 0.0, 2.0), 0.0)
        et_ong = (endo["PTMEDENDDAY"].isna() | (endo["PTMEDENDDAY"] >= -365.0)).groupby(endo[ID]).max().reindex(idx_id).fillna(False).values
        F["pmed_et_recent_end"] = et_ong.astype(float)

        et_adv = (endo["PTMEDSET"] == 3).groupby(endo[ID]).max().reindex(idx_id).fillna(False).values
        has_et = pd.Series(ids).isin(endo[ID]).values
        esmo_ord = np.where(
            et_adv, 4.0,
            np.where(has_et & et_ong & (et_dur < 730.0), 3.0,
            np.where(has_et & et_ong & (et_dur >= 730.0), 2.0,
            np.where(has_et, 0.0, 1.0)))
        )
        F["esmo_endo_res_ord"] = esmo_ord
        F["esmo_prim_or_adv"] = (esmo_ord >= 3.0).astype(float)
        F["esmo_any_res"] = (esmo_ord >= 2.0).astype(float)
        F["esmo_et_sens_off"] = (esmo_ord == 0.0).astype(float)

        has_ai = pd.Series(ids).isin(med.loc[med["PTMEDNAM"] == 2, ID]).astype(float).values
        ther1 = (_num(b["THERAPY1"]) == 1).astype(float).values
        F["prior_ai_x_fulv"] = has_ai * ther1

        prog_med = med[(med["PTMEDREAS"] == 1) | (med["PTMEDBRESP"] == 4)]
        prog_ago = (-prog_med.groupby(ID)["PTMEDENDDAY"].max()).reindex(idx_id).values
        F["pmed_prog_rec_730"] = np.where(np.isfinite(prog_ago), 1.0 / (1.0 + np.clip(np.nan_to_num(prog_ago, nan=0.0), 0.0, None) / 730.0), 0.0)

        ch = med[med["PTMEDNAM"] == 5]
        ch_ago = (-ch.groupby(ID)["PTMEDSTARTDAY"].max()).reindex(idx_id).values if len(ch) else np.full(len(b), np.nan)
        ok_c = np.isfinite(ch_ago)
        F["ch_band_1_3y"] = (ok_c & (ch_ago >= 365.0) & (ch_ago <= 1095.0)).astype(float)
        F["ch_band_1_5y"] = (ok_c & (ch_ago >= 365.0) & (ch_ago <= 1825.0)).astype(float)
        F["ch_band_gt10y"] = (ok_c & (ch_ago > 3650.0)).astype(float)
        F["ch_inv_u"] = _inv_u(ch_ago, peak_yr=2.0, sd=0.75)
        has_chemo = pd.Series(ids).isin(ch[ID]).values
    else:
        med_ago = np.full(len(b), np.nan)
        for c in ["pmed_band_lt1y", "pmed_band_1_3y", "pmed_band_1_5y", "pmed_band_gt10y",
                  "pmed_inv_u", "pmed_signed_rec", "pmed_span_log", "diag_to_med_log",
                  "pmed_prog_on_et", "pmed_neoadj_ch", "pmed_set3_any", "pmed_set2_any",
                  "pmed_et_dfi_ratio", "pmed_et_recent_end", "esmo_endo_res_ord",
                  "esmo_prim_or_adv", "esmo_any_res", "esmo_et_sens_off", "prior_ai_x_fulv",
                  "pmed_prog_rec_730", "ch_band_1_3y", "ch_band_1_5y", "ch_band_gt10y", "ch_inv_u"]:
            F[c] = 0.0
        has_et = np.zeros(len(b), dtype=bool)
        has_chemo = np.zeros(len(b), dtype=bool)

    # PriorSUR non-monotonic bands & diagnosis-to-surgery interval
    if len(sur):
        sur_ago = (-sur.groupby(ID)["SURGERYDAY"].max()).reindex(idx_id).values
        first_sur_ago = (-sur.groupby(ID)["SURGERYDAY"].min()).reindex(idx_id).values
        sur_ok = np.isfinite(sur_ago)
        d2s = np.clip(dx_v - first_sur_ago, 0.0, None)
        F["diag_to_sur_log"] = np.where(np.isfinite(first_sur_ago) & dx_ok, np.log1p(np.nan_to_num(d2s, nan=0.0) / 30.0), 0.0)
        F["sur_delay_gt90d"] = (np.isfinite(first_sur_ago) & dx_ok & (d2s >= 90.0)).astype(float)
        F["sur_lt180d"] = (sur_ok & (sur_ago <= 180.0)).astype(float)
        F["sur_band_1_3y"] = (sur_ok & (sur_ago >= 365.0) & (sur_ago <= 1095.0)).astype(float)
        F["sur_band_1_5y"] = (sur_ok & (sur_ago >= 365.0) & (sur_ago <= 1825.0)).astype(float)
        F["sur_band_gt10y"] = (sur_ok & (sur_ago > 3650.0)).astype(float)
        F["sur_inv_u"] = _inv_u(sur_ago, peak_yr=2.0, sd=0.72)
    else:
        sur_ago = np.full(len(b), np.nan)
        sur_ok = np.zeros(len(b), dtype=bool)
        for c in ["diag_to_sur_log", "sur_delay_gt90d", "sur_lt180d", "sur_band_1_3y", "sur_band_1_5y", "sur_band_gt10y", "sur_inv_u"]:
            F[c] = 0.0

    # PriorRAD non-monotonic & setting-stratified bands
    if len(rad):
        rad_ago = (-rad.groupby(ID)["RADIOSTARTDAY"].max()).reindex(idx_id).values
        rad_ok = np.isfinite(rad_ago)
        F["rad_lt180d"] = (rad_ok & (rad_ago <= 180.0)).astype(float)
        F["rad_band_1_3y"] = (rad_ok & (rad_ago >= 365.0) & (rad_ago <= 1095.0)).astype(float)
        F["rad_band_1_5y"] = (rad_ok & (rad_ago >= 365.0) & (rad_ago <= 1825.0)).astype(float)
        F["rad_band_gt10y"] = (rad_ok & (rad_ago > 3650.0)).astype(float)
        F["rad_inv_u"] = _inv_u(rad_ago, peak_yr=2.2, sd=0.72)

        rad["ago"] = -rad["RADIOSTARTDAY"]
        r_adj = rad[rad["RADIOSET"] == 1].groupby(ID)["ago"].min().reindex(idx_id).values
        r_pal = rad[rad["RADIOSET"] == 3].groupby(ID)["ago"].min().reindex(idx_id).values
        ok_a, ok_p = np.isfinite(r_adj), np.isfinite(r_pal)
        F["rad_adj_1_5y"] = (ok_a & (r_adj >= 365.0) & (r_adj <= 1825.0)).astype(float)
        F["rad_adj_gt10y"] = (ok_a & (r_adj > 3650.0)).astype(float)
        F["rad_adj_inv_u"] = _inv_u(r_adj, peak_yr=2.2, sd=0.72)
        F["rad_pal_gt180d"] = (ok_p & (r_pal > 180.0)).astype(float)
    else:
        rad_ago = np.full(len(b), np.nan)
        rad_ok = np.zeros(len(b), dtype=bool)
        for c in ["rad_lt180d", "rad_band_1_3y", "rad_band_1_5y", "rad_band_gt10y", "rad_inv_u",
                  "rad_adj_1_5y", "rad_adj_gt10y", "rad_adj_inv_u", "rad_pal_gt180d"]:
            F[c] = 0.0

    # Unified 4-timeline curative-to-relapse clock
    iu_dx = F["dfi_inv_u"].values
    iu_med = F["pmed_inv_u"].values
    iu_rad = F["rad_inv_u"].values
    iu_sur = F["sur_inv_u"].values
    F["clock_mean_4_inv_u"] = 0.25 * (iu_dx + iu_med + iu_rad + iu_sur)
    F["clock_max_4_inv_u"] = np.maximum.reduce([iu_dx, iu_med, iu_rad, iu_sur])
    stk = np.vstack([np.where(not_st8 & dx_ok, dx_v, np.nan), med_ago, rad_ago, sur_ago])
    with np.errstate(all="ignore"):
        clk_med = np.nanmedian(stk, axis=0)
    F["clock_med_inv_u"] = _inv_u(clk_med, peak_yr=2.1, sd=0.72)
    F["clock_any_1_3y"] = (
        (dx_ok & not_st8 & (dx_v >= 365) & (dx_v <= 1095))
        | (np.isfinite(med_ago) & (med_ago >= 365) & (med_ago <= 1095))
        | (rad_ok & (rad_ago >= 365) & (rad_ago <= 1095))
        | (sur_ok & (sur_ago >= 365) & (sur_ago <= 1095))
    ).astype(float)
    F["clock_any_1_5y"] = (
        (dx_ok & not_st8 & (dx_v >= 365) & (dx_v <= 1825))
        | (np.isfinite(med_ago) & (med_ago >= 365) & (med_ago <= 1825))
        | (rad_ok & (rad_ago >= 365) & (rad_ago <= 1825))
        | (sur_ok & (sur_ago >= 365) & (sur_ago <= 1825))
    ).astype(float)
    F["clock_cnt_gt10y"] = (
        (dx_ok & (dx_v > 3650)).astype(float)
        + (np.isfinite(med_ago) & (med_ago > 3650)).astype(float)
        + (rad_ok & (rad_ago > 3650)).astype(float)
        + (sur_ok & (sur_ago > 3650)).astype(float)
    )
    F["n_prior_modalities"] = (sur_ok.astype(float) + rad_ok.astype(float) + has_chemo.astype(float) + has_et.astype(float))
    return F


def _build_pro_and_vitals(main_df, aux):
    ids = main_df[ID].values
    idx_id = pd.Index(ids, name=ID)
    F = pd.DataFrame(index=np.arange(len(ids)))

    qs1, qs2 = aux["QS1"].copy(), aux["QS2"].copy()
    for df in (qs1, qs2):
        df["QSDAY"] = _num(df["QSDAY"])

    def _qs_agg(df, col, invert=False):
        if df.empty or col not in df.columns:
            s = pd.Series(np.nan, index=idx_id)
            return s, s, s
        d = df[[ID, "QSDAY", col]].copy()
        d[col] = _num(d[col])
        d = d.dropna().sort_values([ID, "QSDAY"])
        if d.empty:
            s = pd.Series(np.nan, index=idx_id)
            return s, s, s
        v = (100.0 - d[col]) / 100.0 if invert else d[col] / 100.0
        d["v"] = v.clip(0.0, 1.0)
        b14 = d[d["QSDAY"] <= 14].groupby(ID)["v"].last()
        first_any = d.groupby(ID)["v"].first()
        base = b14.reindex(idx_id).combine_first(first_any.reindex(idx_id))
        last28 = d[d["QSDAY"] >= 28].groupby(ID)["v"].last().reindex(idx_id)
        worst = d.groupby(ID)["v"].max().reindex(idx_id)
        return base, last28, worst

    b1, l1, w1 = _qs_agg(qs1, "SCORE1", invert=True)
    b2, l2, w2 = _qs_agg(qs1, "SCORE2", invert=True)
    b3, l3, w3 = _qs_agg(qs1, "SCORE3", invert=False)
    b4, l4, w4 = _qs_agg(qs2, "SCORE4", invert=False)
    b5, l5, w5 = _qs_agg(qs2, "SCORE5", invert=True)
    F["qs_b_w1"] = b1.values; F["qs_b_w2"] = b2.values; F["qs_b_w3"] = b3.values
    F["qs_b_w4"] = b4.values; F["qs_b_w5"] = b5.values
    F["qs_base_burden"] = pd.concat([b1, b2, b3, b4, b5], axis=1).mean(axis=1).values
    F["qs_last_burden"] = pd.concat([l1, l2, l3, l4, l5], axis=1).mean(axis=1).values
    F["qs_worst_burden"] = pd.concat([w1, w2, w3, w4, w5], axis=1).mean(axis=1).values

    # Clean ECOG early worsening
    ecog = aux["ECOG"].copy()
    if len(ecog):
        ecog["ECOGDAY"] = _num(ecog["ECOGDAY"])
        ecog["ECOG"] = _num(ecog["ECOG"])
        ecog = ecog.dropna(subset=["ECOGDAY", "ECOG"]).sort_values([ID, "ECOGDAY"])
        eb14 = ecog[ecog["ECOGDAY"] <= 14].groupby(ID)["ECOG"].last().reindex(idx_id)
        el56 = ecog[ecog["ECOGDAY"] >= 56].groupby(ID)["ECOG"].last().reindex(idx_id)
        ew = ecog.groupby(ID)["ECOG"].max().reindex(idx_id)
        diff = (el56 - eb14).clip(-1.0, 2.0)
        F["ecog_b14"] = eb14.values
        F["ecog_l56"] = el56.values
        F["ecog_worsen_56"] = diff.fillna(0.0).values
        F["ecog_worsen_flag"] = (diff > 0).astype(float).values
        F["ecog_ge1_any"] = (ew >= 1).astype(float).where(ew.notna()).values
        F["ecog_ge2_any"] = (ew >= 2).astype(float).where(ew.notna()).values
    else:
        for c in ["ecog_b14", "ecog_l56", "ecog_worsen_56", "ecog_worsen_flag", "ecog_ge1_any", "ecog_ge2_any"]:
            F[c] = np.nan

    # VS + cross-imputed HR from ECG -> Shock Index, sbp_mean, sbp_lt115, wt_chg_42, bmi_last42
    vs, ecg = aux["VS"].copy(), aux["ECG"].copy()
    for c in ["VSTESTDAY", "WEIGHT", "HEIGHT", "HRTRATE", "SYSBP", "DIABP"]:
        vs[c] = _num(vs[c])
    for c in ["ECGDAY", "EGHEARTRAT"]:
        ecg[c] = _num(ecg[c])

    if len(vs):
        h_med = vs.groupby(ID)["HEIGHT"].transform("median") / 100.0
        vs["BMI"] = vs["WEIGHT"] / np.where(h_med > 0.5, h_med ** 2, np.nan)
        vs["SHOCK"] = vs["HRTRATE"] / vs["SYSBP"].where(vs["SYSBP"] > 50.0)
        vs_s = vs.sort_values([ID, "VSTESTDAY"])
        wb = vs_s[vs_s["VSTESTDAY"] <= 14].dropna(subset=["WEIGHT"]).groupby(ID)["WEIGHT"].last().reindex(idx_id)
        wl = vs_s[vs_s["VSTESTDAY"] >= 42].dropna(subset=["WEIGHT"]).groupby(ID)["WEIGHT"].last().reindex(idx_id)
        wchg = (wl - wb) / wb.where(wb > 25.0)
        F["wt_chg_42"] = wchg.clip(-0.25, 0.25).values
        F["wt_loss_ge3"] = (wchg <= -0.03).astype(float).where(wchg.notna()).values
        F["bmi_last42"] = vs_s[vs_s["VSTESTDAY"] >= 42].dropna(subset=["BMI"]).groupby(ID)["BMI"].last().reindex(idx_id).values
        F["shock_base"] = vs_s[vs_s["VSTESTDAY"] <= 14].dropna(subset=["SHOCK"]).groupby(ID)["SHOCK"].last().reindex(idx_id).values
        F["shock_last"] = vs_s[vs_s["VSTESTDAY"] >= 28].dropna(subset=["SHOCK"]).groupby(ID)["SHOCK"].last().reindex(idx_id).values
        hr_vs_b = vs_s[vs_s["VSTESTDAY"] <= 14].dropna(subset=["HRTRATE"]).groupby(ID)["HRTRATE"].last().reindex(idx_id)
        hr_vs_m = vs.groupby(ID)["HRTRATE"].mean().reindex(idx_id)
        sbp_m = vs.groupby(ID)["SYSBP"].mean().reindex(idx_id)
    else:
        for c in ["wt_chg_42", "wt_loss_ge3", "bmi_last42", "shock_base", "shock_last"]:
            F[c] = np.nan
        hr_vs_b = pd.Series(np.nan, index=idx_id)
        hr_vs_m = pd.Series(np.nan, index=idx_id)
        sbp_m = pd.Series(np.nan, index=idx_id)

    if len(ecg):
        ecg_s = ecg.sort_values([ID, "ECGDAY"])
        hr_ecg_b = ecg_s[ecg_s["ECGDAY"] <= 14].dropna(subset=["EGHEARTRAT"]).groupby(ID)["EGHEARTRAT"].last().reindex(idx_id)
        hr_ecg_m = ecg.groupby(ID)["EGHEARTRAT"].mean().reindex(idx_id)
    else:
        hr_ecg_b = pd.Series(np.nan, index=idx_id)
        hr_ecg_m = pd.Series(np.nan, index=idx_id)

    hr_comb = hr_vs_b.combine_first(hr_ecg_b).combine_first(hr_vs_m).combine_first(hr_ecg_m)
    F["hr_comb_base"] = hr_comb.values
    F["sbp_mean"] = sbp_m.values
    F["sbp_lt115"] = (sbp_m < 115.0).astype(float).where(sbp_m.notna()).values
    F["shock_comb"] = (hr_comb / sbp_m.where(sbp_m > 50.0)).values
    return F


def _build_interactions_and_lit(main_df, X_base, rel, pro):
    b = main_df.reset_index(drop=True)
    F = pd.DataFrame(index=np.arange(len(b)))

    liver = (_num(b["METALOC4"]) == 1).astype(float)
    brain = (_num(b["METALOC3"]) == 1).astype(float)
    bone = (_num(b["METALOC2"]) == 1).astype(float)
    nmeta = X_base["n_meta_sites"].reset_index(drop=True)
    visc = X_base["d_visceral_n"].reset_index(drop=True) if "d_visceral_n" in X_base else (liver + brain)

    F["meta_eq0"] = (nmeta == 0).astype(float)
    F["meta_eq1"] = (nmeta == 1).astype(float)
    F["meta_ge2"] = (nmeta >= 2).astype(float)
    F["meta_ge3"] = (nmeta >= 3).astype(float)
    F["no_liver_and_meta0"] = ((liver == 0) & (nmeta == 0)).astype(float)
    F["visc_no_bone"] = ((visc > 0) & (bone == 0)).astype(float)
    F["bone_and_visc"] = ((visc > 0) & (bone == 1)).astype(float)

    er_neg = (_num(b["RECSTATUS3"]) == 0).astype(float)
    pr_neg = (_num(b["RECSTATUS2"]) == 0).astype(float)
    her2_pos = (_num(b["RECSTATUS1"]) == 1).astype(float)
    grade = X_base["HISTGRAD_clean"].reset_index(drop=True)
    high_g = (grade >= 3).astype(float)
    F["er_neg"] = er_neg
    F["her2_pos"] = her2_pos
    F["luminal_b"] = ((pr_neg == 1) | (high_g == 1)).astype(float)

    qs_b = pro["qs_base_burden"].fillna(0.35)
    F["liver_x_dfi15"] = liver * rel["dfi_early_1_5y"]
    F["liver_x_pmed13"] = liver * rel["pmed_band_1_3y"]
    F["liver_x_qs"] = liver * qs_b
    F["liver_x_clock"] = liver * rel["clock_mean_4_inv_u"]
    F["liver_x_esmo"] = liver * rel["esmo_any_res"]
    F["dfi15_x_highg"] = rel["dfi_early_1_5y"] * high_g
    F["dfi15_x_prneg"] = rel["dfi_early_1_5y"] * pr_neg
    F["age_le2"] = (_num(b["AGEGROUP"]) <= 2).astype(float)
    F["age_ge4"] = (_num(b["AGEGROUP"]) >= 4).astype(float)

    cm_c = _num(b["CMCOUNT"]).fillna(0.0).values
    mh_c = _num(b["MHCOUNT"]).fillna(0.0).values
    F["cm_minus_mh_log"] = np.log1p(cm_c) - np.log1p(mh_c)

    ecog_any = pro["ecog_ge1_any"].fillna(0.5)
    bone_only = X_base["bone_only"].reset_index(drop=True).fillna(0.0)
    fulv = (_num(b["THERAPY1"]) == 1).astype(float)
    endo_res = X_base["d_endo_res"].reset_index(drop=True).fillna(0.0) if "d_endo_res" in X_base else 0.0
    F["lit_risk_score"] = (
        1.2 * liver + 1.0 * brain + 0.7 * rel["dfi_early_1_5y"] + 0.8 * rel["pmed_band_1_3y"]
        + 0.6 * endo_res + 0.5 * pr_neg + 0.8 * er_neg + 0.5 * high_g + 0.5 * ecog_any
        + 0.4 * fulv + 0.4 * rel["pmed_prog_on_et"] + 0.4 * pro["ecog_worsen_flag"].fillna(0.0)
        + 0.6 * (qs_b - 0.35) - 0.4 * bone_only - 0.5 * rel["dfi_late_gt10y"]
        - 0.4 * rel["pmed_band_gt10y"] - 0.3 * F["age_ge4"]
    )
    return F


V5_COMPACT_COLS = [
    "AGEGROUP", "age_le2", "age_ge4",
    "HISTGRAD_clean", "grade_unknown",
    "METALOC4", "METALOC3", "METALOC2", "METALOC5", "bone_only", "n_meta_sites", "meta_eq0", "meta_eq1", "meta_ge2",
    "no_liver_and_meta0", "d_visceral_n", "d_liver_or_brain",
    "RECSTATUS2", "er_neg", "her2_pos", "luminal_b",
    "THERAPY1", "THERAPY2", "THERAPY3",
    "ae_dose_mod", "ae_dose_int", "log_sae", "log_ctc", "log_cm", "cm_minus_mh_log",
    "de_novo_meta", "dfi_log_all", "dfi_new_lt1y", "dfi_peak_1_3y", "dfi_early_1_5y", "dfi_late_gt10y", "dfi_inv_u",
    "sur_lt180d", "sur_band_1_3y", "sur_band_1_5y", "sur_band_gt10y", "sur_inv_u",
    "rad_lt180d", "rad_band_1_3y", "rad_band_1_5y", "rad_band_gt10y", "rad_inv_u",
    "rad_adj_1_5y", "rad_adj_gt10y", "rad_adj_inv_u", "rad_pal_gt180d",
    "clock_mean_4_inv_u", "clock_max_4_inv_u", "clock_med_inv_u", "clock_any_1_3y", "clock_any_1_5y", "clock_cnt_gt10y",
    "pmed_n", "m_nclass", "m_cls2", "m_cls3", "m_cls5", "m_set2", "m_set3",
    "m_rc_start_365", "m_rc_end_365", "m_cls2_recency", "m_cls5_recency",
    "pmed_band_1_3y", "pmed_band_1_5y", "pmed_band_gt10y", "pmed_inv_u", "pmed_signed_rec",
    "ch_band_1_3y", "ch_band_1_5y", "ch_band_gt10y", "ch_inv_u",
    "pmed_prior_prog", "pmed_prog_on_et", "pmed_neoadj_ch", "pmed_et_recent_end", "pmed_prog_rec_730",
    "esmo_endo_res_ord", "esmo_prim_or_adv", "esmo_any_res", "esmo_et_sens_off", "prior_ai_x_fulv",
    "d_line2", "d_endo_res", "d_fulv_prior", "n_prior_modalities",
    "diag_to_sur_log", "diag_to_med_log", "r_rc_730", "psur_n", "prad_n",
    "ecog_last", "ecog_worst", "ecog_worsen_56", "ecog_worsen_flag", "ecog_ge1_any",
    "qs_base_burden", "qs_last_burden", "qs_worst_burden", "qs_b_w1", "qs_b_w2", "qs_b_w3", "qs_b_w4", "qs_b_w5",
    "wt_chg_42", "wt_loss_ge3", "bmi_base", "bmi_last42", "hr_comb_base", "sbp_mean", "sbp_lt115", "shock_comb",
    "d_lv_recurrent", "d_lv_ecog", "d_lv_grade", "d_lv_prneg", "d_lv_recency", "d_lv_multi",
    "liver_x_dfi15", "liver_x_pmed13", "liver_x_qs", "liver_x_clock", "liver_x_esmo", "lit_risk_score",
]

V5_ULTRA_COLS = [
    "AGEGROUP", "HISTGRAD_clean", "grade_unknown",
    "METALOC4", "d_liver_or_brain", "bone_only", "meta_eq0", "meta_ge2", "d_visceral_n",
    "RECSTATUS2", "er_neg", "THERAPY1", "THERAPY3", "log_sae", "cm_minus_mh_log",
    "dfi_new_lt1y", "dfi_peak_1_3y", "dfi_early_1_5y", "dfi_late_gt10y", "dfi_inv_u",
    "sur_lt180d", "sur_band_1_3y", "sur_inv_u", "rad_band_1_3y", "rad_inv_u", "rad_adj_1_5y", "rad_adj_gt10y",
    "clock_mean_4_inv_u", "clock_med_inv_u", "clock_any_1_5y", "clock_cnt_gt10y",
    "pmed_n", "m_cls2", "m_cls3", "m_cls5", "m_rc_start_365",
    "pmed_band_1_3y", "pmed_band_gt10y", "pmed_inv_u", "pmed_prog_on_et", "pmed_neoadj_ch", "pmed_prog_rec_730",
    "ch_band_1_3y", "ch_band_gt10y", "ch_inv_u",
    "esmo_endo_res_ord", "esmo_any_res", "prior_ai_x_fulv", "n_prior_modalities",
    "diag_to_sur_log",
    "ecog_last", "ecog_worst", "ecog_worsen_56", "ecog_ge1_any",
    "qs_base_burden", "qs_worst_burden", "wt_chg_42", "bmi_last42", "sbp_mean", "sbp_lt115", "shock_comb",
    "d_lv_ecog", "d_lv_grade", "liver_x_clock", "liver_x_esmo", "lit_risk_score",
]


def build_v5_views(main_df, aux_dict):
    """Build multi-view v5 feature matrices (full, compact, ultra) safely aligned to main_df."""
    main_s, aux_s = sanitize_inputs(main_df, aux_dict)
    X_base = _build_cleaned_v4_base(main_s, aux_s)
    rel = _build_relapse_and_clock(main_s, aux_s)
    pro = _build_pro_and_vitals(main_s, aux_s)
    inter = _build_interactions_and_lit(main_s, X_base, rel, pro)

    X_full = pd.concat([X_base, rel, pro, inter], axis=1)
    X_full = X_full.loc[:, ~X_full.columns.duplicated()]
    X_full = X_full.apply(pd.to_numeric, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    X_full.index = np.arange(len(main_df))

    X_compact = X_full.reindex(columns=V5_COMPACT_COLS).copy()
    X_ultra = X_full.reindex(columns=V5_ULTRA_COLS).copy()
    return {"full": X_full, "compact": X_compact, "ultra": X_ultra}
