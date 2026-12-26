import os, shutil
import numpy as np, pandas as pd
from pathlib import Path
_REPO = Path(__file__).resolve().parent.parent
SRC = str(_REPO / "data")
DST = str(_REPO / "sim_test")
if os.path.isdir(DST):
    shutil.rmtree(DST)
os.makedirs(DST + "/test")
shutil.copy(SRC + "/train.csv", DST + "/train.csv")
shutil.copytree(SRC + "/train", DST + "/train")
rng = np.random.default_rng(2026)
tr = pd.read_csv(SRC + "/train.csv")
aux = {n: pd.read_csv(f"{SRC}/train/{n}.csv") for n in ["ECG","ECOG","VS","QS1","QS2","PriorMED","PriorRAD","PriorSUR"]}
n = 1200
pick = rng.choice(len(tr), size=n, replace=True)
te = tr.iloc[pick].drop(columns=["PROGRESS", "PROGRESSDAY"]).reset_index(drop=True)
old_ids = te["USUBJID"].astype(str).values
new_ids = [f"sim{i:05d}" for i in range(n)]
te["USUBJID"] = new_ids
st = np.array([1]*450 + [2]*750)
rng.shuffle(st)
te["STUDYTYPE"] = st

def protocolize(df, day_col, target_fu):
    base = df[df[day_col] <= 0].copy()
    base["_dist"] = base[day_col].abs()
    base = base.sort_values("_dist").groupby("USUBJID", as_index=False).first().drop(columns="_dist")
    fu = df[df[day_col] >= 28].copy()
    fu["_dist"] = (fu[day_col] - target_fu).abs()
    fu = fu.sort_values("_dist").groupby("USUBJID", as_index=False).first().drop(columns="_dist")
    return pd.concat([base, fu], ignore_index=True)

idmap = {}
for o, nw in zip(old_ids, new_ids):
    idmap.setdefault(o, []).append(nw)

daycol = {"ECG":"ECGDAY","ECOG":"ECOGDAY","VS":"VSTESTDAY","QS1":"QSDAY","QS2":"QSDAY"}
for name, df in aux.items():
    parts = []
    df = df.copy()
    df["USUBJID"] = df["USUBJID"].astype(str)
    for o, news in idmap.items():
        rows = df[df["USUBJID"] == o]
        for nw in news:
            r = rows.copy()
            r["USUBJID"] = nw
            parts.append(r)
    out = pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].copy()
    st_of = dict(zip(new_ids, st))
    if name in daycol:
        trial_ids = set(te.loc[te.STUDYTYPE == 1, "USUBJID"])
        a = out[out.USUBJID.isin(trial_ids)]
        b = out[~out.USUBJID.isin(trial_ids)]
        fu = 42.0 if name == "ECG" else 56.0
        a = protocolize(a, daycol[name], fu) if len(a) else a
        out = pd.concat([a, b], ignore_index=True)
    # drop all aux rows for ~8% of patients
    drop_pat = set(rng.choice(new_ids, size=int(0.08*n), replace=False))
    out = out[~out.USUBJID.isin(drop_pat)]
    out.to_csv(f"{DST}/test/{name}.csv", index=False)
    print(name, "rows", len(out), "patients", out.USUBJID.nunique())

# missing optional columns
for c in ["HISTGRAD", "AEACNRIB", "ETHNIC"]:
    if c in te.columns:
        te = te.drop(columns=[c])
# missing optional aux columns
ecg = pd.read_csv(f"{DST}/test/ECG.csv")
ecg = ecg.drop(columns=[c for c in ["QRSINTERV", "PRINTERV"] if c in ecg.columns])
ecg.to_csv(f"{DST}/test/ECG.csv", index=False)
# omit QS2 file entirely
os.remove(f"{DST}/test/QS2.csv")
# sparse flags partially missing
sp = [c for c in te.columns if c.startswith(("MHHLG_", "SAEHLG_", "CTCSOC_"))]
for c in sp[:20]:
    m = rng.random(len(te)) < 0.3
    te.loc[m, c] = np.nan

te.to_csv(DST + "/test.csv", index=False)
pd.DataFrame({"USUBJID": te["USUBJID"], "prediction": 0.0}).to_csv(DST + "/sample_submission.csv", index=False)
print("sim test", te.shape, te.STUDYTYPE.value_counts().to_dict(), "cols", len(te.columns))
