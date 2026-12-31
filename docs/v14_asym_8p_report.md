# Novartis Breast Cancer — v14 非对称八范式（Trial）/ 十范式（Registry）突破报告（v13 LB 0.71 #1 复盘 → 冲刺 `0.72`）

本报告记录 **`v13_Asym` 实测 Public LB = `0.71`（个人历史第 1，压过 `v10`/`v11`，排名 `#2064 → #1873 / 5013`，+191 名）** 的 Kaggle 诊断日志复盘，以及在真实 1,146 例数据上经 **15 折 CV + 6 组零样本 LOSO + 600 次配对 Bootstrap + 5 折 Label-Shuffle** 验证的 **`v14_Asym_8P`（`kaggle/v14_submission/`）**。

---

## 1. `v13_Asym`（LB `0.71` #1）Kaggle 日志三大发现

1. **Trial 侧 0% PFN 策略被 LB 实证**：把 PFN 从 `STUDYTYPE=1` 清零后，分数直接从 `v12`（`0.70` #4）跃升至 `v13`（`0.71` **新 #1**）。
2. **`v13_Trial_6P` 存在“结构性同质 + 弱头稀释”瓶颈**：
   - 25 折实测：`P8_pct71` 单范式即达 `pool=0.6489 (rct=0.6648)`，而整个 `v13_Trial_6P` 反落回 `0.6480 (rct=0.6621)`；
   - 根因是 `P1_fork (rct=0.6461)` 与 `P2_trio_tr (rct=0.6485)` 在 Trial 侧拿了 `24%` 权重，且 `v13_Trial` 与 `v10_ref_Trial` 的 OOF Spearman 仍高达 **`0.9991`**。
3. **`TabPFN v2` 4 目标里 `TabPFN_mart` 是明显拖油瓶**：
   - `v13` 真实 5 折分目标 OOF：`TabPFN_mart = 0.6315`（大幅落后 `TabPFN_logt = 0.6403`、`TabPFN_rank = 0.6390`、`TabPFN_rmst = 0.6381 [sp=0.8726]`）；
   - 砍掉 `mart` 仅留 3 强无偏目标，可同时提升 Registry 侧 PFN 质量并减少 **~25% TabPFN 耗时（约省 14 分钟）**。

---

## 2. `v14_Asym_8P` 核心升级（真实 1,146 例数据实测验证）

1. **新增 2 个真正正交的生存模型范式（独占 `D73` 视图，零跨范式特征复制）**：
   - 在 `D71` 上仅对两个新范式追加 2 个经审计 **100% 覆盖、跨队列严格同向、100% Rule C(13)(c) 合规** 的既往用药时序特征：`pm_sum_dur_over_dx`（`C_all=0.5599 / rct=0.5575 / nonRCT=0.5608`）与 `pm_prog_rec_730`（`0.5429 / 0.5426 / 0.5425`）；`P8_pct71` 保持 `D71` 不变以防多样性坍缩。
   - **`P11_LGBM`（叶生长 LightGBM 多目标生存）**：精确自定义 Breslow Cox 偏似然（2 组叶数配置）+ 5 窗 IPCW + 离散时间风险 `-RMST` + Jackknife-RMST & KM-`-log(T)`；15 折 `RCT = 0.6584`，与 `v13` Spearman 仅 `0.9293`。
   - **`P12_RBF`（多尺度高斯 RBF 核成对排序 + 参数 LogLogistic/LogNormal AFT）**：`gamma ∈ {0.25, 0.60}` 精确谱预条件 RBF 核 + 双参数 AFT；6 组零样本 LOSO 均分 **`0.6317`**（全场单范式第 3，超过 `P6_v7` 与 `P3_bio6`），与 `v13` Spearman 仅 `0.9485`。
2. **非对称双研究路由（25 折 5×5 自研底座 + Registry 侧 3 目标 `TabPFN v2`）**：
   - **Trial (`STUDYTYPE == 1`，严格 0% PFN，8 范式，单一范式 ≤ 21%)**：
     `P1_fork 4% + P2_trio_tr 6% + P3_bio6 16% + P5_domrec_tr 13% + P8_pct71_tr 21% + P6_v7 16% + P11_LGBM_tr 12% + P12_RBF_tr 12%`（`P5/P8/P11/P12` 均在 `ST=1` 启用队列内 `*_pct` 分位路由）。
   - **Registry (`STUDYTYPE != 1`，10 范式 = 82% 8P 25 折底座 + 14% 3 目标 `TabPFN v2` + 4% `SurvivalPFN v0.1`)**：
     `P1 4.1% + P2_reg 5.7% + P3 14.8% + P5 9.8% + P8 16.4% + P6 13.1% + P11_LGBM 8.2% + P12_RBF 9.9% + P9_SurvPFN 4.0% + P10_TabPFN 14.0%`。

### 2.1 真实 1,146 例数据 15 折 CV + 6 组 LOSO + 600× Bootstrap 对照

| 方案 | `15f all` | `15f rct` | `15f pooled (rct / nonRCT)` | 600× Bootstrap 胜 `v13` | 6 组零样本 LOSO (`nonRCT→RCT`) | `Spearman vs v13` |
|---|---:|---:|---:|---:|---:|---:|
| `v10_ref_Trial` (LB `0.71` #2) | 0.6461 | 0.6649 | `0.6468 (0.6623 / 0.6354)` | — | `0.6340 (0.6579)` | `0.9991` |
| `v13_Trial_6P` (LB **`0.71` #1**) | 0.6466 | 0.6657 | `0.6474 (0.6631 / 0.6359)` | 基准 | `0.6350 (0.6598)` | `1.0000` |
| **`v14_Trial_8P` (D73 8 范式)** | **`0.6469–0.6470`** | **`0.6662–0.6663`** | **`0.6476–0.6477 (0.6634 / 0.6359)`** | **`57.8%–62.8%`** | **`0.6357–0.6358 (0.6614–0.6616)`** | **`0.9968–0.9977`** |

---

## 3. 推送命令与预计耗时

- **预计 Kaggle 离线 CPU 总耗时**：`~56 min`（25 折 8P 自研 `~15.5 min` + `SurvivalPFN` `~13s` + Registry-only 3 目标 `TabPFN v2` `~40 min`，比 `v13` 更快）。

```bash
kaggle kernels push -p kaggle/v14_submission
```
