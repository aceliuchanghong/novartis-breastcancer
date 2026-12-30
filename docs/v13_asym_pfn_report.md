# Novartis Breast Cancer — v13 非对称双研究融合与全量诊断报告（v12 LB 0.70 复盘 → 冲刺 `0.72+`）

本报告记录 **`v12_PFN`（ref `60688735`）实测 Public LB = `0.70`（历史 13 次提交第 3，居所有 `0.70` 档最前，略逊 `v10` `0.71` #1 与 `v11` `0.71` #2）** 的 Kaggle 真实日志法医复盘，以及据此设计的 **`v13_Asym`（`kaggle/v13_submission/`）** 非对称双研究方案与诊断日志体系。

---

## 1. `v12_PFN`（ref `60688735`）Kaggle 实测日志法医诊断

`v12_PFN` 在 Kaggle 离线纯 CPU 环境下全部加载成功、零报错（总耗时 `6042.6s`：`P9_SurvPFN` `11.2s`，`P10_TabPFN` `5558.5s`），其 5 折（`seed=42`）真实 OOF 精准锁定了回落至 `0.70` 的根因：

| 模型 / 组合 | `CV_all` (vs 6P) | **`CV_rct` (vs 6P)** | `pooled` (`p_rct`) | `Spearman vs 6P` | v12 权重 (`Reg / Trial`) | 耗时 |
|---|---:|---:|---:|---:|---:|---:|
| **`6P_Base (5f)`** | `0.6451 ± 0.0268` | **`0.6626 ± 0.0217`** | `0.6448` (`0.6576`) | `1.0000` | `75% / 70%` | ~470s (15f) |
| **`P9_SurvPFN (5f)`** | `0.6314` (`-0.0137`) | **`0.6421` (`-0.0205`)** | `0.6310` (`0.6398`, `-0.0178`) | `0.8755` | `10% / 18%` *(Trial 最大权重)* | `11.2s` |
| **`P10_TabPFN (5f)`** | `0.6415` (`-0.0036`) | **`0.6506` (`-0.0120`)** | `0.6408` (`0.6481`, `-0.0095`) | `0.9147` | `15% / 12%` | `5558.5s` |
| `v12_Full_Reg (5f)` | `0.6465` (**`+0.0014`**) | `0.6618` (`-0.0008`) | **`0.6464` (`+0.0016`)** (`0.6576`) | — | `100%` | — |
| `v12_Full_Trial (5f)` | `0.6459` (`+0.0008`) | **`0.6622` (`-0.0004`)** | `0.6459` (`0.6573`, **`-0.0003`**) | — | `100%` | — |

### 核心结论（非对称效应）
1. **Trial 侧（`STUDYTYPE=1`，占 LB 50%）被双 PFN 反向拖累**：`P9_SurvPFN` 与 `P10_TabPFN` 在 `RCT_proxy` 上分别大幅落后 `6P_Base` **`-0.0205`** 与 **`-0.0120`**；`v12` 却在 Trial 侧给了两者合计 `30%` 权重（其中最弱的 `P9_SurvPFN` 占 `18%` 为第一大权重），直接把 `CV_rct` 与 `pooled_rct` 双双拉低，也复现了历史 `v3 + TabPFN v2 (w=0.50)` 本地 CV 涨而 LB 跌的现象。
2. **Registry 侧（`STUDYTYPE=2`，占 LB 50%）获得真实正增益**：`P10_TabPFN` 在 `non-RCT` 子群上反推表现高于 `6P_Base`，叠加低相关性（`Spearman=0.9147`），使 `v12_Full_Reg` 相比 `6P_Base` 实打实提升 **`+0.0016` pooled OOF（`0.6448 → 0.6464`）**。
3. **底层 `6P_Base` 强度已被间接验证**：即便 Trial 侧承受 `30%` 弱模型稀释，`v12` 仍排全部 `0.70` 提交第 1（总第 3，压过 `v7`）。

---

## 2. `v13_Asym` 核心升级（方案 1A：`kaggle/v13_submission/`）

`v13_Asym` 保持 **100% Rule C(13)(c) 合规、零 `lifelines`、离线纯 CPU（`enable_internet: false`, `enable_gpu: false`）**：

1. **严格非对称双研究路由（Trial 绝对零 PFN + Registry 轻量化 PFN 增益）**：
   - **Trial (`STUDYTYPE == 1`)**：**`0% SurvivalPFN`、`0% TabPFN`**，100% 由 **25 折（5×5，`SEEDS=[42, 1024, 2026, 777, 31415]`）** 6 范式正交底座驱动：
     - `P1_fork 10% + P2_trio_tr 14% + P3_bio6 20% + P5_domrec_tr 15% + P8_pct71_tr 21% + P6_v7 20%`（单一范式上限 `21%`，同时加入运行时硬断言验证 `Trial` 最终排序对 PFN 绝对零敏感）。
   - **Registry (`STUDYTYPE != 1`)**：`86%` 25 折 6 范式底座 + **`11% TabPFN v2` + `3% SurvivalPFN v0.1`**：
     - `P1_fork 8.6% + P2_trio_reg 12.0% + P3_bio6 17.2% + P5_domrec 12.1% + P8_pct71 18.9% + P6_v7 17.2% + P9_SurvPFN 3.0% + P10_TabPFN 11.0%`。
2. **轻量化与去偏 `TabPFN v2`（预计耗时从 `93 min` 降至 `~25 min`）**：
   - 剔除 `v12` 中无 IPCW 权重的 4 个时间窗分类器（消除长视野删失偏差），仅保留 4 个全样本无偏生存回归目标（`mart`、`rank`、`-rmst(1095)`、`logt`）；
   - `SurvivalPFN v0.1` 与 `TabPFN v2` 测试推理严格跳过 `STUDYTYPE == 1` 样本，仅在 `STUDYTYPE != 1` 队列内做推理与队列内高斯分位归一化，总运行时间预计 **`~36–40 min`**（比 `v12` 快约 `2.5×` 且自研底座升级至 25 折）。
3. **为 `v14` 设计的 4 块零泄漏诊断日志（同步写入 `sub_report.json`）**：
   - **Block 1 — 无监督覆盖率与分布漂移审计**：`train` vs `test[ST=1]` vs `test[ST=2]` 的 8 张辅助表患者覆盖率、13 个关键临床/动态特征覆盖率与均值、以及 `SAECOUNT/CTCCOUNT/MHCOUNT/CMCOUNT` 中位数尺度差；
   - **Block 2 — 15 折同口径 & 25 折全量 OOF（`ALL / RCT_proxy / non-RCT_proxy`）**：包含同折重建的 `v10_ref_Reg/Trial` 对照、`P8_pct71` 内部 6 个非 Cox 子模型拆解、以及 6 范式 OOF Spearman 相关矩阵；
   - **Block 3 — 5 折 PFN 分目标拆解 & Registry 权重敏感性网格**：`TabPFN` 4 个生存目标（`mart/rank/rmst/logt`）逐项 `all/rct/nonRCT` 与相关性，以及 6 组 Registry 融合配比（`86/11/3`、`90/10/0`、`85/15/0`、`88/8/4`、`95/0/5`、`75/15/10`）零额外算力对照；
   - **Block 4 — 无监督测试集双队列预测一致性诊断**：`ST=1` 上 `v13_Trial` 与 `v10_ref_Trial` 的 Spearman、`P5/P8` 启用队列内 `*_pct` 前后的排序变化、`ST=2` 上 `v13_Reg` 与 `6P_Base/P9/P10` 的 Spearman。

---

## 3. 校验门控与推送命令

- **静态语法、Rule C(13)(c) 合规与权重断言**：`PASS`（`3,041` 行，零违规语义词、零 `QRSINTERV/PRINTERV`、零 `lifelines`，全部权重严格非负且和为 `1.000000`，`W_TRIAL_6P` 零 PFN）。
- **端到端合成冒烟测试（含模拟 `SurvivalPFN`/`TabPFN` 与缺失 `QS2.csv` 扰动）**：`PASS`
  - 确认 PFN 测试推理严格仅传入 `ST != 1` 行（从未接触 `ST == 1`）；
  - 对比有/无 PFN 两次运行：`ST=1 (Trial)` 最大绝对差 **`0.000000000000`**（逐位一致），`ST=2 (Registry)` 正常激活 PFN 融合（`max_abs_diff = 0.1730`）；
  - 确认 6 行极小测试集（`3 ST=1 / 3 ST=2`）与严格 JSON（`allow_nan=False`）输出全部通过。

```bash
kaggle kernels push -p kaggle/v13_submission
```
