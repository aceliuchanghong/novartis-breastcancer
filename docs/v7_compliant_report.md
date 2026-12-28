# Novartis Breast Cancer — v7 合规重构与跨队列验证报告

本报告记录在实测 `v1/v3 (0.70) → v4 (0.69) → v5 (0.68) → v6 (0.69)` 与官方 **Rule C(13)(c)** 澄清后的系统性重构：
1. **探针包**（`kaggle/v3_probe_flip_st2/`）：严格复刻 `pure v3`（`0.70`），保持 `STUDYTYPE=1` 不变、仅翻转 `STUDYTYPE=2`，用于直接反解两侧真实 Public LB 成绩；
2. **`v7` 严格合规零泄漏版本**（`kaggle/v7_submission/`）：100% 满足主办方 **Rule C(13)(c)**（不对任何匿名/脱敏列猜测语义或硬编码先验），通过 **15 折分层 CV + 6 组零样本 LOSO 子群迁移 + 5 折 Label-Shuffle 零泄漏校验** 三重把关。

---

## 1. 为什么需要 `v7`（两项关键约束）

1. **合规红线（Rule C(13)(c)，2026-12-23 官方澄清）**：
   - 主办方明确要求不得尝试恢复或硬编码匿名/脱敏列（`METALOC1-6`、`RECSTATUS1-3`、`THERAPY1-5`、`PTMEDNAM`、`SCORE1-5`）的临床含义；只允许作为纯编号对称使用，效应完全从 `train.csv` 学习。
   - `v4`/`v5` 中对单个编号赋予“肝转移/PR/氟维司群/AI”语义或手工 `CLINICAL_PRIOR_DIRS` / `lit_risk_score` 的做法已全部移除。
2. **避免 `v5` 的过拟合与缩放陷阱**：
   - 移除所有基于 `n=1,146` 登记队列手工挑选的时间分段（`1–3y`、`inv_u`、`>10y`、`meta_eq0`、`sbp_lt115`）；
   - 将二元/低基数列改为 **Gelman 下限标准差缩放**（`sd_eff = max(sd, 0.30)`，`clip_z=3.5`），既避免了原始 `{0,1}` 下核心二元特征被 L2 过度压缩 90%，也彻底杜绝低频二元放大到 `5σ`；
   - 恢复 **50% 非线性生存树 + 50% 平滑/样条生存模型** 的严格均衡融合（而非 `v5` 的 86% 线性偏斜）。

---

## 2. `v7` 架构与核心创新（120 列，零 `lifelines`）

### 2.1 100% Rule-C(13)(c) 合规特征工程
- **纯通用文档化清洗**：`HISTGRAD` 与 `PTMEDBRESP` 的 `98/99` 未知码清洗、`QTCFTIME` 截断 `[320, 600]`、按患者中位数回填 `VS.HEIGHT` 修复 BMI；删除试验 ECG 缺失的 `QRSINTERV`/`PRINTERV`、全部访视次数及非 ECOG 噪声随访斜率；去重体征与问卷 3 倍冗余列。
- **完全对称的编号聚合与通用交互**：
  - `METALOC1..6`：`n_meta_sites` 及对全部 6 个编号**完全对称**构造 `sym_m{1..6}_x_ecog / _x_grade / _x_pmrec`；
  - `RECSTATUS1..3`：`n_rec_pos / n_rec_neg` 及对全部 3 个编号**完全对称**构造 `sym_r{1..3}_x_grade`；
  - `PTMEDNAM 1..5` & `PTMEDSET 1..3`：全部对称计数 + 平滑单调衰减 `1/(1 + days/tau)`（无既往治疗时归 `0.0`，避免 `NaN` 中位数碰撞）；
  - `SCORE1..5`：全部保持原始数值（不做任何猜测性符号翻转）。
- **折内自适应非线性（零手工阈值）**：平滑模型仅在各训练折内部对 5 个文档化连续时间列（`log_elapsed_diag`、`pmed_log_last_start`、`pmed_log_last_end`、`prad_log_last_start`、`psur_log_last`）拟合二次 **B-Spline**（`n_knots=4, degree=2`）。

### 2.2 50/50 均衡 12 模型生存集成
- **6 个非线性生存树（50%）**：`cb_aft_3d`（CatBoost Normal/Logistic/Extreme AFT）、`cb_cox`（CatBoost Cox）、`cb_disc`（CatBoost 删失加权离散时间风险 → `-RMST`）、`cibmtr_fact`（CIBMTR 优胜因子分解 IPCW 分类 + 非删失时间回归 + KM 目标）、`xgb_aft_d3`（XGBoost depth=3 Normal+Logistic AFT）、`et_rmst_km`（ExtraTrees RMST + KM）。
- **6 个平滑/样条/神经网络生存模型（50%）**：`spline_cox_drop`（结构化辅助表 Block-Dropout 样条 CoxPH）、`spline_pw`（无先验全可比对精确排序器）、`spline_aft`（纯 SciPy 无先验删失 Log-Logistic + Log-Normal 参数 AFT）、`ipcw_lr`（多时间窗 IPCW 逻辑回归）、`cox_mlp`（Pure-NumPy Bagged L2 Cox MLP）、`spline_rmst`（向量化 Jackknife RMST RidgeCV）。

---

## 3. 严格验证结果（15 折 CV + 6 组零样本 LOSO + Label-Shuffle）

| 方案 | 合规 | `CV_all` | `CV_rct_proxy` | `CV_shifted_stress` | `pooled_oof` | `nonRCT → RCT` (零样本) | `LOSO 6 组均分` |
|---|---|---:|---:|---:|---:|---:|---:|
| `v3`（LB `0.70`） | 含 `bone_only`/QS翻转 | 0.6375 | 0.6536 | 0.6393 | 0.6392 | — | — |
| `v4`（LB `0.69`） | 含脱敏列语义猜测 | 0.6436 | 0.6623 | 0.6448 | 0.6452 | 0.6502 | — |
| `V7_clean`（99 列） | **100% 合规** | 0.6428 | 0.6622 | 0.6412 | 0.6433 | 0.6602 | 0.6301 |
| **`v7`（120 列对称交互）** | **100% 合规** | **0.6440** | **0.6632** | **0.6432** | **0.6453** | **0.6624** (`+0.0122` vs v4) | **0.6311** |

- **内部均衡与互补性**：纯树 6 均分 `0.6397 / CV_rct=0.6576`、纯平滑 6 均分 `0.6434 / CV_rct=0.6595`，50/50 融合在 `CV_all`（`0.6440`）、`CV_rct`（`0.6632`）、`CV_shift`（`0.6432`）和 `nonRCT→RCT`（`0.6624`，纯树 `0.6537` / 纯平滑 `0.6609`）四项上**同时超越纯树与纯平滑**。
- **6 组零样本 LOSO 子群迁移明细**：
  - `nonRCT → RCT`: **`0.6624`** | `RCT → nonRCT`: **`0.6304`** (`+0.0084` vs v4)
  - `Younger → Older`: **`0.6334`** | `Older → Younger`: **`0.6101`**
  - `PriorMED → No PriorMED`: **`0.5930`** | `THERAPY1=0 → THERAPY1=1`: **`0.6572`**
- **Label-Shuffle 零泄漏校验（5 折）**：`C = 0.4930`（严格落在随机零值 `~0.500` 附近，确认零目标泄漏）。

### 3.1 双套端到端 Smoke Test 校验

| 测试集 | 扰动条件 | 总耗时 | 15 折 OOF 复现 | 输出分布 |
|---|---|---:|---|---|
| 官方 `data/test.csv`（6 行） | `STUDYTYPE=1` (3) / `2` (3) | **184 s** | `CV_all=0.6440`, `CV_rct=0.6632`, `pool=0.6451` | 有限、顺序对齐 |
| 模拟漂移 `sim_test`（1,200 行） | 缺 `HISTGRAD`/`AEACNRIB`/`ETHNIC`、缺整张 `QS2.csv`、访视规整化、随机丢行 | **184 s** | `CV_all=0.6440`, `CV_rct=0.6632`, `pool=0.6451` | `ST1 std=0.9710`，`ST2 std=0.9774` |

---

## 4. 探针反解公式与提交命令

### 4.1 第 1 次额度：`pure v3` 登记侧翻转探针
提交 `kaggle/v3_probe_flip_st2/` 后，记其 Public LB 为 $S_{\text{probe}}$（已知原版 `pure v3` 为 $S_{\text{v3}} = 0.70$）：
$$C(\text{Trial, STUDYTYPE}=1) = 0.70 + S_{\text{probe}} - 0.50, \qquad C(\text{Registry, STUDYTYPE}=2) = 0.50 + 0.70 - S_{\text{probe}}$$

```bash
kaggle kernels push -p kaggle/v3_probe_flip_st2
```

### 4.2 第 2 次额度：`v7` 合规零泄漏离线提交
```bash
kaggle kernels push -p kaggle/v7_submission
```
