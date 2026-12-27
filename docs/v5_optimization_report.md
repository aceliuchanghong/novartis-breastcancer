# Novartis Breast Cancer — v5 优化与鲁棒性验证报告

> [!WARNING]
> **实测 Public LB 复盘（2026-12-27）**：`v5`（ref `60530697`）在 Kaggle 离线运行 101s 且与本地逐字节一致，但 **Public LB 为 `0.68`**，低于此前三次稳定在 **`0.70`** 的 `v1`（`60484219`）、`pure v3`（`60494964`）与 `v3 + TabPFN v2`（`60492794`）。
> 根因排查（已用 2×2 拆解确认，非代码/顺序/符号 Bug）定位到三项问题：
> 1. **同数据集 EDA 选特征泄漏**：`v4_cleaned` 底座仅靠模型修复就能无泄漏达到 `0.6498`（`rho(v4)=0.951`），其余 `+0.012` 增益主要来自基于同一批 `n=1,146` 登记队列生存曲线手工挑出的分段特征（`pmed/rad/sur/ch` 时间段、`meta_eq0`、`sbp_lt115`、`lit_risk_score`、`CLINICAL_PRIOR_DIRS`）；去掉 `inv_u` 后 CV 反而上升（`0.6609 → 0.6620`）。
> 2. **低频二元特征尺度放大**：`prep_rank_gauss` 对唯一值 `≤3` 的列做了 z-score 标准化，将 `er_neg`（`p=1.4%`）、`m_cls3`（`5.8%`）、`meta_eq0`（`4.5%`）、`sbp_lt115`（`6.8%`）放大至 `4.05–5.00σ`，导致 `sbp_lt115` 与 `meta_eq0` 成为模型第 3、第 6 大权重特征。
> 3. **过度偏向线性/平滑模型（86%）**，仅保留 `14%` 树权重并移除了 `XGBoost / LightGBM`。
>
> **下一步**：先提交从未上过 Public LB 的 `v4`（`kaggle/v4_submission/`）作为干净 A/B 基准，随后再决定是否构建零泄漏的 `v5_safe`（`v4_cleaned` + 修复二元缩放 + 均衡树与线性融合）。

本报告总结从 `v4` 升级至 `v5` 的完整诊断、特征工程、模型范式重构、集成优化、统计显著性与 OOD 泛化审计结果。所有本地评估均严格沿用 `src/eval_harness.py` 的同一套 **5×3 = 15 折分层交叉验证** 与指标定义，确保 `v1`–`v5` 完全可比。

---

## 1. 全版本核心成绩对比

| 版本 | 核心方案 | 特征数 | `CV_all` | `CV_rct_proxy` | `CV_shifted_stress` | `pooled_oof` | 胜场 vs `v4` |
|---|---|---:|---:|---:|---:|---:|---:|
| `v1` | 基线多树集成 | 原始+基础聚合 | 0.6271 | 0.6402 | 0.6287 | — | — |
| `v2` | Shift-safe 临床核心特征 | 85 | 0.6368 | 0.6531 | 0.6384 | — | — |
| `v3` | `v2` 底座 + Dropout/WSQA | 85 | 0.6375 | 0.6536 | 0.6393 | — | — |
| `v4` | `v2 + prior + domain` + 四视角融合 | 147 | 0.6436 | 0.6623 | 0.6448 | 0.6452 | 基准 |
| **`v5`** | **多视图特征 + 13 模型 6 范式融合（零 `lifelines`）** | **129 / 66** | **0.6628** (`+0.0192`) | **0.6798** (`+0.0175`) | **0.6590** (`+0.0142`) | **0.6637** (`+0.0185`) | **15 / 15** |

> [!NOTE]
> `v5` 在 `src/v5_model.py` 中对 13 模型 6 范式方案的 15 折训练与验证总耗时仅 **139 秒（约 2.3 分钟，纯 CPU）**；`v5` 完全移除 `lifelines` 依赖，全部生存模型基于 `numpy` / `scipy` / `scikit-learn` / `catboost` 离线实现。

### 2,000 次配对 Bootstrap 显著性检验（`v5` vs `v4`）

| 评估子集 | $\Delta C$ | 95% CI | `P(v5 > v4)` | Spearman $\rho$ |
|---|---:|---:|---:|---:|
| `ALL` (`n=1,146`) | **+0.0185** | `[+0.0091, +0.0279]` | **1.0000** | 0.923 |
| `RCT_PROXY` (`n=498`) | **+0.0164** | `[+0.0022, +0.0312]` | **0.9905** | 0.919 |
| `SHIFTED_STRESS` (`n=1,146`) | **+0.0134** | `[+0.0036, +0.0234]` | **0.9980** | 0.919 |
| `STRICT_TRIAL` (`n=491`) | **+0.0175** | `[+0.0027, +0.0320]` | **0.9925** | 0.918 |

---

## 2. 关键瓶颈定位与核心增益来源

### 2.1 `v4` 的三大瓶颈
1. **严重稀释强模型**：`v4` 内部单个 `c2_cox_ridge` 已有 `0.6429 / 0.6655`，但在融合中被稀释至 ~8.8% 有效权重，同时赋予了有偏 `pairwise_ranker`（仅 `0.6158`）和弱树模型过多权重。
2. **单调复发时间假设错误**：`v4` 的 `d_rc_dx_365` 与 `d_early_relapse` 将新诊断 `<1 年`（`S1095=0.64–0.69`）误判为最高风险，掩盖了真实数据中 **`1–3 年` 倒 U 型复发风险峰值悬崖**（`S1095=0.20–0.25`）。
3. **预处理与空表脆弱性**：`v4` 使用普通标准化并混入大量重尾天数特征，`v4` 的 `build_v2_features` 在 `ECOG` 表为空时会直接触发 `KeyError`，且 `lifelines` 在子群零方差列上会发生 `ConvergenceError`。

### 2.2 `v5` 特征工程（`src/v5_features.py`）
构建三视图（`full=248`、`compact=129`、`ultra=66`），核心增量包括：
- **数据清洗修复**：统一清洗 `HISTGRAD` 的 `98/99` 未知码与 `PTMEDBRESP` 的 `98/99`；`QTCFTIME` 截断至 `[320, 600]` ms；按患者中位数回填 `VS.HEIGHT` 修复随访 BMI；重尾时间差统一压缩为 `log1p(days / 365.25)`。
- **四时间轴倒 U 型复发时钟**：联合 `STAGEINITDAY`、`PriorMED`、`PriorRAD`（区分辅助 vs 姑息）、`PriorSUR` 刻画 `<1y` 新发、`1–3y` 峰值悬崖、`3–5y` 早期复发、`>10y` 超惰性晚发（`clock_mean_4_inv_u` 成为最强单特征，且对单表缺失具备天然冗余）。
- **ESO-ESMO 内分泌耐药与治疗交互**：构造单调耐药等级 `esmo_endo_res_ord`（`S1095: 0.587 → 0.214`）、`Prior_AI × THERAPY1(Fulvestrant)` 纯交互项、诊断至手术/用药间隔与 `THERAPY3` 恢复。
- **转移负荷悬崖与跨表体征复合指标**：显式刻画 `meta_eq0`（0 记录转移灶，`S1095=0.817` vs `0.514` 悬崖）、基线 5 项 PRO 症状复合分 `qs_base_burden`、晚期 `ECOG` 恶化、交叉插补 `ECG.EGHEARTRAT → VS.HRTRATE` 后的休克指数 `shock_comb`、`sbp_mean`/`sbp_lt115` 以及编码密度无关的 `log1p(CMCOUNT) - log1p(MHCOUNT)`。
- **全表空值安全对齐**：`build_v5_views` 显式 `sanitize_inputs` 并在输出前 `reindex` 固定列序，任何辅助表缺失/为空均可无缝推理。

### 2.3 模型重构与 6 范式集成（`src/v5_models.py`）
引入训练折经验 **Rank-Gauss 变换**（`prep_rank_gauss`，缺失映射到 `0.0` 中位点，抗极端值与单调分布漂移），并将 13 个高多样性模型组织为 6 个正交生存范式：

| 范式 | 权重 | 组成模型 | `CV_all` | `CV_rct_proxy` | `CV_shifted_stress` | `pooled_oof` |
|---|---:|---|---:|---:|---:|---:|
| `P1_pairwise` | 0.24 | `pw_prior_ultra` (0.14), `pw_prior_compact` (0.10) | **0.6626** | 0.6766 | **0.6595** | **0.6629** |
| `P2_param_aft` | 0.22 | `aft_loglog_prior_ultra` (0.14), `aft_lognorm_ultra` (0.08) | 0.6608 | **0.6812** | 0.6567 | 0.6618 |
| `P3_cox_ood` | 0.16 | `cox_prior_compact` (0.08), `cox_drop_compact` (0.08) | 0.6618 | 0.6730 | 0.6590 | 0.6621 |
| `P4_ipcw_rmst` | 0.14 | `ipcw_lr_ultra` (0.08), `rmst_rg_ultra` (0.06) | 0.6567 | 0.6752 | 0.6530 | 0.6582 |
| `P5_trees` | 0.14 | `cb_aft_d3_ultra` (0.07), `disc_cb_compact` (0.04), `rmst_et_compact` (0.03) | 0.6554 | 0.6645 | 0.6528 | 0.6566 |
| `P6_nn_kernel` | 0.10 | `cox_mlp_ultra` (0.05), `svr_multi_rg_ultra` (0.05) | 0.6579 | 0.6754 | 0.6538 | 0.6595 |

---

## 3. OOD 泛化与逐表缺失鲁棒性审计

结果保存在 [`results/v5_ood_audit.json`](../results/v5_ood_audit.json)。**13/13 全部压力场景 `v5` 均大幅胜出 `v4`（`+0.0137` 至 `+0.0400`）**：

### 3.1 Leave-One-Table-Out（5 折 CV，测试时整表清空）

| 测试时缺失表 | `v4` | `v5` | $\Delta$ |
|---|---:|---:|---:|
| `CLEAN`（无缺失基准） | 0.6442 | **0.6632** | `+0.0190` |
| `drop ECOG` | 0.6418 | **0.6561** | `+0.0142` |
| `drop VS` | 0.6433 | **0.6595** | `+0.0161` |
| `drop ECG` | 0.6445 | **0.6633** | `+0.0187` |
| `drop QS1+QS2` | 0.6422 | **0.6612** | `+0.0190` |
| `drop PriorMED` | 0.6293 | **0.6545** | **`+0.0252`** |
| `drop PriorRAD` | 0.6432 | **0.6611** | `+0.0179` |
| `drop PriorSUR` | 0.6388 | **0.6603** | **`+0.0214`** |

### 3.2 Subgroup-Swap 零样本跨队列迁移（最严苛 OOD 检验）

| 训练子群 → 测试子群 | `n_tr / n_te` | `v4` | `v5` | $\Delta$ |
|---|---:|---:|---:|---:|
| **`nonRCT → RCT`** *(模拟登记→试验)* | `648 / 498` | 0.6502 | **0.6763** | **`+0.0261`** |
| `RCT → nonRCT` | `498 / 648` | 0.6220 | **0.6527** | **`+0.0307`** |
| `Older(>=4) → Younger(<=3)` | `439 / 707` | 0.6085 | **0.6485** | **`+0.0400`** |
| `Younger(<=3) → Older(>=4)` | `707 / 439` | 0.6351 | **0.6488** | `+0.0137` |
| `AI(T2) → Fulv(T1)` | `861 / 238` | 0.6564 | **0.6763** | **`+0.0199`** |

---

## 4. 否决项（避免过拟合）
- **稀疏编码展开**（`CMATC_*` / `MHHLG_*` / `MHSOC_*`）：三项指标同步下降（`-0.0005` 至 `-0.0018`），已剔除。
- **全连续列 `WSQA`**：强行将测试分布拉向训练分位数会扭曲真实队列边际，已用折内 `prep_rank_gauss` + 结构化 `Block-Dropout` 替代。

---

## 5. 离线提交脚本 Smoke Test 校验

已对单文件自包含离线 CPU 脚本 `kaggle/v5_submission/novartis-bc-v5-sub.py`（零 `lifelines`、无外网依赖）完成双套端到端校验：

| 测试集 | 扰动条件 | 总耗时 | 15 折 OOF 复现 | 输出校验 |
|---|---|---:|---|---|
| 官方 `data/test.csv`（6 行） | `STUDYTYPE=1` (3) / `2` (3) | **140 s** | `CV_all=0.6628`, `CV_rct=0.6798`, `pool=0.6638` | 通过，有限且顺序对齐 |
| 模拟漂移 `sim_test`（1,200 行） | 删除 `HISTGRAD`/`AEACNRIB`/`ETHNIC`、删除整张 `QS2.csv`、访视规整化、随机丢弃 8% 患者辅助表行 | **151 s** | `CV_all=0.6628`, `CV_rct=0.6798`, `pool=0.6638` | 通过，`ST1 std=0.9603`，`ST2 std=0.9676` |

---

## 6. 复现与提交

```bash
# 本地 15 折完整评估（输出 results/results_v5.json）
python3 src/v5_model.py

# 官方 6 行 test.csv Smoke Test
python3 kaggle/v5_submission/novartis-bc-v5-sub.py

# 1,200 行模拟漂移隐藏测试集压力校验
python3 src/make_sim_test.py
NBC_DATA=sim_test python3 kaggle/v5_submission/novartis-bc-v5-sub.py

# 推送 Kaggle 离线 CPU Kernel
kaggle kernels push -p kaggle/v5_submission
```
