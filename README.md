# Novartis - Breast Cancer Progression Prediction

Kaggle 代码赛 **[Novartis - Breast Cancer Progression Prediction](https://www.kaggle.com/competitions/novartis-breastcancer)** 的本地建模、验证、消融拆解与离线 CPU 提交方案（当前最新迭代：`v14_Asym_8P`）。

> 本仓库仅包含建模代码、评估脚本、实验记录与说明文档，**不包含竞赛原始数据**。请从 Kaggle 竞赛页面下载数据后放入 `data/` 目录。

---

## 1. 竞赛背景与评估指标

- **任务**：基于临床基线表（295 列）与 8 张辅助表（`ECG`、`ECOG`、`PriorMED`、`PriorRAD`、`PriorSUR`、`QS1`、`QS2`、`VS`），预测乳腺癌患者的疾病进展风险（预测值越高 = 风险越高 = 进展越早）。
- **核心难点（队列分布漂移）**：
  - 训练集 `train.csv` 共 1,146 名患者，**全部来自 `STUDYTYPE=2`（真实世界登记队列）**，事件率 52.9%（606 例进展，540 例删失）。
  - 测试集同时包含 **`STUDYTYPE=1`（RCT 临床试验队列，`~346` 例）** 与 **`STUDYTYPE=2`（登记队列，`~574` 例）**，且 `STUDYTYPE=1` 存在字段缺失模式差异与入排标准差异（Public LB 仅含约 `121` 名试验患者）。
- **评估指标**：分层 Harrell's C-index
  $$\text{Score} = 0.5 \times C(\text{STUDYTYPE}=1) + 0.5 \times C(\text{STUDYTYPE}=2)$$
  只在各研究内部计算排序一致性，跨研究绝对尺度不计分。Public LB 占测试集 35%（显示两位小数），Private LB 占 65%。

---

## 2. 实验演进与成绩总览

所有本地版本统一在同一套 **5×3 = 15 折分层交叉验证**（`src/eval_harness.py`）下评估三项指标（`v8`/`v9` 同时报告同口径 15 折与提交版 5×5 = 25 折）：
- `CV_all`：全量 1,146 例登记队列 Harrell C；
- `CV_rct_proxy`：498 例符合 RCT 入排特征的代理子集 Harrell C；
- `CV_shifted_stress`：注入缺失列、整表缺失与辅助表稀疏扰动后的抗漂移压力测试 Harrell C。

| 版本 | 核心方案 | 特征数 | CV_all (15-fold) | CV_rct_proxy | CV_shifted_stress | Public LB（实测） | 状态 / 提交 Ref |
|---|---|---:|---:|---:|---:|---:|---|
| **v1** | 基线多树集成（Cox / AFT / Martingale） | 原始+基础聚合 | 0.6271 *(提交版 5 折 0.6216)* | 0.6402 | 0.6287 | **`0.70`** *(第 6)* | `60484219` · 12-26 14:28 |
| **v2** | Shift-safe 临床核心特征（清洗 98/99 未知码、问卷方向校正、去稀疏噪声） | 85 | 0.6368 | 0.6531 | 0.6384 | 未提交 | 本地验证 |
| **v3** | v2 底座 + 特征 Dropout 与 WSQA 抗漂移混合 | 85 | 0.6375 | 0.6536 *(Kaggle 版 0.6545)* | 0.6393 | **`0.70`** *(第 4)* | `60494964` · 12-26 18:36 |
| **v3 + TabPFN v2** | v3 底座 + 离线 TabPFN v2 多时间窗回归混合（权重 0.50，5 折 CPU） | 85 | 0.6412 *(5-fold)* | 0.6577 *(5-fold)* | 0.6418 *(5-fold)* | **`0.70`** *(第 7)* | `60492794` · 12-26 17:48 |
| **v4** | `v2(85) + prior + domain`（147 列）+ 四视角生存融合 | 147 | 0.6436 *(Kaggle 版 0.6437, pooled 0.6451)* | 0.6623 *(Kaggle 版 0.6625)* | 0.6448 | **`0.69`** | `60531803` · 12-27 10:35（LB 低于 v3） |
| **v5** | 多视图清洗特征（129/66 列）+ 13 模型 6 范式融合（零 `lifelines`） | 129 / 66 | 0.6628 *(pooled 0.6638)* | 0.6798 | 0.6590 | **`0.68`** | `60530697` · 12-27 10:05（LB 回落，过拟合复盘） |
| **v6 (minimal)** | 方案 A 反向验证：76 列极简跨队列不变临床核心 + 64% GBDT 树 + 36% L2 线性 | 76 | 0.6219 *(pooled 0.6234)* | 0.6281 | 0.6235 | **`0.69`** | `60533187` · 12-27 11:18（回升追平 v4，未破 0.70） |
| **v3 probe (flip ST2)** | 精确复刻 `pure v3`（`ST=1` 不变，`ST=2` 取反） | 85 | 0.6375 *(未翻转)* | 0.6544 *(C2)* | 0.6393 | **`0.54`** | `60594225` · 12-28 12:12（反解 `ST1≈0.74 / ST2≈0.66`） |
| **v7（合规）** | 100% Rule C(13)(c) 合规零泄漏：120 列去重对称特征 + 折内 B-Spline + Floor-SD + 50/50 12 模型 | 120 | 0.6440 *(pooled 0.6451)* | 0.6632 *(Kaggle 0.6633)* | 0.6432 | **`0.70`** *(第 3)* | `60594232` · 12-28 12:12 |
| **v8（双视图协议去噪）** | 剔除 13 协议列（`S2=107`）及全部 `QS`/低信号列（`S5=90`）+ 25 折 | 107 / 90 | 0.6467 *(25折 0.6474)* | 0.6667 *(25折 0.6634)* | 0.6445 | **`0.70`** *(第 8/垫底)* | `60600097` · 12-28 14:42（误删 `QS`/`ECG`/`pmed_prior_resp`） |
| **v9（双研究 Poly2）** | 100% 合规：恢复 `QS`/`ECG` + `visit=0.60, sparse=0.30` + Poly2 RKHS + Trial WSQA，25 折 | 123 / 334 | 0.6485 / 0.6496 *(25折 0.6497)* | 0.6688 / 0.6682 *(25折 0.6653)* | 0.6464 / 0.6477 | **`0.70`** *(第 5)* | `60635759` · 12-29 08:06（WSQA 零膨胀与 `visit=0.60` 拖累） |
| **v10（五范式正交）** | 100% Rule C(13)(c) 合规：`P1 10% + P2 15% + P3 25% + P5 25% + P6 25%` + 无 WSQA 双研究路由 + 精确 RKHS 谱预条件，15 折 | 5 视图（68–491 列） | 0.6463 / 0.6462 *(pooled 0.6473 / 0.6471)* | 0.6651 / 0.6655 | 0.6449 / 0.6448 | **`0.71`** *(历史第 1)* | **`60645251`**（突破 `0.70`，`#2317→#1920`, **+397 名**） |
| **v11（Shift-Pure 五范式）** | 100% 合规：新增 `P8_shift_pure`（79 列零 `*_pct` + 5 非 Cox 目标）+ 移除 `P1_fork`，Trial `45/20/15/10/10` / Reg `35/25/15/10/15`，15 折 | 5 视图（79–491 列） | 0.6487 / 0.6492 *(pooled 0.6494 / 0.6499)* | 0.6658 / 0.6669 *(pooled 0.6637 / 0.6642)* | 0.6458 / 0.6459 | **`0.71`** *(历史第 2)* | **`60653348`**（`#1933/4705`，略低于 `v10`） |
| **v12_PFN（八范式预训练基座）** | 100% 合规·离线 CPU：恢复 `P1_fork` + `P8_pct71` + 离线 `SurvivalPFN v0.1`（Reg 10% / Trial 18%）+ `TabPFN v2`（Reg 15% / Trial 12%），15 折 + 5 折 PFN | 7 视图 + `D70_pfn` | 0.6467 / 0.6466 *(5f 8P `0.6465 / 0.6459`)* | 0.6658 *(5f 8P `0.6618 / 0.6622`)* | 0.6455 / 0.6456 | **`0.70`** *(历史第 3)* | `60688735`（`P9/P10` 在 RCT 分别 `-0.0205/-0.0120` 拖累 Trial；Registry 侧 `+0.0016`） |
| **v13_Asym（非对称双研究 25 折）** | 100% 合规·离线 CPU：Trial 侧严格 0% PFN（25 折 6P `10/14/20/15/21/20`）；Registry 侧 `86%` 6P + `11%` 4 目标 `TabPFN v2` + `3% SurvivalPFN v0.1` | 7 视图 + `D70_pfn` | `0.6466` *(25f pool `0.6482 / 0.6480`)* | `0.6615` *(25f pool `0.6621`)* | — | **`0.71`** *(历史第 1)* | **个人最佳（压过 `v10/v11`，`#2064→#1873`, +191 名）** |
| **v14_Asym_8P（最新·八/十范式 25 折）** | **100% Rule C(13)(c) 合规·离线 CPU**：新增两大正交范式 **`P11_LGBM`**（叶生长精确 Cox + IPCW + 离散风险 + RMST/LogT）与 **`P12_RBF`**（多尺度 RBF 核成对排序 + 参数 AFT）独占 `D73`（+2 个 100% 覆盖同向特征），Trial 0% PFN 8P（降配 `P1/P2` 至 `4%/6%`）；Registry `82%` 8P + `14%` 去 `mart` 3 目标 `TabPFN v2` + `4% SurvivalPFN` | **8 视图 + `D73` + `D70_pfn`** | **`0.6470`** *(15f pool `0.6477`)* | **`0.6663`** *(15f pool `0.6634`)* | — | 待提交 *(预计 `~56 min`)* | **LOSO `0.6358` (`nonRCT→RCT 0.6616`) · 600× Bootstrap 胜 `v13` `58%–63%` · Shuffle & Smoke PASS** |

### 关键复盘与 `v14_Asym_8P` 核心升级

详细分析见 [`docs/v14_asym_8p_report.md`](docs/v14_asym_8p_report.md)（历史记录见 [`docs/v13_asym_pfn_report.md`](docs/v13_asym_pfn_report.md)、[`docs/v12_pfn_8p_report.md`](docs/v12_pfn_8p_report.md)、[`docs/v11_shift_pure_5p_report.md`](docs/v11_shift_pure_5p_report.md)、[`docs/v10_orthogonal_5p_report.md`](docs/v10_orthogonal_5p_report.md)、[`docs/v9_two_study_poly2_report.md`](docs/v9_two_study_poly2_report.md)、[`docs/v8_protocol_pruned_report.md`](docs/v8_protocol_pruned_report.md)、[`docs/v7_compliant_report.md`](docs/v7_compliant_report.md)、[`docs/v5_optimization_report.md`](docs/v5_optimization_report.md) 与 [`docs/v4_dissection_report.md`](docs/v4_dissection_report.md)）：

1. **`v13_Asym` 登顶历史第 1（`0.71`，`#1873 / 5013`）**：验证了 Trial 侧 `0% PFN` + Registry 侧轻量化 PFN 路由的正确性；但日志显示 `v13_Trial_6P` 仍被 `P1/P2`（24% 权重）稀释且与 `v10` 相关高达 `0.9991`，同时 `TabPFN_mart`（`0.6315`）拖累了 `TabPFN v2`；
2. **`v14_Asym_8P` 打破同质化并双侧提质**：引入叶生长 **`P11_LGBM`**（15 折 `RCT=0.6584`，`sp=0.9293`）与多尺度高斯核 **`P12_RBF`**（6 组 LOSO `0.6317`，`sp=0.9485`）独占 `D73`（新增 `pm_sum_dur_over_dx` 与 `pm_prog_rec_730`），Trial 降配 `P1/P2` 至 `4%/6%`，Registry 剔除 `TabPFN_mart` 仅留 3 强无偏目标（`rank / rmst / logt`）并配比 `82/14/4`，兼顾更强 OOF 与更短耗时（`~56 min`）。

---

## 3. 目录结构

```text
.
├── README.md                          # 项目总览、实验记录与复现指南
├── requirements.txt                   # Python 依赖（无需 lifelines / GPU）
├── docs/
│   ├── v4_dissection_report.md        # v4 差距拆解与消融分析报告
│   ├── v5_optimization_report.md      # v5 优化、Bootstrap 与 LB 0.68 复盘报告
│   ├── v7_compliant_report.md         # v7 Rule-C(13)(c) 合规重构与 LOSO 报告
│   ├── v8_protocol_pruned_report.md   # v8 双视图协议去噪与探针反解报告
│   ├── v9_two_study_poly2_report.md   # v9 双研究分头、Block-Prior Poly2 与 v8 复盘报告
│   ├── v10_orthogonal_5p_report.md    # v10 五范式正交合规集成与 v9 根因复盘报告
│   ├── v11_shift_pure_5p_report.md    # v11 Shift-Pure 五范式报告（实测 LB 0.71, #3）
│   ├── v12_pfn_8p_report.md           # v12_PFN 八范式预训练基座融合报告（实测 LB 0.70, #4）
│   ├── v13_asym_pfn_report.md         # v13_Asym 非对称双研究 25 折报告（实测 LB 0.71, #1）
│   └── v14_asym_8p_report.md          # v14_Asym_8P 八/十范式 25 折突破报告
├── kaggle/
│   ├── v3_probe_flip_st2/             # pure v3 登记侧翻转探针（已实测 LB 0.54）
│   ├── v4_submission/                 # 历史 v4 离线提交脚本
│   ├── v5_submission/                 # 历史 v5 离线提交脚本
│   ├── v6_submission/                 # 历史 v6 极简反向验证提交脚本
│   ├── v7_submission/                 # 历史 v7 合规提交脚本（实测 LB 0.70, #5）
│   ├── v8_submission/                 # 历史 v8 双视图协议去噪提交脚本（实测 LB 0.70, #10）
│   ├── v9_submission/                 # 历史 v9 双研究 Poly2 提交脚本（实测 LB 0.70, #7）
│   ├── v10_submission/                # 历史 v10 五范式正交提交脚本（实测 LB 0.71, #2）
│   ├── v11_submission/                # 历史 v11 Shift-Pure 提交脚本（实测 LB 0.71, #3）
│   ├── v12_submission/                # 历史 v12_PFN 八范式提交脚本（实测 LB 0.70, #4）
│   ├── v13_submission/                # 历史最优 v13_Asym 提交脚本（实测 LB 0.71, #1）
│   └── v14_submission/
│       ├── novartis-bc-v14-sub.py     # 最新 v14_Asym_8P 离线提交脚本（Trial 8P 0% PFN / Reg 10P 3T TabPFN）
│       └── kernel-metadata.json       # Kaggle Kernel 元数据（挂载两个离线数据集与 TabPFN v2 模型）
├── src/
│   ├── eval_harness.py                # 15 折分层 CV 与抗漂移压力测试框架
│   ├── v2_clinical.py                 # v2 临床 shift-safe 特征与底座模型
│   ├── v3_domain_shift.py             # v3 Dropout + WSQA 抗漂移配方
│   ├── v4_features.py                 # v4 prior + domain 特征工程模块
│   ├── models_extra.py                # ExtraTrees / RMST / Interval Hazard 模型
│   ├── ablate.py                      # 消融实验运行器
│   ├── v4_model.py                    # v4 本地 15 折完整评估脚本
│   ├── v5_features.py                 # v5 多视图清洗特征工程
│   ├── v5_models.py                   # v5 13 模型 6 范式生存模型库
│   ├── v5_model.py                    # v5 本地 15 折完整评估脚本
│   └── make_sim_test.py               # 1,200 行模拟隐藏测试集生成器（smoke test）
└── results/
    ├── results_v1.json                # v1 15 折结果
    ├── results_v2.json                # v2 15 折结果
    ├── results_v3.json                # v3 15 折结果
    ├── results_v4.json                # v4 15 折结果
    ├── results_v5.json                # v5 15 折与 Bootstrap 结果
    ├── v5_ood_audit.json              # v5 vs v4 逐表缺失与子群互换 OOD 审计
    └── v4_ablation_results.json       # 99 组消融实验明细
```

---

## 4. 快速开始与复现

### 环境安装

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 准备数据

将 Kaggle 竞赛数据解压至仓库根目录的 `data/` 下：

```text
data/
├── train.csv
├── test.csv
├── train/   # ECG.csv, ECOG.csv, PriorMED.csv, PriorRAD.csv, PriorSUR.csv, QS1.csv, QS2.csv, VS.csv
└── test/    # 同上 8 张辅助表
```

### 本地 Smoke Test（校验 `v14_Asym_8P` 提交脚本）

```bash
# 1) 在官方 6 行示例 test.csv 上运行（本地无 PFN 挂载时自动回退 8 范式 25 折底座）
python3 kaggle/v14_submission/novartis-bc-v14-sub.py

# 2) 生成 1,200 行含缺失列/缺 QS2.csv 扰动的模拟隐藏测试集进行压力校验
python3 src/make_sim_test.py
NBC_DATA=sim_test python3 kaggle/v14_submission/novartis-bc-v14-sub.py
```

### Kaggle 离线提交（`v14_Asym_8P`）

`kaggle/v14_submission/novartis-bc-v14-sub.py` 为单文件自包含离线 CPU 脚本（零外网、零 `lifelines`），通过 `kaggle/v14_submission/kernel-metadata.json` 自动挂载 `leoprovorov/survivalpfn-v01-offline`、`prvsiyan/tabpfn-offline-wheels` 与 `prior-labsai/tabpfn-v2-models/other/default/1` 激活 Registry 侧 3 目标 `TabPFN v2` + `SurvivalPFN v0.1`（Trial 侧严格保持 0% PFN 纯 8 范式）：

```bash
kaggle kernels push -p kaggle/v14_submission
```
