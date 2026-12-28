# Novartis - Breast Cancer Progression Prediction

Kaggle 代码赛 **[Novartis - Breast Cancer Progression Prediction](https://www.kaggle.com/competitions/novartis-breastcancer)** 的本地建模、验证、消融拆解与离线 CPU 提交方案（当前最新迭代：`v9`）。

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
| **v1** | 基线多树集成（Cox / AFT / Martingale） | 原始+基础聚合 | 0.6271 *(提交版 5 折 0.6216)* | 0.6402 | 0.6287 | **`0.70`** | `60484219` · 12-26 14:28 |
| **v2** | Shift-safe 临床核心特征（清洗 98/99 未知码、问卷方向校正、去稀疏噪声） | 85 | 0.6368 | 0.6531 | 0.6384 | 未提交 | 本地验证 |
| **v3** | v2 底座 + 特征 Dropout 与 WSQA 抗漂移混合 | 85 | 0.6375 | 0.6536 *(Kaggle 版 0.6545)* | 0.6393 | **`0.70`** | `60494964` · 12-26 18:36 |
| **v3 + TabPFN v2** | v3 底座 + 离线 TabPFN v2 多时间窗回归混合（权重 0.50，5 折 CPU） | 85 | 0.6412 *(5-fold)* | 0.6577 *(5-fold)* | 0.6418 *(5-fold)* | **`0.70`** | `60492794` · 12-26 17:48 |
| **v4** | `v2(85) + prior + domain`（147 列）+ 四视角生存融合 | 147 | 0.6436 *(Kaggle 版 0.6437, pooled 0.6451)* | 0.6623 *(Kaggle 版 0.6625)* | 0.6448 | **`0.69`** | `60531803` · 12-27 10:35（LB 低于 v3） |
| **v5** | 多视图清洗特征（129/66 列）+ 13 模型 6 范式融合（零 `lifelines`） | 129 / 66 | 0.6628 *(pooled 0.6638)* | 0.6798 | 0.6590 | **`0.68`** | `60530697` · 12-27 10:05（LB 回落，过拟合复盘） |
| **v6 (minimal)** | 方案 A 反向验证：76 列极简跨队列不变临床核心 + 64% GBDT 树 + 36% L2 线性 | 76 | 0.6219 *(pooled 0.6234)* | 0.6281 | 0.6235 | **`0.69`** | `60533187` · 12-27 11:18（回升追平 v4，未破 0.70） |
| **v3 probe (flip ST2)** | 精确复刻 `pure v3`（`ST=1` 不变，`ST=2` 取反） | 85 | 0.6375 *(未翻转)* | 0.6544 *(C2)* | 0.6393 | **`0.54`** | `60594225` · 12-28 12:12（反解 `ST1≈0.74 / ST2≈0.66`） |
| **v7（合规）** | 100% Rule C(13)(c) 合规零泄漏：120 列去重对称特征 + 折内 B-Spline + Floor-SD + 50/50 12 模型 | 120 | 0.6440 *(pooled 0.6451)* | 0.6632 *(Kaggle 0.6633)* | 0.6432 | **`0.70`** *(历史第 1)* | `60594232` · 12-28 12:12（排名 `#2306→#2194`） |
| **v8（双视图协议去噪）** | 剔除 13 协议列（`S2=107`）及全部 `QS`/低信号列（`S5=90`）+ 25 折 | 107 / 90 | 0.6467 *(25折 0.6474)* | 0.6667 *(25折 0.6634)* | 0.6445 | **`0.70`** *(第 5/垫底)* | `60600097` · 12-28 14:42（误删 `QS`/`ECG`/`pmed_prior_resp`） |
| **v9（最新·合规双研究分头）** | **100% Rule C(13)(c) 合规**：恢复 `QS`/`pmed_prior_resp`/`ECG` + 官方 QoL 综合 + 5 个 `same_dir` 在治 ECG 动态 + **各向异性块先验（`visit=0.60, sparse=0.30`）+ 中心化 `Poly2`/`GapPoly2` RKHS** + 多库 50/50 树 + **Trial 50% WSQA / Reg 70/30 `reg_sp` 分头，25 折** | **123 / 334** | **0.6485 / 0.6496** *(25折 **0.6497**, pool **0.6511**)* | **0.6688 / 0.6682** *(25折 **0.6653**, pool **0.6672**)* | **0.6464 / 0.6477** | 待提交 | **LOSO 0.6377 / 0.6379 · 胜 `v7` 98%/96%** |

### 关键复盘与 `v9` 核心突破

详细分析见 [`docs/v9_two_study_poly2_report.md`](docs/v9_two_study_poly2_report.md)（历史记录见 [`docs/v8_protocol_pruned_report.md`](docs/v8_protocol_pruned_report.md)、[`docs/v7_compliant_report.md`](docs/v7_compliant_report.md)、[`docs/v5_optimization_report.md`](docs/v5_optimization_report.md) 与 [`docs/v4_dissection_report.md`](docs/v4_dissection_report.md)）：

1. **`v8`（`0.70` 档最后）根因**：硬删 `QS1/QS2`、`pmed_prior_resp`（全队列与 RCT/nonRCT 均方向一致）、`ECG` 与 `CM/SAE/AE` 损害了核心跨队列排序信号；
2. **`v9` 软正则 + 双研究分头 + 二次核**：
   - 保留并增强生物学信号（官方文档 EORTC QoL 综合 `C_all=0.5464` + 5 个 `same_dir=True` 在治 `ECG` 药效动态 `QTINTERV_delta C_rct=0.5665` / `QTCFTIME_delta C_rct=0.5484` / `EGHEARTRAT_delta C_all=0.4556`）；
   - 以 **各向异性块先验（`visit_scale=0.60, sparse_scale=0.30`）+ 中心化 `Poly2` / `GapPoly2` RKHS** 替代硬删列，同折配对 Bootstrap 胜 `v7` **`98%`（`CV_all`）/ `96%`（`CV_rct`）**，6 组零样本 LOSO 从 `0.6311` 跃升至 **`0.6377 / 0.6379`**，Label-Shuffle 零泄漏（Trial `0.5139` / Reg `0.5149`）。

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
│   └── v9_two_study_poly2_report.md   # v9 双研究分头、Block-Prior Poly2 与 v8 复盘报告
├── kaggle/
│   ├── v3_probe_flip_st2/             # pure v3 登记侧翻转探针（已实测 LB 0.54）
│   ├── v4_submission/                 # 历史 v4 离线提交脚本
│   ├── v5_submission/                 # 历史 v5 离线提交脚本
│   ├── v6_submission/                 # 历史 v6 极简反向验证提交脚本
│   ├── v7_submission/                 # 历史最优 v7 合规提交脚本（实测 LB 0.70, #2194）
│   ├── v8_submission/                 # 历史 v8 双视图协议去噪提交脚本（实测 LB 0.70, #5）
│   └── v9_submission/
│       ├── novartis-bc-v9-sub.py      # 最新 v9 双研究分头 Block-Prior Poly2 25 折提交脚本
│       └── kernel-metadata.json       # Kaggle Kernel 元数据配置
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

### 本地 Smoke Test（校验 `v9` 提交脚本）

```bash
# 1) 直接在官方 6 行示例 test.csv 上运行（25 折纯 CPU，约 5.5 分钟）
python3 kaggle/v9_submission/novartis-bc-v9-sub.py

# 2) 生成 1,200 行含缺失列/缺表扰动的模拟隐藏测试集进行压力校验（自动开启 ST=1 WSQA）
python3 src/make_sim_test.py
NBC_DATA=sim_test python3 kaggle/v9_submission/novartis-bc-v9-sub.py
```

### Kaggle 离线提交（`v9`）

`kaggle/v9_submission/novartis-bc-v9-sub.py` 为单文件自包含脚本（纯 CPU、无外网依赖、无需 `xgboost` / `lifelines`，预计在 Kaggle CPU 上 5–7 分钟跑完并生成 `submission.csv`）：

```bash
kaggle kernels push -p kaggle/v9_submission
```

*(推送前请按需修改 `kaggle/v9_submission/kernel-metadata.json` 中的 `id` 与 `is_private` 字段。)*
