# Novartis - Breast Cancer Progression Prediction

Kaggle 代码赛 **[Novartis - Breast Cancer Progression Prediction](https://www.kaggle.com/competitions/novartis-breastcancer)** 的本地建模、15 折验证、消融拆解与离线 CPU 提交方案（当前最新迭代：`v4`）。

> 本仓库仅包含建模代码、评估脚本、实验记录与说明文档，**不包含竞赛原始数据**。请从 Kaggle 竞赛页面下载数据后放入 `data/` 目录。

---

## 1. 竞赛背景与评估指标

- **任务**：基于临床基线表（295 列）与 8 张辅助表（`ECG`、`ECOG`、`PriorMED`、`PriorRAD`、`PriorSUR`、`QS1`、`QS2`、`VS`），预测乳腺癌患者的疾病进展风险（预测值越高 = 风险越高 = 进展越早）。
- **核心难点（队列分布漂移）**：
  - 训练集 `train.csv` 共 1,146 名患者，**全部来自 `STUDYTYPE=2`（真实世界登记队列）**，事件率 52.9%（606 例进展，540 例删失）。
  - 测试集同时包含 **`STUDYTYPE=1`（RCT 临床试验队列）** 与 **`STUDYTYPE=2`（登记队列）**，且 `STUDYTYPE=1` 存在字段缺失模式差异与入排标准差异。
- **评估指标**：分层 Harrell's C-index
  $$\text{Score} = 0.5 \times C(\text{STUDYTYPE}=1) + 0.5 \times C(\text{STUDYTYPE}=2)$$
  只在各研究内部计算排序一致性，跨研究绝对尺度不计分。Public LB 占测试集 35%（显示两位小数），Private LB 占 65%。

---

## 2. 实验演进与成绩总览

所有本地版本统一在同一套 **5×3 = 15 折分层交叉验证**（`src/eval_harness.py`）下评估三项指标：
- `CV_all`：全量 1,146 例登记队列 Harrell C；
- `CV_rct_proxy`：498 例符合 RCT 入排特征的代理子集 Harrell C；
- `CV_shifted_stress`：注入缺失列、整表缺失与辅助表稀疏扰动后的抗漂移压力测试 Harrell C。

| 版本 | 核心方案 | 特征数 | CV_all (15-fold) | CV_rct_proxy | CV_shifted_stress | Public LB | 状态 |
|---|---|---:|---:|---:|---:|---:|---|
| **v1** | 基线多树集成（Cox / AFT / Martingale） | 原始+基础聚合 | 0.6271 | 0.6402 | 0.6287 | `0.70` | 已提交 |
| **v2** | Shift-safe 临床核心特征（清洗 98/99 未知码、问卷方向校正、去稀疏噪声） | 85 | 0.6368 | 0.6531 | 0.6384 | — | 本地验证 |
| **v3** | v2 底座 + 特征 Dropout 与 WSQA 抗漂移混合 | 85 | 0.6375 | 0.6536 | 0.6393 | `0.70` | 已提交 |
| **v3 + TabPFN v2** | v3 底座 + 离线 TabPFN v2 多时间窗回归混合（权重 0.50，5 折 CPU） | 85 | 0.6412 *(5-fold)* | 0.6577 *(5-fold)* | 0.6418 *(5-fold)* | `0.70` | 已提交 |
| **v4（最新）** | **`v2(85) + prior + domain`（147 列）+ 四视角生存融合** | **147** | **0.6436** | **0.6623** | **0.6448** | 待提交 | 本地校验通过 |

### 关键发现（我们做过哪些拆解与取舍）

详细 99 组消融见 [`docs/v4_dissection_report.md`](docs/v4_dissection_report.md) 与 [`results/v4_ablation_results.json`](results/v4_ablation_results.json)：

1. **为什么 `v1`、`v3`、`v3 + TabPFN v2` 都在 Public LB 卡在 `0.70`**：
   - `v3` 与 `v2` 的 OOF Spearman 高达 `0.998`，实质是同一排序；TabPFN v2 的 5 折增益（`+0.003`）远小于单侧需要拉开约 `0.02` 才能让两位小数公开分跳档 `0.01` 的门槛。
   - `v3` 丢掉了既往用药类别/治疗设置/用药时间衰减特征（`PriorMED` 的 `PTMEDNAM` 等），也缺少肝转移乘积、复发间隔、内分泌耐药等临床交互特征。
2. **有效增量（保留进 `v4`）**：
   - `+prior`（既往治疗细节）：`CV_rct_proxy` 单独提升 **`+0.0075`**（`CV_all` `-0.0003`，仅盯整体 CV 极易误删）。
   - `+domain`（临床交互特征）：三项指标同步提升 **`+0.0029 / +0.0032 / +0.0031`**。
   - **多目标生存融合**（仅在 `prior + domain` 特征底座上有效）：
     - `0.55 × v3 底座（v2 anchor + C2 dropout/WSQA）`
     - `0.15 × ExtraTrees（Martingale 残差）`
     - `0.15 × RMST pseudo-observation 回归`
     - `0.15 × Discrete-time interval hazard`
   - 最终 `v4` 相比 `v3` 提升 **`+0.0061 / +0.0087 / +0.0054`**，pooled OOF 达 `0.6452`，与 `v3` 的 OOF Spearman 降至 `0.960`（引入了真实新信号）。
3. **无效或负收益项（明确剔除）**：
   - 纵向轨迹斜率 / 晚期变化（`+traj`）：三项全面掉分（`-0.0116 / -0.0147 / -0.0076`）。
   - 稀疏登记编码 / 访视次数（`+sparse`）：三项全面掉分（`-0.0061 / -0.0078 / -0.0084`）。
   - 依赖 Public LB 反解的 `STUDYTYPE` 专用权重：存在过拟合 35% 公开榜风险，`v4` 统一两队列融合权重并在各 `STUDYTYPE` 内做高斯秩标准化。

---

## 3. 目录结构

```text
.
├── README.md                          # 项目总览、实验记录与复现指南
├── requirements.txt                   # Python 依赖（无需 lifelines / GPU）
├── docs/
│   └── v4_dissection_report.md        # v4 差距拆解与消融分析报告
├── kaggle/
│   └── v4_submission/
│       ├── novartis-bc-v4-sub.py      # 最新 v4 自包含离线 Kaggle CPU 提交脚本
│       └── kernel-metadata.json       # Kaggle Kernel 元数据配置
├── src/
│   ├── eval_harness.py                # 15 折分层 CV 与抗漂移压力测试框架
│   ├── v2_clinical.py                 # v2 临床 shift-safe 特征与底座模型
│   ├── v3_domain_shift.py             # v3 Dropout + WSQA 抗漂移配方
│   ├── v4_features.py                 # v4 prior + domain 特征工程模块
│   ├── models_extra.py                # ExtraTrees / RMST / Interval Hazard 模型
│   ├── ablate.py                      # 消融实验运行器
│   ├── v4_model.py                    # v4 本地 15 折完整评估脚本
│   └── make_sim_test.py               # 1,200 行模拟隐藏测试集生成器（smoke test）
└── results/
    ├── results_v1.json                # v1 15 折结果
    ├── results_v2.json                # v2 15 折结果
    ├── results_v3.json                # v3 15 折结果
    ├── results_v4.json                # v4 15 折结果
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

### 本地 15 折评估（v4）

```bash
python src/v4_model.py
```

### 本地 Smoke Test（校验提交脚本）

```bash
# 1) 直接在官方 6 行示例 test.csv 上运行（约 2–3 分钟，纯 CPU）
python kaggle/v4_submission/novartis-bc-v4-sub.py

# 2) 生成 1,200 行含缺失列/缺表扰动的模拟隐藏测试集进行压力校验
python src/make_sim_test.py
```

### Kaggle 离线提交

`kaggle/v4_submission/novartis-bc-v4-sub.py` 为单文件自包含脚本（纯 CPU、无外网依赖、无需 `lifelines`，预计在 Kaggle CPU 上 3–5 分钟跑完并生成 `submission.csv`）：

```bash
kaggle kernels push -p kaggle/v4_submission
```

*(推送前请按需修改 `kaggle/v4_submission/kernel-metadata.json` 中的 `id` 与 `is_private` 字段。)*
