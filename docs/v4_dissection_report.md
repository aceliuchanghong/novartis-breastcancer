# Novartis BC v4：0.72–0.73 差距拆解与本地验证

全程本地。没有推送 Kaggle，也没有提交竞赛。

## 结论

v4 在同一套 15 折上三项都高于 v3：

| 版本 | CV_all | CV_rct_proxy | CV_shifted_stress | 相对 v3 |
|---|---:|---:|---:|---|
| v1 | 0.6271 | 0.6402 | 0.6287 | -0.0103 / -0.0134 / -0.0106 |
| v2 | 0.6368 | 0.6531 | 0.6384 | -0.0007 / -0.0005 / -0.0010 |
| v3 | 0.6375 | 0.6536 | 0.6393 | 基准 |
| v4 仅特征 prior+domain | 0.6399 | 0.6615 | 0.6419 | +0.0025 / +0.0079 / +0.0026 |
| **v4** | **0.6436** | **0.6623** | **0.6448** | **+0.0061 / +0.0087 / +0.0054** |

v4 定义：

- 特征：v2 的 85 个 shift-safe 特征 + prior 既往治疗细节 + domain 临床交互，去常数/重复列后 147 列。
- 底座：v3 recipe，0.5·G(v2 anchor) + 0.5·G(C2 dropout+WSQA)。
- 融合：0.55·G(底座) + 0.15·G(ExtraTrees martingale) + 0.15·G(RMST pseudo) + 0.15·G(interval hazard)。
- 两个 STUDYTYPE 用同一套融合。

OOF Spearman：v4 vs v3 = 0.960，v4 vs v1 = 0.904，v3 vs v2 = 0.998。

本地增益大约 +0.006，公开榜只有两位小数。这不能保证从 0.70 升到 0.72。

## 为什么三次提交都是 Public LB 0.70

评分是两个研究内 Harrell C 的平均：一半来自 STUDYTYPE=1 试验队列，一半来自 STUDYTYPE=2 登记队列。跨研究的排序不计入。公开 notebook 用“把登记队列顺序反过来再交一次”拆开自己的分数：大约 0.71 的提交对应登记侧约 0.66、试验侧约 0.76。一侧变化 0.02，公开分才动 0.01。

我们三次提交在本地几乎是同一个排序：

- v2 与 v3 的 OOF Spearman 是 0.998。v3 的 dropout / WSQA 相对 v2 只动了约 +0.0007。
- TabPFN v2 的 5 折增益约 +0.003，远小于折间标准差约 0.02，也小于公开分跳一档所需的幅度。
- v3 丢掉了公开 0.71–0.73 方案保留的既往用药类别、治疗设置和用药时间衰减（PriorMED 的 PTMEDNAM 等）。单独加回 prior 后，CV_rct_proxy +0.0075，但 CV_all -0.0003，所以只看整体 CV 会漏掉它。
- domain 交互（肝转移乘积、复发时间、内分泌耐药）三项都涨，约 +0.003。
- 纵向轨迹和 263 个稀疏登记编码在本地明显掉分，不是缺口来源。
- 公开 0.72–0.73 还按研究分别融合，并加入 ExtraTrees、区间风险、horizon、pairwise 等不同目标。部分 0.73 权重是用公开榜分数反解的，作者自己也提示可能过拟合公开的约 35% 测试患者。
- 公开复盘认为 0.70 到 0.71 主要来自登记侧，试验侧一直在 0.76 附近。所以“差距主要在 STUDYTYPE=1”只对了一部分：prior 细节确实更帮 RCT 代理集，但公开证据并不支持试验侧是唯一分水岭。

我们没有做反向登记探针，因此无法把我们自己的 0.70 拆成两半。

## v3 与公开 0.72–0.73 方案的逐项差异

| 项目 | 我们的 v3 | 公开 0.72–0.73 | 本地结论 |
|---|---|---|---|
| 评分理解 | 按整体 C 优化 | 两个研究内 C 的平均，研究内分别排序 | 提交时应在 STUDYTYPE 内做 rank/gauss |
| 既往治疗 | 计数、进展、缓解，不用 PTMEDNAM 类别 | 药物类别、内分泌 vs 化疗、设置、时间衰减 | prior 提升 RCT 代理，单独不提升 CV_all |
| 临床交互 | 基本没有肝转移乘积 | 肝转移 × 受体/分级/ECOG/用药远近，复发时间 | domain 三项都涨 |
| 纵向变化 | v2 的基线/随访差 | 斜率、晚期变化、严格基线窗 | 加入后三项下降，slim 版仍下降 |
| 稀疏编码 | 不用 | 多数强方案也不给模型访视次数和不良事件编码 | sparse 掉分 |
| 目标 | Cox / AFT / martingale / IPCW / pairwise | 另有 ExtraTrees martingale、RMST、horizon、interval hazard | 单独都弱于 v3；叠在 prior+domain 上才有增益 |
| 研究专用权重 | STUDYTYPE=1 用 C2，STUDYTYPE=2 用 hybrid | 两个研究用不同的七模型权重 | 本地没有试验标签，不能直接验证试验侧权重 |
| TabPFN / SurvivalPFN | TabPFN v2 回归混合 | 部分方案使用，但公开记录显示宽表 TabPFN 无增益 | 已提交，LB 仍 0.70 |
| 融合权重 | 固定 0.5/0.5 | 有的用公开榜反解权重 | 不宜把公开分反解当作本地依据 |

## 文件

- 消融总表：results/v4_ablation_results.json
- v4 评估脚本：src/v4_model.py
- v4 结果：results/results_v4.json
- 提交包：kaggle/v4_submission/novartis-bc-v4-sub.py
- kernel 元数据：kaggle/v4_submission/kernel-metadata.json
- 6 行 smoke：kaggle_v4_sub_local/
- 1200 行模拟 smoke：kaggle_v4_sub_sim/
