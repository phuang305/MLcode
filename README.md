# DSAA2011 Course Project (Task A) — Rain in Australia

**Predicting next-day rainfall from daily weather observations**

| | |
|---|---|
| Course | DSAA2011 (2026 Fall, L01) |
| Group ID | 1 |
| Members | Zhihuan LI, Pinrui HUANG, Yifei ZHANG |

---

## 提交内容 / What is in this repository

| 文件 | 说明 |
|---|---|
| `project_01_TaskA.ipynb` | 全部代码、图表与分析。按作业要求组织为 1 Data Preprocessing / 2 Data Visualization / 3 Clustering / 4 Prediction / 5 Evaluation + 6 Open-ended Exploration + 7 Conclusion + 8 References & GenAI disclosure |
| `requirements_01_TaskA.txt` | 运行环境，版本锁死（由 notebook 最后一格自动回写，与 runs 完全一致） |
| `data/weatherAUS.csv` | 数据集（145,460 × 23，49 个站点，14.1 MB）。按作业说明是 **可选** 提交项 |
| `figures/` | notebook 输出的 11 张图 + `clustering_comparison.csv`，供报告 / 幻灯片直接引用 |
| `DSAA2011-...pdf` | 作业说明原件（参考资料，非提交物） |

按 PDF 的 Submission Guideline，最终压缩包应命名为 **`01_TaskA.zip`**，内含：

```
presentation_01_TaskA.pdf     ← 幻灯片（PDF）
report_01_TaskA.pdf           ← 报告（PDF，5–10 页）
project_01_TaskA.ipynb        ← 本仓库中的 notebook
requirements_01_TaskA.txt     ← 本仓库中的依赖清单
data/                         ← 可选
```

> 若 Canvas 上的组号写作 `1` 而不是 `01`，把文件名里的 `01` 换成 `1` 即可（notebook 中的 `GROUP_ID`
> 常量同步改一行）。

## 如何运行 / How to run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements_01_TaskA.txt
jupyter lab project_01_TaskA.ipynb     # Kernel -> Restart & Run All
```

* 把 `weatherAUS.csv` 放在 `data/` 下；notebook 先找 `data/`，找不到再找 `../data/`。
* 标签口径：`RainToday` / `RainTomorrow` 为 `Yes` 当且仅当对应 24h `Rainfall > 1.0 mm`；恰好 1.0 mm 记为 `No`（1.1 mm 起为 `Yes`）。
* 全流程约 9–12 分钟（4 线程，t-SNE 与交叉验证占大头），所有随机种子固定为 `RANDOM_STATE = 42`。
* 在 16 线程机器上建议先限制线程数：Linux/macOS `export OMP_NUM_THREADS=4`，PowerShell `$env:OMP_NUM_THREADS=4`（t-SNE 在默认线程数下会严重超订，单次可能从约 1 分钟退化到小时级）。
* 监督学习部分的预处理全部封在 `Pipeline` 内、只在训练折上 `fit`，不存在信息泄漏。
* 运行后 `figures/` 与 `requirements_01_TaskA.txt` 会被重新生成。

## 主要结论 / Key results

| 章节 | 关键结果 |
|---|---|
| 1 Data Preprocessing | 缺失是「站点 × 年代」造成的（`Sunshine` 48%，19/49 个站点从未记录）；整行删除会丢掉 53.8% 的样本和 22 个站点、AUC 掉 2.2 个点，因此改用中位数插补 + 缺失指示变量 |
| 2 Data Visualization | t-SNE 的邻域结构与站点的重合度是随机的 6 倍；站点内标准化后该结构消失，说明二维结构是「气候指纹」而非「降雨结构」；降雨表现为平滑梯度 |
| 3 Clustering | 弱聚类（k=2 轮廓系数 0.180）；与站点 ARI 0.007、与标签 ARI 0.003；只有全协方差 GMM 抓到与标签相关的结构（ARI 0.175） |
| 4 Prediction | 逻辑回归全面优于深度受限决策树：AUC 0.873 vs 0.843，F1 0.609 vs 0.558，召回 0.521 vs 0.451 |
| 5 Evaluation | 网格搜索后：树 AUC 0.855 / 逻辑回归 0.874（召回 0.521 → 0.774）；学习曲线显示树的问题是高方差，不是欠拟合 |
| 6 Open-ended | 五个「杠杆」的量化排序：评估协议 +0.020 AUC ＞ 决策阈值（省 34.1% 期望成本）＞ 模型类别 0.041–0.053 AUC ＞ 特征工程 +0.0039 ＞ 调参 +0.0013 |

一句话总结：**在这个数据集上，「怎么评估」和「怎么定阈值」比「换更强的模型」重要一个数量级。**

## 图表清单 / Figures

| 图 | 内容 |
|---|---|
| `01_missingness.png` | 缺失率：按列 / 按年 / 按站点 |
| `02_tsne_main.png` | t-SNE 主图（按站点、按标签、站点标准化后） |
| `03_tsne_perplexity.png` | perplexity = 5 / 50 的敏感性 |
| `04_k_selection.png` | 选 k：肘部法 / 轮廓系数 / Davies-Bouldin |
| `05_clusters.png` | 聚类结果 vs 标签 |
| `06_confusion_matrices.png` | 2 个模型 × train / test / entire，共 6 个混淆矩阵 |
| `07_decision_boundary.png` | 两特征决策边界（示意） |
| `08_roc_pr.png` | ROC 与 precision-recall 曲线 |
| `09_learning_curves.png` | 学习曲线（过拟合诊断） |
| `10_threshold_calibration.png` | 成本曲线与可靠性图 |
| `11_permutation_importance.png` | 置换重要性 Top-20 |

## 学术诚信 / Disclosure

* 数据：Kaggle *Rain in Australia*（`jsphyg/weather-dataset-rattle-package`）的公开镜像，不含 `RISK_MM`。
* GenAI 使用情况按要求披露在 notebook 第 8.2 节；所有数字均由 notebook 实际运行产生。
