# 代码导读：Rain in Australia（DSAA2011 Task A）

> 目标：30 分钟内知道这个文件夹**有什么、怎么跑、代码怎么组织、结论是什么**。
> 所有事实均已对照 notebook 源码与实际输出核对（数据形状、缺失率、超参、指标）。

---

## 1. 一句话概览

一个 **单文件 Jupyter notebook** 的课程项目：用 scikit-learn 在 Kaggle *Rain in Australia* 数据上，
按「数据审计 → 预处理 → t-SNE → 聚类 → 预测 → 评估 → 6 个拓展实验」推进，
报告里的每个数字和每张图都由这个 notebook 生成。

**如果只记三件事：**

1. 所有预处理都封在 `Pipeline` 里，且只在**训练折**上 `fit`（无泄漏）。
2. 有两套评估协议：作业要求的 **随机 70/30**，以及作者额外加的 **时间切分 / 站点分组**；
   E1 证明随机划分把 AUC 高估约 **+0.02**。
3. 主结论不是"模型多强"，而是：**评估协议（+0.020 AUC）和决策阈值（−34% 成本）
   比模型类（+0.04 AUC）、特征工程（+0.004）、调参（+0.001）重要一个数量级。**

---

## 2. 文件夹地图

| 路径 | 大小 / 数量 | 是什么 |
|---|---|---|
| [project_TaskA.ipynb](project_TaskA.ipynb) | 3.5 MB，62 个 cell（31 code + 31 markdown） | **全部代码**。31 个 code cell 的 `execution_count` 恰好是 1…31，说明已按顺序完整跑通 |
| [data/weatherAUS.csv](data/weatherAUS.csv) | 14.1 MB，145,460 × 23 | 原始数据（Kaggle 镜像，无 `RISK_MM`） |
| [figures/](figures) | 11 张 PNG + 1 个 CSV | notebook 产出的图，`savefig()` 直接写这里，可贴进报告 |
| [requirements.txt](requirements.txt) | 6 行 | **不是输入而是产物**：由最后一个 cell 用当前环境版本回写，`==` 锁死 |
| [CODE_GUIDE.md](CODE_GUIDE.md) | 本文件 | 导读 |

> notebook 之所以有 3.5 MB：11 张图以 base64 内嵌在输出里（与 `figures/` 重复）。
> 清空输出即可降到几十 KB，不影响任何代码。

---

## 3. 数据长什么样（已核对）

| 事实 | 值 | 对建模的影响 |
|---|---|---|
| 规模 | 145,460 行 × 23 列，49 个气象站 | 面板数据（panel），不是独立同分布样本 |
| 时间 | 2007-11-01 → 2017-06-25 | 每站覆盖窗口不同（1,578–3,436 行），**不平衡面板** |
| 主键 | `(Location, Date)` 无重复；日间隔 >1 天的仅 0.1% | 可以放心做站内 `shift`/`rolling` |
| 标签 | `RainTomorrow`，正例 22.42%（31,877 / 142,193） | 类别不平衡，accuracy 无意义；有 3,267 行无标签 |
| 泄漏列 | `RISK_MM` **不存在** | 无需删列；`Rainfall`/`RainToday` 是当日量，合法 |
| 缺失 | `Sunshine` 48.0%、`Evaporation` 43.2%、`Cloud3pm` 40.8%、`Cloud9am` 38.4%，其余 <11% | 缺失是**站点 × 年代**驱动的（19/49 站从不报 sunshine；2008 年 14% → 2017 年 74%），属 MNAR |
| 标签可复现性 | 与"次日 `Rainfall` ≥ 1 mm"一致率 **98.76%** | 剩余 1.2% 是数据固有噪声，也是一次独立校验 |

---

## 4. 整体流水线

```
raw (145,460 × 23)
 │
 ├─ 审计：面板结构 / 标签分布 / 缺失机制 / 泄漏列          → cell 05–07
 │
 ├─ add_features(df)   同日可算的派生特征（日历、物理、风向 sin/cos、缺失标志）
 ├─ add_rolling(df)    站内因果窗口：shift(1) 之后再 rolling(7)、气压日差
 │                                                          → cell 13
 ├─ labeled = 有标签的 142,193 行，y = (RainTomorrow=="Yes")
 │
 ├─ 切分（两套，并存）
 │    · random 70/30 stratified        → Task 4 / 5 主表（作业要求）
 │    · temporal：<2016 训练 / 2016–2017 测试 → E1, E3, E4, E5, E6
 │    · GroupKFold(5) by Location      → E1（"新站点"部署场景）
 │
 └─ build_pipeline(model, num, cat)
      num → SimpleImputer(median) → StandardScaler
      cat → SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown="ignore")
      → 分类器 / 或 Torch 无关的任意 sklearn 估计器
```

关键点：**除了 t-SNE / 聚类（它们自己先 `PCA(10)`），所有模型都走同一个 `build_pipeline`**，
所以 Task 4 里 DT vs LR 的差异只归因于模型类。

---

## 5. 核心构件（读代码先认这 8 个）

| 名称 | 位置 | 作用 |
|---|---|---|
| `RANDOM_STATE = 42` | cell 02 | 全局唯一随机种子，贯穿划分 / 模型 / 抽样 |
| `savefig(fig, name)` | cell 02 | 统一写 `figures/<name>.png` |
| `quick_model(...)` | cell 11 | 填补策略对比试验台：同一预处理、同一 HistGB，只换 imputer（`none` = 保留 NaN 当基线） |
| `add_features(df)` | cell 13 | 同日派生特征，注释明确"no leakage"；含 `RainfallLog`、`TempRange`、`PressureChange`、风向 sin/cos、4 个缺失标志 |
| `add_rolling(df)` | cell 13 | **因果**滚动：先 `shift(1)` 再 `rolling(7)`，否则当天信息会漏进特征 |
| `build_pipeline(model, num, cat)` | cell 13 | 唯一预处理入口；`verbose_feature_names_out=False` 让后面取特征名方便 |
| `FS` 注册表（`S0`…`S5`） | cell 13 | 累积式特征集，E3 消融就靠它逐块加；`FS_MAIN = S3`（32 列），`FS_FINAL = S5`（38 列） |
| `knn_purity(emb, labels, k)` | cell 17 | 机会校正的近邻纯度 `(obs − chance)/(1 − chance)`；78% 是负类，不校正会虚高 |
| `score_on(pipe, X_, y_)` | cell 30 | 一次返回 acc/prec/rec/F1/AUC + 混淆矩阵 |

**贯穿全局的变量**：`raw` → `labeled`、`y`、`X_main`、`mask_tr` / `mask_te`、`X_tr/X_te/y_tr/y_te`、
`MODELS` / `fitted`（Task 4 拟合好的两个 pipeline）、`X_final` / `gb_best`（E4 的调优 boosting，E5/E6 复用）。

---

## 6. 逐段导航

| Cell | 内容 | 产出 |
|---|---|---|
| 00–02 | 标题、组员、"Setup 三条约定"（种子 / Pipeline / 不引重库） | — |
| 03–04 | 读 CSV（`parse_dates=["Date"]`） | 形状 145,460×23 |
| 05 | schema 审计：dtype / 唯一值 / 缺失率 / 示例；num(16) vs cat(6) | 表 |
| 06 | **审计 1** 面板（键、间隔、覆盖）+ **审计 2** 标签（分布、正例率、与次日降雨一致率、缺失原因） | 纯文本报告 |
| 07 | 审计结论 markdown | — |
| 08–10 | Task 1 缺失诊断：列 / 年×列 / 站×列 三视角 | [01_missingness.png](figures/01_missingness.png) |
| 11 | 4 种填补策略在同一 temporal hold-out 上对比；量化 list-wise 删除的样本扭曲 | 表 + 站点占比漂移 |
| 12 | 预处理决策 markdown（为什么选 median + flags） | — |
| 13 | **特征工程 + 特征集注册表 + 通用 pipeline**（全 notebook 的骨架） | S0–S5 |
| 14 | 组装 `labeled`、`mask_tr/mask_te`、`X_main` | 142,193 行 / 32 列 |
| 15 | Task 1 交付说明 | — |
| 16–17 | t-SNE：每站抽 245 行 → 12,005 行 → impute/scale → PCA(10) → t-SNE，两版（raw / 站内 z-score） | 42.5 s |
| 18 | 三联图：按站着色 / 按标签着色 / 去站效应后按标签着色 | [02_tsne_main.png](figures/02_tsne_main.png) |
| 19 | perplexity 5 vs 50 敏感性 | [03_tsne_perplexity.png](figures/03_tsne_perplexity.png) |
| 20 | Task 2 结论（站指纹 vs 雨是软梯度） | — |
| 21–22 | Task 3：聚类空间 PCA(10)（0.913 方差），15k 子样本，k=2…10 扫 4 个内部指标 | 表 |
| 23 | 选 k（silhouette 最大 → k=2） | [04_k_selection.png](figures/04_k_selection.png) |
| 24 | K-means / Ward / GMM 同 k 同样本对比 + 与 Location、标签的 ARI/NMI | [clustering_comparison.csv](figures/clustering_comparison.csv) |
| 25 | k=2…7 的外一致性稳健性（结论不是某个 k 的巧合） | 表 |
| 26 | 全量重拟合 K-means、簇画像、单站主导占比 | [05_clusters.png](figures/05_clusters.png) |
| 27 | Task 3 讨论 | — |
| 28–29 | Task 4：随机 70/30；DT(depth6, leaf50) 与 LR | 99,535 / 42,658 |
| 30 | train / test / entire 六个混淆矩阵 + 指标表 | [06_confusion_matrices.png](figures/06_confusion_matrices.png) |
| 31 | 两特征决策边界（示意，不参与评估） | [07_decision_boundary.png](figures/07_decision_boundary.png) |
| 32 | Task 4 对比（含 persistence 基线：76.2% acc / 0.468 recall） | — |
| 33–34 | Task 5：从混淆矩阵反推 TP/FP/FN/TN 再算指标 | 表 |
| 35 | ROC + PR 曲线（22% 正例下 PR 更诚实） | [08_roc_pr.png](figures/08_roc_pr.png) |
| 36 | GridSearchCV（3 折，只用训练集）→ 树 / LR | 最佳超参 |
| 37 | 学习曲线 + 打印 train−CV gap 表 | [09_learning_curves.png](figures/09_learning_curves.png) |
| 38 | Task 5 讨论（~170 词） | — |
| 39 | E1–E6 一览表 | — |
| 40–42 | **E1** 协议敏感性：random / temporal / GroupKFold(Location) | 表 + AUC 膨胀 |
| 43–45 | **E2** 五模型 3 折 CV（RF、GB 用 50k，SVM 用 12k 子样本，明示） | 排名表 |
| 46–48 | **E3** 特征消融 S0→S5：in-time CV + out-of-time hold-out 双读数 | 边际贡献表 |
| 49–51 | **E4** RandomizedSearchCV（n_iter=8）→ 全量重拟合 | hold-out 0.8841 |
| 52–55 | **E5** 阈值/成本/校准 + 3 类扩展；五杠杆总表 | [10_threshold_calibration.png](figures/10_threshold_calibration.png) |
| 56–58 | **E6** permutation importance（out-of-time 上 5,000 行 × 3 次） | [11_permutation_importance.png](figures/11_permutation_importance.png) |
| 59–61 | 结论；参考与 credit（含待填的 GenAI disclosure）；回写 requirements + 列出 figures | — |

---

## 7. 结果速查

| 实验 | 关键数字 |
|---|---|
| 填补策略（temporal hold-out） | 删行 0.852 < median 0.8745 < MICE 0.8761；删行只留 46.2% 行、27/49 站 → 否决 |
| Task 4（random 70/30） | LR：AUC 0.873 / F1 0.609 / recall 0.521；DT：0.843 / 0.558 / 0.451 |
| Task 5（调参后） | DT depth10：AUC 0.855，F1 0.576；LR C=0.1 + balanced：recall 0.521→0.774 |
| E1 | 随机 vs 未见站点：GB 0.892→0.872（+0.020）、LR +0.013、DT +0.012 |
| E2（3 折 CV AUC） | GB 0.8907 > RF 0.8813 > LR 0.8746 > SVM 0.8613 > DT 0.8447 |
| E3 | 21→38 列：hold-out 0.8789→0.8828（+0.0039）；物理特征块 +0.0023，缺失标志 −0.0001 |
| E4 | hold-out 0.8841 / F1 0.6301 / AP 0.7418，比未调 S5 高 **+0.0013** |
| E5 | 阈值 0.5→0.15：成本 14,643→9,649（**−34.1%**）；Brier 0.1045；3 类 macro-F1 0.575 |
| E6 | `Humidity3pm` 0.131，第二名 0.035；`Location` 第 4（0.0126）→ 走捷径的证据 |
| Task 2 | 站近邻纯度 0.124 vs 机会 0.020（≈6×）；站内归一化后降到机会；雨纯度 0.31→0.29 |
| Task 3 | silhouette 0.179@k=2；与 Location ARI 0.007、与标签 ARI 0.003；只有 GMM 的 ARI(target)=0.175 |

---

## 8. 怎么跑起来

```powershell
cd C:\Users\phuan\Desktop\MLcode
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter lab project_TaskA.ipynb
```

注意：

* **必须在 `MLcode/` 目录启动**：`DATA_PATH = Path.cwd()/"data"/"weatherAUS.csv"`（有 `ROOT.parent` 兜底，
  但不要依赖它）。
* 重跑会**覆盖 `figures/*.png` 和 `requirements.txt`**（cell 61 回写），原始 CSV 只读不写。
* 耗时（原作者机器，仅供参考）：t-SNE 两轮 42 s、perplexity 扫描 40 s、E4 搜索 32 s；
  E2 的 CV 最慢。整体约 10–15 分钟。
* 环境：元数据是 Python 3.11.18；`requirements.txt` 里是很新的版本（pandas 3.1 / numpy 2.4 / sklearn 1.9），
  代码用到了 `sparse_output=False`、`TSNE(max_iter=…)` 等新 API，**老版本会报错**。

---

## 9. 推荐的阅读路线

**A. 30 分钟建立印象（跳过所有图）**
`00–02`（约定）→ `06–07`（审计，决定了后面所有方法）→ `13`（特征工程 + pipeline，全篇骨架）
→ `29–30`（Task 4 建模与六个混淆矩阵）→ `39`（E1–E6 一览）→ `59`（结论）。

**B. 2 小时精读**
按 Task 顺序读，每个 markdown 结论都回头对一遍对应 PNG，重点体会"为什么用 temporal hold-out 而不是 test set"
（cell 11 的注释写得很清楚：同一协议下只换一个变量）。

**C. 只关心方法**
`13`（特征/管线）→ `41`（三种划分）→ `47`（消融要双读数）→ `50`（先小样本搜参、再全量重拟合）→ `53`（成本曲线）。

**D. 只关心结果**
`59` + `figures/` 十一张图 + `figures/clustering_comparison.csv`。

---

## 10. 读代码时值得注意的点

**文档与代码的小出入（引用时以代码为准）**

1. E4 的 markdown 写「12 candidates × 3 folds」「40,000-row subsample」，
   但 `cell 50` 实际是 `n_iter=8`、`train_size=30000`（结果段落也按 30k 陈述）。不影响结论，属笔误。

**数据/建模细节（可改进，非 bug）**

2. `next_rain = labeled.groupby("Location")["Rainfall"].shift(-1)` 是在**已剔除 3,267 条无标签行之后**做的，
   所以 `shift(-1)` 可能跨过被剔除的日期，"次日"不严格。只影响 E5 的 3 类扩展，二分类主结论不受影响。
3. `quick_model` 的 "Drop incomplete rows" 只对**训练集** `dropna`，测试集仍带 NaN（交给 HistGB 处理），
   严格说训练/测试预处理不对称；作为诊断够用。
4. 2 特征决策边界（cell 31）在**全量数据**上 fit `SimpleImputer`/`StandardScaler`，但只用于示意图，
   不进入任何指标——作者也在 print 里写明"intentionally weak"。
5. `labeled["cluster"] = ...`（cell 26）给 `labeled` 加了列；因为 `X_main` 早在 cell 14 就切片好了，
   当前顺序无影响，但若重排 cell 需留意。

**工程习惯**

6. `warnings.filterwarnings("ignore")` 全局生效——调试时建议临时注释掉。
7. 代码对库版本敏感（pandas 3.x 的 `groupby.apply` 语义、sklearn 新参数），
   而 `requirements.txt` 是**运行后回写**的，想复现就得先有那个版本，属"鸡生蛋"式的小坑。
8. notebook 输出里保留了原作者机器路径（`C:\Users\zhang\OneDrive - HKUST…`），本地跑会显示你自己的路径。
9. 文件里待填项：`GenAI disclosure` 和 `Credit`（cell 60 标了 *edit before submission*），组员表 `Group ID` 为空。

**作者自己给出的下一步（E6 / 结论）**

10. `Location` 是第 4 重要特征但在新站点不可用 → 去掉 `Location` 或换气候区描述符；
    3 类问题用两阶段门控（先判"下不下"，再判"多大"）；加 7–14 天的序列特征，全部用 E1 的站点分组协议评估。
