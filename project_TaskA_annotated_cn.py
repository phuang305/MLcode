# -*- coding: utf-8 -*-
"""
===============================================================================
DSAA2011 Task A — Rain in Australia ｜ 中文详细注释版
===============================================================================

这份文件是什么？
    它是 project_TaskA.ipynb 的**逐 cell 对应**版本：代码逻辑、变量名、参数、
    打印文字都与原 notebook 一致，一字未改，只是把每一段"在干什么、为什么
    这么写、容易错在哪"翻译成中文注释，方便从头到尾读懂。

怎么用？
    1. 按 "# ===== cell XX =====" 分段阅读，一个 cell 对应 notebook 的一个格子；
    2. 建议对照原 notebook 一起看：注释给"意图"，notebook 给"输出结果"；
    3. 若在命令行直接 python 运行：
       - 先在文件开头临时补一行 `from IPython.display import display`，
         因为 cell 11/24/26/30/34/36/41/44/47 用到 display；
       - cell 05/14/30/34 等以裸表达式结尾（如 `schema`、`X_main.head()`），
         在 Jupyter 里会自动渲染成表格，在 .py 里不会打印任何东西。

阅读约定：
    · "# 注："      —— 对这一行/这一块的补充解释
    · "# 为什么"    —— 设计动机，作者为什么不用另一种写法
    · "# 坑："      —— 容易误解或写错的地方
    · "# 输出预期"  —— 跑完这个 cell 你应该看到什么数字/图

目录（cell 编号 → 内容；1–5 节标题与作业 mandatory tasks 逐字一致）
    00–02  Setup：导入、全局种子、画图默认值、路径
    03–07  Task 1 — Data Preprocessing：1.1 数据加载与完整性审计 / 1.2 审计结论
    08–15  Task 1 — Data Preprocessing：1.3 缺失处理 / 1.4 读图 / 1.5 预处理决策 / 1.6 交付
    16–20  Task 2 — Data Visualization：2.1 t-SNE 嵌入、散点、perplexity / 2.2 发现
    21–27  Task 3 — Clustering Analysis：3.1 聚类空间、算法与 k / 3.2 对比与论证
    28–32  Task 4 — Prediction: Training and Testing：4.1 目标/模型/划分/混淆矩阵 / 4.2 解读
    33–38  Task 5 — Evaluation and Choice of Prediction Model：5.1 指标/ROC/AUC/验证 / 5.2 讨论
    39–58  Open-ended exploration：E1–E6（不属于 mandatory tasks，保持原样）
    59–61  结论、参考、环境回写
===============================================================================
"""


# =============================================================================
# ===== cell 00（markdown）标题、目录与组员 =====
# 封面信息：课程 DSAA2011、数据集 Rain in Australia（145,460 行 × 23 列、49 站）、
# 组员名单。声明本 notebook 就是报告的技术附件：报告里每个数字、每张图都由此产出。
# 目录中第 1–5 项与作业 PDF 的 mandatory tasks 标题逐字一致（Data Preprocessing /
# Data Visualization / Clustering Analysis / Prediction: Training and Testing /
# Evaluation and Choice of Prediction Model）；第 6 项 Open-ended exploration 保持原样。

# =============================================================================


# =============================================================================
# ===== cell 01（markdown）全局约定 =====
# 三条贯穿全篇的设计决定，读后续所有 cell 时都要带着这三个前提：
#   1) RANDOM_STATE = 42 统一用于划分、抽样、建模 —— 保证可复现；
#   2) 所有预处理（填补、编码、标准化）都封在 Pipeline 里，只在**训练折**上 fit，
#      因此任何"换模型/换特征/换划分"的比较都不会有测试集统计量泄漏；
#   3) 只用 requirements.txt 里的六个库，不引入 XGBoost/LightGBM 等重依赖 ——
#      助教机器能原样复现。
# =============================================================================


# =============================================================================
# ===== cell 02（code）环境设置：导入、常量、绘图默认值、路径 =====
# 目的：把"全局只做一次"的事情集中在这里，后面每个 cell 都能直接用。
# 这一格不产生任何分析结果，只打印三个库版本和实际读到的数据路径。
# =============================================================================

# ---------------------------------------------------------------------------
# Setup: imports, global constants, plotting defaults and output folders.
# Only the six packages in requirements.txt are used; RNG is seeded everywhere.
# ---------------------------------------------------------------------------
import time                     # 计时：输出里的 "fitted in 3.1s" 就来自 time.time()
import warnings                 # 用来统一屏蔽 sklearn/pandas 的警告
from pathlib import Path        # 跨平台路径拼接，比 os.path 更好读

import numpy as np              # 数值计算
import pandas as pd             # 表格（DataFrame）
import matplotlib               # 只为了在最后打印 __version__
import matplotlib.pyplot as plt # 画图
import seaborn as sns           # 画热图/设置主题

# 注：下面这一大段 sklearn 导入，其实就是整个项目的"方法地图"——
#     既有传统模型（树、逻辑回归、SVM、随机森林、直方图梯度提升），
#     也有无监督方法（KMeans、层次聚类、GMM、PCA、t-SNE），
#     还有全部评估指标与模型选择工具。
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
# 坑：IterativeImputer 在 sklearn 里属于"实验性"API，必须先 import 这个开关，
#     下一行才能 import 成功，否则直接 ImportError。noqa 是告诉 linter"故意的"。
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, adjusted_rand_score, average_precision_score,
                             brier_score_loss, calinski_harabasz_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay, davies_bouldin_score,
                             f1_score, normalized_mutual_info_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import (GridSearchCV, GroupKFold, RandomizedSearchCV,
                                     StratifiedKFold, cross_validate, learning_curve,
                                     train_test_split)
from sklearn.neighbors import NearestNeighbors   # t-SNE 近邻纯度的计算要用
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
# one seed for splits, subsampling and model fitting
# 注：np.random.seed 只管 numpy 的"全局"随机源（如 np.random.choice）；
#     sklearn 估计器走的是各自的 random_state= 参数，两者要分别设置才完全可复现。
np.random.seed(RANDOM_STATE)

# 注：先 set_theme 再 update rcParams —— 后设置的会覆盖前面的，
#     所以 dpi/titlesize 这些自定义值最终生效。
sns.set_theme(style="whitegrid", palette="deep", font_scale=1.0)
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 140, "axes.titlesize": 11, "axes.labelsize": 10,
    "legend.fontsize": 8.5, "figure.facecolor": "white", "savefig.facecolor": "white",
})
# 注：让宽表在 notebook 里不被折行/截断
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 90)
# 注：全局屏蔽警告，输出更干净；代价是可能藏掉"未来弃用"之类的提示，
#     调试时建议临时注释掉这一行。
warnings.filterwarnings("ignore")

# 路径策略：以"当前工作目录"为根，找 data/weatherAUS.csv；
# 找不到就退回到上一级目录再找。这也是"必须在 MLcode/ 下启动 Jupyter"的原因。
ROOT = Path.cwd()
DATA_PATH = ROOT / "data" / "weatherAUS.csv"
if not DATA_PATH.exists():
    DATA_PATH = ROOT.parent / "data" / "weatherAUS.csv"
FIG_DIR = ROOT / "figures"
# exist_ok=True：目录已存在也不报错（没有加 parents=True，因为只需要一层）
FIG_DIR.mkdir(exist_ok=True)


def savefig(fig, name):
    # 注：全篇 11 张图的唯一出口 —— 统一命名、统一去白边、统一存进 figures/。
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")


# 输出预期：numpy/pandas/sklearn 三个版本号 + 实际解析到的数据绝对路径。
# 若路径指向别人电脑（如 C:\\Users\\zhang\\...），说明这是原作者执行留下的输出。
print("numpy", np.__version__, "| pandas", pd.__version__, "| sklearn", __import__("sklearn").__version__)
print("data:", DATA_PATH)


# =============================================================================
# ===== cell 03（markdown）1. Data Preprocessing ／ 1.1 Data loading and integrity audit =====
# 本节开头先列作业的三条 instruction 与交付要求（Specification instructions / deliverables），
# 1.1 → 1.6 各小节按顺序对应；从这里开始正式进入 Task 1。

# 提出五个问题：有没有重复主键？是不是完整日面板？标签能否用另一列重建？
# 标签为什么缺失？有没有 RISK_MM 这种"明天的降雨量"泄漏列？
# 这五个问题的答案后面会直接变成预处理决策，而不是写完就算了。
# =============================================================================


# =============================================================================
# ===== cell 04（code）读取 CSV =====
# 只做一件事：把原始数据读进来，并留下"读的是哪个文件、多大"的证据。
# =============================================================================

# Load the raw CSV once. Every later cell derives from `raw`; nothing is written back.
# 注：parse_dates 把 Date 直接解析成 datetime64，后面才能用 .dt.year/.dt.dayofyear/
#     .diff().dt.days 这些时间属性；不解析就得反复 pd.to_datetime。
raw = pd.read_csv(DATA_PATH, parse_dates=["Date"])
# shape, size on disk and a first look at the columns
print(f"Loaded {DATA_PATH.name}: {raw.shape[0]:,} rows x {raw.shape[1]} columns "
      f"({DATA_PATH.stat().st_size / 1e6:.1f} MB)")
# 注：最后一行是"裸表达式"，Jupyter 会把它的返回值渲染成表格；
#     在 .py 里这一行不会打印任何东西（需要改成 print(raw.head())）。
raw.head()


# =============================================================================
# ===== cell 05（code）列画像：类型 / 基数 / 缺失率 =====
# 目的：先用一张"每列一行"的表把数据摸清楚，同时确定数值列与类别列的分界——
# 这个分界决定了后面所有编码方式（数值走标准化，类别走独热）。
# =============================================================================

# Schema audit: dtype, cardinality and missing rate per column, plus the
# numeric / categorical split that drives all later encodings.
# 注：select_dtypes(include=np.number) 自动挑出 16 个数值列；
#     其余除 Date 外的列（都是字符串）算类别列，共 6 个。
num_cols_all = raw.select_dtypes(include=np.number).columns.tolist()
cat_cols_all = [c for c in raw.columns if c not in num_cols_all and c != "Date"]

# one row per column, so the table can be skimmed
# 注：四个 Series 靠"索引都是列名"自动对齐拼成一张表；
#     example 用第 0 行转字符串，避免 NaN 让整列显示错乱。
schema = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "n_unique": raw.nunique(),
    "missing_%": (raw.isna().mean() * 100).round(2),
    "example": raw.iloc[0].astype(str),
})
print("numeric ({}): {}".format(len(num_cols_all), num_cols_all))
print("categorical ({}): {}".format(len(cat_cols_all), cat_cols_all))
# 坑：cat_cols_all 里包含标签 RainTomorrow，但它**从不作为特征**——
#     真正的特征列由 cell 13 的 NUM_BASE / CAT_BASE 显式列出。
#     靠 select_dtypes 自动选特征，早晚会把标签或 Date 卷进模型。
# RISK_MM would leak the label (it is tomorrow's rainfall); this release omits it
print("RISK_MM (leakage column) present:", "RISK_MM" in raw.columns)
schema   # 注：裸表达式，Jupyter 中渲染成表


# =============================================================================
# ===== cell 06（code）两个审计：面板结构 + 标签 =====
# 这是全篇最长的"纯诊断"cell，结论会决定后面所有预处理是否合法。
# 上半部分回答"数据是不是一个干净的日面板"，下半部分回答"标签可不可信、
# 缺失的标签到底是什么"。
# =============================================================================

# Integrity audit, part 1 (panel structure) and part 2 (the label).
# Every preprocessing decision later in the notebook depends on these facts.
print("=" * 72)
print("AUDIT 1  panel structure")
print("=" * 72)
print(f"date range          : {raw.Date.min().date()} -> {raw.Date.max().date()}")
print(f"stations            : {raw.Location.nunique()}")
print(f"rows per station    : min={raw.groupby('Location').size().min()}, "
      f"median={raw.groupby('Location').size().median():.0f}, max={raw.groupby('Location').size().max()}")
# 注：主键检查。(Location, Date) 重复数若为 0，说明"一站一天一行"成立。
print(f"duplicated (Loc,Date): {raw.duplicated(['Location', 'Date']).sum()}")

# sort once so every per-station diff/shift is well defined
# 注：先按 (站, 日期) 排序，后面所有 diff/shift 才有意义。
srt = raw.sort_values(["Location", "Date"]).copy()
# 注：groupby().diff() 得到"与前一条记录的日期差"；每站第一条是 NaT，
#     NaT.days 为 NaN，而 NaN > 1 是 False，所以它被算进分母（影响可忽略）。
gaps = srt.groupby("Location")["Date"].diff().dt.days
print(f"share of consecutive gaps > 1 day: {(gaps > 1).mean():.4f}  "
      f"(the panel is essentially contiguous)")

# observation window per station: the panel is unbalanced (1,578 - 3,436 rows)
# 注：命名聚合：first/last/n_rows/rain_rate 一次算出，按行数排序后
#     head 是最短的站、tail 是最长的站 —— 证明这是"不平衡面板"。
cov = (raw.groupby("Location")
          .agg(first=("Date", "min"), last=("Date", "max"), n_rows=("Date", "size"),
               rain_rate=("RainTomorrow", lambda s: (s == "Yes").mean()))
          .sort_values("n_rows"))
print("\noldest / newest station start:")
print(cov[["first", "last", "n_rows"]].head(3).to_string())
print(cov[["first", "last", "n_rows"]].tail(3).to_string())

# ---------------- Audit 2: label ----------------
print("\n" + "=" * 72)
print("AUDIT 2  target variable")
print("=" * 72)
# 注：dropna=False 让 NaN 也出现在计数里，才能看到"3300 条左右没有标签"。
print(raw.RainTomorrow.value_counts(dropna=False).to_string())
n_pos = int((raw.RainTomorrow == "Yes").sum())
n_lab = int(raw.RainTomorrow.notna().sum())
print(f"\npositive rate among labelled rows: {n_pos / n_lab:.4f} ({n_pos:,} / {n_lab:,})")

# rebuild the label from next-day rainfall: an independent correctness check
# 注：标签的官方定义是"明天降雨 >= 1mm"。这里用 shift(-1) 取同站的下一行
#     （即明天的 Rainfall）来重建标签，再和原标签比一致率 —— 一次独立校验。
srt["next_rain"] = srt.groupby("Location")["Rainfall"].shift(-1)
ok = srt.RainTomorrow.notna() & srt.next_rain.notna()
agree = ((srt.next_rain >= 1.0)[ok] == (srt.RainTomorrow[ok] == "Yes")).mean()
print(f"agreement of RainTomorrow with (next-day Rainfall >= 1 mm): {agree:.4f}")

# WHY are labels missing: last day of a station, or a day with no observations at all?
# 注：transform("max") 把"本站最后一天"广播回每一行，再和 Date 比较；
#     用来区分"缺标签是因为没有明天"还是"整日报缺失"。
nan_lab = srt.RainTomorrow.isna()
last_day = srt.groupby("Location")["Date"].transform("max") == srt.Date
print(f"label-missing rows: {nan_lab.sum():,} | last day of station: {(nan_lab & last_day).sum()} "
      f"| same-day RainToday also missing: {(nan_lab & srt.RainToday.isna()).sum():,}")


# =============================================================================
# ===== cell 07（markdown）1.2 Audit findings（审计结论） =====
#   1) 面板干净：(Location, Date) 唯一，只有 0.1% 的日间隔 > 1 天；
#      但 49 个站覆盖窗口不同（1,578–3,436 行），是不平衡面板；
#   2) 目标中度不平衡：有标签行中 22.4% 为正例（约 1:3.5），accuracy 不可靠；
#   3) 标签可复现：与"次日 Rainfall >= 1mm"一致率 98.8%，剩下 1.2% 是固有噪声；
#   4) 标签缺失是结构性的：3,267 行无标签，其中 1,855 行连当天 RainToday 也缺；
#   5) 本版本没有 RISK_MM，无需删泄漏列；Rainfall / RainToday 是当日量，合法。
# =============================================================================


# =============================================================================
# ===== cell 08（markdown）1.3 Examine and handle missing values（缺失处理） =====
# 作业三条 instruction：缺失处理 / 非数值编码 / 其他加工；本小节是第一条。

# 作者的重点是两个更硬的问题（而不是"填完就算"）：
# 问题：缺失到底长在哪？换填补策略到底有没有用？后者是这一节真正的贡献。
# =============================================================================


# =============================================================================
# ===== cell 09（code）缺失诊断：列 / 年 / 站 三个视角 =====
# 目的不是画图好看，而是回答"删行是否中性"：如果缺失只和几个站、几个年代有关，
# 删行就会悄悄改变样本构成（把某些站整站删掉、把近期数据删掉更多）。
# =============================================================================

# Missingness diagnostics in three views: per column, per year, per station.
# The point is not to show a bar chart but to decide whether deletion is neutral.
# 注：先算每列缺失率并降序排列，只留有缺失的列（> 0）。
miss = (raw.isna().mean() * 100).sort_values(ascending=False)
miss = miss[miss > 0]

# 注：1 行 3 列的画布，三个视角并排比较。
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

# ---- (a) 每列缺失率：横向条形图，方便看列名 ----
ax = axes[0]
miss.plot(kind="barh", ax=ax, color="steelblue")   # pandas Series 直接画条形图
ax.invert_yaxis()                                   # 缺失最多的排最上面
ax.set_xlabel("missing (%)")
ax.set_title("(a) Missing rate per column")
# 注：给每根条加数值标签；xlim 留 18% 余量，防止文字被裁掉。
for i, v in enumerate(miss.values):
    ax.text(v + 0.6, i, f"{v:.1f}", va="center", fontsize=7.5)
ax.set_xlim(0, miss.max() * 1.18)

# a column that gets worse over time points at an instrumentation change, not at noise
# ---- (b) 年 × 列：热图，用来发现"随时间恶化"的仪器问题 ----
# 注：assign 临时加一列 Year（不改 raw），groupby.apply 每组返回一个"23 列缺失率"
#     的 Series，拼成"年 × 列"的表；再转置成"列 × 年"才适合做热图。
by_year = (raw.assign(Year=raw.Date.dt.year).groupby("Year")
              .apply(lambda d: d.isna().mean() * 100))
key_cols = ["Sunshine", "Evaporation", "Cloud3pm", "Cloud9am", "Pressure9am",
            "WindDir9am", "WindGustSpeed", "Humidity3pm"]
sns.heatmap(by_year[key_cols].T, annot=True, fmt=".0f", cmap="rocket_r",
            cbar_kws={"label": "missing (%)"}, ax=axes[1], annot_kws={"size": 7})
axes[1].set_title("(b) Missing (%) by column x year")
axes[1].set_xlabel("year")
axes[1].set_ylabel("")

# station view: 100 % means the variable was never recorded at that site
# ---- (c) 站 × 列：热图，100% 表示该站从不记录这个变量 ----
# 注：只看 4 个重灾列；按 Sunshine 缺失率排序，让"从不报"的站集中在顶部。
st_miss = (raw.groupby("Location")[["Sunshine", "Evaporation", "Cloud9am", "Cloud3pm"]]
              .apply(lambda d: d.isna().mean() * 100)).sort_values("Sunshine")
sns.heatmap(st_miss.T, cmap="rocket_r", cbar_kws={"label": "missing (%)"},
            xticklabels=True, ax=axes[2])
axes[2].set_title("(c) Missing (%) by column x station")
# 注：49 个站名横排会重叠，缩到 5pt 并竖排。
axes[2].tick_params(axis="x", labelsize=5, rotation=90)
axes[2].set_ylabel("")
savefig(fig, "01_missingness")
plt.show()

# how often do the three 'sky' variables go missing together?
# 注：三个"天空类"变量同时缺失的比例 —— 这是"缺失来自站点仪器、不是随机"的证据。
comiss = raw[["Sunshine", "Evaporation", "Cloud3pm"]].isna().all(axis=1).mean()
print(f"rows where Sunshine, Evaporation and Cloud3pm are simultaneously missing: {comiss:.3f}")
print(f"stations with 100% missing Sunshine: "
      f"{(st_miss['Sunshine'] == 100).sum()} -> {st_miss.index[st_miss['Sunshine'] == 100].tolist()}")


# =============================================================================
# ===== cell 10（markdown）1.4 Reading the missingness maps（怎么读这三张图） =====
#   · Sunshine 48%、Evaporation 43%、Cloud 38–41%，其余列都低于 11%；
#   · 缺失在时间上有趋势：Sunshine 2008 年缺 14%，2017 年缺 74% ——
#     越晚越不完整，所以随机划分会让"训练集比现实更干净"；
#   · 缺失在站点上有结构：49 个站里 19 个从不报 Sunshine；30.6% 的行同时缺
#     Sunshine/Evaporation/Cloud3pm。这是仪器与站点差异（MNAR），不是随机噪声；
#   · 因此 list-wise 删除不中性：它会改变站点构成、整站消失、近期数据被过度删除。
# =============================================================================


# =============================================================================
# ===== cell 11（code）四种缺失处理策略的对照实验 =====
# 设计思想：固定一切，只换"填补方式"。
#   固定的东西：同一个时间留出集（<2016 训练 / >=2016 测试）、同一套小特征、
#               同一个模型（HistGradientBoosting）、同一个阈值（0.5）。
#   唯一变量： 删行 / 中位数填补 / 中位数+缺失标志 / MICE（迭代填补）。
# 输出除了指标，还量化"删行把样本改成了什么样"，因为代价不只在 AUC。
# =============================================================================

# Four imputation strategies scored on ONE fixed temporal hold-out, so the
# comparison isolates the preprocessing and nothing else.
# 注：只用有标签的行；y 变成 0/1。
lab = raw[raw.RainTomorrow.notna()].copy()
lab["y"] = (lab.RainTomorrow == "Yes").astype(int)
# 注：时间切分点，后面 E3/E4/E5/E6 全部复用这个 cutoff。
cutoff = pd.Timestamp("2016-01-01")
tr_all, te_all = lab[lab.Date < cutoff], lab[lab.Date >= cutoff]
print(f"temporal split: train {len(tr_all):,} (before {cutoff.date()}) | "
      f"test {len(te_all):,} (from {cutoff.date()})")

# 注：故意只挑 10 个特征 —— 这一格比较的是"填补策略"，特征越多噪声越大、越慢。
QS_NUM = ["MinTemp", "MaxTemp", "Rainfall", "Sunshine", "Humidity9am", "Humidity3pm",
          "Pressure9am", "Pressure3pm", "WindGustSpeed", "Cloud3pm"]
QS_CAT = ["Location", "RainToday"]


# experiment harness: identical preprocessor + identical classifier, only the imputer changes
def quick_model(tr, te, num, cat, imputer="median", indicators=False):
    # 一次实验：给定训练/测试集与填补方式，返回 acc/f1/auc/ap/耗时/训练行数。
    #   imputer    : "median"/"mean" -> SimpleImputer；"mice" -> IterativeImputer；
    #                "none" -> passthrough（保留 NaN，交给 HistGB 自己处理）
    #   indicators : True 时给 3 个重灾列各加一列"是否缺失"的 0/1 标志
    num = list(num)          # 注：拷贝一份，避免 append 时改到调用方的列表
    if indicators:
        # 注：必须 copy，否则会在 tr_all/te_all 上直接加列，污染后续实验。
        tr = tr.copy(); te = te.copy()
        for c in ["Sunshine", "Evaporation", "Cloud3pm"]:
            tr[f"{c}_miss"] = tr[c].isna().astype(float)
            te[f"{c}_miss"] = te[c].isna().astype(float)
            num.append(f"{c}_miss")
    # 'none' keeps the NaNs: HistGradientBoosting handles them natively (the delete-vs-keep test)
    # 注：这是嵌套三元表达式，按顺序读：
    #     "none" -> passthrough；"mice" -> IterativeImputer；其他 -> SimpleImputer(strategy=...)
    pre_num = ("passthrough" if imputer == "none"
               else IterativeImputer(max_iter=3, random_state=RANDOM_STATE, sample_posterior=False)
               if imputer == "mice"
               else SimpleImputer(strategy=imputer))
    # 注：数值支路 = 填补 -> 标准化；类别支路 = 众数填补 -> 独热。
    #     顺序很重要：必须先填补再标准化，否则 scaler 会把 NaN 算进均值方差。
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", pre_num), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])
    pipe = Pipeline([("pre", pre),
                     ("clf", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1,
                                                            early_stopping=False,
                                                            random_state=RANDOM_STATE))])
    t0 = time.time()
    pipe.fit(tr[num + cat], tr.y)          # 注：tr.y 是属性访问，等价于 tr["y"]
    p = pipe.predict_proba(te[num + cat])[:, 1]   # 第 1 列 = 正类（下雨）的概率
    yhat = (p >= 0.5).astype(int)
    return dict(acc=accuracy_score(te.y, yhat), f1=f1_score(te.y, yhat),
                auc=roc_auc_score(te.y, p), ap=average_precision_score(te.y, p),
                sec=time.time() - t0, n_train=len(tr))


# the four strategies compared in the paper-style table below
rows = {}
# 注：这一行"只删训练集"，测试集原样保留（配合 imputer="none"）。
#     严格说训练/测试预处理不对称，但它的作用就是量化"删行有多贵"。
rows["Drop incomplete rows"] = quick_model(
    tr_all.dropna(subset=QS_NUM), te_all, QS_NUM, QS_CAT, imputer="none")
rows["Median imputation"] = quick_model(tr_all, te_all, QS_NUM, QS_CAT)
rows["Median + missing flags"] = quick_model(tr_all, te_all, QS_NUM, QS_CAT, indicators=True)
rows["Iterative (MICE)"] = quick_model(tr_all, te_all, QS_NUM, QS_CAT, imputer="mice")

# 注：转置成"每行一种策略"，列名换成报告里用的中文/英文表头。
tab = pd.DataFrame(rows).T[["n_train", "auc", "ap", "acc", "f1", "sec"]].round(4)
tab.columns = ["train rows", "ROC-AUC", "PR-AUC", "acc", "F1", "fit sec"]
print("\nDownstream effect of the imputation strategy (identical temporal hold-out):")
display(tab)     # 注：Jupyter 专用，命令行运行需 from IPython.display import display

# what does list-wise deletion do to the sample?
# 注：下面不只看 AUC，还要看"删行把样本改成了什么"——
#     保留率、还剩几个站、各站占比移动了多少、不同年代各丢多少。
# quantify what list-wise deletion does to the sample, not just what it costs in AUC
kept = tr_all.dropna(subset=QS_NUM)
print(f"\nlist-wise deletion keeps {len(kept)/len(tr_all):.1%} of training rows "
      f"and {kept.Location.nunique()}/49 stations")
share_before = tr_all.Location.value_counts(normalize=True)
share_after = kept.Location.value_counts(normalize=True)
shift = (share_after - share_before).abs().sort_values(ascending=False)
print("largest station-share distortions:", {k: f"{v*100:+.2f} pp" for k, v in shift.head(4).items()})
print(f"share of 2015 rows lost: {1 - (kept.Date.dt.year == 2015).sum() / (tr_all.Date.dt.year == 2015).sum():.1%}"
      f" vs 2009 rows lost: {1 - (kept.Date.dt.year == 2009).sum() / (tr_all.Date.dt.year == 2009).sum():.1%}")


# =============================================================================
# ===== cell 12（markdown）1.5 Preprocessing decisions（填补、编码与标准化的决策） =====
# 同一个时间留出集上的结果：删行 0.852、中位数 0.8745、MICE 0.8761。
#   强结论：删行太贵 —— 掉 2.2 个 AUC 点，只留 46.2% 的行和 27/49 个站，
#           站点占比最多偏移 +2.6pp，2015 年丢 60.4% 而行 2009 年丢 47.1%；
#   弱结论：MICE 只比中位数高 0.0016，却多花约 50% 时间 —— 不值得。
# 于是定为：中位数填补 + 4 个缺失标志（标志是否真有用，留到 E3 去测）。
# =============================================================================


# =============================================================================
# ===== cell 13（code）特征工程 + 特征集注册表 + 通用 pipeline =====
# 这是全篇的骨架，定义了三件事：
#   1) 派生特征怎么造（add_features：只用当天信息；add_rolling：只用过去）；
#   2) 特征怎么进模型（build_pipeline：数值"中位数+标准化"，类别"众数+独热"）；
#   3) 要做哪几组对照（FS 注册表 S0→S5 累积式特征集，供 E3 消融）。
# 注意：本 cell 只"定义"，不计算任何数据；真正调用在 cell 14。
# =============================================================================

# Feature-set registry S0 -> S5 (each set adds exactly one block, used by the E3
# ablation) plus the reusable sklearn pipeline that every model shares.
# 注：16 个原始数值列 + 5 个原始类别列 = 21 列，这是所有特征集的底座。
NUM_BASE = ["MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine", "WindGustSpeed",
            "WindSpeed9am", "WindSpeed3pm", "Humidity9am", "Humidity3pm", "Pressure9am",
            "Pressure3pm", "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm"]
CAT_BASE = ["Location", "WindGustDir", "WindDir9am", "WindDir3pm", "RainToday"]

# 注：16 个罗盘方位，必须严格从 N 开始顺时针排列，否则下面角度映射会全错。
DIRS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
# 注：enumerate 顺序 = 0,1,2…，乘 22.5° 就是罗盘角（N=0°、NNE=22.5°、…、NNW=337.5°）。
DIR2DEG = {d: i * 22.5 for i, d in enumerate(DIRS)}

CAL = ["Month", "DoySin", "DoyCos"]                      # calendar / seasonality
PHYS = ["TempRange", "PressureChange", "HumidityDrop", "RainfallLog"]   # meteorological priors
CYC = ["GustSin", "GustCos", "D9Sin", "D9Cos", "D3Sin", "D3Cos"]        # circular wind direction
IND = ["Sunshine_missing", "Evaporation_missing", "Cloud9am_missing", "Cloud3pm_missing"]
ROLL = ["rain7", "hum3pm7", "pres3pm_d1"]                # causal rolling windows


# derived features, all computable from the SAME day: no label leakage
def add_features(df):
    '''Derived features. Every one is computable from the current day only (no leakage).'''
    # 注：copy 一份再加列，原表 raw 保持不变。这个函数给数据加 18 列（23 -> 41）。
    out = df.copy()
    # 注：一年中的第几天，用来做循环编码。
    doy = out["Date"].dt.dayofyear
    out["Month"] = out["Date"].dt.month
    # 为什么用 sin/cos：12/31 和 1/1 应该相邻，直接用 doy 会在 365 和 1 之间断开；
    # 映射到单位圆上就保住了"首尾相接"。365.25 是为了照顾闰年。
    out["DoySin"] = np.sin(2 * np.pi * doy / 365.25)
    out["DoyCos"] = np.cos(2 * np.pi * doy / 365.25)
    out["TempRange"] = out["MaxTemp"] - out["MinTemp"]              # clear sky -> wide range
    out["PressureChange"] = out["Pressure3pm"] - out["Pressure9am"]  # falling pressure -> fronts
    out["HumidityDrop"] = out["Humidity9am"] - out["Humidity3pm"]    # diurnal drying
    # 注：log1p 处理零膨胀 + 长尾；log1p(0)=0，不会出现 -inf。
    out["RainfallLog"] = np.log1p(out["Rainfall"])                   # zero-inflated, heavy tail
    # 注：这是**中间变量**，只给 add_rolling 算 rain7 用，不在任何 S0–S5 特征集里。
    #     RainToday 为 NaN 时这里得到 NaN，后面会由中位数填补。
    out["RainTodayBin"] = out["RainToday"].map({"Yes": 1.0, "No": 0.0})
    # 注：风向是循环变量：N 与 NNW 只差 22.5°，独热会当成毫无关系的两类，
    #     还多出 3x16=48 列；sin/cos 只要 6 列就保住了"相邻"关系。
    for col, tag in [("WindGustDir", "Gust"), ("WindDir9am", "D9"), ("WindDir3pm", "D3")]:
        deg = out[col].map(DIR2DEG)               # 方位 -> 角度
        out[f"{tag}Sin"] = np.sin(np.deg2rad(deg))  # 角度 -> 弧度再取 sin
        out[f"{tag}Cos"] = np.cos(np.deg2rad(deg))
    # 注：缺失标志在填补**之前**算 isna()，记录的是"原本缺没缺"，属于 MNAR 信息。
    for col in ["Sunshine", "Evaporation", "Cloud9am", "Cloud3pm"]:
        out[f"{col}_missing"] = out[col].isna().astype(float)
    return out


# past-only aggregates: shift(1) BEFORE rolling(...) or today's value leaks in
def add_rolling(df):
    '''Station-wise past-only aggregates: shift(1) before any rolling window.'''
    # 注：副作用！这里按 (站, 日期) 重排并重建索引，返回的表已经不是 CSV 原始行序。
    #     后面若要和 raw 对照行，必须按 (Location, Date) 合回去。
    out = df.sort_values(["Location", "Date"]).reset_index(drop=True)
    g = out.groupby("Location", sort=False)
    # 坑：顺序必须是 shift(1) 再 rolling(7)。若直接 rolling(7)，今天是否下雨会被
    #     算进特征，而"今天下雨"与"明天下雨"高度相关 —— 等于偷看答案。
    # transform 保证返回与原表等长的 Series；min_periods=2 让站点开头也能算。
    out["rain7"] = g["RainTodayBin"].transform(lambda s: s.shift(1).rolling(7, min_periods=2).mean())
    out["hum3pm7"] = g["Humidity3pm"].transform(lambda s: s.shift(1).rolling(7, min_periods=2).mean())
    # 注：diff(1) = 今天 - 昨天，同样是严格只用过去。
    out["pres3pm_d1"] = g["Pressure3pm"].transform(lambda s: s.diff(1))
    return out


# all preprocessing lives here, so it is fitted on training folds only
def build_pipeline(model, num_cols, cat_cols):
    '''Median-impute + standardise numerics, mode-impute + one-hot categoricals.'''
    # 注：这个函数返回的是"未拟合"的 Pipeline。放进 cross_validate/GridSearchCV 后，
    #     sklearn 会在每个 fold 内 clone 并只用该 fold 的训练部分 fit ——
    #     "预处理只在训练折上 fit"是结构上保证的，不是靠人自觉。
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), list(num_cols)),
        # 注：handle_unknown="ignore" 是关键 —— E1 的 GroupKFold 测试折里有
        #     训练时没见过的站点，没有它 one-hot 会直接抛 ValueError。
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         list(cat_cols)),
    # 注：关掉列名前缀（默认会变成 num__Humidity3pm），E6 的置换重要性才能
    #     把 0.131 直接对回 Humidity3pm 这个名字。
    ], verbose_feature_names_out=False)
    return Pipeline([("pre", pre), ("clf", model)])


FS = {}
def add_fs(name, num, cat):
    # 注：注册一组特征集；list(...) 是防御性拷贝，防止调用方之后改列表"串味"。
    FS[name] = {"num": list(num), "cat": list(cat)}


# cumulative sets: S1 +calendar, S2 +physical, ... so E3 can attribute each step
# 注：累积式设计 —— 每级只比上一级多一块，E3 用 .diff() 就能算出"这一块值多少分"。
add_fs("S0 baseline", NUM_BASE, CAT_BASE)
add_fs("S1 +calendar", NUM_BASE + CAL, CAT_BASE)
add_fs("S2 +physical", NUM_BASE + CAL + PHYS, CAT_BASE)
add_fs("S3 +missing flags", NUM_BASE + CAL + PHYS + IND, CAT_BASE)
# 注：S3 -> S4 不是只加不减：一边加 6 个 sin/cos，一边把 3 个风向类别列从 cat 里去掉
#     （约 48 列独热），所以它衡量的是"换一种风向编码"的净效应。
add_fs("S4 +circular wind", NUM_BASE + CAL + PHYS + IND + CYC, ["Location", "RainToday"])
add_fs("S5 +rolling lags", NUM_BASE + CAL + PHYS + IND + CYC + ROLL, ["Location", "RainToday"])

# 注：S3 是"合理基线"（32 原始列），给 Task 4/5、E1、E2、E5 的 logistic 用；
#     S5 是"全量特征栈"（38 原始列），给 E4/E5 的 boosting 与 E6 用。
FS_MAIN = FS["S3 +missing flags"]
FS_FINAL = FS["S5 +rolling lags"]
print("feature sets:", list(FS))
print("main set ->", len(FS_MAIN["num"]), "numeric +", len(FS_MAIN["cat"]), "categorical")


# =============================================================================
# ===== cell 14（code）组装建模表与两套时间掩码 =====
# 目的：把 raw 变成"可训练的表"，并预先算好时间切分的布尔掩码，后面所有实验复用。
# =============================================================================

# Assemble the modelling table and the temporal masks shared by all later sections.
# 注：两步特征工程。注意 add_rolling 会重排行序（见 cell 13 注释）。
data = add_features(raw)
data = add_rolling(data)
# unlabelled rows cannot be trained on; next-day rainfall is kept for the 3-class test
# 注：只保留有标签的行；reset_index 让索引变成 0..142192，后面所有掩码都按"位置"对齐。
labeled = data[data.RainTomorrow.notna()].reset_index(drop=True)
labeled["y"] = (labeled.RainTomorrow == "Yes").astype(int)
# 注：为 E5 的 3 类扩展准备"次日降雨量"。
#     坑：这是在**剔除 3,267 条无标签行之后**做的 shift(-1)，可能跨过被删掉的日期，
#     "次日"不严格；只影响 3 类扩展，不影响二分类主结论。
labeled["next_rain"] = labeled.groupby("Location")["Rainfall"].shift(-1)

print(f"modelling table: {labeled.shape[0]:,} rows")
print(f"positive rate  : {labeled.y.mean():.4f}")

# temporal masks: train before 2016, test 2016-2017 (the honest protocol)
# 注：.values 转成 numpy 布尔数组。掩码必须用 numpy 数组而不是 pandas Series，
#     否则索引按"标签"对齐会与 numpy 的 y 按"位置"对齐不一致，静默错位。
mask_tr = (labeled.Date < cutoff).values
mask_te = ~mask_tr
# 注：X_main 是 32 列原始特征（还没编码，编码在 pipeline 里做）。
X_main = labeled[FS_MAIN["num"] + FS_MAIN["cat"]]
y = labeled["y"].values
print(f"temporal split  : train {mask_tr.sum():,} | test {mask_te.sum():,}")
print(f"design matrix   : {X_main.shape[1]} raw columns before encoding")
X_main.head()    # 注：裸表达式，Jupyter 里显示成表


# =============================================================================
# ===== cell 15（markdown）1.6 Deliverables（Task 1 交付说明） =====
# (a) 方法：中位数/众数填补、独热 + 循环编码、标准化，全部封在 pipeline 里；
#     4 个缺失标志、4 个气象派生特征、日历编码、降雨量对数变换。
# (b) 洞察：缺失是"站点 × 年代"的仪器产物（Sunshine 48%，2008 年 14% -> 2017 年 74%，
#     19/49 站恒缺）；删行只留 46.2% 的行和 27 个站、代价 2.2 AUC，所以选填补 + 标志；
#     标签本身可由次日降雨重建，固有噪声 1.2%。
# =============================================================================


# =============================================================================
# ===== cell 16（markdown）2. Data Visualization ／ 2.1 t-SNE 嵌入、散点与 perplexity 敏感性 =====
# Objective（作业原文）：Visualize high-dimensional data in a 2D and/or 3D space using t-SNE.

# 两个嵌入对比：
#   1) 原始尺度：20 个数值/派生特征 -> 中位数填补 -> 标准化 -> PCA(10) -> t-SNE，
#      分别按 Location 和 RainTomorrow 着色；
#   2) 站内归一化：每个特征在**本站内部**做 z-score，去掉各站的气候基线，
#      只留下"日与日之间的异常"。此时还剩下的结构才可能是天气型，而不是站点指纹。
# t-SNE 在按站分层抽的 12,000 行上算（49 x ~245），作者明说了：全量嵌入视觉上一样，
# 只是要多花几分钟。
# =============================================================================


# =============================================================================
# ===== cell 17（code）两版 t-SNE 嵌入 + 机会校正的近邻纯度 =====
# 目的：量化"t-SNE 上看起来的团块，到底是站点还是天气"。
# 做法：先按站分层抽 12k 行（保证 49 个站都出现），再算两个嵌入，
#       最后用 knn_purity 分别对 Location 和 RainTomorrow 打分。
# =============================================================================

# t-SNE pipeline: station-stratified 12k sample -> median impute -> standardise
# -> PCA(10) -> t-SNE, in two variants (raw scale and station-normalised).
# 注：只用原始数值 + 4 个物理派生特征，共 20 列；不含 Location。
TS_NUM = NUM_BASE + PHYS
ts_df = labeled.copy()

# ~245 rows per station keeps all 49 stations visible in the picture
# 注：group_keys=False 避免多一层分组索引；apply 返回每站的抽样结果，
#     再取 .index 回到原表选行。49 x 245 = 12,005 行。
sample_idx = (ts_df.groupby("Location", group_keys=False)
                   .apply(lambda d: d.sample(min(len(d), 245), random_state=RANDOM_STATE))
                   .index)
ts_s = ts_df.loc[sample_idx].reset_index(drop=True)
print(f"t-SNE sample: {len(ts_s):,} rows, {ts_s.Location.nunique()} stations")

# t-SNE on 20 correlated columns would be dominated by the leading PCs
# 注：先填补+标准化，再用 PCA 压到 10 维。20 列高度相关（Temp9am/Temp3pm 等），
#     直接喂 t-SNE 会被前几个主成分主导，PCA 降维同时也算去噪。
X_ts = SimpleImputer(strategy="median").fit_transform(ts_s[TS_NUM])
X_ts = StandardScaler().fit_transform(X_ts)
pca_ts = PCA(n_components=10, random_state=RANDOM_STATE).fit(X_ts)
P_ts = pca_ts.transform(X_ts)
print(f"PCA(10) explains {pca_ts.explained_variance_ratio_.sum():.3f} of the variance")

# station-wise z-score: removes each station's own climate baseline
# second embedding: z-score every feature INSIDE its station to remove the climate offset
# 注：把标准化后的 20 列还原成 DataFrame，再按站点分组求均值/标准差，
#     用 (x - mu)/sd 做站内 z-score。sd=0 的站（该列恒定）用 1 替换避免除零。
grp = ts_s["Location"]
X_st = pd.DataFrame(X_ts, columns=TS_NUM)
mu = X_st.groupby(grp.values).transform("mean")
sd = X_st.groupby(grp.values).transform("std").replace(0, 1)
X_st = ((X_st - mu) / sd).fillna(0.0).values
P_st = PCA(n_components=10, random_state=RANDOM_STATE).fit_transform(X_st)

# same hyper-parameters for both embeddings: any difference is due to the normalisation
# 注：两版嵌入用完全相同的 t-SNE 超参，所以差异只能归因于"是否做了站内归一化"。
#     init="pca" 让结果更稳定；learning_rate="auto" 是 sklearn 的推荐写法。
t0 = time.time()
emb_raw = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto",
               max_iter=750, random_state=RANDOM_STATE).fit_transform(P_ts)
emb_st = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto",
              max_iter=750, random_state=RANDOM_STATE).fit_transform(P_st)
print(f"two t-SNE runs in {time.time() - t0:.1f}s")


def knn_purity(emb, labels, k=30):
    '''Neighbour agreement with a label: observed value, its chance level (sum of squared label
    frequencies) and the chance-normalised score (0 = random, 1 = perfectly separated).
    The chance correction is essential here: 78 % of days are dry, so raw purity for the target
    would look high even for a random embedding.'''
    # 注：k+1 是因为 kneighbors 会把点自己算进去，[..., 1:] 去掉第一列（自己）。
    idx = NearestNeighbors(n_neighbors=k + 1).fit(emb).kneighbors(emb, return_distance=False)[:, 1:]
    lab = np.asarray(labels)
    # 注：obs = 邻居与自己标签相同的比例。
    obs = float(np.mean(lab[idx] == lab[:, None]))
    # 注：chance = 随机猜时恰好同标签的概率 = 各类别频率的平方和。
    #     78% 是"不下雨"，所以不做校正的原始纯度会虚高。
    freq = pd.Series(lab).value_counts(normalize=True).values
    chance = float(np.sum(freq ** 2))
    # 注：机会校正后的分数：(观测 - 机会) / (1 - 机会)，0 表示等同于随机。
    return obs, chance, (obs - chance) / (1 - chance)


rows = {}
for name, emb in [("raw scale", emb_raw), ("station-normalised", emb_st)]:
    rec = {}
    for tgt, lab in [("Location", ts_s.Location.values), ("RainTomorrow", ts_s.RainTomorrow.values)]:
        obs, ch, norm = knn_purity(emb, lab)
        rec[f"obs vs {tgt}"] = round(obs, 3)
        rec[f"chance vs {tgt}"] = round(ch, 3)
        rec[f"normalised vs {tgt}"] = round(norm, 3)
    rows[name] = rec
pur = pd.DataFrame(rows).T
pur.index.name = "embedding"
print("\nHow much of the 2-D neighbourhood structure is explained by station vs by rain?")
display(pur)    # 注：Jupyter 专用

# 注：把四个关键数取成短变量，cell 18 画图标题里要用。
NR_LOC = pur.loc["raw scale", "normalised vs Location"]
NR_RAIN = pur.loc["raw scale", "normalised vs RainTomorrow"]
NS_LOC = pur.loc["station-normalised", "normalised vs Location"]
NS_RAIN = pur.loc["station-normalised", "normalised vs RainTomorrow"]


# =============================================================================
# ===== cell 18（code）三联图：站着色 / 按标签着色 / 去站效应后按标签着色 =====
# 只看图不看数会误判，所以每个子图标题里都写了机会校正后的纯度。
# =============================================================================

# Three views of the same 12k points: station colouring, target colouring, and the
# same points after removing each station's own climate offset.
# 注：49 个站用整数编码 + nipy_spectral 彩色映射。
loc_codes = pd.Categorical(ts_s.Location).codes
rain_codes = (ts_s.RainTomorrow == "Yes").astype(int).values

fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))

# (a) 49 colours: are the visible islands station fingerprints?
ax = axes[0]
# 注：s=5 小点、alpha=0.85、linewidths=0 让 1.2 万个点不糊成一团。
ax.scatter(emb_raw[:, 0], emb_raw[:, 1], c=loc_codes, cmap="nipy_spectral", s=5, alpha=0.85, linewidths=0)
ax.set_title(f"(a) Raw scale, coloured by station\n(49 distinct colours, normalised kNN purity={NR_LOC:.2f})")
ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")

# (b) identical points, coloured by the label instead
# 注：同样的坐标，只换着色变量 —— 这样"图长得不一样"只可能来自标签本身。
ax = axes[1]
for v, lab_, col in [(0, "No rain tomorrow", "#4C72B0"), (1, "Rain tomorrow", "#C44E52")]:
    m = rain_codes == v
    ax.scatter(emb_raw[m, 0], emb_raw[m, 1], c=col, s=5, alpha=0.6, linewidths=0, label=lab_)
ax.set_title(f"(b) Raw scale, coloured by target\n(normalised kNN purity={NR_RAIN:.2f})")
ax.set_xlabel("t-SNE 1"); ax.legend(markerscale=3, loc="best")

# (c) station effect removed: what survives is weather, not geography
# 注：换成站内归一化后的嵌入。若雨的信号还在，说明它不是站点指纹的副产物。
ax = axes[2]
for v, lab_, col in [(0, "No rain tomorrow", "#4C72B0"), (1, "Rain tomorrow", "#C44E52")]:
    m = rain_codes == v
    ax.scatter(emb_st[m, 0], emb_st[m, 1], c=col, s=5, alpha=0.6, linewidths=0, label=lab_)
ax.set_title(f"(c) Station-normalised, coloured by target\n(normalised kNN purity={NS_RAIN:.2f})")
ax.set_xlabel("t-SNE 1"); ax.legend(markerscale=3, loc="best")

fig.suptitle("t-SNE of daily weather observations (n = 12,000, perplexity = 30)", y=1.02)
savefig(fig, "02_tsne_main")
plt.show()


# =============================================================================
# ===== cell 19（code）perplexity 敏感性：结论是不是超参的产物？ =====
# 用 p=5 和 p=50 各重跑一次 t-SNE。如果两次的结论一致，说明不是调参调出来的。
# =============================================================================

# Perplexity sensitivity: if the conclusion survives p=5 and p=50 it is not an
# artefact of that hyper-parameter.
# Perplexity sensitivity: does the conclusion depend on the hyper-parameter?
t0 = time.time()
embs = {}
for p in [5, 50]:
    embs[p] = TSNE(n_components=2, perplexity=p, init="pca", learning_rate="auto",
                   max_iter=750, random_state=RANDOM_STATE).fit_transform(P_ts)
print(f"perplexity sweep in {time.time() - t0:.1f}s")

# normalised purity is printed for both settings so the panels are comparable
# 注：图标题里直接写该 perplexity 下的站纯度，让两张图可以"带着数字"比较。
fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
for ax, p in zip(axes, [5, 50]):
    ax.scatter(embs[p][:, 0], embs[p][:, 1], c=loc_codes, cmap="nipy_spectral", s=4, alpha=0.85, linewidths=0)
    ax.set_title(f"perplexity = {p}  (normalised purity vs station = "
                 f"{knn_purity(embs[p], ts_s.Location.values)[2]:.2f})")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
fig.suptitle("Perplexity sensitivity (same sample, raw scale)", y=1.02)
savefig(fig, "03_tsne_perplexity")
plt.show()


# =============================================================================
# ===== cell 20（markdown）2.2 Observed patterns and deliverables（发现与交付） =====
#   · (a) 整体是一团，但局部被站点支配：30 近邻与 Location 一致率 0.124，机会水平
#     0.020（站点频率平方和），约 6 倍；机会校正后 0.11。站点表现为"细碎斑驳"，
#     不是清晰分离的岛；
#   · 站内 z-score 后，对 Location 的纯度掉到 0.03（等同机会）——斑驳是各站气候基线
#     （Perth 干热、Darwin 湿）造成的；剩下的是天气型的连续谱，不是离散分组；
#   · 雨不一样：在 (b)(c) 中呈**平滑梯度**，站内归一化前后纯度 0.31 -> 0.29，
#     说明这是真实天气信号；但两类在大部分区域重叠，二维不可分；
#   · perplexity 5 vs 50 只改变局部团块，结论不变。
#   · 对后续的启示：雨是"梯度问题"不是"分组问题"（Task 3 会定量确认），
#     二维不够，模型需要完整特征（Task 4 用 32 列，编码后约 126 列）。
# =============================================================================


# =============================================================================
# ===== cell 21（markdown）3. Clustering Analysis ／ 3.1 聚类空间、算法与 k 的选择 =====
# Objective（作业原文）：Group data points into clusters and evaluate the clustering quality.

# 表示：20 个数值/派生特征 -> 中位数填补 -> 标准化 -> PCA(10)。
# 刻意**不放 Location**：如果聚类还能还原站点，那才是发现，而不是编码造成的假象。
# 协议：k=2..10 用肘部 + 轮廓系数扫；然后在同一个 15,000 行子样本上比较三种算法
# （K-means / Ward 层次 / GMM）的多个内部指标，外加两个外部标准：
# 与 Location 的 ARI/NMI、与 RainTomorrow 的 ARI/NMI。
# =============================================================================


# =============================================================================
# ===== cell 22（code）聚类空间构造 + k 扫描（4 个内部指标） =====
# 目的：先定"在哪个空间里聚类"和"k 大概取多少"，再谈算法比较。
# =============================================================================

# Cluster space (20 features -> PCA(10), 91 % variance) and the k sweep with four
# internal indices computed on one common 15k subsample.
# 注：和 t-SNE 用同一套 20 列（NUM_BASE + PHYS），同样先填补再标准化。
CLU_NUM = NUM_BASE + PHYS
# Location is deliberately excluded: if clusters recover stations, that is a finding
Xc = SimpleImputer(strategy="median").fit_transform(labeled[CLU_NUM])
Xc = StandardScaler().fit_transform(Xc)
pca_c = PCA(n_components=10, random_state=RANDOM_STATE).fit(Xc)
Z = pca_c.transform(Xc)
print(f"clustering space: {Z.shape}, PCA(10) variance explained = "
      f"{pca_c.explained_variance_ratio_.sum():.3f}")

# silhouette is O(n^2) and cannot be computed on 142k rows
# 注：轮廓系数是 O(n^2)，14 万行算不动，所以固定抽 15,000 行；
#     固定同一个 RandomState，保证后面所有算法、所有 k 用的是**同一批行**。
rs = np.random.RandomState(RANDOM_STATE)
sub = rs.choice(len(Z), 15000, replace=False)
Z_sub = Z[sub]
loc_sub = labeled.Location.values[sub]
rain_sub = labeled.RainTomorrow.values[sub]

ks = list(range(2, 11))
sweep = []
# centres fitted on ALL rows, indices evaluated on the SAME subsample for every k
# 注：聚类中心在**全量**上拟合并打标签，但指标只在 15k 子样本上算 ——
#     这样每一行的 k 都在同一批评分数据上比较，k 之间的差异才可比。
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
    lab_sub = km.labels_[sub]
    sweep.append(dict(k=k, inertia=km.inertia_,
                      silhouette=silhouette_score(Z_sub, lab_sub, random_state=RANDOM_STATE),
                      davies_bouldin=davies_bouldin_score(Z_sub, lab_sub),
                      calinski=calinski_harabasz_score(Z_sub, lab_sub)))
sweep = pd.DataFrame(sweep).set_index("k")
display(sweep.round(3))    # 注：Jupyter 专用


# =============================================================================
# ===== cell 23（code）三条选 k 的曲线 + 按轮廓系数定 k =====
# 目的：把"k 该怎么选"的争议摊开给读者看，而不是假装只有一个正确答案。
# =============================================================================

# Elbow / silhouette / Davies-Bouldin curves, then pick k from the silhouette maximum.
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
axes[0].plot(sweep.index, sweep.inertia, "o-", color="#4C72B0")
axes[0].set_title("Elbow (inertia within-cluster SS)"); axes[0].set_xlabel("k")
axes[1].plot(sweep.index, sweep.silhouette, "o-", color="#55A868")
axes[1].set_title("Silhouette (higher is better)"); axes[1].set_xlabel("k")
axes[2].plot(sweep.index, sweep.davies_bouldin, "o-", color="#C44E52")
axes[2].set_title("Davies-Bouldin (lower is better)"); axes[2].set_xlabel("k")
fig.suptitle("Choosing k for K-means (15,000-row subsample)", y=1.03)
savefig(fig, "04_k_selection")
plt.show()

# 注：直接用轮廓系数最大的 k；注释坦白"肘部和轮廓可能不一致，所以明确报告"。
K_BEST = int(sweep.silhouette.idxmax())
print("best k by silhouette:", K_BEST,
      "| note the elbow and the silhouette may disagree -> reported explicitly")


# =============================================================================
# ===== cell 24（code）三种算法在同一 k、同一样本、同一指标下比较 =====
# 只有"聚类假设"不同（球状/层次/全协方差高斯），所以差异可归因于算法本身。
# =============================================================================

# Three algorithms compared at the SAME k, on the SAME sample, with the SAME indices.
# Only the cluster assumption changes, so any difference is attributable to it.
# 注：n_init=10 降低 K-means 落进局部最优的概率；
#     GMM 用 covariance_type="full"（允许椭球簇），这是它能发现"非球形结构"的原因。
algos = {
    "K-means": KMeans(n_clusters=K_BEST, n_init=10, random_state=RANDOM_STATE).fit(Z_sub),
    "Ward hierarchical": AgglomerativeClustering(n_clusters=K_BEST, linkage="ward").fit(Z_sub),
    "Gaussian mixture": GaussianMixture(n_components=K_BEST, covariance_type="full",
                                        n_init=3, random_state=RANDOM_STATE).fit(Z_sub),
}

comp = []
# internal indices = geometry, ARI/NMI = does the partition mean anything?
# 注：内部指标（轮廓/DB/CH）只看几何质量；ARI/NMI 看这个划分与"站"、"雨"有没有关系。
#     注：GMM 没有 labels_ 属性，只能用 predict 得到每个点的簇号。
for name, m in algos.items():
    lab_sub = m.labels_ if hasattr(m, "labels_") else m.predict(Z_sub)
    comp.append({
        "algorithm": name,
        "silhouette": silhouette_score(Z_sub, lab_sub, random_state=RANDOM_STATE),
        "davies_bouldin": davies_bouldin_score(Z_sub, lab_sub),
        "calinski_harabasz": calinski_harabasz_score(Z_sub, lab_sub),
        "ARI vs Location": adjusted_rand_score(loc_sub, lab_sub),
        "NMI vs Location": normalized_mutual_info_score(loc_sub, lab_sub),
        "ARI vs RainTomorrow": adjusted_rand_score(rain_sub, lab_sub),
        "NMI vs RainTomorrow": normalized_mutual_info_score(rain_sub, lab_sub),
    })
comp = pd.DataFrame(comp).set_index("algorithm").round(3)
print(f"Cluster-quality comparison (k = {K_BEST}, 15,000 rows)")
display(comp)    # 注：Jupyter 专用
# 注：顺手把这张对比表存成 CSV，报告里可直接引用（它是表不是图，所以也放在 figures/）。
comp.to_csv(FIG_DIR / "clustering_comparison.csv")


# =============================================================================
# ===== cell 25（code）稳健性：结论是不是只在 k=2 成立？ =====
# 对 k=2..7 每个 k 都算一次 ARI/NMI，说明"聚类与站、与雨都无关"不是选 k 的巧合。
# =============================================================================

# Robustness of the 'no external agreement' claim: repeat it for every k from 2 to 7,
# so the conclusion cannot be an artefact of the chosen k.
# Does ANY k align the clusters with the stations or with the target?
rows = []
for k in range(2, 8):
    lab = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(Z_sub)
    rows.append({"k": k,
                 "silhouette": silhouette_score(Z_sub, lab, random_state=RANDOM_STATE),
                 "ARI vs Location": adjusted_rand_score(loc_sub, lab),
                 "NMI vs Location": normalized_mutual_info_score(loc_sub, lab),
                 "ARI vs RainTomorrow": adjusted_rand_score(rain_sub, lab)})
agreement = pd.DataFrame(rows).set_index("k").round(3)
print("Agreement of K-means partitions with the external variables, across k")
display(agreement)    # 注：Jupyter 专用


# =============================================================================
# ===== cell 26（code）全量重拟合 + 簇画像 + 主导站点检查 + 可视化 =====
# 目的：k=2 的两个簇到底是什么？并检验"簇是不是某个站的马甲"。
# =============================================================================

# Refit the winning algorithm on the full table, profile the clusters, and show them
# next to the same points coloured by the label.
# Full-data assignment with the winning algorithm, then profile the clusters
# 注：按内部指标挑出"赢家"（这里是 K-means），再在**全量 142,193 行**上重拟合。
best_name = comp["silhouette"].idxmax()
km_full = KMeans(n_clusters=K_BEST, n_init=10, random_state=RANDOM_STATE).fit(Z)
labeled["cluster"] = km_full.labels_    # 注：给 labeled 加一列簇号，供画像统计用

# 注：画像 = 每个簇的行数、下雨率、几个代表性气象量的均值，用来给簇起名字。
prof = (labeled.groupby("cluster")
        .agg(n=("y", "size"), rain_rate=("y", "mean"),
             Humidity3pm=("Humidity3pm", "mean"), Pressure3pm=("Pressure3pm", "mean"),
             TempRange=("TempRange", "mean"), Sunshine=("Sunshine", "mean"),
             Rainfall=("Rainfall", "mean")))
print(f"winning algorithm = {best_name}; cluster profile on all {len(labeled):,} rows")
display(prof.round(3))    # 注：Jupyter 专用

# if a cluster were a station artefact, one station would dominate it
# 注：如果某个簇其实是"某个站"，那簇内占比最高的站会非常突出。这里只有 3–5%，
#     说明簇不是站点。
dom = (labeled.groupby("cluster")["Location"]
       .apply(lambda s: s.value_counts(normalize=True).iloc[0]))
print("\nshare of the single most frequent station inside each cluster:")
print(dom.round(3).to_string())
fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

# (a) 同一批 15k 点，按簇着色，投影到前两个主成分上
ax = axes[0]
pc = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Z_sub)
sc = ax.scatter(pc[:, 0], pc[:, 1], c=algos[best_name].labels_ if hasattr(algos[best_name], "labels_")
                else algos[best_name].predict(Z_sub), cmap="tab10", s=5, alpha=0.8, linewidths=0)
ax.set_title(f"(a) {best_name}, k={K_BEST} (PCA-2 view)")
ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")

# (b) 同样的点，改成按是否下雨着色：两团颜色混在一起 = 簇和雨无关
ax = axes[1]
sc2 = ax.scatter(pc[:, 0], pc[:, 1], c=(rain_sub == "Yes").astype(int), cmap="coolwarm",
                 s=5, alpha=0.6, linewidths=0)
ax.set_title("(b) same points coloured by RainTomorrow")
ax.set_xlabel("PC 1")
fig.suptitle("Clusters vs target: groups are climatic, not rainy", y=1.02)
savefig(fig, "05_clusters")
plt.show()


# =============================================================================
# ===== cell 27（markdown）3.2 Comparison and justification of the algorithms（对比与论证） =====
#   · 内部指标互相矛盾、绝对质量差：轮廓系数在 k=2 最高（0.180）之后单调下降；
#     CH 单调下降；DB 在另一端最小（k=9 时 1.76）。轮廓 0.18 意味着簇高度重叠，
#     这是"弱聚类"数据，硬说某个 k 是"正确"的只是指标选择的产物；
#   · K-means 在每个内部指标上都赢（轮廓 0.179 vs 0.125/0.126），而且只有它能
#     便宜地在 14 万行上重拟合；
#   · k=2 的画像：湿/多云型 vs 干/晴型，下雨率 29.9% vs 12.5%（2.4 倍）——
#     这是对澳洲天气的有用描述性划分；
#   · 但它既不是雨的分类器，也不是站点探测器：与 Location 的 ARI 只有 0.007，
#     与标签的 ARI 只有 0.003；k=2..7 全都如此。唯一与目标有较强关联的是全协方差
#     GMM（ARI 0.175）——说明"与雨有关的结构是非球形、不均衡的"，轮廓系数看不见它；
#   · 结论：聚类在这里只作描述性使用，预测交给 Task 4 的监督学习。
# =============================================================================


# =============================================================================
# ===== cell 28（markdown）4. Prediction: Training and Testing ／ 4.1 目标、模型、划分与混淆矩阵 =====
# Objective（作业原文）：Train supervised learning algorithms and assess its performance.

#   · 目标：RainTomorrow，二分类，22.4% 正例；
#   · 模型：作业要求的两个"简单可解释"类 —— 深度受限的决策树（非线性、轴对齐切分）
#           和逻辑回归（线性、天然校准）；两者走同一个预处理 pipeline，
#           所以比较的是模型类本身；
#   · 划分：作业要求的 70/30 分层随机划分；每个模型在 训练集/测试集/全集 上各出
#           一张混淆矩阵（共 6 张）。时间切分和站点分组放到 E1，因为随机划分虽然
#           是作业要求，但对面板数据并不"诚实"。
# =============================================================================


# =============================================================================
# ===== cell 29（code）70/30 随机划分 + 训练两个简单模型 =====
# 目的：先拿到"作业口径"的基线，再谈改进。
# =============================================================================

# Task 4 setup: the mandated 70/30 stratified random split and the two required
# simple model classes, both behind the same preprocessing pipeline.
# 注：stratify=y 保证训练/测试的正例率一致（0.224），否则小样本下会有偏。
X = X_main
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
print(f"train {X_tr.shape[0]:,} rows ({y_tr.mean():.3f} positive) | "
      f"test {X_te.shape[0]:,} rows ({y_te.mean():.3f} positive)")

# depth limit 6 and min_samples_leaf 50 keep the tree off single days
# 注：max_depth=6 + min_samples_leaf=50 是"防过拟合"的保守设定，
#     不让树记住某一天；代价是表达力有限（后面 Task 5 会再调）。
MODELS = {
    "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=RANDOM_STATE),
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
}

# identical pipeline for both models, so the comparison isolates the model class
fitted = {}
for name, est in MODELS.items():
    t0 = time.time()
    # 注：每次 build_pipeline 都是新的未拟合对象；这里在训练集上 fit 一次。
    pipe = build_pipeline(est, FS_MAIN["num"], FS_MAIN["cat"]).fit(X_tr, y_tr)
    fitted[name] = pipe
    tr_acc = pipe.score(X_tr, y_tr)
    te_acc = pipe.score(X_te, y_te)
    print(f"{name:22s} fitted in {time.time() - t0:5.1f}s | train acc {tr_acc:.4f} | test acc {te_acc:.4f}")


# =============================================================================
# ===== cell 30（code）6 张混淆矩阵 + 指标总表 =====
# 目的：作业要求"训练集、测试集、全集各评一次"，这里一次画完并汇总成一张表。
# =============================================================================

# Score both models on train / test / entire (3 sets each) and draw six confusion
# matrices, exactly as the specification asks.
def score_on(pipe, X_, y_):
    # 注：在给定数据上算一套指标 + 混淆矩阵；返回 (指标字典, 正类概率)。
    p = pipe.predict_proba(X_)[:, 1]
    yhat = (p >= 0.5).astype(int)      # 注：默认阈值 0.5（E5 会讨论该不该换）
    cm = confusion_matrix(y_, yhat)
    return dict(acc=accuracy_score(y_, yhat), prec=precision_score(y_, yhat),
                rec=recall_score(y_, yhat), f1=f1_score(y_, yhat),
                auc=roc_auc_score(y_, p), cm=cm), p


# three evaluation sets per model; 'Entire' is a weighted average of the other two
# 注：results 用 (模型名, 数据集名) 双键存所有结果，后面 Task 5 直接复用。
sets = {"Train": (X_tr, y_tr), "Test": (X_te, y_te), "Entire": (X, y)}
results, probs = {}, {}
for name, pipe in fitted.items():
    for sname, (X_, y_) in sets.items():
        results[(name, sname)], probs[(name, sname)] = score_on(pipe, X_, y_)

# rows = models, columns = train / test / entire
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for i, name in enumerate(fitted):
    for j, sname in enumerate(sets):
        cm = results[(name, sname)]["cm"]
        # 注：values_format=",d" 让格子里显示带千分位的整数。
        ConfusionMatrixDisplay(cm, display_labels=["No", "Yes"]).plot(
            ax=axes[i, j], colorbar=False, cmap="Blues", values_format=",d")
        r = results[(name, sname)]
        axes[i, j].set_title(f"{name} — {sname}\nacc={r['acc']:.3f}  F1={r['f1']:.3f}  "
                             f"recall={r['rec']:.3f}", fontsize=9)
fig.suptitle("Task 4 — confusion matrices on train / test / entire set", y=1.00)
fig.tight_layout()
savefig(fig, "06_confusion_matrices")
plt.show()

# 注：字典推导式把 (模型, 数据集) 双键摊平成"模型 | 数据集"的字符串索引，再转置成行。
summary = pd.DataFrame({f"{m} | {s}": {"acc": v["acc"], "precision": v["prec"], "recall": v["rec"],
                                       "F1": v["f1"], "AUC": v["auc"]}
                        for (m, s), v in results.items()}).T.round(3)
display(summary)    # 注：Jupyter 专用


# =============================================================================
# ===== cell 31（code）两特征决策边界（只作示意） =====
# 目的：直观展示"只靠湿度和气压两个特征，能不能把雨分开"。
# 注意：这只是插图，不进入任何指标；而且 imputer/scaler 是在全量数据上 fit 的。
# =============================================================================

# Decision boundary: only two features can be drawn, so every other column is held
# at its median. This is an illustration, not a model summary.
# Decision boundary: a 2-feature illustration (all other variables held at their median)
# 注：只取两列，各自填补+标准化，然后在二维平面上画出 P(rain) 的等高线。
two = ["Humidity3pm", "Pressure3pm"]
imp2 = SimpleImputer(strategy="median").fit(labeled[two])
sc2_ = StandardScaler().fit(imp2.transform(labeled[two]))
Xs = sc2_.transform(imp2.transform(labeled[two]))

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
# 注：这里的树更深（depth=4）但叶子更大（min_samples_leaf=200），只是为了边界好看，
#     和 Task 4 的模型不是同一个配置。
for ax, (name, est) in zip(axes, [("Decision Tree", DecisionTreeClassifier(
        max_depth=4, min_samples_leaf=200, random_state=RANDOM_STATE)),
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]):
    est.fit(Xs, y)
    # 注：在 [-2.5, 2.5]^2 的网格上（标准化尺度）逐点预测，得到概率曲面。
    xx, yy = np.meshgrid(np.linspace(-2.5, 2.5, 300), np.linspace(-2.5, 2.5, 300))
    zz = est.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=12, cmap="coolwarm", alpha=0.55)   # 概率填充
    ax.contour(xx, yy, zz, levels=[0.5], colors="k", linewidths=1.2)  # 0.5 等值线
    # 注：抽 2500 个点当散点底图，避免 14 万点糊死。
    m = np.random.RandomState(0).choice(len(Xs), 2500, replace=False)
    ax.scatter(Xs[m, 0], Xs[m, 1], c=y[m], cmap="coolwarm", s=4, edgecolors="none", alpha=0.5)
    ax.set_title(f"{name}: P(rain tomorrow)  (2 features only)")
    ax.set_xlabel("Humidity3pm (standardised)"); ax.set_ylabel("Pressure3pm (standardised)")
fig.suptitle("Decision boundaries on two informative features", y=1.02)
savefig(fig, "07_decision_boundary")
plt.show()
print("The 2-feature illustration is intentionally weak: it shows that no axis-aligned cut on "
      "humidity/pressure alone can separate the classes — most of the signal is multivariate.")


# =============================================================================
# ===== cell 32（markdown）4.2 Interpretation and comparison of the algorithms（结果解读与对比） =====
#   · 逻辑回归在每个指标上都赢树：AUC 0.873 vs 0.843、F1 0.609 vs 0.558、
#     recall 0.521 vs 0.451，精确率几乎相同（0.733 vs 0.729）。32 个特征下，
#     湿度/气压与"下雨对数几率"近似单调，线性模型没有浪费数据；
#   · 两个模型都**没有训练-测试差距**（0.8492 vs 0.8499；0.8395 vs 0.8397）：
#     10 万行训练、30% 留出、深度限制 6 —— 随机划分根本暴露不出过拟合。
#     这是重要的反面观察：方差问题要到交叉验证（Task 5）和时间/站点切分（E1）才现形；
#   · "全集"那行只是前两行的加权平均（99,535 / 42,658），只为满足作业要求；
#   · 持续性基线很强：直接预测"明天 = 今天"，准确率 76.2%、recall 0.468，
#     比深度受限的树（0.451）还高。所以"只赢准确率"不算赢，要看 recall/AUC。
# =============================================================================


# =============================================================================
# ===== cell 33（markdown）5. Evaluation and Choice of Prediction Model ／ 5.1 指标、ROC/AUC 与验证 =====
# Objective（作业原文）：Analyze and improve the models' performance.

# 四步：1) 从混淆矩阵算 acc/prec/recall/F1；2) ROC + PR 曲线（22% 基率下 ROC 偏乐观）；
#       3) 只用训练集做 3 折 GridSearchCV；4) 学习曲线诊断过/欠拟合。
# =============================================================================


# =============================================================================
# ===== cell 34（code）从混淆矩阵反推 TP/FP/FN/TN 与指标 =====
# 目的：让"指标是怎么算出来的"可核对 —— 表和混淆矩阵对得上。
# =============================================================================

# Rebuild the Task 4 metrics from the stored confusion matrices and add the raw
# TP / FP / FN / TN counts that the metric formulas are based on.
# 注：results 的键是 "模型 | 数据集" 字符串，split(" | ") 再把双键拆回来查字典。
met = pd.DataFrame({
    f"{m} | {s}": {"accuracy": v["acc"], "precision": v["prec"], "recall": v["rec"],
                   "F1": v["f1"], "AUC": v["auc"]}
    for (m, s), v in results.items()}).T
met["TP"] = [results[tuple(k.split(" | "))]["cm"][1, 1] for k in met.index]
met["FP"] = [results[tuple(k.split(" | "))]["cm"][0, 1] for k in met.index]
met["FN"] = [results[tuple(k.split(" | "))]["cm"][1, 0] for k in met.index]
met["TN"] = [results[tuple(k.split(" | "))]["cm"][0, 0] for k in met.index]
print("Metrics reconstructed from the Task 4 confusion matrices")
display(met[["TP", "FP", "FN", "TN", "accuracy", "precision", "recall", "F1", "AUC"]].round(4))  # 注：Jupyter 专用


# =============================================================================
# ===== cell 35（code）ROC 与 PR 曲线 =====
# 为什么两条都要：22% 正例下 ROC-AUC 会显得乐观，PR 曲线（及其 AP）更能反映
# "告警系统实际会面对什么"。
# =============================================================================

# ROC and precision-recall curves. With a 22 % positive rate ROC-AUC is optimistic,
# so the PR curve (and its AP) is the more informative panel.
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
for name in fitted:
    p = probs[(name, "Test")]           # 注：测试集上的正类概率（cell 30 存下的）
    fpr, tpr, _ = roc_curve(y_te, p)
    axes[0].plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={roc_auc_score(y_te, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_te, p)
    axes[1].plot(rc, pr, lw=1.8, label=f"{name} (AP={average_precision_score(y_te, p):.3f})")

axes[0].plot([0, 1], [0, 1], "k--", lw=0.9, label="chance")
axes[0].set_xlabel("false positive rate"); axes[0].set_ylabel("true positive rate")
axes[0].set_title("ROC — testing set"); axes[0].legend(loc="lower right")

# 注：PR 图的水平虚线是"随机猜"的精度 = 正例率，比 ROC 的对角线更直观。
axes[1].axhline(y_te.mean(), color="k", ls="--", lw=0.9, label=f"prevalence={y_te.mean():.2f}")
axes[1].set_xlabel("recall"); axes[1].set_ylabel("precision")
axes[1].set_title("Precision-Recall — testing set"); axes[1].legend(loc="upper right")
fig.suptitle("Task 5 — ROC and PR curves", y=1.02)
savefig(fig, "08_roc_pr")
plt.show()


# =============================================================================
# ===== cell 36（code）网格搜索：只用训练集，测试集不参与选参 =====
# 目的：量化"调参能拿回多少"。搜索目标统一是 ROC-AUC，refit=True 记住最优模型。
# =============================================================================

# Validation: GridSearchCV runs inside the training split only, so the test set
# never influences the selected hyper-parameters.
# 注：参数名前缀 "clf__" 对应 Pipeline 里分类器那一步的名字（见 build_pipeline）。
grids = {
    "Decision Tree": (MODELS["Decision Tree"],
                      {"clf__max_depth": [4, 6, 8, 10],
                       "clf__min_samples_leaf": [20, 50]}),
    "Logistic Regression": (MODELS["Logistic Regression"],
                            {"clf__C": [0.01, 0.1, 1.0, 10.0],
                             "clf__class_weight": [None, "balanced"]}),
}

# refit=True keeps the best estimator so it can be scored on the untouched test set
tuned, tune_rows = {}, []
for name, (est, grid) in grids.items():
    t0 = time.time()
    # 注：cv=StratifiedKFold(3) 只用 X_tr/y_tr，所以选参过程完全看不到测试集。
    gs = GridSearchCV(build_pipeline(est, FS_MAIN["num"], FS_MAIN["cat"]), grid,
                      scoring="roc_auc", cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
                      n_jobs=1, refit=True)
    gs.fit(X_tr, y_tr)
    tuned[name] = gs.best_estimator_    # 注：最优模型（已在全部训练集上 refit 过）
    p = gs.predict_proba(X_te)[:, 1]    # 注：现在才第一次接触测试集
    yhat = (p >= 0.5).astype(int)
    tune_rows.append({"model": name, "best params": gs.best_params_,
                      "CV AUC": gs.best_score_,
                      "test AUC": roc_auc_score(y_te, p),
                      "test F1": f1_score(y_te, yhat),
                      "test recall": recall_score(y_te, yhat),
                      "sec": time.time() - t0})
print("Validation (3-fold GridSearchCV on the training split only)")
display(pd.DataFrame(tune_rows).set_index("model").round(4))    # 注：Jupyter 专用


# =============================================================================
# ===== cell 37（code）学习曲线：过拟合还是欠拟合？ =====
# 训练 AUC 与 3 折 CV AUC 的差距就是"泛化间隙"：间隙大 = 方差问题（数据不够/太复杂），
# 两者都低 = 偏差问题（模型太简单）。
# =============================================================================

# Learning curves: how far apart are train and CV AUC, and does the gap close as
# more data are added? This is where over-/under-fitting becomes visible.
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
for ax, name in zip(axes, ["Decision Tree", "Logistic Regression"]):
    # 注：train_sizes 用比例（0.15~1.0），sklearn 会换算成具体行数返回。
    #     这里用的是调参后的模型（tuned[name]），即 Task 5 的最终版本。
    sizes, tr_sc, cv_sc = learning_curve(
        tuned[name], X_tr, y_tr, train_sizes=np.linspace(0.15, 1.0, 5),
        cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
        scoring="roc_auc", n_jobs=1)
    ax.plot(sizes, tr_sc.mean(1), "o-", label="training AUC")
    # 注：fill_between 画 ±1 倍标准差，表示 3 折之间的波动范围。
    ax.fill_between(sizes, tr_sc.mean(1) - tr_sc.std(1), tr_sc.mean(1) + tr_sc.std(1), alpha=0.15)
    ax.plot(sizes, cv_sc.mean(1), "s-", label="3-fold CV AUC")
    ax.fill_between(sizes, cv_sc.mean(1) - cv_sc.std(1), cv_sc.mean(1) + cv_sc.std(1), alpha=0.15)
    # 注：用灰色区域直接标出两条曲线之间的"泛化间隙"。
    ax.fill_between(sizes, tr_sc.mean(1), cv_sc.mean(1), color="grey", alpha=0.15,
                    label="generalisation gap")
    ax.set_title(name); ax.set_xlabel("training rows"); ax.set_ylabel("ROC-AUC")
    ax.legend(loc="lower right")
    # 注：把每个采样点的数字也打印出来，便于写报告时引用。
    print(f"\n{name}")
    print(pd.DataFrame({"train rows": sizes, "train AUC": tr_sc.mean(1), "CV AUC": cv_sc.mean(1),
                        "gap": tr_sc.mean(1) - cv_sc.mean(1)}).round(4).to_string(index=False))
fig.suptitle("Learning curves — is the model over- or under-fitting?", y=1.03)
savefig(fig, "09_learning_curves")
plt.show()


# =============================================================================
# ===== cell 38（markdown）5.2 Discussion (100-200 words) 与交付 =====
# 5.2 discussion: which model is better, and why (deliverable 3, 100-200 words).

# 测试集上两个调参后模型接近（树 0.855 / 逻辑回归 0.874），但错误结构完全不同：
#   · 树选了 depth=10，F1 0.558->0.576，recall 仍只有 0.486 —— 加容量只买到排序质量；
#   · 逻辑回归收益更大：C=0.1 + class_weight="balanced"，recall 0.521->0.774，
#     F1 0.609->0.630，AUC 几乎不变 —— 限制它的是**决策规则**，不是表示能力；
#   · 学习曲线：树在每个训练规模下都有明显间隙（0.052 -> 0.031），逻辑回归几乎为零
#     （0.009 -> 0.002），所以树的误差是方差， remedies 是更多数据/更强剪枝，不是更深；
#   · accuracy 全在 0.84–0.85，对选模型毫无区分度；PR-AUC(~0.74) 远低于 ROC-AUC(0.87)。
# =============================================================================


# =============================================================================
# ===== cell 39（markdown）开放性探索：六个实验 =====
# 每个实验都挂在前文观察到的一个具体弱点上：
#   E1 划分协议审计（随机/时间/站点分组）—— 随机划分有多乐观？
#   E2 交叉验证下的模型比较（5 类）—— 到底哪类模型最好？
#   E3 特征消融（S0→S5）—— 哪一步特征工程真正有用？
#   E4 随机超参搜索（boosting）—— 模型里还剩多少空间？
#   E5 阈值、成本与校准 + 3 类扩展 —— 该部署哪条决策规则？
#   E6 置换重要性 —— 模型学的是气象还是站点？
# =============================================================================


# =============================================================================
# ===== cell 40（markdown）E1：作业要求的随机划分诚实吗？ =====
# 面板有强序列相关（P(雨|今天雨)=0.46 vs 0.15）和 49 种气候，所以三种协议：
#   随机 70/30（Task 4 的口径）、时间切分（训练 <2016，测试 2016–2017）、
#   站点分组（GroupKFold 5 折，测试折全是模型没见过的站 = 新站部署场景）。
# =============================================================================


# =============================================================================
# ===== cell 41（code）同一批模型 × 三种划分，只换评估协议 =====
# 目的：把"随机划分的乐观程度"量化成 AUC 差值。
# 关键：三个协议里的预处理都由 build_pipeline 在每个训练部分重新 fit，不存在泄漏。
# =============================================================================

# E1 - protocol sensitivity: the same three models under three evaluation designs.
# Only the split changes, so the AUC differences measure the split, not the model.
# 注：三个模型覆盖"线性 / 单树 / 集成"，让结论不依赖某一类模型。
prot_models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=RANDOM_STATE),
    "Gradient Boosting": HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1,
                                                        early_stopping=False, random_state=RANDOM_STATE),
}
# GroupKFold needs the station id so that no station appears in both folds
# 注：groups 必须和 X_main/y 等长、按位置对应。
groups = labeled.Location.values
rows = []
for name, est in prot_models.items():
    # 注：注意这里先建 pipeline 再分别 fit —— 每个协议都重新 fit 一遍，
    #     绝不复用上一个协议的拟合结果。
    pipe = build_pipeline(est, FS_MAIN["num"], FS_MAIN["cat"])
    # (a) random split
    pipe.fit(X_tr, y_tr)
    p = pipe.predict_proba(X_te)[:, 1]
    rows.append({"model": name, "protocol": "random 70/30",
                 "AUC": roc_auc_score(y_te, p), "F1": f1_score(y_te, (p >= .5).astype(int)),
                 "recall": recall_score(y_te, (p >= .5).astype(int))})
    # (b) temporal split
    # 注：用时间掩码切 X_main/y，模型必须外推到未来两年。
    pipe.fit(X_main[mask_tr], y[mask_tr])
    p = pipe.predict_proba(X_main[mask_te])[:, 1]
    rows.append({"model": name, "protocol": "temporal",
                 "AUC": roc_auc_score(y[mask_te], p), "F1": f1_score(y[mask_te], (p >= .5).astype(int)),
                 "recall": recall_score(y[mask_te], (p >= .5).astype(int))})
    # (c) leave-stations-out (out-of-fold predictions)
    # out-of-fold predictions: every row scored by a model that never saw its station
    # 注：5 折里每折轮流当测试集，最后把 5 份预测拼成"每一行都由没见过它所在站的模型打分"。
    #     oof 初始化全零，因为 GroupKFold 会覆盖所有行。
    oof = np.zeros(len(y))
    for tr_i, te_i in GroupKFold(n_splits=5).split(X_main, y, groups):
        pp = build_pipeline(est, FS_MAIN["num"], FS_MAIN["cat"]).fit(X_main.iloc[tr_i], y[tr_i])
        # 注：用 .iloc 按位置取行，和 oof[te_i] 的位置索引保持一致。
        oof[te_i] = pp.predict_proba(X_main.iloc[te_i])[:, 1]
    rows.append({"model": name, "protocol": "unseen stations (5-fold)",
                 "AUC": roc_auc_score(y, oof), "F1": f1_score(y, (oof >= .5).astype(int)),
                 "recall": recall_score(y, (oof >= .5).astype(int))})

# rows are (model, protocol) -> pivot into a model x protocol table
# 注：pivot 出多层列（AUC/F1 × 三种协议），方便直接读"同一模型跨协议"的差异。
proto = pd.DataFrame(rows).pivot(index="model", columns="protocol", values=["AUC", "F1"]).round(3)
print("Protocol sensitivity: the same models, three evaluation designs")
display(proto)    # 注：Jupyter 专用

# 注：核心数字 —— 随机划分 AUC 减"未见站点" AUC，就是"复用站点带来的乐观量"。
drop = (proto[("AUC", "random 70/30")] - proto[("AUC", "unseen stations (5-fold)")]).sort_values(
    ascending=False)
print("\nAUC inflation of the mandated random split over the realistic station split:")
print(drop.round(3).to_string())


# =============================================================================
# ===== cell 42（markdown）E1 结果 =====
# 随机划分对每个模型都最乐观，站点分组最悲观。相对"未见站点"的高估：
# 梯度提升 +0.020（0.892 -> 0.872）、逻辑回归 +0.013、树 +0.012；
# 时间协议居中（0.878 / 0.860 / 0.825）—— 说明乐观主要来自"复用站点"，
# 而不是"复用相邻的日子"。
# 两个后果：(1) Task 4/5 的数字都应读作"内插估计"，换成新站会掉约 2 个 AUC 点；
# (2) 差距随模型容量增大，正是"在利用站点基准率"的特征 —— 与 E6 中 Location
# 排第四互相印证。
# =============================================================================


# =============================================================================
# ===== cell 43（markdown）E2：交叉验证比较五类模型 =====
# 5 个模型类、3 折分层 CV、同一特征集。贵的模型在分层子样本上评（RF/boosting 5 万行，
# RBF-SVM 1.2 万行，因为其开销约 O(n^2)）。作者明说了这一点，并指出排名顶端不受影响。
# =============================================================================


# =============================================================================
# ===== cell 44（code）五模型 3 折 CV =====
# 目的：在**不看测试集**的前提下横向比较模型类（CV 分数可跨模型比较）。
# =============================================================================

# E2 - five model classes under 3-fold stratified cross-validation; no test set is
# involved, so these numbers are comparable across families.
cv_models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=RANDOM_STATE),
    "Random Forest (200)": RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                  n_jobs=-1, random_state=RANDOM_STATE),
    # 注：CV 里不需要概率，所以 SVC 设 probability=False 更快。
    "Gradient Boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                                        early_stopping=False, random_state=RANDOM_STATE),
    "RBF-SVM": SVC(kernel="rbf", C=1.0, gamma="scale", probability=False, random_state=RANDOM_STATE),
}

# RBF-SVM is roughly O(n^2): cap it at 12k rows, keep the cheap models on the full window
# 注：None 表示用全部训练窗口（116,219 行）；数字表示子采样行数。
CV_ROWS = {"Logistic Regression": None, "Decision Tree": None,
           "Random Forest (200)": 50000, "Gradient Boosting": 50000, "RBF-SVM": 12000}
skf = StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE)   # 注：全篇复用的 3 折划分
rows = []
# expensive learners get a subsample; 'rows used' is reported to keep that transparent
for name, est in cv_models.items():
    n_rows = CV_ROWS[name]
    if n_rows is None:
        X_, y_ = X_main[mask_tr], y[mask_tr]
    else:
        # 注：只取训练窗口，再按 train_size=n_rows 分层抽样；后两个返回值（测试部分）丢弃。
        X_, _, y_, _ = train_test_split(X_main[mask_tr], y[mask_tr], train_size=n_rows,
                                        stratify=y[mask_tr], random_state=RANDOM_STATE)
    t0 = time.time()
    # 注：scoring 传字典 -> 一次跑出 auc/f1/acc 三个分数；
    #     cross_validate 会为每个 fold 重新构建并 fit 一份 pipeline。
    res = cross_validate(build_pipeline(est, FS_MAIN["num"], FS_MAIN["cat"]), X_, y_,
                         cv=skf, scoring={"auc": "roc_auc", "f1": "f1", "acc": "accuracy"}, n_jobs=1)
    rows.append({"model": name, "rows used": len(X_),
                 "CV AUC": res["test_auc"].mean(), "AUC sd": res["test_auc"].std(),
                 "CV F1": res["test_f1"].mean(), "CV acc": res["test_acc"].mean(),
                 "fit sec": time.time() - t0})
cv_tab = pd.DataFrame(rows).set_index("model").round(4).sort_values("CV AUC", ascending=False)
display(cv_tab)    # 注：Jupyter 专用


# =============================================================================
# ===== cell 45（markdown）E2 结果 =====
# 梯度提升的排序质量最好（CV AUC 0.8907），其后随机森林 0.8813、逻辑回归 0.8746、
# RBF-SVM 0.8613、单树 0.8447。三点：
#   · "强模型家族"内部差距很小（0.8907–0.8746，0.016），到单树的差距 0.046 ——
#     模型类重要，但很快饱和；
#   · F1 的排名又不一样（boosting 0.635、SVM 0.611、logistic 0.607、forest 0.587、tree 0.570）：
#     随机森林 AUC 好但 F1 差 = 排序好、校准差 —— 所以需要 E5 的阈值分析；
#   · RBF-SVM 贵两个数量级，且在它能负担的 1.2 万行上没赢过 boosting。
# =============================================================================


# =============================================================================
# ===== cell 46（markdown）E3：特征消融 =====
# 六组嵌套特征集，从原始列到全量工程栈，各自用 3 折 CV（时间训练窗内）+
# 2016–2017 留出集评估。增益必须能通过"时间外"检验才算数。
# =============================================================================


# =============================================================================
# ===== cell 47（code）S0→S5 逐步加特征，双读数（in-time CV / out-of-time） =====
# 目的：把"特征工程值多少分"拆到每一步；同时用两个读数看增益是否只是过拟合噪声。
# =============================================================================

# E3 - forward feature ablation: add one block at a time and report BOTH an in-time
# CV score and an out-of-time hold-out score, so the two can be compared.
rows = []
for fs_name, fs in FS.items():
    # 注：每个特征集都重建 Xf；列的顺序就是 num + cat。
    Xf = labeled[fs["num"] + fs["cat"]]
    # identical 50k subsample for every feature set -> the comparison is paired
    # 注：所有特征集都用同一个 5 万行子样本（同一个 random_state），
    #     这样"加一组特征"的差异不会被抽样波动污染 —— 配对比较。
    Xa, _, ya, _ = train_test_split(Xf[mask_tr], y[mask_tr], train_size=50000,
                                    stratify=y[mask_tr], random_state=RANDOM_STATE)
    # identical learner for every feature set: only the input columns change
    est = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                         early_stopping=False, random_state=RANDOM_STATE)
    pipe = build_pipeline(est, fs["num"], fs["cat"])
    t0 = time.time()
    res = cross_validate(pipe, Xa, ya, cv=skf, scoring="roc_auc", n_jobs=1)
    # out-of-time hold-out
    # 注：CV 之后又用**全量训练窗口**重拟合一次，再在时间外留出集上打分。
    pipe.fit(Xf[mask_tr], y[mask_tr])
    p = pipe.predict_proba(Xf[mask_te])[:, 1]
    rows.append({"feature set": fs_name, "n features (raw)": len(fs["num"]) + len(fs["cat"]),
                 "CV AUC (in-time)": res["test_score"].mean(),
                 "hold-out AUC (out-of-time)": roc_auc_score(y[mask_te], p),
                 "hold-out F1": f1_score(y[mask_te], (p >= .5).astype(int)),
                 "hold-out AP": average_precision_score(y[mask_te], p),
                 "sec": time.time() - t0})
# the .diff() columns below turn the table into per-step contributions
# 注：这里依赖 FS 的插入顺序 S0→S5，diff() 才是"相邻两级之差"；
#     若改变 add_fs 的调用顺序，边际贡献会全部错位。
abl = pd.DataFrame(rows).set_index("feature set").round(4)
display(abl)    # 注：Jupyter 专用

# 注：新增两列 = 这一级比上一级多出来的分数。
abl["Δ CV AUC"] = abl["CV AUC (in-time)"].diff().round(4)
abl["Δ hold-out AUC"] = abl["hold-out AUC (out-of-time)"].diff().round(4)
print("\nMarginal contribution of each engineering step")
display(abl[["Δ CV AUC", "Δ hold-out AUC"]])    # 注：Jupyter 专用


# =============================================================================
# ===== cell 48（markdown）E3 结果 =====
# 老实说：这里的特征工程几乎不值钱。21 个原始列 -> 38 个全量特征，
# 时间外 AUC 只从 0.8789 到 0.8828（+0.0039），in-time CV +0.0066；
# 增益真实但比"模型类的差距"（E2）小一个数量级，且 in-time 增益约是 out-of-time 的 1.7 倍
# —— 说明一部分"提升"只是拟合了折内的噪声。
# 分步（out-of-time | in-time）：日历 -0.0003 | +0.0010，物理 +0.0023 | +0.0028，
# 缺失标志 -0.0001 | 0.0000，风向循环 +0.0013 | +0.0026，滚动 +0.0007 | +0.0002。
# 两点值得说：缺失标志没用（MNAR 结构真实，但观测特征已包含信息）；
# 日历特征过不了时间外检验（季节性已在温度/湿度里）。唯一明确赢家是物理块。
# =============================================================================


# =============================================================================
# ===== cell 49（markdown）E4：随机超参搜索 =====
# RandomizedSearchCV 在 boosting 的参数空间上采样，在训练窗口的 3 万行子样本上调，
# 再在全量训练窗口上重拟合。要比较的是相对 Task 5 未调模型的**增量**。
# =============================================================================


# =============================================================================
# ===== cell 50（code）随机搜索 + 全量重拟合 + 时间外评估 =====
# 目的：回答"模型里还剩多少可调空间"，并给出项目最终模型 gb_best（E5/E6 复用它）。
# =============================================================================

# E4 - randomized search for the boosting hyper-parameters on a 30k sample of the
# training window, then a refit on the full temporal training set.
# 注：这次用全量特征栈 S5（38 列）。
X_final = labeled[FS_FINAL["num"] + FS_FINAL["cat"]]
# 注：先抽 3 万行做搜索（便宜），最后再把最优配置放到全部 11.6 万训练行上重拟合（准）。
Xh, _, yh, _ = train_test_split(X_final[mask_tr], y[mask_tr], train_size=30000,
                                stratify=y[mask_tr], random_state=RANDOM_STATE)
# bounded ranges: the aim is to measure the size of the gain, not to chase a leaderboard
# 注：参数范围是有界的小网格 —— 目的是"量增益大小"，不是刷榜。
space = {
    "clf__learning_rate": [0.03, 0.05, 0.08, 0.12],
    "clf__max_iter": [120, 200, 300],
    "clf__max_leaf_nodes": [15, 31, 63],
    "clf__min_samples_leaf": [20, 50, 100],
    "clf__l2_regularization": [0.0, 0.5, 2.0],
}
t0 = time.time()
# 注：n_iter=8 表示从 4x3x3x3x3=324 种组合里随机抽 8 种，每种跑 3 折。
rs_ = RandomizedSearchCV(
    build_pipeline(HistGradientBoostingClassifier(early_stopping=False, random_state=RANDOM_STATE),
                   FS_FINAL["num"], FS_FINAL["cat"]),
    space, n_iter=8, scoring="roc_auc", cv=skf, random_state=RANDOM_STATE, n_jobs=1, refit=True)
# search on 30k rows (cheap), refit the winner on all 116k training rows (accurate)
# 注：refit=True 已用 3 万行重拟合过一次，这里再显式用全量训练窗口重拟合。
rs_.fit(Xh, yh)
gb_best = rs_.best_estimator_
gb_best.fit(X_final[mask_tr], y[mask_tr])
p = gb_best.predict_proba(X_final[mask_te])[:, 1]

print("best params:", rs_.best_params_)
print(f"search: {time.time() - t0:.0f}s | CV AUC {rs_.best_score_:.4f}")
print(f"hold-out AUC {roc_auc_score(y[mask_te], p):.4f} | F1 {f1_score(y[mask_te], (p >= .5).astype(int)):.4f}"
      f" | AP {average_precision_score(y[mask_te], p):.4f}")
# 注：拿 E3 表里 S3 那一行的时间外 AUC 作参照，算"调参相对未调基线"的增量。
print(f"reference (untuned, S3 features) hold-out AUC "
      f"{abl.loc['S3 +missing flags', 'hold-out AUC (out-of-time)']:.4f}")


# =============================================================================
# ===== cell 51（markdown）E4 结果 =====
# 在 3 万行调参样本上 CV AUC 0.8904，时间外 AUC 0.8841 —— 比同特征栈未调模型（0.8828）
# 高 +0.0013，比 Task 4/5 的参照（0.8808）高 +0.0033；同时拿到全项目最好的
# F1 0.6301 与 PR-AUC 0.7418，搜索只花 37 秒。
# 可比性说明（很重要）：0.8904 是 3 万行子样本上的 CV，不能和 E3 的 5 万行 CV（0.8935）
# 直接比 —— 样本不同、方差不同。唯一可跨实验比较的是共享的时间外留出集，
# 所以全篇的结论都统一用 hold-out AUC 陈述。
# 于是调参约等于特征工程阶梯的 1/3（+0.0013 vs +0.0039），约是"选模型类"的 1/35。
# =============================================================================


# =============================================================================
# ===== cell 52（markdown）E5：阈值、成本与校准（外加 3 类扩展） =====
# 模型输出的是概率，真正部署的是"规则"。三个问题：
#   1) 漏报的成本是误报 5 倍时，阈值应该在哪？
#   2) 概率校准吗（阈值能不能当概率读）？
#   3) 二分类是否掩盖了强度信息？用重建的次日降雨做 dry / light 1–10mm / heavy >10mm。
# =============================================================================


# =============================================================================
# ===== cell 53（code）阈值扫描 + 期望成本 + 可靠性图 =====
# 目的：把"0.5 是错的"这件事量化成钱（成本），并证明概率可读。
# 协议：所有曲线都来自同一个时间外留出集，否则不可比。
# =============================================================================

# E5 - threshold sweep with an explicit cost matrix (a miss costs 5x a false alarm),
# plus a reliability diagram to check that the threshold means what it says.
# Both curves below must come from the SAME evaluation protocol: the out-of-time hold-out.
# p_gb comes from E4 (trained before 2016, scored on 2016-2017); the logistic model is refitted
# here on the same temporal training window so that the two reliability curves are comparable.
# 注：p 是 cell 50 留下的 boosting 在时间外留出集上的概率；这里起个别名，读起来更清楚。
p_gb = p
# 注：为了让两条可靠性曲线可比，逻辑回归也必须在同一个时间窗上重新训练，
#     而不是用 Task 4 那个随机划分的模型。
lr_time = build_pipeline(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                         FS_MAIN["num"], FS_MAIN["cat"]).fit(X_main[mask_tr], y[mask_tr])
p_test = lr_time.predict_proba(X_main[mask_te])[:, 1]
print(f"rows: boosting {len(p_gb):,} | logistic {len(p_test):,} | labels {int(mask_te.sum()):,}")

# 15 thresholds from 0.10 to 0.80: precision / recall / F1 and the 5:1 expected cost
rows = []
for th in np.arange(0.10, 0.81, 0.05):
    yh = (p_gb >= th).astype(int)
    # 注：成本 = 5 x 漏报数(FN) + 1 x 误报数(FP)，直接数混淆矩阵。
    cm = confusion_matrix(y[mask_te], yh)
    rows.append({"threshold": round(th, 2),
                 "precision": precision_score(y[mask_te], yh, zero_division=0),
                 "recall": recall_score(y[mask_te], yh),
                 "F1": f1_score(y[mask_te], yh),
                 "cost(5FN+1FP)": 5 * cm[1, 0] + cm[0, 1]})
th_tab = pd.DataFrame(rows).set_index("threshold").round(3)
display(th_tab.T)    # 注：Jupyter 专用；转置是为了让"阈值"变成列，便于横读

# argmin of the cost curve, plus the cost of the default 0.5 rule as the reference
# 注：下一行取成本最小的阈值（0.15）；再找出最接近 0.5 的那一档作为对照。
best_th = th_tab["cost(5FN+1FP)"].idxmin()
i50 = int(np.abs(np.asarray(th_tab.index, dtype=float) - 0.5).argmin())
c50 = th_tab["cost(5FN+1FP)"].iloc[i50]
print(f"cost-optimal threshold = {best_th:.2f} | cost {th_tab.loc[best_th, 'cost(5FN+1FP)']:,} "
      f"vs {c50:,} at 0.5 -> saving "
      f"{1 - th_tab.loc[best_th, 'cost(5FN+1FP)'] / c50:.1%}")

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
# 左图：成本曲线，竖虚线标出最优点。
axes[0].plot(th_tab.index, th_tab["cost(5FN+1FP)"], "o-", color="#C44E52")
axes[0].axvline(best_th, ls="--", color="k", lw=1)
axes[0].set_xlabel("threshold"); axes[0].set_ylabel("expected cost")
axes[0].set_title(f"Cost curve (FN=5, FP=1): optimum at {best_th:.2f}")

# 右图：可靠性图（calibration curve）—— 预测概率 vs 实际频率，越贴对角线越校准。
# 注：bins 用 quantile 策略，每桶样本数大致相同（概率分布不均时比等宽分桶更稳）。
for name, pp in [("Logistic Regression", p_test), ("Tuned boosting", p_gb)]:
    frac, mean_pred = calibration_curve(y[mask_te], pp, n_bins=10, strategy="quantile")
    axes[1].plot(mean_pred, frac, "o-", label=f"{name} (Brier={brier_score_loss(y[mask_te], pp):.4f})")
    # 注：Brier 是概率预测的均方误差，越小越好；顺便打印平均预测概率，看有没有系统性偏差。
    print(f"{name}: Brier score = {brier_score_loss(y[mask_te], pp):.4f}, "
          f"mean predicted probability = {pp.mean():.4f}")
axes[1].plot([0, 1], [0, 1], "k--", lw=0.9, label="perfect calibration")
axes[1].set_xlabel("predicted probability"); axes[1].set_ylabel("observed frequency")
axes[1].set_title("Reliability diagram (out-of-time)"); axes[1].legend(loc="upper left")
fig.suptitle("E5 — decision rule and calibration", y=1.03)
savefig(fig, "10_threshold_calibration")
plt.show()


# =============================================================================
# ===== cell 54（code）E5 扩展：把二分类改成三分类（dry / light / heavy） =====
# 目的：检验"RainTomorrow"是否掩盖了强度信息 —— 模型知道"下不下"，知道"下多大"吗？
# =============================================================================

# E5 extension - the binary label hides intensity, so rebuild three classes from the
# reconstructed next-day rainfall: dry / light (1-10 mm) / heavy (>10 mm).
# 3-class extension: dry / light (1-10 mm) / heavy (>10 mm) next day
# 注：m3 要求标签与 next_rain 都存在（next_rain 是 cell 14 里 shift(-1) 得到的）。
m3 = labeled.RainTomorrow.notna() & labeled.next_rain.notna()
# the 1 mm cut follows the label definition validated in the audit
# 注：1mm 切分沿用审计里验证过的标签定义；<=10mm 算 light，>10mm 算 heavy。
y3 = np.where(labeled.RainTomorrow.values == "No", 0,
              np.where(labeled.next_rain.values <= 10, 1, 2))
X3 = labeled[FS_MAIN["num"] + FS_MAIN["cat"]]
# 注：训练/测试掩码再与 m3 取交集，保证三类的定义在两边都成立。
tr3, te3 = mask_tr & m3.values, mask_te & m3.values

clf3 = build_pipeline(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                                    early_stopping=False, random_state=RANDOM_STATE),
                      FS_MAIN["num"], FS_MAIN["cat"]).fit(X3[tr3], y3[tr3])
pred3 = clf3.predict(X3[te3])
print(f"class support (test): dry={np.sum(y3[te3]==0):,}  light={np.sum(y3[te3]==1):,}  "
      f"heavy={np.sum(y3[te3]==2):,}")
# 注：macro-F1 对三类一视同仁（小类权重高），weighted-F1 按样本数加权；
#     两者差距大，说明模型几乎只在多数类上表现好。
print(f"macro-F1 (3-class) = {f1_score(y3[te3], pred3, average='macro'):.4f} | "
      f"weighted-F1 = {f1_score(y3[te3], pred3, average='weighted'):.4f}")
print("\nper-class report:")
print(classification_report(y3[te3], pred3,
                            target_names=["dry", "light 1-10mm", "heavy >10mm"], digits=3))
# 注：同一批行上的二分类参照，说明"0.884 的 AUC 只描述下不下，不描述下多大"。
print(f"reference binary AUC on the same rows: "
      f"{roc_auc_score(y[mask_te], p_gb):.4f} (binary F1 = {f1_score(y[mask_te], (p_gb>=.5).astype(int)):.4f})")


# =============================================================================
# ===== cell 55（markdown）E5 结果 =====
# 1) 默认 0.5 是错的目标：漏报成本 5 倍时，最优阈值在 0.15 —— recall 0.544 -> 0.870，
#    precision 0.748 -> 0.472，期望成本 14,643 -> 9,649（降低 34.1%）。
#    注意 F1 的最优点在 0.30（F1=0.668）：F1 不是成本函数，按 F1 调会丢掉约 1/4 的可省成本；
# 2) 校准够用：Brier 0.1045（调优 boosting）/0.1143（logistic），而"恒报 22.9%"是 0.176；
#    两条可靠性曲线基本贴对角线（0–0.85），所以成本计算不是拍脑袋；
# 3) 二分类掩盖了难点：三类任务里多数类 recall 0.961，但 light 0.319 / heavy 0.344，
#    macro-F1 0.575 vs weighted-F1 0.794 —— 0.884 的 AUC 说的是"会不会下"，不是"下多大"。
# 五杠杆并排（同一时间外协议）：评估协议 +0.020 AUC > 阈值（省 34.1% 成本）>
# 模型类 0.041–0.053 AUC > 特征工程 +0.0039 > 调参 +0.0013。
# 注意这是按"实际重要性"排序，不是同一量纲的换算。
# =============================================================================


# =============================================================================
# ===== cell 56（markdown）E6：模型到底学到了什么？ =====
# 在时间外留出集上做置换重要性（5,000 行、3 次重复、看 AUC 下降）。
# 若站点身份占主导，说明模型在做"内插"；若物理变量占主导，说明它能泛化。
# =============================================================================


# =============================================================================
# ===== cell 57（code）置换重要性 =====
# 做法：把某一列的值随机打乱，看 AUC 掉多少 —— 掉得越多，模型越依赖这一列。
# 注意：这里用的是**原始特征名**，因为 build_pipeline 关了列名前缀。
# =============================================================================

# E6 - permutation importance: how much out-of-time AUC does the model lose when one
# column is shuffled (i.e., how much does it actually rely on that column)?
Xt_perm = X_final[mask_te].sample(5000, random_state=RANDOM_STATE)
# 注：X_final 保留了 labeled 的索引，所以用 .loc 才能取到对应行的 y。
yt_perm = labeled.loc[Xt_perm.index, "y"].values
t0 = time.time()
pi = permutation_importance(gb_best, Xt_perm, yt_perm, scoring="roc_auc",
                            n_repeats=3, random_state=RANDOM_STATE, n_jobs=1)
# the importances come back column-aligned; attach the names to make a Series
# 注：importances_mean 与 Xt_perm 的列一一对应，贴上列名后排序取前 20。
names = list(Xt_perm.columns)
imp = (pd.Series(pi.importances_mean, index=names)
       .sort_values(ascending=False).head(20))
print(f"permutation importance in {time.time() - t0:.0f}s")

fig, ax = plt.subplots(figsize=(8, 6))
# 注：imp[::-1] 反过来，让最重要的排在最上面（barh 默认从下往上画）。
imp[::-1].plot(kind="barh", ax=ax, color="#4C72B0")
ax.set_xlabel("mean AUC drop when permuted")
ax.set_title("E6 — Top-20 permutation importances (out-of-time hold-out)")
savefig(fig, "11_permutation_importance")
plt.show()
print(imp.head(12).round(4).to_string())


# =============================================================================
# ===== cell 58（markdown）E6 结果 =====
# 一个变量压倒性重要：Humidity3pm 置换后掉 0.131 AUC，接近第二名的 4 倍；
# 之后是 WindGustSpeed 0.035、Pressure3pm 0.014、**Location 0.013**、Sunshine 0.008、
# pres3pm_d1 0.008、Rainfall 0.007、PressureChange 0.007，然后才是工程特征（<=0.005）。
# 两点：(1) 模型主要在做气象 —— 午后湿度、阵风、气压，这些能迁移到新站；
# (2) 但 Location 排第四，正好接上 E1：模型确实利用了站点身份，那就是换站时消失的
# 0.020 AUC。一个排第四、训练零成本、部署无用的特征，正是随机划分奖励的"捷径"。
# 明显下一步：去掉 Location 或换成为新站可算的气候区描述符（本文留作未来工作）。
# =============================================================================


# =============================================================================
# ===== cell 59（markdown）结论 =====
# 1) 数据：干净的日面板，但结构性缺失；22.4% 正例；(Location,Date) 唯一，99.9% 连续；
#    缺失集中在 Sunshine/Evaporation/Cloud，由站点与年代驱动；标签可由次日降雨重建（1.2% 噪声）。
# 2) 表示：中位数填补 + 独热/循环编码是正确的基线；删行要付 2.2 AUC 且只剩 27/49 站；
#    MICE 只多 0.0016。物理派生 +0.0023，整条工程阶梯 +0.0039，缺失标志为 0。
# 3) 结构：t-SNE 局部由站点组织（6 倍机会），站内归一化后消失 → 气候指纹而非雨的結構；
#    聚类很弱（k=2 轮廓 0.180），与 Location（ARI 0.007）、标签（ARI 0.003）几乎无关，
#    k=2..7 都如此；只有全协方差 GMM 抓到目标（ARI 0.175）。
# 4) 预测：逻辑回归全面胜树（AUC 0.873 vs 0.843）；调优 boosting 最好（0.884 / F1 0.630 / AP 0.742）；
#    默认阈值下两个简单模型都漏掉 45% 以上的雨天，树的 recall 甚至低于持续性基线。
# 5) 方法论是主要发现：杠杆排序 协议 > 阈值 > 模型类 > 特征工程 > 调参。
#    可部署的产物是"提升树 + 成本最优阈值 + 在未见站点上验证"。
# 6) 局限与下一步：只有日聚合（无邻站/多日气压序列/雷达卫星），78% 负类使 PR-AUC 成为瓶颈；
#    值得做的三件事：两阶段门控、去 Location 的模型、7–14 天序列特征，全部用 E1 的站点分组协议。
# =============================================================================


# =============================================================================
# ===== cell 60（markdown）参考、致谢与 AI 使用声明 =====
# 数据来源（Kaggle jsphyg/weather-dataset-rattle-package 镜像，无 RISK_MM）、
# 六个库的引用、方法引用（t-SNE / silhouette / ARI）。
# 注意：GenAI disclosure 与 Credit 两处仍是占位符（*edit before submission*），
#       组员表的 Group ID 也为空 —— 提交前需要补。
# =============================================================================


# =============================================================================
# ===== cell 61（code）记录环境并回写 requirements.txt =====
# 目的：把"跑出这些结果的确切版本"固化下来，别人才能复现。
# 注意：这会**覆盖** requirements.txt —— 它是产物，不是输入。
# =============================================================================

# Record the exact environment (feeds requirements.txt) and list the figures written
# above, so the report can reference them by name.
import sklearn, scipy
# 注：从当前环境读版本，拼成 "包==版本" 的六行文本。
reqs = {
    "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
    "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
    "seaborn": sns.__version__,
}
Path("requirements.txt").write_text("".join(f"{k}=={v}\n" for k, v in reqs.items()), encoding="utf-8")
print(Path("requirements.txt").read_text())
# 注：最后列出 figures/ 里所有 PNG，方便报告按名字引用。
print("figures written:", sorted(p.name for p in FIG_DIR.glob("*.png")))
