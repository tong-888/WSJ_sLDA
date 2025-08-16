# WSJ sLDA: 金融新闻与中美汇率关系研究

用 **监督式 LDA（sLDA）** 将《华尔街日报》（WSJ）与中国相关的英文金融新闻映射到主题空间，并用 **T+1 日美元兑人民币（USD/CNY）对数收益** 作为监督信号，研究"新闻—汇率"关系。
实现上强调 **准确、稳定、易用、可批量扫参**，并统一用 `configs/default.yaml` 管理关键参数。


---

## 目录

* [功能总览](#功能总览)
* [数据口径与对齐](#数据口径与对齐)
* [环境与安装](#环境与安装)
* [配置文件](#配置文件)
* [运行流程](#运行流程)
* [批量扫参（Step 05）](#批量扫参step-05)
* [输出与目录结构](#输出与目录结构)
* [结果解读](#结果解读)
* [清理脚本](#清理脚本)
* [故障排查](#故障排查)
* [致谢](#致谢)

---

## 功能总览

* **Step 01 — Prepare**：读取原始输入，生成标准化的 `news.parquet` / `fx.parquet`

  * `news.parquet`：`date, doc_id, tokens (list[str]), token_len`
  * `fx.parquet`：`date, close`（交易日收盘）
* **Step 02 — Build Vocab**：在训练窗口内统计词频/文档频，依阈值截断，输出词表
* **Step 03 — Train**：基于 `tomotopy` 的 `SLDAModel` 训练（监督变量为 T+1 日对数收益）
* **Step 04 — Infer & Eval**：推断验证/测试集，生成每日聚合预测与指标
* **Step 05 — Sweep**：批量扫 K、seed，并汇总排行榜与最佳模型
* **清理脚本**：一键清理跑出来的产物（保留 `data/` 与 `configs/`）

---

## 数据口径与对齐

* **监督变量（目标）**：
  对交易日序列计算

  $$
    y_{t+1} \equiv \ln(\text{close}_{t+1}) - \ln(\text{close}_t)
  $$

  并去掉最后一个交易日的空值。

* **新闻日期映射**：
  支持两种对齐模式（通过 `configs/default.yaml` 的 `align.mode` 控制）：

  * `forward`（默认）：**非交易日新闻映射到"下一个交易日"**（含当日）。即自然日新闻通过 `merge_asof(direction="forward")` 对齐到最近向前（或即当日）的交易日。
  * `backward`：**非交易日新闻映射到"上一个交易日"**（含当日）。即自然日新闻通过 `merge_asof(direction="backward")` 对齐到最近向后（或即当日）的交易日。

  选定交易日 T 后，使用该交易日的 T+1 对数收益作为监督信号。

* **训练/验证/测试**：

  * 训练窗口：`date <= dates.train.end`（可设定 start）
  * 验证窗口：`dates.val.start <= date <= dates.val.end`
  * 测试窗口：`date >= dates.test.start`（可设定 end）

* **日级聚合**：
  同一 `label_date` 的多条新闻先逐文档预测，再按 **文档长度 (`tok_len`) 加权平均** 得到当日预测。

---

## 环境与安装

* Python ≥ 3.9（建议 3.10/3.11）
* 依赖包（关键）：`tomotopy`、`pandas`、`numpy`、`pyarrow`、`tqdm`、`joblib`、`pyyaml`

```bash
# 1) 创建虚拟环境（示例）
conda create -n WSJ_China python=3.11 -y
conda activate WSJ_China

# 2) 安装依赖
pip install tomotopy pandas numpy pyarrow tqdm joblib pyyaml matplotlib
```

> Windows 用户安装 `tomotopy` 可能需要预编译轮子；若遇到编译问题，请优先搜索并安装匹配你 Python 版本的二进制包。

---

## 配置文件

统一使用 `configs/default.yaml`（集中管理 **数据路径/日期窗口/词表阈值/扫参参数**）：

```yaml
# configs/default.yaml
data:
  news_path: "data/news.parquet"
  fx_path:   "data/fx.parquet"

dates:
  train:
    start: "1984-01-01"            # 可为 null（表示从最早数据开始）
    end:   "2025-03-10"           # 必填；02/03 使用
  val:
    start: "2019-01-01"            # 必填；04 使用
    end:   "2019-12-31"            # 必填；04 使用
  test:
    start: "2020-01-01"            # 必填；04 使用
    end:   "2025-03-10"            # 可为 null（表示直到样本末尾）

align:
  # 对齐口径（统一用于 03 训练 与 04 评估）：
  # - forward：新闻日 D 对齐到 >=D 的最近交易日 T，标签取 y_T = log C_{T+1}-log C_T（=原来的 next_trading_day 规则）
  # - backward：新闻日 D 对齐到 <=D 的最近交易日 T*，标签取 y_{T*}（我们刚做过的 D→D+1 实验口径）
  mode: "forward"

vocab:
  # 仅 Step 02 使用
  use_train_window: true           # 若 true：仅用 [train.start, train.end] 的新闻建词表；false：全量新闻
  min_df: 10
  max_doc_ratio: 0.3
  keep_n: 2000

model:
  # 仅 Step 03 使用
  k: 8
  seed: 5
  n_iter: 3000

eval:
  # 仅 Step 04 使用
  infer_iter: 100
  horizons: [1]                    # 评估视窗集合；只保留 1 则与旧版完全一致

sweep:
  # 仅 Step 05 作为基底（05 会基于此做临时覆写以扫参）
  ks: [15]
  seeds: [42]
  n_iter: 3000
  infer_iter: 100
  choose_by: "val_r2"
  secondary: ["val_rmse", "val_direction_acc"]
  jobs: -1
  resume: true
```

> 还可以额外提供 `configs/sweep.yaml` **覆盖** `default.yaml` 中 `sweep:` 的键（同名覆盖）。
> 例如 `default.yaml` 里 `ks=[10,20]`，`sweep.yaml` 里 `ks=[100,200]`，则实际跑 `05` 时使用 **[100,200]**。
> 命令行 `--config` 的优先级最高。

---

## 运行流程

### 0) 准备原始数据

* `data/news_tokens.csv`：两列

  * `date`（`YYYY-MM-DD`）
  * `tokens`（空格分词的英文 token 串）
* `data/USDCNY_daily.csv`：两列

  * `date`（`YYYY-MM-DD`）
  * `close`（例如 `6.78`）

### 1) Step 01 — Prepare

```bash
python 01_prepare.py
```

输出：`data/news.parquet`、`data/fx.parquet`

* `news.parquet` 中 `tokens` 统一为 `list[str]`，并给出 `token_len` 与 `doc_id`
* `fx.parquet` 中 `date` 为交易日

### 2) Step 02 — Build Vocab

```bash
python 02_build_vocab.py
```

* 只在训练窗口（`<= dates.train.end`）统计
* 根据 `vocab.*` 阈值构建词表
  输出：
* `artifacts/vocab/vocab.json`（词表）
* `artifacts/vocab/vocab_meta.json`（阈值、窗口等元信息）
* `reports/vocab/vocab_summary.csv`（统计摘要）

### 3) Step 03 — Train

```bash
# K=20, 迭代 1000，seed=42
python 03_train.py --k 20 --n-iter 1000 --seed 42
```

输出（示例）：

```
models/K20/20250813-110008-0eb82f/
  ├─ model.bin
  ├─ topics_top_words.csv
  └─ train_meta.json
reports/train/train.log
```

### 4) Step 04 — Infer & Eval

* **手动评估（写入全局目录）**：

  ```bash
  python 04_infer_eval.py --k 20
  # 或指定训练目录：
  python 04_infer_eval.py --model-dir models/K20/<run_id>
  ```

  输出到：`preds/` 与 `reports/eval/`

* **推荐方式（写入模型目录 eval/，便于并行/留档）**：

  ```bash
  python 04_infer_eval.py --model-dir models/K20/<run_id> --out-root models/K20/<run_id>/eval
  ```

---

## 批量扫参（Step 05）

一条命令，按配置批量跑 K、seed，并汇总：

```bash
# 使用 default.yaml + sweep.yaml（若存在）
python 05_sweep.py

# 或指定更高优先级的覆盖文件
python 05_sweep.py --config configs/sweep.yaml
```

* **并行**：在 `configs/default.yaml` 的 `sweep.jobs` 设为 `>1` 即可开启。
  05 内部会为每个 (K, seed) 任务调用：

  * `03_train.py --k ... --n-iter ... --seed ...`
  * `04_infer_eval.py --model-dir <模型目录> --out-root <模型目录>/eval`
    并保证各 run 的产物独立、互不覆盖。

* **结果汇总**（固定位置）：

  ```
  reports/sweep/
    ├─ sweep_results.csv   # 每个 (K, seed) 的详情（含路径）
    ├─ leaderboard.md      # 排行榜（按 val R²↓，RMSE↑，命中率↓）
    └─ best.json           # 本轮最佳模型信息
  ```

---

## 输出与目录结构

典型目录（节选）：

```
data/
  ├─ news.parquet
  └─ fx.parquet
artifacts/
  └─ vocab/
      ├─ vocab.json
      └─ vocab_meta.json
models/
  └─ K20/
      └─ 20250813-110008-0eb82f/
          ├─ model.bin
          ├─ topics_top_words.csv
          ├─ train_meta.json
          └─ eval/
              ├─ preds_val.csv
              ├─ preds_test.csv
              ├─ val_metrics.csv
              ├─ test_metrics.csv
              └─ infer_eval.log
reports/
  ├─ train/
  ├─ eval/                  # 旧式全局输出（手动跑 04 且未指定 out-root 时）
  └─ sweep/
      ├─ sweep_results.csv
      ├─ leaderboard.md
      └─ best.json
configs/
  ├─ default.yaml
  └─ sweep.yaml            # 可选，覆盖 default.yaml 中 sweep.*
```

---

## 结果解读

* **指标**（`val_metrics.csv` / `test_metrics.csv`）：

  * `RMSE`：均方根误差
  * `MAE`：平均绝对误差
  * `R2`：决定系数（1 - SSE/SST）
  * `direction_acc`：方向命中率（`sign(yhat) == sign(y)` 的比例）
* **日级预测**（`preds_val.csv` / `preds_test.csv`）：
  列：`date, y, yhat`（按 `tok_len` 加权聚合后）
* **主题词**（`topics_top_words.csv`）：
  每个主题 top-N 词及其权重，辅助定性解读主题含义。

> 日志里出现"**未能从模型构造回退 η̂；将仅尝试 mdl.estimate(doc)**"属**正常**：
> 若 `estimate()` 正常可用，就按主路径预测；回退项只是兜底，不影响本轮结果的有效性。

---

## 清理脚本

反复试跑后要"一键清空产物"（保留数据与配置）：

```bash
python clear_all_results.py -yes
# 密码提示时输入：iamtong
```

将删除（若存在）：`models/`、`artifacts/vocab/`、`reports/train/`、`reports/eval/`、`reports/sweep/`、`preds/`
保留：`data/`、`configs/`、脚本/文档。
日志：`reports/maintenance/clear.log`

---

## 故障排查

* **`tomotopy` 相关错误**

  * 初始化参数：`SLDAModel(k=K, vars=['l'])`（监督变量为线性实数）
  * 加文档：`mdl.add_doc(tokens, [float(y)])`（注意 y 是**可迭代**）
* **Parquet 与 tokens 类型**

  * 强制使用 `engine='pyarrow'` 读写；
  * 若读回后 `tokens` 变成 `numpy.ndarray`，02/03/04 内部会在唯一入口统一转为 `list[str]`。
* **并行与线程数**

  * 04 的推断使用 `joblib` 多进程；
  * 05 在 `jobs>1` 时，会把子任务的 `OMP/MKL/OPENBLAS/NUMEXPR` 线程数默认设为 `1`，避免"过度抢核"。如需自定义，可在运行前自行设置环境变量覆盖。

---

## 致谢

* 主题模型：[`tomotopy`](https://bab2min.github.io/tomotopy/v0.12.6/en/)
* 数据处理：`pandas` / `numpy` / `pyarrow`
* 并行与进度：`joblib` / `tqdm`

> 注：本项目为研究用途。数据版权与合规请遵循原始数据源及适用法律法规。