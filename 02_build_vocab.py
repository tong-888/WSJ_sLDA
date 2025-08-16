#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 02 — Build Vocab

唯一配置入口：configs/default.yaml
必读键：
- data.news_path
- dates.train.start （可为 null）
- dates.train.end   （必填）
- vocab.use_train_window (bool)
- vocab.min_df (int)
- vocab.max_doc_ratio (float)
- vocab.keep_n (int)

输出：
- artifacts/vocab/vocab.json           # 词表（按 TF 降序，最多 keep_n 个）
- artifacts/vocab/vocab_meta.json      # 元信息（阈值、窗口、文档数等）
- reports/vocab/vocab_summary.csv      # 每个入选词的 TF/DF/DF比率/排名
- reports/vocab/build_vocab.log        # 日志
"""

import os
import json
import logging
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd


# ========================= 日志 =========================
def setup_logger() -> logging.Logger:
    os.makedirs("reports/vocab", exist_ok=True)
    logger = logging.getLogger("build_vocab")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    # 清理重复 handler
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler("reports/vocab/build_vocab.log", encoding="utf-8")
    fh.setLevel(logging.INFO); fh.setFormatter(fmt)
    sh = logging.StreamHandler(); sh.setLevel(logging.INFO); sh.setFormatter(fmt)
    logger.addHandler(fh); logger.addHandler(sh)
    return logger


# ========================= 配置读取（无默认，缺失即报错） =========================
def load_cfg(logger: logging.Logger):
    cfg_path = "configs/default.yaml"
    if not os.path.exists(cfg_path):
        raise FileNotFoundError("缺少配置文件 configs/default.yaml")

    try:
        import yaml
    except Exception as e:
        raise ImportError("缺少依赖 pyyaml，请先安装：pip install pyyaml") from e

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # 逐项取值并校验
    data = cfg.get("data") or {}
    dates = cfg.get("dates") or {}
    train = dates.get("train") or {}
    vocab = cfg.get("vocab") or {}

    news_path = data.get("news_path")
    if not news_path:
        raise KeyError("configs/default.yaml 缺少 data.news_path")

    train_end = train.get("end")
    if not train_end:
        raise KeyError("configs/default.yaml 缺少 dates.train.end")

    use_train_window = vocab.get("use_train_window")
    if use_train_window is None:
        raise KeyError("configs/default.yaml 缺少 vocab.use_train_window (true/false)")

    min_df = vocab.get("min_df")
    max_doc_ratio = vocab.get("max_doc_ratio")
    keep_n = vocab.get("keep_n")
    for k, v in [("vocab.min_df", min_df), ("vocab.max_doc_ratio", max_doc_ratio), ("vocab.keep_n", keep_n)]:
        if v is None:
            raise KeyError(f"configs/default.yaml 缺少 {k}")

    train_start = train.get("start")  # 可为 None

    # 转换为日期
    ts = pd.to_datetime(train_start) if train_start else None
    te = pd.to_datetime(train_end)

    logger.info("已读取配置：configs/default.yaml")
    logger.info(f"输入：news_path={news_path}")
    logger.info(f"训练窗口：{'从最早' if ts is None else ts.date()} ~ {te.date()}（use_train_window={use_train_window}）")
    logger.info(f"过滤阈值：MIN_DF={min_df}, MAX_DOC_RATIO={max_doc_ratio}, KEEP_N={keep_n}")

    return news_path, ts, te, bool(use_train_window), int(min_df), float(max_doc_ratio), int(keep_n)


# ========================= tokens 标准化（ndarray -> list[str]） =========================
def standardize_tokens_column(news: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    if "tokens" not in news.columns:
        raise KeyError("news 缺少列：tokens")

    # 统计 ndarray 数量
    nd_cnt = int(news["tokens"].map(lambda x: isinstance(x, np.ndarray)).sum())
    if nd_cnt > 0:
        logger.info(f"检测到 tokens 列中有 {nd_cnt:,} 条为 numpy.ndarray，开始标准化为 list[str] …")
        vals = news["tokens"].to_numpy()
        fixed = []
        for x in vals:
            if isinstance(x, np.ndarray):
                fixed.append(x.tolist())
            else:
                fixed.append(x)
        news["tokens"] = fixed
        logger.info("标准化完成。")

    # 确保都是 list
    if not news["tokens"].map(lambda x: isinstance(x, list)).all():
        raise TypeError("news.tokens 必须为 list[str]；请检查 Step 01 的输出。")

    return news


# ========================= 主流程 =========================
def main():
    logger = setup_logger()
    logger.info("=== Step 02 — Build Vocab 开始 ===")

    news_path, train_start, train_end, use_train_window, MIN_DF, MAX_DOC_RATIO, KEEP_N = load_cfg(logger)

    # --- 读取数据 ---
    if not os.path.exists(news_path):
        raise FileNotFoundError(news_path)
    logger.info(f"读取输入：{news_path}（engine=pyarrow）")
    news = pd.read_parquet(news_path, engine="pyarrow")

    # 列校验
    if "date" not in news.columns:
        raise KeyError("news 缺少列：date")
    if "tokens" not in news.columns:
        raise KeyError("news 缺少列：tokens")

    # 日期类型
    if not pd.api.types.is_datetime64_any_dtype(news["date"]):
        try:
            news["date"] = pd.to_datetime(news["date"])
        except Exception as e:
            raise TypeError("news.date 无法转换为 datetime64") from e

    # tokens 标准化
    news = standardize_tokens_column(news, logger)

    # --- 训练窗口选择 ---
    if use_train_window:
        if train_start is None:
            mask = (news["date"] <= train_end)
        else:
            mask = (news["date"] >= train_start) & (news["date"] <= train_end)
        news_tr = news.loc[mask].copy()
        logger.info(f"训练窗口：{'从最早' if train_start is None else train_start.date()} ~ {train_end.date()}，文档数 = {len(news_tr):,}")
    else:
        news_tr = news.copy()
        logger.info(f"训练窗口：使用全量新闻，文档数 = {len(news_tr):,}")

    if len(news_tr) == 0:
        raise ValueError("用于建表的新闻集合为空，请检查 dates.train.* 与 use_train_window 配置。")

    # --- 统计 TF / DF ---
    tf = Counter()
    df = Counter()
    total_docs = len(news_tr)

    # 进度提示（每 10%）
    step = max(total_docs // 10, 1)
    for i, toks in enumerate(news_tr["tokens"], 1):
        if not isinstance(toks, list):
            raise TypeError("检测到 tokens 中存在非 list 的元素，请检查 Step 01 输出。")
        tf.update(toks)
        if toks:
            df.update(set(toks))
        if i % step == 0 or i == total_docs:
            pct = int(round(i * 100 / total_docs))
            logger.info(f"统计进度：{i:,}/{total_docs:,} ({pct}%)")

    # --- 过滤：最小文档频次 & 最大文档占比 ---
    # 计算每个词的文档占比
    df_ratio = {w: df[w] / total_docs for w in df.keys()}

    # 先按门槛过滤
    kept = [w for w in tf.keys() if (df[w] >= MIN_DF) and (df_ratio.get(w, 0.0) <= MAX_DOC_RATIO)]

    if not kept:
        raise ValueError(
            f"过滤后词表为空。请检查阈值：MIN_DF={MIN_DF}, MAX_DOC_RATIO={MAX_DOC_RATIO}（或训练窗口过小导致统计不足）。"
        )

    # 按 TF 降序取前 KEEP_N；遇到 TF 相同按词典序稳定排序
    kept_sorted = sorted(kept, key=lambda w: (-tf[w], w))
    if KEEP_N is not None and KEEP_N > 0:
        kept_sorted = kept_sorted[:KEEP_N]

    vocab = kept_sorted
    logger.info(f"最终词表规模：{len(vocab):,}")

    # --- 落盘 ---
    os.makedirs("artifacts/vocab", exist_ok=True)
    os.makedirs("reports/vocab", exist_ok=True)

    vocab_json_path = os.path.join("artifacts", "vocab", "vocab.json")
    vocab_meta_path = os.path.join("artifacts", "vocab", "vocab_meta.json")
    vocab_sum_path  = os.path.join("reports", "vocab", "vocab_summary.csv")

    # 1) 词表（仅词）
    with open(vocab_json_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    # 2) 元信息
    meta = {
        "generated_at": datetime.now().isoformat(),
        "train_window": {
            "use_train_window": use_train_window,
            "start": (None if train_start is None else str(train_start.date())),
            "end": str(train_end.date())
        },
        "doc_count": int(total_docs),
        "thresholds": {
            "min_df": int(MIN_DF),
            "max_doc_ratio": float(MAX_DOC_RATIO),
            "keep_n": int(KEEP_N)
        },
        "vocab_size": int(len(vocab)),
    }
    with open(vocab_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 3) 汇总表（便于检查筛选效果）
    rows = []
    for rank, w in enumerate(vocab, 1):
        rows.append({
            "token": w,
            "rank": rank,
            "tf": int(tf[w]),
            "df": int(df[w]),
            "df_ratio": float(df_ratio.get(w, 0.0)),
        })
    pd.DataFrame(rows).to_csv(vocab_sum_path, index=False, encoding="utf-8")

    logger.info("写入完成：")
    logger.info(f"  - {vocab_json_path}")
    logger.info(f"  - {vocab_meta_path}")
    logger.info(f"  - {vocab_sum_path}")
    logger.info("=== Step 02 — Build Vocab 结束 ===")


if __name__ == "__main__":
    main()
