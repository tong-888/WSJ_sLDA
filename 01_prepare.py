#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 01 — Prepare (list[str] + pyarrow)
- 输入：
    data/news_tokens.csv   列：date(YYYY-MM-DD), tokens（空格分隔字符串）
    data/USDCNY_daily.csv  列：date(YYYY-MM-DD), close（浮点）
- 输出（固定）：
    data/news.parquet   列：date(datetime), doc_id(int), tokens(list[str]), token_len(int)
    data/fx.parquet     列：date(datetime), close(float)
    reports/prepare/data_meta.json
    reports/prepare/prepare.log
"""

import os
import json
import logging
import pandas as pd

NEWS_IN = "data/news_tokens.csv"
FX_IN   = "data/USDCNY_daily.csv"

NEWS_OUT = "data/news.parquet"
FX_OUT   = "data/fx.parquet"

PREPARE_DIR = "reports/prepare"
META_OUT = os.path.join(PREPARE_DIR, "data_meta.json")
LOG_OUT  = os.path.join(PREPARE_DIR, "prepare.log")


def _setup_logger() -> logging.Logger:
    os.makedirs(PREPARE_DIR, exist_ok=True)
    logger = logging.getLogger("prepare")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(LOG_OUT, encoding="utf-8"); fh.setLevel(logging.INFO); fh.setFormatter(fmt)
    sh = logging.StreamHandler(); sh.setLevel(logging.INFO); sh.setFormatter(fmt)
    if not logger.handlers:
        logger.addHandler(fh); logger.addHandler(sh)
    return logger


def _split_tokens(s: str):
    if not isinstance(s, str):
        raise TypeError("news.tokens 必须为字符串（空格分隔）")
    return [t for t in s.strip().split() if t]


def main():
    logger = _setup_logger()
    logger.info("=== Step 01 — Prepare 开始 ===")

    # ---------- news ----------
    if not os.path.exists(NEWS_IN):
        raise FileNotFoundError(f"未找到新闻输入文件：{NEWS_IN}")
    logger.info(f"读取新闻：{NEWS_IN}")
    news = pd.read_csv(NEWS_IN)

    required_news_cols = {"date", "tokens"}
    missing = required_news_cols - set(news.columns)
    if missing:
        raise ValueError(f"news 缺少必要列：{missing}；需要列：{required_news_cols}")

    news["date"] = pd.to_datetime(news["date"], format="%Y-%m-%d")
    logger.info("将 tokens 从空格分隔字符串转换为 list[str] …")
    news["tokens"] = news["tokens"].map(_split_tokens)

    news = news.sort_values("date").reset_index(drop=True)
    news["doc_id"] = range(len(news))
    news["token_len"] = news["tokens"].map(len)

    os.makedirs(os.path.dirname(NEWS_OUT), exist_ok=True)
    # 强制 pyarrow 引擎，确保 list[str] 正确持久化为 Arrow List<utf8>
    news[["date", "doc_id", "tokens", "token_len"]].to_parquet(NEWS_OUT, index=False, engine="pyarrow")
    logger.info(f"写出：{NEWS_OUT}（rows={len(news):,}，engine=pyarrow）")

    # ---------- fx ----------
    if not os.path.exists(FX_IN):
        raise FileNotFoundError(f"未找到汇率输入文件：{FX_IN}")
    logger.info(f"读取汇率：{FX_IN}")
    fx = pd.read_csv(FX_IN)

    required_fx_cols = {"date", "close"}
    missing_fx = required_fx_cols - set(fx.columns)
    if missing_fx:
        raise ValueError(f"fx 缺少必要列：{missing_fx}；需要列：{required_fx_cols}")

    fx["date"] = pd.to_datetime(fx["date"], format="%Y-%m-%d")
    fx["close"] = pd.to_numeric(fx["close"], errors="raise")
    fx = fx.sort_values("date").reset_index(drop=True)

    os.makedirs(os.path.dirname(FX_OUT), exist_ok=True)
    fx[["date", "close"]].to_parquet(FX_OUT, index=False, engine="pyarrow")
    logger.info(f"写出：{FX_OUT}（rows={len(fx):,}，engine=pyarrow）")

    # ---------- 元信息 ----------
    meta = {
        "news_rows": int(len(news)),
        "news_date_min": None if news.empty else str(news["date"].min().date()),
        "news_date_max": None if news.empty else str(news["date"].max().date()),
        "fx_rows": int(len(fx)),
        "fx_date_min": None if fx.empty else str(fx["date"].min().date()),
        "fx_date_max": None if fx.empty else str(fx["date"].max().date()),
        "note": "Step01 完成：CSV→Parquet（list[str]，engine=pyarrow）"
    }
    with open(META_OUT, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    logger.info(f"写出：{META_OUT}")
    logger.info("=== Step 01 — Prepare 结束 ===")


if __name__ == "__main__":
    main()
