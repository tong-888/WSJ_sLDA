#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 03 — Train (sLDA)

唯一配置入口：configs/default.yaml
必读键：
- data.news_path, data.fx_path
- dates.train.start (可为 null), dates.train.end (必填)
- align.mode ∈ {"forward","backward"}
- model.k, model.seed, model.n_iter
依赖 02 的输出：artifacts/vocab/vocab.json

输出：
- models/K{K}/{run_id}/model.bin           # tomotopy 模型快照
- models/K{K}/{run_id}/topics_top_words.csv
- models/K{K}/{run_id}/train_meta.json
- reports/train.log                        # 训练日志
"""

import os
import json
import time
import uuid
import logging
from datetime import datetime
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


# ========================= 日志 =========================
def setup_logger() -> logging.Logger:
    os.makedirs("reports", exist_ok=True)
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    # 清理重复 handler
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler("reports/train.log", encoding="utf-8")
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

    data  = cfg.get("data")  or {}
    dates = cfg.get("dates") or {}
    align = cfg.get("align") or {}
    model = cfg.get("model") or {}

    news_path = data.get("news_path")
    fx_path   = data.get("fx_path")
    if not news_path: raise KeyError("configs/default.yaml 缺少 data.news_path")
    if not fx_path:   raise KeyError("configs/default.yaml 缺少 data.fx_path")

    train = dates.get("train") or {}
    train_end   = train.get("end")
    train_start = train.get("start")  # 可为 None
    if not train_end:
        raise KeyError("configs/default.yaml 缺少 dates.train.end")

    mode = align.get("mode")
    if mode not in ("forward", "backward"):
        raise KeyError("configs/default.yaml align.mode 必须为 'forward' 或 'backward'")

    k      = model.get("k")
    seed   = model.get("seed")
    n_iter = model.get("n_iter")
    for kname, val in [("model.k", k), ("model.seed", seed), ("model.n_iter", n_iter)]:
        if val is None:
            raise KeyError(f"configs/default.yaml 缺少 {kname}")

    logger.info("已读取配置：configs/default.yaml")
    logger.info(f"配置：news_path={news_path} | fx_path={fx_path} | train=({train_start} ~ {train_end}) "
                f"| align.mode={mode} | K={k} | seed={seed} | n_iter={n_iter}")

    # 统一为时间戳
    ts = pd.to_datetime(train_start) if train_start else None
    te = pd.to_datetime(train_end)

    return news_path, fx_path, ts, te, mode, int(k), int(seed), int(n_iter)


# ========================= 工具函数 =========================
def standardize_tokens(news: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    # ndarray → list[str]
    import numpy as np
    nd_cnt = int(news["tokens"].map(lambda x: isinstance(x, np.ndarray)).sum())
    if nd_cnt > 0:
        logger.info(f"检测到 tokens 列中有 {nd_cnt:,} 条为 numpy.ndarray，开始标准化为 list[str] …")
        news = news.copy()
        news["tokens"] = news["tokens"].map(lambda x: x.tolist() if isinstance(x, np.ndarray) else x)
        logger.info("标准化完成。")
    if not news["tokens"].map(lambda x: isinstance(x, list)).all():
        raise TypeError("news.tokens 必须为 list[str]；请检查 Step 01 的输出。")
    return news


def build_y_t1(fx: pd.DataFrame) -> pd.DataFrame:
    fx = fx.sort_values("date").reset_index(drop=True)
    close = fx["close"].astype(float)
    y = np.log(close.shift(-1)) - np.log(close)
    return fx.assign(y_t1=y)[["date", "y_t1"]].dropna().reset_index(drop=True)


def align_docs(news: pd.DataFrame, y1: pd.DataFrame, mode: str) -> pd.DataFrame:
    """
    mode="forward":  对齐到 >= news_date 的最近交易日（原 next_trading_day）
    mode="backward": 对齐到 <= news_date 的最近交易日（D→D+1）
    返回列：doc_id, news_date, tokens, tok_len, label_date, y
    """
    direction = "forward" if mode == "forward" else "backward"
    left  = news.rename(columns={"date": "news_date"}).sort_values("news_date")
    right = y1.rename(columns={"date": "label_date"}).sort_values("label_date")

    aligned = pd.merge_asof(
        left=left, right=right,
        left_on="news_date", right_on="label_date",
        direction=direction, allow_exact_matches=True
    )
    aligned = aligned.dropna(subset=["y_t1"]).reset_index(drop=True)
    out = aligned.rename(columns={"y_t1": "y"})
    return out[["doc_id", "news_date", "tokens", "tok_len", "label_date", "y"]]


def ensure_vocab(logger: logging.Logger) -> set:
    vocab_path = Path("artifacts") / "vocab" / "vocab.json"
    if not vocab_path.exists():
        raise FileNotFoundError("未找到词表 artifacts/vocab/vocab.json，请先运行 Step 02。")
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    logger.info(f"已加载词表：{vocab_path}（size={len(vocab):,}）")
    return set(vocab)


def make_run_dir(K: int) -> Path:
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    run_dir = Path("models") / f"K{K}" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


# ========================= 主流程 =========================
def main():
    logger = setup_logger()
    logger.info("=== Step 03 — Train 开始 ===")

    news_path, fx_path, train_start, train_end, mode, K, SEED, N_ITER = load_cfg(logger)

    # 读取数据
    if not os.path.exists(news_path): raise FileNotFoundError(news_path)
    if not os.path.exists(fx_path):   raise FileNotFoundError(fx_path)
    news = pd.read_parquet(news_path, engine="pyarrow")
    fx   = pd.read_parquet(fx_path,   engine="pyarrow")

    # 校验列
    for c in ["date", "doc_id", "tokens"]:
        if c not in news.columns:
            raise KeyError(f"news 缺少列：{c}")
    if "close" not in fx.columns:
        raise KeyError("fx 缺少列：close")

    # 日期类型
    if not pd.api.types.is_datetime64_any_dtype(news["date"]):
        try: news["date"] = pd.to_datetime(news["date"])
        except Exception as e: raise TypeError("news.date 无法转换为 datetime64") from e
    if not pd.api.types.is_datetime64_any_dtype(fx["date"]):
        try: fx["date"] = pd.to_datetime(fx["date"])
        except Exception as e: raise TypeError("fx.date 无法转换为 datetime64") from e

    # tokens 标准化 & 词表过滤
    news = standardize_tokens(news, logger)
    news["tok_len"] = news["tokens"].map(len)  # 若已有 token_len 也无妨，覆盖一遍更稳
    vocab = ensure_vocab(logger)
    news["tokens"] = news["tokens"].map(lambda toks: [w for w in toks if w in vocab])
    news["tok_len"] = news["tokens"].map(len)
    news = news[news["tok_len"] > 0].sort_values("date").reset_index(drop=True)

    # 训练窗口
    if train_start is None:
        mask = (news["date"] <= train_end)
    else:
        mask = (news["date"] >= train_start) & (news["date"] <= train_end)
    news_tr = news.loc[mask].copy()
    logger.info(f"训练窗口：{('从最早' if train_start is None else train_start.date())} ~ {train_end.date()}")
    logger.info(f"训练窗口内原始文档数：{len(news_tr):,}")
    if len(news_tr) == 0:
        raise ValueError("训练窗口内无文档，请检查 dates.train.* 配置。")

    # 构造 y_t1 并对齐
    y1 = build_y_t1(fx)
    aligned = align_docs(news_tr[["doc_id", "date", "tokens", "tok_len"]], y1, mode=mode)
    logger.info(f"词表过滤后文档数：{len(aligned):,}")
    if len(aligned) == 0:
        raise ValueError("对齐后无可用样本，请检查 align.mode 与数据日期范围。")

    # 训练 sLDA
    import tomotopy as tp
    mdl = tp.SLDAModel(k=K, seed=SEED, vars=['l'])  # f=1 的线性监督变量
    t0 = time.time()

    logger.info("开始装载文档 …")
    # tqdm 一条进度条，不制造大量日志
    for _, r in tqdm(aligned.iterrows(), total=len(aligned), desc="add_doc", leave=False):
        toks = r["tokens"]
        y    = float(r["y"])
        mdl.add_doc(toks, [y])  # y 必须是 list[float]

    logger.info(f"开始训练：N_ITER={N_ITER}")
    # 只展示进度条，不打印每步日志
    for _ in tqdm(range(N_ITER), desc="train", leave=True):
        mdl.train(1)

    elapsed = time.time() - t0
    logger.info(f"训练完成，耗时 {elapsed/60:.2f} 分钟")

    # 保存模型与主题词
    run_dir = make_run_dir(K)
    snapshot = run_dir / "model.bin"
    mdl.save(str(snapshot))

    # 导出主题词（top-20）
    top_rows = []
    for k in range(K):
        words = mdl.get_topic_words(k, top_n=20)
        for rank, (w, p) in enumerate(words, 1):
            top_rows.append({"topic": k, "rank": rank, "word": w, "prob": float(p)})
    pd.DataFrame(top_rows).to_csv(run_dir / "topics_top_words.csv", index=False, encoding="utf-8")

    # 训练元信息
    meta = {
        "generated_at": datetime.now().isoformat(),
        "align_mode": mode,
        "train_window": {
            "start": (None if train_start is None else str(train_start.date())),
            "end": str(train_end.date())
        },
        "k": int(K),
        "seed": int(SEED),
        "n_iter": int(N_ITER),
        "n_docs": int(len(aligned)),
        "news_path": str(Path("configs/default.yaml").parent.parent / news_path) if not Path(news_path).is_absolute() else news_path,
        "fx_path":   str(Path("configs/default.yaml").parent.parent / fx_path)   if not Path(fx_path).is_absolute()   else fx_path,
    }
    with open(run_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info(f"模型已保存：{snapshot}")
    logger.info(f"主题词：{run_dir/'topics_top_words.csv'}")
    logger.info(f"元信息：{run_dir/'train_meta.json'}")
    logger.info("=== Step 03 — Train 结束 ===")


if __name__ == "__main__":
    main()
