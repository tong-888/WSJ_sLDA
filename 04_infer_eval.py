#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 04 — Infer & Eval (sLDA)

唯一配置入口：configs/default.yaml
必读键：
- data.news_path, data.fx_path
- dates.val.start, dates.val.end
- dates.test.start, dates.test.end (可为 null)
- align.mode ∈ {"forward","backward"}    # forward = 原 next_trading_day 规则
- model.k                                 # 用于自动选取最新模型目录 models/K{K}/
- eval.infer_iter
- eval.horizons (list[int])

依赖：
- 词表：artifacts/vocab/vocab.json
- 模型：自动选用 models/K{K}/ 下最新 run 的 model.bin

输出：
- preds/val/pred_daily.csv                # H=1；若有 H>1：pred_daily_H{H}.csv
- preds/test/pred_daily.csv               # 同上
- reports/eval/val_metrics*.csv           # H=1 或 H>1 的对应文件
- reports/eval/test_metrics*.csv
- reports/eval/infer_eval.log             # 日志
- reports/eval/summary.json               # 汇总（包含各 H 的指标与路径）
"""

import os
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm.auto import tqdm


# ========================= 日志 =========================
def setup_logger() -> logging.Logger:
    out_dir = Path("reports") / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("infer_eval")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    # 清理旧 handler，避免重复输出
    for h in list(logger.handlers):
        logger.removeHandler(h)

    fh = logging.FileHandler(out_dir / "infer_eval.log", encoding="utf-8")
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
    evalc = cfg.get("eval")  or {}

    news_path = data.get("news_path")
    fx_path   = data.get("fx_path")
    if not news_path: raise KeyError("configs/default.yaml 缺少 data.news_path")
    if not fx_path:   raise KeyError("configs/default.yaml 缺少 data.fx_path")

    val = dates.get("val") or {}
    test = dates.get("test") or {}
    val_start = val.get("start"); val_end = val.get("end")
    test_start = test.get("start"); test_end = test.get("end")  # 可为 None
    if not (val_start and val_end):
        raise KeyError("configs/default.yaml 缺少 dates.val.start / dates.val.end")
    if not test_start:
        raise KeyError("configs/default.yaml 缺少 dates.test.start")
    # test_end 允许 None

    mode = align.get("mode")
    if mode not in ("forward", "backward"):
        raise KeyError("configs/default.yaml align.mode 必须为 'forward' 或 'backward'")

    K = model.get("k")
    if K is None:
        raise KeyError("configs/default.yaml 缺少 model.k（用于定位模型目录）")

    infer_iter = evalc.get("infer_iter")
    horizons   = evalc.get("horizons")
    if infer_iter is None:
        raise KeyError("configs/default.yaml 缺少 eval.infer_iter")
    if not isinstance(horizons, list) or not horizons:
        raise KeyError("configs/default.yaml 缺少 eval.horizons（非空列表）")

    # 统一转为时间戳
    VS = pd.to_datetime(val_start);   VE = pd.to_datetime(val_end)
    TS = pd.to_datetime(test_start);  TE = (pd.to_datetime(test_end) if test_end else None)

    logger.info("已读取配置：configs/default.yaml")
    logger.info(f"配置：news_path={news_path} | fx_path={fx_path} | "
                f"VAL={VS.date()}~{VE.date()} | TEST≥{TS.date()}{'' if TE is None else ' 且 ≤'+str(TE.date())} | "
                f"align.mode={mode} | K={K} | infer_iter={infer_iter} | horizons={horizons}")

    return news_path, fx_path, VS, VE, TS, TE, mode, int(K), int(infer_iter), list(map(int, horizons))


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
        raise TypeError("tokens 列标准化后仍存在非 list 类型，请检查 Step 01 输出。")
    return news


def ensure_vocab(logger: logging.Logger) -> set:
    vocab_path = Path("artifacts") / "vocab" / "vocab.json"
    if not vocab_path.exists():
        raise FileNotFoundError("未找到词表 artifacts/vocab/vocab.json，请先运行 Step 02。")
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    logger.info(f"已加载词表：{vocab_path}（size={len(vocab):,}）")
    return set(vocab)


def build_labels_H(fx: pd.DataFrame, H: int) -> pd.DataFrame:
    """构造 H 日视窗收益：y_tH = log C_{t+H} - log C_t，锚定在交易日 t。"""
    fx = fx.sort_values("date").reset_index(drop=True)
    close = fx["close"].astype(float)
    y = np.log(close.shift(-H)) - np.log(close)
    out = fx.assign(**{f"y_t{H}": y}).dropna(subset=[f"y_t{H}"]).reset_index(drop=True)
    return out[["date", f"y_t{H}"]]


def align_docs(news: pd.DataFrame, y1: pd.DataFrame, mode: str) -> pd.DataFrame:
    """
    mode="forward":  对齐到 >= news_date 的最近交易日（原 next_trading_day）
    mode="backward": 对齐到 <= news_date 的最近交易日（D→D+1）
    返回列：doc_id, date(=news_date), tokens, tok_len, label_date
    （label_date 用于后续日级聚合锚定到交易日）
    """
    direction = "forward" if mode == "forward" else "backward"
    left  = news.rename(columns={"date": "news_date"}).sort_values("news_date")
    right = y1.rename(columns={"date": "label_date"}).sort_values("label_date")

    aligned = pd.merge_asof(
        left=left, right=right,
        left_on="news_date", right_on="label_date",
        direction=direction, allow_exact_matches=True
    )
    # 仅用于确定可对齐的交易日（看 y_t1 是否存在），y 数值后续不用
    aligned = aligned.dropna(subset=["y_t1"]).reset_index(drop=True)
    out = aligned.rename(columns={"news_date": "date"})
    return out[["doc_id", "date", "tokens", "tok_len", "label_date"]]


def weighted_daily(preds_df: pd.DataFrame, col_pred: str) -> pd.DataFrame:
    """
    用 tok_len 作为权重的日级加权平均，避免 groupby.apply 的 FutureWarning。
    """
    df = preds_df.dropna(subset=[col_pred]).copy()
    if df.empty:
        return pd.DataFrame(columns=["date", col_pred])
    df["w"]  = df["tok_len"].astype(float).clip(lower=1.0)
    df["wy"] = df["w"] * df[col_pred].astype(float)
    g = df.groupby("label_date", as_index=False).agg(sum_w=("w", "sum"), sum_wy=("wy", "sum"))
    g["yhat"] = g["sum_wy"] / g["sum_w"]
    out = g[["label_date", "yhat"]].rename(columns={"label_date": "date"})
    return out.sort_values("date").reset_index(drop=True)


def metrics(df: pd.DataFrame, col_true: str, col_pred: str) -> Dict[str, Any]:
    y = df[col_true].to_numpy(dtype=float)
    yhat = df[col_pred].to_numpy(dtype=float)
    err = yhat - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae  = float(np.mean(np.abs(err)))
    sse = float(np.sum(err ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2  = float(1.0 - sse / sst) if sst > 0 else float("nan")
    dir_acc = float(np.mean(np.sign(yhat) == np.sign(y)))
    return {"n": int(len(df)), "rmse": rmse, "mae": mae, "r2": r2, "direction_acc": dir_acc}


def choose_model_dir(K: int, logger: logging.Logger) -> Path:
    base = Path("models") / f"K{K}"
    if not base.exists():
        raise FileNotFoundError(f"未找到模型目录：{base}")
    subs = sorted([p for p in base.iterdir() if p.is_dir()])
    if not subs:
        raise FileNotFoundError(f"模型目录为空：{base}")
    chosen = subs[-1]
    logger.info(f"未显式指定模型目录，自动选择最新：{chosen}")
    return chosen


def infer_worker(snapshot_path: str, token_seqs: List[List[str]], infer_iter: int, eta_hat):
    import tomotopy as tp
    mdl = tp.SLDAModel.load(snapshot_path)
    out = []
    for toks in token_seqs:
        # 推断 θ 并估计 y
        doc = mdl.make_doc(toks)
        mdl.infer(doc, iter=infer_iter)
        try:
            y_list = mdl.estimate(doc)
            yhat = float(y_list[0]) if isinstance(y_list, (list, tuple, np.ndarray)) else float(y_list)
            out.append(yhat)
        except Exception:
            if eta_hat is None:
                out.append(np.nan)
            else:
                theta = np.asarray(doc.get_topic_dist(), dtype=float)
                out.append(float(theta.dot(eta_hat)))
    return out


def compute_eta_hat(mdl) -> np.ndarray | None:
    # 以训练语料上的 (θ, y) 做最小二乘回归，得到回退用的线性系数
    X, y = [], []
    for d in mdl.docs:
        try:
            theta = d.get_topic_dist()
            yy = getattr(d, "y", None)
            if yy is None:
                continue
            y_val = float(yy[0]) if isinstance(yy, (list, tuple, np.ndarray)) else float(yy)
            X.append(theta); y.append(y_val)
        except Exception:
            continue
    if not X or len(X) != len(y):
        return None
    X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
    try:
        eta_hat, *_ = np.linalg.lstsq(X, y, rcond=None)
        return eta_hat
    except Exception:
        return None


# ========================= 主流程 =========================
def main():
    logger = setup_logger()
    logger.info("=== Step 04 — Infer & Eval 开始 ===")

    news_path, fx_path, VS, VE, TS, TE, MODE, K, INFER_ITER, HORIZONS = load_cfg(logger)

    # 读取数据
    if not os.path.exists(news_path): raise FileNotFoundError(news_path)
    if not os.path.exists(fx_path):   raise FileNotFoundError(fx_path)
    news = pd.read_parquet(news_path, engine="pyarrow")
    fx   = pd.read_parquet(fx_path,   engine="pyarrow")

    # 列校验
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

    # 标准化 & 词表过滤
    news = standardize_tokens(news, logger).sort_values("date").reset_index(drop=True)
    vocab = ensure_vocab(logger)
    news["tokens"] = news["tokens"].map(lambda toks: [w for w in toks if w in vocab])
    news["tok_len"] = news["tokens"].map(len)
    news = news[news["tok_len"] > 0].reset_index(drop=True)
    logger.info(f"推断前过滤到词表：保留文档 {len(news):,} 条")

    # 载入模型
    import tomotopy as tp
    model_dir = choose_model_dir(K, logger)
    snapshot = model_dir / "model.bin"
    if not snapshot.exists():
        raise FileNotFoundError(f"未找到模型快照：{snapshot}")
    mdl = tp.SLDAModel.load(str(snapshot))
    logger.info(f"模型已加载：{snapshot}")

    # 回退系数 η̂
    eta_hat = compute_eta_hat(mdl)
    if eta_hat is None:
        logger.info("未能从模型构造回退 η̂；将仅尝试 mdl.estimate(doc)。")
    else:
        logger.info("已构造回退 η̂（OLS on θ→y），长度=%d", len(eta_hat))

    # 对齐（基于 H=1 的交易日锚点）
    y1 = build_labels_H(fx, H=1).rename(columns={"y_t1": "y_t1"})
    aligned = align_docs(news[["doc_id", "date", "tokens", "tok_len"]], y1, mode=MODE)
    # 切分验证/测试（按对齐后的文档日期=新闻自然日）
    val_mask  = (aligned["date"] >= VS) & (aligned["date"] <= VE)
    test_mask = (aligned["date"] >= TS) & (True if TE is None else (aligned["date"] <= TE))
    val_df  = aligned.loc[val_mask].reset_index(drop=True)
    test_df = aligned.loc[test_mask].reset_index(drop=True)
    logger.info(f"验证集文档数：{len(val_df):,} | 测试集文档数：{len(test_df):,}")

    # 并行推断设置：默认占满 CPU（用库的并行，不手写多线程）
    JOBS = -1
    BACKEND = "loky"
    CHUNK_SIZE = 2000

    def infer_block(df: pd.DataFrame, desc: str) -> pd.DataFrame:
        if df.empty:
            return df.assign(yhat=np.nan)
        tokens_list = df["tokens"].tolist()
        n = len(tokens_list)
        chunks = [tokens_list[i:i+CHUNK_SIZE] for i in range(0, n, CHUNK_SIZE)]
        logger.info(f"{desc}: 并行推断启动 — jobs={JOBS}, backend={BACKEND}, chunks={len(chunks)}, chunk_size={CHUNK_SIZE}")
        results = Parallel(n_jobs=JOBS, backend=BACKEND)(
            delayed(infer_worker)(str(snapshot), ch, INFER_ITER, eta_hat) for ch in chunks
        )
        preds = [p for sub in results for p in sub]
        if len(preds) != n:
            raise RuntimeError("并行推断后长度不一致，请检查。")
        logger.info(f"{desc}: 并行推断完成")
        return df.assign(yhat=preds)

    val_inf  = infer_block(val_df,  "infer(val)")
    test_inf = infer_block(test_df, "infer(test)")

    # 加权到日级（按 label_date 作为锚点）
    val_daily  = weighted_daily(val_inf,  "yhat")
    test_daily = weighted_daily(test_inf, "yhat")

    # 评估多个视窗 H
    preds_dir_val  = Path("preds") / "val";  preds_dir_val.mkdir(parents=True, exist_ok=True)
    preds_dir_test = Path("preds") / "test"; preds_dir_test.mkdir(parents=True, exist_ok=True)
    report_dir = Path("reports") / "eval";   report_dir.mkdir(parents=True, exist_ok=True)

    metrics_val: Dict[str, Any] = {}
    metrics_test: Dict[str, Any] = {}
    paths_val: Dict[str, Dict[str, str]] = {}
    paths_test: Dict[str, Dict[str, str]] = {}

    for H in HORIZONS:
        yH = build_labels_H(fx, H=H).rename(columns={f"y_t{H}": "y"})
        # 与预测日级数据（锚在交易日）做内连接
        val_eval  = val_daily.merge(yH, on="date", how="inner").sort_values("date").reset_index(drop=True)
        test_eval = test_daily.merge(yH, on="date", how="inner").sort_values("date").reset_index(drop=True)

        # 写文件名（H=1 使用历史命名；H>1 带后缀）
        pred_val_path  = preds_dir_val  / ("pred_daily.csv" if H == 1 else f"pred_daily_H{H}.csv")
        pred_test_path = preds_dir_test / ("pred_daily.csv" if H == 1 else f"pred_daily_H{H}.csv")
        metr_val_path  = report_dir / ("val_metrics.csv" if H == 1 else f"val_metrics_H{H}.csv")
        metr_test_path = report_dir / ("test_metrics.csv" if H == 1 else f"test_metrics_H{H}.csv")

        val_eval.rename(columns={"yhat": "yhat"}).to_csv(pred_val_path, index=False, encoding="utf-8")
        test_eval.rename(columns={"yhat": "yhat"}).to_csv(pred_test_path, index=False, encoding="utf-8")

        m_val  = metrics(val_eval,  "y", "yhat")
        m_test = metrics(test_eval, "y", "yhat")
        pd.DataFrame([m_val]).to_csv(metr_val_path, index=False, encoding="utf-8")
        pd.DataFrame([m_test]).to_csv(metr_test_path, index=False, encoding="utf-8")

        logger.info(f"[val  | H={H}] n={m_val['n']}  RMSE={m_val['rmse']:.6g}  MAE={m_val['mae']:.6g}  R2={m_val['r2']:.4f}  DIR_ACC={m_val['direction_acc']:.3f}")
        logger.info(f"[test | H={H}] n={m_test['n']} RMSE={m_test['rmse']:.6g} MAE={m_test['mae']:.6g} R2={m_test['r2']:.4f} DIR_ACC={m_test['direction_acc']:.3f}")
        logger.info(f"[val  | H={H}] 预测：{pred_val_path}")
        logger.info(f"[val  | H={H}] 指标：{metr_val_path}")
        logger.info(f"[test | H={H}] 预测：{pred_test_path}")
        logger.info(f"[test | H={H}] 指标：{metr_test_path}")

        key = f"H{H}"
        metrics_val[key]  = m_val
        metrics_test[key] = m_test
        paths_val[key]  = {"pred_path": str(pred_val_path),  "metrics_path": str(metr_val_path)}
        paths_test[key] = {"pred_path": str(pred_test_path), "metrics_path": str(metr_test_path)}

    # 汇总
    summary = {
        "model_dir": str(choose_model_dir(K, logger)),
        "k": int(K),
        "infer_iter": int(INFER_ITER),
        "align_mode": MODE,
        "horizons": HORIZONS,
        "val": {"metrics": metrics_val, "paths": paths_val},
        "test": {"metrics": metrics_test, "paths": paths_test},
        "generated_at": datetime.now().isoformat()
    }
    sum_path = Path("reports") / "eval" / "summary.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("=== Step 04 — Infer & Eval 完成 ===")
    print("评估完成。请查看：preds/ 与 reports/eval/ 目录。")


if __name__ == "__main__":
    main()
