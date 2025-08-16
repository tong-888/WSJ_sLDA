#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 05 — Sweep (K, seed, n_iter, infer_iter)

唯一配置入口：
- 基底：configs/default.yaml   （提供 data/dates/align/model/eval/sweep 等全部键）
- 覆盖：configs/sweep.yaml     （可选，仅覆盖 default.yaml 中的 sweep 小节）

行为：
- 逐个 (K, seed) 任务：
  1) 临时覆写 default.yaml 中的 model.k/model.seed/model.n_iter/eval.infer_iter
  2) 运行 03_train.py
  3) 运行 04_infer_eval.py
  4) 读取 reports/eval/summary.json 汇总指标（默认取 H=1，若不存在则取 horizons 列表的第一个）

输出：
- reports/sweep/sweep.log
- reports/sweep/sweep_results.csv
- reports/sweep/best.json
- reports/sweep/leaderboard.md
"""

import os
import sys
import json
import time
import shutil
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple

import pandas as pd
from tqdm.auto import tqdm
import subprocess


CFG_DEFAULT = Path("configs") / "default.yaml"
CFG_SWEEP   = Path("configs") / "sweep.yaml"
SWEEP_DIR   = Path("reports") / "sweep"
EVAL_DIR    = Path("reports") / "eval"
SUMMARY_JSON = EVAL_DIR / "summary.json"


# ========================= 日志 =========================
def setup_logger() -> logging.Logger:
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("sweep")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler(SWEEP_DIR / "sweep.log", encoding="utf-8")
    fh.setLevel(logging.INFO); fh.setFormatter(fmt)
    sh = logging.StreamHandler(); sh.setLevel(logging.INFO); sh.setFormatter(fmt)
    logger.addHandler(fh); logger.addHandler(sh)
    return logger


# ========================= YAML 读写 =========================
def read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"缺少配置文件：{path}")
    try:
        import yaml
    except Exception as e:
        raise ImportError("缺少依赖 pyyaml，请先安装：pip install pyyaml") from e
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def write_yaml(path: Path, data: Dict[str, Any]) -> None:
    try:
        import yaml
    except Exception as e:
        raise ImportError("缺少依赖 pyyaml，请先安装：pip install pyyaml") from e
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def deep_get(d: Dict[str, Any], keys: List[str], default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def merge_sweep_cfg(base_default: Dict[str, Any], logger: logging.Logger) -> Dict[str, Any]:
    """
    只覆盖 default['sweep'] 小节；没有则保留 default。
    """
    out = dict(base_default)  # 浅拷贝即可（我们只动浅层）
    if CFG_SWEEP.exists():
        y = read_yaml(CFG_SWEEP)
        if "sweep" in y and isinstance(y["sweep"], dict):
            sw = out.get("sweep", {}) or {}
            sw.update(y["sweep"])
            out["sweep"] = sw
            logger.info(f"检测到覆盖配置：{CFG_SWEEP}（仅覆盖 sweep 小节）")
        else:
            logger.info(f"{CFG_SWEEP} 存在但未包含 'sweep' 小节，忽略覆盖。")
    else:
        logger.info("未检测到 configs/sweep.yaml，使用 default.yaml 内的 sweep 配置。")
    return out


# ========================= 子进程执行 =========================
def run_py(script: str, logger: logging.Logger) -> int:
    """
    串行运行子脚本，实时转发输出（以防编码问题，统一为 utf-8 + replace）。
    """
    cmd = [sys.executable, script]
    logger.info(f"运行命令：{' '.join(cmd)}")
    # 使用 text=True + errors='replace' 避免编码异常中断
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    assert proc.stdout is not None
    for line in proc.stdout:
        logger.info(line.rstrip("\n"))
    proc.wait()
    rc = proc.returncode
    if rc != 0:
        logger.error(f"{script} 退出码={rc}")
    return rc


# ========================= 汇总工具 =========================
def read_summary(logger: logging.Logger) -> Dict[str, Any]:
    if not SUMMARY_JSON.exists():
        raise FileNotFoundError(f"未找到 {SUMMARY_JSON}，请检查 04 是否成功完成。")
    with open(SUMMARY_JSON, "r", encoding="utf-8") as f:
        j = json.load(f)
    return j


def choose_first_h(summary: Dict[str, Any]) -> str:
    # 尝试优先使用 H1；若没有就取 horizons 列表中的第一个
    if "val" in summary and "metrics" in summary["val"] and "H1" in summary["val"]["metrics"]:
        return "H1"
    hs = summary.get("horizons") or []
    if not hs:
        return "H1"
    return f"H{hs[0]}"


def extract_row(summary: Dict[str, Any], k: int, seed: int, n_iter: int, infer_iter: int) -> Dict[str, Any]:
    key = choose_first_h(summary)
    val_m = summary["val"]["metrics"].get(key, {})
    test_m = summary["test"]["metrics"].get(key, {})
    val_p = summary["val"]["paths"].get(key, {})
    test_p = summary["test"]["paths"].get(key, {})

    row = {
        "k": k,
        "seed": seed,
        "n_iter": n_iter,
        "infer_iter": infer_iter,
        "model_dir": summary.get("model_dir"),
        "val_n": val_m.get("n"),
        "val_rmse": val_m.get("rmse"),
        "val_mae": val_m.get("mae"),
        "val_r2": val_m.get("r2"),
        "val_direction_acc": val_m.get("direction_acc"),
        "test_n": test_m.get("n"),
        "test_rmse": test_m.get("rmse"),
        "test_mae": test_m.get("mae"),
        "test_r2": test_m.get("r2"),
        "test_direction_acc": test_m.get("direction_acc"),
        "preds_val": val_p.get("pred_path"),
        "metrics_val": val_p.get("metrics_path"),
        "preds_test": test_p.get("pred_path"),
        "metrics_test": test_p.get("metrics_path"),
        "topics_path": (str(Path(summary.get("model_dir","")) / "topics_top_words.csv") if summary.get("model_dir") else None),
        "status": "done",
        "started_at": None,
        "finished_at": None,
    }
    return row


def rank_leaderboard(df: pd.DataFrame, choose_by: str, secondary: List[str]) -> pd.DataFrame:
    # 规则：choose_by 最大优先；如遇 NaN 记为 -inf（或 +inf 视指标而定）
    # 我们按常见指标方向做约定：r2/dir_acc 越大越好、rmse/mae 越小越好
    def sort_key(col):
        if col is None or col not in df.columns:
            return None, True
        ascending = False
        if any(x in col for x in ["rmse", "mae"]):
            ascending = True
        return col, ascending

    cols = []
    orders = []
    for c in [choose_by] + (secondary or []):
        sk = sort_key(c)
        if sk[0] is not None:
            cols.append(sk[0]); orders.append(sk[1])

    if not cols:
        cols = ["val_r2"]; orders = [False]

    # NaN 处理：填充到极端以免扰乱排序
    df2 = df.copy()
    for c, asc in zip(cols, orders):
        if asc:
            df2[c] = df2[c].fillna(float("inf"))
        else:
            df2[c] = df2[c].fillna(float("-inf"))

    return df2.sort_values(cols, ascending=orders, kind="mergesort").reset_index(drop=True)


# ========================= 主流程 =========================
def main():
    logger = setup_logger()
    logger.info("=== Step 05 — Sweep 开始 ===")

    # 读 default.yaml 并可选合并 sweep.yaml 的 sweep 小节
    base_cfg = read_yaml(CFG_DEFAULT)
    merged_cfg = merge_sweep_cfg(base_cfg, logger)
    sweep_cfg = merged_cfg.get("sweep") or {}
    for key in ["ks", "seeds", "n_iter", "infer_iter", "choose_by", "secondary", "resume"]:
        if key not in sweep_cfg:
            raise KeyError(f"configs/default.yaml（或 sweep.yaml）缺少 sweep.{key}")

    ks: List[int] = list(map(int, sweep_cfg["ks"]))
    seeds: List[int] = list(map(int, sweep_cfg["seeds"]))
    n_iter: int = int(sweep_cfg["n_iter"])
    infer_iter: int = int(sweep_cfg["infer_iter"])
    choose_by: str = str(sweep_cfg["choose_by"])
    secondary: List[str] = list(map(str, (sweep_cfg.get("secondary") or [])))
    resume: bool = bool(sweep_cfg.get("resume"))

    logger.info(f"配置：{json.dumps({'ks': ks, 'seeds': seeds, 'n_iter': n_iter, 'infer_iter': infer_iter, 'choose_by': choose_by, 'secondary': secondary, 'resume': resume}, ensure_ascii=False)}")

    # 准备结果存放
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    results_csv = SWEEP_DIR / "sweep_results.csv"
    leaderboard_md = SWEEP_DIR / "leaderboard.md"
    best_json = SWEEP_DIR / "best.json"

    # 载入已有结果（resume）
    rows: List[Dict[str, Any]] = []
    if resume and results_csv.exists():
        try:
            old = pd.read_csv(results_csv)
            for _, r in old.iterrows():
                rows.append(r.to_dict())
            logger.info(f"Resume: 载入已有结果 {len(rows)} 条，将跳过已完成的 (k,seed,n_iter,infer_iter)。")
        except Exception as e:
            logger.warning(f"Resume: 读取旧结果失败，将从头开始。原因：{e}")

    def already_done(k:int, seed:int, n_iter:int, infer_iter:int) -> bool:
        for r in rows:
            if int(r.get("k", -1))==k and int(r.get("seed",-1))==seed and int(r.get("n_iter",-1))==n_iter and int(r.get("infer_iter",-1))==infer_iter and str(r.get("status",""))=="done":
                return True
        return False

    # 备份 default.yaml
    backup_path = CFG_DEFAULT.with_suffix(".yaml.bak")
    shutil.copy2(CFG_DEFAULT, backup_path)
    logger.info(f"已备份 {CFG_DEFAULT} -> {backup_path}")

    try:
        total = len(ks) * len(seeds)
        pbar = tqdm(total=total, desc="Sweep", leave=True)

        for k in ks:
            for seed in seeds:
                if already_done(k, seed, n_iter, infer_iter):
                    logger.info(f"[K={k} seed={seed}] 已在结果中，跳过（resume）。")
                    pbar.update(1)
                    continue

                # —— 临时覆写 default.yaml（只改 model/eval 的扫参键）——
                cfg = read_yaml(CFG_DEFAULT)  # 以当前 default 为基，避免其他键丢失
                # 安全检查
                if "model" not in cfg or "eval" not in cfg:
                    raise KeyError("default.yaml 缺少 model 或 eval 小节。")

                cfg.setdefault("model", {})
                cfg["model"]["k"] = int(k)
                cfg["model"]["seed"] = int(seed)
                cfg["model"]["n_iter"] = int(n_iter)

                cfg.setdefault("eval", {})
                cfg["eval"]["infer_iter"] = int(infer_iter)

                write_yaml(CFG_DEFAULT, cfg)
                logger.info(f"[K={k} seed={seed}] 已覆写 default.yaml：model.k={k}, model.seed={seed}, model.n_iter={n_iter}, eval.infer_iter={infer_iter}")

                started_at = time.strftime("%Y-%m-%d %H:%M:%S")

                # —— 运行 03/04 ——（串行，避免 default.yaml 写冲突）
                rc1 = run_py("03_train.py", logger)
                if rc1 != 0:
                    rows.append({
                        "k": k, "seed": seed, "n_iter": n_iter, "infer_iter": infer_iter,
                        "model_dir": None,
                        "val_n": None, "val_rmse": None, "val_mae": None, "val_r2": None, "val_direction_acc": None,
                        "test_n": None, "test_rmse": None, "test_mae": None, "test_r2": None, "test_direction_acc": None,
                        "preds_val": None, "metrics_val": None, "preds_test": None, "metrics_test": None,
                        "topics_path": None,
                        "status": "train_failed",
                        "started_at": started_at, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")
                    })
                    pbar.update(1)
                    continue

                rc2 = run_py("04_infer_eval.py", logger)
                if rc2 != 0:
                    rows.append({
                        "k": k, "seed": seed, "n_iter": n_iter, "infer_iter": infer_iter,
                        "model_dir": None,
                        "val_n": None, "val_rmse": None, "val_mae": None, "val_r2": None, "val_direction_acc": None,
                        "test_n": None, "test_rmse": None, "test_mae": None, "test_r2": None, "test_direction_acc": None,
                        "preds_val": None, "metrics_val": None, "preds_test": None, "metrics_test": None,
                        "topics_path": None,
                        "status": "infer_failed",
                        "started_at": started_at, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")
                    })
                    pbar.update(1)
                    continue

                # —— 读取 summary.json 汇总 ——
                try:
                    summary = read_summary(logger)
                    row = extract_row(summary, k, seed, n_iter, infer_iter)
                    row["status"] = "done"
                    row["started_at"]  = started_at
                    row["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    rows.append(row)
                except Exception as e:
                    logger.exception(f"[K={k} seed={seed}] 汇总结果异常：{e}")
                    rows.append({
                        "k": k, "seed": seed, "n_iter": n_iter, "infer_iter": infer_iter,
                        "model_dir": None,
                        "val_n": None, "val_rmse": None, "val_mae": None, "val_r2": None, "val_direction_acc": None,
                        "test_n": None, "test_rmse": None, "test_mae": None, "test_r2": None, "test_direction_acc": None,
                        "preds_val": None, "metrics_val": None, "preds_test": None, "metrics_test": None,
                        "topics_path": None,
                        "status": "summary_failed",
                        "started_at": started_at, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")
                    })

                # —— 及时落盘（断点可续）——
                pd.DataFrame(rows).to_csv(results_csv, index=False, encoding="utf-8")
                pbar.update(1)

        pbar.close()

        # —— 产出排行榜 & best.json ——
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(results_csv, index=False, encoding="utf-8")

            # 仅选择 status=done 的行参与排名
            ok = df[df["status"] == "done"].copy()
            if not ok.empty:
                lb = rank_leaderboard(ok, choose_by=choose_by, secondary=secondary)

                # 写 leaderboard.md
                with open(leaderboard_md, "w", encoding="utf-8") as f:
                    f.write("# Sweep Leaderboard\n\n")
                    f.write(f"- 排序键：{choose_by}；次排序：{', '.join(secondary) if secondary else '(无)'}\n\n")
                    f.write(lb[[
                        "k","seed","n_iter","infer_iter",
                        "val_n","val_rmse","val_mae","val_r2","val_direction_acc",
                        "test_n","test_rmse","test_mae","test_r2","test_direction_acc",
                        "model_dir"
                    ]].to_markdown(index=False))
                    f.write("\n")

                # best.json
                best_row = lb.iloc[0].to_dict()
                with open(best_json, "w", encoding="utf-8") as f:
                    json.dump(best_row, f, ensure_ascii=False, indent=2)

                logger.info(f"排行榜与最佳结果已写入：\n- {leaderboard_md}\n- {best_json}")
            else:
                logger.warning("没有成功 (status=done) 的任务，未生成 leaderboard/best。")

        logger.info("=== Step 05 — Sweep 结束 ===")

    finally:
        # —— 恢复 default.yaml ——
        try:
            shutil.copy2(backup_path, CFG_DEFAULT)
            logger.info(f"已恢复 {CFG_DEFAULT} 自 {backup_path}")
        except Exception as e:
            logger.error(f"恢复 {CFG_DEFAULT} 失败，请手动检查：{e}")

if __name__ == "__main__":
    main()