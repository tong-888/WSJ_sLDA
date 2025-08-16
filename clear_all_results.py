#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
一键清理本项目运行产物（移动到 tmp/ 时间戳目录）
- 必须带参数: -yes
- 随后需输入密码: iamtong  （不回显）
- 将把以下目录（若存在）整体“移动”到仓库根目录 tmp/<YYYYmmdd-HHMMSS>/ 下，保持相对路径结构：
    models/
    artifacts/vocab/
    reports/train/
    reports/eval/
    reports/sweep/
    preds/
- 保留：
    data/
    configs/
    代码与文档（*.py, docs/ 等）

运行示例：
    python clear_all_results.py -yes
"""

import os
import sys
import shutil
import logging
from getpass import getpass
from pathlib import Path
from datetime import datetime
from tqdm.auto import tqdm
import json

# --------- 配置：要移动与保留的路径 ---------
PROJECT_ROOT = Path(".").resolve()

DELETE_DIRS = [
    PROJECT_ROOT / "models",
    PROJECT_ROOT / "artifacts" / "vocab",
    PROJECT_ROOT / "reports" / "train",
    PROJECT_ROOT / "reports" / "eval",
    PROJECT_ROOT / "reports" / "sweep",
    PROJECT_ROOT / "preds",
]

# 日志目录（不移动）
MAINTAIN_DIR = PROJECT_ROOT / "reports" / "maintenance"
MAINTAIN_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = MAINTAIN_DIR / "clear.log"


# --------- 日志 ---------
def setup_logger() -> logging.Logger:
    logger = logging.getLogger("clear_all")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    for h in list(logger.handlers):
        logger.removeHandler(h)

    fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
    fh.setLevel(logging.INFO); fh.setFormatter(fmt)
    sh = logging.StreamHandler(); sh.setLevel(logging.INFO); sh.setFormatter(fmt)

    logger.addHandler(fh); logger.addHandler(sh)
    return logger


# --------- 工具 ---------
def humanize_bytes(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    s = 0
    f = float(n)
    while f >= 1024 and s < len(units) - 1:
        f /= 1024.0
        s += 1
    return f"{f:.2f} {units[s]}"

def dir_size_bytes(p: Path) -> int:
    total = 0
    if not p.exists():
        return 0
    for root, _dirs, files in os.walk(p, topdown=True):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except Exception:
                pass
    return total

def make_unique_dir(base: Path) -> Path:
    """
    base: tmp/<YYYYmmdd-HHMMSS>
    若已存在，在后面追加 -01, -02 ...
    """
    if not base.exists():
        base.mkdir(parents=True, exist_ok=True)
        return base
    i = 1
    while True:
        cand = base.parent / f"{base.name}-{i:02d}"
        if not cand.exists():
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        i += 1

def move_preserving_structure(src: Path, dest_root: Path, logger: logging.Logger) -> Path:
    """
    将 src 移动到 dest_root 下，并保持相对路径结构：
      src = <PROJECT_ROOT>/reports/eval
      -> dest = <dest_root>/reports/eval
    返回最终目标路径
    """
    rel = src.relative_to(PROJECT_ROOT)
    target_parent = dest_root / rel.parent
    target_parent.mkdir(parents=True, exist_ok=True)
    # shutil.move 的规则：如果目标是目录，则移动到该目录内，保留 basename
    target_dir = target_parent / src.name
    logger.info(f"移动：{src}  →  {target_dir}")
    shutil.move(str(src), str(target_parent))
    return target_dir


# --------- 主流程 ---------
def main():
    logger = setup_logger()
    logger.info("=== Clear All Results (move-to-tmp) 开始 ===")

    # 1) 参数校验
    if "-yes" not in sys.argv and "--yes" not in sys.argv:
        print("安全保护：必须带参数 -yes 才会执行。示例：python clear_all_results.py -yes")
        logger.info("未提供 -yes，已安全退出。")
        sys.exit(1)

    # 2) 密码校验
    pw = getpass("请输入清理密码（不回显）：")
    if pw != "iamtong":
        print("密码错误，已退出。")
        logger.info("密码错误，已退出。")
        sys.exit(1)

    # 3) 统计待移动目录与总大小
    existing = [p for p in DELETE_DIRS if p.exists()]
    total_bytes = sum(dir_size_bytes(p) for p in existing)

    logger.info("待移动目录（存在的）：")
    for p in existing:
        logger.info(f"  - {p}  （约 {humanize_bytes(dir_size_bytes(p))}）")
    logger.info(f"合计预计移动体量：{humanize_bytes(total_bytes)}")

    if not existing:
        logger.info("没有可移动的目标。")
        print("没有可移动的目标。")
        logger.info("=== Clear All Results 结束 ===")
        return

    # 4) 准备 tmp/<时间戳>/ 目标根目录
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    tmp_root = PROJECT_ROOT / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    dest_root = make_unique_dir(tmp_root / ts)

    logger.info(f"目标目录：{dest_root}")

    # 5) 执行移动
    manifest = {
        "generated_at": datetime.now().isoformat(),
        "dest_root": str(dest_root),
        "items": []
    }

    for p in tqdm(existing, desc="Moving", leave=True, dynamic_ncols=True, mininterval=0.2):
        try:
            size_before = dir_size_bytes(p)
            dst = move_preserving_structure(p, dest_root, logger)
            manifest["items"].append({
                "source": str(p),
                "moved_to": str(dst),
                "size_bytes": size_before,
                "size_human": humanize_bytes(size_before)
            })
        except Exception as e:
            logger.error(f"移动失败：{p} → {dest_root}  ({e})")

    # 6) 写入清单
    manifest_path = dest_root / "_manifest.json"
    try:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        logger.info(f"已写入清单：{manifest_path}")
    except Exception as e:
        logger.warning(f"清单写入失败：{e}")

    logger.info("=== Clear All Results 结束 ===")
    print("移动完成。已将运行产物迁移至：", dest_root)
    print("清单文件：", manifest_path)
    print(f"详细日志：{LOG_PATH}")


if __name__ == "__main__":
    main()
