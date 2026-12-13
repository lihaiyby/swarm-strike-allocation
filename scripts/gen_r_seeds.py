"""生成"R 连续化"的种子清单（V2-P4）。

老师建议（2026-11-17 第 2 条）：战场半径 R 不应只有 3000/4000/5000 三档，
而应连续变化（每 10 m 一个）。全量 201 档 × 50 种子 = 10050 个场景，
生成与仿真成本过高，因此**先生成种子清单**，再按需/分层生成场景。

用法::

    python scripts/gen_r_seeds.py                     # 默认：每 10 m，每档 5 个种子
    python scripts/gen_r_seeds.py --step 50 --per-r 10
    python scripts/gen_r_seeds.py --full              # 每 10 m × 50 个种子

输出：``data/r_grid.csv``（列：r_m, seed, idx, tier）

约定
----
- ``idx`` 取 ``(r_m - r_min) // step``，用于让 ``gen_scene`` 的档位轮换保持一致；
- ``tier`` 留空，表示"由调用方指定兵力档"（通常与现有 5 档交叉使用）。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_alloc.config import ROOT, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=10, help="R 的步长（米）")
    ap.add_argument("--per-r", type=int, default=5, help="每个 R 取几个种子")
    ap.add_argument("--full", action="store_true", help="每个 R 用全部 50 个种子")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    scfg = load("scenario")
    r_lo, r_hi = 3000, 5000
    pool = list(scfg.get("seeds") or [])
    if not pool:
        raise SystemExit("scenario.yaml 没有 seeds 列表")

    per_r = len(pool) if args.full else max(1, args.per_r)
    rows = []
    for i, r in enumerate(range(r_lo, r_hi + 1, args.step)):
        # 分层抽样：按档位序号轮转种子，保证不同 R 用的是不同种子的组合
        seeds = [pool[(i * per_r + k) % len(pool)] for k in range(per_r)]
        for s in seeds:
            rows.append(dict(r_m=r, seed=int(s), idx=i, tier=""))

    out = Path(args.out) if args.out else (ROOT / "data" / "r_grid.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["r_m", "seed", "idx", "tier"])
        w.writeheader()
        w.writerows(rows)

    n_r = len({x["r_m"] for x in rows})
    print(f"R 档数 {n_r}（{r_lo}~{r_hi} 步长 {args.step}）× 每档 {per_r} 种子 = {len(rows)} 个场景")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
