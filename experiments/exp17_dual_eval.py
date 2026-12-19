"""exp17 · 双判定 × 双评价体系 × 多兵力档 的对照实验（V2-P3-2 / V2-P6-3）。

设计
----
同时产出**两套评价体系**的指标：

- 体系 A（原）：a_kill / b_threat / d_cost / 单次耗时
- 体系 B（新）：r_base（基地威胁压制率）/ d_base（压制效率）

判定口径由 ``--rules`` 切换：

- ``monte_carlo``：任一架次成功即判毁（原口径）
- ``damage``：损伤累积，``D ≥ disable`` 才失能

用法::

    python experiments/exp17_dual_eval.py --scenes 30 \\
        --tiers easy r40 r60 --rules monte_carlo damage
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import swarm_alloc.algorithms  # noqa: F401,E402
from swarm_alloc.algorithms.base import available, get  # noqa: E402
from swarm_alloc.config import ROOT, load  # noqa: E402
from swarm_alloc.model import Model  # noqa: E402
from swarm_alloc.scenario.generator import scene_file  # noqa: E402
from swarm_alloc.simulation.des import simulate_timed  # noqa: E402

OUT = ROOT / "results" / "dual"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=30)
    ap.add_argument("--tiers", nargs="+", default=["easy", "r40", "r60"])
    ap.add_argument("--rules", nargs="+", default=["monte_carlo", "damage"])
    ap.add_argument("--algos", nargs="+", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    scfg = load("scenario")
    base_ecfg = load("eval")
    etcfg = load("enemy_types")
    fcfg = load("friendly")
    algos = args.algos or available()
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""

    rows = []
    for tier in args.tiers:
        with open(ROOT / "data" / scene_file(tier, scfg), "rb") as f:
            scenes = pickle.load(f)[: args.scenes]
        for rule in args.rules:
            model = Model({**base_ecfg, "kill_rule": rule})
            quotas = [model.quota(p) for p in (0.4, 0.7, 0.9)]
            print(f"[{tier}/{rule}] {len(scenes)} 场景，配额 {quotas}", flush=True)
            for name in algos:
                algo = get(name)
                for s in scenes:
                    r = simulate_timed(s, algo, model, scfg, etcfg, fcfg)
                    rows.append(dict(
                        tier=tier, rule=rule, algo=name, seed=s.seed,
                        ratio=scfg["tiers"][tier], n_friendly=len(s.friendly),
                        n_enemy=r.n_enemy,
                        destroyed=r.n_destroyed, leaked=r.n_leaked,
                        unresolved=r.n_unresolved,
                        used=r.n_used, void=r.n_strike_void,
                        a_kill=r.a_kill, a_gain=r.a_gain, b=r.b_threat,
                        d_cost=r.d_cost,
                        base_initial=r.base_initial, base_kill=r.base_kill,
                        r_base=r.r_base, d_base=r.d_base,
                        n_decisions=r.n_decisions,
                        t_mean_ms=r.time_mean * 1000.0, t_max_ms=r.time_max * 1000.0,
                    ))
                print(f"  [{tier}/{rule}] {name} done", flush=True)
                # 增量落盘：每完成一个算法就写一次，避免中途停止丢结果
                pd.DataFrame(rows).to_csv(OUT / f"dual_raw{suffix}.part.csv", index=False)

    df = pd.DataFrame(rows)
    raw = OUT / f"dual_raw{suffix}.csv"
    df.to_csv(raw, index=False)

    g = (df.groupby(["tier", "rule", "algo"])
           .agg(n=("seed", "count"), a_kill=("a_kill", "mean"), b=("b", "mean"),
                d_cost=("d_cost", "mean"), r_base=("r_base", "mean"),
                d_base=("d_base", "mean"), destroyed=("destroyed", "mean"),
                leaked=("leaked", "mean"), used=("used", "mean"),
                void=("void", "mean"), t_mean_ms=("t_mean_ms", "mean"),
                t_max_ms=("t_max_ms", "max"))
           .round(3))
    g.to_csv(OUT / f"dual_summary{suffix}.csv")

    for tier in args.tiers:
        for rule in args.rules:
            sub = g.loc[(tier, rule)]
            if sub.empty:
                continue
            print("\n" + "=" * 96)
            print(f"【{tier} / {rule}】 按体系B压制率排序")
            print(sub.sort_values("r_base", ascending=False)
                     [["r_base", "d_base", "a_kill", "b", "used", "leaked",
                       "void", "t_mean_ms"]].to_string())
    print(f"\n产出 -> {raw}")


if __name__ == "__main__":
    main()
