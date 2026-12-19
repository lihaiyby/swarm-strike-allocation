"""exp18 · 参数敏感性实验：距离衰减 λ 与拦截半径 d_x。

一次跑多组配置（lambda × kill_radius），使用快速算法（不含两个遗传算法——太慢）。

用法::

    python experiments/exp18_sens.py --scenes 30
"""
from __future__ import annotations

import argparse
import copy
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

OUT = ROOT / "results" / "sens"

FAST = ["greedy", "random_feasible", "myopic_opt", "ssdr_cbba", "tr_cbba",
        "cbba_ye", "pc_isa", "gs_shapley", "dbscan_coalition", "hedonic"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=30)
    ap.add_argument("--tiers", nargs="+", default=["easy", "r40", "r60"])
    ap.add_argument("--rules", nargs="+", default=["monte_carlo", "damage"])
    ap.add_argument("--algos", nargs="+", default=FAST)
    ap.add_argument("--combos", default="",
                    help="lambda,dx 组合，例如 '0.45,50;0.9,50;1.5,50;0.9,100;0.9,150'")
    args = ap.parse_args()

    combos = [(0.45, 50.0), (0.9, 50.0), (1.5, 50.0), (0.9, 100.0), (0.9, 150.0)]
    if args.combos:
        combos = []
        for tok in args.combos.split(";"):
            lam, dx = tok.split(",")
            combos.append((float(lam), float(dx)))

    scfg0 = load("scenario")
    ecfg0 = load("eval")
    etcfg = load("enemy_types")
    fcfg = load("friendly")
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for lam, dx in combos:
        scfg = copy.deepcopy(scfg0)
        scfg.setdefault("intercept", {})["kill_radius_m"] = float(dx)
        ecfg = copy.deepcopy(ecfg0)
        ecfg.setdefault("range_decay", {})["lambda"] = float(lam)
        tag = f"lam{lam:g}_dx{dx:g}"
        for tier in args.tiers:
            with open(ROOT / "data" / scene_file(tier, scfg), "rb") as f:
                scenes = pickle.load(f)[: args.scenes]
            for rule in args.rules:
                model = Model({**ecfg, "kill_rule": rule})
                for name in args.algos:
                    algo = get(name)
                    for s in scenes:
                        r = simulate_timed(s, algo, model, scfg, etcfg, fcfg)
                        rows.append(dict(
                            lam=lam, dx=dx, tier=tier, rule=rule, algo=name,
                            seed=s.seed, n_enemy=r.n_enemy,
                            destroyed=r.n_destroyed, leaked=r.n_leaked,
                            unresolved=r.n_unresolved, used=r.n_used,
                            a_kill=r.a_kill, b=r.b_threat, r_base=r.r_base,
                            d_base=r.d_base, n_decisions=r.n_decisions,
                            t_mean_ms=r.time_mean * 1000.0,
                        ))
                    print(f"[{tag}] {tier}/{rule}/{name} done", flush=True)
                    pd.DataFrame(rows).to_csv(OUT / "sens_raw.part.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sens_raw.csv", index=False)

    for (lam, dx), sub in df.groupby(["lam", "dx"]):
        print("\n" + "=" * 90)
        print(f"λ={lam:g}  d_x={dx:g} m")
        for (tier, rule), ss in sub.groupby(["tier", "rule"]):
            g = ss.groupby("algo").agg(r_base=("r_base", "mean"),
                                       a_kill=("a_kill", "mean")).round(4)
            top = g.sort_values("r_base", ascending=False).head(4)
            print(f"  {tier:5s}/{rule:12s} 前4: " +
                  ", ".join(f"{k} {v:.3f}" for k, v in top.r_base.items()))
    print(f"\n产出 -> {OUT/'sens_raw.csv'}")


if __name__ == "__main__":
    main()
