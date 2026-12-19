"""统一模型核心实现（对应《统一模型文档v1》第 2~7 节）。"""
from __future__ import annotations

import numpy as np


class Model:
    def __init__(self, eval_cfg: dict):
        self.kill_threshold = eval_cfg["kill_threshold"]      # 0.9
        self.time_limit_s = eval_cfg["time_limit_s"]          # 1.0
        # ---- D6：距离衰减的毁伤概率（默认关闭，关闭时行为与旧版逐位一致）
        rd = eval_cfg.get("range_decay") or {}
        self.range_decay_on = bool(rd.get("enabled", False))
        self.range_lambda = float(rd.get("lambda", 2.0))
        self.ref_range = float(rd.get("ref_range_m", 3000.0))
        # 【V2-P3-3】距离衰减口径：relative（旧，按目标内归一）/ absolute（绝对距离，物理正确）
        self.range_decay_mode = str(rd.get("mode", "relative"))
        # ---- D6b：硬射程（δ_ij 超过 hard_frac 的机**不可达**，p_ij = 0）
        self.hard_frac = float(rd.get("hard_frac", 0.0))
        # ---- 【批注 B4】资源不足时的优先顺序：value（Long 版）/ threat（旧口径）
        self.select_priority = str(eval_cfg.get("select_priority", "value"))
        # ---- 【批注 B3】我方分组 + 组对组对抗
        gp = eval_cfg.get("grouping") or {}
        self.grouping_on = bool(gp.get("enabled", False))
        self.grouping_mode = str(gp.get("mode", "even"))
        # ---- 【批注 B1】形式 C：距离代价项
        dc = eval_cfg.get("distance_cost") or {}
        self.distance_cost_on = bool(dc.get("enabled", False))
        self.distance_cost_c = float(dc.get("c", 0.0))
        # ---- 【批注 B1】形式 D：时间延迟（命中时刻 = 发射 + d/v）
        td = eval_cfg.get("time_delay") or {}
        self.time_delay_on = bool(td.get("enabled", False))
        self.time_delay_speed = float(td.get("speed_mps", 300.0))
        # ---- 【V2-P3】摧毁判定规则（老师决策 2026-11-22：先用蒙特卡洛抽样）
        #   expected      —— 期望值口径：P_j = 1 - Π(1-p_ij)，≥阈值即摧毁（v1 默认）
        #   monte_carlo   —— 每架次以 p_ij 独立抽样"是否击毁"，任一成功即摧毁
        self.kill_rule = str(eval_cfg.get("kill_rule", "expected"))
        # 【V2-P3-2】损伤累积口径的配置（kill_rule == "damage" 时使用）
        self.damage_cfg = dict(eval_cfg.get("damage") or {})
        self._qcache = {}

    # ---- D6：距离衰减 ----
    def pair_p(self, p, dist):
        """单架次对单目标的实际毁伤概率（**绝对距离**口径，保留兼容用）。

        ``p_ij = p_j · exp(-λ·d_ij/ref)``
        注意：本项目交战距离约 3000~5000 m，绝对口径下衰减极易把 p 压到接近 0，
        实际仿真请用 :meth:`pair_p_matrix`（相对口径）。
        """
        if not self.range_decay_on:
            return p
        return np.asarray(p) * np.exp(-self.range_lambda * np.asarray(dist) / self.ref_range)

    def pair_p_matrix(self, p_kill, dmat: np.ndarray) -> np.ndarray:
        """(我机 × 目标) 的实际毁伤概率矩阵。

        两种口径（``range_decay.mode``）：

        - ``relative``（旧，默认）：``p_ij = p_j·exp(-λ·δ_ij)``，
          ``δ=(d_ij-d_j^min)/(d_j^max-d_j^min)`` **按目标内归一**。
          问题：最近的机永远满值，绝对距离从不进入公式。
        - ``absolute``（【V2-P3-3】更贴合物理，**采用**）：
          ``p_ij = p_j·exp(-λ·d_ij/d0)``，直接按绝对距离衰减。
          含义：发射时离目标越远（飞行越久、制导误差越大），单架次成功概率越低。

        D6b：若 ``hard_frac > 0``，则相对距离 δ 超过 hard_frac 的机不可达（仅 relative 口径）。
        """
        p = np.asarray(p_kill, dtype=float)[None, :]
        if not self.range_decay_on:
            return np.broadcast_to(p, dmat.shape).astype(float).copy()
        if self.range_decay_mode == "absolute":
            # 【V2-P3-3】以 ref_range 为基准归一：d=d0 处 p_ij = p_j（p_j 定义为参考距离处的单发毁伤）
            #   形式 p_ij = p_j·exp(-λ·(d-d0)/d0)，并截断到 ≤ p_j
            d = np.asarray(dmat, dtype=float)
            out = p * np.exp(-self.range_lambda * (d - self.ref_range) / self.ref_range)
            return np.minimum(out, p)
        dmin = dmat.min(axis=0, keepdims=True)
        dmax = dmat.max(axis=0, keepdims=True)
        span = np.maximum(dmax - dmin, 1.0)          # 防止除零（所有机几乎等距时）
        delta = (dmat - dmin) / span
        out = p * np.exp(-self.range_lambda * delta)
        if self.hard_frac > 0:
            out = np.where(delta > self.hard_frac, 0.0, out)
        return out

    # ---- 毁伤与配额（文档 §2 §5） ----
    @staticmethod
    def damage(p: float, k: int) -> float:
        """累积毁伤概率 P(k) = 1 - (1-p)^k。"""
        return 1.0 - (1.0 - p) ** k

    def quota(self, p: float, threshold: float | None = None) -> int:
        """达到"歼灭概率 threshold"所需的最小架数。

        口径随 ``kill_rule`` 变化（2026-12-13 改为实例方法）：

        - ``expected`` / ``monte_carlo``：命中即判毁，按二项式解析解
          $m=\\lceil \\ln(1-\\theta)/\\ln(1-p)\\rceil$；
        - ``damage``：**损伤累积**，需要累计损伤 ≥ ``disable`` 才失能，
          $m$ 由蒙特卡洛数值求解（同一 $p$ 缓存，只算一次）。

        这一步是必须的：若不重标定，损伤模型下"打满 2 架"只对应约 50% 失能概率，
        会把两种判定口径的歼灭数差出一倍（实测 117 → 50）。
        """
        if threshold is None:
            threshold = self.kill_threshold
        if p >= 1.0:
            return 1
        if getattr(self, "kill_rule", "expected") == "damage":
            return self._quota_damage(float(p), float(threshold))
        return int(np.ceil(np.log(1 - threshold) / np.log(1 - p)))

    _QD_CACHE: dict = {}

    def _quota_damage(self, p: float, threshold: float) -> int:
        """损伤累积口径下的配额：最小 k 使 P(Σ 损伤 ≥ disable) ≥ threshold。

        注意：p 现在可能来自"有效概率 p_eff"，取值是连续实数；若按 6 位小数缓存，
        每个新 p 都要重跑 2 万次蒙特卡洛（实测 71 毫秒/次），整场仿真会慢几十倍。
        改为按 **2 位小数** 量化 + 模块级缓存后，每进程最多算约 100 个 p。
        """
        d = getattr(self, "damage_cfg", {}) or {}
        lo = float(d.get("lo", 0.2))
        hi = float(d.get("hi", 0.8))
        a = float(d.get("beta_a", 2.0))
        b = float(d.get("beta_b", 2.0))
        dis = float(d.get("disable", 0.7))

        pq = round(float(p), 2)
        key = (lo, hi, a, b, dis, pq, round(float(threshold), 6))
        if key in self._QD_CACHE:
            return self._QD_CACHE[key]

        rng = np.random.default_rng(20261213)
        n = 20000
        best = 1
        for k in range(1, 13):
            hits = rng.random((n, k)) < pq
            inc = lo + (hi - lo) * rng.beta(a, b, size=(n, k))
            total = (inc * hits).sum(axis=1)
            if float((total >= dis).mean()) >= threshold:
                best = k
                break
            best = k + 1
        self._QD_CACHE[key] = best
        return best

    # ---- 目标函数（文档 §4，= 指标 a） ----
    def objective(self, X: np.ndarray, values: np.ndarray, p_kill: np.ndarray) -> float:
        """X: (m_pool × n_enemy) 0-1 矩阵；返回打击总收益 Σ v_j·P_j。"""
        counts = X.sum(axis=0)                                # 每目标分配架数
        P = 1.0 - (1.0 - p_kill) ** counts
        return float(np.dot(values, P))

    # ---- 约束检查（文档 §5 C1~C5），返回违规信息列表 ----
    def check(self, X: np.ndarray, state, quotas: np.ndarray,
              group_of_enemy: dict, group_of_friendly: dict) -> list:
        errs = []
        row_sums = X.sum(axis=1)
        if (row_sums > 1).any():
            errs.append(f"C1 单架单目标: {int((row_sums > 1).sum())} 架被重复分配")
        col_sums = X.sum(axis=0)
        for j, c in enumerate(col_sums):
            if 0 < c < quotas[j]:
                errs.append(f"C2 配额下限: 目标 {state.enemy_ids[j]} 分配 {int(c)} < {int(quotas[j])} 架")
        for i, fid in enumerate(state.pool_ids):
            gk = group_of_friendly.get(fid)
            for j, eid in enumerate(state.enemy_ids):
                if X[i, j] and gk is not None and group_of_enemy.get(eid) != gk:
                    errs.append(f"C3 群对群: 编组 {gk} 的 {fid} 分配到了群外目标 {eid}")
                    break
        frozen = set(state.frozen_ids)
        for i, fid in enumerate(state.pool_ids):
            if fid in frozen and row_sums[i] > 0:
                errs.append(f"C5 冻结机被分配: {fid}")
        return errs

    # ---- 可行性恢复（文档 §6）：资源不足时放弃低优先级群 ----
    def select_groups(self, groups: list, demand: dict, pool_size: int,
                      values: dict | None = None) -> list:
        """groups: list[Group]（threat 已填）；demand: {group_id: 配额需求}；
        values: {group_id: 群价值}（可选）。

        【批注 B4】优先顺序按 `config/eval.yaml → select_priority` 决定：
        - ``value``（默认，按 `方案04-Long-修改.docx`"优先分配给高价值敌方机组"）
        - ``threat``（旧口径，按熵权 TOPSIS 威胁度）

        返回被保留的群，按优先级从高到低。
        注意：**高价值 ≠ 高威胁**——威胁度还含速度与距离，两者排序可能不同。
        """
        def _val(g):
            return float(values.get(g.id, 0.0)) if values else 0.0

        if self.select_priority == "threat":
            key = lambda g: (-float(g.threat), -_val(g))
        else:
            key = lambda g: (-_val(g), -float(g.threat))

        kept, used = [], 0
        for g in sorted(groups, key=key):
            d = demand.get(g.id, 0)
            if used + d > pool_size:
                continue                      # 跳过该群，继续看优先级更低但更小的群
            kept.append(g)
            used += d
        return kept

    # ---- 惩罚函数（文档 §7，系数待定） ----
    @staticmethod
    def time_penalty(elapsed_s: float, limit_s: float) -> float:
        return max(0.0, elapsed_s - limit_s)
