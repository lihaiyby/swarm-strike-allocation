"""单波次敌机生成：高斯团 + 散点（肉眼不可分、密度可分）。"""
from __future__ import annotations

import numpy as np

from .scene import EnemyUnit, Wave


def sample_hemisphere(rng: np.random.Generator, R: float, n: int = 1) -> np.ndarray:
    """上半球面均匀采样，返回 (n,3)，|pos| = R。"""
    v = rng.normal(size=(n, 3))
    v[:, 2] = np.abs(v[:, 2])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * R


def _pick_centers(rng, R, k, sigma, min_sep_sigma, radius_jitter_frac=0.0):
    """在外球面选 k 个团心，两两弦距 ≥ min_sep_sigma * σ（拒绝采样）。

    【V2-P6-2】``radius_jitter_frac > 0`` 时，团心半径按 ±frac 比例抖动，
    使"同一波所有群都在同一半径"这一不真实假设被打破。
    """
    min_chord = min_sep_sigma * sigma
    centers, tries = [], 0
    while len(centers) < k and tries < 20000:
        c = sample_hemisphere(rng, R, 1)[0]
        if radius_jitter_frac > 0:
            scale = 1.0 + rng.uniform(-radius_jitter_frac, radius_jitter_frac)
            c = c * scale
        if all(np.linalg.norm(c - o) >= min_chord for o in centers):
            centers.append(c)
        tries += 1
    if len(centers) < k:
        raise RuntimeError(f"团心拒绝采样失败：{len(centers)}/{k}，请减小 min_center_sep_sigma")
    return centers


def _pick_heading(rng, heading_cfg):
    """【V2-P6-2】抽一个**命中角** (θ_impact, φ)。

    为什么用"命中角"而不是"初始偏置角"：
    若直接给定初始偏置 θ，直线飞行的横偏量为 r₀·sinθ，当 r₀·sinθ > R_d 时
    **这条直线根本不与防线相交**（R=3000、θ=65° 时横偏 2719 m > 700 m），
    敌机会擦肩而过、永远进不了防线。

    改为给定**命中时刻的夹角** θ_impact（速度与半径的夹角），由几何关系：

        横偏量  b = R_d · sin(θ_impact)
        初始偏角 θ₀ = arcsin(b / r₀)

    这样直线飞行**必然**在距离 R_d 处以 θ_impact 命中防线，不存在"飞不进来"的情形。
    """
    if not heading_cfg or not heading_cfg.get("modes"):
        return 0.0, 0.0
    modes = heading_cfg["modes"]
    names = list(modes)
    probs = np.array([float(modes[n].get("p", 0.0)) for n in names], dtype=float)
    if probs.sum() <= 0:
        return 0.0, 0.0
    probs = probs / probs.sum()
    m = modes[names[int(rng.choice(len(names), p=probs))]]
    lo, hi = m.get("impact_deg", m.get("angle_deg", [0, 0]))
    theta = np.deg2rad(float(rng.uniform(lo, hi)))
    cap = np.deg2rad(float(heading_cfg.get("max_angle_deg", 65.0)))
    theta = min(theta, cap)
    phi = rng.uniform(0.0, 2.0 * np.pi) if theta > 1e-9 else 0.0
    return float(theta), float(phi)


def _velocity_from_heading(pos, speed, theta_impact, phi, defense_radius):
    """由**命中角**生成速度矢量：直线飞行，在 R_d 处以 θ_impact 命中防线。

    见 ``_pick_heading`` 的几何推导：``b = R_d·sinθ``，``θ₀ = arcsin(b/r₀)``。
    """
    r0 = float(np.linalg.norm(pos))
    r_hat = pos / (r0 + 1e-12)
    if theta_impact < 1e-9 or r0 <= defense_radius * 1.000001:
        return -speed * r_hat

    b = defense_radius * np.sin(theta_impact)          # 横偏量（脱靶距离）
    sin0 = min(b / r0, 1.0)                            # 初始偏角正弦
    theta0 = np.arcsin(sin0)

    tmp = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(tmp, r_hat))) > 0.9:
        tmp = np.array([1.0, 0.0, 0.0])
    u = np.cross(r_hat, tmp)
    u = u / (np.linalg.norm(u) + 1e-12)
    v = np.cross(r_hat, u)
    side = np.cos(phi) * u + np.sin(phi) * v
    d = -np.cos(theta0) * r_hat + np.sin(theta0) * side
    d = d / (np.linalg.norm(d) + 1e-12)
    return speed * d


def _heading_velocity(rng, pos, speed, heading_cfg, defense_radius):
    """单机独立抽航向（噪点用；编队请用 ``_pick_heading`` + ``_velocity_from_heading``）。"""
    theta, phi = _pick_heading(rng, heading_cfg)
    return _velocity_from_heading(pos, speed, theta, phi, defense_radius)


def _assign_by_roles(rng, sizes, role_names, role_mix, type_cfgs, n_noise):
    """【V2-P6-2】按"群角色"整群赋型（替代逐机随机抽）。

    ``role_names`` 是该波各团**角色名**列表（长度 = 团数）；
    ``role_mix`` 是 `group_roles` 字典（角色名 → {机型: 配比}）。
    噪点仍按全局比例随机抽（它们不属于任何群）。
    """
    by_name = {t["name"]: t for t in type_cfgs}
    ratios = np.array([t["ratio"] for t in type_cfgs], dtype=float)
    ratios = ratios / ratios.sum()
    out = []
    for ci, s in enumerate(sizes):
        role = role_names[ci % len(role_names)] if role_names else None
        mix = (role_mix or {}).get(role)
        if not mix:
            out.extend(_assign_types(rng, s, type_cfgs))
            continue
        names = list(mix)
        probs = np.array([float(mix[n]) for n in names], dtype=float)
        probs = probs / probs.sum()
        idx = rng.choice(len(names), size=s, p=probs)
        out.extend([by_name[names[i]] for i in idx])
    if n_noise > 0:
        idx = rng.choice(len(type_cfgs), size=n_noise, p=ratios)
        out.extend([type_cfgs[i] for i in idx])
    return out


def _group_sizes(rng, n_cluster: int, k: int, jitter: float) -> list:
    """每群数量 = n_cluster/k ± jitter 随机扰动，修正使总和 = n_cluster。

    修正时**逐个**加减最大群（且不小于 1），避免把差额一次性压到某一群上导致它变成 0
    （jitter 调到 0.35 后曾出现 `[9, 10, 0, 8, 11, 11]`）。
    """
    base = n_cluster / k
    sizes = [max(1, int(round(base * rng.uniform(1 - jitter, 1 + jitter))))
             for _ in range(k)]
    diff = n_cluster - sum(sizes)
    guard = 0
    while diff != 0 and guard < 10000:
        guard += 1
        if diff > 0:
            sizes[int(np.argmax(sizes))] += 1
            diff -= 1
        else:
            cand = [i for i, s in enumerate(sizes) if s > 1]
            if not cand:
                break
            sizes[max(cand, key=lambda t: sizes[t])] -= 1
            diff += 1
    assert all(s >= 1 for s in sizes), f"群数量非法: {sizes}"
    assert sum(sizes) == n_cluster, f"群数量总和不对: {sum(sizes)} != {n_cluster}"
    return sizes


def _assign_types(rng, n: int, type_cfgs: list) -> list:
    """按类型占比抽样，返回长度 n 的类型配置列表。"""
    ratios = np.array([t["ratio"] for t in type_cfgs])
    ratios = ratios / ratios.sum()
    idx = rng.choice(len(type_cfgs), size=n, p=ratios)
    return [type_cfgs[i] for i in idx]


def gen_wave(rng: np.random.Generator, t: float, n_wave: int, R: float,
             scfg: dict, type_cfgs: list, id_start: int,
             wave_idx: int = 0) -> tuple[Wave, int]:
    """生成一个波次。返回 (Wave, 下一个可用 id)。

    ``wave_idx`` 用于取 ``waves.role_plan[wave_idx]``（V2-P6-2，按群角色赋型）。
    """
    cl = scfg["cluster"]
    sigma = rng.uniform(*cl["sigma_m"])
    # 二项随机取噪点：期望 = n_wave×noise_ratio，避免 round() 导致噪点数恒定
    n_noise = int(rng.binomial(n_wave, cl["noise_ratio"]))
    n_cluster = n_wave - n_noise
    k = scfg["waves"]["groups_per_wave"]

    centers = _pick_centers(rng, R, k, sigma, cl["min_center_sep_sigma"],
                            float(cl.get("radius_jitter_frac", 0.0) or 0.0))
    sizes = _group_sizes(rng, n_cluster, k, cl["size_jitter"])

    # 位置：团内 3D 高斯偏移后重投影到 **该团心所在半径**
    positions, clusters = [], []
    for ci, (c, s) in enumerate(zip(centers, sizes)):
        pts = c + rng.normal(0, sigma, size=(s, 3))
        pts[:, 2] = np.abs(pts[:, 2])          # 保持上半球
        pts *= np.linalg.norm(c) / np.linalg.norm(pts, axis=1, keepdims=True)
        positions.append(pts)
        clusters.extend([ci] * s)
    if n_noise > 0:
        positions.append(sample_hemisphere(rng, R, n_noise))
        clusters.extend([-1] * n_noise)
    positions = np.vstack(positions)

    # 类型：优先按"群角色"整群赋型（V2-P6-2），否则退回逐机随机抽
    role_plan = (scfg.get("waves") or {}).get("role_plan") or []
    roles = role_plan[wave_idx] if wave_idx < len(role_plan) else None
    if roles and scfg.get("group_roles"):
        types = _assign_by_roles(rng, sizes, roles, scfg["group_roles"],
                                 type_cfgs, n_noise)
    else:
        types = _assign_types(rng, n_wave, type_cfgs)

    heading_cfg = scfg.get("heading")
    R_d = float(scfg["battlefield"]["defense_radius_m"])
    # 【V2-P6-2】航向按"团"抽（编队同向飞行），噪点各自独立抽
    group_heading = [_pick_heading(rng, heading_cfg) for _ in range(k)]
    units = []
    for i in range(n_wave):
        tc = types[i]
        speed = rng.uniform(*tc["speed_mps"]) if tc["speed_mps"][0] < tc["speed_mps"][1] \
            else float(tc["speed_mps"][0])
        pos = positions[i]
        ci = clusters[i]
        if ci >= 0:
            theta, phi = group_heading[ci]
            vel = _velocity_from_heading(pos, speed, theta, phi, R_d)
        else:
            vel = _heading_velocity(rng, pos, speed, heading_cfg, R_d)
        units.append(EnemyUnit(
            id=id_start + i, pos=pos, vel=vel, speed=speed,
            type_name=tc["name"], value=tc["value"], maneuver=tc["maneuver"],
            p_kill=tc["p_kill"], is_noise=(clusters[i] == -1), cluster=clusters[i],
            base_threat=float(tc.get("base_threat", 1.0)),
        ))
    return Wave(t=t, units=units), id_start + n_wave
