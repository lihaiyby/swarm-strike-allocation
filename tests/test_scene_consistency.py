"""场景 v3 的参数一致性测试（防止配置改了但场景生成器没跟上）。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_alloc.config import ROOT, load  # noqa: E402
from swarm_alloc.scenario.generator import scene_file  # noqa: E402


def _load_scenes():
    import pickle
    scfg = load("scenario")
    with open(ROOT / "data" / scene_file("easy", scfg), "rb") as f:
        return pickle.load(f)[:3]


def test_base_threat_from_type_cfg():
    """每架敌机的 base_threat 必须等于机型表里的值（不能是默认 1.0）。"""
    et = load("enemy_types")
    by_name = {t["name"]: float(t.get("base_threat", 1.0)) for t in et["types"]}
    for s in _load_scenes():
        for w in s.waves:
            for u in w.units:
                assert "base_threat" in u.__dict__, "场景未写入 base_threat"
                assert abs(u.base_threat - by_name[u.type_name]) < 1e-9


def test_speed_within_type_band():
    et = {t["name"]: t["speed_mps"] for t in load("enemy_types")["types"]}
    for s in _load_scenes():
        for w in s.waves:
            for u in w.units:
                lo, hi = et[u.type_name]
                assert lo - 1e-6 <= u.speed <= hi + 1e-6


def test_reference_speed_key_exists():
    bf = load("scenario")["battlefield"]
    assert "reference_speed_mps" in bf
