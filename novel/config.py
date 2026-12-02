"""Shared runtime configuration for the app and benchmark."""

import json
from dataclasses import dataclass
from pathlib import Path

from .state import ROOT


@dataclass(frozen=True)
class Config:
    temperature: float
    max_tokens: int
    timeout: float
    network_retries: int
    repair_retries: int
    recent: int
    top_k: int
    half_life: float
    weights: list[float]
    embedding_model: str
    embedding_revision: str


def load_config(path: Path = ROOT / "config.json") -> Config:
    config = Config(**json.loads(path.read_text(encoding="utf-8")))
    if (len(config.weights) != 3 or min(config.weights) < 0 or sum(config.weights) <= 0
            or config.half_life <= 0 or min(config.recent, config.top_k) < 1):
        raise ValueError("检索配置有误，检查权重、时间半衰期、窗口大小和 top_k。")
    if (min(config.network_retries, config.repair_retries) < 0 or config.timeout <= 0
            or config.max_tokens <= 0 or not 0 <= config.temperature <= 2):
        raise ValueError("模型配置有误，检查重试次数、超时、温度和 Token 上限。")
    return config
