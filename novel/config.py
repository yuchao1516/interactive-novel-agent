"""Shared runtime configuration for the app and benchmark."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .state import ROOT


@dataclass(frozen=True)
class Config:
    temperature: float
    top_p: float
    max_tokens: int
    enable_thinking: bool
    min_request_interval: float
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
            or config.max_tokens <= 0 or config.min_request_interval < 0
            or not math.isfinite(config.timeout) or not math.isfinite(config.min_request_interval)
            or not 0 <= config.temperature <= 2 or not math.isfinite(config.temperature)
            or not 0 < config.top_p <= 1 or not math.isfinite(config.top_p)):
        raise ValueError("模型配置有误，检查重试次数、超时、温度、top_p 和 Token 上限。")
    return config
