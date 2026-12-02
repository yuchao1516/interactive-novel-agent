"""Visibility filtering, bounded context assembly and memory ranking."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock

from .state import ROOT


@dataclass(frozen=True)
class Memory:
    id: str
    turn: int
    content: str
    kind: str
    importance: float
    viewers: tuple[str, ...] | list[str] = ()
    source: str = ""

    def visible_to(self, character: str) -> bool:
        return not self.viewers or character in self.viewers


@dataclass(frozen=True)
class Hit:
    memory: Memory
    score: float
    relevance: float
    recency: float


class Vectorizer:
    def __init__(self, model: str | None = None, revision: str | None = None):
        self.encoder = None
        self.lock = Lock()
        self.label = "char-ngram"
        if model:
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer(model, revision=revision, device="cpu",
                                               cache_folder=str(ROOT / "runtime" / "hf-cache" / "hub"))
            self.label = f"{model}@{revision}"

    @lru_cache(maxsize=4096)
    def encode(self, text: str) -> Counter | tuple:
        if self.encoder is not None:
            with self.lock:
                vector = self.encoder.encode(text, normalize_embeddings=True)
            return tuple(vector.tolist())
        parts = re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.lower())
        counts: Counter = Counter()
        for part in parts:
            counts.update(part)
            counts.update(part[i:i + 2] for i in range(len(part) - 1))
        return counts

    def relevance(self, query: str, passage: str) -> float:
        a = self.encode(query)
        b = self.encode(passage)
        if isinstance(a, Counter):
            norm = math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
            return sum(count * b.get(term, 0) for term, count in a.items()) / norm if norm else 0.0
        return max(0.0, min(1.0, sum(x * y for x, y in zip(a, b))))


def retrieve(
    memories: list[Memory], viewer: str, query: str, now: int, strategy: str,
    vectorizer: Vectorizer, top_k: int, recent: int, half_life: float, weights: list[float],
    isolate: bool = True,
) -> list[Hit]:
    """Filter first so inaccessible records cannot affect scores or ranking."""
    if strategy == "none":
        return []
    visible = [m for m in memories if not isolate or m.visible_to(viewer)]
    recent_memories = [m for m in visible if m.kind == "turn"][-recent:] if recent else []
    if strategy == "window":
        return [Hit(m, 1.0, 0.0, 2 ** (-max(0, now - m.turn) / half_life)) for m in reversed(recent_memories)]
    ranked = []
    query_terms = set(re.findall(r"[\u3400-\u9fff]|[a-z0-9]+", query.lower())) if strategy == "keyword" else set()
    for memory in visible:
        if memory.kind == "turn":
            continue
        if strategy == "keyword":
            passage_terms = set(re.findall(r"[\u3400-\u9fff]|[a-z0-9]+", memory.content.lower()))
            relevance = len(query_terms & passage_terms) / len(query_terms) if query_terms else 0.0
        else:
            relevance = vectorizer.relevance(query, memory.content)
        recency = 2 ** (-max(0, now - memory.turn) / half_life)
        score = relevance
        if strategy == "weighted":
            score = sum(w * v for w, v in zip(weights, (relevance, recency, memory.importance))) / sum(weights)
        ranked.append(Hit(memory, score, relevance, recency))
    ranked.sort(key=lambda hit: (-hit.score, -hit.memory.turn, hit.memory.id))
    return ranked[:top_k]


def build_summary(memories: list[Memory], viewer: str, now: int, excluded: set[str]) -> list[Memory]:
    """Extract up to three older sourced facts without merging visibility scopes."""
    eligible = [
        m for m in memories if m.kind == "event" and m.turn < now - 12
        and m.importance >= 0.8 and m.visible_to(viewer) and m.id not in excluded
    ]
    strongest = sorted(eligible, key=lambda m: [-m.importance, -m.turn, m.id])[:3]
    return sorted(strongest, key=lambda m: m.turn)
