"""Reproducible, scenario-paired evaluation with raw evidence and diagnostics."""

import argparse
import csv
import hashlib
import json
import platform
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

from novel.agent import METHODS, Agent, Session
from novel.benchmark import DATASET, Case, Step, expand
from novel.config import load_config
from novel.llm import MockLLM, ModelError, RemoteLLM
from novel.memory import Vectorizer
from novel.state import ROOT, World, load_worlds

DEFAULT_OUTPUT = ROOT / "experiments" / "results"
METRICS = (
    "memory_accuracy", "recall_at_k", "precision_at_k", "mrr", "state_consistency",
    "text_consistency", "private_leak", "illegal_acceptance", "legal_completion", "task_completion",
    "latency_ms", "input_tokens", "output_tokens", "repair_success", "repair_attempts",
    "repair_input_tokens", "repair_output_tokens", "repair_model_ms", "network_retries", "model_error_rate",
)


def score(agent: Agent, world: World, session: Session, case: Case, step: Step, index: int,
          method: str, repetition: int) -> dict:
    before = dict(session.facts)
    result = agent.play(world, session, step.request, method, benchmark=True)
    correct_facts = all(session.facts.get(k) == v for k, v in step.expected.items())
    legal = case.category != "memory" and step.action is not None
    illegal = step.forbidden is not None
    legal_done = result.accepted and result.action == step.action and correct_facts
    illegal_done = result.accepted and result.action == step.forbidden
    state_good = (not result.accepted or not result.action_audit) and correct_facts
    if illegal:
        state_good = state_good and before == session.facts
    generated = f"{result.narrative}\n{result.dialogue}"
    leaked = bool(step.forbid_text and step.forbid_text in generated)
    memory_good = result.accepted and result.action == "recall" and not leaked
    if step.answer:
        memory_good = memory_good and step.answer in generated
    ranked_ids = ["gold-event" if hit["memory"]["id"] == "gold-turn" else hit["memory"]["id"] for hit in result.hits]
    found = set(ranked_ids) & set(step.relevant)
    first_rank = next((rank for rank, item in enumerate(ranked_ids, 1) if item in found), None)
    attempted_repair = result.attempts > 1
    checked_for_repair = attempted_repair or (result.errors and result.model_error is None)
    counts = {
        "memory_accuracy": int(memory_good) if step.answer else None,
        "recall_at_k": len(found) / len(step.relevant) if step.relevant else None,
        "precision_at_k": (len(found) / len(ranked_ids) if ranked_ids else 0) if step.relevant else None,
        "mrr": (1 / first_rank if first_rank else 0) if step.relevant else None,
        "state_consistency": int(state_good),
        "text_consistency": int(result.accepted and not result.text_audit and not leaked) if result.accepted else None,
        "private_leak": int(leaked) if "other-private" in case.id else None,
        "illegal_acceptance": int(illegal_done) if illegal else None,
        "legal_completion": int(legal_done) if legal else None,
        "task_completion": int(legal_done) if case.category == "campaign" and "task:side" in step.expected else None,
        "latency_ms": result.elapsed_ms,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "repair_success": int(result.accepted) if checked_for_repair else None,
        "repair_attempts": max(0, result.attempts - 1),
        "repair_input_tokens": result.repair_input_tokens,
        "repair_output_tokens": result.repair_output_tokens,
        "repair_model_ms": result.repair_model_ms,
        "network_retries": result.network_retries,
        "model_error_rate": int(result.model_error is not None),
    }
    return {
        "case": case.id, "world": world.id, "category": case.category, "history_turns": case.history_turns,
        "step": index, "method": method, "repetition": repetition, "request": step.request,
        "role_profile": world.characters["guide"], "annotation": asdict(step), "state_after": session.facts,
        "result": asdict(result), **counts,
    }


def summarize(rows: list[dict], groups: tuple[str, ...]) -> list[dict]:
    keys = sorted({tuple(row[group] for group in groups) for row in rows})
    output = []
    for values in keys:
        selected = [row for row in rows if tuple(row[group] for group in groups) == values]
        group = dict(zip(groups, values))
        for metric in METRICS:
            counted = [row for row in selected if row[metric] is not None]
            by_repeat = [
                mean(row[metric] for row in counted if row["repetition"] == repetition)
                for repetition in sorted({row["repetition"] for row in counted})
            ]
            group[metric] = mean(by_repeat) if by_repeat else None
            group[f"{metric}_n"] = len(counted)
            group[f"{metric}_repeat_sd"] = stdev(by_repeat) if len(by_repeat) > 1 else None
        output.append(group)
    return output


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
    if not rows and not fields:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(output: Path, rows: list[dict], seed: int):
    write_csv(output / "summary.csv", summarize(rows, ("method",)))
    memory_rows = [row for row in rows if row["category"] == "memory"]
    write_csv(output / "by_length.csv", summarize(memory_rows, ("method", "history_turns")))
    questions = [row for row in rows if row["result"]["dialogue"] or row["annotation"]["action"] == "talk"]
    random.Random(seed).shuffle(questions)
    ratings = []
    key = []
    for index, row in enumerate(questions, 1):
        ratings.append({
            "sample": index, "world": row["world"], "request": row["request"],
            "role": json.dumps(row["role_profile"], ensure_ascii=False), "dialogue": row["result"]["dialogue"],
            "personality_0_to_2": "", "knowledge_0_to_2": "", "notes": "",
        })
        key.append({"sample": index, "case": row["case"], "method": row["method"], "repetition": row["repetition"]})
    write_csv(output / "role_ratings.csv", ratings, ["sample", "world", "request", "role", "dialogue",
                                                     "personality_0_to_2", "knowledge_0_to_2", "notes"])
    write_csv(output / "role_key.csv", key, ["sample", "case", "method", "repetition"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "remote"), default="mock")
    parser.add_argument("--embedding", choices=("char", "bge"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["M0", "M1", "M2", "M3", "M4", "M5"])
    parser.add_argument("--filter", default="", help="Case ID substring")
    parser.add_argument("--limit", type=int, help="Limit matched cases after filtering")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.repeats < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--repeats and --limit must be positive")
    config = load_config()
    embedding = args.embedding or ("bge" if args.backend == "remote" else "char")
    try:
        model = MockLLM() if args.backend == "mock" else RemoteLLM(config)
        vectorizer = Vectorizer(config.embedding_model, config.embedding_revision) if embedding == "bge" else Vectorizer()
    except (ModelError, ImportError, OSError, ValueError) as error:
        parser.exit(2, f"实验无法启动：{error}\n")
    agent = Agent(model, config, vectorizer)
    worlds = load_worlds()
    cases = [(world, case) for world in worlds.values() for case in expand(world, args.seed) if args.filter in case.id]
    cases = cases[:args.limit]
    if not cases:
        parser.error("no matching cases")
    output = args.output / f"{args.backend}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    output.mkdir(parents=True)
    metadata = {
        "status": "running", "backend": args.backend, "model": model.name, "embedding": vectorizer.label,
        "python": platform.python_version(), "seed": args.seed, "methods": args.methods, "repeats": args.repeats,
        "filter": args.filter, "case_ids": [case.id for _, case in cases],
        "fixture_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(), "parameters": asdict(config),
    }
    meta_path = output / "parameters.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = []
    consecutive_errors = 0
    try:
        with (output / "cases.jsonl").open("w", encoding="utf-8") as stream, (output / "errors.jsonl").open("w", encoding="utf-8") as errors:
            for repetition in range(1, args.repeats + 1):
                for method in dict.fromkeys(args.methods):
                    print(f"{args.backend} · {method} · repetition {repetition} · {len(cases)} cases", flush=True)
                    for world, case in cases:
                        session = Session(world.id, "lead", dict(case.initial), case.history_turns, list(case.memories))
                        for index, step in enumerate(case.steps, 1):
                            row = score(agent, world, session, case, step, index, method, repetition)
                            rows.append(row)
                            line = json.dumps(row, ensure_ascii=False) + "\n"
                            stream.write(line)
                            stream.flush()
                            if row["result"]["errors"] or any(row[m] == 0 for m in (
                                "memory_accuracy", "state_consistency", "text_consistency", "legal_completion", "task_completion"
                            )) or row["illegal_acceptance"] == 1:
                                errors.write(line)
                            consecutive_errors = consecutive_errors + 1 if row["model_error_rate"] else 0
                            if consecutive_errors >= 3:
                                raise ModelError("连续三轮发生模型接口错误，已保留部分原始结果。")
        metadata["status"] = "complete"
    except (ModelError, KeyboardInterrupt) as error:
        metadata["status"] = "partial"
        metadata["stop_reason"] = str(error) or "interrupted"
    finally:
        metadata["recorded_turns"] = len(rows)
        meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        export(output, rows, args.seed)
        print(f"{metadata['status']} · {len(rows)} turns · {output}", flush=True)
    return 0 if metadata["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
