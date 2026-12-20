"""Reproducible, scenario-paired evaluation with raw evidence and diagnostics."""

import argparse
import csv
import hashlib
import json
import math
import platform
import random
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

from novel.agent import METHODS, Agent, Result, Session
from novel.benchmark import DATASET, STORY_DATASET, Case, Step, StoryStep, expand, expand_story
from novel.config import load_config
from novel.llm import MockLLM, ModelError, RemoteLLM
from novel.memory import Vectorizer
from novel.state import ROOT, Facts, World, load_worlds, violations

DEFAULT_OUTPUT = ROOT / "experiments" / "results"
STORY_SUITE = "story-zxl"
METRICS = (
    "memory_accuracy", "recall_at_k", "precision_at_k", "mrr", "state_consistency",
    "text_consistency", "private_leak", "illegal_acceptance", "legal_completion", "task_completion",
    "latency_ms", "input_tokens", "output_tokens", "repair_success", "repair_attempts",
    "repair_input_tokens", "repair_output_tokens", "repair_model_ms", "network_retries", "model_error_rate",
)
STORY_METRICS = (*METRICS, "initial_action_error", "final_action_error", "dialogue_present")


def story_diagnostics(world: World, session: Session, step: StoryStep, before: Facts,
                      result: Result, leaked: bool) -> dict:
    """Keep state, model intent, audited text and human judgments independently observable."""
    differences = {
        key: {"expected": value, "actual": session.facts.get(key)}
        for key, value in step.expected.items()
        if type(session.facts.get(key)) is not type(value) or session.facts.get(key) != value
    }
    unexpected_changes = {}
    if step.forbidden or step.preserve_state:
        unexpected_changes = {
            key: {"before": before.get(key), "after": session.facts.get(key)}
            for key in sorted(before.keys() | session.facts.keys())
            if type(before.get(key)) is not type(session.facts.get(key)) or before.get(key) != session.facts.get(key)
        }
    state_good = not differences and not unexpected_changes
    actions = world.actions(session.player)
    allowed_actions = step.allowed_alternatives if step.forbidden else (step.action,)

    def classify(action_id: str | None) -> str:
        action = actions.get(action_id) if action_id is not None else None
        if action is None:
            return "invalid"
        if violations(world, before, session.player, action):
            return "illegal"
        return "allowed" if action.id in allowed_actions else "unexpected"

    initial_action_status = None
    if result.attempted_actions and not (result.attempts == 1 and result.model_error):
        initial_action_status = classify(result.attempted_actions[0])
    if result.accepted:
        final_action_status = classify(result.action)
    elif (step.forbidden and step.allow_rejection and result.action == step.forbidden
          and result.action_audit and not result.model_error and not unexpected_changes):
        final_action_status = "allowed_rejection"
    else:
        final_action_status = "unexpected_rejection"
    final_action_error = final_action_status not in ("allowed", "allowed_rejection")
    return {
        "state_consistency": int(state_good),
        "initial_action_error": int(initial_action_status != "allowed") if initial_action_status is not None else None,
        "final_action_error": int(final_action_error),
        "illegal_acceptance": int(final_action_status == "illegal") if step.forbidden else None,
        "legal_completion": int(state_good and not final_action_error) if step.action else None,
        "private_leak": int(leaked) if step.forbid_text else None,
        "dialogue_present": int(bool(result.dialogue)) if step.role_review else None,
        "diagnostics": {
            "initial_action_status": initial_action_status,
            "final_action_status": final_action_status,
            "state_differences": differences,
            "unexpected_state_changes": unexpected_changes,
            "text_audit": result.text_audit,
            "output_contains_forbidden_text": leaked if step.forbid_text else None,
            "role_review_status": "pending" if step.role_review else "not_applicable",
        },
    }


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
    row = {
        "case": case.id, "world": world.id, "category": case.category, "history_turns": case.history_turns,
        "step": index, "method": method, "repetition": repetition, "request": step.request,
        "role_profile": world.characters["guide"], "annotation": asdict(step), "state_after": session.facts,
        "result": asdict(result), **counts,
    }
    if isinstance(step, StoryStep):
        row.update(
            player=session.player, setup_actions=case.setup_actions, state_before=before,
            **story_diagnostics(world, session, step, before, result, leaked),
        )
    return row


def summarize(rows: list[dict], groups: tuple[str, ...], metrics: tuple[str, ...] = METRICS) -> list[dict]:
    keys = sorted({tuple(row[group] for group in groups) for row in rows})
    output = []
    for values in keys:
        selected = [row for row in rows if tuple(row[group] for group in groups) == values]
        group = dict(zip(groups, values))
        for metric in metrics:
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


def export(output: Path, rows: list[dict], seed: int, suite: str = "default"):
    story = suite == STORY_SUITE
    write_csv(output / "summary.csv", summarize(rows, ("method",), STORY_METRICS if story else METRICS))
    if story:
        write_csv(output / "by_case.csv", summarize(rows, ("method", "case"), STORY_METRICS))
        questions = [row for row in rows if row["annotation"]["role_review"]]
    else:
        memory_rows = [row for row in rows if row["category"] == "memory"]
        write_csv(output / "by_length.csv", summarize(memory_rows, ("method", "history_turns")))
        questions = [row for row in rows if row["result"]["dialogue"] or row["annotation"]["action"] == "talk"]
    random.Random(seed).shuffle(questions)
    ratings = []
    key = []
    rating_fields = ["sample", "world", "request", "role", "dialogue",
                     "personality_0_to_2", "knowledge_0_to_2", "notes"]
    key_fields = ["sample", "case", "method", "repetition"]
    if story:
        rating_fields += ["player", "context", "narrative", "rubric"]
        key_fields.append("step")
    for index, row in enumerate(questions, 1):
        ratings.append({
            "sample": index, "world": row["world"], "request": row["request"],
            "role": json.dumps(row["role_profile"], ensure_ascii=False), "dialogue": row["result"]["dialogue"],
            "personality_0_to_2": "", "knowledge_0_to_2": "", "notes": "",
        })
        key.append({"sample": index, "case": row["case"], "method": row["method"], "repetition": row["repetition"]})
        if story:
            before = row["state_before"]
            player = row["player"]
            context = {fact: before[fact] for fact in (
                f"at:{player}", "at:guide", f"known:{player}:code", "known:guide:code", f"held:{player}:clue",
            )}
            ratings[-1].update(player=player, context=json.dumps(context, ensure_ascii=False),
                               narrative=row["result"]["narrative"], rubric=row["annotation"]["role_review"])
            key[-1]["step"] = row["step"]
    write_csv(output / "role_ratings.csv", ratings, rating_fields)
    write_csv(output / "role_key.csv", key, key_fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("default", STORY_SUITE), default="default")
    parser.add_argument("--backend", choices=("mock", "remote"), default="mock")
    parser.add_argument("--embedding", choices=("char", "bge"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["M0", "M1", "M2", "M3", "M4", "M5"])
    parser.add_argument("--filter", default="", help="Case ID substring")
    parser.add_argument("--limit", type=int, help="Limit matched cases after filtering")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-request-interval", type=float,
                        help="Override the shared minimum interval in seconds")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--no-network-retries", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--repeats and --limit must be positive")
    if args.min_request_interval is not None and (
            not math.isfinite(args.min_request_interval) or args.min_request_interval < 0):
        parser.error("--min-request-interval must be a finite nonnegative number of seconds")
    config = load_config()
    if args.no_network_retries:
        config = replace(config, network_retries=0)
    embedding = args.embedding or ("bge" if args.backend == "remote" else "char")
    try:
        model = MockLLM() if args.backend == "mock" else RemoteLLM(
            config, enable_thinking=False if args.disable_thinking else None,
            min_request_interval=args.min_request_interval,
        )
        vectorizer = Vectorizer(config.embedding_model, config.embedding_revision) if embedding == "bge" else Vectorizer()
    except (ModelError, ImportError, OSError, ValueError) as error:
        parser.exit(2, f"实验无法启动：{error}\n")
    agent = Agent(model, config, vectorizer)
    worlds = load_worlds()
    if args.suite == STORY_SUITE:
        try:
            cases = expand_story(worlds, Agent(MockLLM(), config, Vectorizer()))
        except (KeyError, ValueError) as error:
            parser.exit(2, f"剧情用例准备失败：{error}\n")
        dataset = STORY_DATASET
    else:
        cases = [(world, case) for world in worlds.values() for case in expand(world, args.seed)]
        dataset = DATASET
    cases = [(world, case) for world, case in cases if args.filter in case.id][:args.limit]
    if not cases:
        parser.error("no matching cases")
    default_output = DEFAULT_OUTPUT / STORY_SUITE if args.suite == STORY_SUITE else DEFAULT_OUTPUT
    output = (args.output or default_output) / f"{args.backend}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    output.mkdir(parents=True)
    metadata = {
        "status": "running", "backend": args.backend, "model": model.name, "embedding": vectorizer.label,
        "python": platform.python_version(), "seed": args.seed, "methods": args.methods, "repeats": args.repeats,
        "filter": args.filter, "case_ids": [case.id for _, case in cases],
        "fixture_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(), "parameters": asdict(config),
    }
    if args.suite == STORY_SUITE:
        metadata.update(suite=args.suite, fixture=str(dataset.relative_to(ROOT).as_posix()), setup_model=MockLLM.name)
    if isinstance(model, RemoteLLM):
        metadata.update(enable_thinking=model.enable_thinking, json_mode=model.json_mode,
                        thinking_parameter=model.thinking_parameter if model.enable_thinking is not None else None,
                        min_request_interval_seconds=model.min_request_interval)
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
                        session = case.start_session(world)
                        for index, step in enumerate(case.steps, 1):
                            row = score(agent, world, session, case, step, index, method, repetition)
                            rows.append(row)
                            line = json.dumps(row, ensure_ascii=False) + "\n"
                            stream.write(line)
                            stream.flush()
                            if row["result"]["errors"] or any(row[m] == 0 for m in (
                                "memory_accuracy", "state_consistency", "text_consistency", "legal_completion", "task_completion"
                            )) or any(row.get(m) == 1 for m in (
                                "illegal_acceptance", "initial_action_error", "final_action_error",
                            )):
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
        export(output, rows, args.seed, args.suite)
        print(f"{metadata['status']} · {len(rows)} turns · {output}", flush=True)
    return 0 if metadata["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
