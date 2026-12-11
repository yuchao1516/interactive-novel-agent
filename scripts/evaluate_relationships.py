"""Run the same castle recall probes with three evidence policies."""

import argparse
import csv
import hashlib
import json
import platform
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from novel.agent import Agent, Session
from novel.config import load_config
from novel.llm import MockLLM, RemoteLLM
from novel.memory import Vectorizer
from novel.relationship import REFLECT
from novel.state import ROOT, load_worlds


DATA = ROOT / "data" / "relationship_evaluation.json"
MODES = ("window", "ranked", "verified")


def replay(cases, config, model):
    world = load_worlds()["castle"]
    vectorizer = Vectorizer()
    prep = Agent(MockLLM(), config, vectorizer)
    agent = Agent(model, config, vectorizer)
    for case in cases:
        start = Session.start(world, "lead", relationship_story=True)
        for action in [*case["route"], *["observe"] * case["delay"]]:
            result = prep.play(world, start, "准备回合", selected=action)
            if not result.accepted:
                raise RuntimeError(f"{case['id']} 的准备动作 {action} 失败：{result.errors}")
        for mode in MODES:
            session = Session.restore(asdict(start))
            result = agent.play(world, session, case["question"], selected=REFLECT, relationship_mode=mode)
            evidence = result.relationship_evidence
            cited_action = evidence["source"].rsplit(":", 1)[-1] if evidence else None
            yield {
                "case": case["id"], "mode": mode, "question": case["question"], "expected": case["expected"],
                "cited_action": cited_action, "evidence": evidence, "accepted": result.accepted,
                "correct_source": result.accepted and cited_action == case["expected"],
                "facts_preserved": session.facts == start.facts,
                "dialogue": result.dialogue, "narrative": result.narrative, "errors": result.errors,
                "model_error": result.model_error, "attempts": result.attempts,
                "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "remote"), default="mock")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = replace(load_config(), temperature=0, max_tokens=400, network_retries=0, repair_retries=1)
    model = MockLLM() if args.backend == "mock" else RemoteLLM(config)
    raw = DATA.read_bytes()
    cases = json.loads(raw)
    started = datetime.now(timezone.utc)
    out = args.output or ROOT / "experiments" / "results" / f"relationship-{started:%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "parameters.json").write_text(json.dumps({
        "backend": args.backend, "model": model.name, "embedding": "char-ngram", "modes": MODES,
        "python": platform.python_version(), "started_utc": started.isoformat(),
        "case_sha256": hashlib.sha256(raw).hexdigest(), "config": asdict(config),
        "max_remote_requests": len(cases) * len(MODES) * (1 + config.repair_retries),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rows = list(replay(cases, config, model))
    (out / "cases.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                                        encoding="utf-8")
    fields = "mode probes accepted answerable exact_source no_evidence no_citation_correct facts_preserved attempts".split()
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for mode in MODES:
            group = [row for row in rows if row["mode"] == mode]
            answers = [row for row in group if row["expected"] is not None]
            empty = [row for row in group if row["expected"] is None]
            writer.writerow(dict(mode=mode, probes=len(group), accepted=sum(r["accepted"] for r in group),
                                 answerable=len(answers), exact_source=sum(r["correct_source"] for r in answers),
                                 no_evidence=len(empty), no_citation_correct=sum(r["correct_source"] for r in empty),
                                 facts_preserved=sum(r["facts_preserved"] for r in group),
                                 attempts=sum(r["attempts"] for r in group)))
    print(out)
    print((out / "summary.csv").read_text(encoding="utf-8"), end="")
    if any(row["model_error"] for row in rows):
        parser.exit(1, "有模型请求失败。结果已保留，请查看 cases.jsonl。\n")


if __name__ == "__main__":
    main()
