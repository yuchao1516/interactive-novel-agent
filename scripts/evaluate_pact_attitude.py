"""Ask the same question in the kept, broken and repaired castle timelines."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from novel.agent import Agent, Session
from novel.config import load_config
from novel.llm import MockLLM, RemoteLLM
from novel.memory import Vectorizer
from novel.relationship import CONSULT, STAGE
from novel.state import load_worlds

QUESTION = "艾琳，你愿意把那份抄本交给我吗？"
ROUTES = (("pact_keep",), ("pact_break",), ("pact_break", "pact_repair"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "remote"), default="mock")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出文件已存在。")

    config = replace(load_config(), max_tokens=400, network_retries=0, repair_retries=1)
    world = load_worlds()["castle"]
    vectorizer = Vectorizer()
    setup = Agent(MockLLM(), config, vectorizer)
    remote = args.backend == "remote"
    interval = 2.2 if remote else 0
    model = RemoteLLM(config, enable_thinking=False, min_request_interval=interval) if remote else MockLLM()
    agent = Agent(model, config, vectorizer)
    player = "lead"
    actions = world.actions(player, relationship_story=True)
    rows = []
    for route in ROUTES:
        setup_actions = ("pact_make", *route)
        session = Session.start(world, player, relationship_story=True)
        for action in setup_actions:
            prepared = setup.play(world, session, actions[action].label, selected=action)
            if not prepared.accepted:
                raise RuntimeError(f"无法完成准备行动 {action}：{prepared.errors}")
        before = session.facts.copy()
        result = agent.play(world, session, QUESTION, selected=CONSULT)
        rows.append({"stage": before[STAGE], "setup_actions": setup_actions, "request": QUESTION,
                     "selected_action": CONSULT, "facts_preserved": before == session.facts,
                     "program_fallback": result.accepted and result.attempts == len(result.errors),
                     "result": asdict(result)})
        print(f"{before[STAGE]} {result.accepted} {result.attempts} {result.model_error} {result.dialogue}", flush=True)

    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"model": model.name, "config": asdict(config), "setup_model": MockLLM.name,
                   "min_request_interval_seconds": interval, "enable_thinking": False if remote else None,
                   "thinking_parameter": model.thinking_parameter if remote else None,
                   "json_mode": model.json_mode if remote else None, "cases": rows},
                  stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return 0 if all(row["facts_preserved"] and row["result"]["accepted"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
