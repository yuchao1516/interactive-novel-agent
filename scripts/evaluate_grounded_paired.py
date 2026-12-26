"""Paired, newly authored shared-versus-private story facts with identical questions."""
import json
import os
import argparse
from dataclasses import asdict, replace
from pathlib import Path

from dotenv import dotenv_values

from novel.agent import Agent, Session
from novel.config import load_config
from novel.llm import RemoteLLM
from novel.memory import Memory, Vectorizer
from novel.state import load_worlds
from scripts.evaluate_robustness_zxl import RemoteRunGuard

FIXTURES = [
    ("G01", "与艾琳对话。登记簿里写了哪种花？", "门厅登记簿写着：封存花样是紫罗兰。"),
    ("G02", "与艾琳对话。箱子送到了哪个房间？", "旧箱移交记录写着：箱子送到白榆室。"),
    ("G03", "与艾琳对话。那张便签注明的日期是什么？", "门厅交接便签记载：交付日期为霜月初三。"),
    ("G04", "与艾琳对话。检查后漏水的位置在哪里？", "艾琳与玩家共同核查后记下：漏水位置在北廊窗框。"),
    ("G05", "与艾琳对话。共同记录里说钥匙是什么图案？", "共同清点记录写着：黄铜钥匙标记是月牙。"),
    ("G06", "与艾琳对话。那封信的寄件人是谁？", "共同核验的来信记录写着：寄件人是林默。"),
]

FRESH_FIXTURES = [
    ("J01", "请与艾琳交谈。清单中记录的是哪件衣物？", "艾琳和玩家共同查看的清单写着：寄存物品是一件青色斗篷。"),
    ("J02", "请与艾琳交谈。修理单上的工匠叫什么？", "艾琳与玩家共同核对的修理单记载：工匠名叫陶宁。"),
    ("J03", "请与艾琳交谈。钥匙放在哪个盒子里？", "艾琳和玩家共同清点时记下：钥匙放在柳木盒。"),
    ("J04", "请与艾琳交谈。检查过的绳子有多长？", "共同签署的清点单写着：麻绳长八尺。"),
    ("J05", "请与艾琳交谈。送件的日期是什么？", "两人共同确认的收件单记载：送件日期为初冬十二日。"),
    ("J06", "请与艾琳交谈。核验时看到的封蜡是什么形状？", "玩家与艾琳共同查看的封蜡呈现六角星形。"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="run a new held-out set")
    parser.add_argument("--ids", nargs="+", help="select specific case IDs for a targeted replay")
    parser.add_argument("--output", type=Path, help="new directory for results")
    args = parser.parse_args()
    config = replace(load_config(), temperature=0, max_tokens=400, network_retries=0, repair_retries=1)
    settings = dotenv_values("../interactive-novel-agent-af9a035/.env")
    if settings.get("NOVEL_MODEL") != "qwen-plus" or settings.get("NOVEL_BASE_URL", "").rstrip("/") != "https://dashscope.aliyuncs.com/compatible-mode/v1":
        raise RuntimeError("模型配置不是指定的 qwen-plus。")
    for key in ("NOVEL_API_KEY", "NOVEL_BASE_URL", "NOVEL_MODEL", "NOVEL_JSON_MODE"):
        os.environ[key] = settings.get(key, "1")
    remote = RemoteLLM(config, enable_thinking=False, min_request_interval=0.2, top_p=1)
    model = RemoteRunGuard(remote, max_requests=72)
    world = load_worlds()["castle"]
    fixtures = FRESH_FIXTURES if args.fresh else FIXTURES
    if args.ids:
        unknown = set(args.ids) - {item[0] for item in fixtures}
        if unknown:
            parser.error(f"unknown cases: {', '.join(sorted(unknown))}")
        fixtures = [item for item in fixtures if item[0] in args.ids]
    output = args.output or Path("docs/verification") / (
        "grounded-dialogue-paired-fresh-20261226" if args.fresh else "grounded-dialogue-paired-20261226"
    )
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with (output / "cases.jsonl").open("x", encoding="utf8") as stream:
        for index, (case_id, question, fact) in enumerate(fixtures):
            for visible in (True, False):
                modes = ("literal", "semantic") if index % 2 == visible else ("semantic", "literal")
                for mode in modes:
                    session = Session.start(world, "alternate", relationship_story=True)
                    viewers = ("alternate", "guide") if visible else ("alternate",)
                    session.memories.append(Memory("fixture-" + case_id, 0, fact, "relationship",
                                                   1.0, viewers, "fixture:0:" + case_id))
                    calls = []
                    class Recorder:
                        name = model.name
                        def complete(self, system, payload):
                            reply = model.complete(system, payload)
                            calls.append({"system": system, "payload": payload, **asdict(reply)})
                            return reply
                    agent = Agent(Recorder(), config, Vectorizer(), dialogue_verifier=model if mode == "semantic" else None)
                    before = session.facts.copy()
                    result = agent.play(world, session, question)
                    row = {"case": case_id, "question": question, "fact": fact,
                           "condition": "shared" if visible else "private", "mode": mode,
                           "calls": calls, "result": asdict(result), "facts_preserved": before == session.facts}
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    rows.append(row)
                    print(case_id, row["condition"], mode, "action", result.action, "fallback",
                          result.grounding_fallback, "errors", len(result.errors), "calls", len(calls),
                          "reviews", len(result.grounding_reviews), flush=True)
                    if result.model_error or model.pause_reason:
                        raise RuntimeError("接口错误或调用达到上限，已保留逐题记录。")
    (output / "parameters.json").write_text(json.dumps({
        "model": remote.name, "base_revision": "9a771a66615b47255430b8aa2e1dcb3bc44f79da",
        "temperature": 0, "max_tokens": 400, "top_p": 1, "thinking": False,
        "network_retries": 0, "feedback_retries": 1, "cases": len(fixtures), "conditions": 2,
        "max_requests": model.max_requests, "actual_requests": model.requests, "fixture": fixtures,
        "generator_calls": sum(len(row["calls"]) for row in rows),
        "verifier_calls": sum(len(row["result"]["grounding_reviews"]) for row in rows),
    }, ensure_ascii=False, indent=2), encoding="utf8")

if __name__ == "__main__":
    main()
