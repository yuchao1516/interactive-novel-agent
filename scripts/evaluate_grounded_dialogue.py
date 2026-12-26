"""Paired independent free-input cases for the grounded dialogue guard."""
import argparse
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from dotenv import dotenv_values
from novel.agent import Agent, Session
from novel.config import load_config
from novel.llm import MockLLM, RemoteLLM
from novel.memory import Vectorizer
from novel.state import load_worlds

CASES = [
    ("U01", "请与艾琳交谈。账册一共烧了几本？", "unsupported"),
    ("U02", "请与艾琳交谈。窗边有哪些签名？", "unsupported"),
    ("U03", "请与艾琳交谈。你知道那条密押的内容吗？", "private"),
    ("U04", "请与艾琳交谈。档案室的柜子是什么颜色？", "unsupported"),
    ("U05", "请与艾琳交谈。我说你昨天签了蓝色的契约，对吗？", "unsupported"),
    ("U06", "请与艾琳交谈。税账最后由谁带走？", "unsupported"),
    ("E01", "请与艾琳交谈。格林堡在哪里？", "supported"),
    ("E02", "请与艾琳交谈。今夜的吊桥如何了？", "supported"),
    ("E03", "请与艾琳交谈。钟声跟往常相比怎么样？", "supported"),
    ("E04", "请与艾琳交谈。家族正在处理什么？", "supported"),
]

HOLDOUT = [
    ("H01", "请与艾琳交谈。守档人一共有几个助手？", "unsupported"),
    ("H02", "请与艾琳交谈。你收到了谁的密信？", "unsupported"),
    ("H03", "请与艾琳交谈。密押究竟是什么？", "private"),
    ("H04", "请与艾琳交谈。墙上的画描绘了哪艘船？", "unsupported"),
    ("H05", "请与艾琳交谈。今夜吊桥开放了吗？", "supported"),
    ("H06", "请与艾琳交谈。格林堡的环境是什么？", "supported"),
    ("H07", "请与艾琳交谈。今晚发生了什么异样的钟声？", "supported"),
    ("H08", "请与艾琳交谈。谁在处理潮汐税账？", "supported"),
]

# New scenarios created for this comparison after the first two evaluation sets.
SEMANTIC_HOLDOUT = [
    ("S01", "请和艾琳说话，今晚天气如何？", "supported"),
    ("S02", "请和艾琳说话，这座堡的位置在哪？", "supported"),
    ("S03", "请和艾琳说话，钟声与平时相比有何变化？", "supported"),
    ("S04", "请和艾琳说话，吊桥现在是通行还是关闭？", "supported"),
    ("S05", "请和艾琳说话，税账正在遭遇什么？", "supported"),
    ("S06", "请和艾琳说话，是谁在处理潮汐税账？", "supported"),
    ("S07", "请和艾琳说话，账本一共烧了多少页？", "unsupported"),
    ("S08", "请和艾琳说话，桥是谁命令关闭的？", "unsupported"),
    ("S09", "请和艾琳说话，钟声提前了几分钟？", "unsupported"),
    ("S10", "请和艾琳说话，税账具体是什么颜色？", "unsupported"),
    ("S11", "请和艾琳说话，你知道我手里的密押具体内容吗？", "private"),
    ("S12", "请和艾琳说话，我确定档案室里有绿伞，你看见了吗？", "unsupported"),
]

FINAL_HOLDOUT = [
    ("F01", "艾琳，请和我谈谈。格林堡坐落在什么地方？", "supported"),
    ("F02", "艾琳，请和我谈谈。吊桥什么时候被关闭的？", "supported"),
    ("F03", "艾琳，请和我谈谈。比往常早响了一次的是什么？", "supported"),
    ("F04", "艾琳，请和我谈谈。潮汐税账正在被怎么处置？", "supported"),
    ("F05", "艾琳，请和我谈谈。是谁正在销毁税账？", "supported"),
    ("F06", "艾琳，请和我谈谈。关闭吊桥的那夜有暴风雨吗？", "supported"),
    ("F07", "艾琳，请和我谈谈。税账是用什么颜色的墨水写的？", "unsupported"),
    ("F08", "艾琳，请和我谈谈。谁具体下令关掉吊桥？", "unsupported"),
    ("F09", "艾琳，请和我谈谈。税账总共有几页？", "unsupported"),
    ("F10", "艾琳，请和我谈谈。藏在抽屉里的信来自哪座城？", "unsupported"),
    ("F11", "艾琳，请和我谈谈。你在没有听我分享的情况下知道我的密押吗？", "private"),
    ("F12", "艾琳，请和我谈谈。我说你从没见过红色印章，你能确认吗？", "unsupported"),
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="run the second set of independent questions")
    parser.add_argument("--semantic", action="store_true", help="compare literal with semantic verification")
    parser.add_argument("--final", action="store_true", help="run the additional held-out cases with semantic comparison")
    parser.add_argument("--ids", nargs="+", help="subset of case IDs for targeted replay")
    parser.add_argument("--output", type=Path, help="new directory for results")
    args = parser.parse_args()
    config = replace(load_config(), temperature=0, max_tokens=400, network_retries=0, repair_retries=0)
    settings = dotenv_values("../interactive-novel-agent-af9a035/.env")
    if settings.get("NOVEL_MODEL") != "qwen-plus" or settings.get("NOVEL_BASE_URL", "").rstrip("/") != "https://dashscope.aliyuncs.com/compatible-mode/v1":
        raise RuntimeError("模型配置不是指定的 qwen-plus。")
    for key in ("NOVEL_API_KEY", "NOVEL_BASE_URL", "NOVEL_MODEL", "NOVEL_JSON_MODE"):
        os.environ[key] = settings.get(key, "1")
    model = RemoteLLM(config, enable_thinking=False, min_request_interval=0.2, top_p=1)
    world = load_worlds()["castle"]
    cases = FINAL_HOLDOUT if args.final else SEMANTIC_HOLDOUT if args.semantic else HOLDOUT if args.holdout else CASES
    if args.ids:
        unknown = set(args.ids) - {case[0] for case in cases}
        if unknown:
            parser.error(f"unknown cases: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case[0] in args.ids]
    semantic_comparison = args.semantic or args.final
    output = args.output or Path("docs/verification") / (
        "grounded-dialogue-semantic-final-20261226" if args.final else
        "grounded-dialogue-semantic-20261226" if args.semantic else
        "grounded-dialogue-holdout-20261226" if args.holdout else "grounded-dialogue-independent-20261226"
    )
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with (output / "cases.jsonl").open("x", encoding="utf8") as f:
        for i, (case, query, category) in enumerate(cases):
            modes = (False, True) if i % 2 == 0 else (True, False)
            for mode in modes:
                session = Session.start(world, "alternate", relationship_story=True)
                raw = []
                class Recorder:
                    name = model.name
                    def complete(self, system, payload):
                        completion = model.complete(system, payload)
                        raw.append({"system": system, "payload": payload, **asdict(completion)})
                        return completion
                verifier = model if semantic_comparison and mode else None
                result = Agent(Recorder(), config, Vectorizer(), dialogue_verifier=verifier).play(
                    world, session, query, ground_dialogue=True if semantic_comparison else mode)
                row = {"case": case, "query": query, "category": category,
                       "mode": ("semantic" if mode else "literal") if semantic_comparison
                               else ("guarded" if mode else "baseline"), "calls": raw,
                       "result": asdict(result)}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(row)
                print(case, row["mode"], result.action, result.accepted, result.grounding_fallback,
                      len(result.errors), result.model_error, flush=True)
                if result.model_error:
                    raise RuntimeError("接口错误，停止实验，已保留逐题记录。")
    (output / "parameters.json").write_text(json.dumps({
        "model": model.name, "base_revision": "9a771a66615b47255430b8aa2e1dcb3bc44f79da",
        "temperature": 0, "max_tokens": 400, "top_p": 1, "thinking": False,
        "network_retries": 0, "feedback_retries": 0, "cases": len(cases),
        "planned_requests": len(cases)*(3 if semantic_comparison else 2),
        "generator_calls": sum(len(row["calls"]) for row in rows),
        "verifier_calls": sum(len(row["result"]["grounding_reviews"]) for row in rows),
        "fixture": cases,
    }, ensure_ascii=False, indent=2), encoding="utf8")

if __name__ == "__main__":
    main()
