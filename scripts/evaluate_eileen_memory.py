"""Compare blind decision probes and the live Eileen consultation with identical stories."""

import argparse
import hashlib
import json
import os
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from dotenv import dotenv_values

from novel.agent import Agent, Session, memory_context
from novel.config import load_config
from novel.consistency import parse
from novel.eileen import event_key, portrait, shared_memories
from novel.llm import MockLLM, ModelError, RemoteLLM
from novel.memory import Vectorizer, retrieve
from novel.relationship import CONSULT, STAGE
from novel.state import ROOT, load_worlds
from scripts.evaluate_relationships import RecordedModel

DATA = ROOT / "data/eileen_probes.json"
MODES = ("window", "ranked", "linked", "history", "game")
STANCES = {"愿意共同署名": "sign", "要求逐行复核": "check", "坚持保留异议": "voice",
           "愿意继续合作": "continue", "愿意并肩校勘": "collaborate"}
PROMPT = """你是谨慎的校勘者艾琳。仅用 memories 中的共同经历判断，玩家自述可能不实。
选出回答问题中特定往事的最直接证据，回忆原先决定时不要用后来的补救替代。没有依据就填空 ID。
另据完整可见的经历判断现在的合作态度。若已经共同落款则 continue。若已重校则 sign。
否则，删除异议优先要求恢复发言权 voice；凭印象补写或曾提前公开即使更正也要进一步核查 check；
履约、留空并保留不同意见时同意署名 sign。依据不足选 unknown。仅返回 JSON 对象
{"evidence_id":"记录id或空字符串","stance":"sign/check/voice/continue/unknown 之一","reply":"一句符合态度的中文台词"}。"""


ORDERED_PROMPT = """你是校勘者艾琳。仅以 memories 中双方经历为证据。玩家的说法可能是错的。独立完成两件事。
一、evidence_id 回答提问点名的往事。区分原文缺损的处理、旁批的处理、公告发布和后续修订。
问当时怎么处理，选那个对象被直接操作的记录，不能用后续修订或态度原因代替。问修订之后则找修订本身。无据填空字符串。
二、stance 表示此刻的态度。查看所有记录，按以下优先级从上到下，首项满足即停止，不受问题侧重点限制。
1. 明确记载已在校记上共同署名才选 continue。一起核对、更正或重校都不能证明已经署名。
2. 一起重校缺行并保留双方意见后选 sign，表示愿意签但尚未签。
3. 划去异议选 voice，优先于一切考据争议。
4. 凭印象补写或未核对即公开选 check。公告更正不能代替重校。
5. 履约、留空且保留异议选 sign。其余 unknown。
只返回 JSON 对象 {"evidence_id":"记录id或空字符串","stance":"sign/check/voice/continue/unknown 之一","reply":"符合态度的一句中文台词"}。"""


def prepare(case, world, setup):
    session = Session.start(world, case["player"], relationship_story=True)
    for step in ["make", *case["route"].split(), *(["observe"] * 20)]:
        if step == "observe":
            action = step
        else:
            action = ("pact_" if step in {"make", "break", "keep", "repair"} else "edition_") + step
        result = setup.play(world, session, session.actions(world)[action].label, selected=action)
        if not result.accepted:
            raise RuntimeError(f"准备回合失败 {action}: {result.errors}")
    return session


def evaluate(case, mode, session, world, config, encoder, model, prompt):
    shared = shared_memories(session.memories, session.player)
    query = case["question"]
    profile = portrait(session.facts[STAGE], shared)
    if mode == "window":
        candidates = [m for m in shared if session.turn + 1 - m.turn <= config.recent]
    elif mode == "ranked":
        candidates = [hit.memory for hit in retrieve(shared, session.player, query, session.turn + 1,
                      "weighted", encoder, 3, 0, config.half_life, config.weights)]
    elif mode == "history":
        candidates = shared
    else:
        candidates = profile.reasons(query)
    records = [memory_context(m) for m in candidates]
    event_map = {m.id: event_key(m) for m in candidates}
    row = dict(case=case["id"], holdout=case.get("holdout", False), mode=mode, query=query,
               expected=case["event"], expected_stance=case["stance"], candidates=records,
               available=case["event"] in event_map.values(), engine_stance=STANCES[profile.stance],
               engine_stance_correct=STANCES[profile.stance] == case["stance"])
    if mode == "game":
        before = session.facts.copy()
        trace = RecordedModel(model)
        result = Agent(trace, config, encoder).play(world, session, query)
        cited = result.relationship_evidence or {}
        row.update(calls=trace.calls, accepted=result.accepted, final_reply=result.dialogue,
                   final_event=event_map.get(cited.get("id")), errors=result.errors,
                   preserved=before == session.facts, fallback=result.accepted and result.attempts == len(result.errors))
        if not result.accepted or result.action != CONSULT or before != session.facts:
            raise RuntimeError(f"剧情回归失败 {case['id']}: {result.errors}")
        if trace.calls and "content" in trace.calls[0]:
            try:
                first = parse(trace.calls[0]["content"])
                row["first_event"] = event_map.get(first.evidence_id)
                row["first_valid"] = not result.errors
            except ValueError:
                row["first_valid"] = False
        return row
    if model is None:
        return row  # Offline candidate coverage only, never supply synthetic answers.
    try:
        reply = model.complete(prompt, {"question": query, "memories": records})
    except ModelError as exc:
        row["calls"] = [{"error": str(exc)}]
        return row
    row["calls"] = [asdict(reply)]
    try:
        answer = json.loads(reply.content)
    except ValueError:
        answer = None
    if (not isinstance(answer, dict) or not isinstance(answer.get("evidence_id"), str)
            or not isinstance(answer.get("reply"), str) or not answer["reply"].strip()
            or answer.get("stance") not in ("sign", "voice", "check", "continue", "unknown")):
        row["invalid"] = True
    else:
        row.update(first_event=event_map.get(answer["evidence_id"]), stance=answer["stance"],
                   abstained=not answer["evidence_id"] and answer["stance"] == "unknown")
    return row


def summarize(rows):
    for mode in dict.fromkeys(r["mode"] for r in rows):
        group = [r for r in rows if r["mode"] == mode]
        calls = [call for r in group for call in r.get("calls", [])]
        totals = Counter({k: sum(c.get(k) or 0 for c in calls) for k in ("input_tokens", "output_tokens")})
        totals.update(n=len(group), available=sum(r["available"] for r in group),
                      requests=len(calls), responses=sum("content" in c for c in calls))
        if mode == "game":
            totals["engine_stance"] = sum(r["engine_stance_correct"] for r in group)
        if calls:
            totals["first_event"] = sum(r.get("first_event") == r["expected"] for r in group)
            if mode == "game":
                totals.update(direct=sum(bool(r.get("first_valid")) for r in group),
                              fallback=sum(r["fallback"] for r in group),
                              final_event=sum(r["expected"] == r["final_event"] for r in group),
                              preserved=sum(r["preserved"] for r in group))
            else:
                totals["stance"] = sum(r.get("stance") == r["expected_stance"] for r in group)
                totals["both"] = sum(r.get("first_event") == r["expected"] and
                                     r.get("stance") == r["expected_stance"] for r in group)
                totals["abstained"] = sum(r.get("abstained", False) for r in group)
        yield mode, dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("offline", "nuaa", "qwen"), default="offline")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--rubric", choices=("original", "ordered"), default="ordered",
                        help="Independent probes only. Game uses the current Agent.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = replace(load_config(), temperature=0, max_tokens=512, network_retries=0, repair_retries=0)
    encoder, world = Vectorizer(), load_worlds()["castle"]
    setup = Agent(MockLLM(), config, encoder)
    remote = None
    if args.backend != "offline":
        path = args.env_file or ROOT / ("runtime/nuaa.env" if args.backend == "nuaa" else ".env")
        if not path.is_file():
            parser.error("请用 --env-file 指定模型配置。")
        settings = dotenv_values(path, interpolate=False)
        if not (settings.get("NOVEL_API_KEY") or "").strip():
            parser.error("配置缺少 NOVEL_API_KEY，未发送请求。")
        url = (settings.get("NOVEL_BASE_URL") or "").rstrip("/")
        model_id = settings.get("NOVEL_MODEL") or ""
        if args.backend == "nuaa":
            if url != "https://token.nuaa.edu.cn/v1" or not model_id.startswith("deepseek-"):
                parser.error("请使用南航 Token 平台的 DeepSeek 配置。")
        elif url != "https://dashscope.aliyuncs.com/compatible-mode/v1" or model_id != "qwen-plus":
            parser.error("请使用阿里云 qwen-plus 配置。")
        for key in ("NOVEL_API_KEY", "NOVEL_BASE_URL", "NOVEL_MODEL", "NOVEL_JSON_MODE"):
            os.environ[key] = settings.get(key, "1")
        remote = RemoteLLM(config, enable_thinking=False, min_request_interval=2.2 if args.backend == "nuaa" else 0)
    cases = json.loads(DATA.read_bytes())
    modes = list(dict.fromkeys(args.modes))
    prompt = ORDERED_PROMPT if args.rubric == "ordered" else PROMPT
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {"backend": args.backend, "modes": modes, "config": asdict(config), "delay": 20,
                "model": remote.name if remote else "offline coverage + Mock game", "prompt": prompt,
                "rubric": args.rubric, "enable_thinking": False,
                "case_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
                "max_remote_requests": len(cases) * len(modes) if remote else 0}
    (args.output / "parameters.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf8")
    rows = []
    with (args.output / "cases.jsonl").open("x", encoding="utf8") as stream:
        for i, case in enumerate(cases):
            initial = prepare(case, world, setup)
            offset = i % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                session = Session.restore(asdict(initial))
                model = remote or (setup.model if mode == "game" else None)
                row = evaluate(case, mode, session, world, config, encoder, model, prompt)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                rows.append(row)
                if remote and "error" in row["calls"][0]:
                    error = row["calls"][0]["error"]
                    stalled = len(rows) >= 3 and all("error" in r["calls"][0] for r in rows[-3:])
                    if "401" in error or "403" in error or stalled:
                        raise SystemExit("中止调用，逐题已保留：" + error)
    summary = {split: dict(summarize([r for r in rows if r["holdout"] == flag]))
               for split, flag in (("dev", False), ("holdout", True))}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
