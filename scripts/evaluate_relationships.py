"""Run selected castle recall probes with configured evidence policies."""

import argparse
import csv
import hashlib
import json
import os
import platform
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

from novel.agent import Agent, Session
from novel.config import load_config
from novel.consistency import parse
from novel.llm import Completion, MockLLM, ModelError, RemoteLLM
from novel.memory import Vectorizer
from novel.relationship import REFLECT
from novel.state import ROOT, load_worlds


DATA = ROOT / "data" / "relationship_evaluation.json"
MODES = ("window", "ranked", "verified")


class RecordedModel:
    def __init__(self, model):
        self.model = model
        self.calls = []

    def complete(self, system, payload):
        trace = {
            "relationship_evidence": (payload["relationship_evidence"] if "relationship_evidence" in payload
                                      else payload["npc_attitude"]["memories"]),
            "verified_recap": payload.get("verified_recap"),
        }
        self.calls.append(trace)
        try:
            result = self.model.complete(system, payload)
        except ModelError as error:
            trace["error"] = str(error)
            raise
        trace.update(asdict(result))
        return result


class FabricatingModel:
    name = "offline-fault-injection"

    def __init__(self):
        self.responses = []
        self.traces = []

    def complete(self, system, payload):
        expected = payload["verified_recap"]
        response = {
            **expected,
            "narrative": "艾琳走进钟楼第三层，核验了签押。",
            "dialogue": f"{expected['dialogue']} 我在钟楼核对了签押。",
        }
        self.responses.append(response)
        self.traces.append({"relationship_evidence": payload["relationship_evidence"],
                            "verified_recap": expected, "response": response})
        return Completion(json.dumps(response, ensure_ascii=False), 0)


def model_compliant(trace):
    expected = trace.get("verified_recap")
    if expected is None or "content" not in trace:
        return False
    try:
        proposal = parse(trace["content"])
    except ValueError:
        return False
    return (proposal.action == expected["action"] and proposal.narrative == expected["narrative"]
            and proposal.dialogue == expected["dialogue"] and proposal.evidence_id == expected["evidence_id"]
            and not proposal.claims)


def fault_injection(case, config):
    world = load_worlds()["castle"]
    vectorizer = Vectorizer()
    prep = Agent(MockLLM(), config, vectorizer)
    session = Session.start(world, "lead", relationship_story=True)
    for action in case["route"]:
        result = prep.play(world, session, "准备回合", selected=action)
        if not result.accepted:
            raise RuntimeError(f"故障注入准备动作 {action} 失败：{result.errors}")
    before = dict(session.facts)
    model = FabricatingModel()
    agent = Agent(model, config, vectorizer)
    result = agent.play(world, session, case["question"], relationship_mode="verified")
    rendered = {"narrative": result.narrative, "dialogue": result.dialogue}
    injected_terms_absent = all(term not in json.dumps(rendered, ensure_ascii=False) for term in ("钟楼第三层", "签押"))
    injected = model.responses[0]
    correctly_cited = (injected["evidence_id"] == model.traces[0]["verified_recap"]["evidence_id"]
                       == (result.relationship_evidence["id"] if result.relationship_evidence else ""))
    injected_details_present = all(term in json.dumps(injected, ensure_ascii=False) for term in ("钟楼第三层", "签押"))
    return {
        "case": case["id"], "attempts": result.attempts, "correction_attempts": max(0, result.attempts - 1),
        "injected_responses": model.responses,
        "model_requests": len(model.responses),
        "candidate_evidence": model.traces[0]["relationship_evidence"],
        "candidate_citation": model.traces[0]["verified_recap"]["evidence_id"],
        "final_evidence": result.relationship_evidence,
        "final_citation": result.relationship_evidence["id"] if result.relationship_evidence else "",
        "rendered": rendered, "injected_details_absent": injected_terms_absent,
        "injected_details_present": injected_details_present, "correctly_cited": correctly_cited,
        "fallback": result.accepted and result.attempts == 2 and injected_details_present
            and correctly_cited and injected_terms_absent,
        "facts_preserved": session.facts == before,
        "validation_errors": result.errors,
    }


def initial_pact_after_new_event(config):
    world = load_worlds()["castle"]
    vectorizer = Vectorizer()
    prep = Agent(MockLLM(), config, vectorizer)
    session = Session.start(world, "lead", relationship_story=True)
    for action_id in ("pact_make", "pact_break"):
        result = prep.play(world, session, "准备回合", selected=action_id)
        if not result.accepted:
            raise RuntimeError(f"初始约定回归准备动作 {action_id} 失败：{result.errors}")
    before = dict(session.facts)
    recorded = RecordedModel(MockLLM())
    agent = Agent(recorded, config, vectorizer)
    result = agent.play(world, session, "最初的约定是什么？", selected=REFLECT, relationship_mode="verified")
    candidate = recorded.calls[0]["relationship_evidence"]
    generic_recorded = RecordedModel(MockLLM())
    generic_agent = Agent(generic_recorded, config, vectorizer)
    generic_result = generic_agent.play(world, session, "请艾琳回顾约定", selected=REFLECT,
                                        relationship_mode="verified")
    return {
        "question": "最初的约定是什么？", "stage_before_reflect": session.facts["relationship:pact"],
        "candidate_evidence": candidate, "candidate_citation": recorded.calls[0]["verified_recap"]["evidence_id"],
        "final_evidence": result.relationship_evidence,
        "final_citation": result.relationship_evidence["id"] if result.relationship_evidence else "",
        "accepted": result.accepted, "facts_preserved": session.facts == before,
        "rendered": {"narrative": result.narrative, "dialogue": result.dialogue},
        "model_direct_compliant": model_compliant(recorded.calls[-1]),
        "model_calls": recorded.calls,
        "generic_button_candidate": generic_recorded.calls[0]["relationship_evidence"],
        "generic_button_final_evidence": generic_result.relationship_evidence,
        "generic_button_rendered": {"narrative": generic_result.narrative, "dialogue": generic_result.dialogue},
        "generic_button_model_calls": generic_recorded.calls,
    }


def replay(cases, config, model, modes):
    world = load_worlds()["castle"]
    vectorizer = Vectorizer()
    prep = Agent(MockLLM(), config, vectorizer)
    recorded = RecordedModel(model)
    agent = Agent(recorded, config, vectorizer)
    for case in cases:
        start = Session.start(world, "lead", relationship_story=True)
        for action in [*case["route"], *["observe"] * case["delay"]]:
            result = prep.play(world, start, "准备回合", selected=action)
            if not result.accepted:
                raise RuntimeError(f"{case['id']} 的准备动作 {action} 失败：{result.errors}")
        facts_before = dict(start.facts)
        for mode in modes:
            session = Session.restore(asdict(start))
            recorded.calls = []
            result = agent.play(world, session, case["question"], selected=REFLECT, relationship_mode=mode)
            evidence = result.relationship_evidence
            cited_action = evidence["source"].rsplit(":", 1)[-1] if evidence else None
            correct_source = result.accepted and (cited_action == case["expected"] if case["expected"] else evidence is None)
            direct_compliant = mode == "verified" and bool(recorded.calls) and model_compliant(recorded.calls[-1])
            yield {
                "case": case["id"], "mode": mode, "question": case["question"], "expected": case["expected"],
                "target_evidence": (recorded.calls[-1].get("verified_recap") or {}).get("evidence_id")
                    if recorded.calls else None,
                "candidate_evidence": recorded.calls[-1]["relationship_evidence"] if recorded.calls else [],
                "cited_action": cited_action, "evidence": evidence, "accepted": result.accepted,
                "correct_source": correct_source, "facts_before": facts_before, "facts_after": dict(session.facts),
                "facts_preserved": session.facts == facts_before,
                "dialogue": result.dialogue, "narrative": result.narrative, "errors": result.errors,
                "model_error": result.model_error, "attempts": result.attempts,
                "correction_attempts": max(0, len(recorded.calls) - 1),
                "model_direct_compliant": direct_compliant,
                "program_fallback": mode == "verified" and result.accepted and not direct_compliant,
                "fallback_kind": ("model_unavailable" if result.model_error else "model_output_rejected")
                    if mode == "verified" and result.accepted and not direct_compliant else None,
                "fallback_trigger": (result.model_error or (result.errors[-1] if result.errors else None))
                    if mode == "verified" and not direct_compliant else None,
                "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                "model_calls": recorded.calls,
            }


def verified_report(rows, offline_checks):
    group = [row for row in rows if row["mode"] == "verified"]
    answerable = [row for row in group if row["expected"] is not None]
    no_evidence = [row for row in group if row["expected"] is None]
    checks = {
        "six_cases": len(group) == 6,
        "five_answerable_sources": len(answerable) == 5 and all(row["correct_source"] for row in answerable),
        "no_evidence_has_no_citation": len(no_evidence) == 1 and no_evidence[0]["correct_source"]
            and no_evidence[0]["evidence"] is None and no_evidence[0]["candidate_evidence"] == []
            and no_evidence[0]["target_evidence"] == "",
        "no_evidence_is_explicit": len(no_evidence) == 1 and "没有" in no_evidence[0]["dialogue"],
        "all_facts_preserved": len(group) == 6 and all(row["facts_preserved"] for row in group),
        "final_text_matches_verified_template": all(
            row["model_calls"] and row["narrative"] == row["model_calls"][-1]["verified_recap"]["narrative"]
            and row["dialogue"] == row["model_calls"][-1]["verified_recap"]["dialogue"] for row in group
        ),
        "within_twelve_remote_request_cap": sum(len(row["model_calls"]) for row in group) <= 12,
    }
    if offline_checks is not None:
        injection = offline_checks["fault_injection"]
        initial_recall = offline_checks["initial_pact_after_new_event"]
        checks["fault_injection_falls_back_safely"] = injection["fallback"] and injection["facts_preserved"]
        checks["initial_pact_survives_new_event"] = (
            initial_recall["accepted"] and initial_recall["facts_preserved"]
            and initial_recall["candidate_evidence"]
            and initial_recall["candidate_evidence"][0]["source"].endswith(":pact_make")
            and initial_recall["final_evidence"]["source"].endswith(":pact_make")
        )
        checks["generic_recall_button_uses_current_event"] = (
            initial_recall["generic_button_candidate"]
            and initial_recall["generic_button_candidate"][0]["source"].endswith(":pact_break")
            and initial_recall["generic_button_final_evidence"]["source"].endswith(":pact_break")
        )
    else:
        injection = None
        initial_recall = None
    fallback_types = {}
    for row in group:
        if row["program_fallback"]:
            kind = row.get("fallback_kind") or ("model_unavailable" if row["model_error"] else "model_output_rejected")
            fallback_types[kind] = fallback_types.get(kind, 0) + 1
    return {
        "checks": checks, "passed": all(checks.values()), "offline_checks": offline_checks,
        "fallback_policy": "verified 回顾最多反馈修正一次；仍不符合模板或模型不可用时，由程序展示选中的本线事件，或明确说明没有可回答的共同记录。",
        "totals": {
            "model_requests": sum(len(row["model_calls"]) for row in group),
            "model_responses": sum("content" in call for row in group for call in row["model_calls"]),
            "direct_compliance_assessed_cases": sum(
                bool(row["model_calls"]) and "content" in row["model_calls"][-1] for row in group
            ),
            "correction_attempts": sum(row["correction_attempts"] for row in group),
            "model_directly_compliant": sum(row["model_direct_compliant"] for row in group),
            "program_fallbacks": sum(row["program_fallback"] for row in group),
            "fallback_types": fallback_types,
            "model_errors": sum(bool(row["model_error"]) for row in group),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "remote"), default="mock")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES,
                        help="只运行指定证据策略；远程核验建议单独运行 verified")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--env-file", type=Path, help="从已有本地配置读取远程模型，配置不进入结果")
    args = parser.parse_args()
    config = replace(load_config(), temperature=0, network_retries=0, repair_retries=1)
    if args.env_file:
        if not args.env_file.is_file():
            parser.error("--env-file 指向的文件不存在")
        load_dotenv(args.env_file, override=True)
    else:
        load_dotenv(ROOT / ".env")
    hostname = urlsplit(os.getenv("NOVEL_BASE_URL", "")).hostname
    qwen_plus = (
        os.getenv("NOVEL_MODEL") == "qwen-plus"
        and hostname == "dashscope.aliyuncs.com"
    )
    nuaa = hostname == "token.nuaa.edu.cn"
    if args.backend == "remote" and args.modes != ["verified"]:
        parser.error("本次远程核验只允许运行 verified 模式。")
    if args.backend == "remote" and not (qwen_plus or nuaa):
        parser.error("远程核验使用阿里云 qwen-plus 或南航 Token 平台。")
    thinking = config.enable_thinking if args.backend == "remote" else None
    request_interval = 2.2 if args.backend == "remote" and nuaa else 0
    model = MockLLM() if args.backend == "mock" else RemoteLLM(
        config, enable_thinking=thinking, min_request_interval=request_interval,
    )
    raw = DATA.read_bytes()
    cases = json.loads(raw)
    started = datetime.now(timezone.utc)
    out = args.output or ROOT / "experiments" / "results" / f"relationship-{started:%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "parameters.json").write_text(json.dumps({
        "backend": args.backend, "model": model.name, "embedding": "char-ngram", "modes": args.modes,
        "python": platform.python_version(), "started_utc": started.isoformat(),
        "case_sha256": hashlib.sha256(raw).hexdigest(), "config": asdict(config),
        "enable_thinking": thinking,
        "thinking_parameter": model.thinking_parameter if isinstance(model, RemoteLLM) else None,
        "min_request_interval_seconds": request_interval,
        "max_remote_requests": len(cases) * len(args.modes) * (1 + config.repair_retries),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rows = []
    with (out / "cases.jsonl").open("w", encoding="utf-8") as stream:
        for row in replay(cases, config, model, args.modes):
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            rows.append(row)
    fields = "mode probes accepted answerable exact_source no_evidence no_citation_correct facts_preserved " \
             "model_requests correction_attempts direct_compliant program_fallbacks attempts".split()
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for mode in args.modes:
            group = [row for row in rows if row["mode"] == mode]
            answers = [row for row in group if row["expected"] is not None]
            empty = [row for row in group if row["expected"] is None]
            writer.writerow(dict(mode=mode, probes=len(group), accepted=sum(r["accepted"] for r in group),
                                 answerable=len(answers), exact_source=sum(r["correct_source"] for r in answers),
                                 no_evidence=len(empty), no_citation_correct=sum(r["correct_source"] for r in empty),
                                 facts_preserved=sum(r["facts_preserved"] for r in group),
                                 model_requests=sum(len(r["model_calls"]) for r in group),
                                 correction_attempts=sum(r["correction_attempts"] for r in group),
                                 direct_compliant=sum(r["model_direct_compliant"] for r in group),
                                 program_fallbacks=sum(r["program_fallback"] for r in group),
                                 attempts=sum(r["attempts"] for r in group)))
    offline_checks = None
    if args.backend == "mock" and "verified" in args.modes:
        offline_checks = {
            "fault_injection": fault_injection(next(case for case in cases if case["expected"] == "pact_make"), config),
            "initial_pact_after_new_event": initial_pact_after_new_event(config),
        }
    report = verified_report(rows, offline_checks) if "verified" in args.modes else None
    if report is not None:
        (out / "verified-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out)
    print((out / "summary.csv").read_text(encoding="utf-8"), end="")
    if report is not None:
        print(json.dumps(report["checks"], ensure_ascii=False))
        if not report["passed"]:
            parser.exit(1, "verified 回顾核验未通过；结果已保留。\n")
    if any(row["model_error"] for row in rows):
        parser.exit(1, "有模型请求失败。结果已保留，请查看 cases.jsonl。\n")


if __name__ == "__main__":
    main()
