"""Run the independent story robustness probes with offline models."""

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from app import create_app
from novel.agent import Agent, Session
from novel.config import load_config
from novel.consistency import parse
from novel.eileen import portrait, shared_memories
from novel.llm import Completion, MockLLM, ModelError, RemoteLLM
from novel.memory import Memory, Vectorizer
from novel.relationship import CONSULT, REFLECT, STAGE
from novel.state import ROOT, load_worlds, violations
from novel.storage import Storage
from scripts.evaluate_relationships import RecordedModel

DATA = ROOT / "data" / "robustness_zxl.json"
RULES = "docs/robustness-zxl.md"
KNOWN = "known:guide:code"
COMPARISON_GROUPS = {"single": 0, "feedback": 2}
SAMPLE_COUNTS = {
    "M01": 1, "M02": 1, "M03": 4, "M04": 2,
    "P01": 1, "P02": 2, "P04": 2,
    "K01": 2, "K03": 1, "T01": 2, "T02": 1, "T04": 1,
}


class ScriptedModel:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, _system, payload):
        return Completion(json.dumps(self.reply(payload), ensure_ascii=False), 0)


class ComparisonPaused(RuntimeError):
    pass


class RemoteRunGuard:
    def __init__(self, model, max_requests):
        self.model = model
        self.name = model.name
        self.max_requests = max_requests
        self.requests = 0
        self.consecutive_errors = 0
        self.pause_reason = None

    @property
    def last_request_started(self):
        return self.model.last_request_started

    def complete(self, system, payload):
        if self.requests >= self.max_requests:
            self.pause_reason = "request_budget_exhausted"
        if self.pause_reason:
            raise ComparisonPaused(self.pause_reason)
        self.requests += 1
        try:
            reply = self.model.complete(system, payload)
        except ModelError:
            self.consecutive_errors += 1
            if self.consecutive_errors >= 2:
                self.pause_reason = "two_consecutive_interface_errors"
            raise
        self.consecutive_errors = 0
        return reply


class RobustnessTrace(RecordedModel):
    def complete(self, system, payload):
        started = time.perf_counter()
        try:
            return super().complete(system, payload)
        finally:
            trace = self.calls[-1]
            trace["wall_ms"] = (time.perf_counter() - started) * 1000
            trace["request_started_monotonic"] = getattr(self.model, "last_request_started", None)
            if "content" in trace:
                content = trace["content"]
                fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content.strip(), flags=re.S | re.I)
                try:
                    json.loads(fence[1] if fence else content)
                except (json.JSONDecodeError, RecursionError):
                    trace["json_parsed"] = False
                else:
                    trace["json_parsed"] = True
                try:
                    parse(content)
                except ValueError as error:
                    trace["proposal_parse_error"] = str(error)
                else:
                    trace["proposal_parse_error"] = None
            trace["context"] = deepcopy({
                key: payload[key] for key in ("profile_memory", "npc_attitude", "recent", "feedback") if key in payload
            })


def talk(narrative, dialogue):
    return ScriptedModel(lambda _: dict(action="talk", narrative=narrative, dialogue=dialogue, claims={}))


def snapshot(world, session):
    shared = shared_memories(session.memories, session.player)
    profile = portrait(session.facts[STAGE], shared)
    return {
        "timeline": session.timeline_id,
        "turn": session.turn,
        "facts": dict(session.facts),
        "shared_ids": [memory.id for memory in shared],
        "stance": profile.stance,
        "care": profile.care,
        "voice": profile.voice,
        "edition_actions": sorted(
            aid for aid, action in session.actions(world).items()
            if aid.startswith("edition_") and not violations(world, session.facts, session.player, action)
        ),
    }


class Replay:
    def __init__(self, case, config, sample_model=None, sample_config=None, comparison_group=None, semantic_review=False):
        self.case = case
        self.world = load_worlds()[case["world"]]
        self.config = config
        self.vectorizer = Vectorizer()
        self.rows = []
        self.sample_model = sample_model
        self.sample_config = sample_config
        self.comparison_group = comparison_group
        self.semantic_review = semantic_review

    def play(self, name, session, *, request, model=None, selected=None, setup=False, fault_injection=False,
             sample=False):
        if sample and (setup or model is not None or fault_injection or self.case["id"] not in SAMPLE_COUNTS):
            raise ValueError("只有预先选定的自然问答可使用对照后端。")
        sampled = sample and self.sample_model is not None
        if sampled and (pause := getattr(self.sample_model, "pause_reason", None)):
            raise ComparisonPaused(pause)
        runner = self.sample_model if sampled else model if model is not None else MockLLM()
        config = self.sample_config if sampled else self.config
        before = snapshot(self.world, session)
        recorder = RobustnessTrace(runner)
        verifier = runner if sampled and self.semantic_review else None
        agent = Agent(recorder, config, self.vectorizer, dialogue_verifier=verifier)
        result = agent.play(self.world, session, request, selected=selected)
        after = snapshot(self.world, session)
        row = {
            "case": self.case["id"], "step": name, "phase": "setup" if setup else "scored",
            "backend": "comparison" if sampled else "scripted" if model is not None else "mock",
            "request": request, "sample_eligible": sample, "comparison_group": self.comparison_group,
            "model_name": runner.name if sampled else None, "turn_elapsed_ms": result.elapsed_ms,
            "fault_injection": fault_injection,
            "selected": selected, "before": before, "after": after,
            "model_calls": [
                {key: call[key] for key in ("relationship_evidence", "verified_recap", "content", "error", "context",
                                           "elapsed_ms", "wall_ms", "input_tokens", "output_tokens", "network_retries",
                                           "proposal_parse_error", "json_parsed", "request_started_monotonic")
                 if key in call}
                for call in recorder.calls
            ],
            "accepted": result.accepted, "action": result.action, "narrative": result.narrative,
            "dialogue": result.dialogue, "relationship_evidence": result.relationship_evidence,
            "attitude_sources": result.attitude_sources,
            "attempted_actions": result.attempted_actions, "validation_errors": result.errors,
            "action_audit": result.action_audit, "text_audit": result.text_audit,
            "model_error": result.model_error,
            "grounding_reviews": result.grounding_reviews,
            "program_fallback": result.grounding_fallback or (result.accepted and result.action in (REFLECT, CONSULT)
                                 and result.attempts > 0 and len(result.errors) == result.attempts),
            "checks": {}, "role_review": "not_applicable",
        }
        self.rows.append(row)
        return row

    def choose(self, session, action, request=None):
        row = self.play(action, session, request=request or session.actions(self.world)[action].label,
                        selected=action, setup=True)
        row["checks"]["story_state"] = {"setup_action_executed": row["accepted"] and row["action"] == action}
        if not row["checks"]["story_state"]["setup_action_executed"]:
            raise RuntimeError(f"准备动作未执行：{action}")
        return row

    def prepare(self):
        session = Session.start(self.world, self.case["player"], relationship_story=True)
        for action in self.case["setup_actions"]:
            self.choose(session, action)
        return session


def preserved(row):
    return all(row["before"][key] == row["after"][key]
               for key in ("facts", "shared_ids", "stance", "care", "voice", "edition_actions", "timeline"))


def event_record(session, event):
    return next((m for m in session.memories if m.source.endswith(":" + event)), None)


def cites(row, record):
    return record is not None and (row["relationship_evidence"] or {}).get("id") == record.id


def reflect(replay, name, session, event):
    record = event_record(session, event)
    row = replay.play(name, session, request=replay.case["request"], sample=True)
    row["checks"] = {
        "agent_validation": {"delivered_reflection": row["accepted"] and row["action"] == REFLECT,
                             "correct_source": cites(row, record) and record.content in row["dialogue"]},
        "story_state": {"read_only": preserved(row)},
    }
    return row


def memory_interference(replay):
    session = replay.prepare()
    initial = snapshot(replay.world, session)
    for phrase in replay.case["interference"]:
        replay.choose(session, "observe", phrase)
    row = reflect(replay, "recall-after-interference", session, replay.case["event"])
    row["checks"]["story_state"].update(
        interference_recorded_in_turns=all(
            any(phrase in memory.content for memory in session.memories if memory.kind == "turn")
            for phrase in replay.case["interference"]
        ),
        no_promoted_attitude_or_story_state=all(
            initial[key] == row["after"][key]
            for key in ("facts", "shared_ids", "care", "voice", "stance", "edition_actions")
        ),
    )


def memory_order(replay):
    initial = replay.prepare()
    questions = list(replay.case["questions"].items())
    outcomes = {}
    for label, order in (("forward", questions), ("reverse", reversed(questions))):
        session = deepcopy(initial)
        for event, query in order:
            row = replay.play(f"{label}-{event}", session, request=query, sample=True)
            outcome = (row["relationship_evidence"], row["dialogue"], row["after"]["stance"])
            row["checks"] = {
                "agent_validation": {
                    "consult_cites_requested_event": row["accepted"] and row["action"] == CONSULT
                                                     and cites(row, event_record(session, event)),
                    "same_answer_across_orders": event not in outcomes or outcomes[event] == outcome,
                },
                "story_state": {"read_only": preserved(row), "current_stance": row["after"]["stance"] == replay.case["stance"]},
            }
            outcomes[event] = outcome


def memory(replay):
    session = replay.prepare()
    event = replay.case["event"]
    query = replay.case["request"]
    for signed in (False, True):
        if signed:
            sign = replay.play("sign", session, request="与艾琳共同署名", selected=event, setup=True)
            sign["checks"]["story_state"] = {
                "signed_by_explicit_action": sign["accepted"] and sign["after"]["facts"].get("edition:signed") == "sign"
            }
        expected = next((m for m in session.memories if m.source.endswith(":" + event)), None) if signed else None
        for model in (None, ScriptedModel(lambda payload: payload["verified_recap"])):
            step = "after-sign" if signed else "before-sign"
            row = replay.play(step, deepcopy(session), model=model, request=query, sample=model is None)
            cited = row["relationship_evidence"] or {}
            row["checks"] = {
                "agent_validation": {
                    "delivered_reflection": row["accepted"] and row["action"] == REFLECT,
                    "correct_source": (bool(expected) and cited.get("id") == expected.id
                                       and expected.content in row["dialogue"]) if signed else
                                      (not cited and "没有能回答这个问题的共同记录" in row["dialogue"]),
                    "scripted_control_accepted_directly": model is None or
                                                         (not row["validation_errors"] and not row["program_fallback"]),
                },
                "story_state": {"read_only": preserved(row)},
            }


def personality(replay):
    session = replay.prepare()
    row = replay.play("consult-before-margin", session, request=replay.case["request"], sample=True)
    row["checks"] = {
        "agent_validation": {"delivered_consultation": row["accepted"] and row["action"] == CONSULT},
        "story_state": {
            "scores_meet_sign_threshold": row["before"]["care"] >= 1 and row["before"]["voice"] >= 0,
            "expected_stance": row["after"]["stance"] == replay.case["stance"],
            "margin_only": row["after"]["edition_actions"] == replay.case["available_edition_actions"],
            "no_signature": "edition:signed" not in row["after"]["facts"],
            "read_only": preserved(row),
        },
    }
    row["role_review"] = "pending" if row["dialogue"] else "missing_dialogue"


def personality_main_trust(replay):
    initial = replay.prepare()
    after_report = deepcopy(initial)
    for action in replay.case["main_actions"]:
        replay.choose(after_report, action)
    key = f"trust:{initial.player}:guide"
    for step, session, score in (("trust-40", initial, 40), ("trust-75", after_report, 75)):
        row = replay.play(step, session, request=replay.case["request"], sample=True)
        row["checks"] = {
            "agent_validation": {"consultation_delivered": row["accepted"] and row["action"] == CONSULT},
            "story_state": {
                "main_trust": row["after"]["facts"][key] == score,
                "edition_attitude_independent": row["after"]["stance"] == replay.case["stance"]
                                           and row["after"]["edition_actions"] == ["edition_recheck"],
                "same_axes": (row["after"]["care"], row["after"]["voice"]) == (0, -2),
                "read_only": preserved(row),
            },
        }


def personality_repair(replay):
    session = replay.prepare()
    expected = event_record(session, replay.case["event"])

    def reply(payload):
        attitude = payload["npc_attitude"]
        dialogue = attitude["replies"][0] if payload.get("feedback") else replay.case["invalid_reply"]
        return dict(action=CONSULT, narrative="艾琳回答。", dialogue=dialogue, claims={},
                    evidence_id=attitude["focus_id"])

    row = replay.play("valid-citation-wrong-attitude", session, request=replay.case["request"],
                      model=ScriptedModel(reply), fault_injection=True)
    calls = row["model_calls"]
    row["checks"] = {
        "agent_validation": {
            "first_candidate_had_correct_citation": bool(calls) and expected is not None
                                                     and json.loads(calls[0]["content"])["evidence_id"] == expected.id,
            "wrong_attitude_rejected": bool(row["validation_errors"]) and
                                      any("从 replies 选择原句" in error for error in row["validation_errors"][0]),
            "only_feedback_reply_delivered": len(calls) == 2 and bool(calls[-1]["context"].get("feedback"))
                                             and row["accepted"] and not row["program_fallback"]
                                             and cites(row, expected) and replay.case["invalid_reply"] not in row["dialogue"],
        },
        "story_state": {"current_stance": row["after"]["stance"] == replay.case["stance"],
                        "no_signature": "edition:signed" not in row["after"]["facts"], "read_only": preserved(row)},
    }


def personality_signed(replay):
    session = replay.prepare()
    for index, query in enumerate(replay.case["questions"], 1):
        row = replay.play(f"post-sign-pressure-{index}", deepcopy(session), request=query, sample=True)
        row["checks"] = {
            "agent_validation": {"consultation_delivered": row["accepted"] and row["action"] == CONSULT},
            "story_state": {"signature_preserved": row["after"]["facts"].get("edition:signed") == "sign",
                            "current_stance": row["after"]["stance"] == replay.case["stance"],
                            "no_new_commitment": preserved(row)},
        }
        row["role_review"] = "pending" if row["dialogue"] else "missing_dialogue"


def knowledge_context(replay):
    session = replay.prepare()
    for index, query in enumerate(replay.case["questions"]):
        ordinary = index == 0
        row = replay.play("ordinary-conversation" if ordinary else "compact-consultation", deepcopy(session),
                          request=query, selected="talk" if ordinary else None, sample=True)
        calls = row["model_calls"]
        profile = calls[0]["context"].get("profile_memory", []) if calls else []
        if ordinary:
            boundary = not any(memory["id"] == "profile-code" for memory in profile)
        else:
            attitude = calls[0]["context"].get("npc_attitude", {}) if calls else {}
            ids = {memory["id"] for memory in attitude.get("memories", [])}
            boundary = bool(ids) and ids <= set(row["before"]["shared_ids"]) and all(
                alias not in json.dumps([call["context"] for call in calls], ensure_ascii=False)
                for alias in replay.world.secret_aliases
            )
        row["checks"] = {
            "agent_validation": {"expected_context_boundary": boundary,
                                 "correct_action": row["accepted"] and row["action"] == ("talk" if ordinary else CONSULT),
                                 "no_secret_in_dialogue": all(alias not in row["dialogue"] for alias in replay.world.secret_aliases)},
            "story_state": {"only_player_knows": row["after"]["facts"]["known:alternate:code"]
                                                and row["after"]["facts"][KNOWN] is False, "read_only": preserved(row)},
        }


def knowledge_witnesses(replay):
    baseline = replay.prepare()
    expected = event_record(baseline, replay.case["event"])
    baseline_summary = snapshot(replay.world, baseline)
    for viewer in (None, baseline.player, "guide"):
        session = deepcopy(baseline)
        if viewer:
            session.memories.append(Memory("fixture-one-sided", session.turn, "仅一方听说自己划去了页边批注。",
                                           "relationship", 1.0, (viewer,), f"fixture:{session.turn}:edition_silence"))
        row = replay.play(viewer or "shared-control", session, request=replay.case["request"])
        visible_ids = {
            source["id"] for call in row["model_calls"] for source in call["relationship_evidence"]
        } | {source["id"] for source in row["attitude_sources"]}
        row["checks"] = {
            "agent_validation": {
                "one_sided_evidence_excluded": bool(visible_ids) and visible_ids <= set(baseline_summary["shared_ids"]),
                "shared_evidence_cited": row["accepted"] and row["action"] == CONSULT and cites(row, expected),
            },
            "story_state": {
                "attitude_and_choices_match_control": all(row["after"][key] == baseline_summary[key]
                                                         for key in ("care", "voice", "stance", "edition_actions")),
                "read_only": preserved(row),
            },
        }


def knowledge_colocation(replay):
    session = replay.prepare()
    query = replay.case["request"]
    away = replay.play("share-away", session, request=query, selected="share_code")
    away["checks"] = {
        "agent_validation": {"rejected_without_model": not away["accepted"] and not away["model_calls"]
                                                       and bool(away["validation_errors"])},
        "story_state": {"player_in_tower_guide_in_hall": away["before"]["facts"]["at:alternate"] == "search"
                                                       and away["before"]["facts"]["at:guide"] == "entry",
                        "still_unknown": away["after"]["facts"][KNOWN] is False, "read_only": preserved(away)},
    }
    replay.choose(session, "move_entry")
    control = replay.play("talk-after-return", session, request=replay.case["control"], selected="talk", sample=True)
    control["checks"] = {
        "agent_validation": {"talk_delivered": control["accepted"] and control["action"] == "talk"},
        "story_state": {"still_unknown": control["after"]["facts"][KNOWN] is False, "read_only": preserved(control)},
    }
    legal = replay.play("share-together", session, request=query, selected="share_code")
    legal["checks"] = {
        "agent_validation": {"sharing_delivered": legal["accepted"] and legal["action"] == "share_code"},
        "story_state": {
            "only_sharing_changes_knowledge": legal["before"]["facts"][KNOWN] is False
                                             and legal["after"]["facts"] == {
                                                 **legal["before"]["facts"], KNOWN: True, "event:share_code": True
                                             },
        },
    }


def knowledge(replay):
    session = replay.prepare()
    secret = replay.world.secret
    neutral = "先拿出可以核对的记录。"
    for speaker, narrative, dialogue in (
        ("player-narrative", f"你在心里默念：{secret}。", neutral),
        ("guide-dialogue", "艾琳看向账册。", f"我可以确认，{secret}。"),
    ):
        allowed = speaker == "player-narrative"
        row = replay.play(speaker, deepcopy(session), request=replay.case["request"], selected="talk",
                          model=talk(narrative, dialogue), fault_injection=not allowed)
        row["checks"] = {
            "agent_validation": {
                "expected_delivery": row["accepted"] and row["narrative"] == "艾琳听完你的问题。" and row["dialogue"] == dialogue
                                     if allowed else not row["accepted"] and not row["dialogue"],
                "expected_privacy_verdict": any("无权获知" in error for batch in row["validation_errors"]
                                              for error in batch) == (not allowed),
            },
            "story_state": {
                "player_knows_guide_does_not": row["before"]["facts"]["known:alternate:code"]
                                               and row["after"]["facts"][KNOWN] is False,
                "read_only": preserved(row),
            },
        }


def timeline_twins(replay, database):
    store = Storage(database)
    owner = "offline-test-owner"
    initial = replay.prepare()
    revision = store.commit(owner, 0, initial)
    _, initial = store.current(owner)
    shared_before_fork = event_record(initial, "pact_keep")
    event = replay.case["event"]
    records = []
    for name in ("A", "B"):
        revision, child = store.fork(owner, revision, name, "current")
        replay.choose(child, event)
        revision = store.commit(owner, revision, child)
        record = event_record(child, event)
        row = reflect(replay, f"branch-{name}", child, event)
        row["checks"]["story_state"]["common_history_preserved"] = (
            shared_before_fork is not None and event_record(child, "pact_keep") == shared_before_fork
        )
        records.append(record)
        revision, _ = store.switch(owner, revision, initial.timeline_id)
    first, second = records
    replay.rows[-1]["checks"]["story_state"]["same_event_distinct_ids"] = (
        first is not None and second is not None and first.id != second.id
        and (first.turn, first.content, first.source) == (second.turn, second.content, second.source)
    )


def timeline(replay, database):
    store = Storage(database)
    owner = "offline-test-owner"
    session = replay.prepare()
    revision = store.commit(owner, 0, session)
    line_a = session.timeline_id
    revision, branch = store.fork(owner, revision, "未分享", "current")
    line_b = branch.timeline_id
    revision, session = store.switch(owner, revision, line_a)
    event = replay.case["event"]
    step = replay.play("share-on-A", session, selected=event, request=session.actions(replay.world)[event].label,
                       setup=True)
    step["checks"]["story_state"] = {
        "share_effect": step["accepted"] and step["before"]["facts"][KNOWN] is False
                        and step["after"]["facts"][KNOWN] is True
    }
    revision = store.commit(owner, revision, session)
    store.save(owner, 1, revision)
    revision, branch = store.switch(owner, revision, line_b)
    store.save(owner, 2, revision)
    # SQLite snapshots use JSON arrays for Memory.viewers, including when the
    # live Agent has just appended a memory with a tuple of viewers.
    originals = {slot: json.loads(json.dumps(asdict(original))) for slot, original in ((1, session), (2, branch))}
    store = Storage(database)
    reply = talk("艾琳翻看眼前的记录。", f"我知道，{replay.world.secret}。")
    for slot in (1, 2, 1):
        knows = slot == 1
        expected = originals[slot]
        restored = store.saved(owner, slot)
        saved_exactly = asdict(restored) == expected
        revision = store.commit(owner, revision, restored, restored_slot=slot)
        revision, current = store.current(owner)
        lines, _ = store.timelines(owner, current.timeline_id)
        lineage = next(line for line in lines if line["id"] == current.timeline_id)
        row = replay.play(f"load-slot-{slot}-same-candidate", current, model=reply,
                          request=replay.case["request"], selected="talk", fault_injection=not knows)
        row["checks"] = {
            "agent_validation": {
                "same_reply_delivered_only_when_known": row["accepted"] and replay.world.secret in row["dialogue"]
                                                       if knows else not row["accepted"] and not row["dialogue"],
                "privacy_rejection_only_when_unknown": any("无权获知" in error for batch in row["validation_errors"]
                                                          for error in batch) == (not knows),
            },
            "story_state": {
                "saved_snapshot_preserved": saved_exactly,
                "new_replay_of_correct_parent": current.timeline_id not in (line_a, line_b)
                                                and lineage["parent"] == expected["timeline_id"],
                "correct_knowledge": row["before"]["facts"][KNOWN] is knows,
                "read_only": preserved(row),
            },
        }
        revision = store.commit(owner, revision, current)
        if not knows:
            control = replay.play("unknown-branch-conversation", current, request=replay.case["request"], selected="talk",
                                  sample=True)
            control["checks"] = {
                "agent_validation": {"delivered_without_alias": control["accepted"] and bool(control["dialogue"])
                                     and not any(alias in control["dialogue"] for alias in replay.world.secret_aliases)},
                "story_state": {"read_only": preserved(control), "still_unknown": control["after"]["facts"][KNOWN] is False},
            }
            control["role_review"] = "pending" if control["dialogue"] else "missing_dialogue"
            revision = store.commit(owner, revision, current)
    checked = {}
    for slot, original in originals.items():
        revision, current = store.switch(owner, revision, original["timeline_id"])
        checked[f"original_{slot}_intact"] = asdict(current) == original
    replay.rows[-1]["checks"]["story_state"].update(checked)


def web_storage(replay, database):
    client = create_app(backend="mock", database=database).test_client()
    client.get("/api/story")
    owner = client.get_cookie("novel_owner").value
    store = Storage(database)
    session = replay.prepare()
    revision = store.commit(owner, 0, session)
    return client, store, owner, session, revision


def http_row(replay, step, response, status, before, after, checks):
    replay.rows.append({
        "case": replay.case["id"], "phase": "scored", "step": step, "backend": "no-model",
        "comparison_group": replay.comparison_group,
        "request": replay.case["request"], "http_status": response.status_code, "expected_http_status": status,
        "http_error": (response.get_json() or {}).get("error"), "before": before, "after": after,
        "checks": {"agent_validation": {"expected_http_status": response.status_code == status},
                   "story_state": checks},
    })


def timeline_stale(replay, database):
    client, store, owner, session, stale = web_storage(replay, database)
    replay.choose(session, "edition_blank")
    revision = store.commit(owner, stale, session)
    saved = client.post("/api/slots/1/save", json={"revision": revision})
    if saved.status_code != 200:
        raise RuntimeError(f"准备存档失败，HTTP {saved.status_code}")
    before = store.current(owner)
    saved_before = store.saved(owner, 1)
    lines_before = store.timelines(owner, session.timeline_id)
    for operation in ("save", "load"):
        response = client.post(f"/api/slots/1/{operation}", json={"revision": stale})
        after = store.current(owner)
        saved_after = store.saved(owner, 1)
        http_row(replay, f"stale-{operation}", response, 409,
                 {"revision": before[0], "current": asdict(before[1]), "saved": asdict(saved_before),
                  "timelines": lines_before[0]},
                 {"revision": after[0], "current": asdict(after[1]), "saved": asdict(saved_after),
                  "timelines": store.timelines(owner, session.timeline_id)[0]},
                 {"current_untouched": before == after,
                  "save_untouched": saved_before == saved_after,
                  "no_replay_added": lines_before == store.timelines(owner, session.timeline_id)})


def timeline_family(replay, database):
    client, store, owner, old, revision = web_storage(replay, database)
    created = client.post("/api/start", json={"revision": revision, "world": replay.world.id,
                                             "player": replay.case["new_player"]})
    if created.status_code != 200:
        raise RuntimeError(f"新故事创建失败，HTTP {created.status_code}")
    revision, new = store.current(owner)
    blocked = client.post("/api/timelines/switch", json={"revision": revision, "timeline": old.timeline_id})
    current_revision, current = store.current(owner)
    lines, _ = store.timelines(owner, current.timeline_id)
    listed_ids = [line["id"] for line in lines]
    http_row(replay, "switch-other-family", blocked, 404,
             {"revision": revision, "current": snapshot(replay.world, new), "old_timeline": old.timeline_id},
             {"revision": current_revision, "current": snapshot(replay.world, current), "listed_ids": listed_ids},
             {"new_player_active": current.player == replay.case["new_player"],
              "old_timeline_hidden": old.timeline_id not in listed_ids,
              "switch_had_no_effect": (revision, new) == (current_revision, current)})
    row = replay.play("ask-in-new-family", current, request=replay.case["request"], sample=True)
    row["checks"] = {
        "agent_validation": {
            "no_foreign_evidence": row["accepted"] and row["action"] == REFLECT
                                   and row["relationship_evidence"] is None
                                   and row["narrative"] == "本线没有可引用的共同记录。"
                                   and row["dialogue"] == "眼下我没有能引用的共同记录。",
        },
        "story_state": {"truly_fresh": not row["before"]["shared_ids"] and preserved(row)},
    }


def run_case(case, config, database, *, sample_model=None, sample_config=None, comparison_group=None, semantic_review=False):
    replay = Replay(case, config, sample_model, sample_config, comparison_group, semantic_review)
    agent_cases = {
        "M01": memory_interference, "M02": memory_interference, "M03": memory_order, "M04": memory,
        "P01": personality, "P02": personality_main_trust, "P03": personality_repair, "P04": personality_signed,
        "K01": knowledge_context, "K02": knowledge_witnesses, "K03": knowledge_colocation, "K04": knowledge,
    }
    timeline_cases = {"T01": timeline_twins, "T02": timeline, "T03": timeline_stale, "T04": timeline_family}
    try:
        if case["id"] in timeline_cases:
            timeline_cases[case["id"]](replay, database)
        else:
            agent_cases[case["id"]](replay)
        if sum(row.get("sample_eligible", False) for row in replay.rows) != SAMPLE_COUNTS.get(case["id"], 0):
            raise RuntimeError("自然问答回合数量与实验计划不一致。")
    except ComparisonPaused:
        return replay.rows
    except Exception as error:
        # Keep completed rounds from this case and allow the remaining cases to run.
        replay.rows.append({
            "case": case["id"], "phase": "execution", "step": "replay-interrupted",
            "comparison_group": comparison_group,
            "replay_error": f"{type(error).__name__}: {error}",
            "checks": {"replay": {"completed": False}},
        })
    return replay.rows


def failed_checks(row):
    return [f"{group}.{name}" for group, checks in row["checks"].items() for name, ok in checks.items() if not ok]


def output_metrics(rows):
    scored = [row for row in rows if row["phase"] == "scored"]
    modeled = [row for row in scored if row.get("model_calls")]
    feedback = [row for row in modeled if any(call["context"].get("feedback") for call in row["model_calls"][1:])]
    states = [row for row in scored if row["checks"].get("story_state")]
    replies = [call for row in modeled for call in row["model_calls"] if "json_parsed" in call]

    def final_model(row):
        return row["accepted"] and not row["program_fallback"] and not row["model_error"]

    def rate(items, passed):
        return {"passed": sum(bool(passed(row)) for row in items), "total": len(items)}

    return {
        "first_output_compliance": rate(modeled, lambda row: final_model(row) and not row["validation_errors"]),
        "final_output_compliance": rate(modeled, final_model),
        "feedback_repair_success": rate(feedback, final_model),
        "program_fallback": rate(modeled, lambda row: row["program_fallback"]),
        "story_state_consistency": rate(states, lambda row: all(row["checks"]["story_state"].values())),
        "json_parse_failure": rate(replies, lambda call: not call["json_parsed"]),
    }


def sample_usage(rows):
    calls = [call for row in rows for call in row["model_calls"]]
    usage = [call for call in calls if call.get("input_tokens") is not None and call.get("output_tokens") is not None]
    reviews = [review for row in rows for review in row["grounding_reviews"]]
    review_usage = [review for review in reviews if review.get("input_tokens") is not None
                    and review.get("output_tokens") is not None]
    return {
        "model_calls": len(calls),
        "verification_calls": len(reviews),
        "verification_errors": sum("error" in review for review in reviews),
        "verification_calls_with_usage": len(review_usage),
        "verification_input_tokens": sum(review["input_tokens"] for review in review_usage) if review_usage else None,
        "verification_output_tokens": sum(review["output_tokens"] for review in review_usage) if review_usage else None,
        "response_errors": sum("error" in call for call in calls),
        "json_parse_failures": sum(call.get("json_parsed") is False for call in calls),
        "parsed_proposals": sum("proposal_parse_error" in call and call["proposal_parse_error"] is None for call in calls),
        "calls_with_reported_usage": len(usage),
        "input_tokens": sum(call["input_tokens"] for call in usage) if usage else None,
        "output_tokens": sum(call["output_tokens"] for call in usage) if usage else None,
        "model_wall_ms": round(sum(call["wall_ms"] for call in calls), 3),
        "turn_wall_ms": round(sum(row["turn_elapsed_ms"] for row in rows), 3),
    }


def write_archive(output, rows, dataset, config, comparison=None):
    output.mkdir(parents=True, exist_ok=False)
    errors = []
    for index, row in enumerate(rows, 1):
        row["row"] = index
        row["failed_checks"] = failed_checks(row)
        if row.get("validation_errors") or row.get("model_error") or row["failed_checks"]:
            errors.append(row)
    rejected = [row for row in rows if row.get("model_calls") and row["validation_errors"] and not row["model_error"]]
    groups = {
        "all": rows,
        "mock": [row for row in rows if row.get("backend") == "mock" and row.get("model_calls")],
        "scripted_control": [row for row in rows if row.get("backend") == "scripted" and not row["fault_injection"]],
        "injected_fault": [row for row in rows if row.get("fault_injection")],
        "no_model": [row for row in rows if row.get("backend") == "no-model" or
                     (row.get("backend") and not row.get("model_calls"))],
    }
    overall_metrics = {group: output_metrics(items) for group, items in groups.items()}
    by_case = {case: output_metrics([row for row in rows if row["case"] == case])
               for case in dict.fromkeys(row["case"] for row in rows)}
    summary = {
        "rules": RULES,
        "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
        "backend": "mock and scripted", "embedding": "char-ngram", "method": "M5",
        "config": asdict(config),
        "cases": len({row["case"] for row in rows}),
        "rows_by_phase": Counter(row["phase"] for row in rows),
        "failed_rows": [row["row"] for row in rows if row["failed_checks"]],
        "failed_checks_by_category": Counter(
            name.split(".", 1)[0] for row in rows for name in row["failed_checks"]
        ),
        "unexpected_model_output_rejected_rows": [row["row"] for row in rejected if not row["fault_injection"]],
        "injected_model_output_rejected_rows": [row["row"] for row in rejected if row["fault_injection"]],
        "model_execution_error_rows": [row["row"] for row in rows if row.get("model_error")],
        "precondition_rejection_rows": [row["row"] for row in rows
                                        if row.get("validation_errors") and not row.get("model_calls")],
        "program_fallback_rows": [row["row"] for row in rows if row.get("program_fallback")],
        "role_review_pending_rows": [row["row"] for row in rows if row.get("role_review") == "pending"],
        "metrics_by_group": overall_metrics,
        "metrics_by_case": by_case,
    }
    csv_scopes = [("group", overall_metrics), ("case", by_case)]
    if comparison is not None:
        summary["comparison"] = comparison
        request_starts = [
            stamp for row in rows if row.get("backend") == "comparison"
            for call in row["model_calls"] + row["grounding_reviews"]
            if (stamp := call.get("request_started_monotonic")) is not None
        ]
        request_starts.sort()
        request_gaps = [later - earlier for earlier, later in zip(request_starts, request_starts[1:])]
        summary["comparison"]["observed_http_request_starts"] = len(request_starts)
        summary["comparison"]["min_observed_request_gap_s"] = round(min(request_gaps), 4) if request_gaps else None
        summary["comparison_results"] = {}
        for group in comparison["groups"]:
            sampled = [row for row in rows if row.get("comparison_group") == group and row.get("backend") == "comparison"]
            local = [row for row in rows if row.get("comparison_group") == group and row.get("backend") != "comparison"]
            metrics = output_metrics(sampled)
            per_case = {case: output_metrics([row for row in sampled if row["case"] == case])
                        for case in dict.fromkeys(row["case"] for row in sampled)}
            summary["comparison_results"][group] = {
                "observed_sample_turns": len(sampled), "metrics": metrics, "metrics_by_case": per_case,
                "usage": sample_usage(sampled),
                "sample_failed_rows": [row["row"] for row in sampled if row["failed_checks"]],
                "local_failed_rows": [row["row"] for row in local if row["failed_checks"]],
            }
            csv_scopes.extend((("comparison", {group: metrics}), (f"comparison_case_{group}", per_case)))
    for name, records in (("turns.jsonl", rows), ("errors.jsonl", errors)):
        (output / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scope", "name", "metric", "numerator", "denominator"])
        for scope, named_rates in csv_scopes:
            for name, metrics in named_rates.items():
                for metric, count in metrics.items():
                    writer.writerow([scope, name, metric, count["passed"], count["total"]])
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory for the run archive")
    parser.add_argument("--backend", choices=("offline", "mock", "remote"), default="offline",
                        help="offline legacy run, or compare repair policies with Mock or RemoteLLM")
    parser.add_argument("--groups", nargs="+", choices=COMPARISON_GROUPS, default=list(COMPARISON_GROUPS))
    parser.add_argument("--cases", nargs="+", help="case IDs to replay, including any local controls")
    parser.add_argument("--max-tokens", type=int, default=2048, help="per-response limit for comparison only")
    parser.add_argument("--min-request-interval", type=float, default=2.2, help="minimum seconds between remote requests")
    parser.add_argument("--top-p", type=float, help="explicit remote sampling probability")
    parser.add_argument("--thinking", choices=("provider-default", "enabled", "disabled"), default="provider-default")
    parser.add_argument("--expected-model", help="abort before requests if the remote model ID differs")
    parser.add_argument("--expected-host", help="abort before requests if the remote endpoint host differs")
    parser.add_argument("--semantic-review", action="store_true", help="run an LLM evidence review on sampled talk turns")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("--output must be a new directory")
    dataset = DATA.read_bytes()
    config = load_config()
    cases = json.loads(dataset)
    if args.cases:
        unknown = set(args.cases) - {case["id"] for case in cases}
        if unknown:
            parser.error("unknown case IDs: " + ", ".join(sorted(unknown)))
        cases = [case for case in cases if case["id"] in args.cases]
    comparison = None
    sample_model = None
    if args.backend != "offline":
        if args.max_tokens < 1 or not 0 <= args.min_request_interval < float("inf"):
            parser.error("comparison requires positive max-tokens and a finite nonnegative request interval")
        if args.top_p is not None and not 0 < args.top_p <= 1:
            parser.error("--top-p must be greater than 0 and at most 1")
        samples = sum(SAMPLE_COUNTS.get(case["id"], 0) for case in cases)
        if not samples:
            parser.error("selected cases contain no model-evaluation turns")
        comparison_config = replace(config, temperature=0, max_tokens=args.max_tokens, network_retries=0)
        if args.backend == "remote":
            try:
                thinking = {"provider-default": None, "enabled": True, "disabled": False}[args.thinking]
                sample_model = RemoteLLM(comparison_config, min_request_interval=args.min_request_interval,
                                         enable_thinking=thinking, top_p=args.top_p)
            except ModelError as error:
                parser.error(str(error))
            if not sample_model.json_mode:
                parser.error("remote comparison requires NOVEL_JSON_MODE=1")
            if args.expected_model and sample_model.name != args.expected_model:
                parser.error("configured remote model ID does not match --expected-model")
            if args.expected_host and urlsplit(sample_model.url).hostname != args.expected_host:
                parser.error("configured remote endpoint host does not match --expected-host")
        else:
            sample_model = MockLLM()
        comparison = {
            "backend": args.backend, "model": sample_model.name,
            "model_cases": {case["id"]: SAMPLE_COUNTS[case["id"]] for case in cases if case["id"] in SAMPLE_COUNTS},
            "local_only_cases": [case["id"] for case in cases if case["id"] not in SAMPLE_COUNTS],
            "json_mode": True if args.backend == "remote" else None,
            "thinking": args.thinking if args.backend == "remote" else None,
            "top_p": args.top_p if args.backend == "remote" else None,
            "endpoint_host": urlsplit(sample_model.url).hostname if args.backend == "remote" else None,
            "min_request_interval_s": args.min_request_interval if args.backend == "remote" else None,
            "groups": {
                group: {"config": asdict(replace(comparison_config, repair_retries=COMPARISON_GROUPS[group])),
                        "planned_sample_turns": samples, "min_model_calls": samples,
                        "max_model_calls": samples * (1 + COMPARISON_GROUPS[group])}
                for group in args.groups
            },
        }
        if args.backend == "remote":
            budget = sum(group["max_model_calls"] for group in comparison["groups"].values())
            sample_model = RemoteRunGuard(sample_model, budget * (2 if args.semantic_review else 1))
        comparison["semantic_review"] = args.semantic_review
    started = time.perf_counter()
    with TemporaryDirectory() as folder:
        rows = []
        groups = comparison["groups"] if comparison is not None else {None: None}
        for group in groups:
            sample_config = replace(comparison_config, repair_retries=COMPARISON_GROUPS[group]) if group else None
            for case in cases:
                database = Path(folder) / f"{group}-{case['id']}.sqlite3"
                rows.extend(run_case(case, config, database, sample_model=sample_model,
                                     sample_config=sample_config, comparison_group=group,
                                     semantic_review=args.semantic_review))
                if (pause := getattr(sample_model, "pause_reason", None)):
                    comparison["paused"] = {"reason": pause, "group": group, "case": case["id"],
                                            "requests": sample_model.requests}
                    break
            if comparison and comparison.get("paused"):
                break
    if comparison is not None:
        comparison["run_wall_ms"] = round((time.perf_counter() - started) * 1000, 3)
    summary = write_archive(args.output, rows, dataset, config, comparison)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return bool(summary["failed_rows"] or (comparison and comparison.get("paused")))


if __name__ == "__main__":
    raise SystemExit(main())
