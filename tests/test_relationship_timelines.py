import json
from dataclasses import asdict, replace

import pytest

from app import create_app
from novel.agent import Agent, Session
from novel.config import load_config
from novel.llm import Completion, MockLLM, ModelError
from novel.memory import Memory, Vectorizer
from novel.relationship import CONSULT, REFLECT
from novel.state import load_worlds
from novel.storage import Storage


def post(client, view, path, **fields):
    response = client.post(f"/api/{path}", json={"revision": view["revision"], **fields})
    assert response.status_code == 200, response.json
    return response.json


@pytest.mark.parametrize("shared", [False, True])
def test_ordinary_dialogue_only_sees_private_code_after_sharing(shared):
    world = load_worlds()["castle"]
    session = Session.start(world, "alternate", relationship_story=True)
    session.facts["known:guide:code"] = shared
    agent = Agent(MockLLM(), load_config(), Vectorizer())
    captured = []
    complete = agent.model.complete

    def observe(system, payload):
        captured.append((system, payload))
        return complete(system, payload)

    agent.model.complete = observe
    result = agent.play(world, session, "艾琳，关于账册你怎么看？", selected="talk")
    assert result.accepted
    system, payload = captured[0]
    assert "缺少" in system or "没有明确回答" in system
    visible_profile = [record["id"] for record in payload["profile_memory"]]
    assert ("profile-code" in visible_profile) is shared


def test_branch_from_pact_keeps_both_outcomes_and_evidence(tmp_path):
    db = tmp_path / "story.sqlite3"
    client = create_app(database=db).test_client()
    root = post(client, {"revision": 0}, "start", world="castle", player="lead")
    root_id = root["story"]["timeline"]["active"]
    promised = post(client, root, "turn", action="pact_make")
    keep = post(client, promised, "turn", action="pact_keep")
    keep = post(client, keep, "turn", action=REFLECT)
    keep_source = keep["story"]["history"][-1]["relationship_evidence"]
    assert keep["story"]["pact"]["stage"] == "按约核对"
    assert keep_source["source"] == "turn:2:pact_keep"

    alternate = post(client, keep, "timelines/fork", name="提前公开", point="pact")
    alternate_id = alternate["story"]["timeline"]["active"]
    assert alternate["story"]["turn"] == 1
    assert alternate["story"]["pact"]["stage"] == "约定在先"
    assert len(alternate["story"]["pact"]["events"]) == 1
    assert client.post("/api/timelines/switch", json={
        "revision": keep["revision"], "timeline": root_id,
    }).status_code == 409
    broken = post(client, alternate, "turn", action="pact_break")
    broken = post(client, broken, "turn", action=REFLECT)
    broken_source = broken["story"]["history"][-1]["relationship_evidence"]
    assert broken_source["source"] == "turn:2:pact_break"
    assert broken_source["id"] != keep_source["id"]
    assert "按约核对" not in broken["story"]["history"][-1]["dialogue"]
    post(client, broken, "slots/1/save")
    repaired = post(client, broken, "turn", action="pact_repair")
    restored = post(client, repaired, "slots/1/load")
    assert restored["story"]["pact"]["stage"] == "约定被打破"
    assert restored["story"]["timeline"]["active"] != alternate_id
    final = post(client, restored, "timelines/switch", timeline=alternate_id)
    assert final["story"]["pact"]["stage"] == "已公开更正"

    reopened = create_app(database=db).test_client()
    reopened.set_cookie("novel_owner", client.get_cookie("novel_owner").value)
    actual = reopened.get("/api/story").json
    assert actual["story"]["timeline"]["active"] == alternate_id
    assert reopened.post("/api/timelines/switch", json={"revision": actual["revision"], "timeline": root_id}).json[
        "story"]["pact"]["stage"] == "按约核对"
    stranger = create_app(database=db).test_client()
    assert stranger.post("/api/timelines/switch", json={"revision": 0, "timeline": alternate_id}).status_code == 404


def test_unconfirmed_choices_and_legacy_snapshot(tmp_path):
    world = load_worlds()["castle"]
    db = tmp_path / "legacy.sqlite3"
    client = create_app(database=db).test_client()
    client.get("/api/story")
    owner = client.get_cookie("novel_owner").value
    snapshot = asdict(Session.start(world, "lead"))
    del snapshot["timeline_id"]
    with Storage(db).connect() as connection:
        connection.execute("INSERT INTO sessions VALUES (?, 4, ?)", (owner, json.dumps(snapshot)))
    legacy = client.get("/api/story").json
    assert "timeline" not in legacy["story"]
    post(client, legacy, "turn", action="observe")
    start = post(client, {"revision": 5}, "start", world="castle", player="lead")
    query = post(client, start, "turn", text="跳过核对，先公开抄本")
    assert query["story"]["pact"]["stage"] == "尚未约定"
    denied = post(client, query, "turn", action="pact_keep")
    assert denied["story"]["history"][-1]["accepted"] is False
    assert denied["story"]["pact"]["events"] == []


def test_same_consultation_reflects_branch_and_repair(tmp_path):
    client = create_app(database=tmp_path / "attitude.sqlite3").test_client()
    root = post(client, {"revision": 0}, "start", world="castle", player="lead")
    promised = post(client, root, "turn", action="pact_make")
    kept = post(client, promised, "turn", action="pact_keep")
    alternate = post(client, kept, "timelines/fork", name="提前公开", point="pact")
    broken = post(client, alternate, "turn", action="pact_break")

    request = "艾琳，你愿意把那份抄本交给我吗？"
    cautious = post(client, broken, "turn", text=request)
    repaired = post(client, cautious, "turn", action="pact_repair")
    recovering = post(client, repaired, "turn", text=request)
    kept_line = post(client, recovering, "timelines/switch", timeline=kept["story"]["timeline"]["active"])
    willing = post(client, kept_line, "turn", text=request)

    for before, after, phrase in ((broken, cautious, "当面"), (repaired, recovering, "更正"),
                                  (kept_line, willing, "按约")):
        turn = after["story"]["history"][-1]
        assert turn["accepted"] and turn["action"] == CONSULT
        assert phrase in turn["dialogue"]
        assert after["story"]["pact"] == before["story"]["pact"]
        assert after["story"]["items"] == before["story"]["items"]

    away = post(client, willing, "turn", action="move_search")
    assert "attitude" not in away["story"]["pact"]
    assert CONSULT not in {action["id"] for action in away["story"]["actions"]}


def test_consultation_fallback_requires_guide_to_be_present(monkeypatch):
    world = load_worlds()["castle"]
    setup = Agent(MockLLM(), load_config(), Vectorizer())
    session = Session.start(world, "lead", relationship_story=True)
    for action in ("pact_make", "pact_break"):
        assert setup.play(world, session, "准备", selected=action).accepted

    def unavailable(system, payload):
        raise ModelError("模型不可用")

    agent = Agent(MockLLM(), load_config(), Vectorizer())
    monkeypatch.setattr(agent.model, "complete", unavailable)
    before = session.facts.copy()
    reply = agent.play(world, session, "能继续合作吗？", selected=CONSULT)
    assert reply.accepted and reply.model_error and "当面" in reply.dialogue
    assert session.facts == before

    assert setup.play(world, session, "前往钟楼", selected="move_search").accepted
    before = session.facts.copy()
    denied = agent.play(world, session, "能继续合作吗？", selected=CONSULT)
    assert not denied.accepted and not denied.dialogue and denied.attempts == 0
    assert session.facts == before


@pytest.mark.parametrize(("narrative", "dialogue"), [
    ("艾琳回答。", "你先把原记录和更正一起摆出来，我确认无误，就把它交给你。"),
    ("你已经拿到了抄本。", "我们可以一起核对。"),
])
def test_consultation_rejects_transfer_and_accepts_refusal(monkeypatch, narrative, dialogue):
    world = load_worlds()["castle"]
    session = Session.start(world, "lead", relationship_story=True)
    model = MockLLM()
    agent = Agent(model, replace(load_config(), repair_retries=1), Vectorizer())
    refusal = "我不会把抄本交给你，但可以一起核对。"
    proposals = iter(((narrative, dialogue), ("艾琳回答。", refusal)))

    def complete(system, payload):
        current_narrative, current_dialogue = next(proposals)
        return Completion(json.dumps({"action": CONSULT, "narrative": current_narrative,
                                      "dialogue": current_dialogue, "claims": {}}, ensure_ascii=False), 0)

    monkeypatch.setattr(model, "complete", complete)
    before = session.facts.copy()
    result = agent.play(world, session, "能把抄本交给我吗？", selected=CONSULT)
    assert result.accepted and result.dialogue == refusal
    assert result.attempts == 2 and len(result.errors) == 1
    assert "承诺交付" in result.errors[0][0]
    assert session.facts == before


def test_grounded_dialogue_rejects_foreign_id_and_filters_private_records():
    world = load_worlds()["castle"]
    config = replace(load_config(), repair_retries=1)
    session = Session.start(world, "lead", relationship_story=True)
    Agent(MockLLM(), config, Vectorizer()).play(world, session, "答应", selected="pact_make")
    session.memories.append(Memory("private", 1, "私下想法", "relationship", 1.0, ("lead",), "fixture"))

    class CitationProbe:
        def __init__(self):
            self.count = 0

        def complete(self, system, payload):
            [shared] = payload["relationship_evidence"]
            assert "private" not in json.dumps(payload)
            self.count += 1
            evidence_id = "pact-other-branch-2" if self.count == 1 else shared["id"]
            if self.count == 2:
                assert "feedback" in payload
            return Completion(json.dumps({"action": REFLECT, "narrative": "艾琳翻开记录。",
                                          "dialogue": "我们约好先核对。", "claims": {},
                                          "evidence_id": evidence_id}), 0)

    result = Agent(CitationProbe(), config, Vectorizer()).play(world, session, "我们的约定", selected=REFLECT)
    assert result.accepted and result.attempts == 2
    assert result.relationship_evidence["source"] == "turn:1:pact_make"


def test_consult_rejects_real_but_irrelevant_event_after_correction(monkeypatch):
    world = load_worlds()["castle"]
    session = Session.start(world, "lead", relationship_story=True)
    model = MockLLM()
    agent = Agent(model, replace(load_config(), repair_retries=0), Vectorizer())
    for action in ("pact_make", "pact_break", "pact_repair", "edition_guess", "edition_listen"):
        assert agent.play(world, session, "准备", selected=action).accepted
    before = session.facts.copy()

    def wrong_source(system, payload):
        attitude = payload["npc_attitude"]
        correction = next(m for m in attitude["memories"] if m["source"].endswith(":pact_repair"))
        return Completion(json.dumps({"action": CONSULT, "narrative": "艾琳回答。",
                                      "dialogue": attitude["replies"][0], "claims": {},
                                      "evidence_id": correction["id"]}), 0)

    monkeypatch.setattr(model, "complete", wrong_source)
    result = agent.play(world, session, "更正之前我违约那次，你还信任我吗？")
    assert result.accepted and result.errors
    assert result.relationship_evidence["source"].endswith(":pact_break")
    assert session.facts == before
